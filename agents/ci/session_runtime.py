"""Common unattended Agent transport, durable usage accounting and sanitized JSONL traces."""

import json
import os
from pathlib import Path

from agents.agent import Agent
from agents.pricing import estimate_cost

from .redact import omit_host_paths, redact_text


def _json(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


class ModelSession:
    def __init__(
        self,
        *,
        state,
        model,
        protocol,
        api_base,
        api_key,
        api_key_env,
        trace_path,
        clock,
        limits,
        prompt_cache,
        count_turns,
        reasoning_effort=None,
    ):
        if protocol not in ("anthropic", "openai") or not model or not api_base:
            raise ValueError("Supply the model, protocol and API endpoint")
        self._key = api_key or (os.getenv(api_key_env) if api_key_env else None)
        if not self._key:
            raise ValueError("Supply an API key or a configured credential environment variable")
        self.state, self.clock, self.limits = state, clock, limits
        self.model, self.protocol, self._url = model, protocol, api_base
        self.reasoning_effort = reasoning_effort
        self.trace_path = Path(trace_path) if trace_path is not None else None
        self.prompt_cache, self._count_turns = prompt_cache, count_turns
        self._calls = 0

    def _clean(self, text):
        return redact_text(text.replace(self._key, "[REDACTED]"))[0]

    def _trace_value(self, value):
        if isinstance(value, str):
            value = self._clean(value)
        elif isinstance(value, list):
            value = [self._trace_value(v) for v in value]
        elif isinstance(value, dict):
            value = {
                self._clean(k): self._trace_value(v)
                for k, v in value.items()
                if k.lower().replace("-", "_")
                not in {"headers", "request_headers", "authorization", "api_key", "x_api_key"}
            }
        text = value if isinstance(value, str) else _json(value)
        if len(text) > self.limits.trace_chars:
            marker = " [truncated]"
            return text[: self.limits.trace_chars - len(marker)] + marker
        return value

    def _event(self, event, **fields):
        if self.trace_path is None:
            return
        row = dict(event=event, **{k: self._trace_value(v) for k, v in fields.items()})
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trace_path.open("a", encoding="utf-8", newline="\n") as out:
            out.write(_json(row) + "\n")

    def _charge_time(self, **usage):
        now = self.clock()
        seconds = max(0.0, now - self._cursor)
        if seconds or usage:
            self.state.charge(seconds=seconds, **usage)
        self._cursor = now

    def _bill_call(self, cost):
        self._inflight = False
        self._charge_time(cost_usd=cost, **({"turns": 1} if self._count_turns else {}))
        self._calls += 1

    def _model_event(self, stop, usage, cost, text, calls, **fields):
        self._event(
            "model_call",
            number=self._calls,
            input_tokens=usage[0],
            output_tokens=usage[1],
            cache_read_tokens=usage[2],
            cache_write_tokens=usage[3],
            cost_usd=cost,
            seconds=self.clock() - self._request_start,
            stop_reason=stop,
            text=text,
            tool_calls=calls,
            **fields,
        )

    def _failed_request(self, exc):
        if self._inflight:
            self._bill_call(0.0)
            body = getattr(exc, "body", None)
            error = body.get("error", body) if isinstance(body, dict) else {}
            message = error.get("message") if isinstance(error, dict) else None
            if not isinstance(message, str):
                message = "Provider returned no diagnostic message." if isinstance(body, dict) else str(exc)
            message = omit_host_paths(self._clean(message))[:300]
            kind, status = type(exc).__name__, getattr(exc, "status_code", None)
            self._model_event("error", (0, 0, 0, 0), 0.0, "", [], error_type=kind, http_status=status, message=message)
            code = f" (HTTP {status})" if status is not None else ""
            return f"{kind}{code}: {message}"


class UnattendedAgent(Agent):
    def __init__(self, session, system_prompt, definitions):
        self.session = session
        super().__init__(
            model=session.model,
            api_key=session._key,
            custom_tools=definitions,
            api_base=session._url if session.protocol == "openai" else None,
            reasoning_effort=session.reasoning_effort,
            anthropic_base_url=session._url if session.protocol == "anthropic" else None,
            custom_system_prompt=system_prompt,
            is_sub_agent=True,
            retry_requests=False,
            enable_mcp=False,
        )
        self._prompt_cache_enabled = session.prompt_cache

    async def close_client(self):
        client = self._openai_client if self.use_openai else self._anthropic_client
        await client.close()

    @property
    def history(self):
        return self._openai_messages if self.use_openai else self._anthropic_messages

    def _emit_text(self, text):
        pass

    def _run_compression_pipeline(self):
        pass

    async def _check_and_compact(self):
        pass

    def _usage(self):
        return (
            self.total_input_tokens,
            self.total_output_tokens,
            self.total_cache_read_tokens,
            self.total_cache_write_tokens,
        )

    def _request_messages(self, messages):
        s = self.session
        self.before = self._usage()
        s._request_start = s.clock()
        s._inflight = True
        return messages

    async def _call_anthropic_stream(self, on_tool_block_complete=None):
        # Ordered dispatch after accounting also prevents speculative host-tool execution.
        return await super()._call_anthropic_stream(on_tool_block_complete=None)

    def _model_response_recorded(self, stop_reason, message):
        s = self.session
        usage = tuple(after - before for after, before in zip(self._usage(), self.before))
        cost, known = estimate_cost(s.model, *usage)
        s._price_known = s._price_known and known
        s._bill_call(cost)
        if self.use_openai:
            text = message.get("content") or ""
            calls = []
            for tc in message.get("tool_calls") or []:
                function = tc["function"]
                try:
                    args = json.loads(function["arguments"])
                except ValueError:
                    args = {}
                calls.append(dict(name=function["name"], input=args))
        else:
            blocks = message["content"]
            text = "".join(b["text"] for b in blocks if b["type"] == "text")
            calls = [dict(name=b["name"], input=b["input"]) for b in blocks if b["type"] == "tool_use"]
        s._model_event(stop_reason, usage, cost, text, calls)

    async def _dispatch_tool_calls(self, calls, early_executions=None):
        raise NotImplementedError("Unattended agents must supply their own tool dispatcher")
