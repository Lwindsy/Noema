"""A scriptable mock LLM server speaking both the OpenAI and Anthropic streaming protocols.

Each streamed request consumes the next "turn" from a script. A turn is a dict::

    {"text": "...", "tool_calls": [("tool_name", {...input...}), ...], "input_tokens": 1234}

or a callable ``(request_json, call_index) -> turn`` for dynamic behaviour.
Requests are validated the way the real APIs do it (every tool call must be
answered by exactly one tool result), and invalid requests get a 400.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

Turn = dict[str, Any]


def validate_openai(messages: list[dict]) -> str | None:
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            wanted = [tc["id"] for tc in m["tool_calls"]]
            got = []
            for nxt in messages[i + 1 :]:
                if nxt.get("role") != "tool":
                    break
                got.append(nxt.get("tool_call_id"))
            if sorted(got) != sorted(wanted):
                return f"tool_call ids {wanted} answered by {got}"
        if m.get("role") == "tool":
            prev = messages[i - 1] if i else {}
            if prev.get("role") not in ("assistant", "tool"):
                return "orphan tool message"
    return None


def validate_anthropic(messages: list[dict]) -> str | None:
    for i, m in enumerate(messages):
        content = m.get("content")
        if m.get("role") == "assistant" and isinstance(content, list):
            wanted = [b["id"] for b in content if b.get("type") == "tool_use"]
            if not wanted:
                continue
            nxt = messages[i + 1] if i + 1 < len(messages) else None
            if not nxt or nxt.get("role") != "user" or not isinstance(nxt.get("content"), list):
                return f"tool_use {wanted} not followed by tool_result message"
            got = [b.get("tool_use_id") for b in nxt["content"] if b.get("type") == "tool_result"]
            if sorted(got) != sorted(wanted):
                return f"tool_use ids {wanted} answered by {got}"
    return None


class MockLLM:
    def __init__(self, script: list[Turn] | Callable[[dict, int], Turn]):
        self.script = script
        self.requests: list[dict] = []
        self.protocol_errors: list[str] = []
        self.side_queries = 0
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    # ------------------------------------------------------------------ #
    @property
    def port(self) -> int:
        return self._server.server_address[1]

    @property
    def openai_base(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def anthropic_base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def start(self) -> MockLLM:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._server.shutdown()

    # ------------------------------------------------------------------ #
    def _next_turn(self, req: dict) -> Turn:
        with self._lock:
            idx = len(self.requests) - 1
            if callable(self.script):
                return self.script(req, idx)
            if idx < len(self.script):
                return self.script[idx]
            return {"text": "done"}

    def _handler(self):
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _json(self, code: int, payload: dict) -> None:
                body = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _sse(self, events: list[tuple[str | None, dict | str]]) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for name, data in events:
                    if name:
                        self.wfile.write(f"event: {name}\n".encode())
                    payload = data if isinstance(data, str) else json.dumps(data)
                    self.wfile.write(f"data: {payload}\n\n".encode())
                self.wfile.flush()

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.endswith("/chat/completions"):
                    return self._openai(req)
                if self.path.endswith("/messages"):
                    return self._anthropic(req)
                return self._json(404, {"error": "unknown path"})

            # ---------------- OpenAI ---------------- #
            def _openai(self, req: dict) -> None:
                if not req.get("stream"):
                    mock.side_queries += 1
                    return self._json(
                        200,
                        {
                            "id": "s",
                            "object": "chat.completion",
                            "created": 0,
                            "model": "mock",
                            "choices": [
                                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "[]"}}
                            ],
                            "usage": {"prompt_tokens": 7777, "completion_tokens": 333, "total_tokens": 8110},
                        },
                    )
                err = validate_openai(req["messages"])
                if err:
                    mock.protocol_errors.append(err)
                    return self._json(400, {"error": {"message": err, "type": "invalid_request_error"}})
                with mock._lock:
                    mock.requests.append(req)
                turn = mock._next_turn(req)
                n = len(mock.requests)
                delta: dict[str, Any] = {"role": "assistant"}
                if turn.get("text"):
                    delta["content"] = turn["text"]
                calls = turn.get("tool_calls") or []
                if calls:
                    delta["tool_calls"] = [
                        {
                            "index": i,
                            "id": f"call_{n}_{i}",
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                        for i, (name, args) in enumerate(calls)
                    ]
                tokens = turn.get("input_tokens", 100)
                base = {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "mock"}
                self._sse(
                    [
                        (None, {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}),
                        (
                            None,
                            {
                                **base,
                                "choices": [
                                    {"index": 0, "delta": {}, "finish_reason": "tool_calls" if calls else "stop"}
                                ],
                            },
                        ),
                        (
                            None,
                            {
                                **base,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": tokens,
                                    "completion_tokens": 10,
                                    "total_tokens": tokens + 10,
                                    "prompt_tokens_details": {"cached_tokens": turn.get("cache_read", 0)},
                                },
                            },
                        ),
                        (None, "[DONE]"),
                    ]
                )

            # ---------------- Anthropic ---------------- #
            def _anthropic(self, req: dict) -> None:
                if not req.get("stream"):
                    mock.side_queries += 1
                    return self._json(
                        200,
                        {
                            "id": "msg_s",
                            "type": "message",
                            "role": "assistant",
                            "model": "mock",
                            "content": [{"type": "text", "text": "[]"}],
                            "stop_reason": "end_turn",
                            "stop_sequence": None,
                            "usage": {"input_tokens": 7777, "output_tokens": 333},
                        },
                    )
                err = validate_anthropic(req["messages"])
                if err:
                    mock.protocol_errors.append(err)
                    return self._json(
                        400, {"type": "error", "error": {"type": "invalid_request_error", "message": err}}
                    )
                with mock._lock:
                    mock.requests.append(req)
                turn = mock._next_turn(req)
                n = len(mock.requests)
                tokens = turn.get("input_tokens", 100)
                events: list[tuple[str | None, dict | str]] = [
                    (
                        "message_start",
                        {
                            "type": "message_start",
                            "message": {
                                "id": f"msg_{n}",
                                "type": "message",
                                "role": "assistant",
                                "model": "mock",
                                "content": [],
                                "stop_reason": None,
                                "stop_sequence": None,
                                "usage": {
                                    "input_tokens": tokens,
                                    "output_tokens": 1,
                                    "cache_read_input_tokens": turn.get("cache_read", 0),
                                    "cache_creation_input_tokens": turn.get("cache_write", 0),
                                },
                            },
                        },
                    )
                ]
                idx = 0
                if turn.get("text"):
                    events += [
                        (
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {"type": "text", "text": ""},
                            },
                        ),
                        (
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "text_delta", "text": turn["text"]},
                            },
                        ),
                        ("content_block_stop", {"type": "content_block_stop", "index": idx}),
                    ]
                    idx += 1
                calls = turn.get("tool_calls") or []
                for i, (name, args) in enumerate(calls):
                    events += [
                        (
                            "content_block_start",
                            {
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": f"toolu_{n}_{i}",
                                    "name": name,
                                    "input": {},
                                },
                            },
                        ),
                        (
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": idx,
                                "delta": {"type": "input_json_delta", "partial_json": json.dumps(args)},
                            },
                        ),
                        ("content_block_stop", {"type": "content_block_stop", "index": idx}),
                    ]
                    idx += 1
                events += [
                    (
                        "message_delta",
                        {
                            "type": "message_delta",
                            "delta": {"stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None},
                            "usage": {"output_tokens": 10},
                        },
                    ),
                    ("message_stop", {"type": "message_stop"}),
                ]
                self._sse(events)

        return Handler
