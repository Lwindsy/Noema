#!/usr/bin/env python3
# Agent runtime: coordinates model inference, tool execution, permission checks, memory recall, and session persistence.
# Main flow: chat -> _chat_anthropic / _chat_openai -> _execute_tool_call -> request the model again.
# The protocols maintain separate message histories and share tool routing, budgets, and context compaction policies.
# Background skill learning waits for the next user response; session folding and cross-session memory are independent.

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import anthropic
import openai

from agents.mcp_client import McpManager
from agents.memory import MemoryPrefetch, format_memories_for_injection, start_memory_prefetch
from agents.pricing import estimate_cost
from agents.prompt import build_system_prompt
from agents.session import save_folded_session_memory, save_session
from agents.session_memory import (
    FOLD_SESSION_MEMORY_SYSTEM,
    build_anthropic_transcript,
    build_folding_user_prompt,
    build_openai_transcript,
    fallback_folded_memory,
    format_folded_memory,
    parse_folded_memory,
)
from agents.subagent import get_sub_agent_config
from agents.tools import (
    CONCURRENCY_SAFE_TOOLS,
    ToolDef,
    check_permission,
    execute_tool,
    get_active_tool_definitions,
    tool_definitions,
)
from agents.ui import (
    print_assistant_text,
    print_confirmation,
    print_cost,
    print_divider,
    print_error,
    print_info,
    print_retry,
    print_sub_agent_end,
    print_sub_agent_start,
    print_tool_call,
    print_tool_result,
    start_spinner,
    stop_spinner,
)

# Retry with exponential backoff.


# Retry only rate limits, overloads, and selected network errors, avoiding retries for application errors.
def _is_retryable(error: Exception) -> bool:
    status = getattr(error, "status_code", None) or getattr(error, "status", None)
    if status in (429, 503, 529):
        return True
    msg = str(error)
    if "overloaded" in msg or "ECONNRESET" in msg or "ETIMEDOUT" in msg:
        return True
    return False


# Replace unencodable characters so tool output and message history cannot break UTF-8 encoding.
def _safe_utf8_text(value: object) -> str:
    return str(value).encode("utf-8", errors="replace").decode("utf-8")


# Recursively sanitize message text while preserving list, tuple, and dictionary structures.
def _sanitize_for_utf8(value: Any) -> Any:
    if isinstance(value, str):
        return _safe_utf8_text(value)
    if isinstance(value, list):
        return [_sanitize_for_utf8(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_for_utf8(item) for item in value)
    if isinstance(value, dict):
        return {_sanitize_for_utf8(key): _sanitize_for_utf8(item) for key, item in value.items()}
    return value


# Retry at most max_retries times after the initial attempt; add jitter to exponential backoff to spread retries.
async def _with_retry(fn, max_retries: int = 3):
    for attempt in range(max_retries + 1):
        try:
            return await fn()
        except Exception as error:
            if attempt >= max_retries or not _is_retryable(error):
                raise
            delay = min(1000 * (2**attempt), 30000) / 1000 + (hash(str(time.time())) % 1000) / 1000
            status = getattr(error, "status_code", None) or getattr(error, "status", None)
            reason = f"HTTP {status}" if status else (getattr(error, "code", None) or "network error")
            print_retry(attempt + 1, max_retries, reason)
            await asyncio.sleep(delay)


MODEL_CONTEXT = {
    "claude-opus-4-6": 200000,
    "claude-sonnet-4-6": 200000,
    "claude-sonnet-4-20250514": 200000,
    "claude-haiku-4-5-20251001": 200000,
    "claude-opus-4-20250514": 200000,
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "deepseek-chat": 200000,
}


# Read local context-window estimates; unknown models use the default, which does not reflect live server capabilities.
def _get_context_windows(model: str) -> int:
    return MODEL_CONTEXT.get(model, 200000)


# Constants for multi-level compaction.
SNIP_THRESHOLD = 0.60
AUTO_COMPACT_THRESHOLD = 0.70
SNIP_PLACEHOLDER = "[Content snipped - re-read if needed]"
SNIPPABLE_TOOLS = {"read_file", "grep_search", "list_files", "run_shell"}
MICROCOMPACT_IDLE_S = 5 * 60  # 5 minutes

KEEP_RECENT_RESULTS = 3
TOOL_ABORTED_RESULT = "Tool execution aborted before this call ran."


# Select output budgets by model name, reserving room for Anthropic thinking requests.
def _get_max_output_tokens(model: str) -> int:
    m = model.lower()
    if "opus-4-6" in m:
        return 64000
    if "sonnet-4-6" in m:
        return 32000
    if any(x in m for x in ("opus-4", "sonnet-4", "haiku-4")):
        return 32000
    return 16384


# Convert tools to the OpenAI format.
# Convert internal Anthropic-style tool schemas to OpenAI function calling definitions.
def _to_openai_tools(tools: list[ToolDef]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


def _prompt_cache_enabled(api_base: str | None, anthropic_base_url: str | None) -> bool:
    """NOEMA_PROMPT_CACHE=1/0 forces caching on/off. By default it is on only for the official
    Anthropic API, because some Anthropic-compatible gateways reject `cache_control`."""
    raw = (os.environ.get("NOEMA_PROMPT_CACHE") or "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    if api_base:  # OpenAI-compatible: providers cache prefixes automatically, nothing to mark.
        return False
    return not anthropic_base_url or "anthropic.com" in anthropic_base_url


_EPHEMERAL = {"type": "ephemeral"}

# Model-initiated folds below this context utilization are refused unless tools keep failing
# or the same tool keeps repeating. The GAIA pilot showed the model folding at ~25% utilization
# as a "strategy reset", which added turns and cost without improving accuracy.
DEFAULT_FOLD_MIN_UTILIZATION = 0.5
FOLD_FAILURE_STREAK = 3
FOLD_REPEAT_COUNT = 4


def _fold_min_utilization() -> float:
    raw = (os.environ.get("NOEMA_FOLD_MIN_UTILIZATION") or "").strip()
    try:
        return max(0.0, float(raw)) if raw else DEFAULT_FOLD_MIN_UTILIZATION
    except ValueError:
        return DEFAULT_FOLD_MIN_UTILIZATION


def _apply_anthropic_cache_breakpoints(params: dict) -> None:
    """Mark tools, system and the newest stored history block as cache breakpoints (3 of 4).

    The next request's breakpoint lands a few blocks later; its 20-position lookback finds this
    one, so the whole previous prefix is read from cache instead of re-billed at full price.
    Only copies of the request payload are modified, never the stored history.
    """
    tools = params.get("tools") or []
    if tools:
        params["tools"] = tools[:-1] + [{**tools[-1], "cache_control": _EPHEMERAL}]
    system = params.get("system")
    if isinstance(system, str) and system:
        params["system"] = [{"type": "text", "text": system, "cache_control": _EPHEMERAL}]
    messages = list(params.get("messages") or [])
    if messages:
        last = dict(messages[-1])
        content = last.get("content")
        if isinstance(content, str) and content:
            last["content"] = [{"type": "text", "text": content, "cache_control": _EPHEMERAL}]
        elif isinstance(content, list) and content:
            last["content"] = content[:-1] + [{**content[-1], "cache_control": _EPHEMERAL}]
        messages[-1] = last
        params["messages"] = messages


def _with_runtime_guidance(messages: list, guidance: str, *, openai_format: bool) -> list:
    """Return a copy of ``messages`` with per-turn runtime guidance appended to the tail."""
    if not guidance or not messages:
        return messages
    messages = list(messages)
    last = dict(messages[-1])
    if openai_format:
        if last.get("role") == "user" and isinstance(last.get("content"), str):
            last["content"] = last["content"] + "\n\n" + guidance
            messages[-1] = last
        else:
            messages.append({"role": "user", "content": guidance})
        return messages
    if last.get("role") != "user":
        return messages
    content = last.get("content")
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
    last["content"] = blocks + [{"type": "text", "text": guidance}]
    messages[-1] = last
    return messages


# Store protocol clients, tools, message history, and runtime state for one session.
class Agent:
    # Initialize independent session state, choose the protocol based on api_base, and reserve context space for output.
    def __init__(
        self,
        *,
        permission_mode: str = "default",
        model: str = "deepseek-chat",
        api_base: str | None = None,
        reasoning_effort: str | None = None,
        anthropic_base_url: str | None = None,
        api_key: str | None = None,
        thinking: bool = False,
        max_cost_usd: float | None = None,
        max_turns: int | None = None,
        confirm_fn: Callable[[str], Awaitable[bool]] | None = None,
        custom_system_prompt: str | None = None,
        custom_tools: list[ToolDef] | None = None,
        is_sub_agent: bool = False,
        retry_requests: bool = True,
        enable_mcp: bool = True,
    ):
        self.permission_mode = permission_mode
        self.thinking = thinking
        self.model = model
        self.use_openai = bool(api_base)
        self._openai_reasoning = {} if reasoning_effort is None else {"reasoning_effort": reasoning_effort}
        self._api_key = api_key
        self._anthropic_base_url = anthropic_base_url
        self.is_sub_agent = is_sub_agent
        self._retry_requests = retry_requests
        self.tools = custom_tools or tool_definitions
        self.max_cost_usd = max_cost_usd
        self.max_turns = max_turns
        self.confirm_fn = confirm_fn
        self._custom_system_prompt = custom_system_prompt
        self.effective_window = _get_context_windows(model) - 20000
        self.session_id = uuid.uuid4().hex[:8]
        self.session_start_time = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        self.total_input_tokens = 0
        self.total_output_tokens = 0
        # Subsets of total_input_tokens served from / written to the provider's prompt cache.
        self.total_cache_read_tokens = 0
        self.total_cache_write_tokens = 0
        # Cumulative per-tool call counts; message history cannot be used for this because
        # folding replaces it.
        self.tool_call_counts: dict[str, int] = {}
        self.fold_refusals = 0
        self._skip_fold_outcome = False
        self._runtime_guidance = ""
        self._prompt_cache_enabled = _prompt_cache_enabled(api_base, anthropic_base_url)
        self.last_input_token_count = 0
        self.current_turns = 0
        self.last_api_call_time = 0

        self._aborted = False
        # Store the asynchronous task.
        self._current_task: asyncio.Task | None = None
        # Permission allowlist.
        self._confirmed_paths: set[str] = set()

        # Plan mode state variables.
        self._pre_plan_mode: str | None = None
        self._plan_file_path: str | None = None
        self._plan_approval_fn: Callable[[str], Awaitable[dict]] | None = None
        self._context_cleared: bool = False

        # Thinking mode.
        self._thinking_mode = self._resolve_thinking_mode()

        # Subagent output buffer.
        self._output_buffer: list[str] | None = None
        self._turn_output_buffer: list[str] | None = None

        # Read before editing.
        # Record the mtime last seen by read_file; the tool layer prevents overwriting unread or subsequently changed files.
        self._read_file_state: dict[str, float] = {}

        # MCP integration.
        self._mcp_manager = McpManager() if enable_mcp else None
        self._mcp_initialized = False

        # Memory recall.
        # Track memory already surfaced by the agent.
        self._already_surfaced_memories: set[str] = set()
        # Bytes consumed by memory in this session.
        self._session_memory_bytes = 0

        # Separate protocol-specific message histories.
        # The protocols use different tool-message structures, so their histories cannot be mixed or concatenated directly.
        self._anthropic_messages: list[str] = []
        self._openai_messages: list[str] = []
        self._last_retrieved_skill_reference: dict[str, Any] | None = None
        self._last_retrieved_skill_hits: list[dict[str, Any]] = []
        # Stage the previous exchange until the next user response, reducing learning based solely on the assistant's answer.
        self._pending_skill_extraction_window: dict[str, Any] | None = None
        self._background_skill_tasks: set[asyncio.Task] = set()
        # Session folding audits and context-pressure signals do not automatically become cross-session long-term memory.
        self._folded_session_memories: list[dict[str, Any]] = []
        self._fold_last_time: float = 0.0
        self._fold_count: int = 0
        self._tool_error_streak: int = 0
        self._same_tool_repeat_count: int = 0
        self._last_tool_name: str = ""

        # Build the system prompt.
        self._base_system_prompt = custom_system_prompt or build_system_prompt()

        if self.permission_mode == "plan":
            self._plan_file_path = self._generate_plan_file_path()
            self._system_prompt = self._base_system_prompt + self._build_plan_mode_prompt()
        else:
            self._system_prompt = self._base_system_prompt

        # Initialize model clients.
        if self.use_openai:
            self._openai_client = openai.AsyncOpenAI(
                base_url=api_base, api_key=api_key, **({} if retry_requests else {"max_retries": 0})
            )
            self._anthropic_client = None
            self._openai_messages.append({"role": "system", "content": self._system_prompt})
        else:
            kwargs: dict[str, Any] = {}
            if not retry_requests:
                kwargs["max_retries"] = 0
            if api_key:
                kwargs["api_key"] = api_key
            if anthropic_base_url:
                kwargs["base_url"] = anthropic_base_url
            self._anthropic_client = anthropic.AsyncAnthropic(**kwargs)
            self._openai_client = None

        self._refresh_runtime_system_prompt()

    # Determine the model's thinking mode.
    # Combine the user toggle and model capabilities to select thinking parameters for later requests.
    def _resolve_thinking_mode(self) -> str:
        if not self.thinking:
            return "disabled"
        if not self._model_supports_thinking():
            return "disabled"

        if self._model_supports_adaptive_thinking():
            return "adaptive"
        return "enabled"

    # Infer capabilities from the model name; this heuristic does not probe the server.
    def _model_supports_thinking(self) -> bool:
        m = self.model.lower()
        if "claude-3-" in m or "3-5-" in m or "3-7-" in m:
            return False
        if "claude" in m and any(x in m for x in ("opus", "sonnet", "haiku")):
            return True
        return False

    # Identify models allowed to use adaptive thinking by local rules.
    def _model_supports_adaptive_thinking(self) -> bool:
        m = self.model.lower()
        return "opus-4-6" in m or "sonnet-4-6" in m

    # Generate an absolute Markdown path for the AI plan.
    # Allocate a dedicated plan file for this session, used by the plan-mode write exception.
    def _generate_plan_file_path(self) -> str:
        d = Path.home() / ".noema" / "plans"
        d.mkdir(parents=True, exist_ok=True)
        return str(d / f"plan-{self.session_id}.md")

    # Build plan-mode constraints and the plan path; permission checks still enforce tool access.
    def _build_plan_mode_prompt(self) -> str:
        return f"""

    # Plan Mode Active

    Plan mode is active. You MUST NOT make any edits (except the plan file below), run non-readonly tools, or make any changes to the system.

    ## Plan File: {self._plan_file_path}
    Write your plan incrementally to this file using write_file or edit_file. This is the ONLY file you are allowed to edit.

    ## Workflow
    1. **Explore**: Read code to understand the task. Use read_file, list_files, grep_search.
    2. **Design**: Design your implementation approach. Use the agent tool with type="plan" if the task is complex.
    3. **Write Plan**: Write a structured plan to the plan file including:
       - **Context**: Why this change is needed
       - **Steps**: Implementation steps with critical file paths
       - **Verification**: How to test the changes
    4. **Exit**: Call exit_plan_mode when your plan is ready for user review.

    IMPORTANT: When your plan is complete, you MUST call exit_plan_mode. Do NOT ask the user to approve — exit_plan_mode handles that."""

    # Track whether the main conversation task is running; background learning tasks are tracked separately.
    # This reflects only the main conversation task, excluding background skill tasks.
    @property
    def is_processing(self) -> bool:
        return self._current_task is not None and not self._current_task.done()

    # Build an Anthropic/OpenAI-compatible sideQuery callable for memory recall.
    # Create short requests outside the main history for memory filtering, skill learning, and folding.
    def _build_side_query(self, *, max_tokens: int = 256):
        # Auxiliary requests use only the explicit system prompt and user input, without the main tools or full history.
        if self._anthropic_client:
            client = self._anthropic_client
            model = self.model

            # Join auxiliary Anthropic text blocks; log diagnostics for empty responses.
            async def _sq(system: str, user_message: str) -> str:

                resp = await client.messages.create(
                    model=model,
                    max_tokens=max(1, int(max_tokens)),
                    system=system,
                    messages=[{"role": "user", "content": user_message}],
                )
                self._record_side_usage(getattr(resp, "usage", None), anthropic=True)
                text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
                if not text.strip():
                    block_types = [str(getattr(b, "type", "")) for b in getattr(resp, "content", [])]
                    logging.warning(
                        "side_query returned empty Anthropic-compatible response: model=%s stop_reason=%s content_block_types=%s",
                        getattr(resp, "model", model),
                        getattr(resp, "stop_reason", ""),
                        block_types,
                    )
                return text

            return _sq
        if self._openai_client:
            client = self._openai_client
            model = self.model

            # Extract text from the first OpenAI choice, handling missing choices or empty content.
            async def _sq_openai(system: str, user_message: str) -> str:
                resp = await client.chat.completions.create(
                    model=model,
                    **self._openai_reasoning,
                    max_tokens=max(1, int(max_tokens)),
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user_message},
                    ],
                )
                self._record_side_usage(getattr(resp, "usage", None), anthropic=False)
                if not resp.choices:
                    logging.warning("side_query returned no OpenAI-compatible choices: model=%s", model)
                    return ""
                choice = resp.choices[0]
                content = choice.message.content or ""
                if not content.strip():
                    logging.warning(
                        "side_query returned empty OpenAI-compatible response: model=%s finish_reason=%s message=%s",
                        model,
                        getattr(choice, "finish_reason", ""),
                        choice.message,
                    )
                return content

            return _sq_openai
        return None

    # Cancel the asynchronous task (abort).
    # Mark the turn aborted and cancel its main task; chat cleanup handles cancellation.
    def abort(self) -> None:
        self._aborted = True
        if self._current_task and not self._current_task.done():
            self._current_task.cancel()

    # Inject the interaction layer's confirmation callback so the runtime need not depend directly on the REPL.
    def set_confirm_fn(self, fn: Callable[[str], Awaitable[bool]]) -> None:
        self.confirm_fn = fn

    # Register the plan-approval callback used by exit_plan_mode.
    def set_plan_approval_fn(self, fn: Callable[[str], Awaitable[dict]]) -> None:
        self._plan_approval_fn = fn

    # Toggle plan mode while preserving the previous state.
    def toggle_plan_mode(self) -> str:
        """Toggle plan mode while preserving state.

        1. When leaving plan mode, restore self.permission_mode from self._pre_plan_mode or "default". Clear the saved mode and plan path, then restore the base system prompt. If using OpenAI, synchronize the initial system message. Print the exit notice and return the restored mode.

        2. When entering plan mode, save the current permission mode, switch to "plan", allocate a dedicated plan file, and append _build_plan_mode_prompt() to request a structured plan without execution. Synchronize OpenAI's system message if applicable, print the entry notice and plan path, and return "plan"."""
        if self.permission_mode == "plan":
            self.permission_mode = self._pre_plan_mode or "default"
            self._pre_plan_mode = None
            self._plan_file_path = None
            self._system_prompt = self._base_system_prompt
            if self.use_openai and self._openai_messages:
                self._openai_messages[0]["content"] = self._system_prompt
            print_info(f"Exited plan mode -> {self.permission_mode} mode")
            return self.permission_mode
        else:
            self._pre_plan_mode = self.permission_mode
            self.permission_mode = "plan"
            self._plan_file_path = self._generate_plan_file_path()
            self._system_prompt = self._base_system_prompt + self._build_plan_mode_prompt()
            print_info(f"Entered plan mode. Plan file: {self._plan_file_path}")
            return "plan"

    # Expose accumulated token usage for operations such as merging subagent costs.
    def get_token_usage(self) -> dict:
        return {"input": self.total_input_tokens, "output": self.total_output_tokens}

    # Main entry point.

    # Coordinate a turn: connect MCP as needed, retrieve skills, run the protocol loop, save, and schedule background tasks.
    # Keep original input separate from retrieval-augmented input so runtime additions do not become preference evidence.
    async def chat(self, user_message: str) -> None:
        # Lazily initialize MCP services on the first chat.
        if self._mcp_manager is not None and not self._mcp_initialized and not self.is_sub_agent:
            self._mcp_initialized = True
            try:
                await self._mcp_manager.load_and_connect()
                mcp_defs = self._mcp_manager.get_tool_definitions()
                if mcp_defs:
                    self.tools = self.tools + mcp_defs
            except Exception as e:
                print_error(f"MCP init failed: {e}")

        original_user_message = _safe_utf8_text(user_message)
        ready_skill_extraction_window: dict[str, Any] | None = None
        self._last_retrieved_skill_reference = None
        self._last_retrieved_skill_hits = []
        if not self.is_sub_agent:
            # Use the original input as feedback for the previous turn before injecting retrieved skills.
            ready_skill_extraction_window = self._pop_pending_skill_extraction_window(original_user_message)
            user_message, self._last_retrieved_skill_reference = self._augment_user_message_with_skill_context(
                original_user_message
            )

        self._aborted = False
        self._turn_output_buffer = []
        coro = self._chat_openai(user_message) if self.use_openai else self._chat_anthropic(user_message)
        self._current_task = asyncio.create_task(coro)
        try:
            await self._current_task
        except asyncio.CancelledError:
            self._aborted = True

        finally:
            self._current_task = None
        assistant_text = "".join(self._turn_output_buffer or []).strip()
        self._turn_output_buffer = None
        # Schedule learning after the main response; incomplete aborted turns do not create new learning windows.
        if not self.is_sub_agent and not self._aborted:
            self._schedule_background_skill_task(self._run_skill_usage_tracking(original_user_message, assistant_text))
            if ready_skill_extraction_window:
                self._schedule_background_skill_task(self._run_online_skill_evolution(ready_skill_extraction_window))
            self._set_pending_skill_extraction_window(
                original_user_message=original_user_message,
                assistant_text=assistant_text,
                retrieved_reference=self._last_retrieved_skill_reference,
            )
        if not self.is_sub_agent:
            print_divider()
            self._auto_save()

    # Run one exchange, collect its model output, and return its token usage.
    # Temporarily buffer subtask output, then return the text and token-usage delta.
    async def run_once(self, prompt: str) -> None:
        self._output_buffer = []
        prev_in = self.total_input_tokens
        prev_out = self.total_output_tokens
        await self.chat(prompt)
        text = "".join(self._output_buffer)
        self._output_buffer = None
        return {
            "text": text,
            "tokens": {"input": self.total_input_tokens - prev_in, "output": self.total_output_tokens - prev_out},
        }

    # Handle model output centrally according to whether output collection is enabled,
    # storing text in a buffer or printing it directly to the terminal.
    # Maintain both turn and subagent buffers; only normal main sessions print directly to the terminal.
    def _emit_text(self, text: str) -> None:
        text = _safe_utf8_text(text)
        if self._turn_output_buffer is not None:
            self._turn_output_buffer.append(text)
        if self._output_buffer is not None:
            self._output_buffer.append(text)
        else:
            print_assistant_text(text)

    # Turn context utilization, repeated tools, and failures into guidance for proactive context folding.
    def _build_fold_guidance_section(self) -> str:
        if self._custom_system_prompt is not None:
            return ""
        utilization = self.last_input_token_count / self.effective_window if self.effective_window else 0.0
        last_fold = "never" if not self._fold_last_time else f"{int((time.time() - self._fold_last_time) / 60)}m ago"
        return (
            "\n\n# Runtime Fold Guidance\n"
            f"- Current context utilization: {utilization:.0%}\n"
            f"- Recent tool error streak: {self._tool_error_streak}\n"
            f"- Same tool repeat count: {self._same_tool_repeat_count}\n"
            f"- Last fold: {last_fold}\n"
            f"- Call `compact_context` only when context utilization is at least {_fold_min_utilization():.0%}, "
            f"after {FOLD_FAILURE_STREAK}+ consecutive tool failures, or after repeating the same tool "
            f"{FOLD_REPEAT_COUNT}+ times without progress. Otherwise the request is refused; keep working.\n"
            "- If you folded very recently and the next step is clear, prefer continuing rather than folding again.\n"
        )

    # Rebuild the main session's dynamic prompt and synchronize the OpenAI system message.
    def _refresh_runtime_system_prompt(self) -> None:
        if self._custom_system_prompt is not None:
            return
        self._base_system_prompt = build_system_prompt()
        if self.permission_mode == "plan":
            self._system_prompt = self._base_system_prompt + self._build_plan_mode_prompt()
        else:
            self._system_prompt = self._base_system_prompt
        # Per-turn guidance (utilization, error streaks) changes every request. Keeping it out of
        # the system prompt keeps the cached prefix (tools -> system -> history) byte-stable;
        # it is appended to the tail of each request instead, see _with_runtime_guidance.
        self._runtime_guidance = self._build_fold_guidance_section().strip()
        if self.use_openai and self._openai_messages:
            self._openai_messages[0]["content"] = self._system_prompt

    # Update consecutive-error and repeated-tool counters as context-folding signals.
    def _record_tool_outcome(self, tool_name: str, success: bool) -> None:
        if tool_name == "compact_context" and self._skip_fold_outcome:
            # A refused fold is neither progress nor a tool failure.
            self._skip_fold_outcome = False
            return
        if tool_name == self._last_tool_name:
            self._same_tool_repeat_count += 1
        else:
            self._same_tool_repeat_count = 1
        self._last_tool_name = tool_name
        if success:
            self._tool_error_streak = 0
        else:
            self._tool_error_streak += 1

    # Record fold time and count, then clear pre-fold error and repetition counters.
    def _record_fold_event(self) -> None:
        self._fold_last_time = time.time()
        self._fold_count += 1
        self._tool_error_streak = 0
        self._same_tool_repeat_count = 0
        self._last_tool_name = ""

    # Estimate tool failures from output markers; this is a runtime signal, not strict exception classification.
    def _looks_like_tool_failure(self, tool_name: str, raw: str, result: str) -> bool:
        text = f"{raw}\n{result}".lower()
        if any(marker in text for marker in ("error", "denied", "timed out", "timeout")):
            return True
        if tool_name == "compact_context" and "no context compaction" in text:
            return True
        return False

    # Append retrieved skill summaries and save hit metadata; preserve the original input if retrieval fails.
    def _augment_user_message_with_skill_context(self, user_message: str) -> tuple[str, dict[str, Any] | None]:
        try:
            from .skills import format_retrieved_skill_context

            context, top_ref = format_retrieved_skill_context(user_message, limit=3)
        except Exception:
            return user_message, None
        if top_ref and isinstance(top_ref.get("all_hits"), list):
            self._last_retrieved_skill_hits = list(top_ref.get("all_hits") or [])
        if not context.strip():
            return user_message, top_ref
        return f"{user_message}\n\n{context}", top_ref

    # Strip automatically appended retrieved_skills blocks to avoid learning from repeated system injections.
    def _strip_runtime_injections(self, text: str) -> str:
        return re.sub(r"\n*<retrieved_skills>.*?</retrieved_skills>\s*", "", str(text or ""), flags=re.DOTALL).strip()

    # Extract conversation text across both protocols, excluding tool blocks and automatic skill injections.
    def _message_text(self, msg: dict[str, Any]) -> str:
        content = msg.get("content")
        if isinstance(content, str):
            return self._strip_runtime_injections(content)
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        parts.append(str(block.get("text") or ""))
                    elif "content" in block and block.get("type") not in {"tool_result", "tool_use"}:
                        parts.append(str(block.get("content") or ""))
            return self._strip_runtime_injections("\n".join(parts))
        return ""

    # Take the recent user
    # and assistant text window for skill extraction on the next turn.
    def _recent_dialog_messages(self, *, max_messages: int = 8) -> list[dict[str, str]]:
        raw_messages = self._openai_messages if self.use_openai else self._anthropic_messages
        out: list[dict[str, str]] = []
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").strip().lower()
            if role not in {"user", "assistant"}:
                continue
            text = self._message_text(msg)
            if text:
                out.append({"role": role, "content": text})
        return out[-max(2, int(max_messages)) :]

    # Decide skill-write permissions by mode; normal interactive mode may use terminal confirmation.
    async def _confirm_online_skill_write(self, summary: str) -> bool:
        if self.permission_mode in {"bypassPermissions", "acceptEdits"}:
            return True
        if self.permission_mode in {"plan", "dontAsk"}:
            return False
        if self.confirm_fn is None:
            return False
        print_confirmation(summary)
        try:
            return bool(await self.confirm_fn(summary))
        except Exception:
            return False

    # Background tasks avoid terminal input and approve skill writes only in modes that automatically allow edits.
    async def _confirm_background_online_skill_write(self, summary: str) -> bool:
        return self.permission_mode in {"bypassPermissions", "acceptEdits"}

    # Read the evolution toggle; enable it by default and disable it only for explicit false values.
    def _online_evolution_enabled(self) -> bool:
        raw = os.environ.get("NOEMA_AUTO_SKILL_EVOLUTION", "1").strip().lower()
        return raw not in {"0", "false", "no", "off"}

    # Track background coroutines and collect results; close unscheduled coroutines in plan mode to avoid leaks.
    def _schedule_background_skill_task(self, coro) -> None:
        if self.permission_mode == "plan":
            try:
                coro.close()
            except Exception:
                pass
            return
        task = asyncio.create_task(coro)
        self._background_skill_tasks.add(task)

        # Release completed tasks and retrieve exceptions to prevent unhandled-exception warnings in terminal output.
        def _done(done_task: asyncio.Task) -> None:
            self._background_skill_tasks.discard(done_task)
            try:
                done_task.result()
            except Exception:
                pass

        task.add_done_callback(_done)

    # Wait for outstanding background tasks; one task's failure does not stop the others from finishing.
    async def drain_background_skill_tasks(self) -> None:
        tasks = [task for task in self._background_skill_tasks if not task.done()]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    # Pop the previous learning window, append current user feedback, and clear the pending slot.
    def _pop_pending_skill_extraction_window(self, next_user_feedback: str) -> dict[str, Any] | None:
        pending = self._pending_skill_extraction_window
        self._pending_skill_extraction_window = None
        if not pending:
            return None
        messages = list(pending.get("messages") or [])
        feedback = _safe_utf8_text(next_user_feedback).strip()
        if feedback:
            messages.append({"role": "user", "content": feedback})
        pending["messages"] = messages[-10:]
        pending["next_user_feedback"] = feedback
        return pending

    # Stage learning only for a valid exchange, then wait for the next response before deciding what to retain.
    def _set_pending_skill_extraction_window(
        self,
        *,
        original_user_message: str,
        assistant_text: str,
        retrieved_reference: dict[str, Any] | None,
    ) -> None:
        if not original_user_message.strip() or not assistant_text.strip():
            return
        self._pending_skill_extraction_window = {
            "messages": self._recent_dialog_messages(max_messages=8),
            "latest_user": original_user_message,
            "latest_assistant": assistant_text,
            "retrieved_reference": self._compact_retrieved_reference(retrieved_reference),
            "session_id": self.session_id,
        }

    # Keep only the first skill's identity and remove all_hits to bound learning-request size.
    def _compact_retrieved_reference(self, ref: dict[str, Any] | None) -> dict[str, Any] | None:
        if not ref:
            return None
        return {k: v for k, v in ref.items() if k != "all_hits"}

    # Run online extraction and maintenance; refresh available skills after a successful addition or merge.
    async def _run_online_skill_evolution(self, window: dict[str, Any], *, interactive_confirm: bool = False) -> None:
        if not self._online_evolution_enabled() or self.permission_mode == "plan":
            return
        messages = list(window.get("messages") or [])
        if not messages:
            return

        side_query = self._build_side_query(max_tokens=2200)
        if side_query is None:
            return

        try:
            from .online_skill_evolution import online_ingest
        except Exception:
            return

        result = await online_ingest(
            messages=messages,
            side_query=side_query,
            retrieved_reference=window.get("retrieved_reference") or None,
            hint=str(window.get("hint") or ""),
            confirm_write=self._confirm_online_skill_write
            if interactive_confirm
            else self._confirm_background_online_skill_write,
            target=os.environ.get("NOEMA_AUTO_SKILL_TARGET", "project"),
        )
        if result.get("ok"):
            if result.get("action") in {"add", "merge"}:
                self._refresh_runtime_system_prompt()
                print_info(f"Online skill {result.get('action')}: {result.get('skill')}")
        elif result.get("action") not in {"add_denied", "merge_denied"}:
            print_error(f"Online skill evolution failed: {result.get('error') or result}")

    # Evaluate retrieval relevance and actual use, then feed the results into statistics and pruning.
    async def _run_skill_usage_tracking(self, original_user_message: str, assistant_text: str) -> None:
        if not self._online_evolution_enabled() or self.permission_mode == "plan":
            return
        hits = list(self._last_retrieved_skill_hits or [])
        if not hits or not assistant_text.strip():
            return
        side_query = self._build_side_query(max_tokens=700)
        try:
            from .online_skill_evolution import judge_retrieved_skill_usage
            from .skills import record_usage_judgments

            judgments = await judge_retrieved_skill_usage(
                hits=hits,
                user_message=original_user_message,
                assistant_text=assistant_text,
                side_query=side_query,
            )
            result = record_usage_judgments(judgments)
            if result.get("pruned"):
                self._refresh_runtime_system_prompt()
        except Exception:
            return

    # Manually learn from the pending window using the interactive write-confirmation path.
    async def extract_now(self, hint: str = "") -> dict[str, Any]:
        pending = self._pending_skill_extraction_window
        if not pending:
            return {"ok": False, "error": "no pending online skill extraction window"}
        window = dict(pending)
        window["hint"] = hint
        await self._run_online_skill_evolution(window, interactive_confirm=True)
        self._pending_skill_extraction_window = None
        return {"ok": True}

    # Clear messages, learning windows, and counters; retain the initial system message in OpenAI history.
    def clear_history(self) -> None:
        self._anthropic_messages = []
        self._openai_messages = []
        self._pending_skill_extraction_window = None
        self._last_retrieved_skill_reference = None
        self._last_retrieved_skill_hits = []
        self._fold_last_time = 0.0
        self._fold_count = 0
        self._tool_error_streak = 0
        self._same_tool_repeat_count = 0
        self._last_tool_name = ""
        if self.use_openai:
            self._openai_messages.append({"role": "system", "content": self._system_prompt})
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_cache_read_tokens = 0
        self.total_cache_write_tokens = 0
        self.last_input_token_count = 0
        print_info("Conversation cleared.")

    # Display accumulated tokens, estimated cost at fixed rates, and configured budget limits.
    def show_cost(self):
        total = self._get_current_cost_usd()
        budget_info = f" / ${self.max_cost_usd} budget" if self.max_cost_usd else ""
        turn_info = f" | Turns: {self.current_turns}/{self.max_turns}" if self.max_turns else ""
        print_info(
            f"Tokens: {self.total_input_tokens} in / {self.total_output_tokens} out\n  Estimated cost: ${total:.4f}{budget_info}{turn_info}"
        )

    # Get the current cost.
    # Estimate cost using fixed input/output prices from the code, without querying live model pricing.
    def _get_current_cost_usd(self) -> float:
        return self._cost_estimate()[0]

    def _cost_estimate(self) -> tuple[float, bool]:
        return estimate_cost(
            self.model,
            self.total_input_tokens,
            self.total_output_tokens,
            self.total_cache_read_tokens,
            self.total_cache_write_tokens,
        )

    def _print_cost(self) -> None:
        cost, priced = self._cost_estimate()
        print_cost(self.total_input_tokens, self.total_output_tokens, cost, priced, self.total_cache_read_tokens)

    def _record_side_usage(self, usage: Any, *, anthropic: bool) -> None:
        """Side queries (fold summaries, memory selection) are billed too, so count them."""
        if usage is None:
            return
        if anthropic:
            cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
            cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
            self.total_input_tokens += (getattr(usage, "input_tokens", 0) or 0) + cache_read + cache_write
            self.total_cache_read_tokens += cache_read
            self.total_cache_write_tokens += cache_write
            self.total_output_tokens += getattr(usage, "output_tokens", 0) or 0
        else:
            self.total_input_tokens += getattr(usage, "prompt_tokens", 0) or 0
            self.total_output_tokens += getattr(usage, "completion_tokens", 0) or 0
            details = getattr(usage, "prompt_tokens_details", None)
            self.total_cache_read_tokens += (
                getattr(details, "cached_tokens", 0) or getattr(usage, "prompt_cache_hit_tokens", 0) or 0
            )

    async def aclose(self) -> None:
        """Finish background work and shut MCP servers down while the event loop still runs."""
        await self.drain_background_skill_tasks()
        try:
            if self._mcp_manager is not None:
                await self._mcp_manager.disconnect_all()
        except Exception:
            pass

    # Check the budget.
    # Check accumulated cost and tool-call rounds; return a structured result shared by both protocol loops.
    def _check_budget(self) -> dict:
        if self.max_cost_usd is not None and self._get_current_cost_usd() >= self.max_cost_usd:
            return {
                "exceeded": True,
                "reason": f"Cost limit reached (${self._get_current_cost_usd():.4f} >= ${self.max_cost_usd})",
            }
        if self.max_turns is not None and self.current_turns >= self.max_turns:
            return {"exceeded": True, "reason": f"Turn limit reached ({self.current_turns} >= {self.max_turns})"}
        return {"exceeded": False}

    # Compact the session.
    # Handle manual compaction; with insufficient history, report that fact without rewriting messages.
    async def compact(self) -> None:
        compacted = await self._compact_conversation(trigger="manual")
        if not compacted:
            print_info("Nothing to compact yet.")

    # Restore session data.
    # Restore protocol history and folds, sanitize encoding, and repair Anthropic tool pairs; cost is not restored here.
    def restore_session(self, data: dict) -> None:
        if data.get("anthropicMessages"):
            self._anthropic_messages = self._normalize_anthropic_messages(_sanitize_for_utf8(data["anthropicMessages"]))
        if data.get("openaiMessages"):
            self._openai_messages = _sanitize_for_utf8(data["openaiMessages"])
        if isinstance(data.get("foldedSessionMemories"), list):
            self._folded_session_memories = _sanitize_for_utf8(data["foldedSessionMemories"])
        print_info(f"Session restored ({self._get_message_count()} messages).")

    # Normalize Anthropic history, correct roles, and discard invalid tool-call messages.
    # Fix historical tool_use roles and discard calls without complete, immediately adjacent tool_result messages.
    def _normalize_anthropic_messages(self, messages: list[dict]) -> list[dict]:
        role_normalized = []
        for msg in messages:
            copied = dict(msg)
            content = copied.get("content")
            if copied.get("role") == "user" and isinstance(content, list):
                if any(isinstance(block, dict) and block.get("type") == "tool_use" for block in content):
                    copied["role"] = "assistant"
            role_normalized.append(copied)

        normalized = []
        i = 0
        while i < len(role_normalized):
            msg = role_normalized[i]
            tool_use_ids = self._anthropic_tool_use_ids(msg)
            if not tool_use_ids:
                normalized.append(msg)
                i += 1
                continue

            next_msg = role_normalized[i + 1] if i + 1 < len(role_normalized) else None
            result_ids = self._anthropic_tool_result_ids(next_msg) if next_msg else set()
            # An assistant message may call several tools; retain the pair only when the adjacent results cover every id.
            if tool_use_ids.issubset(result_ids):
                normalized.append(msg)
                normalized.append(next_msg)
                i += 2
                continue

            i += 1
        return normalized

    # Collect tool-call ids only from assistant content blocks to validate restored message pairs.
    @staticmethod
    def _anthropic_tool_use_ids(msg: dict | None) -> set[str]:
        if not msg or msg.get("role") != "assistant" or not isinstance(msg.get("content"), list):
            return set()
        return {
            block.get("id")
            for block in msg["content"]
            if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("id")
        }

    # Collect tool_use_id only from user content blocks, matching Anthropic's tool-result format.
    @staticmethod
    def _anthropic_tool_result_ids(msg: dict | None) -> set[str]:
        if not msg or msg.get("role") != "user" or not isinstance(msg.get("content"), list):
            return set()
        return {
            block.get("tool_use_id")
            for block in msg["content"]
            if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("tool_use_id")
        }

    # Count history messages for the current protocol and write session-list metadata.
    def _get_message_count(self) -> int:
        return len(self._openai_messages) if self.use_openai else len(self._anthropic_messages)

    # Save protocol history, fold records, and display metadata; persistence failures do not interrupt chat.
    def _auto_save(self) -> None:
        try:
            save_session(
                self.session_id,
                {
                    "metadata": {
                        "id": self.session_id,
                        "model": self.model,
                        "cwd": str(Path.cwd()),
                        "startTime": self.session_start_time,
                        "messageCount": self._get_message_count(),
                    },
                    "anthropicMessages": _sanitize_for_utf8(self._anthropic_messages) if not self.use_openai else None,
                    "openaiMessages": _sanitize_for_utf8(self._openai_messages) if self.use_openai else None,
                    "foldedSessionMemories": _sanitize_for_utf8(self._folded_session_memories),
                },
            )
        except Exception:
            pass

    # Automatic compaction.
    # Estimate context pressure from the latest API input-token count and fold automatically above the threshold.
    async def _check_and_compact(self) -> None:
        if self.last_input_token_count > self.effective_window * AUTO_COMPACT_THRESHOLD:
            print_info("Context window filling up, compacting conversation...")
            await self._compact_conversation(trigger="auto")

    # Dispatch structured folding by protocol and return whether history was actually rewritten.
    async def _compact_conversation(self, *, trigger: str = "manual") -> bool:
        if self.use_openai:
            compacted = await self._compact_openai(trigger=trigger)
        else:
            compacted = await self._compact_anthropic(trigger=trigger)
        if compacted:
            print_info("Conversation compacted.")
        return compacted

    # Convert nonempty history into structured memory and replace it with one new user message.
    async def _compact_anthropic(self, *, trigger: str) -> bool:
        if len(self._anthropic_messages) < 4:
            return False

        transcript = build_anthropic_transcript(_sanitize_for_utf8(self._anthropic_messages))
        if not transcript.strip():
            return False
        memory = await self._generate_folded_session_memory(transcript)
        self._record_folded_session_memory(trigger, memory)
        self._record_fold_event()
        # Anthropic passes system prompts separately, so the replacement history needs only the folded-state user message.
        self._anthropic_messages = [{"role": "user", "content": format_folded_memory(memory)}]
        self.last_input_token_count = 0
        self._refresh_runtime_system_prompt()
        return True

    # Keep the system message and replace the remaining history with structured session memory.
    async def _compact_openai(self, *, trigger: str) -> bool:
        if len(self._openai_messages) < 4:
            return False
        # OpenAI includes its system prompt in messages, so folding must preserve the initial system position.
        system_msg = self._openai_messages[0]
        transcript = build_openai_transcript(_sanitize_for_utf8(self._openai_messages))
        if not transcript.strip():
            return False
        memory = await self._generate_folded_session_memory(transcript)
        self._record_folded_session_memory(trigger, memory)
        self._record_fold_event()
        self._openai_messages = [
            system_msg,
            {"role": "user", "content": format_folded_memory(memory)},
        ]
        self.last_input_token_count = 0
        self._refresh_runtime_system_prompt()
        return True

    # Prefer structured memory from an auxiliary model; fall back to a truncated transcript if unavailable or invalid.
    async def _generate_folded_session_memory(self, transcript: str) -> dict[str, Any]:
        side_query = self._build_side_query(max_tokens=6000)
        if side_query is None:
            return fallback_folded_memory(transcript)
        try:
            raw = await side_query(FOLD_SESSION_MEMORY_SYSTEM, build_folding_user_prompt(transcript))
            return parse_folded_memory(raw)
        except Exception:
            return fallback_folded_memory(transcript)

    # Keep both in-process fold audits and project-level records to explain why context was replaced.
    def _record_folded_session_memory(self, trigger: str, memory: dict[str, Any]) -> None:
        record = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "trigger": trigger,
            "session_id": self.session_id,
            **memory,
        }
        self._folded_session_memories.append(record)
        try:
            save_folded_session_memory(self.session_id, _sanitize_for_utf8(record))
        except Exception:
            pass

    # Multi-level compaction pipeline.
    # Apply per-result limits, stale-result pruning, and idle cleanup in order before checking whole-history folding.
    def _run_compression_pipeline(self) -> None:
        # Lightweight compaction changes rereadable tool bodies; a separate threshold check triggers structured folding.
        if self.use_openai:
            self._budget_tool_results_openai()
            self._snip_stale_results_openai()
            self._microcompact_openai()
        else:
            self._budget_tool_results_anthropic()
            self._snip_stale_results_anthropic()
            self._microcompact_anthropic()

    # First compaction level: budget-based truncation.
    # Shorten user/tool_result text under context pressure, retaining both ends for explanations and trailing errors.
    def _budget_tool_results_anthropic(self) -> None:
        # Compute utilization as used tokens divided by the effective context window.
        utilization = self.last_input_token_count / self.effective_window if self.effective_window else 0
        # Return without changes below 50% utilization, when sufficient context space remains.
        if utilization < 0.5:
            return
        # Dynamic budget: above 70% utilization, retain at most 15,000 characters per tool result.
        # At 50%-70% utilization, retain at most 30,000 characters per tool result.
        budget = 15000 if utilization > 0.7 else 30000

        for msg in self._anthropic_messages:
            # Handle only user messages here; tool results are usually sent to the model in the user role.

            if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
                continue
            for block in msg["content"]:
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_result"
                    and isinstance(block.get("content"), str)
                    and len(block["content"]) > budget
                ):
                    # Set keep = (budget - 80) // 2, reserving about 80 characters for a notice and splitting the rest between both ends.
                    keep = (budget - 80) // 2
                    # Rebuild content as the opening section, notice, and closing section.
                    block["content"] = (
                        block["content"][:keep]
                        + f"\n\n[... budgeted: {len(block['content']) - keep * 2} chars truncated ...]\n\n"
                        + block["content"][-keep:]
                    )

    # Apply the same character budget to role=tool messages without changing message identity or call ids.
    def _budget_tool_results_openai(self) -> None:
        # Compute utilization as used tokens divided by the effective context window.
        utilization = self.last_input_token_count / self.effective_window if self.effective_window else 0
        # Return without changes below 50% utilization, when sufficient context space remains.
        if utilization < 0.5:
            return
        # Dynamic budget: above 70% utilization, retain at most 15,000 characters per tool result.
        # At 50%-70% utilization, retain at most 30,000 characters per tool result.
        budget = 15000 if utilization > 0.7 else 30000

        for msg in self._openai_messages:
            if msg.get("role") == "tool" and isinstance(msg.get("content"), str) and len(msg["content"]) > budget:
                keep = (budget - 80) // 2
                msg["content"] = (
                    msg["content"][:keep]
                    + f"\n\n[... budgeted: {len(msg['content']) - keep * 2} chars truncated ...]\n\n"
                    + msg["content"][-keep:]
                )

    # Second strategy: prune stale tool results.
    # Retain recent results and remove superseded file reads, replacing only rereadable tool bodies.
    def _snip_stale_results_anthropic(self) -> None:
        utilization = self.last_input_token_count / self.effective_window if self.effective_window else 0
        if utilization < SNIP_THRESHOLD:
            return
        results = []
        for mindex, msg in enumerate(self._anthropic_messages):
            if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
                continue

            for bindex, block in enumerate(msg["content"]):
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_result"
                    and isinstance(block.get("content"), str)
                    and block["content"] != SNIP_PLACEHOLDER
                ):
                    tool_use_id = block.get("tool_use_id")
                    # Resolve each tool_result's source tool through tool_use_id.
                    tool_info = self._find_tool_use_by_id(tool_use_id)
                    if tool_info and tool_info["name"] in SNIPPABLE_TOOLS:
                        results.append(
                            {
                                "mindex": mindex,
                                "bindex": bindex,
                                "name": tool_info["name"],
                                "file_path": tool_info.get("input", {}).get("file_path"),
                            }
                        )

        if len(results) <= KEEP_RECENT_RESULTS:
            return

        to_snip = set()
        seen_files: dict[str, list[int]] = {}

        for i, r in enumerate(results):
            if r["name"] == "read_file" and r.get("file_path"):
                seen_files.setdefault(r["file_path"], []).append(i)
        # For repeated reads of a file, retain only the latest result and mark earlier content as snipped.
        for indices in seen_files.values():
            if len(indices) > 1:
                for j in indices[:-1]:
                    to_snip.add(j)

        snip_before = len(results) - KEEP_RECENT_RESULTS
        for i in range(snip_before):
            to_snip.add(i)

        for idx in to_snip:
            r = results[idx]
            self._anthropic_messages[r["mindex"]]["content"][r["bindex"]]["content"] = SNIP_PLACEHOLDER

    # Under high context pressure, replace older tool results with placeholders while keeping recent results.
    def _snip_stale_results_openai(self) -> None:
        utilization = self.last_input_token_count / self.effective_window if self.effective_window else 0
        if utilization < SNIP_THRESHOLD:
            return
        tool_msgs = []
        for i, msg in enumerate(self._openai_messages):
            if msg.get("role") == "tool" and isinstance(msg.get("content"), str) and msg["content"] != SNIP_PLACEHOLDER:
                tool_msgs.append(i)
        if len(tool_msgs) <= KEEP_RECENT_RESULTS:
            return
        snip_count = len(tool_msgs) - KEEP_RECENT_RESULTS
        for i in range(snip_count):
            self._openai_messages[tool_msgs[i]]["content"] = SNIP_PLACEHOLDER

    # Microcompaction.

    # Time-based context cleanup.
    # After a long idle period, clear older tool results to free context space.

    # After an extended gap between API calls, clear older result bodies while preserving structure and recent results.
    def _microcompact_anthropic(self) -> None:
        if not self.last_api_call_time or (time.time() - self.last_api_call_time) < MICROCOMPACT_IDLE_S:
            return

        all_results = []
        for mindex, msg in enumerate(self._anthropic_messages):
            if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
                continue
            for bindex, block in enumerate(msg["content"]):
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_result"
                    and isinstance(block.get("content"), str)
                    and block["content"] not in (SNIP_PLACEHOLDER, "[Old result cleared]")
                ):
                    all_results.append((mindex, bindex))

        clear_count = len(all_results) - KEEP_RECENT_RESULTS
        for i in range(max(0, clear_count)):
            mi, bi = all_results[i]
            self._anthropic_messages[mi]["content"][bi]["content"] = "[Old result cleared]"

    # Apply the same idle cleanup to OpenAI tool messages so stale output does not occupy the context indefinitely.
    def _microcompact_openai(self) -> None:
        if not self.last_api_call_time or (time.time() - self.last_api_call_time) < MICROCOMPACT_IDLE_S:
            return
        tool_msgs = []
        for i, msg in enumerate(self._openai_messages):
            if (
                msg.get("role") == "tool"
                and isinstance(msg.get("content"), str)
                and msg["content"] not in (SNIP_PLACEHOLDER, "[Old result cleared]")
            ):
                tool_msgs.append(i)
        clear_count = len(tool_msgs) - KEEP_RECENT_RESULTS
        for i in range(max(0, clear_count)):
            self._openai_messages[tool_msgs[i]]["content"] = "[Old result cleared]"

    # Look up tool names and arguments in Anthropic history so pruning can identify tool types.
    def _find_tool_use_by_id(self, tool_use_id: int) -> dict | None:
        for msg in self._anthropic_messages:
            if msg.get("role") != "assistant" or not isinstance(msg.get("content"), list):
                continue

            for block in msg["content"]:
                if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("id") == tool_use_id:
                    return {"name": block["name"], "input": block.get("input", {})}

    # Persist large results.
    # When tool output exceeds 30 KB, save it to a temporary file instead of inserting it all into context.
    # Keep a file path and preview in the conversation; the model can read the file later for the complete output.

    # Write output above the byte threshold to the user directory and return its path with a 200-line preview.
    def _persist_large_result(self, tool_name: str, result: str) -> str:
        THRESHOLD = 30 * 1024  # 30 KB
        # Convert to bytes.
        if (len(result.encode())) <= THRESHOLD:
            return result

        d = Path.home() / ".noema" / "tool-results"
        d.mkdir(parents=True, exist_ok=True)
        filename = f"{int(time.time() * 1000)}-{tool_name}.txt"
        filepath = d / filename
        filepath.write_text(result, encoding="utf-8")

        lines = result.split("\n")
        preview = "\n".join(lines[:200])
        size_kb = len(result.encode()) / 1024

        return (
            f"[Result too large ({size_kb:.1f} KB, {len(lines)} lines). "
            f"Full output saved to {filepath}. "
            f"You can use read_file to see the full result.]\n\n"
            f"Preview (first 200 lines):\n{preview}"
        )

    # Tool execution entry point.

    # Route runtime-specific tools, skills, subagents, MCP calls, and ordinary built-in tools.
    async def _execute_tool_call(self, name: str, inp: dict) -> str:
        if name == "compact_context":
            return await self._execute_compact_context_tool(inp)
        if name in ("enter_plan_mode", "exit_plan_mode"):
            return await self._execute_plan_mode_tool(name)
        if name == "agent":
            return await self._execute_agent_tool(inp)
        if name == "skill":
            return await self._execute_skill_tool(inp)
            # Route MCP tool calls to the MCP manager
        # Handle prefixed routes before built-in tools, preserving the MCP server identity and original arguments.
        if self._mcp_manager.is_mcp_tool(name):
            return await self._mcp_manager.call_tool(name, inp)
        result = await execute_tool(name, inp, self._read_file_state)
        if name in {"skill_create", "skill_evolve"}:
            try:
                parsed = json.loads(result)
                if isinstance(parsed, dict) and parsed.get("ok"):
                    self._refresh_runtime_system_prompt()
            except Exception:
                pass
        return result

    # When the model requests folding, mark the context replaced so the outer loop abandons the old tool-call chain.
    async def _execute_compact_context_tool(self, inp: dict) -> str:
        reason = str(inp.get("reason") or "").strip()
        min_util = _fold_min_utilization()
        utilization = self.last_input_token_count / self.effective_window if self.effective_window else 1.0
        if (
            utilization < min_util
            and self._tool_error_streak < FOLD_FAILURE_STREAK
            and self._same_tool_repeat_count < FOLD_REPEAT_COUNT
        ):
            self.fold_refusals += 1
            self._skip_fold_outcome = True
            return (
                f"Not folded: the context is only {utilization:.0%} full. Folding is allowed from {min_util:.0%} "
                f"utilization, or after {FOLD_FAILURE_STREAK} consecutive tool failures. "
                "Keep working with the current context; do not call compact_context again before then."
            )
        compacted = await self._compact_conversation(trigger="tool")
        if not compacted:
            self._record_tool_outcome("compact_context", False)
            return "No context compaction was performed because there is not enough conversation history yet."
        self._record_tool_outcome("compact_context", True)
        # The protocol loop must stop backfilling old tool calls after this signal and put results into the folded context.
        self._context_cleared = True
        suffix = f"\nReason: {reason}" if reason else ""
        return (
            "Context compacted into structured session memory. "
            "Continue the same task from the folded memory now present in the conversation context: "
            "take the next step yourself instead of stopping to ask the user."
            f"{suffix}"
        )

    # Inline skills return prompts to the main conversation; forked skills isolate a subagent and collect its text and cost.
    async def _execute_skill_tool(self, inp: dict) -> str:
        from .skills import execute_skill

        result = execute_skill(inp.get("skill_name", ""), inp.get("args", ""))

        if not result:
            return f"Unknown skill: {inp.get('skill_name', '')}"

        # Fork mode runs the skill in a separate subagent instead of inserting its prompt into the current conversation.
        if result["context"] == "fork":
            # result["allowed_tools"] accesses the key directly.
            tools = (
                [t for t in self.tools if t["name"] in result["allowed_tools"]]
                # result.get("allowed_tools") accesses the key safely.
                # An existing key returns its value, such as None, [], or ["tool1"].
                # A missing key returns None without raising an exception.
                if result.get("allowed_tools")
                else [t for t in self.tools if t["name"] != "agent"]
            )

            print_sub_agent_start("skill-fork", inp.get("skill_name", ""))
            sub_agent = Agent(
                model=self.model,
                api_base=str(self._openai_client.base_url) if self.use_openai and self._openai_client else None,
                api_key=self._api_key,
                anthropic_base_url=self._anthropic_base_url,
                custom_system_prompt=result["prompt"],
                custom_tools=tools,
                is_sub_agent=True,
                permission_mode="plan" if self.permission_mode == "plan" else "bypassPermissions",
            )
            try:
                sub_result = await sub_agent.run_once(inp.get("args") or "Execute this skill task.")
                self.total_input_tokens += sub_result["tokens"]["input"]
                self.total_output_tokens += sub_result["tokens"]["output"]
                print_sub_agent_end("skill-fork", inp.get("skill_name", ""))
                return sub_result["text"] or "(Skill produced no output)"
            except Exception as e:
                print_sub_agent_end("skill-fork", inp.get("skill_name", ""))
                return f"Skill fork error: {e}"

        return f'[Skill "{inp.get("skill_name", "")}" activated]\n\n{result["prompt"]}'

    # Handle plan entry, approval, and exit; notify the outer loop when history must be cleared.
    async def _execute_plan_mode_tool(self, name):
        if name == "enter_plan_mode":
            if self.permission_mode == "plan":
                return "Already in plan mode."
            self._pre_plan_mode = self.permission_mode
            self.permission_mode = "plan"
            self._plan_file_path = self._generate_plan_file_path()
            self._system_prompt = self._base_system_prompt + self._build_plan_mode_prompt()
            if self.use_openai and self._openai_messages:
                self._openai_messages[0]["content"] = self._system_prompt
            print_info("Entered plan mode (read-only). Plan file: " + self._plan_file_path)
            return f"Entered plan mode. You are now in read-only mode.\n\nYour plan file: {self._plan_file_path}\nWrite your plan to this file. This is the only file you can edit.\n\nWhen your plan is complete, call exit_plan_mode."
        if name == "exit_plan_mode":
            if self.permission_mode != "plan":
                return "Not in plan mode."
            plan_content = "(No plan file found)"
            if self._plan_file_path and Path(self._plan_file_path).exists():
                plan_content = Path(self._plan_file_path).read_text(encoding="utf-8")
            # Interactive approval flow, when an approval callback is available.
            if self._plan_approval_fn:
                result = await self._plan_approval_fn(plan_content)
                choice = result.get("choice", "manual-execute")

                if choice == "keep-planning":
                    feedback = result.get("feedback") or "Please revise the plan."
                    return (
                        f"User rejected the plan and wants to keep planning.\n\n"
                        f"User feedback: {feedback}\n\n"
                        f"Please revise your plan based on this feedback. When done, call exit_plan_mode again."
                    )

                if choice == "clear-and-execute":
                    target_mode = "acceptEdits"
                elif choice == "execute":
                    target_mode = "acceptEdits"
                else:  # manual-execute
                    target_mode = self._pre_plan_mode or "default"

                # Exit plan mode.
                self.permission_mode = target_mode
                self._pre_plan_mode = None
                saved_plan_path = self._plan_file_path
                self._plan_file_path = None
                self._system_prompt = self._base_system_prompt
                if self.use_openai and self._openai_messages:
                    self._openai_messages[0]["content"] = self._system_prompt

                if choice == "clear-and-execute":
                    self._clear_history_keep_system()
                    self._context_cleared = True
                    print_info(f"Plan approved. Context cleared, executing in {target_mode} mode.")
                    return (
                        f"User approved the plan. Context was cleared. Permission mode: {target_mode}\n\n"
                        f"Plan file: {saved_plan_path}\n\n"
                        f"## Approved Plan:\n{plan_content}\n\n"
                        f"Proceed with implementation."
                    )
                print_info(f"Plan approved. Executing in {target_mode} mode.")
                return (
                    f"User approved the plan. Permission mode: {target_mode}\n\n"
                    f"## Approved Plan:\n{plan_content}\n\n"
                    f"Proceed with implementation."
                )
            # Fallback without an approval callback, such as in a subagent.
            self.permission_mode = self._pre_plan_mode or "default"
            self._pre_plan_mode = None
            self._plan_file_path = None
            self._system_prompt = self._base_system_prompt
            if self.use_openai and self._openai_messages:
                self._openai_messages[0]["content"] = self._system_prompt

            print_info("Exited plan mode. Restored to " + self.permission_mode + " mode.")
            return f"Exited plan mode. Permission mode restored to: {self.permission_mode}\n\n## Your Plan:\n{plan_content}"

        return f"Unknown plan mode tool: {name}"

    def _clear_history_keep_system(self) -> None:
        """Clear message history while retaining the system prompt."""
        self._anthropic_messages = []
        self._openai_messages = []
        if self.use_openai:
            self._openai_messages.append({"role": "system", "content": self._system_prompt})
        self.last_input_token_count = 0
        self._fold_last_time = 0.0
        self._fold_count = 0
        self._tool_error_streak = 0
        self._same_tool_repeat_count = 0
        self._last_tool_name = ""

    # Create an isolated subtask from agent configuration, aggregate tokens, and return final text as the tool result.
    async def _execute_agent_tool(self, inp: dict) -> str:
        agent_type = inp.get("type", "general")
        description = inp.get("description", "sub-agent task")
        prompt = inp.get("prompt", "")
        print_sub_agent_start(agent_type, description)

        config = get_sub_agent_config(agent_type)

        sub_agent = Agent(
            model=self.model,
            api_base=str(self._openai_client.base_url) if self.use_openai and self._openai_client else None,
            api_key=self._api_key,
            anthropic_base_url=self._anthropic_base_url,
            custom_system_prompt=config["system_prompt"],
            custom_tools=config["tools"],
            is_sub_agent=True,
            permission_mode="plan" if self.permission_mode == "plan" else "bypassPermissions",
        )
        try:
            result = await sub_agent.run_once(prompt)
            self.total_input_tokens += result["tokens"]["input"]
            self.total_output_tokens += result["tokens"]["output"]
            print_sub_agent_end(agent_type, description)
            return result["text"] or "(Sub-agent produced no output)"
        except Exception as e:
            print_sub_agent_end(agent_type, description)
            return f"Sub-agent error: {e}"

    # ------------------------------------------------------------------ #
    # Shared tool dispatch, used by both protocol loops
    # ------------------------------------------------------------------ #
    async def _dispatch_tool_calls(
        self,
        calls: list[dict[str, Any]],
        early_executions: dict[str, asyncio.Task] | None = None,
    ) -> tuple[dict[str, str], str | None]:
        """Check permissions for, then execute, the tool calls of one model turn.

        ``calls`` are provider-neutral dicts ``{"id", "name", "input"}``. Returns
        ``(results_by_call_id, reset_text)``. ``reset_text`` is set when a tool
        (``compact_context``) replaced the conversation history: the caller must append it
        as a fresh user message instead of tool results, and the remaining calls are dropped.
        Consecutive approved read-only tools run concurrently; everything else runs in order.
        Calls missing from the result map (abort) must be answered by the caller.
        """
        early_executions = early_executions or {}
        results: dict[str, str] = {}
        approved: list[dict[str, Any]] = []

        for call in calls:
            self.tool_call_counts[call["name"]] = self.tool_call_counts.get(call["name"], 0) + 1

        # Phase 1: permission decisions in model order; confirmation prompts happen here.
        for call in calls:
            if self._aborted:
                break
            name, inp = call["name"], call["input"]
            print_tool_call(name, inp)
            if call["id"] in early_executions:
                # Already permission-checked when it was scheduled during streaming.
                approved.append(call)
                continue
            perm = check_permission(name, inp, self.permission_mode, self._plan_file_path)
            if perm["action"] == "deny":
                print_info(f"Denied: {perm.get('message', '')}")
                self._record_tool_outcome(name, False)
                results[call["id"]] = f"Action denied: {perm.get('message', '')}"
                continue
            if perm["action"] == "confirm" and perm.get("message") and perm["message"] not in self._confirmed_paths:
                if not await self._confirm_dangerous(perm["message"]):
                    self._record_tool_outcome(name, False)
                    results[call["id"]] = "User denied this action."
                    continue
                self._confirmed_paths.add(perm["message"])
            approved.append(call)

        # Phase 2: group consecutive concurrency-safe calls, keep the rest sequential.
        batches: list[tuple[bool, list[dict[str, Any]]]] = []
        for call in approved:
            concurrent = call["name"] in CONCURRENCY_SAFE_TOOLS or call["id"] in early_executions
            if concurrent and batches and batches[-1][0]:
                batches[-1][1].append(call)
            else:
                batches.append((concurrent, [call]))

        try:
            for concurrent, batch in batches:
                if self._aborted:
                    break
                if concurrent:
                    pairs = await asyncio.gather(
                        *(self._run_approved_tool(c, early_executions.get(c["id"])) for c in batch)
                    )
                    for call, (raw, res) in zip(batch, pairs):
                        self._record_tool_outcome(
                            call["name"], not self._looks_like_tool_failure(call["name"], raw, res)
                        )
                        results[call["id"]] = res
                    continue
                for call in batch:
                    if self._aborted:
                        break
                    raw, res = await self._run_approved_tool(call)
                    self._record_tool_outcome(call["name"], not self._looks_like_tool_failure(call["name"], raw, res))
                    if self._context_cleared:
                        self._context_cleared = False
                        return results, res
                    results[call["id"]] = res
        finally:
            for task in early_executions.values():
                if not task.done():
                    task.cancel()
        return results, None

    async def _run_approved_tool(self, call: dict[str, Any], early_task: asyncio.Task | None = None) -> tuple[str, str]:
        """Run (or await an early-started) tool; exceptions become error text, never propagate."""
        try:
            if early_task is not None:
                raw = await early_task
            else:
                raw = await self._execute_tool_call(call["name"], call["input"])
        except Exception as e:
            raw = f"Error executing tool: {e}"
        raw = _safe_utf8_text(raw)
        res = self._persist_large_result(call["name"], raw)
        print_tool_result(call["name"], res)
        return raw, res

    # -------------- Anthropic backend ---------------
    # Run the Anthropic inference/tool loop, preserving adjacent assistant/tool_use and user/tool_result pairs.
    def _request_messages(self, messages):
        """Allow a caller to augment the wire payload without changing the saved history."""
        return messages

    def _model_response_recorded(self, stop_reason, message):
        """Observe a complete response after usage accounting and before tool execution."""

    async def _chat_anthropic(self, user_message: str) -> None:
        self._anthropic_messages = self._normalize_anthropic_messages(_sanitize_for_utf8(self._anthropic_messages))
        user_message = _safe_utf8_text(user_message)
        # Append this turn's user input to Anthropic history so subsequent model calls include it.
        self._anthropic_messages.append({"role": "user", "content": user_message})

        # Prefetch memory asynchronously only for the main agent; subagents do not inject extra memory.
        # Start a background task without blocking the current model request.
        memory_prefetch: MemoryPrefetch | None = None
        if not self.is_sub_agent:
            sq = self._build_side_query()
            if sq:
                memory_prefetch = start_memory_prefetch(
                    user_message,
                    sq,
                    self._already_surfaced_memories,
                    self._session_memory_bytes,
                )
        while True:
            # End the agent loop when an external request aborts it.
            if self._aborted:
                break

            # Try to compact context before each model request to bound message history.
            self._run_compression_pipeline()

            # When prefetch completes, append retrieved memory to the latest user message.
            # The consumed flag ensures that each batch of memory is injected once.
            if memory_prefetch and memory_prefetch.settled and not memory_prefetch.consumed:
                memory_prefetch.consumed = True
                try:
                    memories = memory_prefetch.task.result()
                    if memories:
                        injection_text = format_memories_for_injection(memories)
                        injection_text = _safe_utf8_text(injection_text)
                        last = self._anthropic_messages[-1] if self._anthropic_messages else None
                        if last and last.get("role") == "user":
                            content = last.get("content", "")
                            if isinstance(content, str):
                                # Strings are immutable, so assign the updated text back to the message.
                                last["content"] = content + "\n\n" + injection_text
                            elif isinstance(content, list):
                                # Lists are mutable; append changes the list referenced by last["content"] directly.
                                content.append({"type": "text", "text": injection_text})
                        else:
                            # If the last message is not a user message, append a separate user message containing memory.
                            self._anthropic_messages.append({"role": "user", "content": injection_text})

                        for m in memories:
                            # Track memory injected in this session so later retrieval avoids surfacing it again.
                            self._already_surfaced_memories.add(m.path)
                            self._session_memory_bytes += m.size
                except BaseException:
                    # Memory-injection failures must not interrupt the main conversation.
                    pass

            if not self.is_sub_agent:
                start_spinner()

            # Store early tool tasks keyed by Anthropic tool_use block id.
            early_executions: dict[str, asyncio.Task] = {}

            # Schedule permitted, concurrency-safe tools once their complete arguments arrive; cache tasks by tool_use id.
            def _on_tool_block(block: dict):
                # When a complete tool_use block arrives in the stream, a concurrency-safe and permitted tool
                # can start early to reduce idle time after the full model response.
                if block["name"] in CONCURRENCY_SAFE_TOOLS:
                    perm = check_permission(block["name"], block["input"], self.permission_mode, self._plan_file_path)
                    if perm["action"] == "allow":
                        task = asyncio.create_task(self._execute_tool_call(block["name"], block["input"]))
                        early_executions[block["id"]] = task

            # Call the Anthropic streaming interface; completed tool blocks trigger _on_tool_block during streaming.
            response = await self._call_anthropic_stream(on_tool_block_complete=_on_tool_block)
            if not self.is_sub_agent:
                stop_spinner()

            # Record request timing and token usage for cost display and budget control.
            self.last_api_call_time = time.time()
            # With caching, usage.input_tokens only counts tokens after the last breakpoint;
            # the real prompt size also includes cache reads and writes.
            cache_read = getattr(response.usage, "cache_read_input_tokens", 0) or 0
            cache_write = getattr(response.usage, "cache_creation_input_tokens", 0) or 0
            prompt_tokens = response.usage.input_tokens + cache_read + cache_write
            self.total_input_tokens += prompt_tokens
            self.total_cache_read_tokens += cache_read
            self.total_cache_write_tokens += cache_write
            self.total_output_tokens += response.usage.output_tokens
            self.last_input_token_count = prompt_tokens

            # Anthropic responses may mix text and tool_use blocks; select only tool calls here.
            tool_uses = [b for b in response.content if b.type == "tool_use"]

            # Store all returned content blocks in history so later tool_result messages match the tool_use blocks.
            self._anthropic_messages.append(
                {
                    "role": "assistant",
                    "content": [self._block_to_dict(b) for b in response.content],
                }
            )
            self._model_response_recorded(getattr(response, "stop_reason", None), self._anthropic_messages[-1])

            # No tool calls means the model has produced its final response and the turn is complete.
            if not tool_uses:
                if not self.is_sub_agent:
                    self._print_cost()
                break

            # Tool calls requested: enforce the turn/cost budget before running anything.
            self.current_turns += 1
            budget = self._check_budget()
            if budget["exceeded"]:
                print_info(f"Budget exceeded: {budget['reason']}")
                # Every tool_use must be answered, otherwise the next request is rejected.
                self._anthropic_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tu.id,
                                "content": f"Tool execution skipped: {budget['reason']}",
                            }
                            for tu in tool_uses
                        ],
                    }
                )
                for task in early_executions.values():
                    task.cancel()
                break

            calls = [
                {"id": tu.id, "name": tu.name, "input": dict(tu.input) if isinstance(tu.input, dict) else {}}
                for tu in tool_uses
            ]
            # Permission checks, confirmation, execution and result handling are shared with the
            # OpenAI loop so the two protocols cannot drift apart.
            results, reset_text = await self._dispatch_tool_calls(calls, early_executions)
            if reset_text is not None:
                # compact_context replaced the history; continue from the folded state.
                self._anthropic_messages.append({"role": "user", "content": reset_text})
            else:
                self._anthropic_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": c["id"],
                                "content": results.get(c["id"], TOOL_ABORTED_RESULT),
                            }
                            for c in calls
                        ],
                    }
                )

            self._context_cleared = False

            # Tool results can be long; check for context compaction after each execution round.
            self._refresh_runtime_system_prompt()
            await self._check_and_compact()

    # Convert SDK blocks to plain dictionaries for persistence and resending, sanitizing encoding.
    @staticmethod
    def _block_to_dict(block) -> dict:
        if block.type == "text":
            return {"type": "text", "text": _safe_utf8_text(block.text)}
        if block.type == "tool_use":
            raw_input = dict(block.input) if hasattr(block.input, "items") else block.input
            return {
                "type": "tool_use",
                "id": _safe_utf8_text(block.id),
                "name": _safe_utf8_text(block.name),
                "input": _sanitize_for_utf8(raw_input),
            }
        # Fallback
        return {"type": _safe_utf8_text(block.type)}

    # Consume text, thinking, and argument deltas; trigger callbacks for complete tool blocks and return the final SDK message.
    async def _call_anthropic_stream(self, on_tool_block_complete=None):

        # Wrap one streaming request so the outer retry helper can repeat it after temporary failures.
        async def _do():
            max_output = _get_max_output_tokens(self.model)

            create_params: dict[str, Any] = {
                "model": self.model,
                "max_tokens": max_output if self._thinking_mode != "disabled" else 16384,
                "system": _safe_utf8_text(self._system_prompt),
                "tools": _sanitize_for_utf8(get_active_tool_definitions(self.tools)),
                "messages": _sanitize_for_utf8(self._anthropic_messages),
            }
            if self._prompt_cache_enabled:
                _apply_anthropic_cache_breakpoints(create_params)
            # Only stored history belongs to the reusable prefix. Append request-local data afterwards.
            create_params["messages"] = _with_runtime_guidance(
                self._request_messages(create_params["messages"]), self._runtime_guidance, openai_format=False
            )
            # Add thinking parameters to Anthropic requests when thinking mode is enabled.
            if self._thinking_mode in ("adaptive", "enabled"):
                create_params["thinking"] = {"type": "enabled", "budget_tokens": max_output - 1}

            first_text = True

            # Argument fragments for different blocks may interleave; buffer them by block index rather than as one JSON string.
            tool_blocks_by_index: dict[int, dict] = {}

            async with self._anthropic_client.messages.stream(**create_params) as stream:
                async for event in stream:
                    if not hasattr(event, "type"):
                        continue
                    # When a tool-call start event arrives:
                    if event.type == "content_block_start":
                        cb = getattr(event, "content_block", None)
                        # Record the call if the block type is tool_use.
                        if cb and getattr(cb, "type", None) == "tool_use":
                            # Initialize input_json as an empty string because tool arguments arrive as streamed JSON fragments.
                            tool_blocks_by_index[event.index] = {
                                "id": cb.id,
                                "name": cb.name,
                                "input_json": "",
                            }
                    # Handle three types of content-delta events.
                    elif event.type == "content_block_delta":
                        delta = event.delta
                        # First, when the model emits ordinary response text,
                        # call _emit_text(), which prints it in normal interactive mode
                        # or appends it to _output_buffer during run_once().
                        if hasattr(delta, "text"):
                            if first_text:
                                stop_spinner()
                                self._emit_text("\n")
                                first_text = False
                            self._emit_text(delta.text)
                        # Second, handle thinking content.
                        # Display returned thinking content with a [thinking] prefix.
                        elif hasattr(delta, "thinking"):
                            if first_text:
                                stop_spinner()
                                self._emit_text("\n  [thinking] ")
                                first_text = False
                            self._emit_text(delta.thinking)
                        # Third, tool-argument JSON arrives in fragments
                        # that are appended incrementally to input_json.
                        elif hasattr(delta, "partial_json"):
                            tb = tool_blocks_by_index.get(event.index)
                            if tb:
                                tb["input_json"] += _safe_utf8_text(delta.partial_json)
                    # When a content block ends:
                    # If it is a recorded tool call, parse the assembled JSON.
                    elif event.type == "content_block_stop":
                        tb = tool_blocks_by_index.pop(event.index, None)
                        if tb and on_tool_block_complete:
                            import json as _json

                            try:
                                parsed = _json.loads(tb["input_json"] or "{}")
                            except Exception:
                                parsed = {}
                            # Then invoke the callback.
                            # The callback typically starts execution as soon as the complete call is available,
                            # without waiting for the rest of the assistant message.
                            on_tool_block_complete(
                                {
                                    "type": "tool_use",
                                    "id": _safe_utf8_text(tb["id"]),
                                    "name": _safe_utf8_text(tb["name"]),
                                    "input": _sanitize_for_utf8(parsed),
                                }
                            )
                final_message = await stream.get_final_message()

            # Filter thinking messages from history to avoid inflated context and incompatible API message formats.
            final_message.content = [b for b in final_message.content if b.type != "thinking"]
            return final_message

        # Call _do(); _with_retry() handles retryable errors.
        return await _with_retry(_do) if self._retry_requests else await _do()

    # OpenAI backend.

    # Run the OpenAI inference/tool loop, returning each tool_call_id's result in a separate tool message.
    async def _chat_openai(self, user_message: str) -> None:
        user_message = _safe_utf8_text(user_message)
        self._openai_messages.append({"role": "user", "content": user_message})

        # MemoryPrefetch handle.
        memory_prefetch: MemoryPrefetch | None = None
        if not self.is_sub_agent:
            sq = self._build_side_query()
            if sq:
                memory_prefetch = start_memory_prefetch(
                    user_message,
                    sq,
                    self._already_surfaced_memories,
                    self._session_memory_bytes,
                )

        while True:
            if self._aborted:
                break

            self._run_compression_pipeline()

            if memory_prefetch and memory_prefetch.settled and not memory_prefetch.consumed:
                memory_prefetch.consumed = True
                try:
                    memories = memory_prefetch.task.result()
                    if memories:
                        injection_text = format_memories_for_injection(memories)
                        injection_text = _safe_utf8_text(injection_text)
                        last = self._openai_messages[-1] if self._openai_messages else None

                        if last and last.get("role") == "user":
                            last["content"] = (last.get("content") or "") + "\n\n" + injection_text
                        else:
                            self._openai_messages.append({"role": "user", "content": injection_text})

                        for m in memories:
                            self._already_surfaced_memories.add(m.path)
                            self._session_memory_bytes += len(m.content.encode())
                except Exception:
                    pass

            if not self.is_sub_agent:
                start_spinner()

            response = await self._call_openai_stream()

            if not self.is_sub_agent:
                stop_spinner()

            self.last_api_call_time = time.time()

            if response.get("usage"):
                self.total_input_tokens += response["usage"]["prompt_tokens"]
                self.total_cache_read_tokens += response["usage"].get("cached_tokens", 0) or 0
                self.total_output_tokens += response["usage"]["completion_tokens"]
                self.last_input_token_count = response["usage"]["prompt_tokens"]

            choice = response.get("choices", [{}])[0] if response.get("choices") else {}
            message = choice.get("message", {})

            self._openai_messages.append(message)
            self._model_response_recorded(choice.get("finish_reason"), message)

            tool_calls = message.get("tool_calls")

            if not tool_calls:
                if not self.is_sub_agent:
                    self._print_cost()
                break

            # Tool calls requested: enforce the turn/cost budget before running anything.
            self.current_turns += 1
            budget = self._check_budget()
            if budget["exceeded"]:
                print_info(f"Budget exceeded: {budget['reason']}")
                # Every tool_call must be answered, otherwise the next request is rejected.
                for tc in tool_calls:
                    self._openai_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id"),
                            "content": f"Tool execution skipped: {budget['reason']}",
                        }
                    )
                break

            calls: list[dict] = []
            unsupported: dict[str, str] = {}
            for tc in tool_calls:
                if tc.get("type", "function") != "function":
                    unsupported[tc.get("id")] = f"Unsupported tool call type: {tc.get('type')}"
                    continue
                try:
                    inp = json.loads(tc["function"].get("arguments") or "{}")
                except Exception:
                    inp = {}
                calls.append(
                    {"id": tc["id"], "name": tc["function"]["name"], "input": inp if isinstance(inp, dict) else {}}
                )

            # Shared with the Anthropic loop: permissions, confirmation, batching, execution.
            results, reset_text = await self._dispatch_tool_calls(calls)
            if reset_text is not None:
                # compact_context replaced the history; continue from the folded state.
                self._openai_messages.append({"role": "user", "content": reset_text})
            else:
                for tc in tool_calls:
                    tc_id = tc.get("id")
                    content = unsupported.get(tc_id) or results.get(tc_id, TOOL_ABORTED_RESULT)
                    self._openai_messages.append({"role": "tool", "tool_call_id": tc_id, "content": content})
            self._context_cleared = False
            self._refresh_runtime_system_prompt()
            await self._check_and_compact()

    # Join streamed arguments by tool index and assemble a plain response dictionary for the outer loop.
    async def _call_openai_stream(self) -> dict:
        # Accumulate content, tool calls, and usage, including a trailing chunk containing only usage.
        async def _do():
            stream = await self._openai_client.chat.completions.create(
                model=self.model,
                **self._openai_reasoning,
                tools=_sanitize_for_utf8(_to_openai_tools(get_active_tool_definitions(self.tools))),
                messages=_with_runtime_guidance(
                    self._request_messages(_sanitize_for_utf8(self._openai_messages)),
                    self._runtime_guidance,
                    openai_format=True,
                ),
                stream=True,
                stream_options={"include_usage": True},
            )

            content = ""
            first_text = True
            tool_calls: dict[int, dict] = {}
            finish_reason = ""
            usage = None

            async for chunk in stream:
                # Usage may arrive in a trailing chunk without choices; record it before handling empty choices.
                if chunk.usage:
                    details = getattr(chunk.usage, "prompt_tokens_details", None)
                    cached = (
                        (getattr(details, "cached_tokens", 0) if details else 0)
                        or getattr(chunk.usage, "prompt_cache_hit_tokens", 0)
                        or 0
                    )
                    usage = {
                        "prompt_tokens": chunk.usage.prompt_tokens,
                        "completion_tokens": chunk.usage.completion_tokens,
                        "cached_tokens": cached,
                    }

                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta

                if delta and delta.content:
                    if first_text:
                        stop_spinner()
                        self._emit_text("\n")
                        first_text = False
                    self._emit_text(delta.content)
                    content += _safe_utf8_text(delta.content)

                if delta and delta.tool_calls:
                    for tc in delta.tool_calls:
                        # Collect argument deltas by tool index and retain each id to associate the final role=tool messages.
                        existing = tool_calls.get(tc.index)
                        if existing:
                            if tc.function and tc.function.arguments:
                                existing["arguments"] += _safe_utf8_text(tc.function.arguments)
                        else:
                            tool_calls[tc.index] = {
                                "id": _safe_utf8_text(tc.id or ""),
                                "name": _safe_utf8_text((tc.function.name if tc.function else "") or ""),
                                "arguments": _safe_utf8_text((tc.function.arguments if tc.function else "") or ""),
                            }

                if chunk.choices[0].finish_reason:
                    finish_reason = chunk.choices[0].finish_reason

            assembled = None
            if tool_calls:
                assembled = [
                    {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                    for _, tc in sorted(tool_calls.items())
                ]

            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": content or None,
                            "tool_calls": assembled,
                        },
                        "finish_reason": finish_reason or "stop",
                    }
                ],
                "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0},
            }

        return await _with_retry(_do) if self._retry_requests else await _do()

    # Prefer the interaction layer's confirmation callback; fall back to blocking terminal input if none was injected.
    async def _confirm_dangerous(self, command: str) -> bool:
        print_confirmation(command)
        if self.confirm_fn:
            return await self.confirm_fn(command)
        # Fallback: blocking input
        try:
            answer = input("  Allow? (y/n): ")
            return answer.lower().startswith("y")
        except EOFError:
            return False
