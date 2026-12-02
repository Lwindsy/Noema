"""Prompt caching: stable request prefixes, Anthropic breakpoints and token accounting."""

from __future__ import annotations

import copy

from tests.core.test_agent_loop import _chat

GUIDANCE_MARK = "Runtime Fold Guidance"


def _strip_cache(obj):
    if isinstance(obj, dict):
        return {k: _strip_cache(v) for k, v in obj.items() if k != "cache_control"}
    if isinstance(obj, list):
        return [_strip_cache(v) for v in obj]
    return obj


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content if isinstance(b, dict))


def _without_guidance_anthropic(messages):
    msgs = _strip_cache(copy.deepcopy(messages))
    last = msgs[-1]
    if isinstance(last["content"], list):
        last["content"] = [b for b in last["content"] if GUIDANCE_MARK not in b.get("text", "")]
        if len(last["content"]) == 1 and last["content"][0].get("type") == "text":
            last["content"] = last["content"][0]["text"]
    return msgs


def _script():
    return [
        {"tool_calls": [("read_file", {"file_path": "a.txt"})]},
        {"tool_calls": [("run_shell", {"command": "echo step"})]},
        {"text": "done", "input_tokens": 100, "cache_read": 900, "cache_write": 50},
    ]


def test_anthropic_breakpoints_and_stable_prefix(env, monkeypatch):
    monkeypatch.setenv("NOEMA_PROMPT_CACHE", "1")
    agent, mock = env("anthropic", _script())
    _chat(agent, "go")
    assert mock.protocol_errors == []
    reqs = mock.requests
    assert len(reqs) == 3
    for req in reqs:
        assert isinstance(req["system"], list) and req["system"][0]["cache_control"] == {"type": "ephemeral"}
        assert GUIDANCE_MARK not in req["system"][0]["text"]
        assert req["tools"][-1]["cache_control"] == {"type": "ephemeral"}
        last_blocks = req["messages"][-1]["content"]
        # Guidance is the final, uncached block; the stored block before it carries the breakpoint.
        assert GUIDANCE_MARK in last_blocks[-1]["text"] and "cache_control" not in last_blocks[-1]
        assert last_blocks[-2]["cache_control"] == {"type": "ephemeral"}
        assert all(GUIDANCE_MARK not in _text_of(m["content"]) for m in req["messages"][:-1])
    # Same system prompt on every request, and each request extends the previous one verbatim.
    assert len({r["system"][0]["text"] for r in reqs}) == 1
    for prev, nxt in zip(reqs, reqs[1:]):
        base = _without_guidance_anthropic(prev["messages"])
        assert _strip_cache(nxt["messages"][: len(base)]) == base


def test_cache_off_by_default_for_custom_gateways(env, monkeypatch):
    monkeypatch.delenv("NOEMA_PROMPT_CACHE", raising=False)
    agent, mock = env("anthropic", _script())
    _chat(agent, "go")
    assert "cache_control" not in repr(mock.requests)


def test_anthropic_usage_counts_cached_tokens(env, monkeypatch):
    monkeypatch.setenv("NOEMA_PROMPT_CACHE", "1")
    agent, mock = env("anthropic", _script())
    _chat(agent, "go")
    # Last call: 100 uncached + 900 cache read + 50 cache write = real prompt size 1050.
    assert agent.last_input_token_count == 1050
    assert agent.total_cache_read_tokens == 900
    assert agent.total_cache_write_tokens == 50
    assert agent.total_input_tokens == 100 + 100 + 1050


def test_openai_system_message_is_stable_and_cached_tokens_counted(env):
    agent, mock = env("openai", _script())
    _chat(agent, "go")
    assert mock.protocol_errors == []
    systems = {r["messages"][0]["content"] for r in mock.requests}
    assert len(systems) == 1 and GUIDANCE_MARK not in systems.pop()
    assert GUIDANCE_MARK in _text_of(mock.requests[-1]["messages"][-1]["content"])
    assert agent.total_cache_read_tokens == 900
