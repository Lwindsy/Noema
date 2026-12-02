"""Characterization tests for the agent loop, run against both protocols via a mock LLM."""

from __future__ import annotations

import asyncio

import pytest

from agents.agent import Agent

PROTOCOLS = ["openai", "anthropic"]


def _chat(agent: Agent, *messages: str) -> None:
    async def go():
        for msg in messages:
            await agent.chat(msg)
        await agent.drain_background_skill_tasks()

    asyncio.run(go())


def _tool_results(protocol: str, request: dict) -> dict[str, str]:
    """Map tool-call id -> result content for the results present in a request."""
    out: dict[str, str] = {}
    for m in request["messages"]:
        if protocol == "openai" and m.get("role") == "tool":
            assert m["tool_call_id"] not in out, f"duplicate result for {m['tool_call_id']}"
            out[m["tool_call_id"]] = m["content"]
        if protocol == "anthropic" and isinstance(m.get("content"), list):
            for b in m["content"]:
                if b.get("type") == "tool_result":
                    assert b["tool_use_id"] not in out, f"duplicate result for {b['tool_use_id']}"
                    out[b["tool_use_id"]] = b["content"] if isinstance(b["content"], str) else str(b["content"])
    return out


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_multiple_tool_calls_in_one_turn_are_each_answered_once(env, protocol):
    agent, mock = env(
        protocol,
        [
            {
                "tool_calls": [
                    ("read_file", {"file_path": "a.txt"}),
                    ("read_file", {"file_path": "b.txt"}),
                    ("run_shell", {"command": "echo shell-ok"}),
                ]
            },
            {"text": "all done"},
        ],
    )
    _chat(agent, "read both files")
    assert mock.protocol_errors == []
    results = _tool_results(protocol, mock.requests[1])
    assert len(results) == 3
    joined = "\n".join(results.values())
    assert "alpha" in joined and "beta" in joined and "shell-ok" in joined


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_denied_tool_still_gets_a_result(env, protocol):
    agent, mock = env(
        protocol,
        [
            {"tool_calls": [("run_shell", {"command": "echo hi"})]},
            {"text": "ok"},
        ],
        permission_mode="plan",
    )
    _chat(agent, "try the shell")
    assert mock.protocol_errors == []
    (content,) = _tool_results(protocol, mock.requests[1]).values()
    assert "denied" in content.lower()


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_turn_budget_leaves_history_valid_for_next_message(env, protocol):
    agent, mock = env(
        protocol,
        [
            {"tool_calls": [("run_shell", {"command": "echo 1"}), ("read_file", {"file_path": "a.txt"})]},
            {"text": "resumed fine"},
        ],
        max_turns=1,
    )
    _chat(agent, "first", "second")
    assert mock.protocol_errors == []
    assert len(mock.requests) == 2
    results = _tool_results(protocol, mock.requests[1])
    assert len(results) == 2 and all("skipped" in r.lower() for r in results.values())


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_tool_exception_is_reported_not_raised(env, protocol):
    agent, mock = env(
        protocol,
        [
            {"tool_calls": [("read_file", {"file_path": "a.txt"}), ("read_file", {"file_path": "b.txt"})]},
            {"text": "handled"},
        ],
    )
    original = agent._execute_tool_call

    async def flaky(name, inp):
        if inp.get("file_path") == "b.txt":
            raise RuntimeError("disk on fire")
        return await original(name, inp)

    agent._execute_tool_call = flaky
    _chat(agent, "read")
    assert mock.protocol_errors == []
    joined = "\n".join(_tool_results(protocol, mock.requests[1]).values())
    assert "alpha" in joined and "disk on fire" in joined


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_compact_context_tool_folds_history(env, protocol, monkeypatch):
    monkeypatch.setenv("NOEMA_FOLD_MIN_UTILIZATION", "0")  # test the fold mechanics, not the gate
    agent, mock = env(
        protocol,
        [
            {"tool_calls": [("run_shell", {"command": "echo step1"})]},
            {"tool_calls": [("compact_context", {"reason": "test"})]},
            {"text": "continuing after fold"},
        ],
    )
    _chat(agent, "do a long task")
    assert mock.protocol_errors == []
    assert agent._fold_count == 1
    last_msgs = [m for m in mock.requests[-1]["messages"] if m.get("role") != "system"]
    assert len(last_msgs) <= 3
    assert agent._folded_session_memories[0]["trigger"] == "tool"


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_side_query_tokens_are_counted(env, protocol, monkeypatch):
    monkeypatch.setenv("NOEMA_FOLD_MIN_UTILIZATION", "0")  # test the fold mechanics, not the gate
    # Folding calls a side query (mock usage: 7777 in / 333 out); it is billed, so it must count.
    agent, mock = env(
        protocol,
        [
            {"tool_calls": [("run_shell", {"command": "echo step1"})], "input_tokens": 100},
            {"tool_calls": [("compact_context", {"reason": "test"})], "input_tokens": 100},
            {"text": "done", "input_tokens": 100},
        ],
    )
    _chat(agent, "go")
    assert mock.side_queries >= 1
    assert agent.total_input_tokens >= 300 + 7777
    assert agent.total_output_tokens >= 30 + 333
