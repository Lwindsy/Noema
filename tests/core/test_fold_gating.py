"""Utilization gate for model-initiated folds, and the post-fold continuation prompt."""

from __future__ import annotations

import pytest

from tests.core.test_agent_loop import PROTOCOLS, _chat, _tool_results


@pytest.fixture(autouse=True)
def _default_gate(monkeypatch):
    monkeypatch.delenv("NOEMA_FOLD_MIN_UTILIZATION", raising=False)


def _last_text(protocol: str, request: dict) -> str:
    return "\n".join(_tool_results(protocol, request).values())


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_fold_refused_at_low_utilization(env, protocol):
    agent, mock = env(
        protocol,
        [
            {"tool_calls": [("run_shell", {"command": "echo a"})], "input_tokens": 1000},
            {"tool_calls": [("compact_context", {"reason": "reset"})], "input_tokens": 1200},
            {"text": "done", "input_tokens": 1300},
        ],
    )
    _chat(agent, "go")
    assert agent._fold_count == 0 and agent.fold_refusals == 1
    assert "Not folded" in _last_text(protocol, mock.requests[2])


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_fold_allowed_at_high_utilization(env, protocol):
    agent, mock = env(
        protocol,
        [
            {"tool_calls": [("run_shell", {"command": "echo a"})], "input_tokens": 1000},
            # effective window is 180K for unknown models; 150K is ~83% full.
            {"tool_calls": [("compact_context", {"reason": "long"})], "input_tokens": 150_000},
            {"text": "done", "input_tokens": 2000},
        ],
    )
    _chat(agent, "go")
    assert agent._fold_count == 1 and agent.fold_refusals == 0


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_refusal_does_not_reset_failure_streak(env, protocol):
    missing = ("read_file", {"file_path": "missing.txt"})
    agent, mock = env(
        protocol,
        [
            {"tool_calls": [missing]},
            {"tool_calls": [missing]},
            {"tool_calls": [("compact_context", {})]},  # refused: streak is 2
            {"tool_calls": [missing]},  # streak 3
            {"tool_calls": [("compact_context", {})]},  # allowed after 3 consecutive failures
            {"text": "done"},
        ],
    )
    _chat(agent, "go")
    assert agent.fold_refusals == 1
    assert agent._fold_count == 1


def test_gate_can_be_disabled(env, monkeypatch):
    monkeypatch.setenv("NOEMA_FOLD_MIN_UTILIZATION", "0")
    agent, _ = env(
        "openai",
        [
            {"tool_calls": [("run_shell", {"command": "echo a"})], "input_tokens": 1000},
            {"tool_calls": [("compact_context", {})], "input_tokens": 1200},
            {"text": "done"},
        ],
    )
    _chat(agent, "go")
    assert agent._fold_count == 1 and agent.fold_refusals == 0


@pytest.mark.parametrize("protocol", PROTOCOLS)
def test_folded_state_tells_the_model_to_keep_going(env, protocol, monkeypatch):
    monkeypatch.setenv("NOEMA_FOLD_MIN_UTILIZATION", "0")
    agent, mock = env(
        protocol,
        [
            {"tool_calls": [("run_shell", {"command": "echo a"})]},
            {"tool_calls": [("compact_context", {})]},
            {"text": "done"},
        ],
    )
    _chat(agent, "go")
    sent = repr(mock.requests[-1]["messages"])
    assert "Do not stop to ask the user" in sent


def test_guidance_states_the_gate(env):
    agent, _ = env("openai", [{"text": "hi"}])
    agent._refresh_runtime_system_prompt()
    assert "only when context utilization is at least 50%" in agent._runtime_guidance
