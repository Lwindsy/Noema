"""Regression coverage for thinking mode selection during agent construction."""

import pytest

from agents.agent import Agent


@pytest.mark.parametrize(
    "model, thinking, expected",
    [
        ("claude-opus-4-6", True, "adaptive"),
        ("claude-sonnet-4-5", True, "enabled"),
        ("deepseek-chat", True, "disabled"),
        ("claude-opus-4-6", False, "disabled"),
    ],
)
def test_agent_resolves_thinking_mode(tmp_path, monkeypatch, model, thinking, expected):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    agent = Agent(
        model=model,
        thinking=thinking,
        api_key="test-key",
        anthropic_base_url="http://127.0.0.1:1",
    )

    assert agent._thinking_mode == expected
