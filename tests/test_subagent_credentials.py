"""Regression coverage for credentials passed to child agents."""

import asyncio

import pytest

from agents import agent as agent_module, skills


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
@pytest.mark.parametrize("tool", ["agent", "skill"])
def test_child_agent_inherits_parent_credentials(env, monkeypatch, protocol, tool):
    parent, mock = env(protocol, [])
    child_credentials = []

    class FakeAgent:
        def __init__(self, **kwargs):
            child_credentials.append(
                (kwargs.get("api_key"), kwargs.get("api_base"), kwargs.get("anthropic_base_url"))
            )

        async def run_once(self, prompt):
            return {"text": "Child completed.", "tokens": {"input": 0, "output": 0}}

    monkeypatch.setattr(agent_module, "Agent", FakeAgent)
    if tool == "agent":
        result = asyncio.run(parent._execute_agent_tool({"prompt": "Summarize this example."}))
    else:
        def execute_fork_skill(skill_name, args):
            return {"context": "fork", "prompt": "Summarize this example."}

        monkeypatch.setattr(skills, "execute_skill", execute_fork_skill)
        result = asyncio.run(parent._execute_skill_tool({"skill_name": "summary"}))

    assert result == "Child completed."
    expected_api_base = mock.openai_base + "/" if protocol == "openai" else None
    expected_anthropic_base = mock.anthropic_base if protocol == "anthropic" else None
    assert child_credentials == [("test-key", expected_api_base, expected_anthropic_base)]
