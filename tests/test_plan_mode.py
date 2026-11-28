"""Regression coverage for plan mode approval."""

import asyncio
from pathlib import Path

import pytest


def test_plan_approval_awaits_callback_with_plan_text(env):
    agent, _ = env("anthropic", [], permission_mode="plan")
    plan = "# Plan\n\nUpdate the café menu.\n"
    Path(agent._plan_file_path).write_text(plan, encoding="utf-8")

    async def approve(plan_content):
        assert plan_content == plan
        return {"choice": "keep-planning"}

    agent.set_plan_approval_fn(approve)
    result = asyncio.run(agent._execute_plan_mode_tool("exit_plan_mode"))

    assert "Please revise your plan" in result


@pytest.mark.parametrize(
    "choice, expected_mode",
    [
        ("execute", "acceptEdits"),
        ("clear-and-execute", "acceptEdits"),
        ("manual-execute", "default"),
        ("keep-planning", "plan"),
    ],
)
def test_plan_approval_updates_permission_mode_and_prompt(env, choice, expected_mode):
    agent, _ = env("openai", [], permission_mode="default")
    original_prompt = agent._system_prompt

    asyncio.run(agent._execute_plan_mode_tool("enter_plan_mode"))
    plan_prompt = agent._system_prompt
    assert "Plan Mode Active" in plan_prompt
    Path(agent._plan_file_path).write_text("# Plan\n\nUpdate the menu.\n", encoding="utf-8")

    async def approve(plan_content):
        return {"choice": choice}

    agent.set_plan_approval_fn(approve)
    asyncio.run(agent._execute_plan_mode_tool("exit_plan_mode"))

    assert agent.permission_mode == expected_mode
    expected_prompt = plan_prompt if choice == "keep-planning" else original_prompt
    assert agent._system_prompt == expected_prompt
    assert agent._openai_messages[0]["content"] == expected_prompt
