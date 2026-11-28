"""Regression coverage for plan mode approval."""

import asyncio
from pathlib import Path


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
