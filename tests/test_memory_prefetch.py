"""Regression coverage for memory prefetch query eligibility."""

import asyncio

import pytest

from agents import memory


@pytest.mark.parametrize(
    "query, should_prefetch",
    [
        ("fix the build", True),
        ("帮我整理一下上周讨论的部署方案", True),
        ("かたづけ", True),
        ("テストケース", True),
        ("정리해줘", True),
        ("部署案", False),
        ("继续", False),
        ("好的", False),
        ("continue", False),
    ],
)
def test_memory_prefetch_query_eligibility(tmp_path, monkeypatch, query, should_prefetch):
    monkeypatch.setattr(memory, "get_memory_dir", lambda: tmp_path)
    (tmp_path / "deployment.md").write_text(
        "---\nname: Deployment\ntype: project\n---\nRun the tests before deployment.\n",
        encoding="utf-8",
    )

    async def side_query(system_prompt, user_prompt):
        return '{"selected_memories": ["deployment.md"]}'

    async def prefetch():
        handle = memory.start_memory_prefetch(query, side_query, set(), 0)
        if handle is not None:
            await handle.task
        return handle

    handle = asyncio.run(prefetch())

    assert (handle is not None) == should_prefetch
