import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from agents.ci.skills.skill_retrieve import retrieve_skills
from agents.ci.skills.skill_store import Skill, SkillStore

REPOS = ["org/a", "org/b", "org/c"]
SIGNATURE = "pytest::ImportError::cannot import <NAME>"
ZERO_USAGE = dict(input_tokens=0, output_tokens=0, cache_read_tokens=0, cache_write_tokens=0, cost_usd=0.0)


def day(number):
    return f"2025-02-{number:02}T00:00:00Z"


def skill(name, *, repo=REPOS[0], learned=1, **fields):
    data = dict(
        description=f"Repair {name}",
        signature=SIGNATURE,
        variables=[],
        language="python",
        provenance=[],
        forbidden=["skipping the test"],
        verify="pytest",
        body=f"Steps for {name}.",
    )
    return Skill(name=name, repo=repo, available_from=day(learned), **(data | fields))


def retrieve(store, *, repo=REPOS[0], when=20, variables=(), **options):
    options.setdefault("side_query", AsyncMock(return_value="[]"))
    return asyncio.run(retrieve_skills(store, repo, day(when), SIGNATURE, list(variables), "Import failed", **options))


@pytest.mark.parametrize("layered", [False, True])
def test_timeline_excludes_future_sources_and_premature_global_access(tmp_path, layered):
    store = SkillStore(tmp_path, layered)
    history = []
    for i in range(12):
        source = REPOS[i % 3]
        learned = i // 2 + 1
        promotion = learned + 2 if i % 2 == 0 else None
        name = f"skill-{i:02}"
        store.add(skill(name, repo=source, learned=learned))
        if promotion:
            store.record_helped(name, REPOS[(i + 1) % 3], day(promotion))
        history.append((name, source, learned, promotion))

    for when in range(1, 10):
        for repo in REPOS:
            result = retrieve(store, repo=repo, when=when, top_k=len(history))
            expected = {
                name
                for name, source, learned, promotion in history
                if learned < when and (source == repo or layered and promotion and promotion < when)
            }
            assert {name for name, _ in result.candidates} == expected


def test_rank_by_signature_status_overlap_and_name(tmp_path):
    store = SkillStore(tmp_path, False)
    for name in ["g", "f", "e", "d", "c"]:
        store.add(skill(name))
    store.add(skill("b", variables=["x", "x"]))
    store.add(skill("a", status="active"))
    store.add(skill("elsewhere", status="active", signature=SIGNATURE.lower(), variables=["x"]))
    assert retrieve(store, variables=["x", "x"]).candidates == [
        ("a", 110),
        ("b", 101),
        ("c", 100),
        ("d", 100),
        ("e", 100),
    ]


def test_no_candidates_skips_model(tmp_path):
    query = AsyncMock()
    result = retrieve(SkillStore(tmp_path, True), side_query=query)
    query.assert_not_awaited()
    assert result.candidates == result.skills_injected == []
    assert result.skills_text == "" and result.reason == "no_candidates"
    assert result.usage == ZERO_USAGE


def test_catalog_selection_metering_and_exact_lookup(tmp_path):
    store = SkillStore(tmp_path, False)
    for name in ["first", "second", "third"]:
        store.add(skill(name))
    counters = dict(input_tokens=10, cache_read_tokens=8, cost_usd=1.0)

    async def choose(system, user):
        payload = json.loads(user)
        assert payload["failure_summary"] == "Import failed" and payload["max_selected"] == 2
        assert payload["candidates"] == [
            dict(name=n, description=f"Repair {n}", signature=SIGNATURE, status="candidate")
            for n in ("first", "second", "third")
        ]
        counters.update(input_tokens=20, output_tokens=5, cache_read_tokens=11, cache_write_tokens=4, cost_usd=1.125)
        return '["unknown","third","third","first","second"]'

    query = AsyncMock(side_effect=choose)
    result = retrieve(store, side_query=query, usage_snapshot=lambda: counters)
    query.assert_awaited_once()
    assert result.skills_injected == ["third", "first"] and result.reason is None
    assert result.usage == dict(
        input_tokens=10, output_tokens=5, cache_read_tokens=3, cache_write_tokens=4, cost_usd=0.125
    )
    for name in result.skills_injected:
        full = result.skill_lookup(name)
        for text in (name, f"Repair {name}", f"Steps for {name}.", "skipping the test", "pytest"):
            assert text in full
    assert result.skills_text == result.skill_lookup("third") + "\n\n" + result.skill_lookup("first")
    assert result.skill_lookup("second") == result.skill_lookup("../first") == result.skill_lookup("")
    assert "Steps for" not in result.skill_lookup("second")


@pytest.mark.parametrize(
    "reply", ['```json\n["s"]\n```', 'My choice: ["s"]. Done.', '{"selected":["s"]}', '[note] ["s"] followed by []']
)
def test_first_json_array_in_wrapped_reply(tmp_path, reply):
    store = SkillStore(tmp_path, False)
    store.add(skill("s"))
    result = retrieve(store, side_query=AsyncMock(return_value=reply))
    assert result.skills_injected == ["s"] and result.reason is None and result.usage == ZERO_USAGE


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        ('["s"', "invalid_selection"),
        ('{"selected":"s"}', "invalid_selection"),
        ('["s",null]', "invalid_selection"),
        ("NaN", "invalid_selection"),
        ("[]", "none_selected"),
        ('["elsewhere"]', "none_selected"),
        (OSError("unavailable"), "selection_failed: OSError"),
    ],
)
def test_unusable_model_response_is_metered(tmp_path, reply, reason):
    store = SkillStore(tmp_path, False)
    store.add(skill("s"))
    query = AsyncMock(side_effect=reply) if isinstance(reply, Exception) else AsyncMock(return_value=reply)
    snapshots = iter([dict(output_tokens=9), dict(output_tokens=12, cost_usd=0.125)])
    result = retrieve(store, side_query=query, usage_snapshot=lambda: next(snapshots))
    assert result.reason == reason and result.skills_injected == [] and result.skills_text == ""
    assert result.usage == ZERO_USAGE | dict(output_tokens=3, cost_usd=0.125)


def test_truncated_entries_share_budget_and_lookup_retains_full_text(tmp_path):
    store = SkillStore(tmp_path, False)
    for name in ("a", "b"):
        store.add(skill(name, body=name * 7000))
    query = AsyncMock(return_value='["a","b"]')
    result = retrieve(store, side_query=query)
    assert result.usage == ZERO_USAGE
    assert len(result.skills_text) == 6000 and result.skills_text.count("[truncated]") == 2
    for name in ("a", "b"):
        assert f"# {name}" in result.skills_text and name * 7000 in result.skill_lookup(name)
    for limit in (0, 1, 3, 4, 17):
        assert len(retrieve(store, side_query=query, max_chars=limit).skills_text) <= limit
