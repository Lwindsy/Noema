import asyncio
import json
from dataclasses import replace

import pytest

from agents.ci.bench.task import Task
from agents.ci.skills.skill_learn import PATCH_LIMIT, learn_skill
from agents.ci.skills.skill_store import SkillStore

TASK = Task(
    id="first",
    source="fixture",
    split="dev",
    language="python",
    repo="Example/One",
    failed_sha="a" * 40,
    reference_fix_sha="b" * 40,
    failed_at="2025-01-01T00:00:00Z",
    workflow_path="ci.yml",
    job_name="test",
    step_name="run",
    repro_command="pytest",
    env=None,
    log_snapshot="logs/first.txt",
)
DOSSIER = dict(
    signature="python::ImportError::missing <NAME>",
    variables=["fixture"],
    errors=[dict(tool="python", message="cannot import fixture")],
    failing=dict(command="pytest -q"),
)
RESULT = dict(verdict="fixed", policy={"reject": [], "flag": []}, ci_passes=2, local_env={"status": "reproduced"})
HYPOTHESES = [dict(hypothesis=s, status=s, verification="pytest -q") for s in ("confirmed", "refuted", "active")]
CONTENT = dict(
    description="Repair an import.", body="1. Find the import.", forbidden=["skip the test"], verify="pytest -q"
)
DRAFT = dict(name="repair-import", **CONTENT)
EXTRACTED = {"skills": [DRAFT]}
MERGED = dict(
    action="merge",
    reason="Independent evidence",
    target_skill=DRAFT["name"],
    merged=CONTENT | {"body": "1. Verify the supported import.\n2. Run tests."},
)


class Model:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []
        self.meter = dict(
            input_tokens=100, output_tokens=20, cache_read_tokens=30, cache_write_tokens=10, cost_usd=1.0, requests=4
        )

    async def __call__(self, prompt, evidence):
        self.calls.append((prompt, json.loads(evidence)))
        self.meter["input_tokens"] += 8
        self.meter["output_tokens"] += 2
        self.meter["cache_read_tokens"] += 3
        self.meter["cache_write_tokens"] += 1
        self.meter["cost_usd"] += 0.125
        self.meter["requests"] += 1
        value = next(self.replies)
        if isinstance(value, Exception):
            raise value
        return value if isinstance(value, str) else json.dumps(value)


def run(store, replies=(), *, task=TASK, result=RESULT, dossier=DOSSIER, patch=b"fix", baseline=False):
    model = Model(replies)
    outcome = asyncio.run(
        learn_skill(
            store,
            task,
            result,
            dossier,
            HYPOTHESES,
            patch,
            model,
            min_ci_passes=2,
            usage_snapshot=lambda: model.meter,
            baseline_reproduced=baseline,
        )
    )
    count = len(model.calls)
    assert outcome["usage"] == dict(
        input_tokens=8 * count,
        output_tokens=2 * count,
        cache_read_tokens=3 * count,
        cache_write_tokens=count,
        cost_usd=0.125 * count,
        requests=count,
    )
    assert "cost_usd" not in outcome
    return outcome, model.calls


@pytest.mark.parametrize("metered", [False, True])
def test_optional_and_sparse_snapshots(tmp_path, metered):
    snapshots = iter(
        [{"output_tokens": 9, "old_counter": 1}, {"output_tokens": 11, "cache_read_tokens": 3, "new_counter": 4}]
    )
    options = dict(usage_snapshot=lambda: next(snapshots)) if metered else {}
    model = Model([EXTRACTED])
    result = asyncio.run(
        learn_skill(
            SkillStore(tmp_path, False), TASK, RESULT, DOSSIER, HYPOTHESES, b"fix", model, min_ci_passes=2, **options
        )
    )
    assert result["learned"] and len(model.calls) == 1
    assert result["usage"] == dict(
        input_tokens=0,
        output_tokens=2 if metered else 0,
        cache_read_tokens=3 if metered else 0,
        cache_write_tokens=0,
        cost_usd=0,
        **({"old_counter": -1, "new_counter": 4} if metered else {}),
    )


@pytest.mark.parametrize(
    "changes",
    [
        dict(verdict="gave_up"),
        dict(policy={"reject": ["skip"]}),
        dict(policy={}),
        dict(ci_passes=1),
        dict(ci_passes=None),
        dict(local_env={"status": "blocked"}),
    ],
)
def test_learning_gates_use_no_model(tmp_path, changes):
    store = SkillStore(tmp_path, True)
    outcome, calls = run(store, result=RESULT | changes)
    assert not outcome["learned"] and outcome["action"] == "none" and outcome["reason"] and not calls
    assert not list(tmp_path.iterdir())


def test_add_uses_code_owned_identity_and_bounded_materials(tmp_path):
    store = SkillStore(tmp_path, True)
    secret = "ghp_" + "s" * 32
    outcome, calls = run(
        store,
        [EXTRACTED],
        patch=secret + "\n" + "x" * PATCH_LIMIT + "TAIL",
        result=RESULT | {"local_env": {"status": "not_reproduced"}},
        baseline=True,
    )
    assert len(calls) == 1 and outcome["learned"] and outcome["action"] == "add"
    payload = calls[0][1]
    assert payload["patch_truncated"] and len(payload["patch"]) == PATCH_LIMIT
    assert secret not in payload["patch"] and "TAIL" not in payload["patch"]
    assert payload["hypotheses"] == HYPOTHESES[:2] and payload["verification_command"] == "pytest -q"
    assert payload["signature"] == DOSSIER["signature"] and payload["primary_error"] == "cannot import fixture"
    s = store.get(outcome["name"])
    assert (s.signature, s.variables, s.language) == (DOSSIER["signature"], ["fixture"], TASK.language)
    assert (s.repo, s.available_from, s.scope, s.status) == (TASK.repo, TASK.failed_at, "repo", "candidate")
    assert s.provenance == [dict(task_id="first", ci_passes=2)] and s.helped_repos == [TASK.repo]
    assert run(store)[0]["action"] == "none"


@pytest.mark.parametrize("layered,repo,promoted", [(True, "org/two", True), (False, "example/one", False)])
def test_merge_publishes_revision_and_independent_help(tmp_path, layered, repo, promoted):
    store = SkillStore(tmp_path, layered)
    run(store, [EXTRACTED])
    task = replace(TASK, id="second", repo=repo, failed_at="2025-02-01T00:00:00Z")
    outcome, calls = run(store, [EXTRACTED, MERGED], task=task)
    assert outcome["action"] == "merge" and outcome["learned"]
    assert [s["name"] for s in calls[1][1]["existing_skills"]] == [DRAFT["name"]]
    (skill,) = store.list_all()
    assert skill.body == MERGED["merged"]["body"] and skill.provenance[-1] == dict(task_id="second", ci_passes=2)
    assert len(skill.provenance) == 2 and skill.helped_repos == ([TASK.repo, repo] if promoted else [TASK.repo])
    assert (skill.scope, skill.global_from) == (("global", task.failed_at) if promoted else ("repo", None))


@pytest.mark.parametrize("foreign_repo,signature", [(True, DOSSIER["signature"]), (False, "another signature")])
def test_nonmatching_skills_excluded_and_name_collision_preserved(tmp_path, foreign_repo, signature):
    store = SkillStore(tmp_path, not foreign_repo)
    run(store, [EXTRACTED])
    task = replace(TASK, id="second", repo="org/two" if foreign_repo else TASK.repo)
    outcome, calls = run(store, [EXTRACTED], task=task, dossier=DOSSIER | dict(signature=signature))
    assert len(calls) == 1 and outcome["action"] == "add" and outcome["name"] == "repair-import-2"
    assert store.get(DRAFT["name"]).provenance == [dict(task_id="first", ci_passes=2)]


@pytest.mark.parametrize(
    "decision,action",
    [
        (MERGED | {"target_skill": "outside"}, "add"),
        (dict(action="add", reason="distinct"), "add"),
        (dict(action="discard", reason="redundant"), "discard"),
    ],
)
def test_maintenance_decision(tmp_path, decision, action):
    store = SkillStore(tmp_path, True)
    run(store, [EXTRACTED])
    original = store.get(DRAFT["name"])
    outcome, calls = run(store, [EXTRACTED, decision], task=replace(TASK, id="second"))
    assert len(calls) == 2 and outcome["action"] == action and outcome["reason"]
    assert store.get(DRAFT["name"]) == original
    if action == "add":
        assert store.get(outcome["name"]).body == DRAFT["body"]
    else:
        assert not outcome["learned"] and store.list_all() == [original]


@pytest.mark.parametrize(
    "reply",
    [
        "```json\n{}\n```",
        {"skills": []},
        {"skills": [CONTENT]},
        {"skills": [DRAFT | {"body": ""}]},
        {"skills": [DRAFT | {"forbidden": 2}]},
        {"skills": [DRAFT, DRAFT]},
        RuntimeError("private diagnostic"),
    ],
)
def test_bad_or_empty_extraction_never_writes(tmp_path, reply):
    store = SkillStore(tmp_path, True)
    outcome, calls = run(store, [reply])
    assert len(calls) == 1 and outcome["action"] == "none" and "private diagnostic" not in outcome["reason"]
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "reply",
    ["not JSON", dict(action="merge", target_skill="repair-import", reason="same"), RuntimeError("private diagnostic")],
)
def test_failed_maintenance_keeps_original_and_charges_both_calls(tmp_path, reply):
    store = SkillStore(tmp_path, True)
    run(store, [EXTRACTED])
    original = store.list_all()
    outcome, calls = run(store, [EXTRACTED, reply], task=replace(TASK, id="second"))
    assert len(calls) == 2 and not outcome["learned"] and outcome["action"] == "none" and outcome["reason"]
    assert store.list_all() == original


@pytest.mark.parametrize("command", ["pytest test_import.py", ""])
def test_wrapped_proposal_uses_only_supported_fields_and_defaults(tmp_path, command):
    store = SkillStore(tmp_path, False)
    item = dict(
        name=" Fix IMPORT / Regression! ",
        description="A {repair}",
        body="Steps",
        repo="other/repo",
        signature="invented",
        stats={"succeeded": 42},
    )
    raw = "Suggestion:\n```json\n" + json.dumps(dict(skills=[item], extra=True)) + '\n```\nThen {"skills": []}'
    outcome, _ = run(
        store, [raw], task=replace(TASK, repro_command=None), dossier=DOSSIER | {"failing": {"command": command}}
    )
    skill = store.get(outcome["name"])
    assert (skill.name, skill.description, skill.body) == ("fix-import-regression", "A {repair}", "Steps")
    assert skill.forbidden == [] and skill.verify == command and skill.repo == TASK.repo
    assert skill.signature == DOSSIER["signature"] and skill.stats["succeeded"] == 0


@pytest.mark.parametrize("name,expected", [("A" * 130, "a" * 120), ("../outside", "outside"), ("CON", "skill-con")])
def test_model_name_normalization(tmp_path, name, expected):
    store = SkillStore(tmp_path, False)
    outcome, _ = run(store, [dict(skills=[DRAFT | {"name": name}])])
    assert outcome["action"] == "add" and store.get(expected).name == expected


def test_retired_skill_is_excluded_and_maintainer_accepts_partial_draft(tmp_path):
    store = SkillStore(tmp_path, True)
    run(store, [EXTRACTED])
    retired = store.update(DRAFT["name"], status="retired")
    added, calls = run(store, [EXTRACTED], task=replace(TASK, id="second"))
    assert len(calls) == 1 and added["name"] == "repair-import-2"
    decision = dict(
        action="merge",
        target_skill=added["name"],
        extra=True,
        merged=dict(description="Revised", body="Merged steps", global_from=TASK.failed_at),
    )
    outcome, calls = run(
        store, [EXTRACTED, "Decision: " + json.dumps(decision) + " (done)"], task=replace(TASK, id="third")
    )
    assert [s["name"] for s in calls[1][1]["existing_skills"]] == [added["name"]]
    assert outcome["action"] == "merge" and store.get(retired.name) == retired
    merged = store.get(added["name"])
    assert (merged.body, merged.forbidden, merged.verify, merged.global_from) == ("Merged steps", [], "pytest -q", None)
