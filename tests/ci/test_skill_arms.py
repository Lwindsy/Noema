import asyncio
import json
from dataclasses import replace

import pytest

from agents.ci.bench.crb_import import write_log_snapshot
from agents.ci.bench.task import write_tasks
from agents.ci.experiment.replay_config import validate_config
from agents.ci.github.github_api import DEFAULT_ORG
from agents.ci.repair import task_runner as runner
from agents.ci.repair.fix_flow import initial_result, run_fix
from agents.ci.skills import replay_skills as arms
from agents.ci.skills.replay_skills import _call as call_skill_model
from agents.ci.skills.skill_learn import EXTRACTOR, MAINTAINER
from agents.ci.skills.skill_retrieve import SELECTION_PROMPT
from agents.ci.skills.skill_store import SkillStore
from agents.pricing import estimate_cost
from eval import run_ci_replay as replay
from eval.run_ci_replay import run_one as run_worker_task
from tests.ci.test_task_runner import configuration, local_task
from tests.ci.test_workspace import task as make_task
from tests.mock_llm import MockLLM

SKILLS = dict(
    base_run="base", top_k=5, max_selected=2, max_chars=2000, promote_after=1, retire_after=1, repo_identity="task"
)


def config(arm="no-skill"):
    cfg = configuration() | dict(run_name=arm, arm=arm, workers=1, total_cost_usd=100, learning={"ci_passes": 2})
    if arm != "no-skill":
        cfg["skills"] = SKILLS.copy()
    return cfg


@pytest.mark.parametrize("key", list(SKILLS))
def test_skill_configuration_requires_each_field(key):
    cfg = config("layered-skill")
    validate_config(cfg)
    del cfg["skills"][key]
    with pytest.raises(ValueError):
        validate_config(cfg)


@pytest.mark.parametrize(
    "updates",
    [
        dict(workers=2),
        dict(arm="no-skill"),
        dict(learning=None),
        dict(skills=SKILLS | {"promote_after": 0}),
        dict(skills=SKILLS | {"top_k": -1}),
        dict(skills=SKILLS | {"repo_identity": "other"}),
        dict(skills=SKILLS | {"repo_identity": "eval_repo"}),
    ],
)
def test_invalid_skill_configuration(updates):
    with pytest.raises(ValueError):
        validate_config(config("repo-skill") | updates)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
def test_skill_query_uses_repair_transport_and_pricing(env, protocol, monkeypatch):
    attempts = []
    original = MockLLM._handler

    def flaky(server):
        handler = original(server)
        dispatch = getattr(handler, "_" + protocol)

        def request(self, req):
            attempts.append(req)
            if len(attempts) == 1:
                return self._json(503, {"error": {"message": "temporarily unavailable"}})
            return dispatch(self, req)

        setattr(handler, "_" + protocol, request)
        return handler

    monkeypatch.setattr(MockLLM, "_handler", flaky)
    _, server = env(protocol, [])
    monkeypatch.setenv("FIXTURE_KEY", "fixture-key")
    role = dict(
        model="gpt-5-nano",
        protocol=protocol,
        api_key_env="FIXTURE_KEY",
        api_base=server.anthropic_base if protocol == "anthropic" else server.openai_base,
    )
    if protocol == "openai":
        role["reasoning_effort"] = "none"

    async def probe(*, side_query, usage_snapshot):
        assert usage_snapshot()["cost_usd"] == 0
        assert await side_query("Select", "[]") == "[]"
        return usage_snapshot()

    usage = arms._call(role, str, probe)
    assert len(attempts) == 2 and server.side_queries == 1
    assert usage["input_tokens"] == 7777 and usage["output_tokens"] == 333
    assert usage["cost_usd"] == pytest.approx(estimate_cost(role["model"], 7777, 333)[0])
    monkeypatch.setenv("FIXTURE_KEY", "")
    with pytest.raises(ValueError, match="configured repair credential"):
        arms._call(role, str, probe)
    assert server.side_queries == 1


@pytest.fixture
def trial(tmp_path, monkeypatch):
    imported, work = tmp_path / "import", tmp_path / "work"
    (imported / "tasks").mkdir(parents=True)
    (imported / "logs").mkdir()
    days = [1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9]
    owners = ["a", "a", "a", "b", "c", "c", "a", "b", "c", "a", "b"]
    tasks = [
        replace(
            make_task("a" * 40, "b" * 40),
            id=f"sample-{i:02}",
            repo=f"org/{owners[i]}",
            failed_at=f"2025-01-{day:02}T00:00:00Z",
            log_snapshot=f"logs/sample-{i:02}.txt",
        )
        for i, day in enumerate(days)
    ]
    for t in tasks:
        write_log_snapshot(imported / t.log_snapshot, [("build", "failure")])
    write_tasks(imported / "tasks/dev.jsonl", reversed(tasks))
    by_id = {t.id: t for t in tasks}
    repaired, retrieved, models, prepared = [], [], [], []
    now = [1000.0]
    monkeypatch.setattr(arms, "monotonic", lambda: now[0])
    monkeypatch.setattr(runner, "monotonic", lambda: now[0])
    monkeypatch.setattr(replay, "monotonic", lambda: now[0])
    monkeypatch.setattr(replay, "_git_commit", lambda: "fixture-commit")
    monkeypatch.setenv("FIXTURE_KEY", "local-test-key")
    monkeypatch.setattr(runner, "checkout_workspace", lambda *a, **kw: None)
    monkeypatch.setattr(runner, "triage", lambda *a, **kw: dict(category="code", reason="fixture"))

    def dossier(t, *args):
        return dict(
            signature="fixture-error",
            variables=["fixture"],
            failing={"command": "pytest -q"},
            errors=[dict(tool="python", message=t.id)],
        )

    monkeypatch.setattr(runner, "build_dossier", dossier)
    monkeypatch.setattr(runner, "_outer", lambda *a: lambda *b: dict(status="pass"))
    prepare = runner.LocalEnvironment.prepare

    def track_prepare(local, t, *args, **kwargs):
        prepared.append(t.id)
        return prepare(local, t, *args, **kwargs)

    monkeypatch.setattr(runner.LocalEnvironment, "prepare", track_prepare)

    def repair(task, arm, model, state, session, out_dir, **kwargs):
        session._record_injection()
        now[0] += 10
        repaired.append((arm, task))
        assert state.budget_used["turns"] == state.budget_used["cost_usd"] == 0
        if arm == "no-skill":
            assert session.skills_text is None and session.tools.skill_lookup is None
            assert "query_skill" not in {d["name"] for d in session.tools.definitions()}
            assert session.tools.definitions() == runner.RepairTools(session.workspace, state, None, None).definitions()
        else:
            assert session.skills_text and session.tools.skill_lookup
            name = session.skills_text.splitlines()[0][2:]
            assert session.tools.skills_injected == {name}
            assert "Fix" in session.tools.skill_lookup(name)
            assert "skills_used" in session.tools._schemas["finish"]["input_schema"]["properties"]
        r = initial_result(task, arm, model, state.triage)
        r["verdict"] = "error" if task in ("sample-04", "sample-09") else "fixed"
        if arm != "no-skill" and task == "sample-06":
            r["verdict"] = "budget_exceeded"
        else:
            state.record_hypothesis(f"{arm} {task}", ["log"], "pytest", ["source.py"])
            declaration = dict(skills_used=[name]) if arm != "no-skill" else {}
            session.tools.execute("finish", dict(outcome="submit", summary="fixture", **declaration))
            r.update(finish_called=True, skills_used=session.tools.declared_skills)
        r["usage"]["repair"]["cost_usd"] = r["usage"]["cost_usd"] = 0.1
        if r["verdict"] == "fixed":
            state.confirm_hypothesis()
            (out_dir / "patch.diff").write_text(f"patch from {arm} {task}", encoding="utf-8")
            r["patch"] = "patch.diff"
        return r

    monkeypatch.setattr(runner, "run_fix", repair)
    retrieve = arms.retrieve_skills

    async def checked(store, repo, when, signature, variables, summary, **kwargs):
        for s in store.visible(repo, when):
            assert all(by_id[p["task_id"]].failed_at < when for p in s.provenance)
            assert s.repo == repo or (store.layered and s.scope == "global" and s.global_from < when)
        retrieved.append((store.layered, summary))
        return await retrieve(store, repo, when, signature, variables, summary, **kwargs)

    monkeypatch.setattr(arms, "retrieve_skills", checked)
    draft = dict(name="fix-import", description="Fix import", body="Fix the import.", forbidden=[], verify="pytest")

    def call(role, clean, op, *args, **kwargs):
        now[0] += 2 if op is checked else 3
        count = 0

        async def query(system, user):
            nonlocal count
            count += 1
            data = json.loads(user)
            models.append((system, data))
            if system == SELECTION_PROMPT:
                return json.dumps(
                    [] if data["failure_summary"] in ("sample-02", "sample-08") else [data["candidates"][0]["name"]]
                )
            if system == EXTRACTOR:
                assert data["patch"].endswith(data["primary_error"])
                assert data["patch"] == "patch from " + data["hypotheses"][0]["hypothesis"]
                return json.dumps({"skills": [draft]})
            assert system == MAINTAINER
            return json.dumps(dict(action="merge", target_skill=data["existing_skills"][0]["name"], merged=draft))

        return asyncio.run(
            op(
                *args,
                **kwargs,
                side_query=query,
                usage_snapshot=lambda: dict(output_tokens=2 * count, cost_usd=0.01 * count),
            )
        )

    monkeypatch.setattr(arms, "_call", call)

    def one(t, cfg, root, out, work_root):
        return runner.run_task(t, cfg, out / "tasks" / t.id, work_root, import_dir=root, defer_skill_updates=True)

    monkeypatch.setattr(replay, "run_one", one)

    def run(arm, **updates):
        path = tmp_path / f"{arm}.json"
        runner.save(path, config(arm) | updates)
        return replay.replay(path, imported, tmp_path / ("base" if arm == "no-skill" else arm), work)

    return tasks, run, repaired, retrieved, models, prepared


def test_paired_arms_time_isolation_and_recovery(trial, tmp_path, monkeypatch):
    tasks, run, repaired, retrieved, models, prepared = trial
    by_task = {t.id: t for t in tasks}
    run("no-skill")
    assert not retrieved and not models and not (tmp_path / "base/skills").exists()
    assert not (tmp_path / "base/skill_events.jsonl").exists()
    load = arms.read

    def row(arm, t):
        return load(tmp_path / arm / "tasks" / t.id / "result.json")

    for t in tasks:
        assert row("base", t)["skills_injected"] == [] and row("base", t)["shared_from"] is None

    for arm in ("repo-skill", "layered-skill"):
        out = tmp_path / arm
        start_calls, start_envs = len(models), len(prepared)
        if arm == "layered-skill":
            prepare = arms._prepare_update

            def stop_before_update(t, *args):
                if t == tasks[1]:
                    raise OSError("interrupted after repair result")
                return prepare(t, *args)

            with monkeypatch.context() as m:
                m.setattr(arms, "_prepare_update", stop_before_update)
                with pytest.raises(OSError, match="after repair result"):
                    run(arm)
            assert not row(arm, tasks[1])["skill_updates_complete"] and repaired.count((arm, tasks[1].id)) == 1
            write = arms.atomic_write

            def interrupt(path, data):
                if path == out / "skill_events.jsonl" and b'"sample-01"' in data:
                    raise OSError("interrupted after store publication")
                write(path, data)

            with monkeypatch.context() as m:
                m.setattr(arms, "atomic_write", interrupt)
                with pytest.raises(OSError, match="interrupted"):
                    run(arm)
            assert not row(arm, tasks[1])["skill_updates_complete"]
            assert (out / "tasks" / tasks[1].id / "skill_update.json").is_file()
        assert run(arm)["stop_reason"] == "complete"
        assert [i for layered, i in retrieved if layered == (arm == "layered-skill")] == [t.id for t in tasks]
        for t in tasks:
            r = row(arm, t)
            assert r["skill_updates_complete"]
            assert r["skill_seconds"] == 2 + 3 * (r["verdict"] == "fixed")
            assert r["wall_seconds"] == 10 + r["skill_seconds"]
            assert r["usage"]["cost_usd"] == pytest.approx(0.1 + r["usage"]["skills"]["cost_usd"])
            if not r["skills_injected"]:
                assert r["shared_from"] == "no-skill" and (arm, t.id) not in repaired
                for key, value in row("base", t).items():
                    if key not in {"usage", "arm", "shared_from", "skill_seconds", "wall_seconds"}:
                        assert r[key] == value
            else:
                assert r["shared_from"] is None and repaired.count((arm, t.id)) == 1
        assert row(arm, tasks[3])["shared_from"] == row(arm, tasks[4])["shared_from"] == "no-skill"
        assert bool(row(arm, tasks[5])["skills_injected"]) == (arm == "layered-skill")
        assert row(arm, tasks[2])["shared_from"] == "no-skill" and row(arm, tasks[2])["selection_usage"]["cost_usd"] > 0
        events = [json.loads(line) for line in (out / "skill_events.jsonl").read_bytes().splitlines()]
        assert [e["task_id"] for e in events if e["event"] == "retrieve"] == [t.id for t in tasks]
        assert any(e["event"] == "global" for e in events) == (arm == "layered-skill")
        assert [e["task_id"] for e in events if e["event"] == "retire"] == [tasks[6].id]
        assert row(arm, tasks[6])["skills_used"] == [] and not row(arm, tasks[6])["finish_called"]
        skills = SkillStore(out / "skills", arm == "layered-skill").list_all()
        provenance = [p["task_id"] for s in skills for p in s.provenance]
        assert sorted(provenance) == sorted(t.id for t in tasks if row(arm, t)["verdict"] == "fixed")
        for s in skills:
            assert s.stats["retrieved"] == sum(s.name in row(arm, t)["skills_injected"] for t in tasks)
        assert prepared[start_envs:] == [t.id for t in tasks if row(arm, t)["skills_injected"]]
        for system, data in models[start_calls:]:
            if system == EXTRACTOR:
                tid = data["primary_error"]
                source = row(arm, by_task[tid])["shared_from"] or arm
                assert data["patch"] == f"patch from {source} {tid}"
        previous = (len(repaired), len(models), (out / "skill_events.jsonl").read_bytes())
        run(arm)
        assert previous == (len(repaired), len(models), (out / "skill_events.jsonl").read_bytes())
    assert all(s.scope == "repo" for s in SkillStore(tmp_path / "repo-skill/skills", False).list_all())


@pytest.mark.parametrize("field", ["git_commit", "manifest_sha256", "task_ids", "config", "missing_result"])
def test_incompatible_base_is_rejected_before_task_work(trial, tmp_path, field):
    tasks, run, repaired, retrieved, models, _ = trial
    run("no-skill")
    path = tmp_path / "base/run.json"
    data = arms.read(path)
    if field == "missing_result":
        (tmp_path / "base/tasks" / tasks[0].id / "result.json").unlink()
    elif field == "config":
        data["config"]["review_gate"] = "record"
    else:
        data[field] = "different"
    runner.save(path, data)
    with pytest.raises(ValueError, match="base"):
        run("repo-skill")
    assert not retrieved and not models and len(repaired) == len(tasks)


def test_worker_resolves_relative_base_and_shares_triage_result(tmp_path, monkeypatch):
    imported = tmp_path / "import"
    imported.mkdir()
    task, url = local_task(imported)
    write_tasks(imported / "tasks/dev.jsonl", [task])
    real_one = replay.run_one
    monkeypatch.setattr(replay, "run_one", lambda *args: real_one(*args, url=url))
    monkeypatch.setattr(replay, "_git_commit", lambda: "fixture-commit")
    for arm, directory in [("no-skill", "base"), ("repo-skill", "repo-skill")]:
        path = tmp_path / "config.json"
        runner.save(path, config(arm) | {"triage_gate": "enforce"})
        out = tmp_path / directory
        replay.replay(path, imported, out, tmp_path / "work")
        result = arms.read(out / "tasks" / task.id / "result.json")
        assert result["verdict"] == "gave_up" and result["model_calls"] == 0
    assert result["skill_updates_complete"] and result["shared_from"] == "no-skill"
    assert result["selection_reason"] == "triage_blocked"


@pytest.mark.parametrize("arm", ["repo-skill", "layered-skill"])
@pytest.mark.parametrize("identity", ["eval_repo", "task"])
def test_repository_identity_is_shared_by_all_skill_operations(trial, tmp_path, arm, identity):
    tasks, run, *_ = trial
    target = DEFAULT_ORG + "/ab"
    plan = tmp_path / "forks.json"
    runner.save(
        plan,
        dict(
            org=DEFAULT_ORG,
            forks=[
                dict(
                    source="upstream/" + project,
                    target=DEFAULT_ORG + "/" + project,
                    tasks=[dict(task_id=t.id, repo=t.repo) for t in tasks[:-1] if t.repo in repos],
                )
                for project, repos in (("ab", {"org/a", "org/b"}), ("c", {"org/c"}))
            ],
        ),
    )
    outer = dict(kind="github", forks_plan=str(plan), token_env="TEST_TOKEN")
    run("no-skill", outer=outer)
    settings = SKILLS | {"repo_identity": identity}
    run(arm, outer=outer, skills=settings)
    out = tmp_path / arm
    alias = tasks[3]
    r = arms.read(out / "tasks" / alias.id / "result.json")
    assert r["skills_injected"] == (["fix-import"] if identity == "eval_repo" else [])
    skill = SkillStore(out / "skills", arm == "layered-skill").get("fix-import")
    assert skill.repo == (target if identity == "eval_repo" else tasks[0].repo)
    events = [json.loads(line) for line in (out / "skill_events.jsonl").read_bytes().splitlines()]
    alias_events = [e for e in events if e["task_id"] == alias.id]
    assert all(e["repo"] == r["skill_repo"] and e["task_repo"] == alias.repo for e in alias_events)
    assert r["skill_repo"] == (target if identity == "eval_repo" else alias.repo)
    assert any(e["event"] == "global" for e in alias_events) == (arm == "layered-skill" and identity == "task")
    if arm == "layered-skill":
        at = tasks[5] if identity == "eval_repo" else alias
        assert skill.global_from == at.failed_at
    else:
        assert skill.scope == "repo" and skill.helped_repos == [skill.repo]
    missing = arms.read(out / "tasks" / tasks[-1].id / "result.json")
    assert missing["shared_from"] == "no-skill" and missing["skill_repo"] == (
        None if identity == "eval_repo" else tasks[-1].repo
    )
    assert "No evaluation fork" in missing["selection_reason"]
    if identity == "eval_repo":
        with pytest.raises(ValueError, match="No evaluation fork"):
            arms.skill_repo(tasks[-1], dict(skills=settings, outer=outer))


@pytest.mark.parametrize(
    "stage",
    [
        "checkout",
        "dossier",
        "selection",
        "environment",
        "worker_before",
        "worker_after",
        "timeout_before",
        "timeout_after",
        "repair",
    ],
)
def test_failure_shares_base_only_before_injection(trial, tmp_path, monkeypatch, stage):
    tasks, run, *_ = trial
    run("no-skill")
    t = tasks[1]
    directory = tmp_path / "repo-skill/tasks" / t.id

    def fail():
        raise RuntimeError(f"failure in {stage}")

    if stage == "checkout":
        checkout = runner.checkout_workspace
        monkeypatch.setattr(
            runner, "checkout_workspace", lambda item, *a, **k: fail() if item == t else checkout(item, *a, **k)
        )
    elif stage == "dossier":
        build = runner.build_dossier
        monkeypatch.setattr(runner, "build_dossier", lambda item, *a: fail() if item == t else build(item, *a))
    elif stage == "selection":
        retrieve = arms.retrieve_skills

        async def select(store, repo, when, signature, variables, summary, **kw):
            if summary == t.id:
                fail()
            return await retrieve(store, repo, when, signature, variables, summary, **kw)

        monkeypatch.setattr(arms, "retrieve_skills", select)
    elif stage == "environment":
        prepare = runner.LocalEnvironment.prepare
        monkeypatch.setattr(
            runner.LocalEnvironment,
            "prepare",
            lambda self, item, *a, **k: fail() if item == t else prepare(self, item, *a, **k),
        )
    elif stage == "repair":
        repair = runner.run_fix

        def fixed(**kw):
            if kw["task"] == t.id:
                kw["session"]._record_injection()
                fail()
            return repair(**kw)

        monkeypatch.setattr(runner, "run_fix", fixed)
    else:
        one = replay.run_one

        def crash(*args, **kw):
            if stage.endswith("_after"):
                runner.save(
                    directory / "skill_selection.json", dict(skills_selected=["fix-import"], selection_seconds=2)
                )
                (directory / "trace.jsonl").write_text('{"event":"skill_injection"}\n', encoding="utf-8")
            return "timeout" if stage.startswith("timeout") else "crash"

        monkeypatch.setattr(replay, "run_worker", crash)
        monkeypatch.setattr(replay, "run_one", lambda item, *a: (run_worker_task if item == t else one)(item, *a))
    run("repo-skill")
    r = arms.read(directory / "result.json")
    pre = stage != "repair" and not stage.endswith("_after")
    assert r["verdict"] == ("fixed" if pre else "error")
    assert r["shared_from"] == ("no-skill" if pre else None)
    assert r["skills_injected"] == ([] if pre else ["fix-import"])
    if pre:
        expected = {"worker_before": "Worker crash", "timeout_before": "Worker timeout"}
        assert r["selection_reason"].startswith("pre_injection_error: ")
        assert expected.get(stage, f"failure in {stage}") in r["selection_reason"]
        base = arms.read(tmp_path / "base/tasks" / t.id / "result.json")
        assert r["wall_seconds"] == base["wall_seconds"] + r["skill_seconds"]
        log = (tmp_path / "repo-skill/skill_events.jsonl").read_text()
        assert any(
            e.get("reason") == r["selection_reason"] for e in map(json.loads, log.splitlines()) if e["task_id"] == t.id
        )


@pytest.mark.parametrize("selection_complete", [False, True])
def test_replay_restart_uses_frozen_selection(trial, tmp_path, monkeypatch, selection_complete):
    tasks, run, _, _, models, _ = trial
    run("no-skill")
    arm, t = "repo-skill", tasks[1]
    settings = SKILLS | {"max_chars": 48}
    out = tmp_path / arm
    directory = out / "tasks" / t.id
    with monkeypatch.context() as m:
        if selection_complete:
            prepare = runner.LocalEnvironment.prepare

            def stop_before_repair(local, task, *args, **kwargs):
                if task == t:
                    raise KeyboardInterrupt
                return prepare(local, task, *args, **kwargs)

            m.setattr(runner.LocalEnvironment, "prepare", stop_before_repair)
        else:
            retrieve = arms.retrieve_skills

            async def stop_during_selection(store, repo, when, signature, variables, summary, **kwargs):
                if summary == t.id:
                    raise KeyboardInterrupt
                return await retrieve(store, repo, when, signature, variables, summary, **kwargs)

            m.setattr(arms, "retrieve_skills", stop_during_selection)
        with pytest.raises(KeyboardInterrupt):
            run(arm, skills=settings)
    saved = arms.read(directory / "skill_selection.json")
    assert ("selection_started" not in saved) == selection_complete
    assert not (directory / "result.json").exists()
    SkillStore(out / "skills", False).update("fix-import", body="A different library body")
    repair = runner.run_fix
    contexts = []

    def observe(**kw):
        if kw["task"] == t.id:
            session = kw["session"]
            contexts.append((session.skills_text, session.tools.skill_lookup("fix-import")))
        return repair(**kw)

    monkeypatch.setattr(runner, "run_fix", observe)
    run(arm, skills=settings)
    complete = arms.read(directory / "skill_selection.json")
    assert contexts == [(complete["skills_text"], complete["skill_texts"]["fix-import"])]
    assert "[truncated]" in contexts[0][0] and "Fix the import." in contexts[0][1]
    if selection_complete:
        assert saved == complete
    assert sum(s == SELECTION_PROMPT and p["failure_summary"] == t.id for s, p in models) == 1
    result = arms.read(directory / "result.json")
    assert (
        result["skills_injected"] == ["fix-import"] and result["shared_from"] is None and result["verdict"] == "fixed"
    )
    assert "skills_text" not in result and "skill_texts" not in result
    assert result["skill_seconds"] == 5 and result["wall_seconds"] == 15
    assert result["usage"]["skills"]["cost_usd"] == pytest.approx(0.03)


def test_restart_during_repair_uses_the_same_flow_in_each_arm(trial, tmp_path, monkeypatch):
    tasks, run, _, _, models, _ = trial
    target = tasks[1]
    fixture_repair = runner.run_fix

    def repair(**kwargs):
        return (run_fix if kwargs["task"] == target.id else fixture_repair)(**kwargs)

    monkeypatch.setattr(runner, "run_fix", repair)

    def interrupt(session):
        session._record_injection()
        session.state.charge(turns=1)
        raise KeyboardInterrupt

    for arm in ("no-skill", "repo-skill", "layered-skill"):
        directory = tmp_path / ("base" if arm == "no-skill" else arm) / "tasks" / target.id
        with monkeypatch.context() as m:
            m.setattr(runner.RepairSession, "run", interrupt)
            with pytest.raises(KeyboardInterrupt):
                run(arm)
        assert not (directory / "result.json").exists()
        selections = len(models)
        with monkeypatch.context() as m:
            m.setattr(runner.RepairSession, "run", lambda self: pytest.fail("Interrupted repair was repeated"))
            run(arm)
        result = arms.read(directory / "result.json")
        trace = [json.loads(line)["event"] for line in (directory / "trace.jsonl").read_bytes().splitlines()]
        assert result["verdict"] == "error" and result["reason"] == "The previous repair run was interrupted."
        assert result["turns"] == 1 and result["shared_from"] is None
        assert trace.count("flow_round_start") == 1 and trace[-1] == "flow_end"
        assert trace.count("skill_injection") == int(arm != "no-skill")
        assert result["skills_injected"] == ([] if arm == "no-skill" else ["fix-import"])
        assert not any(s == SELECTION_PROMPT and p["failure_summary"] == target.id for s, p in models[selections:])


def test_exhausted_skill_model_retries_reach_events(trial, tmp_path, monkeypatch, env):
    tasks, run, *_ = trial
    tid = tasks[1].id
    original = MockLLM._handler
    attempts = []

    def unavailable(server):
        handler = original(server)

        def reject(self, request):
            attempts.append(request["system"])
            self._json(503, {"error": {"message": "temporarily unavailable"}})

        handler._anthropic = reject
        return handler

    monkeypatch.setattr(MockLLM, "_handler", unavailable)
    _, server = env("anthropic", [])
    role = config()["repair"] | {"api_base": server.anthropic_base}
    simulated = arms._call

    def route(role, clean, op, *args, **kwargs):
        selected = op is arms.retrieve_skills and args[-1] == tid
        learned = op is arms.learn_skill and args[1].id == tid
        return (call_skill_model if selected or learned else simulated)(role, clean, op, *args, **kwargs)

    monkeypatch.setattr(arms, "_call", route)
    run("no-skill", repair=role)
    run("repo-skill", repair=role)
    out = tmp_path / "repo-skill"
    r = arms.read(out / "tasks" / tid / "result.json")
    assert r["verdict"] == "fixed" and r["shared_from"] == "no-skill" and r["skills_injected"] == []
    assert attempts.count(SELECTION_PROMPT) > 1 and attempts.count(EXTRACTOR) > 1
    events = [json.loads(line) for line in (out / "skill_events.jsonl").read_bytes().splitlines()]
    reasons = {e["event"]: e["reason"] for e in events if e["task_id"] == tid and e.get("reason")}
    assert reasons["retrieve"] == r["selection_reason"]
    error_type = r["selection_reason"].removeprefix("pre_injection_error: selection_failed: ")
    assert error_type in {"ServiceUnavailableError", "InternalServerError"}
    assert reasons["not_learned"] == f"Model call failed ({error_type})"
