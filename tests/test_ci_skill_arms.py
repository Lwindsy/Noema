import asyncio
from dataclasses import replace
import json

import pytest

from agents.ci import replay_skills as arms, task_runner as runner
from agents.ci.crb_import import write_log_snapshot
from agents.ci.fix_flow import initial_result
from agents.ci.replay_config import validate_config
from agents.ci.skill_learn import EXTRACTOR, MAINTAINER
from agents.ci.skill_retrieve import SELECTION_PROMPT
from agents.ci.skill_store import SkillStore
from agents.ci.task import write_tasks
from agents.pricing import estimate_cost
from eval import run_ci_replay as replay
from tests.test_ci_task_runner import configuration, local_task
from tests.test_ci_workspace import task as make_task


SKILLS = dict(base_run="base", top_k=5, max_selected=2, max_chars=2000, promote_after=1, retire_after=1)


def config(arm="no-skill"):
    cfg = configuration() | dict(run_name=arm, arm=arm, workers=1, total_cost_usd=100,
                                 learning={"ci_passes": 2})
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


@pytest.mark.parametrize("updates", [dict(workers=2), dict(arm="no-skill"), dict(learning=None),
                                     dict(skills=SKILLS | {"promote_after": 0}), dict(skills=SKILLS | {"top_k": -1})])
def test_invalid_skill_configuration(updates):
    with pytest.raises(ValueError):
        validate_config(config("repo-skill") | updates)


@pytest.mark.parametrize("protocol", ["anthropic", "openai"])
def test_skill_query_uses_repair_transport_and_pricing(env, protocol, monkeypatch):
    _, server = env(protocol, [])
    monkeypatch.setenv("FIXTURE_KEY", "fixture-key")
    role = dict(model="gpt-5-nano", protocol=protocol, api_key_env="FIXTURE_KEY",
                api_base=server.anthropic_base if protocol == "anthropic" else server.openai_base)
    if protocol == "openai":
        role["reasoning_effort"] = "none"
    async def probe(*, side_query, usage_snapshot):
        assert usage_snapshot()["cost_usd"] == 0
        assert await side_query("Select", "[]") == "[]"
        return usage_snapshot()
    usage = arms._call(role, str, probe)
    assert server.side_queries == 1 and usage["input_tokens"] == 7777 and usage["output_tokens"] == 333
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
    tasks = [replace(make_task("a"*40, "b"*40), id=f"sample-{i:02}", repo=f"org/{owners[i]}",
                     failed_at=f"2025-01-{day:02}T00:00:00Z", log_snapshot=f"logs/sample-{i:02}.txt")
             for i, day in enumerate(days)]
    for t in tasks:
        write_log_snapshot(imported / t.log_snapshot, [("build", "failure")])
    write_tasks(imported / "tasks/dev.jsonl", reversed(tasks))
    by_id = {t.id: t for t in tasks}
    repaired, retrieved, models, prepared = [], [], [], []
    monkeypatch.setattr(replay, "_git_commit", lambda: "fixture-commit")
    monkeypatch.setenv("FIXTURE_KEY", "local-test-key")
    monkeypatch.setattr(runner, "checkout_workspace", lambda *a, **kw: None)
    monkeypatch.setattr(runner, "triage", lambda *a, **kw: dict(category="code", reason="fixture"))

    def dossier(t, *args):
        return dict(signature="fixture-error", variables=["fixture"], failing={"command": "pytest -q"},
                    errors=[dict(tool="python", message=t.id)])

    monkeypatch.setattr(runner, "build_dossier", dossier)
    monkeypatch.setattr(runner, "_outer", lambda *a: lambda *b: dict(status="pass"))
    prepare = runner.LocalEnvironment.prepare
    def track_prepare(local, t, *args, **kwargs):
        prepared.append(t.id)
        return prepare(local, t, *args, **kwargs)
    monkeypatch.setattr(runner.LocalEnvironment, "prepare", track_prepare)

    def repair(task, arm, model, state, session, out_dir, **kwargs):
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
        count = 0
        async def query(system, user):
            nonlocal count
            count += 1
            data = json.loads(user)
            models.append((system, data))
            if system == SELECTION_PROMPT:
                return json.dumps([] if data["failure_summary"] in ("sample-02", "sample-08") else [data["candidates"][0]["name"]])
            if system == EXTRACTOR:
                assert data["patch"].endswith(data["primary_error"])
                assert data["patch"] == "patch from " + data["hypotheses"][0]["hypothesis"]
                return json.dumps({"skills": [draft]})
            assert system == MAINTAINER
            return json.dumps(dict(action="merge", target_skill=data["existing_skills"][0]["name"], merged=draft))
        return asyncio.run(op(*args, **kwargs, side_query=query,
                              usage_snapshot=lambda: dict(output_tokens=2*count, cost_usd=.01*count)))

    monkeypatch.setattr(arms, "_call", call)
    def one(t, cfg, root, out, work_root):
        return runner.run_task(t, cfg, out/"tasks"/t.id, work_root, import_dir=root, defer_skill_updates=True)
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
    assert not retrieved and not models and not (tmp_path/"base/skills").exists()
    assert not (tmp_path/"base/skill_events.jsonl").exists()
    load = arms.read
    def row(arm, t):
        return load(tmp_path/arm/"tasks"/t.id/"result.json")
    for t in tasks:
        assert row("base", t)["skills_injected"] == [] and row("base", t)["shared_from"] is None

    for arm in ("repo-skill", "layered-skill"):
        out = tmp_path/arm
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
            write = arms._write
            def interrupt(path, data):
                if path == out/"skill_events.jsonl" and b'"sample-01"' in data:
                    raise OSError("interrupted after store publication")
                write(path, data)
            with monkeypatch.context() as m:
                m.setattr(arms, "_write", interrupt)
                with pytest.raises(OSError, match="interrupted"):
                    run(arm)
            assert not row(arm, tasks[1])["skill_updates_complete"]
            assert (out/"tasks"/tasks[1].id/"skill_update.json").is_file()
        assert run(arm)["stop_reason"] == "complete"
        assert [i for layered, i in retrieved if layered == (arm == "layered-skill")] == [t.id for t in tasks]
        for t in tasks:
            r = row(arm, t)
            assert r["skill_updates_complete"]
            assert r["usage"]["cost_usd"] == pytest.approx(.1 + r["usage"]["skills"]["cost_usd"])
            if not r["skills_injected"]:
                assert r["shared_from"] == "no-skill" and (arm, t.id) not in repaired
                for key, value in row("base", t).items():
                    if key not in {"usage", "arm", "shared_from"}:
                        assert r[key] == value
            else:
                assert r["shared_from"] is None and repaired.count((arm, t.id)) == 1
        assert row(arm, tasks[3])["shared_from"] == row(arm, tasks[4])["shared_from"] == "no-skill"
        assert bool(row(arm, tasks[5])["skills_injected"]) == (arm == "layered-skill")
        assert row(arm, tasks[2])["shared_from"] == "no-skill" and row(arm, tasks[2])["selection_usage"]["cost_usd"] > 0
        events = [json.loads(line) for line in (out/"skill_events.jsonl").read_bytes().splitlines()]
        assert [e["task_id"] for e in events if e["event"] == "retrieve"] == [t.id for t in tasks]
        assert any(e["event"] == "global" for e in events) == (arm == "layered-skill")
        assert [e["task_id"] for e in events if e["event"] == "retire"] == [tasks[6].id]
        assert row(arm, tasks[6])["skills_used"] == [] and not row(arm, tasks[6])["finish_called"]
        skills = SkillStore(out/"skills", arm == "layered-skill").list_all()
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
        previous = (len(repaired), len(models), (out/"skill_events.jsonl").read_bytes())
        run(arm)
        assert previous == (len(repaired), len(models), (out/"skill_events.jsonl").read_bytes())
    assert all(s.scope == "repo" for s in SkillStore(tmp_path/"repo-skill/skills", False).list_all())


@pytest.mark.parametrize("field", ["git_commit", "manifest_sha256", "task_ids", "config", "missing_result"])
def test_incompatible_base_is_rejected_before_task_work(trial, tmp_path, field):
    tasks, run, repaired, retrieved, models, _ = trial
    run("no-skill")
    path = tmp_path/"base/run.json"
    data = arms.read(path)
    if field == "missing_result":
        (tmp_path/"base/tasks"/tasks[0].id/"result.json").unlink()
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


def test_repository_identity_is_shared_by_all_skill_operations(trial, tmp_path, monkeypatch):
    tasks, run, *_ = trial
    run("no-skill")
    monkeypatch.setattr(arms, "skill_repo", lambda t, cfg: "project/ab" if t.repo in ("org/a", "org/b") else t.repo)
    run("repo-skill")
    out = tmp_path / "repo-skill"
    assert arms.read(out / "tasks" / tasks[3].id / "result.json")["skills_injected"] == ["fix-import"]
    skill = SkillStore(out / "skills", False).get("fix-import")
    assert skill.repo == "project/ab" and skill.helped_repos == ["project/ab"]
    events = [json.loads(line) for line in (out / "skill_events.jsonl").read_bytes().splitlines()]
    assert all(e["repo"] == "project/ab" for e in events if e["task_id"] == tasks[3].id)
