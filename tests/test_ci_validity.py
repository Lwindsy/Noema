from dataclasses import replace
import json
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agents.ci import cli, outer_loop, pilot, validity
from agents.ci.github_api import APIError
from agents.ci.task import Task, write_tasks


@pytest.fixture
def task():
    return Task(
        id="test-item", source="crb", split="test", language="Python", repo="upstream/project",
        failed_sha="a" * 40, failed_at="2026-01-01T00:00:00Z", workflow_path=".github/workflows/ci.yml",
        job_name=None, step_name=None, repro_command=None, env=None, log_snapshot="unused",
        reference_fix_sha="b" * 40, failed_jobs=[
            {"job_name": "Test (ubuntu-latest)", "steps": ["Tests"]},
            {"job_name": "Other", "steps": []},
        ],
    )


def _job(name, conclusion, step=None, status="completed"):
    return dict(name=name, status=status, conclusion=conclusion, failed_step=step)


def test_baseline_accepts_one_named_failure_and_handles_missing_steps(task):
    jobs = [_job("Test (ubuntu-24.04)", "failure", "Tests"), _job("Other", "cancelled")]
    assert set(validity._baseline_jobs(task, jobs, complete=True).values()) == {"reproduced", "unknown"}
    jobs = [_job("Test (ubuntu-24.04)", "failure", "Setup"), _job("Other", "failure")]
    assert set(validity._baseline_jobs(task, jobs, complete=True).values()) == {"fails_elsewhere", "reproduced"}
    jobs = [_job("Test (ubuntu-24.04)", "failure", "Setup"), _job("Test (ubuntu-latest)", "failure", "Tests")]
    assert validity._baseline_jobs(task, jobs, complete=False) == {
        "Test (ubuntu-latest)": "reproduced", "Other": "unknown",
    }
    assert validity._baseline_jobs(task, [], complete=True)["Other"] == "missing"


@pytest.mark.parametrize(("baseline", "fix", "reproduced", "expected"), [
    ("failed", "passed", True, "usable"),
    ("failed", "passed", False, "baseline_other_failure"),
    ("passed", "failed", False, "baseline_passed"),
    ("failed", "failed", True, "fix_failed"),
    ("failed", "reference_unavailable", True, "fix_unavailable"),
    ("checkout_failed", "passed", False, "not_runnable"),
    ("failed", "push_rejected", True, "not_runnable"),
    ("timeout", "passed", False, "infra"),
    ("failed", "api_error", True, "infra"),
])
def test_validity_categories(baseline, fix, reproduced, expected):
    assert validity.classify({"verdict": baseline}, {"verdict": fix}, reproduced) == expected


@pytest.mark.parametrize(("status", "conclusion", "job_conclusion", "cancel_code", "expected"), [
    ("in_progress", None, "failure", None, "failed"),
    ("in_progress", None, "failure", 403, "failed"),
    ("completed", "success", "skipped", None, "passed"),
    ("completed", "success", "neutral", None, "failed"),
    ("completed", "neutral", "success", None, "failed"),
])
def test_observe_validity_preserves_jobs_before_cancelling(
    task, tmp_path, monkeypatch, status, conclusion, job_conclusion, cancel_code, expected
):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    monkeypatch.setattr(outer_loop, "_git", Mock())
    monkeypatch.setattr(outer_loop, "_candidate", lambda *a: "c" * 40)
    monkeypatch.setattr(outer_loop, "_push", lambda *a: None)
    api = Mock()
    calls = []

    def request(method, path, **_):
        calls.append((method, path))
        if method == "POST":
            if cancel_code:
                raise APIError(cancel_code, path)
            return None
        if "/jobs" in path:
            return {"jobs": [dict(
                name="Test (ubuntu-24.04)", status="completed", conclusion=job_conclusion,
                steps=[dict(name="Tests", number=2, conclusion="failure")], labels=["ubuntu-24.04"],
            )]}
        return {"workflow_runs": [dict(id=100, status=status, conclusion=conclusion,
                                       html_url="https://github.com/noema-ci-eval/project/actions/runs/100")]}

    api.request.side_effect = request
    result = outer_loop.run_outer_loop(
        task, workspace, "unused", "noema-ci-eval/project", "run-1", token="mock-token", api=api,
        validity=dict(queue_timeout=1000, set_queued=Mock(), reproduces=(
            (lambda jobs: "reproduced" in validity._baseline_jobs(task, jobs, complete=False).values())
            if status != "completed" else None
        )),
    )
    assert result["verdict"] == expected
    assert result["jobs"][0]["failed_step"] == "Tests"
    assert result["cancelled_runs"] == int(status != "completed" and not cancel_code)
    assert result["cancel_errors"] == int(bool(cancel_code))
    if status != "completed":
        assert calls[-2][0] == "GET" and "/jobs" in calls[-2][1]
        assert calls[-1] == ("POST", "/repos/noema-ci-eval/project/actions/runs/100/cancel")
    else:
        assert all(method == "GET" for method, _ in calls)


def test_queued_time_does_not_consume_running_budget(monkeypatch):
    now = [0]
    api = Mock()

    def sleep(seconds):
        now[0] += seconds

    def pages(_api, endpoint, key, deadline):
        if key == "jobs":
            return [dict(name="Test", status=state(), conclusion="success" if now[0] >= 100 else None)]
        return [dict(id=100, status=state(), conclusion="success" if now[0] >= 100 else None)]

    def state():
        return "queued" if now[0] < 90 else "in_progress" if now[0] < 100 else "completed"

    monkeypatch.setattr(outer_loop, "_pages", pages)
    result = outer_loop._observe_validity(
        api, "noema-ci-eval/project", "sha", lambda: now[0], sleep, 10, 20, 30,
        dict(queue_timeout=150, set_queued=Mock(), reproduces=None),
    )
    assert result[0] == "passed" and result[-1] == 90


def test_queue_blocks_push_until_unobserved_and_queued_work_clears():
    queue = validity._QueueAdmission(1)
    waiting, admitted = Event(), Event()

    def enter():
        waiting.set()
        with queue.observe("second"):
            admitted.set()

    with queue.observe("first") as update:
        thread = Thread(target=enter)
        thread.start()
        assert waiting.wait(1)
        assert not admitted.is_set()
        update(2)
        assert not admitted.is_set()
        update(1)
        assert admitted.wait(1)
    thread.join(timeout=1)
    assert not thread.is_alive()


def test_validity_cli_runs_both_arms_with_explicit_test_access_and_resumes(task, tmp_path, monkeypatch):
    root = tmp_path / "import"
    (root / "tasks").mkdir(parents=True)
    (root / "workflows").mkdir()
    (root / "workflows" / f"{task.id}.yml").write_text("mock workflow")
    write_tasks(root / "tasks/test.jsonl", [task])
    write_tasks(root / "tasks/dev.jsonl", [replace(task, id="dev-item", split="dev")])
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "org": "noema-ci-eval", "forks": [{"target": "noema-ci-eval/project", "state": "ready",
                                          "tasks": [{"task_id": task.id, "repo": task.repo}]}],
    }))
    monkeypatch.setenv("NOEMA_CI_EVAL_TOKEN", "mock-token")
    monkeypatch.setattr(pilot, "_read_patch", lambda *a: pytest.fail("Unexpected patch access"))
    monkeypatch.setattr(validity, "checkout_workspace", lambda t, path, **kw: path.mkdir())
    monkeypatch.setattr(validity.time, "sleep", Mock())
    fetches, pushes = [], []

    def git(work, command, *args, **kwargs):
        fetches.append((work, command))
        return SimpleNamespace(returncode=0)

    def push(t, work, workflow, target, run_id, **kwargs):
        pushes.append((work, run_id.rsplit("-", 1)[1]))
        assert work.is_dir()
        if len(pushes) == 1:
            return dict(verdict="timeout", jobs=None, message="private payload")
        return dict(verdict="passed", jobs=[_job("Test (ubuntu-24.04)", "success")])

    monkeypatch.setattr(pilot, "_git", git)
    monkeypatch.setattr(validity, "run_outer_loop", push)
    results, work = tmp_path / "results", tmp_path / "workspace"
    args = ["validity", "run", "--import-dir", str(root), "--plan", str(plan), "--workspace-root", str(work),
            "--results-dir", str(results), "--split", "test"]
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 1 and not fetches
    with pytest.raises(ValueError):
        pilot._fetch_fix(task, Path("unused"), {}, 1)
    assert cli.main([*args, "--allow-test-reference"]) == 0
    assert [label for _, label in pushes] == ["baseline", "baseline", "fix"]
    assert fetches == [(pushes[-1][0], "fetch"), (pushes[-1][0], "restore")]
    assert not list(work.iterdir())
    raw = (results / "results.jsonl").read_text(encoding="utf-8")
    assert "private payload" not in raw and task.reference_fix_sha not in raw and "mock workflow" not in raw
    row = json.loads(raw)
    assert row["split"] == "test" and row["category"] == "baseline_passed"
    assert row["baseline"]["attempts"] == 2
    assert cli.main([*args, "--allow-test-reference"]) == 0 and len(pushes) == 3
    output = tmp_path / "report"
    assert cli.main(["validity", "report", "--import-dir", str(root), "--results-dir", str(results),
                     "--results-dir", str(tmp_path / "future"), "--out", str(output)]) == 0
    report = json.loads((output / "validity.json").read_text(encoding="utf-8"))
    assert report["counts"]["test"]["baseline_passed"] == 1
    assert report["counts"]["dev"]["pending"] == 1
