from dataclasses import replace
import json
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agents.ci import cli, outer_loop, pilot, validity
from agents.ci.github_api import GitHubAPI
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


@pytest.mark.parametrize(("conclusion", "job_conclusion", "expected"), [
    ("failure", "failure", "failed"),
    ("success", "skipped", "passed"),
    ("success", "neutral", "failed"),
    ("neutral", "success", "failed"),
    ("cancelled", "cancelled", "infra"),
])
def test_observe_validity_waits_for_terminal_workflow(task, tmp_path, monkeypatch, conclusion, job_conclusion, expected):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    monkeypatch.setattr(outer_loop, "_git", Mock())
    monkeypatch.setattr(outer_loop, "_candidate", lambda *a: "c" * 40)
    monkeypatch.setattr(outer_loop, "_push", lambda *a: None)
    api = Mock()
    calls = []
    saved = Mock()
    cleaned = Mock()
    now = [0]

    def request(method, path, **_):
        cleaned.assert_called_once()
        calls.append((method, path))
        assert method == "GET"
        if "/jobs" in path:
            return {"jobs": [dict(
                name="Test (ubuntu-24.04)", status="completed", conclusion=job_conclusion,
                steps=[dict(name="Tests", number=2, conclusion="failure")], labels=["ubuntu-24.04"],
            )]}
        run = dict(id=100, status="completed" if now[0] else "in_progress",
                   conclusion=conclusion if now[0] else None,
                   html_url="https://github.com/noema-ci-eval/project/actions/runs/100")
        return {"workflow_runs": [run]} if "?" in path else run

    def sleep(seconds):
        now[0] += seconds

    api.request.side_effect = request
    result = outer_loop.run_outer_loop(
        task, workspace, "unused", "noema-ci-eval/project", "run-1", token="mock-token", api=api,
        validity=dict(save_push=Mock(), checkpoint=saved, set_queued=Mock(), after_push=cleaned),
        clock=lambda: now[0], sleep=sleep,
    )
    assert result["verdict"] == expected
    assert result["jobs"][0]["failed_step"] == "Tests"
    saved.assert_called_once_with([100])
    assert ("GET", "/repos/noema-ci-eval/project/actions/runs/100") in calls
    assert all(method == "GET" for method, _ in calls)


def test_queued_and_running_workflows_have_no_local_deadline(monkeypatch):
    now = [0]
    api = Mock()

    def sleep(seconds):
        now[0] += seconds

    def pages(_api, endpoint, key, deadline):
        if key == "jobs":
            return [dict(name="Test", status=state(), conclusion="success" if now[0] >= 20000 else None)]
        return [run()]

    def run():
        return dict(id=100, status=state(), conclusion="success" if now[0] >= 20000 else None)

    def state():
        return "queued" if now[0] < 12000 else "in_progress" if now[0] < 20000 else "completed"

    monkeypatch.setattr(outer_loop, "_pages", pages)
    api.request.side_effect = lambda *a, **k: run()
    result = outer_loop.observe_commit(
        "noema-ci-eval/project", "c" * 40, token="mock-token", api=api,
        clock=lambda: now[0], sleep=sleep, interval=30, first_wait=600,
        validity=dict(checkpoint=Mock(), set_queued=Mock()),
    )
    assert result["verdict"] == "passed" and result["queued_seconds"] >= 12000
    assert result["polls"] < 200


def test_observe_saved_run_does_not_push(task, monkeypatch):
    api = Mock()
    publish = Mock(side_effect=AssertionError("unexpected push"))
    monkeypatch.setattr(outer_loop, "_publish", publish)
    api.request.side_effect = [
        dict(id=100, status="completed", conclusion="success", head_sha="c" * 40),
        {"jobs": [dict(name="Test", status="completed", conclusion="success")]},
    ]
    result = outer_loop.run_outer_loop(
        task, None, None, "noema-ci-eval/project", "saved", token="mock-token", api=api,
        validity=dict(resume_sha="c" * 40, push_started=0, run_ids=[100], set_queued=Mock()),
    )
    publish.assert_not_called()
    assert result["verdict"] == "passed"
    assert api.request.call_args_list[0].args == ("GET", "/repos/noema-ci-eval/project/actions/runs/100")


def test_quota_reads_headers_from_real_client_and_preserves_reserve():
    now = [0]

    def sleep(seconds):
        now[0] += seconds

    exchange = Mock(return_value=(200, {"X-RateLimit-Remaining": "500", "X-RateLimit-Reset": "100"}, {}))
    api = GitHubAPI(exchange=exchange, clock=lambda: now[0], sleep=sleep, quota=validity._SharedQuota(500))
    api.request("GET", "/first")
    api.request("GET", "/second")
    assert now[0] == 101


@pytest.mark.parametrize("label", ["ubuntu-24.04-16core", "[self-hosted, linux]", "{group: gpu}"])
def test_workflow_requires_provably_standard_runners(label):
    with pytest.raises(outer_loop.NonstandardRunnerError):
        outer_loop._ensure_standard_runners(f"jobs:\n  test:\n    runs-on: {label}\n")
    outer_loop._ensure_standard_runners(
        "jobs:\n  test:\n    runs-on: ${{ matrix.os }}\n    strategy:\n      matrix:\n"
        "        os: [ubuntu-24.04, macos-15]\n"
    )


def test_routes_known_matrix_expressions_and_pins_ubuntu():
    text = (
        "jobs:\n  suffixed:\n    runs-on: ${{ matrix.os }}-latest\n    strategy:\n      matrix:\n"
        "        os: [ubuntu, windows]\n"
        "  fallback:\n    runs-on: ${{ matrix.config.os || 'ubuntu-latest' }}\n"
        "    strategy:\n      matrix:\n        include:\n          - config: {os: macos-15}\n"
    )
    pinned, count = outer_loop._ensure_standard_runners(text, outer_loop.DEFAULT_RUNNER_MAP)
    assert count == 2
    assert "matrix.os == 'ubuntu' && 'ubuntu-24.04'" in pinned
    assert "matrix.config.os || 'ubuntu-24.04'" in pinned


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
