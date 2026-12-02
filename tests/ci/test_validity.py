import json
import sys
from dataclasses import replace
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agents.ci import cli
from agents.ci.bench.task import Task, write_tasks
from agents.ci.environment.workspace import WorkspaceError
from agents.ci.experiment import outer_loop, pilot, validity
from agents.ci.github import eval_forks
from agents.ci.github.github_api import APIError, GitHubAPI
from agents.ci.workflow import job_identity
from agents.ci.workflow.job_identity import job_name_candidates
from agents.ci.workflow.tag_diagnostics import failed_tag_steps

WORKFLOW = "jobs:\n  test:\n    name: Test (ubuntu-latest)\n  Other: {}\n"


@pytest.fixture
def yaml_parser():
    return pytest.importorskip("yaml")


@pytest.fixture
def task():
    return Task(
        id="test-item",
        source="crb",
        split="test",
        language="Python",
        repo="upstream/project",
        failed_sha="a" * 40,
        failed_at="2026-01-01T00:00:00Z",
        workflow_path=".github/workflows/ci.yml",
        job_name=None,
        step_name=None,
        repro_command=None,
        env=None,
        log_snapshot="unused",
        reference_fix_sha="b" * 40,
        failed_jobs=[
            {"job_name": "Test (ubuntu-latest)", "steps": ["Tests"]},
            {"job_name": "Other", "steps": []},
        ],
    )


def _job(name, conclusion, step=None, status="completed"):
    return dict(name=name, status=status, conclusion=conclusion, failed_step=step, failed_steps=[step] if step else [])


def _run(run_id, status="completed", conclusion="success", **fields):
    data = dict(
        id=run_id,
        status=status,
        conclusion=conclusion,
        head_sha="c" * 40,
        event="push",
        path=".github/workflows/ci.yml",
        html_url=f"https://github.com/noema-ci-eval/project/actions/runs/{run_id}",
    )
    return {**data, **fields}


def test_incomplete_or_redacted_runtime_job_names_cannot_prove_uniqueness(task):
    failed = _job("Test (ubuntu-24.04)", "failure", "Tests")
    for jobs, complete in [([failed], False), ([failed, _job("[REDACTED]", "skipped")], True)]:
        states = validity._baseline_jobs(task, jobs, complete=complete, workflow=WORKFLOW)
        assert states["Test (ubuntu-latest)"] == "unknown"


def test_duplicate_runtime_names_are_ambiguous_without_yaml(task):
    jobs = [_job("Test (ubuntu-24.04)", "failure", "Tests"), _job("Test (ubuntu-24.04)", "skipped")]
    assert validity._baseline_jobs(task, jobs, complete=True, workflow=WORKFLOW)["Test (ubuntu-latest)"] == "ambiguous"


@pytest.mark.usefixtures("yaml_parser")
@pytest.mark.parametrize("dynamic", [(), ("historical",), ("historical", "replay")])
def test_proven_duplicate_names_across_triggers_remain_ambiguous(task, dynamic):
    dynamic_matrix = """    strategy:
      matrix: ${{ fromJSON('{"case":[1]}') }}
"""
    definitions = []
    for key, event in (("historical", "pull_request"), ("replay", "push")):
        definition = f"  {key}:\n    if: github.event_name == '{event}'\n    name: Test\n"
        if key in dynamic:
            definition += dynamic_matrix
        definitions.append(definition)
    workflow = "jobs:\n" + "".join(definitions)
    original = replace(task, failed_jobs=[{"job_name": "Test", "steps": ["Tests"]}])
    assert validity._baseline_jobs(original, [_job("Test", "failure", "Tests")], complete=True, workflow=workflow) == {
        "Test": "ambiguous"
    }
    if dynamic:
        assert job_name_candidates(["Test (1)"], workflow) == {
            "Test (1)": [(key, "possible") for key in dynamic],
        }


@pytest.mark.usefixtures("yaml_parser")
def test_proven_same_name_matrix_variants_remain_ambiguous(task):
    workflow = """jobs:
  tests:
    name: Tests (${{ matrix.python }})
    strategy:
      matrix:
        python: ['3.10']
        group: [1, 2, 3, 4, 5, 6, 7, 8]
"""
    name = "Tests (3.10)"
    original = replace(task, failed_jobs=[{"job_name": name, "steps": ["Tests"]}])
    assert validity._baseline_jobs(original, [_job(name, "failure", "Tests")], complete=True, workflow=workflow) == {
        name: "ambiguous"
    }


@pytest.mark.usefixtures("yaml_parser")
@pytest.mark.parametrize(
    ("name", "definition"),
    [
        (
            "Linux / Python 3.11 / tox -e security",
            """    name: Linux / Python ${{ matrix.config['python-version'] }} / tox -e ${{ matrix.config['tox-env'] }}
    strategy:
      matrix:
        config: [{python-version: '3.11', tox-env: security}, {python-version: '3.12', tox-env: type-checking}]
""",
        ),
        (
            "test (3.13, pylint)",
            """    strategy:
      matrix:
        include: [{python-version: '3.13', env: {TOXENV: pylint}}, {python-version: '3.9', env: {TOXENV: typing}}]
""",
        ),
        ("test / source-code-checks", "    uses: ./.github/workflows/test.yml\n"),
        (
            "Linux Functional (3.10)",
            """    name: Linux ${{ matrix.test-name }} (${{ matrix.python-version }})
    strategy:
      matrix:
        python-version: ${{ fromJSON(needs.set_python_versions.outputs.versions) }}
        include: [{test-name: Functional}, {test-name: Integration}]
""",
        ),
    ],
)
def test_unique_runtime_names_resolve_uncertain_static_candidates(task, name, definition):
    workflow = "jobs:\n  test:\n" + definition
    original = replace(task, failed_jobs=[{"job_name": name, "steps": ["Tests"]}])
    states = validity._baseline_jobs(original, [_job(name, "failure", "Tests")], complete=True, workflow=workflow)
    assert states == {name: "reproduced"}
    assert validity._baseline_jobs(original, [_job("Other", "failure", "Tests")], complete=True, workflow=workflow) == {
        name: "missing"
    }


@pytest.mark.usefixtures("yaml_parser")
def test_baseline_accepts_one_named_failure_and_handles_missing_steps(task):
    jobs = [_job("Test (ubuntu-24.04)", "failure", "Tests"), _job("Other", "cancelled")]
    assert set(validity._baseline_jobs(task, jobs, complete=True, workflow=WORKFLOW).values()) == {
        "reproduced",
        "unknown",
    }
    jobs = [_job("Test (ubuntu-24.04)", "failure", "Setup"), _job("Other", "failure")]
    assert set(validity._baseline_jobs(task, jobs, complete=True, workflow=WORKFLOW).values()) == {
        "fails_elsewhere",
        "reproduced",
    }
    jobs = [_job("Test (ubuntu-24.04)", "failure", "Setup"), _job("Test (ubuntu-latest)", "failure", "Tests")]
    assert validity._baseline_jobs(task, jobs, complete=False, workflow=WORKFLOW) == {
        "Test (ubuntu-latest)": "ambiguous",
        "Other": "unknown",
    }
    assert validity._baseline_jobs(task, [], complete=True, workflow=WORKFLOW)["Other"] == "missing"


@pytest.mark.usefixtures("yaml_parser")
def test_baseline_uses_all_actual_failures_and_excludes_timed_out_jobs(task):
    name = "Test (ubuntu-24.04)"
    both = dict(_job(name, "failure", "Setup"), failed_steps=["Setup", "Tests"])
    timed_out = _job(name, "timed_out", "Tests")
    renamed = _job(name, "failure", "Renamed tests")
    for jobs, expected in (
        ([both], "reproduced"),
        ([timed_out], "timed_out"),
        ([renamed], "fails_elsewhere"),
        ([], "missing"),
    ):
        assert validity._baseline_jobs(task, jobs, complete=True, workflow=WORKFLOW)["Test (ubuntu-latest)"] == expected


@pytest.mark.usefixtures("yaml_parser")
def test_baseline_refuses_colliding_matrix_values_and_workflow_jobs(task):
    original = {"job_name": "Test (ubuntu-latest)", "steps": ["Tests"]}
    other = {"job_name": "Test (ubuntu-24.04)", "steps": ["Tests"]}
    today = [_job(other["job_name"], "success"), _job(other["job_name"], "failure", "Tests")]
    states = validity._baseline_jobs(
        replace(task, failed_jobs=[original, other]), today, complete=True, workflow=WORKFLOW
    )
    assert set(states.values()) == {"ambiguous"}
    for workflow in (
        "jobs:\n  Test:\n    strategy:\n      matrix:\n        os: [ubuntu-latest, ubuntu-24.04]\n",
        "jobs:\n  a:\n    name: Test (ubuntu-latest)\n  b:\n    name: Test (ubuntu-24.04)\n",
    ):
        states = validity._baseline_jobs(
            replace(task, failed_jobs=[original]), today[1:], complete=True, workflow=workflow
        )
        assert states[original["job_name"]] == "ambiguous"
    assert validity._baseline_jobs(replace(task, failed_jobs=[]), today, complete=True, workflow=WORKFLOW) == {}


@pytest.mark.usefixtures("yaml_parser")
def test_baseline_distinguishes_job_definitions_by_matrix_values(task):
    raw = """jobs:
  a:
    name: ${{ matrix.label }}
    strategy:
      matrix:
        label: [Test A]
  b:
    name: ${{ matrix.label }}
    strategy:
      matrix:
        label: [Test B]
"""
    original = replace(task, failed_jobs=[{"job_name": "Test A", "steps": ["Tests"]}])
    assert validity._baseline_jobs(original, [_job("Test A", "failure", "Tests")], complete=True, workflow=raw) == {
        "Test A": "reproduced"
    }


@pytest.mark.usefixtures("yaml_parser")
def test_baseline_does_not_expand_enumerable_jit_target_to_any_job(task, tmp_path):
    raw = """jobs:
  interpreter:
    name: Interpreter (Debug)
  jit:
    name: ${{ matrix.target }} (${{ matrix.debug && 'Debug' || 'Release' }})
    strategy:
      matrix:
        target: [x86_64-apple-darwin/clang, aarch64-unknown-linux-gnu/gcc]
        debug: [true, false]
"""
    original = replace(task, failed_jobs=[{"job_name": "Interpreter (Debug)", "steps": ["Tests"]}])
    baseline = dict(verdict="failed", jobs=[_job("Interpreter (Debug)", "failure", "Tests")])
    states = validity._baseline_jobs(original, baseline["jobs"], complete=True, workflow=raw)
    assert states == {"Interpreter (Debug)": "reproduced"}
    assert validity.classify(baseline, {"verdict": "passed"}, "reproduced" in states.values()) == "usable"
    workflow_root = tmp_path / "workflows"
    workflow_root.mkdir()
    (workflow_root / f"{task.id}.yml").write_text(raw, encoding="utf-8")
    old = dict(
        judgment_version=2, baseline=baseline, baseline_jobs=[dict(name="Interpreter (Debug)", outcome="ambiguous")]
    )
    assert validity._needs_rejudge(tmp_path, original, old, {}, {})
    old["baseline_jobs"][0]["outcome"] = "reproduced"
    assert not validity._needs_rejudge(tmp_path, original, old, {}, {})


@pytest.mark.parametrize("header", [">-", ">", ">+"])
@pytest.mark.parametrize("name", ["Test", "Test suite"])
@pytest.mark.usefixtures("yaml_parser")
def test_baseline_catches_name_collision_with_folded_yaml_scalar(task, name, header):
    folded = "\n      ".join(name.split(" "))
    raw = f"jobs:\n  a:\n    name: {name}\n  b:\n    name: {header}\n      {folded}\n\n    runs-on: ubuntu-latest\n"
    original = replace(task, failed_jobs=[{"job_name": name, "steps": ["Tests"]}])
    assert validity._baseline_jobs(original, [_job(name + "\n", "failure", "Tests")], complete=True, workflow=raw) == {
        name: "ambiguous"
    }


@pytest.mark.parametrize(("name", "yaml_value"), [("Test", r'"T\u0065st"'), ("It's a test", "'It''s a test'")])
@pytest.mark.usefixtures("yaml_parser")
def test_yaml_escaped_matrix_values_can_name_the_same_job(task, name, yaml_value):
    raw = f"""jobs:
  fixed:
    name: "{name}"
  matrix-job:
    name: ${{{{ matrix.label }}}}
    strategy:
      matrix:
        label: [{yaml_value}]
"""
    assert job_name_candidates([name], raw) == {name: [("fixed", "exact"), ("matrix-job", "exact")]}
    original = replace(task, failed_jobs=[{"job_name": name, "steps": ["Tests"]}])
    assert validity._baseline_jobs(original, [_job(name, "failure", "Tests")], complete=True, workflow=raw) == {
        name: "ambiguous"
    }


@pytest.mark.usefixtures("yaml_parser")
def test_job_candidates_keep_distinct_rows_even_if_the_locator_can_choose_the_job():
    workflow = """
jobs:
  build:
    name: Build ${{ matrix.runtime['name'] }}
    strategy:
      matrix: {runtime: [{name: Python}], mode: [one, two]}
"""
    assert job_name_candidates(["Build Python"], workflow) == {"Build Python": [("build", "exact")] * 2}


@pytest.mark.usefixtures("yaml_parser")
def test_matrix_include_exclude_and_dynamic_names():
    workflow = """jobs:
  static:
    name: Build ${{ matrix.label }} (${{ matrix.debug && 'debug' || 'release' }})
    strategy:
      matrix:
        label: [a, b]
        debug: [true, false]
        exclude:
          - label: b
        include:
          - label: b
            debug: true
  dynamic:
    name: Deploy ${{ matrix.target }}
    strategy:
      matrix: ${{ fromJSON(inputs.targets) }}
  unresolved:
    name: Check ${{ inputs.display }}
"""
    names = ["Build a (debug)", "Build b (debug)", "Build b (release)", "Deploy staging", "Check title"]
    assert job_name_candidates(names, workflow) == {
        names[0]: [("static", "exact")],
        names[1]: [("static", "exact")],
        names[2]: [],
        names[3]: [("dynamic", "possible")],
        names[4]: [("unresolved", "possible")],
    }


@pytest.mark.usefixtures("yaml_parser")
def test_finite_matrix_formats_and_default_suffixes():
    workflow = """jobs:
  tox:
    name: ${{ matrix.tox == 'normal' && format('py{0}', matrix.python) || matrix.tox }}
    strategy:
      matrix:
        include:
          - tox: normal
            python: '3.10'
          - tox: min
  pytest:
    name: PyTest
    strategy:
      matrix:
        python: ['3.11']
        extra: [null]
"""
    names = ["py3.10", "min", "PyTest (3.11)"]
    assert job_name_candidates(names, workflow) == {
        names[0]: [("tox", "exact")],
        names[1]: [("tox", "exact")],
        names[2]: [("pytest", "exact")],
    }


@pytest.mark.parametrize(
    ("baseline", "fix", "reproduced", "expected"),
    [
        ("failed", "passed", True, "usable"),
        ("failed", "passed", False, "baseline_other_failure"),
        ("passed", "failed", False, "baseline_passed"),
        ("failed", "failed", True, "fix_failed"),
        ("failed", "reference_unavailable", True, "fix_unavailable"),
        ("checkout_failed", "passed", False, "not_runnable"),
        ("failed", "push_rejected", True, "not_runnable"),
        ("timeout", "passed", False, "infra"),
        ("failed", "api_error", True, "infra"),
    ],
)
def test_validity_categories(baseline, fix, reproduced, expected):
    assert validity.classify({"verdict": baseline}, {"verdict": fix}, reproduced) == expected


@pytest.mark.parametrize(
    ("arm", "conclusion", "job_conclusion", "expected"),
    [
        ("fix", "failure", "failure", "failed"),
        ("fix", "success", "skipped", "passed"),
        ("fix", "success", "neutral", "failed"),
        ("baseline", "success", "neutral", "passed"),
        ("fix", "neutral", "success", "failed"),
        ("fix", "cancelled", "cancelled", "infra"),
    ],
)
def test_observe_validity_waits_for_terminal_workflow(
    task, tmp_path, monkeypatch, arm, conclusion, job_conclusion, expected
):
    workspace = tmp_path / "checkout"
    workspace.mkdir()
    monkeypatch.setattr(outer_loop, "run_git", Mock())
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
            return {
                "jobs": [
                    dict(
                        name="Test (ubuntu-24.04)",
                        status="completed",
                        conclusion=job_conclusion,
                        steps=[
                            dict(name="Setup", number=1, conclusion="failure"),
                            dict(name="Tests", number=2, conclusion="failure"),
                            dict(name="Teardown", number=3, conclusion="timed_out"),
                        ],
                        labels=["ubuntu-24.04"],
                    )
                ]
            }
        run = _run(100, "completed" if now[0] else "in_progress", conclusion if now[0] else None)
        return {"workflow_runs": [run]} if "?" in path else run

    def sleep(seconds):
        now[0] += seconds

    api.request.side_effect = request
    result = outer_loop.run_outer_loop(
        task,
        workspace,
        "unused",
        "noema-ci-eval/project",
        "run-1",
        token="mock-token",
        api=api,
        validity=dict(save_push=Mock(), checkpoint=saved, set_queued=Mock(), after_push=cleaned, arm=arm),
        clock=lambda: now[0],
        sleep=sleep,
    )
    assert result["verdict"] == expected
    assert result["jobs"][0]["failed_step"] == "Setup"
    assert result["jobs"][0]["failed_steps"] == ["Setup", "Tests"]
    if job_conclusion == "failure":
        pytest.importorskip("yaml")
        assert (
            validity._baseline_jobs(task, result["jobs"], complete=True, workflow=WORKFLOW)["Test (ubuntu-latest)"]
            == "reproduced"
        )
    saved.assert_called_once_with([100])
    assert sum("head_sha=" in path for _, path in calls) >= 3
    assert all(method == "GET" for method, _ in calls)
    if arm == "baseline" and job_conclusion == "neutral":
        assert validity.classify(result, {"verdict": "passed"}, False) == "baseline_passed"


def test_queued_and_running_workflows_have_no_local_deadline(monkeypatch):
    now = [0]
    api = Mock()

    def sleep(seconds):
        now[0] += seconds

    def pages(_api, endpoint, key, deadline, **_):
        if key == "jobs":
            return [dict(name="Test", status=state(), conclusion="success" if now[0] >= 20000 else None)]
        return [run()]

    def run():
        return _run(100, state(), "success" if now[0] >= 20000 else None)

    def state():
        return "queued" if now[0] < 12000 else "in_progress" if now[0] < 20000 else "completed"

    monkeypatch.setattr(outer_loop, "_pages", pages)
    api.request.side_effect = lambda *a, **k: run()
    result = outer_loop.observe_commit(
        "noema-ci-eval/project",
        "c" * 40,
        token="mock-token",
        api=api,
        clock=lambda: now[0],
        sleep=sleep,
        interval=30,
        first_wait=600,
        validity=dict(checkpoint=Mock(), set_queued=Mock(), arm="fix", workflow_path=".github/workflows/ci.yml"),
    )
    assert result["verdict"] == "passed" and result["queued_seconds"] >= 12000
    assert result["polls"] < 200


def test_observe_saved_run_does_not_push(task, monkeypatch):
    api = Mock()
    publish = Mock(side_effect=AssertionError("unexpected push"))
    monkeypatch.setattr(outer_loop, "_publish", publish)

    def request(method, path, **_):
        assert method == "GET"
        if "head_sha=" in path:
            return {"workflow_runs": []}
        if "/jobs" in path:
            return {"jobs": [_job("Test", "success")]}
        assert path.endswith("/100")
        return _run(100)

    api.request.side_effect = request
    result = outer_loop.run_outer_loop(
        task,
        None,
        None,
        "noema-ci-eval/project",
        "saved",
        token="mock-token",
        api=api,
        validity=dict(resume_sha="c" * 40, push_started=0, run_ids=[100], set_queued=Mock(), arm="fix"),
        sleep=lambda _: None,
    )
    publish.assert_not_called()
    assert result["verdict"] == "passed"
    assert any(
        call.args == ("GET", "/repos/noema-ci-eval/project/actions/runs/100") for call in api.request.call_args_list
    )


@pytest.mark.parametrize("missing_jobs", [False, True])
def test_validity_observes_late_target_run_and_requires_jobs_for_each_run(missing_jobs):
    now = [0]
    updates = Mock()
    api = Mock()

    def request(method, path, **_):
        assert method == "GET"
        if "head_sha=" in path:
            unrelated = [
                _run(3, path=".github/workflows/noise.yml"),
                _run(4, event="pull_request"),
                _run(5, head_sha="d" * 40),
            ]
            target = [_run(1, "in_progress", None)] if not now[0] else [_run(1), _run(2, conclusion="failure")]
            return {"workflow_runs": [*unrelated, *target]}
        if "/runs/1/jobs" in path:
            return {"jobs": [_job("Test", "success")]}
        assert "/runs/2/jobs" in path
        return {"jobs": [] if missing_jobs else [_job("Test", "failure", "Tests")]}

    def sleep(seconds):
        now[0] += seconds

    api.request.side_effect = request
    result = outer_loop.observe_commit(
        "noema-ci-eval/project",
        "c" * 40,
        token="mock-token",
        api=api,
        clock=lambda: now[0],
        sleep=sleep,
        validity=dict(arm="fix", workflow_path=".github/workflows/ci.yml", checkpoint=updates, set_queued=Mock()),
    )
    assert result["verdict"] == ("api_error" if missing_jobs else "failed")
    assert [r["id"] for r in result["workflow_runs"]] == [1, 2]
    assert [call.args[0] for call in updates.call_args_list] == [[1], [1, 2]]


@pytest.mark.parametrize("first", ["undelivered", "published_after_error", "ended_infra"])
def test_checkpoint_retries_only_after_confirming_publication(task, tmp_path, monkeypatch, first):
    now = [0]
    pushes = []
    checkouts = Mock(return_value=None)
    checkpoint = tmp_path / "attempt.json"
    monkeypatch.setattr(validity, "_checkout", checkouts)
    monkeypatch.setattr(validity.time, "sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    monkeypatch.setattr(outer_loop, "run_git", Mock())
    monkeypatch.setattr(outer_loop, "_candidate", lambda *a: ("c" if not pushes else "d") * 40)

    def push(_scratch, _target, sha, branch, _token, validity_mode):
        assert validity_mode
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        assert (state["publication"], state["sha"], state["branch"]) == ("pending", sha, branch)
        pushes.append(branch)
        return "transport" if len(pushes) == 1 and first != "ended_infra" else None

    def request(method, path, **_):
        assert method == "GET"
        if "/git/ref/" in path:
            if first == "undelivered":
                raise APIError(404, path)
            return {"object": {"sha": "c" * 40}}
        if "/jobs" in path:
            return {"jobs": [_job("Test", "success")]}
        if "head_sha=" in path:
            sha = "d" * 40 if len(pushes) == 2 else "c" * 40
            terminal = "cancelled" if first == "ended_infra" and len(pushes) == 1 else "success"
            return {"workflow_runs": [_run(len(pushes), conclusion=terminal, head_sha=sha)]}
        return {"full_name": "noema-ci-eval/project"}

    def observe(*args, **kwargs):
        return outer_loop.run_outer_loop(*args, **kwargs, clock=lambda: now[0], sleep=validity.time.sleep)

    monkeypatch.setattr(outer_loop, "_push", push)
    monkeypatch.setattr(validity, "run_outer_loop", observe)
    api = Mock()
    api.request.side_effect = request
    arm = validity._run_arm(
        task,
        "noema-ci-eval/project",
        tmp_path,
        checkpoint,
        "fix",
        validity.Lock(),
        validity._QueueAdmission(8),
        "mock-token",
        api,
        "noema-ci-eval",
        {"interval": 1},
        10,
        1,
        "workflow",
    )
    assert arm["verdict"] == "passed"
    assert len(set(pushes)) == checkouts.call_count == (1 if first == "published_after_error" else 2)
    if first == "undelivered":
        assert sum("/git/ref/" in call.args[1] for call in api.request.call_args_list) == 2
    assert json.loads(checkpoint.read_text(encoding="utf-8"))["publication"] == "published"


def test_fork_and_checkout_transport_errors_are_retryable(task, tmp_path, monkeypatch):
    api = Mock()
    api.request.side_effect = [
        APIError(503, "/repos/upstream/project"),
        {"fork": False, "full_name": task.repo},
        {"fork": True, "source": {"full_name": task.repo}},
    ]
    monkeypatch.setattr(validity.time, "sleep", Mock())
    assert validity._retry_fork_lookup(task, {}, api, "eval", 1, 1) == ("eval/project", None)
    assert api.request.call_count == 3

    checkout = Mock(side_effect=[WorkspaceError("git fetch exited 128: Could not resolve host"), None])
    monkeypatch.setattr(validity, "checkout_workspace", checkout)
    run = Mock(return_value={"verdict": "passed", "jobs": []})
    monkeypatch.setattr(validity, "run_outer_loop", run)
    arm = validity._run_arm(
        task,
        "eval/project",
        tmp_path,
        tmp_path / "state.json",
        "baseline",
        validity.Lock(),
        validity._QueueAdmission(8),
        "mock-token",
        api,
        "eval",
        {"interval": 1},
        10,
        1,
        "workflow",
    )
    assert arm["verdict"] == "passed" and checkout.call_count == 2 and run.call_count == 1
    assert arm["retried_runs"][0]["reason"] == "checkout_transport"


def test_renamed_fork_keeps_allocated_target_through_planning_and_retry(task):
    first = replace(task, id="first", repo="owner-a/project")
    desired = replace(task, id="desired", repo="owner-b/project")
    api = Mock()
    api.request.side_effect = [
        {"fork": False, "full_name": first.repo},
        {"fork": False, "full_name": desired.repo},
        {"fork": True, "source": {"full_name": first.repo}},
        APIError(503, "/repos/eval/owner-b-project"),
    ]
    plan = eval_forks.plan_forks([first, desired], api, "eval")
    (item,) = plan["unavailable"]
    assert (item["task_id"], item["source"], item["target"]) == ("desired", desired.repo, "eval/owner-b-project")
    api.reset_mock()
    api.request.side_effect = [
        {"fork": False, "full_name": desired.repo},
        {"fork": True, "source": {"full_name": desired.repo}},
    ]
    assert validity._retry_fork_lookup(desired, {}, api, "eval", 1, 1, allocation=item) == (
        "eval/owner-b-project",
        None,
    )
    assert [call.args[1] for call in api.request.call_args_list] == [
        "/repos/owner-b/project",
        "/repos/eval/owner-b-project",
    ]

    api.request.side_effect = [
        {"fork": False, "full_name": desired.repo},
        {"fork": True, "source": {"full_name": first.repo}},
        {"fork": True, "source": {"full_name": desired.repo}},
    ]
    assert validity._retry_fork_lookup(desired, {}, api, "eval", 1, 1) == ("eval/owner-b-project", None)


def test_legacy_checkpoint_confirms_branch_by_task_prefix_and_sha(task):
    api = Mock()
    api.request.return_value = [dict(ref=f"refs/heads/noema-eval/{task.id}/old-baseline", object={"sha": "c" * 40})]
    assert validity._confirm_push(dict(target="eval/project", sha="c" * 40), task, api, 1) == "published"
    api.request.assert_called_once_with("GET", f"/repos/eval/project/git/matching-refs/heads/noema-eval/{task.id}")


def test_rejudging_disappeared_run_does_not_publish_a_replacement(task, tmp_path, monkeypatch):
    checkpoint = tmp_path / "saved.json"
    checkpoint.write_text(
        json.dumps(
            dict(
                target="eval/project",
                sha="c" * 40,
                push_started=0,
                run_ids=[123],
                publication="published",
                result={"verdict": "failed"},
            )
        ),
        encoding="utf-8",
    )
    observe = Mock(return_value=dict(verdict="infra", reason="run_missing", jobs=None))
    monkeypatch.setattr(validity, "_attempt_arm", observe)
    monkeypatch.setattr(validity.time, "sleep", Mock())
    result = validity._run_arm(
        task,
        "eval/project",
        tmp_path,
        checkpoint,
        "baseline",
        validity.Lock(),
        validity._QueueAdmission(8),
        "mock-token",
        Mock(),
        "eval",
        {"interval": 1},
        10,
        1,
        WORKFLOW,
        rejudge=True,
    )
    assert result["verdict"] == "infra"
    assert observe.call_count == 2
    assert all(
        call.args[-1]["resume_sha"] == "c" * 40 and call.args[-1]["run_ids"] == [123] for call in observe.call_args_list
    )
    assert json.loads(checkpoint.read_text(encoding="utf-8"))["publication"] == "published"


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
    pinned, count = outer_loop._ensure_standard_runners(text, job_identity.DEFAULT_RUNNER_MAP)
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


def test_validity_cli_reports_missing_optional_yaml_before_reading_inputs(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "yaml", None)
    args = [
        "validity",
        "run",
        "--import-dir",
        str(tmp_path / "missing-import"),
        "--plan",
        str(tmp_path / "missing-plan"),
        "--workspace-root",
        str(tmp_path / "workspace"),
        "--results-dir",
        str(tmp_path / "results"),
        "--split",
        "dev",
    ]
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 1
    assert "Install noema[ci]" in capsys.readouterr().err
    assert not (tmp_path / "workspace").exists()


def test_report_counts_excluded_tag_steps_without_changing_primary_categories(task, tmp_path):
    root = tmp_path / "import"
    (root / "tasks").mkdir(parents=True)
    kept = replace(task, id="kept")
    write_tasks(root / "tasks/test.jsonl", [task, kept])
    write_tasks(root / "tasks/dev.jsonl", [])
    data = tmp_path / "results"
    data.mkdir()
    jobs = [_job("Test", "failure", "Get tags"), _job("Test 2", "success", "Run git describe")]
    failure = dict(verdict="failed", jobs=jobs)
    pilot._append_row(data / "results.jsonl", dict(task_id=task.id, split="test", category="fix_failed", fix=failure))
    pilot._append_row(data / "results.jsonl", dict(task_id=kept.id, split="test", category="usable", baseline=failure))
    output = tmp_path / "report"
    assert (
        cli.main(["validity", "report", "--import-dir", str(root), "--results-dir", str(data), "--out", str(output)])
        == 0
    )
    result = json.loads((output / "validity.json").read_text(encoding="utf-8"))
    assert result["exclusion_subcategories"]["git_tag_step_failure"]["test"] == {"fix_failed": 1}
    assert result["tasks"][0]["category"] == "fix_failed"
    assert result["tasks"][0]["tag_failure_steps"] == ["Get tags"]
    assert "exclusion_detail" not in result["tasks"][1]
    assert "| test | 0 | 1 | 1 |" in (output / "STATUS.md").read_text(encoding="utf-8")


@pytest.mark.usefixtures("yaml_parser")
def test_tag_heuristic_uses_archived_step_command_and_ignores_no_tags_and_timeout():
    workflow = """jobs:
  build:
    steps:
      - name: Read version
        run: git describe --tags
      - name: Update shallow history
        run: git fetch --no-tags origin
"""
    jobs = [
        _job("build", "failure", "Read version"),
        _job("clone", "failure", "Update shallow history"),
        _job("slow", "timed_out", "Get tags"),
        _job("command", "failure", "Run git fetch origin +refs/tags/*:refs/tags/*"),
    ]
    assert failed_tag_steps({"jobs": jobs}, workflow) == [
        "Read version",
        "Run git fetch origin +refs/tags/*:refs/tags/*",
    ]


@pytest.mark.usefixtures("yaml_parser")
def test_validity_cli_runs_both_arms_with_explicit_test_access_and_resumes(task, tmp_path, monkeypatch):
    root = tmp_path / "import"
    (root / "tasks").mkdir(parents=True)
    (root / "workflows").mkdir()
    (root / "workflows" / f"{task.id}.yml").write_text("# mock workflow\n" + WORKFLOW, encoding="utf-8")
    write_tasks(root / "tasks/test.jsonl", [task])
    write_tasks(root / "tasks/dev.jsonl", [replace(task, id="dev-item", split="dev")])
    plan = tmp_path / "plan.json"
    plan.write_text(
        json.dumps(
            {
                "org": "noema-ci-eval",
                "forks": [
                    {
                        "target": "noema-ci-eval/project",
                        "state": "ready",
                        "tasks": [{"task_id": task.id, "repo": task.repo}],
                    }
                ],
            }
        )
    )
    monkeypatch.setenv("NOEMA_CI_EVAL_TOKEN", "mock-token")
    offline_api = Mock()
    offline_api.request.side_effect = AssertionError("Unexpected GitHub request")
    monkeypatch.setattr(validity, "GitHubAPI", lambda *a, **k: offline_api)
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

    monkeypatch.setattr(pilot, "run_git", git)
    monkeypatch.setattr(validity, "run_outer_loop", push)
    results, work = tmp_path / "results", tmp_path / "workspace"
    args = [
        "validity",
        "run",
        "--import-dir",
        str(root),
        "--plan",
        str(plan),
        "--workspace-root",
        str(work),
        "--results-dir",
        str(results),
        "--split",
        "test",
    ]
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
    assert (
        cli.main(
            [
                "validity",
                "report",
                "--import-dir",
                str(root),
                "--results-dir",
                str(results),
                "--results-dir",
                str(tmp_path / "future"),
                "--out",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads((output / "validity.json").read_text(encoding="utf-8"))
    assert report["counts"]["test"]["baseline_passed"] == 1
    assert report["counts"]["dev"]["pending"] == 1

    row.pop("judgment_version")
    (results / "results.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    stale = work / ("e" * 32)
    stale.mkdir()
    unrelated = work / ("f" * 32)
    unrelated.mkdir()
    for arm, run_id in (("baseline", 20), ("fix", 21)):
        path = results / ".checkpoints" / f"{task.id}-{arm}.json"
        state = json.loads(path.read_text(encoding="utf-8"))
        state.pop("publication", None)
        state.update(sha="c" * 40, push_started=0, run_ids=[run_id])
        state["result"].pop("judgment_version")
        if arm == "baseline":
            state["owned_checkout"] = {"root": str(work.resolve()), "id": stale.name}
        path.write_text(json.dumps(state), encoding="utf-8")
    keep = tmp_path / "approved.txt"
    keep.write_text(task.id, encoding="utf-8")
    resume = [*args, "--allow-test-reference", "--rejudge"]
    assert cli.main([*resume, "--keep-reviewed", str(keep)]) == 0
    observed = []

    def observe(_task, workspace, _workflow, _target, _attempt, *, validity, **_):
        assert workspace is None and validity["resume_sha"] == "c" * 40
        observed.extend(validity["run_ids"])
        baseline = validity["arm"] == "baseline"
        return dict(
            verdict="failed" if baseline else "passed",
            jobs=[
                _job("Test (ubuntu-24.04)", "failure", "Tests") if baseline else _job("Test", "success"),
            ],
        )

    monkeypatch.setattr(validity, "run_outer_loop", observe)
    assert cli.main(resume) == 0 and observed == [20, 21]
    assert not stale.exists() and unrelated.exists()
    latest = json.loads((results / "results.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert (latest["rejudged_from"], latest["category"]) == ("baseline_passed", "usable")
    assert cli.main(resume) == 0 and observed == [20, 21]
    assert (
        cli.main(["validity", "report", "--import-dir", str(root), "--results-dir", str(results), "--out", str(output)])
        == 0
    )
    assert "`test-item` from `baseline_passed` to `usable`" in (output / "STATUS.md").read_text(encoding="utf-8")
