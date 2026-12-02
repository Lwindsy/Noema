import json
from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from agents.ci.bench.crb_import import write_log_snapshot
from agents.ci.environment import local_env
from agents.ci.environment.workspace import WorkspaceError
from agents.ci.experiment import outer_gate
from agents.ci.experiment.replay_config import validate_config
from agents.ci.github.github_api import DEFAULT_ORG
from agents.ci.repair import task_runner as runner
from agents.ci.repair.fix_state import BUDGET_KEYS
from tests.ci.test_repair_session import call, finish
from tests.ci.test_review import blind, compare
from tests.ci.test_workspace import commit, git, task
from tests.mock_llm import MockLLM


def configuration():
    model = dict(model="fixture-model", protocol="anthropic", api_base="http://127.0.0.1:1", api_key_env="FIXTURE_KEY")
    return dict(
        run_name="fixture",
        arm="no-skill",
        split="dev",
        repair=model,
        review=model.copy(),
        budget=dict.fromkeys(BUDGET_KEYS) | {"cost_usd": 1},
        max_rounds=2,
        total_cost_usd=5,
        triage_gate="record",
        review_gate="enforce",
        inner=dict(kind="skip", reason="fixture"),
        backend=dict(kind="none"),
        outer=dict(kind="none"),
        workers=2,
        task_timeout_seconds=60,
    )


@pytest.mark.parametrize(
    "section,fields",
    [
        (None, tuple(configuration())),
        ("repair", tuple(configuration()["repair"])),
        ("review", tuple(configuration()["review"])),
        ("budget", BUDGET_KEYS),
        ("inner", ("kind", "reason")),
        ("backend", ("kind", "image", "network")),
        ("outer", ("kind", "token_env", "forks_plan")),
    ],
)
def test_required_fields(section, fields):
    for key in fields:
        cfg = configuration()
        cfg.update(
            backend=dict(kind="docker", image="example", network="setup"),
            outer=dict(kind="github", token_env="TEST_TOKEN", forks_plan="plan.json"),
        )
        validate_config(cfg)
        del (cfg if section is None else cfg[section])[key]
        with pytest.raises(ValueError):
            validate_config(cfg)


@pytest.mark.parametrize(
    "updates",
    [
        {"unknown": True},
        {"review": {}},
        {"split": "test"},
        {"allow_test": 1},
        {"arm": "repo-skill"},
        {"review_gate": "ignore"},
        {"review": configuration()["review"] | {"reasoning_effort": "none"}},
        {"repair": configuration()["repair"] | {"protocol": "openai", "reasoning_effort": " "}},
        {"inner": {"kind": "real", "reason": "test"}},
        {"budget": dict.fromkeys(BUDGET_KEYS)},
        {"workers": False},
        {"total_cost_usd": float("inf")},
        {"outer": {"kind": "none", "token": "x"}},
        {"triage": {"model": "x"}},
        {"max_rounds": -1},
        *({"learning": {"ci_passes": value}} for value in (0, 3, True, 2.0, "2", None)),
        {"learning": None},
        {"learning": {}},
        {"learning": {"ci_passes": 2, "unknown": 1}},
        {"repair": configuration()["repair"] | {"api_base": "https://u:pass@example.com"}},
        {"repair": configuration()["repair"] | {"api_key_env": "sk-fixture"}},
    ],
)
def test_invalid_config(updates):
    with pytest.raises(ValueError):
        validate_config(configuration() | updates)


def test_openai_roles_accept_explicit_reasoning_effort():
    cfg = configuration()
    for role in ("repair", "review"):
        cfg[role].update(protocol="openai", reasoning_effort="none")
    assert validate_config(cfg) == cfg


@pytest.mark.parametrize("network", ["bridge", "none", "host"])
def test_invalid_network_rejected_and_explicit_test_split_allowed(network):
    cfg = configuration() | dict(backend=dict(kind="docker", image="python", network=network))
    with pytest.raises(ValueError, match="network"):
        validate_config(cfg)
    cfg["backend"]["network"] = "setup"
    validate_config(cfg | dict(split="test", allow_test=True, triage=None))


def local_task(root):
    repo = root / "upstream"
    repo.mkdir()
    git(repo, "init", "--template=", "-b", "main")
    commit(repo, "parent")
    record = task(commit(repo, "a.txt"), commit(repo, "future-only"))
    for name in ("logs", "workflows", "oracle", "tasks"):
        (root / name).mkdir()
    write_log_snapshot(root / record.log_snapshot, [("build", "Unclassified log")])
    return record, repo.as_uri()


@pytest.fixture
def trial(tmp_path, env, monkeypatch):
    record, url = local_task(tmp_path)
    key = "task-runner-private-fixture"
    monkeypatch.setenv("FIXTURE_KEY", key)
    cfg = configuration()
    out, work = tmp_path / "out", tmp_path / "work"

    def run():
        return runner.run_task(record, cfg, out, work, import_dir=tmp_path, url=url)

    return record, cfg, out, work, run, key


@pytest.mark.parametrize(
    ("passes", "second", "confirmed", "count"),
    [
        (None, None, "not_run", 1),
        (1, None, "not_run", 1),
        (2, "passed", "pass", 2),
        (2, "failed", "fail", 1),
        (2, "no_signal", "infra", 1),
        (2, "exception", "infra", 1),
        (2, None, "infra", 1),
    ],
)
def test_repair_through_real_gates_and_evaluation_only_record(
    trial, tmp_path, monkeypatch, passes, second, confirmed, count
):
    record, cfg, out, work, run, key = trial
    fork = DEFAULT_ORG + "/private-eval-target"
    plan = tmp_path / "forks.json"
    runner.save(
        plan,
        dict(
            org=DEFAULT_ORG,
            forks=[dict(source=record.repo, target=fork, tasks=[dict(task_id=record.id, repo=record.repo)])],
        ),
    )
    (tmp_path / "workflows" / "fixture.yml").write_text("jobs: {}", encoding="utf-8")
    (tmp_path / "oracle" / "fixture.json").write_text("PRIVATE_ORACLE_DIFF", encoding="utf-8")
    cfg["outer"] = dict(kind="github", forks_plan=str(plan), token_env="FIXTURE_TOKEN")
    if passes is not None:
        cfg["learning"] = {"ci_passes": passes}
    cfg["budget"]["outer_ci_runs"] = 1
    monkeypatch.setenv("FIXTURE_TOKEN", "private-outer-credential")
    forbidden = [
        record.reference_fix_sha,
        "PRIVATE_ORACLE_DIFF",
        fork,
        "EVAL_RUN_CANARY",
        key,
        "private-outer-credential",
    ]

    now, pushes = [100], []
    monkeypatch.setattr(runner, "monotonic", lambda: now[0])

    def observe(task, workspace, workflow, target, run_id, **options):
        assert task == record and workflow == "jobs: {}" and target == fork
        assert not out.is_relative_to(workspace)
        assert work in workspace.parents and (workspace / "a.txt").read_text() == "fixed\n"
        for path in workspace.rglob("*"):
            if path.is_file():
                assert not any(v.encode() in path.read_bytes() for v in forbidden)
        assert "ubuntu-latest" in options["runner_map"] and options["early_failure"] is False
        pushes.append(run_id)
        if len(pushes) == 1:
            now[0] += 5
            verdict = "passed"
        else:
            assert json.loads((out / "outer_clock.json").read_bytes()) == [5, 105]
            now[0] += 120
            if second == "exception":
                raise RuntimeError(f"Confirmation unavailable {key}")
            if second is None:
                return None
            verdict = second
        return dict(verdict=verdict, repo=fork, link="EVAL_RUN_CANARY", secret=key, elapsed_seconds=5)

    monkeypatch.setattr(outer_gate, "run_outer_loop", observe)
    script = [
        call("read_file", file_path="a.txt"),
        call(
            "record_hypothesis",
            hypothesis="Wrong text",
            evidence=["a.txt"],
            verification="Read file",
            expected_scope=["a.txt"],
        ),
        call("edit_file", file_path="a.txt", old_string="a.txt", new_string="fixed"),
        finish(),
        blind(),
        compare(),
    ]
    mock = MockLLM(script).start()
    try:
        for role in ("repair", "review"):
            cfg[role]["api_base"] = mock.anthropic_base
        result = run()
        assert result["verdict"] == "fixed", result["reason"]
        assert result["gates"] == dict(policy="pass", inner="skipped", review="pass", outer="pass")
        assert result["reason"] == "All required gates accepted the candidate."
        assert (result["ci_passes"], result["confirm"]) == (count, confirmed)
        assert result["outer_ci_runs"] == 1 and result["outer_wait_seconds"] == 5
        assert json.loads((out / "state.json").read_bytes())["budget_used"]["outer_ci_runs"] == 1
        assert result["wall_seconds"] == 5 and result["confirm_seconds"] == (120 if passes == 2 else 0)
        if confirmed in ("fail", "infra"):
            assert result["confirm_reason"]
        else:
            assert "confirm_reason" not in result
        assert result["model_calls"] == len(script) and result["triage"]["category"] == "unknown"
        assert result["usage"]["cost_usd"] > 0 and result["rounds"] == 1
        assert result["cleanup_errors"] == [] and list(work.iterdir()) == []
        assert run() == json.loads((out / "result.json").read_bytes()) == result
        requests = json.dumps(mock.requests)
        assert "There is no local execution environment" in requests
        assert all("run_command" not in {tool["name"] for tool in req["tools"]} for req in mock.requests)
        assert result["local_env"] == {"status": "none", "blockers": []}
        assert not any(v in requests for v in forbidden)
        for path in out.rglob("*"):
            if path.is_file():
                blocked = forbidden if path.name != "outer_runs.jsonl" else [key, "private-outer-credential"]
                assert not any(v.encode() in path.read_bytes() for v in blocked), path.name
        observations = list(map(json.loads, (out / "outer_runs.jsonl").read_text().splitlines()))
        assert len(pushes) == len(set(pushes)) == len(observations) == (2 if passes == 2 else 1)
        observation = observations[0]
        assert observation["round"] == 1 and observation["run"]["repo"] == fork
        assert observation["run"]["link"] == "EVAL_RUN_CANARY"
        if passes == 2:
            assert observations[1]["round"] == "confirm" and "-confirm-" in pushes[1]
            assert observations[1]["run"]["verdict"] == (second if second not in (None, "exception") else "infra")
            assert json.loads((out / "outer_clock.json").read_bytes()) == [125, None]
    finally:
        mock.stop()
        mock._server.server_close()


def test_enforced_triage_avoids_session(trial, monkeypatch):
    _, cfg, out, _, run, _ = trial
    cfg["triage_gate"] = "enforce"
    cfg["learning"] = {"ci_passes": 2}
    session = Mock(side_effect=AssertionError)
    monkeypatch.setattr(runner, "RepairSession", session)
    result = run()
    assert result["triage_blocked"] and result["verdict"] == "gave_up" and "unknown" in result["reason"]
    assert (result["ci_passes"], result["confirm"], result["confirm_seconds"]) == (0, "not_run", 0)
    assert not (out / "outer_runs.jsonl").exists()
    assert result["usage"]["cost_usd"] == 0 and not (out / "state.json").exists()
    session.assert_not_called()


@pytest.mark.parametrize("role,protocol", [("repair", "openai"), ("review", "anthropic")])
def test_model_error_reaches_task_reason(trial, env, role, protocol):
    _, cfg, out, _, run, key = trial
    message = (
        "Function tools with reasoning_effort are not supported for gpt-6-luna in /v1/chat/completions. "
        "To use function tools, use /v1/responses or set reasoning_effort to 'none'."
    )
    script = [
        call("read_file", file_path="a.txt"),
        call(
            "record_hypothesis",
            hypothesis="Wrong text",
            evidence=["a.txt"],
            verification="Read file",
            expected_scope=["a.txt"],
        ),
        call("edit_file", file_path="a.txt", old_string="a.txt", new_string="fixed"),
        finish(),
    ]
    _, good = env("anthropic", script)

    class Broken(MockLLM):
        def _handler(self):
            class Handler(super()._handler()):
                def _openai(self, req):
                    self._json(400, {"error": {"message": message + " " + key}})

                _anthropic = _openai

            return Handler

    bad = Broken([]).start()
    try:
        cfg["repair"]["api_base"] = good.anthropic_base
        cfg[role].update(protocol=protocol, api_base=bad.openai_base if protocol == "openai" else bad.anthropic_base)
        result = run()
        assert result["verdict"] == "error" and "HTTP 400" in result["reason"]
        trace = (out / "trace.jsonl").read_text(encoding="utf-8")
        (event,) = [r for r in map(json.loads, trace.splitlines()) if r.get("stop_reason") == "error"]
        assert event["message"] == message + " [REDACTED]"
        assert result["reason"] == f"BadRequestError (HTTP 400): {event['message']}"
        assert key not in json.dumps(result) + trace
    finally:
        bad.stop()
        bad._server.server_close()


def test_missing_fork_stops_before_container_and_session(trial, tmp_path, monkeypatch):
    task, cfg, out, _, run, _ = trial
    plan = tmp_path / "forks.json"
    runner.save(
        plan,
        dict(
            org=DEFAULT_ORG,
            forks=[
                dict(
                    source=task.repo,
                    target=DEFAULT_ORG + "/fixture",
                    tasks=[dict(task_id="other-task", repo=task.repo)],
                )
            ],
        ),
    )
    cfg.update(
        backend=dict(kind="docker", network="setup", image="fixture"),
        outer=dict(kind="github", forks_plan=str(plan), token_env="FIXTURE_TOKEN"),
    )
    docker, session = Mock(side_effect=AssertionError), Mock(side_effect=AssertionError)
    monkeypatch.setattr(local_env, "DockerBackend", docker)
    monkeypatch.setattr(runner, "RepairSession", session)
    result = run()
    assert result["verdict"] == "error" and result["reason"] == "No evaluation fork configured for this task."
    assert result["model_calls"] == 0 and result["usage"]["cost_usd"] == 0
    assert result == json.loads((out / "result.json").read_bytes())
    docker.assert_not_called()
    session.assert_not_called()


def test_failed_proxy_install_reaches_repair_and_review(trial, tmp_path, env, monkeypatch):
    task, cfg, out, _, run, _ = trial
    plan = tmp_path / "forks.json"
    fork = dict(source=task.repo, target=DEFAULT_ORG + "/fixture", tasks=[dict(task_id=task.id, repo=task.repo)])
    runner.save(plan, dict(org=DEFAULT_ORG, forks=[fork]))
    outer = Mock(return_value=dict(status="pass", wait_seconds=0, run={}))
    monkeypatch.setattr(runner, "make_outer_gate", lambda *a, **kw: outer)
    cfg.update(
        backend=dict(kind="docker", network="setup"),
        inner=dict(kind="local", setup_timeout_seconds=45, command_timeout_seconds=15),
        outer=dict(kind="github", forks_plan=str(plan), token_env="FIXTURE_TOKEN"),
    )
    (tmp_path / "workflows/fixture.yml").touch()
    job = dict(
        services={"pypi_wayback": dict(image="ghcr.io/waleko/pypi-wayback", ports=["8629:8080"])},
        steps=[dict(run="pip install flake8"), dict(run="flake8 .")],
    )
    monkeypatch.setattr(
        local_env, "locate_failure", lambda *_: dict(job=job, workflow={}, matrix={}, step_index=1, blockers=[])
    )
    monkeypatch.setattr(local_env, "wayback", lambda *_: nullcontext("http://172.17.0.5:8080"))
    backend = Mock()
    backend.run.side_effect = [(1, "Install failed"), (0, "offline command completed")]
    monkeypatch.setattr(local_env, "DockerBackend", Mock(return_value=backend))
    script = [
        call("run_command", cmd="pwd"),
        call("read_file", file_path="a.txt"),
        call(
            "record_hypothesis",
            hypothesis="Wrong text",
            evidence=["a.txt"],
            verification="Read file",
            expected_scope=["a.txt"],
        ),
        call("edit_file", file_path="a.txt", old_string="a.txt", new_string="fixed"),
        finish(),
        blind(),
        compare(),
    ]
    _, mock = env("anthropic", script)
    for role in ("repair", "review"):
        cfg[role]["api_base"] = mock.anthropic_base
    result = run()
    assert result["model_calls"] == len(script), result["reason"]
    record = json.loads((out / "local_env.json").read_bytes())
    assert record["status"] == "setup_failed" and record["used_proxy"] and record["setup"][0]["exit_code"] == 1
    assert [c[0] for c in backend.method_calls] == ["prepare", "run", "offline", "run", "cleanup"]
    requests = json.dumps(mock.requests)
    assert "not fully installed" in requests and "offline command completed" in requests
    assert result["gates"] == dict(policy="pass", inner="skipped", review="pass", outer="pass")
    assert result["gate_reasons"]["inner"] == "Workflow setup failed."
    assert result["verdict"] == "fixed"
    outer.assert_called_once()


def test_describe_error_without_traceback(monkeypatch):
    monkeypatch.setenv("FIXTURE_KEY", "frame-free-key")
    exc = ValueError("unavailable frame-free-key")
    assert (
        runner.describe_error(exc, runner.credential_cleaner(configuration())) == "ValueError: unavailable [REDACTED]"
    )


def test_docker_cleanup_failure_keeps_verdict_and_does_not_forward_credentials(trial, monkeypatch):
    _, cfg, out, work, run, key = trial
    cfg["learning"] = {"ci_passes": 2}
    cfg["backend"] = dict(kind="docker", image="fixture", network="setup")
    docker = Mock()
    docker.return_value.cleanup.side_effect = RuntimeError(key)
    monkeypatch.setattr(local_env, "DockerBackend", docker)
    docker.return_value.run.side_effect = [(0, key), (1, "FAILED test_a.py::test_a - AssertionError: " + key)]

    def repair(session, **kw):
        docker.return_value.offline.assert_called_once()
        docker.return_value.run.assert_not_called()
        assert "not fully installed" in session.local_environment
        assert kw["gates"]["inner"](None, None, None) == dict(status="skipped", reason=cfg["inner"]["reason"])
        tools = session.tools
        assert json.loads(tools.execute("run_command", {"cmd": "pwd"}))["output"] == "[REDACTED]"
        tests = json.loads(tools.execute("run_tests", {"selection": ["test_a.py"]}))
        assert tests["failed"] == ["test_a.py::test_a"] and key not in json.dumps(tests)
        assert docker.return_value.run.call_args.kwargs == {"network": False}
        return runner.initial_result(kw["task"], kw["arm"], kw["model"], kw["state"].triage) | dict(verdict="gave_up")

    monkeypatch.setattr(runner, "run_fix", repair)
    result = run()
    assert docker.call_args.kwargs == {"network": "setup", "image": "fixture"}
    docker.return_value.offline.assert_called_once_with(docker.return_value.prepare.return_value)
    assert result["local_env"]["status"] == "skipped"
    assert json.loads((out / "local_env.json").read_bytes())["reason"] == cfg["inner"]["reason"]
    docker.return_value.cleanup.assert_called_once_with(docker.return_value.prepare.return_value)
    assert result["verdict"] == "gave_up" and result["cleanup_errors"] == ["Container cleanup failed."]
    assert result["ci_passes"] == 0 and result["confirm"] == "not_run"
    assert not list(work.iterdir())


@pytest.mark.parametrize("checkout", (True, False))
def test_errors_are_durable_and_sanitized(trial, monkeypatch, checkout):
    _, _, out, work, run, key = trial
    exc = WorkspaceError if checkout else RuntimeError

    def fail(*args, **kwargs):
        raise exc(f"Fixture diagnostic {key} " + "x" * 400)

    monkeypatch.setattr(runner, "checkout_workspace" if checkout else "build_dossier", fail)
    result = run()
    assert result["verdict"] == "error" and key not in (out / "result.json").read_text()
    assert f"test_task_runner.py:{fail.__code__.co_firstlineno + 1}" in result["reason"]
    assert "Fixture diagnostic [REDACTED]" in result["reason"] and len(result["reason"]) <= 300
    assert not list(work.iterdir())
