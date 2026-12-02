import json
from dataclasses import replace
from itertools import repeat
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest

from agents.ci.adapters import get_adapter
from agents.ci.diagnosis.dossier import build_dossier
from agents.ci.environment import local_env as local
from agents.ci.experiment.replay_config import validate_config
from agents.ci.repair.task_runner import credential_cleaner
from agents.ci.repro import Env
from agents.ci.repro.docker import DEFAULT_IMAGE, cache_volume
from tests.ci.test_repro_docker import docker_cli, make_probe_wheel, real_docker
from tests.ci.test_task_runner import configuration
from tests.ci.test_workspace import git, task

KEY = "private-local-fixture-key"
INNER = dict(kind="local", setup_timeout_seconds=45, command_timeout_seconds=15)
NODE = "test_app.py::test_value"
LINT = "app.py:3:1: F401 'os' imported but unused"
ARCHIVED = "core.py:4:1: F821 undefined name 'x'\n" + LINT
OFFLINE_PIP = "ERROR: Could not find a version that satisfies the requirement ci-probe"
WEBUI_F821 = "webui.py:28:12: F821 Undefined name `cmd_opts`"
RUFF_LOG = "##[group]Run ruff check .\n##[endgroup]\n" + WEBUI_F821


def local_config():
    return configuration() | dict(inner=INNER.copy(), backend=dict(kind="docker", network="setup"))


@pytest.mark.parametrize(
    "inner,backend",
    [
        (INNER, {"kind": "none"}),
        (dict(kind="local", setup_timeout_seconds=20), dict(kind="docker", network="setup")),
        (INNER | {"command_timeout_seconds": 0}, dict(kind="docker", network="setup")),
    ],
)
def test_invalid_local_config(inner, backend):
    with pytest.raises(ValueError):
        validate_config(configuration() | dict(inner=inner, backend=backend))


class Backend:
    def __init__(self, work, **options):
        self.work = work
        self.options = options
        self.connected = True
        self.calls = []
        self.pull_timeout = 30
        self.install = self.current_test = 0
        self.base_test = "PASSED " + NODE
        self.repro = [1, 1]
        self.diagnostics = repeat(LINT)

    def prepare(self, task):
        return Env(task.id, "fixture-container", self.work, self.options["image"])

    def offline(self, env):
        self.connected = False

    def cleanup(self, env):
        pass

    def run(self, env, cmd, timeout, *, network=False):
        assert self.connected is network
        self.calls.append((cmd, timeout, network))
        if "HTTPConnection" in cmd:
            return 0, ""
        if network:
            if isinstance(self.install, Exception):
                raise self.install
            return self.install, KEY
        if "reproduce-probe" in cmd:
            return self.repro.pop(0), next(self.diagnostics) + "\n" + "x" * 4100 + " " + KEY
        if "-rfEp" in cmd:
            assert (self.work / "app.py").read_text() == "bad" and not (self.work / "agent.bin").exists()
            (self.work / "baseline-output").touch()
            return int(self.base_test.startswith("FAILED")), self.base_test + "\nbaseline summary"
        assert (self.work / "app.py").read_text() == "fixed"
        (self.work / "agent.bin").write_bytes(b"test side effect")
        return self.current_test, "FAILED " + NODE + " - AssertionError: " + KEY + "\n1 failed"


@pytest.fixture
def trial(tmp_path, monkeypatch):
    work = tmp_path / "work"
    work.mkdir()
    git(work, "init", "--template=")
    (work / "app.py").write_text("bad")
    (work / "test_app.py").write_text("import app")
    git(work, "add", ".")
    git(work, "commit", "-m", "fixture")
    base = git(work, "rev-parse", "HEAD")
    record = task(base, "d" * 40)
    (tmp_path / "workflows").mkdir()
    (tmp_path / "workflows/fixture.yml").touch()
    cfg = local_config()
    monkeypatch.setenv("FIXTURE_KEY", KEY)
    env = local.LocalEnvironment(cfg, credential_cleaner(cfg))
    backend = Backend(work, image=DEFAULT_IMAGE)
    monkeypatch.setattr(local, "DockerBackend", Mock(return_value=backend))
    adapter = Mock(wraps=get_adapter("python"))
    spec = dict(
        image=DEFAULT_IMAGE,
        setup=[dict(name="check", run="pip check", env={"CHECK": "a b"}, working_directory="pkg dir")],
        env={},
        blockers=[],
        notes=[],
        repro_command="reproduce-probe",
        repro_env={},
        repro_working_directory=None,
        pypi_wayback=None,
    )
    adapter.env_spec.return_value = spec
    monkeypatch.setattr(local, "locate_failure", lambda *_: {})

    def prepare(log=ARCHIVED):
        dossier = build_dossier(record, [("build", log)])
        env.prepare(record, work, tmp_path, adapter, dossier=dossier)

    yield env, backend, spec, work, base, prepare
    env.close()


@pytest.mark.parametrize("status", ["blocked", "setup_failed", "not_reproduced", "reproduced"])
def test_prepare_states_and_prompt(trial, status):
    env, backend, spec, work, base, prepare = trial
    if status == "blocked":
        spec["blockers"] = ["unsupported service"]
    if status == "setup_failed":
        backend.install = 124
    if status == "not_reproduced":
        backend.repro = [1, 0]
    prepare()
    assert not backend.connected and env.record["status"] == status
    assert KEY not in json.dumps(env.record) and KEY not in env.prompt()
    assert "without network" in env.prompt() and "real CI" in env.prompt()
    if status != "reproduced":
        assert env.gate(work, base, None)["status"] == "skipped"
    if status == "blocked":
        assert not backend.calls
    else:
        cmd, timeout, connected = backend.calls[0]
        assert "cd -- 'pkg dir'" in cmd and "'CHECK=a b'" in cmd and connected and timeout == 45
        assert len(env.record["reproduction"]) == (0 if status == "setup_failed" else 2)
        assert all(not online and seconds == 15 for _, seconds, online in backend.calls[1:])


@pytest.mark.parametrize(
    "log,diagnostics,codes,matches,status",
    [
        (RUFF_LOG, [WEBUI_F821] * 2, [1, 1], [True, True], "reproduced"),
        (RUFF_LOG, [WEBUI_F821.replace("F821", "F822")] * 2, [1, 1], [False, False], "not_reproduced"),
        (
            RUFF_LOG,
            [WEBUI_F821.replace("Undefined name", "Different message")] * 2,
            [1, 1],
            [False, False],
            "not_reproduced",
        ),
        (ARCHIVED, [LINT, LINT], [1, 1], [True, True], "reproduced"),
        (ARCHIVED, [OFFLINE_PIP, OFFLINE_PIP], [1, 1], [False, False], "not_reproduced"),
        (ARCHIVED, [LINT, OFFLINE_PIP], [1, 1], [True, False], "not_reproduced"),
        ("", [LINT, LINT], [1, 1], [False, False], "not_reproduced"),
        (ARCHIVED, [LINT, LINT], [1, 124], [True, True], "not_reproduced"),
    ],
)
def test_reproduction_matches_dossier_on_both_runs(trial, log, diagnostics, codes, matches, status):
    env, backend, _, work, base, prepare = trial
    backend.diagnostics, backend.repro = iter(diagnostics), codes.copy()
    prepare(log)
    runs = env.record["reproduction"]
    assert [r["exit_code"] for r in runs] == codes
    assert [r["signature_matched"] for r in runs] == matches
    assert all(diagnostic not in run["output"] for diagnostic, run in zip(diagnostics, runs))
    assert env.record["status"] == status
    if not all(matches):
        assert ("did not match" if log else "no error signature") in env.record["notes"][-1]
    if status == "not_reproduced":
        assert env.gate(work, base, None)["status"] == "skipped"


@pytest.mark.parametrize("install", [0, 1, RuntimeError("setup " + KEY)])
def test_proxy_lifecycle_and_rewrite(trial, monkeypatch, install):
    env, backend, spec, _, _, prepare = trial
    spec["pypi_wayback"] = url = "http://localhost:8629"
    spec["env"] = {"PIP_INDEX_URL": url + "/2024-01-01"}
    spec["setup"][0]["run"] += " " + url + "/old"
    backend.install = install
    ensure, remove = Mock(), Mock()
    monkeypatch.setattr(local, "ensure_image", ensure)
    monkeypatch.setattr(local, "remove_container", remove)
    control = Mock(
        side_effect=["task-instance", "proxy", '[{"Mounts":[],"Config":{"Env":[]}}]', "[]", "", "172.17.0.5"]
    )
    monkeypatch.setattr(local, "docker_control", control)
    prepare()
    ensure.assert_called_once_with(local.WAYBACK, 30)
    assert local.WAYBACK.endswith("@sha256:9f8e60cb4dcc03e5e27b37bacc809492e755ad39b95641aa9d90db3127cd36fd")
    args = control.call_args_list[1].args
    name = args[args.index("--name") + 1]
    assert args == (
        "create",
        "--pull=never",
        "--name",
        name,
        "--network",
        "bridge",
        "--label",
        "noema-ci=1",
        "--label",
        "noema-ci-instance=task-instance",
        "--memory",
        "512m",
        "--cpus",
        "1",
        "--pids-limit",
        "256",
        "--security-opt",
        "no-new-privileges",
        "--",
        local.WAYBACK,
    )
    assert backend.calls[1][0].count("http://172.17.0.5:8080/") == 2
    for variable in ("PIP_TRUSTED_HOST", "UV_INSECURE_HOST"):
        assert f"{variable}=172.17.0.5 " in backend.calls[1][0]
        assert all(variable not in cmd for cmd, _, online in backend.calls if not online)
    remove.assert_called_once_with(name, discard_anonymous=True)
    assert not backend.connected and env.record["used_proxy"] and KEY not in json.dumps(env.record)
    assert env.record["status"] == ("reproduced" if install == 0 else "setup_failed")


@pytest.mark.parametrize(
    "original,expected", [("PASSED " + NODE, "fail"), ("FAILED " + NODE, "pass"), ("SKIPPED example", "pass")]
)
def test_baseline_requires_positive_pass_and_restores_candidate(trial, original, expected):
    env, backend, _, work, base, prepare = trial
    prepare()
    (work / "app.py").write_text("fixed")
    (work / "agent.bin").write_bytes(b"\x00candidate\xff")
    files = ["test_app.py", "test_new.py"]
    (work / "test_new.py").touch()
    env.adapter.related_tests.side_effect = [files, list(reversed(files))]
    backend.current_test, backend.base_test, backend.repro = 1, original, [0, 0]
    for _ in range(2):
        result = env.gate(work, base, None)
        assert result["status"] == expected and KEY not in json.dumps(result)
        assert (work / "app.py").read_text() == "fixed"
        assert (work / "agent.bin").read_bytes() == b"\x00candidate\xff"
        assert not (work / "baseline-output").exists()
    assert sum("-rfEp" in cmd for cmd, _, _ in backend.calls) == 1


def test_restore_failure_stops_gate_and_preserves_original(trial, monkeypatch):
    env, backend, _, work, base, prepare = trial
    prepare()
    (work / "app.py").write_text("fixed")
    backend.repro = [1]
    rename = Path.rename

    def fail_restore(path, destination):
        if path.parent.name.startswith("candidate-") and destination == work / "app.py":
            raise OSError("restore " + KEY)
        return rename(path, destination)

    monkeypatch.setattr(Path, "rename", fail_restore)
    verdict = env.gate(work, base, None)
    assert verdict["status"] == "error" and "restore" in verdict["reason"] and KEY not in verdict["reason"]
    (held,) = work.parent.glob("candidate-*/app.py")
    assert held.read_text() == "fixed"


MISSING_PYTEST = (1, "/usr/local/bin/python: No module named pytest")


@pytest.mark.parametrize(
    "candidate,original,expected",
    [
        (MISSING_PYTEST, MISSING_PYTEST, "pass"),
        ((2, "ImportError: broken import\nERROR test_app.py - collection interrupted"), (0, "1 passed"), "fail"),
        ((124, "timeout"), (1, "FAILED " + NODE + " - AssertionError: old\n1 failed"), "fail"),
    ],
)
def test_incomplete_related_tests_compare_baseline(trial, candidate, original, expected):
    env, backend, _, work, base, prepare = trial
    prepare()
    (work / "app.py").write_text("fixed")
    observation = candidate[0], "x" * 4500 + "\n" + KEY + "\n" + candidate[1]
    backend.run = Mock(side_effect=[(0, ""), observation, original, (0, ""), (0, ""), observation, (0, "")])
    for _ in range(2):
        verdict = env.gate(work, base, None)
        assert verdict["status"] == expected and KEY not in json.dumps(verdict)
        assert len(verdict["reason"]) <= 4000 and f"candidate exit {candidate[0]}" in verdict["reason"]
        rows = verdict["test_results"]["results"]
        assert verdict["test_results"]["reproduction"] == dict(command="reproduce-probe", exit_code=0)
        assert verdict["test_results"]["files"] == ["test_app.py"]
        assert [r["exit_code"] for r in rows] == [candidate[0], original[0]]
        assert ("excluded" if expected == "pass" else "could not complete") in verdict["reason"]
        assert candidate[1].removeprefix("/usr/local/bin/python: ") in verdict["reason"]
        assert "/usr/local/bin/python" not in verdict["reason"]
    assert sum("-rfEp" in call.args[1] for call in backend.run.call_args_list) == 1


def test_unavailable_container_is_an_infrastructure_error(trial):
    env, backend, _, work, base, prepare = trial
    prepare()
    (work / "app.py").write_text("fixed")
    offline = (1, "Container stopped")
    backend.run = Mock(side_effect=[(0, ""), offline, offline, offline])
    verdict = env.gate(work, base, None)
    assert verdict["status"] == "error" and "Container stopped" in verdict["reason"]


def test_incomplete_new_test_has_no_baseline_run(trial):
    env, backend, _, work, base, prepare = trial
    prepare()
    (work / "test_new.py").write_text("import missing")
    backend.run = Mock(side_effect=[(0, ""), MISSING_PYTEST, (0, "")])
    verdict = env.gate(work, base, None)
    assert verdict["status"] == "pass" and verdict["test_results"]["results"][1]["exit_code"] is None


def test_dependency_change_and_failed_reproduction(trial):
    env, backend, _, work, base, prepare = trial
    prepare()
    path = work / "requirements-dev.txt"
    path.touch()
    calls = len(backend.calls)
    assert env.gate(work, base, None)["status"] == "skipped" and len(backend.calls) == calls
    path.unlink()
    backend.repro = [124]
    gate = env.gate(work, base, None)
    assert gate["status"] == "fail" and "124" in gate["reason"] and "xxx" in gate["reason"]
    assert KEY not in gate["reason"] and len(gate["reason"]) <= 4000


@real_docker
def test_live_local_setup_reproduction_and_gate(tmp_path):
    pytest.importorskip("yaml")
    work = tmp_path / "checkout"
    work.mkdir()
    make_probe_wheel(work)
    script = work / "check.py"
    script.write_text("import ci_probe\nassert ci_probe.value == 1\n")
    (work / "test_check.py").write_text("import check\n")
    git(work, "init", "--template=")
    git(work, "add", ".")
    git(work, "commit", "-m", "fixture")
    base = git(work, "rev-parse", "HEAD")
    record = replace(task(base, "a" * 40), job_name="build", step_name="Test", repo="noema-ci-fixture/" + uuid4().hex)
    archive = tmp_path / "workflows"
    archive.mkdir()
    (archive / "fixture.yml").write_text("""jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - run: python -m pip install --no-index --no-deps --user ./*.whl
      - name: Test
        run: python check.py
""")
    cfg = local_config()
    env = local.LocalEnvironment(cfg, credential_cleaner(cfg))
    volume = cache_volume(record.repo)
    try:
        ci_log = (
            'Traceback (most recent call last):\n  File "/ci/check.py", line 2, in <module>\n'
            "    assert ci_probe.value == 1\nAssertionError"
        )
        env.prepare(record, work, tmp_path, get_adapter("python"), dossier=build_dossier(record, [("build", ci_log)]))
        assert env.record["image"] == DEFAULT_IMAGE and env.record["status"] == "reproduced", env.record
        assert [r["exit_code"] for r in env.record["reproduction"]] == [1, 1]
        assert all(r["signature_matched"] for r in env.record["reproduction"])
        assert all("AssertionError" in r["output"] for r in env.record["reproduction"])
        assert env.backend.run(env.env, "ls /sys/class/net", 5, network=False) == (0, "lo\n")
        script.write_text("import ci_probe\nassert ci_probe.value == 42\n")
        verdict = env.gate(work, base, None)
        assert verdict["status"] == "pass" and verdict["test_results"]["status"] == "skipped"
        assert [r["output"] for r in verdict["test_results"]["results"]] == ["No module named pytest"] * 2
    finally:
        env.close()
        if docker_cli("volume", "inspect", volume).returncode == 0:
            docker_cli("volume", "rm", volume).check_returncode()
