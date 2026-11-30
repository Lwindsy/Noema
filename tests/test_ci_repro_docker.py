import csv
from dataclasses import replace
import io
import json
import os
import subprocess
import time
from unittest.mock import Mock
from uuid import uuid4
import zipfile

import pytest

from agents.ci.repro import DockerBackend, DockerError, cleanup_labeled
from agents.ci.repro import docker
from agents.ci.task import Task


CID = "a" * 64
MOUNTS = json.dumps([{"Type": "bind", "Destination": docker.WORKDIR},
                     {"Type": "volume", "Destination": docker.CACHE_DIR}]).encode()


@pytest.fixture
def task():
    return Task(id="ci-sample-12345678", source="crb", split="dev", language="python", repo="fork/demo",
                failed_sha="a" * 40, failed_at="2025-01-01T00:00:00Z", workflow_path="ci.yml",
                job_name=None, step_name=None, repro_command=None, env=None,
                log_snapshot="logs/ci-sample-12345678.txt", reference_fix_sha="b" * 40)


@pytest.fixture
def control(monkeypatch):
    def reply(cmd, **kwargs):
        output = {"create": CID.encode(), "inspect": MOUNTS}.get(cmd[1], b"")
        return subprocess.CompletedProcess(cmd, 0, output, b"")
    command = Mock(side_effect=reply)
    monkeypatch.setattr(docker.subprocess, "run", command)
    return command


def options(cmd, flag):
    return [cmd[i + 1] for i, v in enumerate(cmd) if v == flag]


def exec_mock(monkeypatch, output, status):
    proc = Mock(stdout=io.BytesIO(output))
    proc.wait.return_value = status
    popen = Mock(return_value=proc)
    monkeypatch.setattr(docker.subprocess, "Popen", popen)
    return popen, proc


def test_isolated_prepare_and_explicit_environment(task, tmp_path, control, monkeypatch):
    checkout = tmp_path / "src+\u6d4b\u8bd5, checkout"
    checkout.mkdir()
    secrets = {key: f"dummy-{i}-not-for-docker" for i, key in enumerate(
        ("GITHUB_TOKEN", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "APIKEY"))}
    for key, value in secrets.items():
        monkeypatch.setenv(key, value)
    backend = DockerBackend(checkout, image="test-image:1", network="none", environment={"BUILD_MODE": "ci"},
                            pids_limit=31, memory="350m", cpus=.75)
    env = backend.prepare(replace(task, env={"image": "ignored-image"}))
    assert (env.task_id, env.container_id, env.checkout, env.image) == (task.id, CID, checkout.resolve(), "test-image:1")
    create = control.call_args_list[0].args[0]
    mounts = [dict(field.split("=", 1) for field in next(csv.reader([m])) if "=" in field) for m in options(create, "--mount")]
    assert mounts == [dict(type="bind", source=str(checkout.resolve()), target="/workspace"),
                      dict(type="volume", source=docker.cache_volume(task.repo), target=docker.CACHE_DIR)]
    assert "--privileged" not in create and "--env-file" not in create and "-v" not in create
    assert options(create, "--security-opt") == ["no-new-privileges"]
    assert options(create, "--pids-limit") == ["31"] and options(create, "--memory") == ["350m"]
    assert options(create, "--cpus") == ["0.75"] and options(create, "--network") == ["none"]
    assert options(create, "--workdir") == ["/workspace"] and docker.CONTAINER_LABEL in options(create, "--label")
    assert task.id in options(create, "--name")[0]
    assert all("=" in item for item in options(create, "--env"))
    popen, _ = exec_mock(monkeypatch, b"ok", 0)
    assert backend.run(env, "echo test", 9) == (0, "ok")
    exec_cmd = popen.call_args.args[0]
    assert options(exec_cmd, "--env") == ["BUILD_MODE=ci"] and exec_cmd[-1].endswith("echo test")
    assert options(exec_cmd, "--workdir") == ["/workspace"]
    for call in [*control.call_args_list, popen.call_args]:
        argv, client_env = call.args[0], call.kwargs["env"]
        for name, value in secrets.items():
            assert name not in client_env and value not in client_env.values()
            assert all(name not in arg and value not in arg for arg in argv)


@pytest.mark.parametrize("forbidden", ["GitHub_USER", "ANTHROPIC_BASE", "OpenAI_model", "myToKen",
                                       "secret_folder", "ACCESS_KEY", "db_password", "APIKEY", "API", "PAT"])
def test_reject_credential_like_names(tmp_path, forbidden):
    with pytest.raises(ValueError, match="credential") as error:
        DockerBackend(tmp_path, environment={forbidden: "private-test-value"})
    assert "private-test-value" not in str(error.value)


def test_image_selection_cache_isolation_and_names(task, tmp_path, control):
    backend = DockerBackend(tmp_path)
    assert backend.prepare(task).image == docker.DEFAULT_IMAGE
    assert backend.prepare(replace(task, env={"image": "python:other"})).image == "python:other"
    creates = [c.args[0] for c in control.call_args_list if c.args[0][1] == "create"]
    assert options(creates[0], "--name") != options(creates[1], "--name")
    assert options(creates[0], "--mount") == options(creates[1], "--mount")
    assert options(creates[0], "--network") == ["bridge"]
    assert len({docker.cache_volume(r) for r in ("first/demo", "second/demo", "first-demo")}) == 3


def test_posix_cache_initialization(task, tmp_path, control, monkeypatch):
    monkeypatch.setattr(docker, "_host_user", lambda: "1234:4321")
    DockerBackend(tmp_path).prepare(task)
    cmds = [c.args[0] for c in control.call_args_list]
    assert options(cmds[0], "--user") == ["1234:4321"]
    assert ["docker", "exec", "--user", "0:0", "--workdir", "/", CID, "/bin/chown", "1234:4321", docker.CACHE_DIR] in cmds


def test_reject_secret_checkout(task, tmp_path, control):
    (tmp_path / ".env").touch()
    with pytest.raises(ValueError, match="credentials"):
        DockerBackend(tmp_path).prepare(task)
    control.assert_not_called()


def test_stream_output_exit_decode_and_cap(task, tmp_path, control, monkeypatch):
    backend = DockerBackend(tmp_path, max_output_bytes=5)
    env = backend.prepare(task)
    popen, proc = exec_mock(monkeypatch, b"abc\xffz" + b"A" * 100000, 17)
    assert backend.run(env, "probe", 3) == (17, "abc\ufffdz" + docker.TRUNCATED)
    assert popen.call_args.kwargs["stderr"] is subprocess.STDOUT
    proc.wait.assert_called_once_with(timeout=3)
    exec_mock(monkeypatch, b"12345", 1)
    assert backend.run(env, "probe", 3) == (1, "12345")


def test_timeout_restarts_container_and_keeps_partial_output(task, tmp_path, control, monkeypatch):
    backend = DockerBackend(tmp_path)
    env = backend.prepare(task)
    _, proc = exec_mock(monkeypatch, b"started\n", 0)
    proc.wait.side_effect = [subprocess.TimeoutExpired("docker exec", 2), -1]
    assert backend.run(env, "sleep 60", 2) == (124, "started\n")
    proc.kill.assert_called_once()
    assert control.call_args.args[0] == ["docker", "restart", "--time", "0", CID]


def test_session_cleanup_and_missing_container(task, tmp_path, control):
    backend = DockerBackend(tmp_path)
    with pytest.raises(LookupError):
        with backend.session(task) as env:
            raise LookupError("failed task")
    assert control.call_args.args[0] == ["docker", "rm", "--force", "--", CID]
    control.side_effect = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, b"", b"No such container: test")
    backend.cleanup(env)
    assert tmp_path.is_dir()
    control.side_effect = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, b"", b"daemon unavailable")
    with pytest.raises(DockerError, match="daemon unavailable"):
        backend.cleanup(env)


def test_stale_cleanup_only_removes_filtered_ids(control):
    control.side_effect = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, b"id1\nid2\n" if cmd[1] == "ps" else b"", b"")
    cleanup_labeled()
    cmds = [c.args[0] for c in control.call_args_list]
    assert options(cmds[0], "--filter") == ["label=noema-ci=1"]
    assert cmds[1:] == [["docker", "rm", "--force", "--", cid] for cid in ("id1", "id2")]


def test_prepare_failure_removes_created_container(task, tmp_path, control):
    control.side_effect = [
        subprocess.CompletedProcess([], 0, CID.encode(), b""), subprocess.CompletedProcess([], 0, MOUNTS, b""),
        subprocess.CompletedProcess([], 1, b"", b"start failed"), subprocess.CompletedProcess([], 0, b"", b""),
    ]
    with pytest.raises(DockerError, match="start failed"):
        DockerBackend(tmp_path).prepare(task)
    assert control.call_args.args[0] == ["docker", "rm", "--force", "--volumes", "--", CID]


def test_image_declared_mount_is_rejected_before_start(task, tmp_path, control):
    mounts = json.loads(MOUNTS) + [{"Type": "volume", "Destination": "/unexpected"}]
    control.side_effect = [
        subprocess.CompletedProcess([], 0, CID.encode(), b""),
        subprocess.CompletedProcess([], 0, json.dumps(mounts).encode(), b""),
        subprocess.CompletedProcess([], 0, b"", b""),
    ]
    with pytest.raises(DockerError, match="extra mounts"):
        DockerBackend(tmp_path).prepare(task)
    assert [c.args[0][1] for c in control.call_args_list] == ["create", "inspect", "rm"]


def test_create_timeout_only_reconciles_its_unique_label(task, tmp_path, control):
    control.side_effect = [
        subprocess.TimeoutExpired("docker create", 120),
        subprocess.CompletedProcess([], 0, CID.encode(), b""), subprocess.CompletedProcess([], 0, b"", b""),
    ]
    with pytest.raises(DockerError, match="timed out"):
        DockerBackend(tmp_path).prepare(task)
    create, query, remove = [c.args[0] for c in control.call_args_list]
    labels = options(create, "--label")
    assert len(labels) == 2 and options(query, "--filter") == [f"label={label}" for label in labels]
    assert remove == ["docker", "rm", "--force", "--", CID]


@pytest.mark.parametrize("missing_binary", [True, False])
def test_unavailable_docker(task, tmp_path, control, missing_binary):
    control.side_effect = (FileNotFoundError("docker") if missing_binary else
                           lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, b"", b"Cannot connect to daemon"))
    with pytest.raises(DockerError, match="Docker CLI unavailable|Cannot connect to daemon"):
        DockerBackend(tmp_path).prepare(task)


real_docker = pytest.mark.skipif(os.getenv("NOEMA_CI_DOCKER_TESTS") != "1", reason="Set NOEMA_CI_DOCKER_TESTS=1")


def docker_cli(*args):
    return subprocess.run(["docker", *args], env=docker._client_env(), capture_output=True, timeout=30)


@pytest.fixture
def live(task, tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "fake-integration-secret")
    task = replace(task, repo=f"noema-ci-fixture/{uuid4().hex}")
    checkout = tmp_path / "work+\u6d4b\u8bd5"
    checkout.mkdir()
    volume = docker.cache_volume(task.repo)
    assert docker_cli("volume", "inspect", volume).returncode != 0
    backend = DockerBackend(checkout, network="none")
    try:
        with backend.session(task) as env:
            yield backend, env
        removed = docker_cli("inspect", env.container_id)
        assert removed.returncode != 0 and b"no such" in removed.stderr.lower()
        assert docker_cli("volume", "inspect", volume).returncode == 0
    finally:
        if docker_cli("volume", "inspect", volume).returncode == 0:
            docker_cli("volume", "rm", volume).check_returncode()


@real_docker
def test_live_exec_secret_mount_and_timeout(live):
    backend, env = live
    code, output = backend.run(env, "env", 10)
    assert code == 0 and "GITHUB_TOKEN" not in output and "fake-integration-secret" not in output
    assert backend.run(env, "printf done > from-container; pwd", 10) == (0, "/workspace\n")
    assert (env.checkout / "from-container").read_bytes() == b"done"
    start = time.monotonic()
    code, output = backend.run(env, "echo started; sleep 60 & wait", 2)
    assert code == 124 and "started" in output and time.monotonic() - start < 10
    check = 'for f in /proc/[0-9]*/comm; do read -r p < "$f" || continue; [ "$p" = sleep ] && exit 1; done; exit 0'
    assert backend.run(env, check, 10)[0] == 0


@real_docker
@pytest.mark.skipif(os.name != "posix", reason="POSIX bind mount ownership")
def test_live_posix_ownership_and_offline_install(live):
    backend, env = live
    files = {"ci_probe.py": "value = 42\n",
             "ci_probe-1.0.dist-info/METADATA": "Metadata-Version: 2.1\nName: ci-probe\nVersion: 1.0\n",
             "ci_probe-1.0.dist-info/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n"}
    record = "ci_probe-1.0.dist-info/RECORD"
    files[record] = "".join(f"{name},,\n" for name in [*files, record])
    with zipfile.ZipFile(env.checkout / "ci_probe-1.0-py3-none-any.whl", "w") as wheel:
        for name, body in files.items():
            wheel.writestr(name, body)
    command = ('set -e; test -w "$HOME"; test -w "$PIP_CACHE_DIR"; mkdir created; echo one > created/item; '
               'python -m pip install --disable-pip-version-check --no-index --no-deps --target=installed ./*.whl; '
               'PYTHONPATH=installed python -c "import ci_probe; assert ci_probe.value == 42"')
    code, output = backend.run(env, command, 30)
    assert code == 0, output
    item = env.checkout / "created/item"
    assert item.stat().st_uid == (env.checkout / "installed/ci_probe.py").stat().st_uid == os.getuid()
    item.write_bytes(b"changed")
    item.unlink()
    item.parent.rmdir()
