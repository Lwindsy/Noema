"""Docker CLI reproduction backend for Linux containers."""

import csv
import hashlib
import io
import json
import math
import os
import re
import subprocess
from collections.abc import Mapping
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

from ..bench.task import Task
from .base import Env, ReproBackend

DEFAULT_IMAGE = "python:3.12-slim"
CONTAINER_LABEL = "noema-ci=1"
WORKDIR = "/workspace"
CACHE_DIR = "/noema-pip-cache"
CONTROL_TIMEOUT = 120
DEFAULT_PULL_TIMEOUT = 900
TIMEOUT_EXIT = 124
TRUNCATED = "\n[output truncated]\n"
_CLIENT_VARS = {
    "PATH",
    "HOME",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "XDG_RUNTIME_DIR",
    "DOCKER_HOST",
    "DOCKER_CONTEXT",
    "DOCKER_CONFIG",
    "DOCKER_CERT_PATH",
    "DOCKER_TLS_VERIFY",
}
_SECRET_NAME = re.compile(
    r"TOKEN|KEY|SECRET|PASSWORD|PASSWD|CREDENTIAL|(?:^|_)PAT(?:_|$)|"
    r"^(?:GITHUB_|ANTHROPIC_|OPENAI_)|^(?:API|DOCKER_AUTH_CONFIG)$",
    re.I,
)


class DockerError(RuntimeError):
    """The Docker client or daemon could not complete a backend operation."""


class ImagePullError(DockerError):
    """Environment preparation failed while downloading a missing image."""


class _ControlTimeout(DockerError):
    pass


def _client_env() -> dict[str, str]:
    return {k: os.environ[k] for k in os.environ if k.upper() in _CLIENT_VARS}


def docker_control(*args: str, timeout: float = CONTROL_TIMEOUT, missing: tuple[str, ...] = ()) -> str:
    try:
        result = subprocess.run(
            ["docker", *args], stdin=subprocess.DEVNULL, capture_output=True, env=_client_env(), timeout=timeout
        )
    except OSError as exc:
        raise DockerError("Docker CLI unavailable; check that docker is installed and executable") from exc
    except subprocess.TimeoutExpired as exc:
        raise _ControlTimeout(f"Docker {args[0]} timed out after {timeout:g}s") from exc
    if result.returncode:
        stderr = result.stderr.decode("utf-8", "replace").strip()
        if any(message in stderr.lower() for message in missing):
            return ""
        raise DockerError(f"Docker {args[0]} failed ({result.returncode}); check daemon availability: {stderr}")
    return result.stdout.decode("utf-8", "replace").strip()


def remove_container(container_id: str, *, discard_anonymous: bool = False) -> None:
    flags = ("--volumes",) if discard_anonymous else ()
    docker_control("rm", "--force", *flags, "--", container_id, missing=("no such container",))


def ensure_image(image: str, pull_timeout: float) -> None:
    if docker_control(
        "image", "inspect", "--format", "{{.Id}}", "--", image, missing=("no such image:", "no such object:")
    ):
        return
    try:
        docker_control("pull", "--", image, timeout=pull_timeout)
    except DockerError as exc:
        raise ImagePullError(f"Could not pull Docker image {image}: {exc}") from exc


def _remove_labeled(*filters: str) -> None:
    options = [arg for label in filters for arg in ("--filter", f"label={label}")]
    ids = docker_control("ps", "--all", "--quiet", "--no-trunc", *options)
    for container_id in ids.splitlines():
        remove_container(container_id)


def cleanup_labeled() -> None:
    """Remove abandoned Noema containers, including running ones. Invoke between batches of tasks."""
    _remove_labeled(CONTAINER_LABEL)


def container_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9_.-]+", "-", text.lower()).strip("._-")[:48] or "task"


def cache_volume(repo: str) -> str:
    digest = hashlib.sha256(repo.encode("utf-8")).hexdigest()[:20]
    return f"noema-ci-pip-{container_slug(repo)}-{digest}"


def _bind_mount(path: Path) -> str:
    spec = io.StringIO()
    csv.writer(spec, lineterminator="\n").writerow(["type=bind", f"source={path}", f"target={WORKDIR}"])
    return spec.getvalue().removesuffix("\n")


def _checkout_path(checkout: Path) -> Path:
    path = checkout.resolve(strict=True)
    home = Path.home().resolve()
    if not path.is_dir() or path == Path(path.anchor) or home.is_relative_to(path):
        raise ValueError("Expected a dedicated checkout directory")
    if Path(__file__).resolve().parents[3].is_relative_to(path):
        raise ValueError("Cannot mount the active Noema installation or a containing directory")
    if any(path.is_relative_to((home / name).resolve()) for name in (".ssh", ".docker")):
        raise ValueError("Cannot mount a host credential directory")
    endpoint = os.environ.get("DOCKER_HOST", "unix:///var/run/docker.sock" if os.name == "posix" else "")
    if endpoint.startswith("unix://") and Path(endpoint[7:]).resolve().is_relative_to(path):
        raise ValueError("Cannot mount a directory containing the host Docker endpoint")
    return path


def _host_user() -> str:
    return f"{os.getuid()}:{os.getgid()}" if os.name == "posix" else "0:0"


class DockerBackend(ReproBackend):
    """Use a dedicated checkout and one disposable container per prepare call.

    Image priority is constructor override, task.env.image, then DEFAULT_IMAGE. Network
    defaults to Docker's bridge. Setup mode can detach and reattach that network.
    Commands on one Env run sequentially. A timeout restarts the container, killing all its processes.
    POSIX commands use the host UID:GID. HOME=/tmp allows user installs; only the
    repository-specific pip cache mount needs a one-time ownership adjustment.
    Missing images are pulled separately with a configurable 900-second default timeout.
    The output limit counts raw payload bytes, excluding the truncation marker.
    """

    def __init__(
        self,
        checkout: Path,
        *,
        image: str | None = None,
        network: str = "bridge",
        environment: Mapping[str, str] | None = None,
        pids_limit: int = 256,
        memory: str = "2g",
        cpus: float = 2,
        max_output_bytes: int = 1024 * 1024,
        pull_timeout: float = DEFAULT_PULL_TIMEOUT,
    ):
        if network not in {"bridge", "none", "setup"}:
            raise ValueError("network must be bridge, none or setup")
        if pids_limit < 1 or cpus <= 0 or not math.isfinite(cpus) or max_output_bytes < 0:
            raise ValueError("Expected positive resource limits and a non-negative output limit")
        if not re.fullmatch(r"[1-9]\d*[bkmg]?", memory, re.I):
            raise ValueError("Expected a positive Docker memory limit")
        if not math.isfinite(pull_timeout) or pull_timeout <= 0:
            raise ValueError("pull_timeout must be positive and finite")
        self.checkout = Path(checkout)
        self.image = image
        self.network = network
        self.pids_limit = pids_limit
        self.memory = memory
        self.cpus = cpus
        self.max_output_bytes = max_output_bytes
        self.pull_timeout = pull_timeout
        self._lock = Lock()
        self._connected = {}
        self._exec_env = []
        for name, value in (environment or {}).items():
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) or _SECRET_NAME.search(name):
                raise ValueError("Invalid or credential-like container environment variable")
            if not isinstance(value, str) or "\0" in value:
                raise ValueError("Expected a literal string environment value")
            self._exec_env.extend(["--env", f"{name}={value}"])

    def prepare(self, task: Task) -> Env:
        checkout = _checkout_path(self.checkout)
        image = self.image or (task.env or {}).get("image") or DEFAULT_IMAGE
        if not isinstance(image, str) or image.startswith("-") or "://" in image or any(c.isspace() for c in image):
            raise ValueError("Invalid container image")
        ensure_image(image, self.pull_timeout)
        user = _host_user()
        instance = uuid4().hex
        name = f"noema-ci-{container_slug(task.id)}-{instance}"
        # Explicit empty values suppress proxy credentials injected by Docker CLI config.
        proxy_flags = []
        for proxy in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "FTP_PROXY", "NO_PROXY"):
            for key in (proxy, proxy.lower()):
                proxy_flags.extend(["--env", f"{key}="])
        instance_label = f"noema-ci-instance={instance}"
        create = (
            "create",
            "--pull=never",
            "--name",
            name,
            "--label",
            CONTAINER_LABEL,
            "--label",
            instance_label,
            "--user",
            user,
            "--network",
            "bridge" if self.network == "setup" else self.network,
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            str(self.pids_limit),
            "--memory",
            self.memory,
            "--cpus",
            str(self.cpus),
            "--mount",
            _bind_mount(checkout),
            "--mount",
            f"type=volume,source={cache_volume(task.repo)},target={CACHE_DIR},volume-nocopy",
            "--workdir",
            WORKDIR,
            "--env",
            "HOME=/tmp",
            "--env",
            "USER=noema",
            "--env",
            "LOGNAME=noema",
            "--env",
            f"PIP_CACHE_DIR={CACHE_DIR}",
            "--env",
            "PYTHONUNBUFFERED=1",
            *proxy_flags,
            "--entrypoint",
            "/bin/sh",
            "--",
            image,
            "-c",
            "exec tail -f /dev/null",
        )
        try:
            container_id = docker_control(*create)
        except _ControlTimeout:
            _remove_labeled(CONTAINER_LABEL, instance_label)
            raise
        env = Env(task.id, container_id, checkout, image)
        try:
            mounts = json.loads(docker_control("inspect", "--format", "{{json .Mounts}}", container_id))
            if sorted((m["Type"], m["Destination"]) for m in mounts) != [("bind", WORKDIR), ("volume", CACHE_DIR)]:
                raise DockerError("Image declares extra mounts outside the checkout and dependency cache")
            docker_control("start", container_id)
            if user != "0:0":
                docker_control("exec", "--user", "0:0", "--workdir", "/", container_id, "/bin/chown", user, CACHE_DIR)
        except BaseException:
            # Docker may have created anonymous volumes declared by a rejected image.
            # rm --volumes removes only anonymous volumes, leaving the named cache intact.
            remove_container(container_id, discard_anonymous=True)
            raise
        if self.network == "setup":
            with self._lock:
                self._connected[container_id] = True
        return env

    def _network_state(self, env):
        if self.network != "setup":
            return self.network == "bridge"
        cid = env.container_id
        if cid not in self._connected:
            raise DockerError("Setup container unavailable or network transition incomplete")
        if self._connected[cid] is None:
            networks = json.loads(docker_control("inspect", "--format", "{{json .NetworkSettings.Networks}}", cid))
            if set(networks) - {"bridge", "none"}:
                raise DockerError("Unexpected container network")
            self._connected[cid] = "bridge" in networks
        return self._connected[cid]

    def _set_network(self, env, connected):
        with self._lock:
            if self.network != "setup":
                raise DockerError("Network switching requires setup mode")
            if self._network_state(env) != connected:
                cid = env.container_id
                # If the switch is interrupted, allow cleanup but no further commands.
                del self._connected[cid]
                docker_control("network", "connect" if connected else "disconnect", "bridge", cid)
                self._connected[cid] = connected

    def online(self, env):
        self._set_network(env, True)

    def offline(self, env):
        self._set_network(env, False)

    def run(
        self, env: Env, cmd: str, timeout: float, *, root: bool = False, network: bool | None = None
    ) -> tuple[int, str]:
        """Commands default to offline except in legacy bridge mode. Use root=True for trusted setup."""
        if timeout <= 0 or not math.isfinite(timeout):
            raise ValueError("timeout must be positive and finite")
        with self._lock:
            requested = self.network == "bridge" if network is None else network
            if requested is not self._network_state(env):
                raise DockerError("Command network declaration does not match container state")
            return self._exec(env, cmd, timeout, root)

    def _exec(self, env: Env, cmd: str, timeout: float, root: bool) -> tuple[int, str]:
        owner = _host_user() if root else "0:0"
        options = list(self._exec_env)
        if root:
            options.extend(
                (
                    "--user",
                    "0:0",
                    "--env",
                    "HOME=/root",
                    "--env",
                    "USER=root",
                    "--env",
                    "LOGNAME=root",
                    "--env",
                    "PIP_CACHE_DIR=/root/.cache/pip",
                )
            )
        else:
            cmd = 'export PATH="$HOME/.local/bin:$PATH"\n' + cmd
        command = ["docker", "exec", "--workdir", WORKDIR, *options, "--", env.container_id, "/bin/sh", "-c", cmd]
        try:
            proc = subprocess.Popen(
                command, env=_client_env(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
            )
        except OSError as exc:
            raise DockerError("Docker CLI unavailable when executing the command") from exc
        output = bytearray()
        read_errors = []
        limit = self.max_output_bytes

        def drain():
            try:
                with proc.stdout as stream:
                    for block in iter(lambda: stream.read(65536), b""):
                        if len(output) <= limit:
                            output.extend(block[: limit + 1 - len(output)])
            except OSError as exc:
                read_errors.append(exc)

        reader = Thread(target=drain, daemon=True)
        reader.start()

        def stop_execution():
            proc.kill()
            proc.wait(timeout=CONTROL_TIMEOUT)
            if self.network == "setup":
                self._connected[env.container_id] = None
            docker_control("restart", "--time", "0", env.container_id)

        try:
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                stop_execution()
                code = TIMEOUT_EXIT
            except BaseException:
                if owner != "0:0":
                    stop_execution()
                raise
            finally:
                if owner != "0:0":
                    # Change link ownership without following targets outside the checkout.
                    docker_control(
                        "exec", "--user", "0:0", "--workdir", "/", env.container_id, "/bin/chown", "-hR", owner, WORKDIR
                    )
        except BaseException:
            try:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=CONTROL_TIMEOUT)
            finally:
                remove_container(env.container_id)
            raise
        finally:
            reader.join(timeout=CONTROL_TIMEOUT)
        if reader.is_alive():
            raise DockerError("Docker exec output stream did not close")
        if read_errors:
            raise DockerError("Could not read Docker exec output") from read_errors[0]
        text = output[:limit].decode("utf-8", "replace")
        return code, text + TRUNCATED if len(output) > limit else text

    def cleanup(self, env: Env) -> None:
        with self._lock:
            remove_container(env.container_id)
            self._connected.pop(env.container_id, None)
