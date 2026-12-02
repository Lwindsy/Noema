"""Prepare an offline repair container and verify candidates against the failed checkout."""

import json
import re
import shlex
import shutil
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from ipaddress import IPv4Address
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic, sleep
from urllib.parse import urlsplit
from uuid import uuid4

from ..diagnosis.logclean import clean_log
from ..fileio import artifact_path
from ..redact import clean_fields
from ..repair.repair_tools import ToolLimits
from ..repro.docker import (
    CONTAINER_LABEL,
    TIMEOUT_EXIT,
    DockerBackend,
    DockerError,
    container_slug,
    docker_control,
    ensure_image,
    remove_container,
)
from ..workflow.job_identity import locate_failure
from .worktree_diff import worktree_patch

WAYBACK = "ghcr.io/waleko/pypi-wayback@sha256:9f8e60cb4dcc03e5e27b37bacc809492e755ad39b95641aa9d90db3127cd36fd"
NO_DOSSIER_SIGNATURE = "The dossier contains no error signature to compare."


class ProxyCleanupError(DockerError):
    pass


def _diagnostic_keys(errors):
    """Compare the error code and normalized message across different tool labels."""
    return {key for error in errors if (key := (error.get("signature") or "").partition("::")[2])}


@contextmanager
def wayback(backend, env):
    ensure_image(WAYBACK, backend.pull_timeout)
    instance = docker_control("inspect", "--format", '{{index .Config.Labels "noema-ci-instance"}}', env.container_id)
    name = f"noema-ci-{container_slug(env.task_id)}-wayback-{uuid4().hex}"
    try:
        docker_control(
            "create",
            "--pull=never",
            "--name",
            name,
            "--network",
            "bridge",
            "--label",
            CONTAINER_LABEL,
            "--label",
            f"noema-ci-instance={instance}",
            "--memory",
            "512m",
            "--cpus",
            "1",
            "--pids-limit",
            "256",
            "--security-opt",
            "no-new-privileges",
            "--",
            WAYBACK,
        )
        # Reject daemon-created volumes and any environment injected by the Docker client.
        (info,) = json.loads(docker_control("inspect", name))
        defaults = json.loads(docker_control("image", "inspect", "--format", "{{json .Config.Env}}", WAYBACK))
        if info["Mounts"] or sorted(info["Config"]["Env"] or []) != sorted(defaults or []):
            raise DockerError("Unexpected proxy mounts or environment")
        docker_control("start", name)
        ip = IPv4Address(
            docker_control("inspect", "--format", '{{(index .NetworkSettings.Networks "bridge").IPAddress}}', name)
        )
        url = f"http://{ip}:8080"
        probe = shlex.join(
            [
                "python",
                "-I",
                "-c",
                f"import http.client; c=http.client.HTTPConnection('{ip}',8080,timeout=2); "
                "c.request('GET','/'); raise SystemExit(c.getresponse().status >= 500)",
            ]
        )
        deadline = monotonic() + 60
        while (remaining := deadline - monotonic()) > 0:
            if backend.run(env, probe, min(remaining, 4), network=True)[0] == 0:
                break
            sleep(min(0.5, max(0, deadline - monotonic())))
        else:
            raise DockerError("Package proxy did not respond within 60 seconds")
        yield url
    finally:
        try:
            remove_container(name, discard_anonymous=True)
        except Exception as exc:
            raise ProxyCleanupError("Package proxy cleanup failed") from exc


@contextmanager
def _view(work, source):
    """Keep the original candidate outside the bind mount while testing a disposable copy."""
    with TemporaryDirectory(dir=work.parent) as tmp:
        scratch = Path(tmp)
        view = scratch / "view"
        discard = scratch / "tested"
        shutil.copytree(source, view, symlinks=True)
        discard.mkdir()
        # A failed restore must not discard the only copy of the original files.
        held = Path(mkdtemp(prefix="candidate-", dir=work.parent))
        try:
            for entry in list(work.iterdir()):
                entry.rename(held / entry.name)
            try:
                for entry in list(view.iterdir()):
                    entry.rename(work / entry.name)
                yield
            finally:
                for entry in list(work.iterdir()):
                    entry.rename(discard / entry.name)
        finally:
            for entry in list(held.iterdir()):
                entry.rename(work / entry.name)
            held.rmdir()


class LocalEnvironment:
    def __init__(self, config, clean):
        self.inner = config["inner"]
        self.options = config["backend"]
        self.clean = clean
        self.backend = self.env = self.snapshot = None
        self.baselines = {}
        self.spec = {}
        status = "none" if self.options["kind"] == "none" else "not_started"
        self.record = dict(
            status=status, image=None, blockers=[], notes=[], setup=[], reproduction=[], used_proxy=False
        )

    def prepare(self, task, work, root, adapter, container_tag=None, *, dossier):
        self.adapter = adapter
        if self.options["kind"] == "none":
            return
        local = self.inner["kind"] == "local"
        if local:
            text = artifact_path(root, "workflows", task.id, ".yml").read_text(encoding="utf-8")
            self.spec = adapter.env_spec(locate_failure(task, text), work)
        options = {k: v for k, v in self.options.items() if k != "kind"}
        if local:
            options["image"] = self.spec["image"]
        self.record.update(
            image=self.clean(options["image"]),
            blockers=[self.clean(s)[:4000] for s in self.spec.get("blockers", [])],
            notes=[self.clean(s)[:4000] for s in self.spec.get("notes", [])],
        )
        self.backend = DockerBackend(work, **options)
        self.env = self.backend.prepare(replace(task, id=container_tag or task.id))
        try:
            if not local or self.record["blockers"]:
                self.record["status"] = "blocked" if local else "skipped"
                if not local:
                    self.record["reason"] = self.clean(self.inner["reason"])[:4000]
                return
            proxy = self.spec["pypi_wayback"]
            self.record["status"] = "setup_failed"
            try:
                with wayback(self.backend, self.env) if proxy else nullcontext(None) as url:
                    self.record["used_proxy"] = bool(url)
                    trusted_hosts = {}
                    if url:
                        host = urlsplit(url).hostname
                        trusted_hosts = {"PIP_TRUSTED_HOST": host, "UV_INSECURE_HOST": host}
                    for step in self.spec["setup"]:
                        cmd = self._command(step["run"], step["env"] | trusted_hosts, step["working_directory"])
                        if url:
                            cmd = re.sub(re.escape(proxy) + r"(?![\w.:-])", url, cmd)
                        observation = self._observe(cmd, network=True)
                        self.record["setup"].append(dict(name=self.clean(step["name"])[:4000], **observation))
                        if observation["exit_code"] != 0:
                            return
            except ProxyCleanupError:
                raise
            except Exception as exc:
                self.record["notes"].append(self.clean(str(exc))[:4000])
                return
        finally:
            self.backend.offline(self.env)
        self.snapshot = TemporaryDirectory(dir=work.parent)
        self.base_view = Path(self.snapshot.name) / "base"
        shutil.copytree(work, self.base_view, symlinks=True)
        self.repro = self._command(
            self.spec["repro_command"], self.spec["repro_env"], self.spec["repro_working_directory"]
        )
        signatures = _diagnostic_keys(dossier["errors"])
        runs = self.record["reproduction"]
        for _ in range(2):
            with _view(work, self.base_view):
                runs.append(self._observe(self.repro, network=False, signatures=signatures))
        reproduced = all(r["signature_matched"] and r["exit_code"] not in (None, 0, TIMEOUT_EXIT) for r in runs)
        self.record["status"] = "reproduced" if reproduced else "not_reproduced"
        if not signatures:
            self.record["notes"].append(NO_DOSSIER_SIGNATURE)
        elif not all(r["signature_matched"] for r in runs):
            self.record["notes"].append("At least one local run did not match a dossier error signature.")

    def _command(self, script, overrides, directory):
        variables = {**self.spec["env"], **overrides}
        command = shlex.join(["env", "--", *(f"{k}={v}" for k, v in variables.items()), "/bin/sh", "-ec", script])
        return f"cd -- {shlex.quote(directory)} && {command}" if directory else command

    def _observe(self, cmd, *, network, signatures=None):
        start = monotonic()
        timeout = self.inner["setup_timeout_seconds" if network else "command_timeout_seconds"]
        try:
            code, output = self.backend.run(self.env, cmd, timeout, network=network)
        except Exception as exc:
            code, output = None, str(exc)
        seconds = monotonic() - start
        output = self.clean(output)
        observation = dict(exit_code=code, seconds=seconds, output=output[-4000:])
        if signatures is not None:
            errors = self.adapter.extract_errors(clean_log(output)) if signatures and code is not None else []
            observation["signature_matched"] = not signatures.isdisjoint(_diagnostic_keys(errors))
        return observation

    def prompt(self):
        status = self.record["status"]
        if status == "none":
            return "There is no local execution environment. After submission, real CI determines the result."
        installed = status in ("reproduced", "not_reproduced")
        facts = [
            "Commands run in a container without network access.",
            "Workflow dependency setup completed." if installed else "Workflow dependencies were not fully installed.",
            "The failure was reproduced locally."
            if status == "reproduced"
            else "The failure was not reproduced locally.",
        ]
        if self.spec.get("repro_command"):
            facts.append("Reproduction command: " + self.clean(self.spec["repro_command"])[:4000])
        return " ".join([*facts, "After submission, real CI determines the result."])

    def tests(self, selection):
        return clean_fields(self._tests(selection), lambda s: self.clean(s)[:4000])

    def _tests(self, selection, *, baseline=False):
        cmd = self.adapter.run_tests(selection, report_passes=baseline)
        if cmd and self.spec.get("env"):
            cmd = self._command(cmd, {}, None)
        code, output = (
            (0, "")
            if cmd is None
            else self.backend.run(
                self.env, cmd, self.inner.get("command_timeout_seconds", ToolLimits().default_timeout), network=False
            )
        )
        result = self.adapter.parse_test_results(code, output, report_passes=baseline)
        result["exit_code"] = code
        if not result["passed"] and (code != 1 or not result["failed"]):
            result["status"] = "incomplete"
            tail = "\n".join(self.clean(output).rstrip().splitlines()[-4:])
            # Keep the diagnostic after an absolute executable path when the flow masks host paths.
            result["summary"] = re.sub(r"(?m)^/[^:\n]+: ", "", tail)[-1500:] or result["summary"]
        return result

    def gate(self, work, base, state):
        try:
            return clean_fields(self._gate(work, base), lambda s: self.clean(s)[:4000])
        except Exception as exc:
            return dict(status="error", reason=self.clean(f"Local verification failed: {exc}")[:4000])

    def _gate(self, work, base):
        status = self.record["status"]
        if status != "reproduced":
            reasons = {
                "blocked": ", ".join(self.record["blockers"]),
                "setup_failed": "Workflow setup failed.",
                "not_reproduced": "Failure not reproduced locally.",
            }
            return dict(status="skipped", reason=self.clean(reasons.get(status, self.inner.get("reason", "")))[:4000])
        _, changed = worktree_patch(work, base)
        if any(self.adapter.is_dependency_file(p) for p in changed):
            return dict(
                status="skipped", reason="Dependency declarations changed; the local environment is no longer reliable."
            )
        with _view(work, work):
            repro = self._observe(self.repro, network=False)
            if repro["exit_code"] is None:
                return dict(status="error", reason=repro["output"])
            if repro["exit_code"]:
                prefix = f"Reproduction exited {repro['exit_code']}: "
                return dict(status="fail", reason=prefix + repro["output"][-(4000 - len(prefix)) :])
            selection = tuple(sorted(self.adapter.related_tests(changed, work)))
            candidate = self._tests(selection)
        verification = dict(
            reproduction=dict(command=self.spec["repro_command"], exit_code=repro["exit_code"]), files=list(selection)
        )
        candidate.update(verification)
        if candidate["passed"]:
            return dict(status="pass", test_results=candidate)
        if selection not in self.baselines:
            with _view(work, self.base_view):
                present = [p for p in selection if (work / p).is_file()]
                if present:
                    self.baselines[selection] = self._tests(present, baseline=True)
                else:
                    self.baselines[selection] = dict(
                        status="incomplete", exit_code=None, summary="No selected baseline files."
                    )
        original = self.baselines[selection]
        unavailable = original.get("status") == "incomplete"
        if unavailable or candidate.get("status") == "incomplete":
            # Docker exec can also return a nonzero exit code when the container is unavailable.
            probe = self._observe(":", network=False)
            if probe["exit_code"] != 0:
                return dict(
                    status="error", reason=f"Container check failed (exit {probe['exit_code']}).\n{probe['output']}"
                )
            detail = (
                "Related tests were unavailable on the local baseline and excluded. The reproduction command passed."
                if unavailable
                else "The candidate could not complete related tests that ran on the baseline."
            )
            runs = [
                dict(name=name, exit_code=r["exit_code"], output=self.clean(r["summary"])[-1500:])
                for name, r in (("candidate", candidate), ("baseline", original))
            ]
            diagnostics = "\n".join(f"{r['name']} exit {r['exit_code']}: {r['output']}" for r in runs)
            return dict(
                status="pass" if unavailable else "fail",
                reason=f"{detail}\n{diagnostics}",
                test_results=dict(
                    status="skipped" if unavailable else "incomplete", detail=detail, results=runs, **verification
                ),
            )
        failed = set(candidate["failed"])
        candidate["already_failed"] = sorted(failed.intersection(original["failed"]))
        regressions = sorted(failed.intersection(original["passed_ids"]).difference(candidate["already_failed"]))
        candidate["unconfirmed"] = sorted(failed.difference(regressions, candidate["already_failed"]))
        reason = "New test failures: " + ", ".join(regressions) if regressions else "No baseline pass regressed."
        if candidate["already_failed"]:
            reason += " Already failed before repair: " + ", ".join(candidate["already_failed"])
        if candidate["unconfirmed"]:
            reason += " Not observed passing before repair: " + ", ".join(candidate["unconfirmed"])
        return dict(status="fail" if regressions else "pass", reason=reason, test_results=candidate)

    def close(self):
        try:
            if self.env is not None:
                self.backend.cleanup(self.env)
        finally:
            if self.snapshot is not None:
                self.snapshot.cleanup()
