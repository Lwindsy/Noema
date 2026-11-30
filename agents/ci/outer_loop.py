"""Publish a repair candidate from an isolated index and observe its GitHub checks."""

import base64
from collections import Counter
from datetime import datetime, timezone
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import time
from uuid import uuid4

from .github_api import ADMIN_ENV, DEFAULT_ORG, EVAL_ENV, GitHubAPI, component, repository, role_token
from .workspace import _git, _remove_readonly


_ON = re.compile(r"""^(?:on|'on'|"on")[ \t]*:(?=[ \t\r\n#]|$)""")
_USES = re.compile(
    r"""^\s*(?:-\s+)?(?:uses|'uses'|"uses")\s*:\s*(?:"([^"]+)"|'([^']+)'|([^#]+?))\s*(?:#.*)?$"""
)
_BLOCK = re.compile(r"""^(\s*)(?:-\s+)?[^#:\n]+:\s*[|>][0-9+-]*\s*(?:#.*)?$""")
_BAD = {"failure", "timed_out", "cancelled", "action_required", "startup_failure", "stale"}


def rewrite_trigger(text: str) -> str:
    """Replace only the top-level event mapping, preserving external comments and line endings."""
    bom = "\ufeff" if text.startswith("\ufeff") else ""
    lines = text[len(bom) :].splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines) if _ON.match(line)]
    if len(starts) != 1:
        raise ValueError("Expected exactly one top-level workflow on key")
    start = starts[0]
    end = start + 1
    for i in range(end, len(lines)):
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line[0].isspace() and not line.startswith(("- ", "]", "}")):
            break
        end = i + 1
    newline = re.search(r"(\r\n|\n|\r)$", lines[start])
    ending = newline[1] if newline else ""
    if end == len(lines) and not lines[-1].endswith(("\n", "\r")):
        ending = ""
    return bom + "".join(lines[:start]) + "on: push" + ending + "".join(lines[end:])


def _workflow_path(path: str) -> str:
    p = PurePosixPath(path)
    if (
        p.parent != PurePosixPath(".github/workflows")
        or str(p) != path
        or p.name in (".", "..")
        or "\\" in path
        or any(ord(c) < 32 for c in path)
    ):
        raise ValueError("Invalid local workflow path")
    return path


def _references(text):
    scalar_indent = None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        if scalar_indent is not None and indent > scalar_indent:
            continue
        scalar_indent = indent if _BLOCK.match(line) else None
        match = _USES.match(line)
        if match:
            value = next(v for v in match.groups() if v is not None)
            if value.startswith("./.github/workflows/"):
                yield _workflow_path(value[2:])


def _candidate(scratch, workspace, task, workflow_text, run_id):
    source = workspace / ".git"
    if not source.is_dir() or source.is_symlink():
        raise ValueError("Expected a standalone workspace")
    workflow = _workflow_path(task.workflow_path)
    rewritten = rewrite_trigger(workflow_text)
    _git(scratch, "init", "--template=", offline=True)
    private = scratch / ".git"
    # Borrow objects read-only. New objects, the index, refs and hooks all live in scratch.
    alternates = private / "objects/info/alternates"
    alternates.write_text(_quoted_git_path(source / "objects") + "\n", encoding="utf-8", newline="\n")
    for p in (source / "shallow", source / "index", *source.glob("sharedindex.*")):
        if p.is_file():
            shutil.copyfile(p, private / p.name)
    for key in ("core.filemode", "core.symlinks"):
        value = _git(workspace, "config", "--local", "--bool", "--get", key, ok=(0, 1), offline=True)
        if not value.returncode:
            _git(scratch, "config", key, value.stdout.strip(), offline=True)
    env = {"GIT_WORK_TREE": str(workspace), "GIT_DIR": str(private), "GIT_LITERAL_PATHSPECS": "1"}

    def git(*args, **kwargs):
        return _git(scratch, *args, extra_env=env, offline=True, **kwargs)

    if (private / "index").exists():
        # Retain tracked paths (including newly staged ones), but not stat-cache or
        # assume-unchanged flags that could hide the current bytes of a repaired file.
        entries = git("ls-files", "--stage", "-z", binary=True).stdout
        git("read-tree", "--empty")
        if entries:
            git("update-index", "-z", "--index-info", binary=True, input_data=entries)
    else:
        git("read-tree", task.failed_sha)
    git("add", "-A")
    staged = git("ls-files", "-z", "--", ".github/workflows/", binary=True).stdout
    if staged:
        git("update-index", "--force-remove", "-z", "--stdin", binary=True, input_data=staged)
    oid = (
        git("hash-object", "-w", "--stdin", binary=True, input_data=rewritten.encode("utf-8"))
        .stdout.strip()
        .decode()
    )
    git("update-index", "--add", "--replace", "--cacheinfo", "100644", oid, workflow)
    kept, todo = {workflow}, list(_references(rewritten))
    while todo:
        path = todo.pop()
        if path in kept:
            continue
        kept.add(path)
        # Reusable workflows are control-plane inputs too; keep their failed-commit versions.
        entry = git("ls-tree", "-z", task.failed_sha, "--", path, binary=True).stdout
        if not entry.startswith((b"100644 blob ", b"100755 blob ")):
            raise ValueError(f"Missing reusable workflow at failed commit: {path}")
        mode, _, oid = entry.partition(b"\t")[0].decode().split()
        content = git("cat-file", "blob", oid, binary=True).stdout.decode("utf-8")
        git("update-index", "--add", "--cacheinfo", mode, oid, path)
        todo.extend(_references(content))
    tree = git("write-tree").stdout.strip()
    identity = ("-c", "user.name=Noema CI Eval", "-c", "user.email=noema-ci-eval@users.noreply.github.com")
    return git(
        *identity, "commit-tree", tree, "-p", task.failed_sha, "-m", f"Evaluate {task.id} ({run_id})"
    ).stdout.strip()


def _quoted_git_path(path: Path) -> str:
    """Quote an absolute alternate object directory using Git's C-style syntax."""
    value = (
        path.as_posix().replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    )
    return '"' + value + '"'


def _remote_url(target):
    return f"https://github.com/{target}.git"


def _push(scratch, target, sha, branch, token):
    # The advertised old OID is also checked by receive-pack at ref update time.
    hook = scratch / ".git/hooks/pre-push"
    hook.parent.mkdir(exist_ok=True)
    hook.write_bytes(
        b"#!/bin/sh\nwhile read -r local_ref local_oid remote_ref old_oid; do\n"
        b'  case "$old_oid" in *[!0]*) echo "noema: branch exists" >&2; exit 1;; esac\n'
        b"done\n"
    )
    hook.chmod(0o755)
    if not os.access(hook, os.X_OK):
        raise ValueError("Cannot enforce new-branch-only pushes on this filesystem")
    auth = base64.b64encode(f"x-access-token:{token}".encode()).decode("ascii")
    env = {
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": f"http.https://github.com/{target}.git.extraHeader",
        "GIT_CONFIG_VALUE_0": "Authorization: Basic " + auth,
        "GIT_CONFIG_KEY_1": "http.followRedirects",
        "GIT_CONFIG_VALUE_1": "false",
    }
    result = _git(
        scratch,
        "push",
        "--porcelain",
        "--no-follow-tags",
        "--recurse-submodules=no",
        "--",
        _remote_url(target),
        f"{sha}:refs/heads/{branch}",
        extra_env=env,
        ok=None,
        timeout=1800,
    )
    if result.returncode == 0 and any(line.startswith("*\t") for line in result.stdout.splitlines()):
        return None
    output = (result.stderr + result.stdout).lower()
    if "shallow" in output:
        return "shallow_history"
    if any(
        hint in output
        for hint in (
            "noema: branch exists",
            "[up to date]",
            "non-fast-forward",
            "reference already exists",
            "(fetch first)",
        )
    ):
        return "branch_exists"
    if "authentication failed" in output or "permission denied" in output or "returned error: 403" in output:
        return "authorization"
    return "remote_rejected"


def check_verdict(checks, elapsed, *, first_wait=300, timeout=3600, early_failure=True):
    """Return None while polling should continue."""
    bad = any(c.get("conclusion") in _BAD for c in checks)
    complete = bool(checks) and all(c["status"] == "completed" for c in checks)
    if bad and (early_failure or complete):
        return "failed"
    if complete:
        return "passed" if any(c.get("conclusion") == "success" for c in checks) else "no_signal"
    if not checks and elapsed >= min(first_wait, timeout):
        return "no_signal"
    return "timeout" if elapsed >= timeout else None


def _checks(api, target, sha, deadline):
    rows = []
    page = 1
    while True:
        data = api.request(
            "GET", f"/repos/{target}/commits/{sha}/check-runs?per_page=100&page={page}", deadline=deadline
        )
        batch = data["check_runs"]
        rows.extend(batch)
        total = data.get("total_count")
        if not batch or (len(rows) >= total if total is not None else len(batch) < 100):
            return rows
        page += 1


def _stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat().replace("+00:00", "Z")


def run_outer_loop(
    task,
    workspace,
    workflow_text,
    eval_repo,
    run_id,
    *,
    org=DEFAULT_ORG,
    token=None,
    token_env=EVAL_ENV,
    api=None,
    interval=30,
    timeout=3600,
    first_wait=300,
    early_failure=True,
    clock=time.time,
    sleep=time.sleep,
):
    """Push a new candidate and observe its checks using only the evaluation credential.

    Supply a unique run_id per attempt. If token is omitted it is read from token_env.
    Polling intervals and deadlines are in seconds; clock returns Unix time.
    """
    if repository(eval_repo).split("/")[0].casefold() != component(org).casefold():
        raise ValueError("Target is outside the evaluation organisation")
    branch = f"noema-eval/{component(task.id)}/{component(run_id)}"
    if (
        not all(map(math.isfinite, (interval, timeout, first_wait)))
        or interval <= 0
        or timeout <= 0
        or first_wait < 0
    ):
        raise ValueError("Invalid polling limits")
    token = role_token(token_env, forbidden=ADMIN_ENV) if token is None else token
    if not token:
        raise ValueError("Evaluation token required")
    if any(token in value for value in (branch, eval_repo)):
        raise ValueError("Credential in public evaluation metadata")
    if api is None:
        api = GitHubAPI(token, clock=clock, sleep=sleep)
    workspace = Path(workspace).resolve()
    scratch = workspace.parent / f".noema-eval-{uuid4().hex}"
    scratch.mkdir()
    try:
        _git(scratch, "check-ref-format", "refs/heads/" + branch, offline=True)
        sha = _candidate(scratch, workspace, task, workflow_text, run_id)
        start = clock()
        reason = _push(scratch, eval_repo, sha, branch, token)
    finally:
        if os.name == "nt":
            shutil.rmtree(scratch, onerror=_remove_readonly)
        else:
            shutil.rmtree(scratch)
    first = url = None
    polls, checks = 0, []
    verdict = "push_rejected" if reason else None
    poll_start = clock()
    while verdict is None:
        elapsed = clock() - poll_start
        if polls and elapsed >= timeout:
            verdict = check_verdict(
                checks, elapsed, first_wait=first_wait, timeout=timeout, early_failure=early_failure
            )
            if verdict:
                break
        polls += 1
        try:
            observed = _checks(api, eval_repo, sha, poll_start + timeout)
            if observed or first is None:
                checks = observed
        except TimeoutError:
            verdict = "timeout"
            break
        if checks and first is None:
            first = _stamp(clock())
        for check in checks:
            match = re.match(
                rf"^(https://github\.com/{re.escape(eval_repo)}/actions/runs/\d+)(?:/|$)",
                check.get("details_url") or "",
                re.I,
            )
            if match:
                url = match[1]
                break
        elapsed = clock() - poll_start
        verdict = check_verdict(
            checks, elapsed, first_wait=first_wait, timeout=timeout, early_failure=early_failure
        )
        if verdict is None:
            deadline = min(first_wait, timeout) if first is None else timeout
            sleep(min(interval, max(0, deadline - elapsed)))
    end = clock()
    encoded = base64.b64encode(f"x-access-token:{token}".encode()).decode("ascii")
    public = [
        {
            k: str(c[k]).replace(encoded, "[REDACTED]").replace(token, "[REDACTED]")
            if c.get(k) is not None
            else None
            for k in ("name", "status", "conclusion")
        }
        for c in checks
    ]
    return dict(
        task_id=task.id,
        eval_repo=eval_repo,
        branch=branch,
        sha=sha,
        verdict=verdict,
        reason=reason,
        conclusions=dict(Counter(c["conclusion"] or "pending" for c in public)),
        checks=public,
        push_started=_stamp(start),
        first_check=first,
        ended=_stamp(end),
        elapsed_seconds=end - start,
        polls=polls,
        actions_url=url,
    )
