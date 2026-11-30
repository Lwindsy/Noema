"""Publish a repair candidate from an isolated index and observe its GitHub checks."""

import base64
from collections import Counter
from contextlib import nullcontext
from datetime import datetime, timezone
from http.client import HTTPException
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import time
from uuid import uuid4

from .github_api import (
    ADMIN_ENV,
    DEFAULT_ORG,
    EVAL_ENV,
    APIError,
    GitHubAPI,
    RateLimitError,
    component,
    repository,
    role_token,
)
from .workspace import WorkspaceError, _git, _remove_readonly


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
    if re.search(
        r"\bshallow (?:updates?|history|roots?) (?:not allowed|is not allowed|rejected|not supported)", output
    ):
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


def _history_url(task):
    return f"https://github.com/{repository(task.repo)}.git"


def _deepen(scratch, task):
    # _git constructs a fresh, anonymous environment. Only _push receives the auth header.
    fetch = _git(
        scratch,
        "fetch",
        "--unshallow",
        "--no-tags",
        "--no-write-fetch-head",
        "--no-recurse-submodules",
        "--",
        _history_url(task),
        task.failed_sha,
        ok=None,
        timeout=1800,
    )
    return (
        fetch.returncode == 0
        and _git(scratch, "rev-parse", "--is-shallow-repository", offline=True).stdout.strip() == "false"
    )


def check_verdict(checks, elapsed, *, workflow_runs=(), first_wait=300, timeout=3600, early_failure=True):
    """Return None while polling should continue."""
    rows = [*workflow_runs, *checks]
    bad = any(c.get("conclusion") in _BAD for c in rows)
    complete = bool(workflow_runs) and all(c["status"] == "completed" for c in rows)
    if bad and (early_failure or complete):
        return "failed"
    if complete:
        return "passed" if any(c.get("conclusion") == "success" for c in checks) else "no_signal"
    if not rows and elapsed >= first_wait:
        return "no_signal"
    return "timeout" if elapsed >= timeout else None


def _pages(api, endpoint, key, deadline):
    rows = []
    page = 1
    while True:
        separator = "&" if "?" in endpoint else "?"
        data = api.request("GET", f"{endpoint}{separator}per_page=100&page={page}", deadline=deadline)
        batch = data[key]
        if not isinstance(batch, list) or any(
            not isinstance(row, dict)
            or not isinstance(row.get("status"), str)
            or not isinstance(row.get("conclusion"), (str, type(None)))
            for row in batch
        ):
            raise ValueError("Invalid GitHub run status")
        rows.extend(batch)
        total = data.get("total_count")
        if not batch or (len(rows) >= total if total is not None else len(batch) < 100):
            return rows
        page += 1


def _stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat().replace("+00:00", "Z")


def _observe(api, target, sha, clock, sleep, interval, timeout, first_wait, early_failure):
    started = clock()
    deadline = started + timeout
    runs, checks = [], []
    first = reason = None
    polls = errors = 0
    observed_empty = False
    verdict = "timeout"
    while clock() < deadline:
        polls += 1
        pause = interval
        try:
            # Read the workflow barrier first, then the checks belonging to this SHA.
            current_runs = _pages(
                api, f"/repos/{target}/actions/runs?head_sha={sha}", "workflow_runs", deadline
            )
            if current_runs:
                runs = current_runs
            current_checks = _pages(api, f"/repos/{target}/commits/{sha}/check-runs", "check_runs", deadline)
            observed_empty = not (current_runs or current_checks or runs or checks)
            if current_checks:
                checks = current_checks
                if first is None:
                    first = _stamp(clock())
            verdict = None
            if current_checks or current_runs or not (checks or runs):
                verdict = check_verdict(
                    current_checks,
                    clock() - started,
                    workflow_runs=current_runs,
                    first_wait=first_wait,
                    timeout=timeout,
                    early_failure=early_failure,
                )
            if verdict is not None:
                runs, checks = current_runs, current_checks
                break
            limit = deadline if runs or checks else min(deadline, started + first_wait)
        except (APIError, OSError, HTTPException) as exc:
            errors += 1
            observed_empty = False
            if early_failure and any(r.get("conclusion") in _BAD for r in runs):
                verdict = "failed"
                break
            if (
                isinstance(exc, APIError)
                and exc.status not in (0, 408, 429)
                and exc.status < 500
                and not isinstance(exc, RateLimitError)
            ):
                verdict, reason = "api_error", f"http_{exc.status}"
                break
            if isinstance(exc, RateLimitError) and exc.retry_at is not None:
                pause = max(pause, exc.retry_at - clock())
            limit = deadline
        except Exception:
            # A push has already happened. Keep its identity even if a response cannot be interpreted.
            errors += 1
            verdict, reason = "api_error", "invalid_response"
            break
        verdict = "timeout"
        sleep(min(pause, max(0, limit - clock())))
    else:
        if observed_empty and clock() - started >= first_wait:
            verdict = "no_signal"
    return verdict, reason, runs, checks, first, polls, errors


def _run_url(target, value):
    match = re.match(
        rf"^(https://github\.com/{re.escape(target)}/actions/runs/\d+)(?=[/?#]|$)", str(value), re.I
    )
    return match[1] if match else None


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
    deepen_on_rejection=True,
    push_lock=None,
    clock=time.time,
    sleep=time.sleep,
):
    """Push a new candidate and observe its checks using only the evaluation credential.

    Supply a unique run_id per attempt. If token is omitted it is read from token_env.
    An optional per-repository push_lock serializes publishing without blocking other polls.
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
        with push_lock if push_lock is not None else nullcontext():
            start = clock()
            reason = _push(scratch, eval_repo, sha, branch, token)
            deepened, deepen_seconds = False, 0
            if reason == "shallow_history" and deepen_on_rejection:
                begin_fetch = clock()
                try:
                    deepened = _deepen(scratch, task)
                except (WorkspaceError, OSError, ValueError):
                    deepened = False
                deepen_seconds = clock() - begin_fetch
                reason = _push(scratch, eval_repo, sha, branch, token) if deepened else "deepen_failed"
    finally:
        if os.name == "nt":
            shutil.rmtree(scratch, onerror=_remove_readonly)
        else:
            shutil.rmtree(scratch)
    if reason:
        verdict, runs, checks, first, polls, errors = "push_rejected", [], [], None, 0, 0
    else:
        verdict, reason, runs, checks, first, polls, errors = _observe(
            api, eval_repo, sha, clock, sleep, interval, timeout, first_wait, early_failure
        )
    end = clock()
    encoded = base64.b64encode(f"x-access-token:{token}".encode()).decode("ascii")

    def safe(value):
        return (
            str(value).replace(encoded, "[REDACTED]").replace(token, "[REDACTED]")
            if value is not None
            else None
        )

    public = [{k: safe(c.get(k)) for k in ("name", "status", "conclusion")} for c in checks]
    workflows = [
        dict(
            id=r.get("id") if isinstance(r.get("id"), int) else safe(r.get("id")),
            status=safe(r["status"]),
            conclusion=safe(r.get("conclusion")),
            html_url=safe(_run_url(eval_repo, r.get("html_url"))),
        )
        for r in runs
    ]
    urls = [r["html_url"] for r in workflows] + [
        safe(_run_url(eval_repo, c.get("details_url"))) for c in checks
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
        workflow_runs=workflows,
        push_started=_stamp(start),
        first_check=first,
        ended=_stamp(end),
        elapsed_seconds=end - start,
        polls=polls,
        poll_errors=errors,
        actions_url=next((url for url in urls if url), None),
        deepened=deepened,
        deepen_seconds=deepen_seconds,
    )
