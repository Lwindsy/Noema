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
DEFAULT_RUNNER_MAP = {"ubuntu-latest": "ubuntu-24.04"}
_KEY = re.compile(r"""(?P<q>['"]?)(?P<key>[\w.-]+)(?P=q)\s*:\s*""")
_MATRIX_REF = re.compile(r"\$\{\{\s*matrix\.([\w-]+)\s*\}\}")
_ROUTING_MATRIX = r"matrix\.([\w-]+(?:\.[\w-]+)*)"
_ROUTING_SUFFIX = re.compile(r"\$\{\{\s*" + _ROUTING_MATRIX + r"\s*\}\}(-[\w.-]+)")
_ROUTING_FALLBACK = re.compile(r"\$\{\{\s*" + _ROUTING_MATRIX + r"\s*\|\|\s*'([\w.-]+)'\s*\}\}")
_STANDARD_RUNNERS = frozenset({
    "ubuntu-slim", "ubuntu-latest", "ubuntu-22.04", "ubuntu-24.04", "ubuntu-26.04",
    "ubuntu-22.04-arm", "ubuntu-24.04-arm", "ubuntu-26.04-arm",
    "windows-latest", "windows-2022", "windows-2025", "windows-2025-vs2026",
    "windows-11-arm", "windows-11-vs2026-arm",
    "macos-latest", "macos-14", "macos-15", "macos-15-intel", "macos-26", "macos-26-intel", "xcode-27",
})


class NonstandardRunnerError(ValueError):
    """The workflow cannot be restricted to standard GitHub-hosted runners."""


def _flow_parts(value):
    """Split a flow sequence/mapping without splitting nested or quoted values."""
    start = depth = 0
    quote = None
    for i, char in enumerate(value):
        if quote:
            if char == quote and (i == 0 or value[i - 1] != "\\"):
                quote = None
        elif char in "'\"":
            quote = char
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        elif char == "," and not depth:
            yield start, value[start:i]
            start = i + 1
    yield start, value[start:]


def _runner_fields(text):
    """Yield scalar spans and mapping paths from block and single-line flow YAML."""

    def values(path, s, offset):
        offset += len(s) - len(s.lstrip())
        s = s.strip()
        if s.startswith("[") and s.endswith("]"):
            for i, part in _flow_parts(s[1:-1]):
                yield from values(path, part, offset + 1 + i)
        elif s.startswith("{") and s.endswith("}"):
            for i, part in _flow_parts(s[1:-1]):
                key = _KEY.match(part.lstrip())
                if key:
                    start = len(part) - len(part.lstrip()) + key.end()
                    yield from values((*path, key["key"]), part[start:], offset + 1 + i + start)
        elif s:
            if s[:1] == s[-1:] and s[0] in "'\"" and len(s) >= 2:
                s, offset = s[1:-1], offset + 1
            yield path, offset, s

    stack = []
    block = None
    offset = 0
    for raw in text.splitlines(keepends=True):
        base = offset
        offset += len(raw)
        line = raw.rstrip("\r\n")
        if base == 0 and line.startswith("\ufeff"):
            line, base = line[1:], 1
        indent = len(line) - len(line.lstrip())
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if block is not None and indent > block:
            continue
        block = None
        pos = indent
        item = line[pos:].startswith("- ")
        while stack and (indent < stack[-1][0] or (indent == stack[-1][0] and not item)):
            stack.pop()
        path = stack[-1][1] if stack else ()
        if item:
            pos += 2
        key = _KEY.match(line, pos)
        if key:
            path = (*path, key["key"])
            key_indent, pos = pos, key.end()
        elif not item:
            continue
        value = line[pos:]
        quote = None
        for i, char in enumerate(value):
            if quote:
                if char == quote and (i == 0 or value[i - 1] != "\\"):
                    quote = None
            elif char in "'\"":
                quote = char
            elif char == "#" and (i == 0 or value[i - 1].isspace()):
                value = value[:i]
                break
        if key and not value.strip():
            stack.append((key_indent, path))
        elif key and re.fullmatch(r"[|>][+-]?\d*[+-]?", value.strip()):
            block = key_indent
            yield path, base + pos, value.strip()
        else:
            yield from values(path, value, base + pos)


def normalize_runner_map(mapping):
    result = {}
    for old, new in mapping.items():
        if not all(isinstance(s, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", s) for s in (old, new)):
            raise ValueError("Expected literal runner labels")
        result[old.casefold()] = new
    return result


def rewrite_runners(text, runner_map):
    mapping = normalize_runner_map(runner_map)
    if not mapping:
        return text, 0, 0
    fields = list(_runner_fields(text))
    edits, refs, unresolved = {}, {}, 0
    for path, pos, value in fields:
        if len(path) < 3 or path[0] != "jobs" or path[2] != "runs-on":
            continue
        if len(path) > 3:
            unresolved += 1
            continue
        ref = _MATRIX_REF.fullmatch(value)
        if ref:
            key = path[1], ref[1]
            refs[key] = refs.get(key, 0) + 1
        elif value.casefold() in mapping:
            if value != mapping[value.casefold()]:
                edits[pos] = (len(value), mapping[value.casefold()])
        elif not re.fullmatch(r"[\w.-]+", value):
            unresolved += 1
    found = set()
    for path, pos, value in fields:
        if (
            len(path) not in (5, 6)
            or path[0] != "jobs"
            or path[2:4] != ("strategy", "matrix")
            or (len(path) == 6 and path[4] not in ("include", "exclude"))
        ):
            continue
        ref = (path[1], path[-1])
        if ref in refs:
            if len(path) == 5 or path[4] == "include":
                found.add(ref)
            if value.casefold() in mapping:
                if value != mapping[value.casefold()]:
                    edits[pos] = len(value), mapping[value.casefold()]
            elif not re.fullmatch(r"[\w.-]+", value):
                unresolved += 1
    unresolved += sum(n for ref, n in refs.items() if ref not in found)
    for pos, (length, label) in sorted(edits.items(), reverse=True):
        text = text[:pos] + label + text[pos + length :]
    return text, len(edits), unresolved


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


def _ensure_standard_runners(text, runner_map=None):
    mapping = runner_map or {}
    fields = list(_runner_fields(text))
    routings = [(path, pos, value) for path, pos, value in fields
                if len(path) >= 3 and path[0] == "jobs" and path[2] == "runs-on"]
    calls = [value for path, _, value in fields if len(path) == 3 and path[0] == "jobs" and path[2] == "uses"]
    if any(not call.startswith("./.github/workflows/") for call in calls) or not (routings or calls):
        raise NonstandardRunnerError("Workflow runner routing cannot be verified")
    edits = {}
    for path, pos, value in routings:
        ref = _MATRIX_REF.fullmatch(value)
        suffix = _ROUTING_SUFFIX.fullmatch(value)
        fallback = _ROUTING_FALLBACK.fullmatch(value)
        if len(path) != 3:
            raise NonstandardRunnerError("Workflow requests a runner group")
        labels = [value]
        reference = ref or suffix or fallback
        if reference:
            prefix = (*path[:2], "strategy", "matrix")
            key = tuple(reference[1].split("."))
            variants = ((*prefix, *key), (*prefix, "include", *key))
            opaque = any(field[:len(prefix)] == prefix and any(
                candidate[:len(field)] == field and candidate != field for candidate in variants
            ) for field, _, _ in fields)
            if opaque:
                raise NonstandardRunnerError("Workflow has an opaque runner matrix")
            entries = [(offset, label) for field, offset, label in fields if field in (
                (*prefix, *key), (*prefix, "include", *key)
            )]
            labels = [label for _, label in entries]
            if suffix and labels:
                labels = [label + suffix[2] for label in labels]
                substitutions = [(label[:-len(suffix[2])], mapping[label.casefold()])
                                 for label in dict.fromkeys(labels) if label.casefold() in mapping]
                if substitutions:
                    subject = "matrix." + suffix[1]
                    clauses = [f"{subject} == '{base}' && '{mapped}'" for base, mapped in substitutions]
                    clauses.append(f"format('{{0}}{suffix[2]}', {subject})")
                    rewritten = "${{ " + " || ".join(clauses) + " }}"
                    if pos > 0 and text[pos - 1] == "'":
                        rewritten = rewritten.replace("'", "''")
                    edits[pos] = len(value), rewritten
            if fallback:
                labels.append(fallback[2])
                new_fallback = mapping.get(fallback[2].casefold(), fallback[2])
                if new_fallback != fallback[2]:
                    edits[pos + fallback.start(2)] = len(fallback[2]), new_fallback
                for offset, label in entries:
                    new_label = mapping.get(label.casefold(), label)
                    if new_label != label:
                        edits[offset] = len(label), new_label
            labels = [mapping.get(label.casefold(), label) for label in labels]
        if not labels or any(label.casefold() not in _STANDARD_RUNNERS for label in labels):
            raise NonstandardRunnerError("Workflow requests a nonstandard or unverified runner")
    for pos, (length, replacement) in sorted(edits.items(), reverse=True):
        text = text[:pos] + replacement + text[pos + length:]
    return text, len(edits)


def _candidate(scratch, workspace, task, workflow_text, run_id, runner_map, runner_stats, require_standard=False):
    source = workspace / ".git"
    if not source.is_dir() or source.is_symlink():
        raise ValueError("Expected a standalone workspace")
    workflow = _workflow_path(task.workflow_path)

    def pin(content):
        content, n, unknown = rewrite_runners(content, runner_map)
        if require_standard:
            content, extra = _ensure_standard_runners(content, runner_map)
            n += extra
        runner_stats.update(replacements=n, unresolved=unknown)
        return content

    rewritten = pin(rewrite_trigger(workflow_text))
    _git(scratch, "init", "--template=", offline=True)
    private = scratch / ".git"
    # Borrow objects read-only. New objects, the index, refs and hooks all live in scratch.
    alternates = private / "objects/info/alternates"
    alternates.write_text(_quoted_git_path(source / "objects") + "\n", encoding="utf-8", newline="\n")
    if (source / "shallow").exists():
        # A pilot checkout may also have an unrelated shallow tip. Only the
        # failed commit's history is relevant to pushing and deepening this branch.
        tips = (source / "shallow").read_text(encoding="ascii").splitlines()
        reachable = [
            tip
            for tip in tips
            if not _git(
                workspace, "merge-base", "--is-ancestor", tip, task.failed_sha, ok=(0, 1), offline=True
            ).returncode
        ]
        if reachable:
            (private / "shallow").write_text("\n".join(reachable) + "\n", encoding="ascii", newline="\n")
    for p in (source / "index", *source.glob("sharedindex.*")):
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
        pinned = pin(content)
        if pinned != content:
            oid = (
                git("hash-object", "-w", "--stdin", binary=True, input_data=pinned.encode())
                .stdout.strip()
                .decode()
            )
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
    if re.search(
        r"could not resolve|failed to connect|connection (?:reset|timed out)|"
        r"returned error: (?:408|429|5\d\d)|early eof|remote end hung up",
        output,
    ):
        return "transport"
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


def _jobs(api, target, runs, deadline):
    jobs = []
    for run in runs:
        run_number = int(run["id"])
        for job in _pages(api, f"/repos/{target}/actions/runs/{run_number}/jobs", "jobs", deadline):
            step = min(
                (s for s in job.get("steps", []) if s.get("conclusion") in {"failure", "timed_out"}),
                key=lambda s: s.get("number", math.inf),
                default={},
            )
            jobs.append(dict(
                name=job["name"], status=job["status"], conclusion=job.get("conclusion"),
                failed_step=step.get("name"), failed_step_number=step.get("number"), labels=job.get("labels", []),
            ))
    return jobs


def _observe_validity(api, target, sha, clock, sleep, interval, first_wait, options):
    """Observe active runs until GitHub reaches a terminal state, using read-only requests."""
    started = previous = clock()
    queued_seconds = 0
    waiting = False
    runs, jobs = [], []
    polls = errors = 0
    first = None
    completed_seen = None
    empty_since = error_since = None
    run_ids = options.get("run_ids", ())
    endpoint = f"/repos/{target}/actions/runs"
    while True:
        now = clock()
        if waiting:
            queued_seconds += now - previous
        previous = now
        polls += 1
        pause = min(max(300, interval), interval * (1 + (now - started) // 600))
        try:
            current = (
                [api.request("GET", f"{endpoint}/{int(run_id)}") for run_id in run_ids]
                if run_ids else _pages(api, f"{endpoint}?head_sha={sha}&event=push", "workflow_runs", None)
            )
            if current:
                if any(r.get("head_sha", sha) != sha for r in current):
                    raise ValueError("Run does not match the saved candidate")
                if not run_ids:
                    run_ids = [int(r["id"]) for r in current]
                    options["checkpoint"](run_ids)
                runs = current
                first = first or _stamp(clock())
                finished = all(r["status"] == "completed" for r in runs)
                jobs = _jobs(api, target, runs, None)
                if finished and any(r["conclusion"] in {"cancelled", "timed_out", "stale"} for r in runs):
                    verdict, reason = "api_error", "github_ended_run"
                    break
                active = [j for j in jobs if j["status"] != "completed"]
                waiting = not finished and (
                    all(r["status"] not in {"in_progress", "completed"} for r in runs)
                    or (bool(active) and all(j["status"] != "in_progress" for j in active))
                )
                if jobs or finished:
                    options["set_queued"](sum(j["status"] != "in_progress" for j in active))
                if finished:
                    green = all(r["conclusion"] == "success" for r in runs)
                    completed_seen = clock() if completed_seen is None else completed_seen
                    if not jobs or active:
                        # The jobs endpoint can lag behind a completed workflow.
                        if clock() - completed_seen >= min(first_wait, 120):
                            if green or active:
                                verdict, reason = "api_error", "incomplete_jobs"
                            else:
                                verdict, reason = "failed", "no_jobs"
                            break
                    else:
                        green = green and all(j["conclusion"] in {"success", "skipped"} for j in jobs)
                        verdict, reason = ("passed" if green else "failed"), None
                        break
            else:
                empty_since = clock() if empty_since is None else empty_since
                if clock() - empty_since >= first_wait:
                    verdict, reason = "no_signal", "run_not_found"
                    break
            error_since = None
        except (APIError, OSError, HTTPException, KeyError, TypeError, ValueError) as exc:
            errors += 1
            if isinstance(exc, RateLimitError) and exc.retry_at is not None:
                pause = max(pause, exc.retry_at - clock())
            elif not isinstance(exc, RateLimitError):
                error_since = clock() if error_since is None else error_since
                status = exc.status if isinstance(exc, APIError) else None
                retry_window = min(120, first_wait) if status in {401, 403, 404, 410} else max(900, first_wait)
                if clock() - error_since >= retry_window:
                    reason = "run_lost" if run_ids and status in {404, 410} else "observation_failed"
                    verdict = "api_error"
                    break
        sleep(pause)
    return verdict, reason, runs, jobs, first, polls, errors, queued_seconds


def _publish(task, workspace, workflow, target, run_id, branch, token, mapping, runner_stats,
             push_lock, deepen_on_rejection, clock, validity):
    workspace = Path(workspace).resolve()
    scratch = workspace.parent / f".noema-eval-{uuid4().hex}"
    scratch.mkdir()
    try:
        _git(scratch, "check-ref-format", "refs/heads/" + branch, offline=True)
        sha = _candidate(scratch, workspace, task, workflow, run_id, mapping, runner_stats, validity is not None)
        with push_lock if push_lock is not None else nullcontext():
            start = clock()
            if validity is not None:
                validity["save_push"](sha, start)
            reason = _push(scratch, target, sha, branch, token)
            deepened, deepen_seconds = False, 0
            if reason == "shallow_history" and deepen_on_rejection:
                begin_fetch = clock()
                try:
                    deepened = _deepen(scratch, task)
                except (WorkspaceError, OSError, ValueError):
                    deepened = False
                deepen_seconds = clock() - begin_fetch
                reason = _push(scratch, target, sha, branch, token) if deepened else "deepen_failed"
        return sha, start, reason, deepened, deepen_seconds
    finally:
        if os.name == "nt":
            shutil.rmtree(scratch, onerror=_remove_readonly)
        else:
            shutil.rmtree(scratch)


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
    runner_map=None,
    validity=None,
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
    mapping = normalize_runner_map(DEFAULT_RUNNER_MAP if runner_map is None else runner_map)
    runner_stats = Counter()
    if validity is not None and validity.get("resume_sha"):
        sha, start = validity["resume_sha"], validity["push_started"]
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise ValueError("Invalid candidate SHA in checkpoint")
        reason, deepened, deepen_seconds = None, False, 0
    else:
        sha, start, reason, deepened, deepen_seconds = _publish(
            task, workspace, workflow_text, eval_repo, run_id, branch, token, mapping, runner_stats,
            push_lock, deepen_on_rejection, clock, validity,
        )
        if validity is not None and validity.get("after_push") is not None:
            validity["after_push"]()
    arm_jobs, queued_seconds = None, 0
    if reason:
        verdict, runs, checks, first, polls, errors = "push_rejected", [], [], None, 0, 0
        if validity is not None and reason == "transport":
            verdict = "api_error"
    elif validity is not None:
        verdict, reason, runs, arm_jobs, first, polls, errors, queued_seconds = _observe_validity(
            api, eval_repo, sha, clock, sleep, interval, first_wait, validity
        )
        checks = []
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
    jobs = None
    job_errors = 0
    if runs:
        try:
            snapshot = arm_jobs if validity is not None else _jobs(api, eval_repo, runs, clock() + 60)
            jobs = [dict(j, name=safe(j["name"]), status=safe(j["status"]),
                         conclusion=safe(j["conclusion"]), failed_step=safe(j["failed_step"]),
                         labels=[safe(label) for label in j["labels"]]) for j in snapshot]
        except Exception:
            jobs, job_errors = None, 1
    result = dict(
        task_id=task.id,
        eval_repo=eval_repo,
        branch=branch,
        sha=sha,
        verdict=verdict,
        reason=reason,
        conclusions=dict(Counter(c["conclusion"] or "pending" for c in public)),
        checks=public,
        workflow_runs=workflows,
        jobs=jobs,
        job_errors=job_errors,
        runner_map=mapping,
        runner_replacements=runner_stats["replacements"],
        runner_unresolved=runner_stats["unresolved"],
        runner_labels=sorted({label for j in jobs or [] for label in j["labels"]}),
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
    if validity is not None:
        result["queued_seconds"] = queued_seconds
    return result
