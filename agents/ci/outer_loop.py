"""Publish a repair candidate from an isolated index and observe its GitHub checks."""

import base64
from collections import Counter
from contextlib import nullcontext
from contextvars import ContextVar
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
from .redact import redact_text
from .workspace import WorkspaceError, _git, _remove_readonly, _transport_error


_ON = re.compile(r"""^(?:on|'on'|"on")[ \t]*:(?=[ \t\r\n#]|$)""")
_USES = re.compile(r"""^\s*(?:-\s+)?(?:uses|'uses'|"uses")\s*:\s*(?:"([^"]+)"|'([^']+)'|([^#]+?))\s*(?:#.*)?$""")
_BLOCK = re.compile(r"""^(\s*)(?:-\s+)?[^#:\n]+:\s*[|>][0-9+-]*\s*(?:#.*)?$""")
_INFRA = ("cancelled", "timed_out", "startup_failure", "stale", "action_required")
_ACTIVE = {"queued", "in_progress", "waiting", "pending", "requested"}
DEFAULT_RUNNER_MAP = {"ubuntu-latest": "ubuntu-24.04"}
_KEY = re.compile(r"""(?P<q>['"]?)(?P<key>[\w.-]+)(?P=q)\s*:\s*""")
_MATRIX_REF = re.compile(r"\$\{\{\s*matrix\.([\w-]+)\s*\}\}")


_ROUTING_MATRIX = r"matrix\.([\w-]+(?:\.[\w-]+)*)"
_ROUTING_SUFFIX = re.compile(r"\$\{\{\s*" + _ROUTING_MATRIX + r"\s*\}\}(-[\w.-]+)")
_ROUTING_FALLBACK = re.compile(r"\$\{\{\s*" + _ROUTING_MATRIX + r"\s*\|\|\s*'([\w.-]+)'\s*\}\}")
_STANDARD_RUNNERS = frozenset(
    {
        "ubuntu-slim",
        "ubuntu-latest",
        "ubuntu-22.04",
        "ubuntu-24.04",
        "ubuntu-26.04",
        "ubuntu-22.04-arm",
        "ubuntu-24.04-arm",
        "ubuntu-26.04-arm",
        "windows-latest",
        "windows-2022",
        "windows-2025",
        "windows-2025-vs2026",
        "windows-11-arm",
        "windows-11-vs2026-arm",
        "macos-latest",
        "macos-14",
        "macos-15",
        "macos-15-intel",
        "macos-26",
        "macos-26-intel",
        "xcode-27",
    }
)


class NonstandardRunnerError(ValueError):
    """The workflow cannot be restricted to standard GitHub-hosted runners."""


_repair_push_record = ContextVar("repair_push_record", default=None)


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


REPLAY_EVENT = "push"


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
    return bom + "".join(lines[:start]) + f"on: {REPLAY_EVENT}" + ending + "".join(lines[end:])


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
    routings = [
        (path, pos, value)
        for path, pos, value in fields
        if len(path) >= 3 and path[0] == "jobs" and path[2] == "runs-on"
    ]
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
            opaque = any(
                field[: len(prefix)] == prefix
                and any(candidate[: len(field)] == field and candidate != field for candidate in variants)
                for field, _, _ in fields
            )
            if opaque:
                raise NonstandardRunnerError("Workflow has an opaque runner matrix")
            entries = [
                (offset, label)
                for field, offset, label in fields
                if field in ((*prefix, *key), (*prefix, "include", *key))
            ]
            labels = [label for _, label in entries]
            if suffix and labels:
                labels = [label + suffix[2] for label in labels]
                substitutions = [
                    (label[: -len(suffix[2])], mapping[label.casefold()])
                    for label in dict.fromkeys(labels)
                    if label.casefold() in mapping
                ]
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
        text = text[:pos] + replacement + text[pos + length :]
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
    oid = git("hash-object", "-w", "--stdin", binary=True, input_data=rewritten.encode("utf-8")).stdout.strip().decode()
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
            oid = git("hash-object", "-w", "--stdin", binary=True, input_data=pinned.encode()).stdout.strip().decode()
        git("update-index", "--add", "--cacheinfo", mode, oid, path)
        todo.extend(_references(content))
    tree = git("write-tree").stdout.strip()
    identity = ("-c", "user.name=Noema CI Eval", "-c", "user.email=noema-ci-eval@users.noreply.github.com")
    return git(
        *identity, "commit-tree", tree, "-p", task.failed_sha, "-m", f"Evaluate {task.id} ({run_id})"
    ).stdout.strip()


def _quoted_git_path(path: Path) -> str:
    """Quote an absolute alternate object directory using Git's C-style syntax."""
    value = path.as_posix().replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    return '"' + value + '"'


def _remote_url(target):
    return f"https://github.com/{target}.git"


def _push(scratch, target, sha, branch, token, validity=False):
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
    record = None if validity else _repair_push_record.get()
    if record is not None:
        record["push_attempts"] = record.get("push_attempts", 0) + 1
    if result.returncode == 0 and any(line.startswith("*\t") for line in result.stdout.splitlines()):
        return None
    output = result.stderr + result.stdout
    if record is not None:
        safe = output.replace(auth, "[REDACTED]").replace(token, "[REDACTED]")
        record["push_output"] = redact_text(safe)[0][-2000:]
    output = output.lower()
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
    if validity and _transport_error(output):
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
    runs_done = bool(workflow_runs) and all(r["status"] == "completed" for r in workflow_runs)
    check_failed = any(c.get("conclusion") == "failure" for c in checks)
    if check_failed and (early_failure or runs_done):
        return "failed"
    if runs_done:
        if _infra_reason(rows):
            return "infra"
        if any(r.get("conclusion") == "failure" for r in workflow_runs):
            return "failed"
        if checks and all(c["status"] == "completed" for c in checks):
            return "passed" if any(c.get("conclusion") == "success" for c in checks) else "no_signal"
    if early_failure and any(r.get("conclusion") == "failure" for r in workflow_runs):
        return "failed"
    if any(r["status"] in _ACTIVE for r in workflow_runs):
        return None
    if not rows and elapsed >= first_wait:
        return "no_signal"
    return "timeout" if elapsed >= timeout else None


def _infra_reason(rows):
    conclusions = {r.get("conclusion") for r in rows}
    return next(("github_" + value for value in _INFRA if value in conclusions), None)


def validate_polling(interval, timeout, first_wait, detach_after):
    if not all(map(math.isfinite, (interval, timeout, first_wait, detach_after))) or (
        interval <= 0 or timeout <= 0 or min(first_wait, detach_after) < 0
    ):
        raise ValueError("Invalid polling limits")


def _pages(api, endpoint, key, deadline, *, require_complete=False):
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
            if require_complete:
                ids = [row["id"] for row in rows if isinstance(row.get("id"), int)]
                if (total is not None and len(rows) != total) or len(ids) != len(set(ids)):
                    raise APIError(0, endpoint)
            return rows
        page += 1


def _stamp(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat().replace("+00:00", "Z")


def timestamp_seconds(value):
    """Return epoch seconds for a timestamp with an explicit timezone."""
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed.timestamp() if parsed.tzinfo is not None else None
    except (ValueError, OverflowError, OSError):
        return None


def _read_run(api, target, run_id, deadline):
    if not re.fullmatch(r"[0-9]+", run_id):
        raise ValueError("Invalid workflow run ID")
    run = api.request("GET", f"/repos/{target}/actions/runs/{run_id}", deadline=deadline)
    if not isinstance(run, dict) or str(run.get("id")) != run_id or not isinstance(run.get("status"), str):
        raise ValueError("Invalid workflow run response")
    return run


def _read_jobs(api, target, run_id, deadline, *, require_complete=False):
    endpoint = f"/repos/{target}/actions/runs/{int(run_id)}/jobs"
    if require_complete:
        return _pages(api, endpoint, "jobs", deadline, require_complete=True)
    return _pages(api, endpoint, "jobs", deadline)


def _validity_runs(api, target, sha, workflow_path, seen, deadline):
    def matches(run):
        return (
            run.get("head_sha") == sha
            and run.get("event") == REPLAY_EVENT
            and run.get("path", "").split("@", 1)[0] == workflow_path
        )

    endpoint = f"/repos/{target}/actions/runs?head_sha={sha}&event={REPLAY_EVENT}"
    listed = _pages(api, endpoint, "workflow_runs", deadline, require_complete=True)
    runs = {str(run["id"]): run for run in listed if matches(run)}
    missing = set()
    for run_id in sorted(seen - runs.keys()):
        try:
            run = _read_run(api, target, run_id, deadline)
        except APIError as exc:
            if exc.status != 404:
                raise
            missing.add(run_id)
            continue
        if matches(run):
            runs[run_id] = run
    return list(runs.values()), missing


def _validity_snapshot(api, target, runs, missing, clock, deadline, state):
    confirmed_missing = missing & state.get("missing", set())
    state["missing"] = missing
    if not runs:
        return ("infra", "run_missing") if confirmed_missing else (None, None)
    by_run = {run["id"]: _read_jobs(api, target, run["id"], deadline, require_complete=True) for run in runs}
    jobs = [dict(job, run_id=run_id) for run_id, group in by_run.items() for job in group]
    state["jobs"] = jobs
    unfinished = [job for job in jobs if job["status"] != "completed"]
    completed = all(run["status"] == "completed" for run in runs)
    state["waiting"] = not completed and (
        all(run["status"] != "in_progress" for run in runs)
        or (bool(unfinished) and all(job["status"] != "in_progress" for job in unfinished))
    )
    if jobs or completed:
        state["set_queued"](sum(job["status"] != "in_progress" for job in unfinished))
    if not completed:
        state.pop("terminal_ids", None)
        state.pop("completed_since", None)
        return None, None
    ids = frozenset(by_run)
    if state.get("terminal_ids") != ids:
        state.update(terminal_ids=ids, completed_since=clock())
        return None, None
    if missing:
        return ("infra", "run_missing") if confirmed_missing == missing else (None, None)
    reason = _infra_reason(runs)
    if reason:
        return "infra", reason
    green = all(run["conclusion"] == "success" for run in runs)
    if any(not group for group in by_run.values()) or unfinished:
        if clock() - state["completed_since"] < 120:
            return None, None
        return "api_error", "incomplete_jobs"
    if state["arm"] == "fix":
        green = green and all(job["conclusion"] in {"success", "skipped"} for job in jobs)
    return ("passed" if green else "failed"), None


def _observe(
    api,
    target,
    sha,
    clock,
    sleep,
    interval,
    timeout,
    first_wait,
    early_failure,
    *,
    detach_after=0,
    previous_runs=(),
    reattach=False,
    validity=None,
):
    started = clock()
    last_poll = started
    runs, checks = list(previous_runs), []
    idle_since = None if any(r.get("status") in _ACTIVE for r in runs) else started
    seen = {str(r["id"]) for r in runs if r.get("id") is not None}
    first = reason = None
    polls = errors = 0
    outage = None
    observed_empty = False
    empty_once = False

    def request_deadline():
        if idle_since is not None:
            return idle_since + timeout
        if detach_after:
            cutoff = started + detach_after
            # At the boundary, allow one final status read before detaching.
            return cutoff if clock() < cutoff else clock() + min(30, interval)
        return None

    while True:
        now = clock()
        if validity is not None and validity.get("waiting"):
            validity["queued_seconds"] += now - last_poll
        last_poll = now
        if idle_since is not None and now >= idle_since + timeout:
            verdict = "no_signal" if observed_empty and now - started >= first_wait else "timeout"
            break
        if outage is not None and now >= outage + timeout:
            verdict, reason = "api_error", "observation_unavailable"
            break
        polls += 1
        elapsed = now - started
        pause = interval * (1 if elapsed < 600 else 2 if elapsed < 1800 else 4)
        limit = None
        confirming = False
        try:
            if validity is not None:
                current, missing = _validity_runs(api, target, sha, validity["workflow_path"], seen, request_deadline())
                ids = {str(r["id"]) for r in current} | missing
                if ids != seen:
                    validity["checkpoint"](sorted(map(int, ids)))
                    seen = ids
            else:
                endpoint = f"/repos/{target}/actions/runs?head_sha={sha}"
                try:
                    current = _pages(api, endpoint, "workflow_runs", request_deadline())
                except APIError as exc:
                    if exc.status != 404 or not seen:
                        raise
                    current = []
                ids = {str(r["id"]) for r in current if r.get("id") is not None}
                missing = seen - ids
                seen.update(ids)
                for run_id in sorted(missing):
                    confirming = True
                    current.append(_read_run(api, target, run_id, request_deadline()))
            confirming = False
            if reattach and not current and not seen:
                if empty_once:
                    verdict, reason = "infra", "run_missing"
                    break
                empty_once = True
                sleep(interval)
                idle_since = clock()
                continue
            runs = current
            active = any(r["status"] in _ACTIVE for r in runs)
            if active:
                idle_since = None
            elif idle_since is None:
                idle_since = clock()
            if validity is None:
                checks = _pages(
                    api,
                    f"/repos/{target}/commits/{sha}/check-runs",
                    "check_runs",
                    request_deadline(),
                )
            else:
                verdict, reason = _validity_snapshot(api, target, runs, missing, clock, request_deadline(), validity)
                if runs and first is None:
                    first = _stamp(clock())
            outage = None
            observed_empty = not (seen or first or runs or checks)
            if checks and first is None:
                first = _stamp(clock())
            if validity is None or (not runs and not missing and not verdict):
                verdict = check_verdict(
                    checks,
                    clock() - started,
                    workflow_runs=runs,
                    first_wait=first_wait if first is None else math.inf,
                    timeout=math.inf,
                    early_failure=early_failure,
                )
            if verdict:
                if verdict == "infra" and validity is None:
                    reason = _infra_reason([*runs, *checks])
                if verdict == "no_signal" and validity is not None:
                    reason = "run_not_found"
                break
            if not (runs or checks) and first is None and (validity is None or not missing):
                limit = started + first_wait
            if active and detach_after:
                limit = started + detach_after
                if clock() >= limit:
                    verdict = "pending"
                    break
        except (APIError, OSError, HTTPException) as exc:
            errors += 1
            observed_empty = False
            if isinstance(exc, APIError) and exc.status == 404 and confirming:
                verdict, reason = "infra", "run_missing"
                break
            if (
                isinstance(exc, APIError)
                and not confirming
                and exc.status not in (0, 408, 429)
                and exc.status < 500
                and not isinstance(exc, RateLimitError)
            ):
                verdict, reason = "api_error", f"http_{exc.status}"
                break
            if idle_since is None and not isinstance(exc, RateLimitError):
                if outage is None:
                    outage = clock()
                limit = outage + timeout
            if isinstance(exc, RateLimitError) and exc.retry_at is not None:
                pause = max(pause, exc.retry_at - clock())
            if idle_since is None and detach_after:
                detach_at = started + detach_after
                if clock() >= detach_at or (
                    isinstance(exc, RateLimitError) and exc.retry_at is not None and exc.retry_at >= detach_at
                ):
                    sleep(max(0, detach_at - clock()))
                    verdict = "pending"
                    break
                limit = min(detach_at, limit if limit is not None else math.inf)
        except Exception:
            errors += 1
            verdict, reason = "api_error", "invalid_response"
            break
        if idle_since is not None:
            limit = min(limit if limit is not None else math.inf, idle_since + timeout)
        sleep(pause if limit is None else min(pause, max(0, limit - clock())))
    return verdict, reason, runs, checks, first, polls, errors


def _run_url(target, value, *, job=False):
    suffix = r"/job/\d+" if job else ""
    match = re.match(
        rf"^(https://github\.com/{re.escape(target)}/actions/runs/\d+{suffix})(?=[/?#]|$)", str(value), re.I
    )
    return match[1] if match else None


def _publish(
    task,
    workspace,
    workflow,
    target,
    run_id,
    branch,
    token,
    mapping,
    runner_stats,
    push_lock,
    deepen_on_rejection,
    clock,
    validity,
    sleep,
    push_record,
):
    workspace = Path(workspace).resolve()
    scratch = workspace.parent / f".noema-eval-{uuid4().hex}"
    scratch.mkdir()
    context = _repair_push_record.set(push_record) if validity is None else None
    try:
        _git(scratch, "check-ref-format", "refs/heads/" + branch, offline=True)
        sha = _candidate(scratch, workspace, task, workflow, run_id, mapping, runner_stats, validity is not None)
        with push_lock if push_lock is not None else nullcontext():
            start = clock()
            push_args = (scratch, target, sha, branch, token)
            if validity is not None:
                validity["save_push"](sha, start, branch)
                push_args += (True,)
            reason = _push(*push_args)
            deepened, deepen_seconds = False, 0
            if reason == "shallow_history" and deepen_on_rejection:
                begin_fetch = clock()
                try:
                    deepened = _deepen(scratch, task)
                except (WorkspaceError, OSError, ValueError):
                    deepened = False
                deepen_seconds = clock() - begin_fetch
                reason = _push(*push_args) if deepened else "deepen_failed"
            if validity is None and reason == "remote_rejected":
                sleep(3)
                reason = _push(*push_args)
            if validity is not None and validity.get("finish_push") is not None:
                validity["finish_push"](reason)
        return sha, start, reason, deepened, deepen_seconds
    finally:
        if context is not None:
            _repair_push_record.reset(context)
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
    detach_after=0,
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
    validate_polling(interval, timeout, first_wait, detach_after)
    token = role_token(token_env, forbidden=ADMIN_ENV) if token is None else token
    if not token:
        raise ValueError("Evaluation token required")
    if any(token in value for value in (branch, eval_repo)):
        raise ValueError("Credential in public evaluation metadata")
    if api is None:
        api = GitHubAPI(token, clock=clock, sleep=sleep)
    mapping = normalize_runner_map(DEFAULT_RUNNER_MAP if runner_map is None else runner_map)
    runner_stats = Counter()
    previous_runs = ()
    push_record = {}
    if validity is not None:
        validity = dict(validity, workflow_path=_workflow_path(task.workflow_path))
    if validity is not None and validity.get("resume_sha"):
        sha, start = validity["resume_sha"], validity["push_started"]
        previous_runs = tuple(dict(id=run_id, status="queued") for run_id in validity.get("run_ids", ()))
        reason, deepened, deepen_seconds = None, False, 0
    else:
        sha, start, reason, deepened, deepen_seconds = _publish(
            task,
            workspace,
            workflow_text,
            eval_repo,
            run_id,
            branch,
            token,
            mapping,
            runner_stats,
            push_lock,
            deepen_on_rejection,
            clock,
            validity,
            sleep,
            push_record,
        )
        if validity is not None and validity.get("after_push") is not None:
            validity["after_push"]()
    if reason:
        verdict = "api_error" if validity is not None and reason == "transport" else "push_rejected"
        snapshot = (verdict, reason, [], [], None, 0, 0)
        observed = _observation_record(api, eval_repo, token, clock, start, snapshot)
    else:
        observed = observe_commit(
            eval_repo,
            sha,
            token=token,
            api=api,
            clock=clock,
            sleep=sleep,
            interval=interval,
            timeout=timeout,
            first_wait=first_wait,
            early_failure=early_failure,
            detach_after=detach_after,
            start=start,
            previous_runs=previous_runs,
            reattach=bool(previous_runs),
            validity=validity,
        )
    return dict(
        observed,
        task_id=task.id,
        eval_repo=eval_repo,
        branch=branch,
        sha=sha,
        runner_map=mapping,
        runner_replacements=runner_stats["replacements"],
        runner_unresolved=runner_stats["unresolved"],
        push_started=_stamp(start),
        deepened=deepened,
        deepen_seconds=deepen_seconds,
        **push_record,
    )


def observe_commit(
    eval_repo,
    sha,
    *,
    token,
    api=None,
    interval=30,
    timeout=3600,
    first_wait=300,
    early_failure=False,
    detach_after=0,
    previous_runs=(),
    reattach=False,
    clock=time.time,
    sleep=time.sleep,
    start=None,
    validity=None,
):
    """Observe an existing commit using only GET requests, without a checkout or push."""
    eval_repo = repository(eval_repo)
    validate_polling(interval, timeout, first_wait, detach_after)
    if not re.fullmatch(r"[a-fA-F0-9]{40}", sha):
        raise ValueError("Invalid observation commit SHA")
    if api is None:
        api = GitHubAPI(token, clock=clock, sleep=sleep)
    if start is None and not reattach:
        start = clock()
    state = None if validity is None else dict(validity, queued_seconds=0)
    snapshot = _observe(
        api,
        eval_repo,
        sha,
        clock,
        sleep,
        interval,
        timeout,
        first_wait,
        early_failure,
        detach_after=detach_after,
        previous_runs=previous_runs,
        reattach=reattach,
        validity=state,
    )
    return _observation_record(api, eval_repo, token, clock, start, snapshot, reattach=reattach, validity=state)


def _observation_record(api, eval_repo, token, clock, start, snapshot, *, reattach=False, validity=None):
    verdict, reason, runs, checks, first, polls, errors = snapshot
    end = clock()
    encoded = base64.b64encode(f"x-access-token:{token}".encode()).decode("ascii")

    def safe(value):
        return str(value).replace(encoded, "[REDACTED]").replace(token, "[REDACTED]") if value is not None else None

    public = [{k: safe(c.get(k)) for k in ("name", "status", "conclusion")} for c in checks]
    workflows = [
        dict(
            id=r.get("id") if isinstance(r.get("id"), int) else safe(r.get("id")),
            status=safe(r.get("status")),
            conclusion=safe(r.get("conclusion")),
            html_url=safe(_run_url(eval_repo, r.get("html_url"))),
            created_at=safe(r.get("created_at")),
            run_started_at=safe(r.get("run_started_at")),
            updated_at=safe(r.get("updated_at")),
        )
        for r in runs
    ]
    urls = [r["html_url"] for r in workflows] + [safe(_run_url(eval_repo, c.get("details_url"))) for c in checks]
    jobs = None
    job_errors = 0

    def job_record(job):
        step = min(
            (s for s in job.get("steps", []) if s.get("conclusion") in {"failure", "timed_out"}),
            key=lambda s: s.get("number", math.inf),
            default={},
        )
        record = dict(
            id=job.get("id") if isinstance(job.get("id"), int) else safe(job.get("id")),
            html_url=safe(_run_url(eval_repo, job.get("html_url"), job=True)),
            name=safe(job["name"]),
            status=safe(job["status"]),
            conclusion=safe(job.get("conclusion")),
            failed_step=safe(step.get("name")),
            failed_step_number=step.get("number"),
            labels=[safe(label) for label in job.get("labels", [])],
            created_at=safe(job.get("created_at")),
            started_at=safe(job.get("started_at")),
            completed_at=safe(job.get("completed_at")),
        )
        if validity is not None:
            record.update(
                run_id=job.get("run_id"),
                failed_steps=[
                    safe(step["name"])
                    for step in job.get("steps", [])
                    if step.get("conclusion") == "failure" and isinstance(step.get("name"), str)
                ],
            )
        return record

    if validity is not None:
        if validity.get("jobs") is not None:
            jobs = [job_record(job) for job in validity["jobs"]]
        elif runs:
            job_errors = 1
    elif runs:
        try:
            jobs = []
            job_deadline = clock() + 60
            for run in runs:
                run_number = int(run["id"])
                jobs.extend(job_record(job) for job in _read_jobs(api, eval_repo, run_number, job_deadline))
        except APIError as exc:
            jobs, job_errors = None, 1
            if exc.status == 404:
                try:
                    _read_run(api, eval_repo, str(run_number), job_deadline)
                except APIError as confirmation:
                    if confirmation.status == 404:
                        verdict, reason = "infra", "run_missing"
                except (ValueError, TypeError, OSError, HTTPException):
                    pass
        except Exception:
            jobs, job_errors = None, 1
    completed = bool(runs) and all(r.get("status") == "completed" for r in runs)
    if (
        (verdict in {"failed", "infra", "passed", "no_signal"} or (verdict == "timeout" and completed))
        and reason != "run_missing"
        and validity is None
    ):
        if any(r.get("conclusion") == "failure" for r in [*checks, *(jobs or [])]):
            verdict, reason = "failed", None
        elif completed:
            reason = _infra_reason([*runs, *checks, *(jobs or [])])
            if reason:
                verdict = "infra"
    if reattach:
        ended = elapsed = None
        if completed and start is not None and reason != "run_missing":
            updates = [(timestamp_seconds(r["updated_at"]), r["updated_at"]) for r in workflows]
            if all(seconds is not None for seconds, _ in updates):
                last, ended = max(updates)
                elapsed = last - start
    else:
        ended, elapsed = _stamp(end), end - start
    result = dict(
        verdict=verdict,
        reason=reason,
        conclusions=dict(Counter(c["conclusion"] or "pending" for c in public)),
        checks=public,
        workflow_runs=workflows,
        jobs=jobs,
        job_errors=job_errors,
        runner_labels=sorted({label for j in jobs or [] for label in j["labels"]}),
        first_check=first,
        ended=ended,
        elapsed_seconds=elapsed,
        polls=polls,
        poll_errors=errors,
        actions_url=next((url for url in urls if url), None),
    )
    if validity is not None:
        result["queued_seconds"] = validity["queued_seconds"]
    return result
