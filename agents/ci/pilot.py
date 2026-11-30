"""Development-only pilot for replaying reference repairs in disposable evaluation checkouts."""

import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
from statistics import median, NormalDist
from threading import Event, Lock
import time
from uuid import uuid4

from .github_api import ADMIN_ENV, DEFAULT_ORG, EVAL_ENV, component, repository, role_token
from .outer_loop import (
    DEFAULT_RUNNER_MAP,
    _history_url,
    normalize_runner_map,
    observe_commit,
    rewrite_trigger,
    run_outer_loop,
    timestamp_seconds,
    validate_polling,
)
from .redact import redact_text
from .task import read_tasks
from .workspace import (
    CHECKOUT_TIMEOUT,
    HostFidelityError,
    WorkspaceTimeoutError,
    _git,
    _remove_readonly,
    checkout_workspace,
)


OUTER_VERDICTS = (
    "passed",
    "failed",
    "no_signal",
    "timeout",
    "push_rejected",
    "api_error",
    "infra",
    "pending",
)
VERDICTS = (
    *OUTER_VERDICTS,
    "apply_failed",
    "checkout_failed",
    "reference_unavailable",
    "error",
)
ENVIRONMENT_ERRORS = {
    "checkout_failed",
    "push_rejected",
    "api_error",
    "infra",
    "reference_unavailable",
    "error",
}
PREFLIGHT_STATUSES = ("ok", "apply_failed", "checkout_failed", "reference_unavailable", "error")
_OUTER_FIELDS = (
    "verdict",
    "reason",
    "eval_repo",
    "branch",
    "sha",
    "push_started",
    "first_check",
    "ended",
    "elapsed_seconds",
    "polls",
    "poll_errors",
    "deepened",
    "deepen_seconds",
    "actions_url",
    "runner_map",
    "runner_replacements",
    "runner_unresolved",
    "runner_labels",
    "conclusions",
    "job_errors",
)


def _dev_index(tasks):
    index = {}
    used = set()
    for task in tasks:
        if task.split != "dev":
            raise ValueError("The pilot accepts only development tasks")
        component(task.id)
        repository(task.repo)
        folded = task.id.casefold()
        if folded in used:
            raise ValueError("Duplicate task ID")
        used.add(folded)
        index[task.id] = task
    return index


def sample_tasks(tasks, count, seed):
    index = _dev_index(tasks)
    if not 0 <= count <= len(index):
        raise ValueError("Sample count must be between zero and the number of development tasks")
    groups = defaultdict(list)
    for key in sorted(index):
        groups[index[key].repo.split("/")[1].casefold()].append(key)
    rng = random.Random(seed)
    first = [rng.choice(groups[name]) for name in sorted(groups)]
    if count <= len(first):
        return rng.sample(first, count)
    remaining = sorted(index.keys() - set(first))
    return first + rng.sample(remaining, count - len(first))


def _artifact(root, directory, task_id, suffix):
    base = root.resolve() / directory
    path = base / (component(task_id) + suffix)
    if path.resolve() != path:
        raise ValueError("Invalid evaluation artifact location")
    return path


def _read_patch(task, root):
    if task.split != "dev":
        raise ValueError("Reference repairs require a development task")
    reference = json.loads(_artifact(root, "oracle", task.id, ".json").read_text(encoding="utf-8"))
    patch = reference["diff"]
    if not isinstance(patch, str):
        raise ValueError("Invalid reference patch format")
    return patch, reference.get("changed_files")


def _reference(task, root, owned, row):
    patch, listed = _read_patch(task, root)
    if isinstance(listed, list) and all(isinstance(p, str) for p in listed):
        # Preserve the importer's aggregate when Git cannot parse a malformed diff.
        row.update(
            reference_file_count=len(set(listed)),
            reference_touches_workflows=any(
                p.removeprefix("./").startswith(".github/workflows/") for p in listed
            ),
        )
    # numstat parses the patch without applying it. Do not discover an enclosing
    # repository: a worktree prefix would silently filter the reported paths.
    result = _git(
        owned,
        "apply",
        "--numstat",
        "-z",
        "-",
        binary=True,
        offline=True,
        ok=None,
        input_data=patch.encode("utf-8"),
        extra_env={"GIT_CEILING_DIRECTORIES": str(owned.parent)},
    )
    if result.returncode == 0:
        paths = {record.split(b"\t", 2)[2] for record in result.stdout.split(b"\0") if record}
        # Git reports the destination for a rename; moving a workflow out also changes it.
        renamed_out = re.search(r'^rename from "?\.github/workflows/', patch, re.M) is not None
        row.update(
            reference_file_count=len(paths),
            reference_touches_workflows=renamed_out
            or any(p.startswith(b".github/workflows/") for p in paths),
        )
    return patch


def _apply_reference(patch, work, *, check_only=False):
    commands = [("--check",)]
    if not check_only:
        commands.append(())
    for options in commands:
        result = _git(
            work,
            "apply",
            "--index",
            "--whitespace=nowarn",
            *options,
            "-",
            offline=True,
            binary=True,
            input_data=patch.encode("utf-8"),
            ok=None,
        )
        if result.returncode:
            # Git can quote filenames and entire hunks. Retain only its diagnostic category.
            diagnostics = result.stderr.lower()
            for marker in (
                b"patch does not apply",
                b"patch failed",
                b"corrupt patch",
                b"no valid patches",
                b"does not exist",
                b"already exists",
                b"invalid path",
                b"does not match index",
            ):
                if marker in diagnostics:
                    return f"git apply exited {result.returncode}: {marker.decode()}"
            return f"git apply exited {result.returncode}: could not apply the reference patch"
    return None


def _safe(value, token):
    if isinstance(value, str):
        if token:
            encoded = base64.b64encode(("x-access-token:" + token).encode()).decode("ascii")
            value = value.replace(encoded, "[REDACTED]").replace(token, "[REDACTED]")
        return redact_text(value)[0]
    if isinstance(value, list):
        return [_safe(v, token) for v in value]
    if isinstance(value, dict):
        result = {k: _safe(v, token) for k, v in value.items()}
        if isinstance(result.get("message"), str):
            result["message"] = result["message"][:500]
        return result
    return value


def _error(exc, patch=""):
    # Diagnostics are single-line summaries; never copy command output or patch bodies.
    message = str(exc).partition("\n")[0].strip()
    if patch and any(
        s and s in message
        for line in patch.splitlines()
        for s in (line.strip(), line[1:].strip() if line.startswith(("+", "-", " ")) else "")
    ):
        message = "Diagnostic contained reference patch text"
    return dict(verdict="error", error_type=type(exc).__name__, message=message or type(exc).__name__)


def _checkout_error(exc):
    result = dict(_error(exc), verdict="checkout_failed", reason="other")
    if isinstance(exc, HostFidelityError):
        result.update(reason="host_fidelity", reasons=exc.reasons)
    elif isinstance(exc, WorkspaceTimeoutError):
        result["reason"] = "timeout"
    return result


def _references(reference):
    if reference not in ("patch", "commit", "both"):
        raise ValueError("Invalid reference selection")
    return ("patch", "commit") if reference == "both" else (reference,)


def _prepare(task, root, owned, row, checkout_timeout, reference):
    failure = None
    start = time.monotonic()
    try:
        checkout_workspace(task, owned / "checkout", timeout=checkout_timeout)
    except Exception as exc:
        failure = _checkout_error(exc)
    if "checkout_seconds" in row:
        row["checkout_seconds"] = time.monotonic() - start
    patch = patch_error = None
    if "patch" in _references(reference):
        try:
            patch = _reference(task, root, owned, row)
        except Exception as exc:
            patch_error = dict(
                verdict="error", error_type=type(exc).__name__, message="Reference patch unavailable"
            )
    return patch, patch_error, failure


def _fetch_fix(task, work, row, timeout, *, validity_only=False):
    if task.split != "dev" and not (validity_only and task.split == "test"):
        raise ValueError("Reference commits require a development task")
    fix = task.reference_fix_sha
    row.update(commit_available=False, commit_file_count=None, commit_touches_workflows=None)
    try:
        fetch = _git(
            work,
            "fetch",
            "--depth=1",
            "--no-tags",
            "--no-recurse-submodules",
            "--no-write-fetch-head",
            "--",
            _history_url(task),
            fix,
            timeout=timeout,
            ok=None,
        )
        if fetch.returncode:
            if validity_only and re.search(
                r"could not resolve|failed to connect|connection (?:reset|timed out)|"
                r"returned error: (?:408|429|5\d\d)|early eof|remote end hung up",
                fetch.stderr.lower(),
            ):
                return dict(verdict="api_error", reason="reference_transport")
            return dict(verdict="reference_unavailable", message="Reference commit fetch failed")
    except (OSError, RuntimeError) as exc:
        if validity_only and isinstance(exc, (WorkspaceTimeoutError, TimeoutError)):
            return dict(verdict="timeout", reason="reference_fetch")
        return dict(
            verdict="reference_unavailable",
            error_type=type(exc).__name__,
            message="Reference commit fetch failed",
        )
    row["commit_available"] = True
    if validity_only:
        return None
    paths = _git(
        work,
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--name-only",
        "-z",
        task.failed_sha,
        fix,
        "--",
        offline=True,
        binary=True,
    ).stdout.split(b"\0")[:-1]
    row.update(
        commit_file_count=len(paths),
        commit_touches_workflows=any(p.startswith(b".github/workflows/") for p in paths),
    )
    return None


def _restore(work, sha):
    _git(work, "restore", "--source=" + sha, "--staged", "--worktree", "--", ".", offline=True)


def _materialize_validity_fix(task, work, timeout):
    failure = _fetch_fix(task, work, {}, timeout, validity_only=True)
    if failure is None:
        _restore(work, task.reference_fix_sha)
    return failure


def _compare_patch(task, work, patch):
    # Construct only a private index tree; the checked-out files and HEAD stay at failure.
    env = {"GIT_INDEX_FILE": str(work.parent / "comparison.index")}

    def git(*args, **kw):
        return _git(work, *args, extra_env=env, offline=True, **kw)

    git("read-tree", task.failed_sha)
    git("apply", "--cached", "--whitespace=nowarn", "-", input_data=patch.encode(), binary=True)
    tree = git("write-tree").stdout.strip()
    paths = git(
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--no-renames",
        "--name-only",
        "-z",
        tree,
        task.reference_fix_sha,
        "--",
        ".",
        ":(exclude).github/workflows/**",
        binary=True,
    ).stdout
    return paths.count(b"\0")


def _evaluate(
    task,
    target,
    work,
    root,
    attempt,
    baseline,
    lock,
    token,
    org,
    patch,
    polling,
    reference,
    patch_error,
    row,
    checkout_timeout,
):
    workflow = _artifact(root, "workflows", task.id, ".yml").read_bytes().decode("utf-8")

    sensitive = {
        line[1:].strip()
        for line in (patch or "").splitlines()
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---")) and line[1:].strip()
    }

    def arm(label):
        try:
            outer = run_outer_loop(
                task,
                work,
                workflow,
                target,
                f"{attempt}-{label}",
                org=org,
                token=token,
                push_lock=lock,
                **polling,
            )
            if outer["verdict"] not in OUTER_VERDICTS:
                raise ValueError("Unexpected outer-loop verdict")
            result = {k: outer[k] for k in _OUTER_FIELDS if k in outer}
            for key, fields in (
                ("checks", ("name", "status", "conclusion")),
                (
                    "workflow_runs",
                    ("id", "status", "conclusion", "html_url", "created_at", "run_started_at", "updated_at"),
                ),
                (
                    "jobs",
                    (
                        "name",
                        "status",
                        "conclusion",
                        "failed_step",
                        "failed_step_number",
                        "labels",
                        "created_at",
                        "started_at",
                        "completed_at",
                    ),
                ),
            ):
                items = outer.get(key)
                result[key] = None if items is None else [{f: item.get(f) for f in fields} for item in items]
                if sensitive:
                    for item in result[key] or []:
                        for f in ("name", "failed_step"):
                            value = item.get(f)
                            if value and any(s == value or (len(s) >= 8 and s in value) for s in sensitive):
                                item[f] = "[REDACTED]"
            return result
        except Exception as exc:
            return _error(exc, patch or "")

    arms = {}
    applied = False
    if "patch" in _references(reference):
        try:
            failure = None if patch_error else _apply_reference(patch, work)
            applied = not patch_error and not failure
            arms["patch"] = patch_error or (
                dict(verdict="apply_failed", message=failure) if failure else arm("repair")
            )
        except Exception as exc:
            arms["patch"] = _error(exc, patch or "")
        arms["patch"]["patch_applied"] = applied
    if "commit" in _references(reference):
        try:
            failure = _fetch_fix(task, work, row, checkout_timeout)
            if not failure:
                _restore(work, task.reference_fix_sha)
            arms["commit"] = failure or arm("commit")
        except Exception as exc:
            arms["commit"] = dict(
                verdict="error", error_type=type(exc).__name__, message="Cannot materialize reference commit"
            )
    main = arms.get("commit", arms.get("patch"))
    if baseline and (reference != "patch" or applied):
        try:
            _restore(work, task.failed_sha)
            arms["baseline"] = arm("baseline")
        except Exception as exc:
            arms["baseline"] = _error(exc, patch or "")
    result = dict(main, arms=arms)
    if "baseline" in arms:
        result["baseline"] = arms["baseline"]
    return result


@contextmanager
def _batch_lock(path):
    """Serialize batch processes; the OS releases the advisory lock even on process exit."""
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError("Another pilot is writing this result directory") from exc
        else:
            import fcntl

            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("Another pilot is writing this result directory") from exc
        yield


def _append_row(path, row):
    with path.open("ab") as out:
        out.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
        out.flush()
        os.fsync(out.fileno())


def _latest(path, *, recover=False, field="verdict", choices=None, live=False):
    latest = {}
    with path.open("a+b" if recover else "rb") as stream:
        stream.seek(0)
        for number, raw in enumerate(iter(stream.readline, b""), 1):
            if live and not raw.endswith(b"\n"):
                break
            try:
                row = json.loads(raw)
            except (ValueError, UnicodeError):
                if recover and not raw.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(raw))
                    break
                raise ValueError(f"Invalid pilot result on line {number}") from None
            allowed = choices if choices is not None else (VERDICTS if field == "verdict" else PREFLIGHT_STATUSES)
            if row.get(field) not in allowed:
                raise ValueError(f"Invalid pilot {field} on line {number}")
            latest[row["task_id"]] = row
            if recover and not raw.endswith(b"\n"):
                stream.write(b"\n")
    return latest


def _cohort(path, selected):
    companion = path.with_suffix(".sample.json")
    requested = {t.id: t.repo for t in selected}
    if companion.exists():
        if json.loads(companion.read_text(encoding="utf-8")) != requested:
            raise ValueError("Result directory belongs to a different sample")
    else:
        temp = companion.with_name(f".{companion.name}.{uuid4().hex}.tmp")
        try:
            temp.write_text(json.dumps(requested, ensure_ascii=False), encoding="utf-8")
            temp.replace(companion)
        finally:
            temp.unlink(missing_ok=True)


def _select_batch(task_ids, root, workers, checkout_timeout):
    if workers < 1 or not math.isfinite(checkout_timeout) or checkout_timeout <= 0:
        raise ValueError("Invalid worker count or checkout timeout")
    index = _dev_index(read_tasks(root / "tasks/dev.jsonl"))
    ids = list(dict.fromkeys(task_ids))
    if set(ids) - index.keys():
        raise ValueError("Sample contains a task outside the development manifest")
    return [index[key] for key in ids]


def _work_root(root, workspace_root):
    path = Path(workspace_root).resolve() if workspace_root is not None else root.parent / "pilot-workspaces"
    runtime_root = Path(__file__).resolve().parents[2]
    inside_other_checkout = any(
        (p / ".git").exists() and not root.is_relative_to(p) and not runtime_root.is_relative_to(p)
        for p in (path, *path.parents)
    )
    if inside_other_checkout or path.is_relative_to(root) or path.is_relative_to(root.parent / "workspaces"):
        raise ValueError("Use a separate pilot workspace root")
    return path


def _dispatch(
    pending,
    prior,
    size,
    workspace_root,
    path,
    workers,
    operation,
    *,
    field,
    token=None,
    baseline=False,
    reference="both",
    runner_map=None,
):
    """Write each completed row durably before removing its private workspace."""
    counts = Counter(row[field] for row in prior.values())
    touched = sum(row.get("reference_touches_workflows") is True for row in prior.values())
    if not pending:
        return counts, touched
    workspace_root.mkdir(parents=True, exist_ok=True)
    write_lock = Lock()
    finished = 0

    def process(task):
        nonlocal finished, touched
        attempt = uuid4().hex
        owned = workspace_root / attempt
        created = False
        row = dict(
            task_id=task.id,
            repo=task.repo,
            reference=reference,
            reference_file_count=None,
            reference_touches_workflows=None,
        )
        if field == "status":
            row.update(
                checkout_seconds=None,
                workflow_rewritable=None,
                commit_available=None,
                commit_file_count=None,
                commit_touches_workflows=None,
                outside_workflows_equal=None,
                outside_workflows_file_count=None,
            )
        else:
            row.update(attempt=attempt, sample_size=size, with_baseline=baseline, runner_map=runner_map)
        try:
            try:
                owned.mkdir()
                created = True
                result = operation(task, owned, attempt, row)
            except Exception as exc:
                result = (
                    _error(exc)
                    if field == "verdict"
                    else dict(
                        verdict="error", error_type=type(exc).__name__, message="Preflight inspection failed"
                    )
                )
            if field == "verdict" and "arms" not in result:
                result["arms"] = {name: dict(result) for name in _references(reference)}
            row[field] = result.pop("verdict")
            row.update(result)
            if "patch" in _references(reference):
                row["patch_file_count"] = row["reference_file_count"]
                row["patch_touches_workflows"] = row["reference_touches_workflows"]
            if "commit" in _references(reference):
                row["reference_file_count"] = row.get("commit_file_count")
                row["reference_touches_workflows"] = row.get("commit_touches_workflows")
            if field == "verdict":
                row["runner_labels"] = sorted(
                    {label for arm in row["arms"].values() for label in arm.get("runner_labels", [])}
                )
            row = _safe(row, token)
            with write_lock:
                _append_row(path, row)
                if task.id in prior:
                    counts.subtract([prior[task.id][field]])
                    touched -= int(prior[task.id].get("reference_touches_workflows") is True)
                counts.update([row[field]])
                touched += int(row["reference_touches_workflows"] is True)
                finished += 1
                print(
                    f"Sample {sum(counts.values())}/{size} (attempt {finished}/{len(pending)}) {dict(+counts)}",
                    flush=True,
                )
        finally:
            if created:
                if os.name == "nt":
                    shutil.rmtree(owned, onerror=_remove_readonly)
                else:
                    shutil.rmtree(owned)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(process, pending):
            pass
    return counts, touched


def preflight(
    task_ids,
    import_dir,
    workspace_root,
    out,
    *,
    workers=4,
    checkout_timeout=CHECKOUT_TIMEOUT,
    reference="both",
):
    """Check development references without applying them, loading credentials or publishing commits."""
    root, path = Path(import_dir).resolve(), Path(out)
    modes = _references(reference)
    selected = _select_batch(task_ids, root, workers, checkout_timeout)
    workspace_root = _work_root(root, workspace_root)

    def inspect(task, owned, _attempt, row):
        workflow_error = None
        try:
            workflow = _artifact(root, "workflows", task.id, ".yml").read_bytes().decode("utf-8")
            rewrite_trigger(workflow)
            row["workflow_rewritable"] = True
        except (OSError, ValueError) as exc:
            row["workflow_rewritable"] = False
            workflow_error = dict(
                verdict="error",
                error_type=type(exc).__name__,
                message="Workflow snapshot cannot be rewritten",
            )
        patch, patch_error, failure = _prepare(task, root, owned, row, checkout_timeout, reference)
        work = owned / "checkout"
        if failure is not None:
            failure["message"] = "Could not check out the failed commit"
            if "reasons" in failure:
                failure["reasons"] = [
                    dict(kind=r["kind"], example_count=len(r["paths"])) for r in failure["reasons"]
                ]
            return failure
        arms = {}
        if "patch" in modes:
            msg = None if patch_error else _apply_reference(patch, work, check_only=True)
            arms["patch"] = patch_error or (
                dict(verdict="apply_failed", message=msg) if msg else dict(verdict="ok")
            )
        if "commit" in modes:
            arms["commit"] = _fetch_fix(task, work, row, checkout_timeout) or dict(verdict="ok")
        if reference == "both" and all(arm["verdict"] == "ok" for arm in arms.values()):
            n = _compare_patch(task, work, patch)
            row.update(outside_workflows_equal=n == 0, outside_workflows_file_count=n)
        main = arms.get("commit", arms.get("patch"))
        return dict((workflow_error if main["verdict"] == "ok" and workflow_error else main), arms=arms)

    path.parent.mkdir(parents=True, exist_ok=True)
    with _batch_lock(path.with_name(path.name + ".lock")):
        recorded = _latest(path, recover=True, field="status")
        prior = {t.id: recorded[t.id] for t in selected if t.id in recorded}
        pending = [
            t for t in selected if t.id not in prior or prior[t.id].get("reference", "patch") != reference
        ]
        counts, touched = _dispatch(
            pending,
            prior,
            len(selected),
            workspace_root,
            path,
            workers,
            inspect,
            field="status",
            reference=reference,
        )
        print(
            "Preflight "
            + ", ".join(f"{s}={counts[s]}" for s in PREFLIGHT_STATUSES)
            + f", touches_workflows={touched}"
        )
    return path


_PENDING_RETRY_HINT = "Use pilot reattach to observe a pending arm without a new push"


def _retry_choice(value):
    if value == "pending":
        raise argparse.ArgumentTypeError(_PENDING_RETRY_HINT)
    return value


def run_pilot(
    task_ids,
    import_dir,
    plan,
    workspace_root,
    results_dir,
    *,
    workers=4,
    with_baseline=False,
    retry=(),
    token_env=EVAL_ENV,
    org=DEFAULT_ORG,
    checkout_timeout=CHECKOUT_TIMEOUT,
    interval=30,
    timeout=3600,
    first_wait=300,
    early_failure=False,
    detach_after=0,
    reference="both",
    runner_map=None,
):
    """Append one durable row per attempt. A retry filter selects only matching latest results."""
    if "pending" in retry:
        raise ValueError(_PENDING_RETRY_HINT)
    if set(retry) - set(VERDICTS):
        raise ValueError("Invalid retry filter")
    root = Path(import_dir).resolve()
    selected = _select_batch(task_ids, root, workers, checkout_timeout)
    _references(reference)
    polling = dict(interval=interval, timeout=timeout, first_wait=first_wait, detach_after=detach_after)
    validate_polling(**polling)
    mapping_rules = normalize_runner_map(DEFAULT_RUNNER_MAP if runner_map is None else runner_map)
    polling.update(early_failure=early_failure, runner_map=mapping_rules)
    if component(org).casefold() != plan["org"].casefold():
        raise ValueError("Fork plan organisation mismatch")
    targets = {}
    for fork in plan["forks"]:
        target = repository(fork["target"])
        if target.split("/")[0].casefold() != org.casefold():
            raise ValueError("Fork plan target outside the evaluation organisation")
        for item in fork["tasks"]:
            if item["task_id"] in targets:
                raise ValueError("Duplicate fork mapping")
            targets[item["task_id"]] = (item["repo"], target, fork["state"])

    workspace_root = _work_root(root, workspace_root)
    results_dir = Path(results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "results.jsonl"
    with _batch_lock(results_dir / ".pilot.lock"):
        token = role_token(token_env, forbidden=ADMIN_ENV)
        if token and any(token in field for task in selected for field in (task.id, task.repo)):
            raise ValueError("Credential in public pilot metadata")
        prior = _latest(path, recover=True)
        if prior.keys() - {t.id for t in selected}:
            raise ValueError("Existing results include tasks outside the sample")
        _cohort(path, selected)
        pending = [
            t
            for t in selected
            if (
                prior.get(t.id, {}).get("verdict") in retry
                if retry
                else t.id not in prior or prior[t.id].get("reference", "patch") != reference
            )
        ]
        if not pending:
            return path
        if not token:
            raise ValueError("Evaluation token required")
        locks = {target.casefold(): Lock() for _, target, _ in targets.values()}

        def evaluate(task, owned, attempt, row):
            mapping = targets.get(task.id)
            if (
                not mapping
                or mapping[0].casefold() != task.repo.casefold()
                or mapping[2] not in ("ready", "missing")
            ):
                if reference != "commit":
                    _reference(task, root, owned, row)
                raise ValueError("No usable fork mapping for this task")
            patch, patch_error, failure = _prepare(task, root, owned, row, checkout_timeout, reference)
            if failure is not None:
                return failure
            target = mapping[1]
            return _evaluate(
                task,
                target,
                owned / "checkout",
                root,
                attempt,
                with_baseline,
                locks[target.casefold()],
                token,
                org,
                patch,
                polling,
                reference,
                patch_error,
                row,
                checkout_timeout,
            )

        _dispatch(
            pending,
            prior,
            len(selected),
            workspace_root,
            path,
            workers,
            evaluate,
            field="verdict",
            token=token,
            baseline=with_baseline,
            reference=reference,
            runner_map=mapping_rules,
        )
    return path


def _proportion(passed, total):
    if not total:
        return dict(passed=passed, total=0, rate=None, wilson95=None)
    z = NormalDist().inv_cdf(0.975)
    p = passed / total
    scale = 1 + z * z / total
    center = (p + z * z / (2 * total)) / scale
    radius = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / scale
    return dict(
        passed=passed,
        total=total,
        rate=p,
        wilson95=[
            0.0 if not passed else max(0.0, center - radius),
            1.0 if passed == total else min(1.0, center + radius),
        ],
    )


def _timestamp(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _report_url(value):
    if not isinstance(value, str):
        return None
    match = re.match(
        r"^(https://github\.com/[\w.-]+/[\w.-]+/actions/runs/\d+)(?=[/?#]|$)", value, re.ASCII | re.I
    )
    return match[1] if match else None


def _result_arms(row):
    if "arms" in row:
        arms = dict(row["arms"])
    else:
        fields = (*_OUTER_FIELDS, "checks", "jobs", "workflow_runs", "error_type", "message")
        arms = {"patch": {k: row[k] for k in fields if k in row}} if row.get("verdict") else {}
    if row.get("baseline"):
        arms.setdefault("baseline", row["baseline"])
    return arms


def _keep_redactions(old, update):
    # A reattachment has no reference patch. If a field was masked previously,
    # only already-public values can be identified safely across reordered jobs.
    for key, fields in (("checks", ("name",)), ("jobs", ("name", "failed_step"))):
        for field in fields:
            known = {item.get(field) for item in old.get(key) or []}
            if "[REDACTED]" in known:
                for item in update.get(key) or []:
                    if item.get(field) is not None and item[field] not in known:
                        item[field] = "[REDACTED]"


def reattach(results_dir, *, verdicts=None, workers=4, interval=30, token_env=EVAL_ENV):
    """Append fresh observations for selected arms of the latest durable attempts."""
    if workers < 1 or not math.isfinite(interval) or interval <= 0:
        raise ValueError("Invalid worker count or polling interval")
    selected = set(verdicts or ("timeout", "pending"))
    if selected - set(VERDICTS):
        raise ValueError("Invalid reattachment verdict")
    path = Path(results_dir) / "results.jsonl"
    if not path.is_file():
        raise ValueError("Pilot result file does not exist")
    with _batch_lock(path.parent / ".pilot.lock"):
        latest = _latest(path, recover=True)
        work = []
        for row in latest.values():
            arms = _result_arms(row)
            names = [name for name, arm in arms.items() if arm["verdict"] in selected]
            if names:
                work.append((row, arms, names))
        if not work:
            return path
        token = role_token(token_env, forbidden=ADMIN_ENV)
        if not token:
            raise ValueError("Evaluation token required")
        stopped = Event()
        write_lock = Lock()

        def wait(seconds):
            if stopped.wait(seconds):
                raise InterruptedError("Reattachment interrupted")

        def refresh(row, arms, names):
            for name in names:
                if stopped.is_set():
                    return
                old = arms[name]
                if not old.get("sha") or not old.get("eval_repo"):
                    raise ValueError(f"No recorded commit identity for {row['task_id']} ({name})")
                start = timestamp_seconds(old.get("push_started"))
                update = observe_commit(
                    old["eval_repo"],
                    old["sha"],
                    token=token,
                    interval=interval,
                    previous_runs=old.get("workflow_runs") or (),
                    reattach=True,
                    start=start,
                    sleep=wait,
                )
                if old.get("first_check"):
                    update["first_check"] = old["first_check"]
                for field in ("polls", "poll_errors"):
                    update[field] = update.get(field, 0) + old.get(field, 0)
                _keep_redactions(old, update)
                arms[name] = dict(old, **_safe(update, token))
            primary = arms["commit"] if "commit" in arms else arms["patch"]
            fresh = {**row, **primary, "arms": arms, "reattached": names, "reattached_from": row["verdict"]}
            if "baseline" in arms:
                fresh["baseline"] = arms["baseline"]
            fresh["runner_labels"] = sorted(
                {label for arm in arms.values() for label in arm.get("runner_labels", [])}
            )
            with write_lock:
                _append_row(path, fresh)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(refresh, *item) for item in work]
            try:
                for future in as_completed(futures):
                    future.result()
            finally:
                stopped.set()
    return path


def _job_comparison(originals, arm, mapping, *, validity=False, complete=True):
    states = {}
    jobs = arm.get("jobs") if arm else None
    named_jobs = [job for job in jobs or [] if job["name"] != "[REDACTED]"]
    unmatched = "unknown" if not complete or jobs is None or len(named_jobs) != len(jobs) else "missing"
    for original in originals:
        name = original["job_name"]
        expected = name
        if mapping:
            pattern = "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True))
            expected = re.sub(
                r"(?<![\w.-])(?:" + pattern + r")(?![\w.-])",
                lambda m: mapping[m[0].casefold()],
                name,
                flags=re.I,
            )
        matches = [j for j in named_jobs if j["name"] == expected]
        if validity and expected != name:
            matches.extend(j for j in named_jobs if j["name"] == name)
        elif not matches and expected != name:
            matches = [j for j in named_jobs if j["name"] == name]
        if not matches:
            states[name] = unmatched
            continue
        outcomes = set()
        for job in matches:
            conclusion = job.get("conclusion")
            if job.get("status") != "completed":
                outcomes.add("unknown")
            elif conclusion == "success":
                outcomes.add("passes")
            elif conclusion in {"failure", "timed_out"}:
                step = job.get("failed_step")
                if validity and not original["steps"]:
                    outcomes.add("reproduced")
                elif step and step != "[REDACTED]" and original["steps"]:
                    outcomes.add("reproduced" if step in original["steps"] else "fails_elsewhere")
                else:
                    outcomes.add("unknown")
            else:
                outcomes.add("unknown")
        if validity and "reproduced" in outcomes:
            states[name] = "reproduced"
        else:
            states[name] = outcomes.pop() if len(outcomes) == 1 else "unknown"
    return states


def _all_jobs(states, expected):
    if not states:
        return None
    if any(v not in (expected, "unknown") for v in states.values()):
        return False
    return None if "unknown" in states.values() else True


def _timing_stats(values):
    ordered = sorted(values)
    return dict(
        median=median(ordered) if ordered else None,
        p90=ordered[math.ceil(0.9 * len(ordered)) - 1] if ordered else None,
        maximum=ordered[-1] if ordered else None,
    )


def summarize(path, tasks=None):
    rows = _latest(path)
    original = _dev_index(read_tasks(tasks)) if tasks is not None else {}
    companion = path.with_suffix(".sample.json")
    cohort = (
        json.loads(companion.read_text(encoding="utf-8"))
        if companion.exists()
        else {k: r["repo"] for k, r in rows.items()}
    )
    n = max([len(cohort), *(r.get("sample_size", 0) for r in rows.values())])
    if tasks is not None and cohort.keys() - original.keys():
        raise ValueError("Sample contains a task outside the development manifest")
    if rows.keys() - cohort.keys():
        raise ValueError("Result file contains tasks outside the recorded sample")
    counts = {key: 0 for key in VERDICTS}
    by_workflow = {group: dict.fromkeys(VERDICTS, 0) for group in ("yes", "no", "unknown")}
    times, first, details, pairs = [], [], [], Counter()
    longest_job_times = []
    deepened = 0
    reproduction, runner_counts, cross = Counter(), Counter(), Counter()
    step_counts = defaultdict(Counter)
    effectiveness = defaultdict(Counter)
    infra_reasons, pending_arms = Counter(), Counter()
    primary_effective_pending = 0
    maps = []
    for key, repo in cohort.items():
        row = rows.get(key, {})
        verdict = row.get("verdict")
        if verdict:
            counts[verdict] += 1
            touches = row.get("reference_touches_workflows")
            group = "yes" if touches is True else "no" if touches is False else "unknown"
            by_workflow[group][verdict] += 1
        arms = _result_arms(row)
        baseline_pending = arms.get("baseline", {}).get("verdict") == "pending"
        primary_effective_pending += int(verdict == "pending" or baseline_pending)
        mapping = normalize_runner_map(row.get("runner_map", {}))
        if "runner_map" in row and mapping not in maps:
            maps.append(mapping)
        failed_jobs = original[key].failed_jobs if key in original else []
        statuses = _job_comparison(failed_jobs, arms.get("baseline"), mapping)
        base_reproduced = None if baseline_pending else _all_jobs(statuses, "reproduced")
        labels = set(row.get("runner_labels", []))
        arm_details = {}
        if row.get("with_baseline") or "baseline" in arms:
            reproduction.update(statuses.values())
        for label, arm in arms.items():
            if arm["verdict"] == "infra":
                infra_reasons[arm.get("reason") or "unknown"] += 1
            if arm["verdict"] == "pending":
                pending_arms[label] += 1
            labels.update(arm.get("runner_labels", []))
            durations = []
            for job in arm.get("jobs") or []:
                start = timestamp_seconds(job.get("started_at"))
                end = timestamp_seconds(job.get("completed_at"))
                if start is not None and end is not None and end >= start:
                    durations.append(end - start)
                labels.update(job.get("labels", []))
                if job.get("failed_step"):
                    step_counts[label][job["failed_step"]] += 1
            longest = max(durations, default=None)
            if longest is not None:
                longest_job_times.append(longest)
            states = _job_comparison(failed_jobs, arm, mapping)
            repaired = None if arm["verdict"] == "pending" else _all_jobs(states, "passes")
            passed = None if arm["verdict"] == "pending" else arm["verdict"] == "passed"
            arm_details[label] = dict(
                verdict=arm["verdict"],
                longest_job_seconds=longest,
                target_jobs_fixed=repaired,
                strict_pass=passed,
                jobs=states,
                actions_url=_report_url(arm.get("actions_url")),
            )
            if label != "baseline":
                strict = base_reproduced and passed
                loose = base_reproduced and repaired
                arm_details[label].update(strict_effective=strict, loose_effective=loose)
                groups = [label]
                if label == ("commit" if "commit" in arms else "patch"):
                    groups.append("primary")
                if label == "patch":
                    effectiveness.setdefault("patch_applied", Counter())
                    if arm.get("patch_applied", arm["verdict"] in OUTER_VERDICTS):
                        groups.append("patch_applied")
                for group in groups:
                    counter = effectiveness[group]
                    if baseline_pending or passed is None:
                        continue
                    counter["total"] += 1
                    counter["strict"] += int(strict is True)
                    counter["loose"] += int(loose is True)
                    counter["unknown_baseline"] += int(base_reproduced is None)
        runner_counts.update(labels)
        if "patch" in arms and "commit" in arms:
            cross[arms["patch"]["verdict"], arms["commit"]["verdict"]] += 1
        if any(
            arm.get("deepened")
            and arm.get("verdict") in ("passed", "failed", "no_signal", "timeout", "api_error")
            for arm in arms.values()
        ):
            deepened += 1
        if verdict in ("passed", "failed"):
            if row.get("elapsed_seconds") is not None:
                times.append(row["elapsed_seconds"])
            if row.get("push_started") and row.get("first_check"):
                first.append(
                    (_timestamp(row["first_check"]) - _timestamp(row["push_started"])).total_seconds()
                )
        baseline = arms.get("baseline", {}).get("verdict")
        if row.get("with_baseline") or baseline:
            pairs[baseline or "not_run", verdict] += 1
        details.append(
            dict(
                task_id=key,
                repo=repo,
                verdict=verdict,
                baseline=baseline,
                baseline_jobs=statuses,
                baseline_reproduced=base_reproduced,
                arms=arm_details,
                runner_labels=sorted(labels),
                reference_file_count=row.get("reference_file_count"),
                reference_touches_workflows=row.get("reference_touches_workflows"),
                elapsed_seconds=row.get("elapsed_seconds"),
                actions_url=_report_url(row.get("actions_url")),
            )
        )
    return dict(
        sample_size=n,
        recorded=len(rows),
        pending=n - len(rows) + counts["pending"],
        pending_arms=dict(pending_arms),
        infra_reasons=dict(infra_reasons),
        verdicts=counts,
        verdicts_by_workflow=by_workflow,
        runner_maps=maps,
        runner_label_tasks=dict(runner_counts),
        baseline_job_counts=dict(reproduction),
        effective_rates={
            k: dict(
                strict=_proportion(
                    v["strict"], n - primary_effective_pending if k == "primary" else v["total"]
                ),
                loose=_proportion(
                    v["loose"], n - primary_effective_pending if k == "primary" else v["total"]
                ),
                unknown_baseline=v["unknown_baseline"],
            )
            for k, v in effectiveness.items()
        },
        top_failed_steps={k: v.most_common(15) for k, v in step_counts.items()},
        patch_commit_pairs=[dict(patch=p, commit=c, count=num) for (p, c), num in sorted(cross.items())],
        deepened=deepened,
        overall=_proportion(counts["passed"], n - counts["pending"]),
        adjusted=_proportion(
            counts["passed"], n - counts["pending"] - sum(counts[v] for v in ENVIRONMENT_ERRORS)
        ),
        latency=dict(_timing_stats(times), first_check_median=median(first) if first else None),
        longest_job_seconds=_timing_stats(longest_job_times),
        baseline_pairs=[dict(baseline=b, repair=r, count=c) for (b, r), c in sorted(pairs.items())],
        effective=pairs["failed", "passed"],
        tasks=details,
    )


def write_report(path, out, tasks=None):
    summary = summarize(path, tasks)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    lines = [
        "# Reference repair pilot",
        "",
        "Offline runner pinning defaults to ubuntu-latest → ubuntu-24.04. "
        + (
            "This sample recorded " + json.dumps(summary["runner_maps"], ensure_ascii=False) + "."
            if summary["runner_maps"]
            else "These results contain no recorded mapping."
        ),
        "",
        f"Recorded {summary['recorded']} of {summary['sample_size']} sampled tasks.",
        "",
        "| Verdict | Tasks |",
        "|---|---:|",
    ]
    lines.extend(f"| {v} | {n} |" for v, n in summary["verdicts"].items())
    if summary["pending_arms"]:
        lines.extend(["", "| Pending arm | Count |", "|---|---:|"])
        lines.extend(f"| {k} | {v} |" for k, v in sorted(summary["pending_arms"].items()))
    if summary["infra_reasons"]:
        lines.extend(["", "| Infrastructure reason | Arms |", "|---|---:|"])
        lines.extend(f"| {k} | {v} |" for k, v in sorted(summary["infra_reasons"].items()))
    grouped = summary["verdicts_by_workflow"]
    lines.extend(
        [
            "",
            "## Reference changes under .github/workflows/",
            "",
            "| Verdict | Workflow changed | No workflow change | Unknown |",
            "|---|---:|---:|---:|",
        ]
    )
    lines.extend(
        f"| {v} | {grouped['yes'][v]} | {grouped['no'][v]} | {grouped['unknown'][v]} |" for v in VERDICTS
    )
    lines.extend(
        [
            "",
            f"Full history was fetched before a successful push for {summary['deepened']} tasks.",
            "",
            "| Population | Passed / total | Rate | 95% Wilson interval |",
            "|---|---:|---:|---|",
        ]
    )
    for key in ("overall", "adjusted"):
        p = summary[key]
        rate = f"{p['rate']:.2%}" if p["rate"] is not None else "—"
        interval = " – ".join(f"{x:.2%}" for x in p["wilson95"]) if p["wilson95"] else "—"
        lines.append(f"| {key} | {p['passed']} / {p['total']} | {rate} | {interval} |")
    lines.extend(
        [
            "",
            "Rates exclude pending observations. The adjusted population also excludes checkout_failed, "
            "push_rejected, api_error, infra, reference_unavailable and error.",
            "",
            "| Timing (passed / failed repairs) | Seconds |",
            "|---|---:|",
        ]
    )
    for key, label in (
        ("median", "Median outer loop"),
        ("p90", "90th percentile outer loop"),
        ("maximum", "Maximum outer loop"),
        ("first_check_median", "Median time to first check"),
    ):
        value = summary["latency"][key]
        lines.append(f"| {label} | {value if value is not None else '—'} |")
    lines.extend(["", "| Longest job execution per arm | Seconds |", "|---|---:|"])
    for key, label in (("median", "Median"), ("p90", "90th percentile"), ("maximum", "Maximum")):
        value = summary["longest_job_seconds"][key]
        lines.append(f"| {label} | {value if value is not None else '—'} |")
    if summary["baseline_pairs"]:
        lines.extend(["", "| Baseline | Repair | Tasks |", "|---|---|---:|"])
        lines.extend(f"| {p['baseline']} | {p['repair']} | {p['count']} |" for p in summary["baseline_pairs"])
        lines.extend(["", f"The baseline failed and the repair passed for {summary['effective']} tasks."])
    lines.extend(["", "| Runner label | Tasks |", "|---|---:|"])
    lines.extend(f"| {k} | {v} |" for k, v in sorted(summary["runner_label_tasks"].items()))
    lines.extend(["", "| Original baseline job classification | Jobs |", "|---|---:|"])
    lines.extend(
        f"| {k} | {summary['baseline_job_counts'].get(k, 0)} |"
        for k in ("reproduced", "fails_elsewhere", "passes", "missing", "unknown")
    )
    lines.extend(
        [
            "",
            "Both effective criteria require every original failure to reproduce on the baseline. "
            "Strict also requires the whole repair workflow to pass. Loose requires all target jobs to pass.",
            "",
            "The primary effectiveness rate excludes tasks with a pending primary repair or baseline. "
            "The patch_applied comparison includes only tasks where the original patch applied.",
            "",
            "| Reference | Effective criterion | Tasks / total | Rate | 95% Wilson interval |",
            "|---|---|---:|---:|---|",
        ]
    )
    for label, metrics in summary["effective_rates"].items():
        for criterion in ("strict", "loose"):
            p = metrics[criterion]
            ci = " – ".join(f"{v:.2%}" for v in p["wilson95"]) if p["wilson95"] else "—"
            rate = f"{p['rate']:.2%}" if p["rate"] is not None else "—"
            lines.append(f"| {label} | {criterion} | {p['passed']} / {p['total']} | {rate} | {ci} |")
    lines.extend(["", "| Arm | First failed step | Jobs |", "|---|---|---:|"])
    for label, freqs in summary["top_failed_steps"].items():
        for step, num in freqs:
            clean = step.replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {label} | {clean} | {num} |")
    if summary["patch_commit_pairs"]:
        lines.extend(["", "| Patch | Commit | Tasks |", "|---|---|---:|"])
        lines.extend(
            f"| {v['patch']} | {v['commit']} | {v['count']} |" for v in summary["patch_commit_pairs"]
        )
    lines.extend(["", "| Task | Repository | Verdict | Seconds | Actions |", "|---|---|---|---:|---|"])
    for r in summary["tasks"]:
        lines.append(
            f"| {r['task_id']} | {r['repo']} | {r['verdict'] or 'pending'} | "
            f"{r['elapsed_seconds'] if r['elapsed_seconds'] is not None else '—'} | {r['actions_url'] or '—'} |"
        )
    lines.extend(
        [
            "",
            "| Task | Arm | Baseline reproduced | Target jobs fixed | Strict pass |",
            "|---|---|---|---|---|",
        ]
    )

    def flag(value):
        return "unknown" if value is None else "yes" if value else "no"

    for r in summary["tasks"]:
        for label, arm in r["arms"].items():
            lines.append(
                f"| {r['task_id']} | {label} | {flag(r['baseline_reproduced'])} | "
                f"{flag(arm['target_jobs_fixed'])} | {flag(arm['strict_pass'])} |"
            )
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return summary


def register_cli(commands):
    actions = commands.add_parser("pilot", help="Evaluate development reference repairs").add_subparsers(
        dest="action", required=True
    )
    sample = actions.add_parser("sample")
    sample.add_argument("--tasks", type=Path, required=True)
    sample.add_argument("--count", "-n", type=int, required=True)
    sample.add_argument("--seed", type=int, required=True)
    sample.add_argument("--out", type=Path, required=True)
    pre = actions.add_parser("preflight", help="Check reference applicability without pushing")
    run = actions.add_parser("run")
    for cmd in (pre, run):
        cmd.add_argument("--reference", choices=("both", "commit", "patch"), default="both")
        cmd.add_argument("--task-file", "--sample", type=Path, required=True)
        cmd.add_argument("--import-dir", type=Path, required=True)
        cmd.add_argument(
            "--workspace-root", type=Path, help="Defaults to pilot-workspaces beside the import directory"
        )
        cmd.add_argument("--workers", type=int, default=4)
        cmd.add_argument("--checkout-timeout", type=float, default=CHECKOUT_TIMEOUT)
    pre.add_argument("--out", type=Path, required=True)
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--results-dir", type=Path, required=True)
    run.add_argument("--with-baseline", action="store_true")
    run.add_argument("--early-failure", action="store_true")
    runner = run.add_mutually_exclusive_group()
    runner.add_argument("--runner-map", action="append", metavar="OLD=NEW")
    runner.add_argument("--no-runner-map", action="store_true")
    run.add_argument(
        "--retry",
        choices=tuple(v for v in VERDICTS if v != "pending"),
        type=_retry_choice,
        action="append",
        default=[],
        help="Republish matching tasks. For timeouts from older results, use pilot reattach first.",
    )
    run.add_argument("--poll-interval", type=float, default=30, help="Seconds between Actions polls")
    run.add_argument(
        "--poll-timeout",
        type=float,
        default=3600,
        help="Seconds to wait for an undetermined result while no workflow run is active",
    )
    run.add_argument(
        "--detach-after",
        type=float,
        default=0,
        help="Return pending after this many seconds with an active run (0 waits)",
    )
    run.add_argument("--first-wait", type=float, default=300, help="Seconds to wait for the first signal")
    run.add_argument("--eval-token-env", default=EVAL_ENV)
    run.add_argument("--org", default=DEFAULT_ORG)
    attach = actions.add_parser(
        "reattach", help="Observe previously published commits and append updated results"
    )
    attach.add_argument("--results-dir", type=Path, required=True)
    attach.add_argument("--verdict", action="append", choices=VERDICTS)
    attach.add_argument("--workers", type=int, default=4)
    attach.add_argument("--poll-interval", type=float, default=30)
    attach.add_argument("--eval-token-env", default=EVAL_ENV)
    report = actions.add_parser("report")
    report.add_argument("--results", type=Path, required=True)
    report.add_argument("--tasks", type=Path, help="Development manifest with original failed jobs")
    report.add_argument("--out", type=Path, required=True)


def run_cli(args):
    if args.action == "sample":
        ids = sample_tasks(read_tasks(args.tasks), args.count, args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(key + "\n" for key in ids), encoding="utf-8", newline="\n")
    elif args.action == "report":
        write_report(args.results, args.out, args.tasks)
    elif args.action == "reattach":
        reattach(
            args.results_dir,
            verdicts=args.verdict,
            workers=args.workers,
            interval=args.poll_interval,
            token_env=args.eval_token_env,
        )
    else:
        keys = [s.strip() for s in args.task_file.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
        if args.action == "preflight":
            preflight(
                keys,
                args.import_dir,
                args.workspace_root,
                args.out,
                workers=args.workers,
                checkout_timeout=args.checkout_timeout,
                reference=args.reference,
            )
            return 0
        runner_map = {} if args.no_runner_map else None
        if args.runner_map:
            runner_map = {}
            for item in args.runner_map:
                old, sep, new = item.partition("=")
                if not sep or not old or not new:
                    raise ValueError("Expected --runner-map OLD=NEW")
                runner_map[old] = new
        run_pilot(
            keys,
            args.import_dir,
            json.loads(args.plan.read_text(encoding="utf-8")),
            args.workspace_root,
            args.results_dir,
            workers=args.workers,
            with_baseline=args.with_baseline,
            retry=args.retry,
            token_env=args.eval_token_env,
            org=args.org,
            checkout_timeout=args.checkout_timeout,
            interval=args.poll_interval,
            timeout=args.poll_timeout,
            first_wait=args.first_wait,
            early_failure=args.early_failure,
            detach_after=args.detach_after,
            reference=args.reference,
            runner_map=runner_map,
        )
    return 0
