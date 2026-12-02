"""Run and report CRB task validity checks in disposable evaluation workspaces."""

import json
import math
import os
import re
import shutil
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Condition, Lock
from uuid import uuid4

from .. import fileio
from ..bench.task import read_tasks
from ..environment.workspace import (
    CHECKOUT_TIMEOUT,
    WorkspaceError,
    WorkspaceTimeoutError,
    checkout_workspace,
    is_transport_error,
)
from ..github.eval_forks import fork_network, fork_state
from ..github.github_api import ADMIN_ENV, DEFAULT_ORG, EVAL_ENV, APIError, GitHubAPI, component, repository, role_token
from ..workflow.job_identity import (
    DEFAULT_RUNNER_MAP,
    job_name_candidates,
    mapped_job_name,
    normalize_job_name,
    require_yaml,
)
from ..workflow.tag_diagnostics import failed_tag_steps
from . import pilot
from .outer_loop import NonstandardRunnerError, run_outer_loop

CATEGORIES = (
    "usable",
    "baseline_passed",
    "baseline_other_failure",
    "fix_failed",
    "fix_unavailable",
    "not_runnable",
    "infra",
)
RETRYABLE = {"api_error", "infra", "timeout", "no_signal", "error"}
LARGE_REPOSITORIES = {"conda", "cpython", "scapy"}
JUDGMENT_VERSION = 5


class _SharedQuota:
    def __init__(self, reserve=500):
        self.lock = Lock()
        self.reserve = reserve
        self.available_at = 0
        self.spacing = 1.5

    def wait(self, clock, sleep):
        with self.lock:
            delay = self.available_at - clock()
            if delay > 0:
                sleep(delay)
            self.available_at = clock() + self.spacing

    def update(self, headers, now):
        try:
            remaining = int(headers["x-ratelimit-remaining"])
            reset = int(headers["x-ratelimit-reset"])
        except (KeyError, ValueError):
            return
        with self.lock:
            if remaining <= self.reserve:
                self.available_at = max(self.available_at, reset + 1)
            self.spacing = max(1.5, (reset - now) / max(1, remaining - self.reserve)) if reset > now else 1.5


class _QueueAdmission:
    def __init__(self, maximum):
        self.maximum = maximum
        self.changed = Condition()
        self.queued = {}
        self.large = set()

    @contextmanager
    def observe(self, key, *, large=False):
        def update(count):
            with self.changed:
                self.queued[key] = count
                self.changed.notify_all()

        with self.changed:
            self.changed.wait_for(
                lambda: (
                    (not large or not self.large)
                    and None not in self.queued.values()
                    and sum(self.queued.values()) <= self.maximum
                )
            )
            self.queued[key] = None  # Hold the next push until this one becomes visible.
            if large:
                self.large.add(key)
        try:
            yield update
        finally:
            with self.changed:
                del self.queued[key]
                self.large.discard(key)
                self.changed.notify_all()


def _proven_name_collisions(names, workflow):
    # A complete runtime list can resolve uncertain templates. A collision whose
    # names are proven in YAML still leaves the historical definition ambiguous
    # when only one of the definitions is present in the replay.
    return {
        name
        for name, candidates in job_name_candidates(names, workflow).items()
        if sum(kind == "exact" for _, kind in candidates) > 1
    }


def _baseline_jobs(task, jobs, *, complete, workflow):
    originals = [
        (job, mapped_job_name(normalize_job_name(job["job_name"]), DEFAULT_RUNNER_MAP)) for job in task.failed_jobs
    ]
    if not originals:
        return {}
    counts = Counter(expected for _, expected in originals)
    actual = {}
    hidden_names = False
    for job in jobs or []:
        name = normalize_job_name(job["name"])
        if name == "[REDACTED]":
            hidden_names = True
        else:
            actual.setdefault(name, []).append(job)
    names_complete = complete and jobs is not None and not hidden_names
    matches_by_name = {
        job["job_name"]: [
            observed for alias in {normalize_job_name(job["job_name"]), expected} for observed in actual.get(alias, ())
        ]
        for job, expected in originals
    }
    unique_names = {
        expected
        for job, expected in originals
        if names_complete and counts[expected] == 1 and len(matches_by_name[job["job_name"]]) == 1
    }
    collisions = _proven_name_collisions(unique_names, workflow) if unique_names else set()
    states = {}
    for original, expected in originals:
        name = original["job_name"]
        matches = matches_by_name[name]
        if not matches:
            outcome = "missing" if names_complete else "unknown"
        elif counts[expected] > 1 or expected in collisions or len(matches) > 1:
            outcome = "ambiguous"
        elif not names_complete:
            outcome = "unknown"
        else:
            job = matches[0]
            conclusion = job.get("conclusion") if job.get("status") == "completed" else None
            steps = set(job.get("failed_steps") or ()) - {"[REDACTED]"}
            outcome = {"success": "passes", "timed_out": "timed_out"}.get(conclusion, "unknown")
            if conclusion == "failure":
                if not original["steps"] or steps.intersection(original["steps"]):
                    outcome = "reproduced"
                elif steps:
                    outcome = "fails_elsewhere"
        states[name] = outcome
    return states


def classify(baseline: dict, fix: dict, reproduced: bool) -> str:
    """Apply the preregistered FR-DATA-9 admission rule to both recorded arms."""
    base = baseline["verdict"]
    repair = fix["verdict"]
    if base in RETRYABLE:
        return "infra"
    if base in {"checkout_failed", "push_rejected"}:
        return "not_runnable"
    if not reproduced:
        return "baseline_passed" if base == "passed" else "baseline_other_failure"
    if repair == "passed":
        return "usable"
    if repair == "reference_unavailable":
        return "fix_unavailable"
    if repair in RETRYABLE:
        return "infra"
    if repair in {"checkout_failed", "push_rejected"}:
        return "not_runnable"
    return "fix_failed"


def _arm_record(result, attempts, elapsed):
    record = {
        key: result[key]
        for key in ("verdict", "reason", "actions_url", "queued_seconds", "runner_labels")
        if key in result
    }
    record["runs"] = [
        dict(id=r["id"], conclusion=r["conclusion"], url=r["html_url"]) for r in result.get("workflow_runs", [])
    ]
    record.update(attempts=attempts, elapsed_seconds=round(elapsed, 2), judgment_version=JUDGMENT_VERSION)
    record["jobs"] = (
        None
        if result.get("jobs") is None
        else [
            {
                key: job.get(key)
                for key in ("id", "run_id", "name", "status", "conclusion", "failed_step", "failed_steps")
            }
            for job in result["jobs"]
        ]
    )
    return record


def _delete_checkout(work, identifier):
    if not isinstance(identifier, str) or not re.fullmatch(r"[a-f0-9]{32}", identifier):
        raise ValueError("Invalid owned checkout identifier")
    owned = work / identifier
    if owned.is_symlink() or owned.resolve().parent != work:
        raise ValueError("Owned checkout is outside the validity workspace")
    if owned.exists():
        shutil.rmtree(owned, onerror=pilot.remove_readonly if os.name == "nt" else None)


def _confirm_push(state, task, api, delay):
    branch = state.get("branch")
    prefix = f"noema-eval/{component(task.id)}/"
    if branch is not None:
        if not branch.startswith(prefix):
            raise ValueError("Invalid branch in validity checkpoint")
        component(branch.removeprefix(prefix))
    endpoint = f"/repos/{state['target']}"
    for read in range(2):
        if branch is None:
            # Older versions recorded the commit before publishing but omitted its branch.
            refs = api.request("GET", f"{endpoint}/git/matching-refs/heads/{prefix.rstrip('/')}")
            if any(
                ref["ref"].startswith(f"refs/heads/{prefix}") and ref["object"]["sha"] == state["sha"] for ref in refs
            ):
                return "published"
        else:
            try:
                data = api.request("GET", f"{endpoint}/git/ref/heads/{branch}")
            except APIError as exc:
                if exc.status != 404:
                    raise
            else:
                return "published" if data["object"]["sha"] == state["sha"] else "rejected"
        if read == 0:
            api.request("GET", endpoint)
            time.sleep(delay)
    return "retry"


def _retry_published(result, publication):
    reason = result.get("reason") or ""
    return (result["verdict"] == "infra" and (reason.startswith("github_") or reason == "run_missing")) or (
        publication == "published" and result["verdict"] == "no_signal"
    )


def _run_arm(
    task,
    target,
    work,
    path,
    label,
    lock,
    queue,
    token,
    api,
    org,
    polling,
    checkout_timeout,
    retries,
    workflow,
    *,
    rejudge=False,
):
    started = time.monotonic()
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"target": target}
    if state["target"] != target:
        raise ValueError("Saved workflow run belongs to a different fork")
    if (owned := state.get("owned_checkout")) and owned["root"] == str(work):
        _delete_checkout(work, owned["id"])
        state.pop("owned_checkout")
        _atomic_json(path, state)
    saved = state.get("result")
    if rejudge and not (state.get("sha") and state.get("run_ids")):
        return saved or _arm_record(dict(verdict="api_error", reason="rejudge_no_run_id"), 0, 0)
    old_observation = saved and state.get("sha") and saved.get("judgment_version", 1) < JUDGMENT_VERSION
    refresh = old_observation or rejudge
    if saved and saved["verdict"] not in RETRYABLE and not refresh:
        return saved
    publication = state.setdefault("publication", "published" if state.get("run_ids") else "legacy")
    if publication == "legacy" and state.get("run_ids"):
        state["publication"] = "published"
    if rejudge:
        state["publication"] = "published"

    def save_push(sha, start, branch):
        state.update(sha=sha, push_started=start, branch=branch, run_ids=[], publication="pending")
        _atomic_json(path, state)

    def finish_push(reason):
        if reason != "transport":
            state["publication"] = "rejected" if reason else "published"
            _atomic_json(path, state)

    def checkpoint(run_ids):
        state["run_ids"] = run_ids
        if run_ids:
            state["publication"] = "published"
        _atomic_json(path, state)

    def save_checkout(identifier):
        if identifier is None:
            state.pop("owned_checkout", None)
        else:
            state["owned_checkout"] = {"root": str(work), "id": identifier}
        _atomic_json(path, state)

    earlier = []
    for attempt in range(1, retries + 2):
        result = None
        if state["publication"] == "pending" or (state["publication"] == "legacy" and state.get("sha")):
            try:
                state["publication"] = _confirm_push(state, task, api, polling["interval"])
                _atomic_json(path, state)
            except (APIError, OSError, ValueError, KeyError):
                result = dict(verdict="api_error", reason="push_unconfirmed")
            if state["publication"] == "rejected":
                result = dict(verdict="push_rejected", reason="branch_mismatch")
        publication = state["publication"]
        if result is None:
            if publication in {"retry", "rejected"}:
                for key in ("sha", "push_started", "branch", "run_ids"):
                    state.pop(key, None)
                _atomic_json(path, state)
            options = dict(
                resume_sha=state.get("sha"),
                push_started=state.get("push_started"),
                run_ids=state.get("run_ids", ()),
                save_push=save_push,
                finish_push=finish_push,
                checkpoint=checkpoint,
                save_checkout=save_checkout,
                arm=label,
            )
            result = _attempt_arm(
                task, target, work, label, lock, queue, token, api, org, polling, checkout_timeout, workflow, options
            )
        if not rejudge and _retry_published(result, state["publication"]):
            state["publication"] = "retry"
            _atomic_json(path, state)
        if result["verdict"] not in RETRYABLE or attempt > retries:
            break
        earlier.append({key: result[key] for key in ("verdict", "reason", "actions_url") if key in result})
        time.sleep(polling["interval"])
    record = _arm_record(result, attempt, time.monotonic() - started)
    if earlier:
        record["retried_runs"] = earlier
    state["result"] = pilot._safe(record, token)
    _atomic_json(path, state)
    return state["result"]


def _attempt_arm(task, target, work, label, lock, queue, token, api, org, polling, checkout_timeout, workflow, options):
    attempt = uuid4().hex
    large = target.split("/")[1].casefold() in LARGE_REPOSITORIES or len(task.failed_jobs) >= 10
    owned = None

    def remove_workspace():
        nonlocal owned
        if owned is not None:
            _delete_checkout(work, owned.name)
            options["save_checkout"](None)
            owned = None

    try:
        with queue.observe(attempt, large=large) as set_queued:
            checkout = None
            if not options["resume_sha"]:
                workspace = work / attempt
                options["save_checkout"](attempt)
                workspace.mkdir()
                owned = workspace
                checkout = owned / "checkout"
                failure = _checkout(task, checkout, label, checkout_timeout)
                if failure:
                    return failure
            try:
                return run_outer_loop(
                    task,
                    checkout,
                    workflow,
                    target,
                    f"{attempt}-{label}",
                    org=org,
                    token=token,
                    api=api,
                    push_lock=lock,
                    validity=dict(options, set_queued=set_queued, after_push=remove_workspace),
                    **polling,
                )
            except (TimeoutError, WorkspaceTimeoutError):
                return dict(verdict="timeout", reason="publish_timeout")
            except NonstandardRunnerError:
                return dict(verdict="push_rejected", reason="unverified_runner")
            except (OSError, RuntimeError, ValueError):
                return dict(verdict="push_rejected", reason="prepare_candidate")
    finally:
        remove_workspace()


def _checkout(task, checkout, label, timeout):
    try:
        checkout_workspace(task, checkout, timeout=timeout)
    except WorkspaceTimeoutError:
        return dict(verdict="timeout", reason="checkout_timeout")
    except WorkspaceError as exc:
        if is_transport_error(str(exc)):
            return dict(verdict="api_error", reason="checkout_transport")
        return dict(verdict="checkout_failed", reason=pilot._checkout_error(exc)["reason"])
    except (ValueError, OSError, RuntimeError) as exc:
        return dict(verdict="checkout_failed", reason=pilot._checkout_error(exc)["reason"])
    if label == "fix":
        try:
            return pilot._materialize_validity_fix(task, checkout, timeout)
        except (OSError, RuntimeError, ValueError):
            return dict(verdict="checkout_failed", reason="materialize_fix")
    return None


def _targets(plan, org):
    if plan["org"].casefold() != component(org).casefold():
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
    return targets


def _retry_fork_lookup(task, sources, api, org, retries, delay, *, allocation=None):
    allocated_target = None
    if allocation and allocation.get("target"):
        allocated_target = repository(allocation["target"])
        if allocated_target.split("/")[0].casefold() != org.casefold():
            raise ValueError("Allocated fork target outside the evaluation organisation")
    for attempt in range(retries + 1):
        try:
            source = fork_network(api.request("GET", f"/repos/{repository(task.repo)}"))
            owner, name = source.split("/")
            if allocated_target:
                if source.casefold() != repository(allocation["source"]).casefold():
                    return None, "fork_mapping"
                candidates = [allocated_target]
            elif source.casefold() in sources:
                candidates = [sources[source.casefold()]]
            else:
                candidates = [f"{org}/{name}", f"{org}/{owner}-{name}"]
            for target in candidates:
                if fork_state(api, target, source) == "ready":
                    return target, None
            return None, "fork_mapping"
        except APIError as exc:
            if exc.status in {404, 410}:
                return None, "fork_mapping"
        except (OSError, KeyError, ValueError):
            pass
        if attempt < retries:
            time.sleep(delay)
    return None, "fork_lookup"


def _workflow_snapshot(root, task):
    return fileio.artifact_path(root, "workflows", task.id, ".yml").read_bytes().decode("utf-8")


def _transient_fork_lookup(item):
    reason = item.get("reason", "")
    return reason.startswith("GitHub request failed (") and not reason.startswith(
        ("GitHub request failed (404)", "GitHub request failed (410)")
    )


def _needs_rejudge(root, task, row, targets, unavailable):
    version = row.get("judgment_version", 1)
    if version >= JUDGMENT_VERSION:
        return False
    if version < 2:
        return True
    baseline = row.get("baseline")
    if baseline is None:
        if row.get("reason") not in {"fork_lookup", "fork_mapping"}:
            return False
        allocation = unavailable.get(task.id, {})
        return (
            targets.get(task.id, (None, None, None))[2] == "ready"
            or bool(allocation.get("target"))
            or _transient_fork_lookup(allocation)
        )
    try:
        workflow = _workflow_snapshot(root, task)
    except (OSError, ValueError):
        return False
    previous = {job["name"]: job["outcome"] for job in row.get("baseline_jobs", [])}
    current = _baseline_jobs(
        task, baseline["jobs"], complete=baseline["verdict"] in {"passed", "failed"}, workflow=workflow
    )
    return previous != current


def _tasks(root, split, task_file=None):
    tasks = list(read_tasks(root / "tasks" / f"{split}.jsonl"))
    if any(t.split != split for t in tasks):
        raise ValueError(f"Invalid split in {split} manifest")
    index = {component(t.id): t for t in tasks}
    if len({key.casefold() for key in index}) != len(tasks):
        raise ValueError("Duplicate task ID")
    if task_file is None:
        return tasks
    ids = Path(task_file).read_text(encoding="utf-8-sig").splitlines()
    try:
        return [index[key] for key in dict.fromkeys(line.strip() for line in ids if line.strip())]
    except KeyError:
        raise ValueError("Selection contains a task outside the requested split") from None


def _atomic_json(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def run(args) -> None:
    """Run one split with bounded runner pressure and append one record per finished task."""
    if args.split == "test" and not args.allow_test_reference:
        raise ValueError("Testing this split requires --allow-test-reference")
    require_yaml()
    if args.workers < 1 or args.max_queued < 0 or args.retries < 1 or args.limit is not None and args.limit < 1:
        raise ValueError("Expected positive workers, retries and limit, and a nonnegative queue threshold")
    polling = dict(interval=args.poll_interval, first_wait=args.first_wait)
    if not all(math.isfinite(n) and n > 0 for n in (args.checkout_timeout, *polling.values())):
        raise ValueError("Timeouts and intervals must be finite and positive")
    root = args.import_dir.resolve()
    tasks = _tasks(root, args.split, args.task_file)
    approved = set()
    if args.keep_reviewed is not None:
        if not args.rejudge:
            raise ValueError("--keep-reviewed requires --rejudge")
        approved = {task.id for task in _tasks(root, args.split, args.keep_reviewed)}
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    targets = _targets(plan, args.org)
    sources = {f["source"].casefold(): f["target"] for f in plan["forks"] if f.get("source") and f["state"] == "ready"}
    unavailable = {item["task_id"]: item for item in plan.get("unavailable", [])}
    locks = {target.casefold(): Lock() for _, target, _ in targets.values()}
    queue = _QueueAdmission(args.max_queued)
    work = pilot._work_root(root, args.workspace_root)
    results = args.results_dir.resolve()
    if results.is_relative_to(work) or work.is_relative_to(results):
        raise ValueError("Results and validity workspaces must be in separate directories")
    work.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    path = results / "results.jsonl"
    token = role_token(EVAL_ENV, forbidden=ADMIN_ENV)
    if not token:
        raise ValueError("Evaluation token required")
    if any(token in value for task in tasks for value in (task.id, task.repo)):
        raise ValueError("Credential in public task metadata")
    api = GitHubAPI(token, quota=_SharedQuota())
    write_lock = Lock()
    active = set()
    began = time.monotonic()

    with pilot._batch_lock(results / ".validity.lock"):
        prior = pilot._latest(path, recover=True, field="category", choices=CATEGORIES)
        pilot._cohort(path, tasks)
        checkpoints = results / ".checkpoints"
        checkpoints.mkdir(exist_ok=True)
        rejudge = {
            task.id
            for task in tasks
            if args.rejudge
            and task.id in prior
            and task.id not in approved
            and _needs_rejudge(root, task, prior[task.id], targets, unavailable)
        }
        pending = [
            t
            for t in tasks
            if t.id not in prior or (t.id in rejudge or (args.retry_infra and prior[t.id]["category"] == "infra"))
        ][: args.limit]
        completed = 0

        def progress():
            _atomic_json(
                results / "progress.json",
                dict(
                    split=args.split,
                    running=len(active),
                    completed_this_run=completed,
                    elapsed_seconds=round(time.monotonic() - began),
                    updated_at=_utc_now(),
                ),
            )

        def process(task):
            nonlocal completed
            with write_lock:
                active.add(task.id)
                progress()
            started = time.monotonic()
            try:
                row = _evaluate(
                    task,
                    targets,
                    sources,
                    unavailable,
                    locks,
                    queue,
                    work,
                    root,
                    checkpoints,
                    token,
                    api,
                    args,
                    polling,
                    rejudge=task.id in rejudge,
                )
                row.update(
                    task_id=task.id,
                    split=task.split,
                    judgment_version=JUDGMENT_VERSION,
                    elapsed_seconds=round(time.monotonic() - started, 2),
                )
                if task.id in rejudge or prior.get(task.id, {}).get("rejudged_from") is not None:
                    row["rejudged_from"] = prior[task.id].get("rejudged_from", prior[task.id]["category"])
                with write_lock:
                    pilot._append_row(path, pilot._safe(row, token))
                    completed += 1
                    print(f"{args.split} {completed}/{len(pending)} {task.id} {row['category']}", flush=True)
            finally:
                with write_lock:
                    active.remove(task.id)
                    progress()

        progress()
        pool = ThreadPoolExecutor(max_workers=args.workers)
        try:
            for _ in pool.map(process, pending):
                pass
        finally:
            pool.shutdown(cancel_futures=True)


def _evaluate(
    task,
    targets,
    sources,
    unavailable,
    locks,
    queue,
    work,
    root,
    checkpoints,
    token,
    api,
    args,
    polling,
    *,
    rejudge=False,
):
    mapping = targets.get(task.id)
    if not mapping or mapping[0].casefold() != task.repo.casefold() or mapping[2] != "ready":
        allocation = unavailable.get(task.id, {})
        target, reason = (
            _retry_fork_lookup(task, sources, api, args.org, args.retries, polling["interval"], allocation=allocation)
            if _transient_fork_lookup(allocation)
            else (None, "fork_mapping")
        )
        if target is None:
            return dict(
                category="infra" if reason == "fork_lookup" else "not_runnable", reason=reason, baseline=None, fix=None
            )
    else:
        target = mapping[1]
    try:
        workflow = _workflow_snapshot(root, task)
    except (OSError, ValueError):
        return dict(category="not_runnable", reason="workflow_snapshot", baseline=None, fix=None)
    lock = locks.setdefault(target.casefold(), Lock())
    baseline, fix = (
        _run_arm(
            task,
            target,
            work,
            checkpoints / f"{task.id}-{label}.json",
            label,
            lock,
            queue,
            token,
            api,
            args.org,
            polling,
            args.checkout_timeout,
            args.retries,
            workflow,
            rejudge=rejudge,
        )
        for label in ("baseline", "fix")
    )
    states = _baseline_jobs(
        task, baseline["jobs"], complete=baseline["verdict"] in {"passed", "failed"}, workflow=workflow
    )
    reproduced = "reproduced" in states.values()
    row = dict(
        category=classify(baseline, fix, reproduced),
        baseline_reproduced=reproduced,
        baseline_jobs=[dict(name=name, outcome=outcome) for name, outcome in states.items()],
        baseline=baseline,
        fix=fix,
    )
    if not task.failed_jobs:
        row["baseline_diagnostic"] = "no_original_failed_jobs"
    elif not reproduced and "ambiguous" in states.values():
        row["baseline_diagnostic"] = "ambiguous_job_identity"
    return row


def _utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def report(args) -> None:
    """Expand observed results to the full cohort and write a status and machine-readable report."""
    root = args.import_dir.resolve()
    rows = {}
    for folder in args.results_dir:
        path = folder / "results.jsonl"
        if path.exists():
            rows.update(pilot._latest(path, field="category", choices=CATEGORIES, live=True))
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    statuses, data = {}, []
    tag_step_counts = {}
    for split in ("test", "dev"):
        tasks = _tasks(root, split)
        cohort = []
        tag_step_counts[split] = Counter()
        for task in tasks:
            row = rows.get(task.id, dict(task_id=task.id, split=split, category="pending"))
            arm = {"baseline_other_failure": "baseline", "fix_failed": "fix"}.get(row["category"])
            if arm and (row.get(arm) or {}).get("jobs"):
                try:
                    workflow = _workflow_snapshot(root, task)
                except (OSError, ValueError):
                    workflow = ""
                tag_steps = failed_tag_steps(row[arm], workflow)
                if tag_steps:
                    row = dict(row, exclusion_detail="git_tag_step_failure", tag_failure_steps=tag_steps)
                    tag_step_counts[split][row["category"]] += 1
            cohort.append(row)
        data.extend(cohort)
        counts = Counter(row["category"] for row in cohort)
        statuses[split] = {key: counts[key] for key in (*CATEGORIES, "pending")}
    progress = []
    for folder in args.results_dir:
        path = folder / "progress.json"
        if path.exists():
            progress.append(json.loads(path.read_text(encoding="utf-8")))
    throughput = sum(row["completed_this_run"] for row in progress)
    wall = sum(row["elapsed_seconds"] for row in progress)
    pending = sum(counts["pending"] for counts in statuses.values())
    eta = f"{pending * wall / throughput / 3600:.1f} h" if throughput and wall else "pending measurement"
    arms = [row[key] for row in data for key in ("baseline", "fix") if row.get(key)]
    issues = Counter(arm.get("reason") or arm["verdict"] for arm in arms if arm["verdict"] in RETRYABLE)
    issues.update(row["reason"] for row in data if row["category"] == "infra" and "reason" in row)
    lines = [
        "# CRB validity check",
        "",
        f"Updated {_utc_now()}",
        "",
        "| Split | Completed | Usable | Baseline passed | Different baseline failure | Fix failed | Fix unavailable | Not runnable | Infrastructure | Pending |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for split, counts in [*statuses.items(), ("total", Counter(statuses["test"]) + Counter(statuses["dev"]))]:
        total = sum(counts.values())
        values = [str(counts.get(c, 0)) for c in (*CATEGORIES, "pending")]
        lines.append(f"| {split} | {total - counts.get('pending', 0)}/{total} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            f"Running tasks {sum(row['running'] for row in progress)}. Estimated remaining time {eta}.",
            "Infrastructure observations were "
            + (", ".join(f"{reason} ({n})" for reason, n in issues.items()) or "none")
            + ".",
            "A task is usable when at least one original failed job reproduces at its recorded step "
            "(or fails when no step was recorded) and the repair workflow succeeds with every job successful or skipped.",
        ]
    )
    lines.extend(
        [
            "",
            "## Exclusions with a Git tag step failure",
            "",
            "Counts use failed step names and matching archived commands as evidence of possible missing tags.",
            "",
            "| Split | Different baseline failure | Fix failed | Total |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for split, counts in tag_step_counts.items():
        lines.append(
            f"| {split} | {counts['baseline_other_failure']} | {counts['fix_failed']} | {sum(counts.values())} |"
        )
    rejudged = [row for row in data if "rejudged_from" in row]
    if rejudged:
        lines.extend(["", f"## Rejudged results ({len(rejudged)})", ""])
        lines.extend(f"- `{row['task_id']}` from `{row['rejudged_from']}` to `{row['category']}`" for row in rejudged)
    tmp = output / "STATUS.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(output / "STATUS.md")
    _atomic_json(
        output / "validity.json",
        dict(
            counts=statuses,
            exclusion_subcategories=dict(
                git_tag_step_failure={split: dict(counts) for split, counts in tag_step_counts.items()}
            ),
            tasks=data,
        ),
    )


def register_cli(commands) -> None:
    actions = commands.add_parser("validity", help="Check CRB task validity").add_subparsers(
        dest="action", required=True
    )
    runner = actions.add_parser("run")
    runner.add_argument("--import-dir", type=Path, required=True)
    runner.add_argument("--plan", type=Path, required=True)
    runner.add_argument("--workspace-root", type=Path, required=True)
    runner.add_argument("--results-dir", type=Path, required=True)
    runner.add_argument("--split", choices=("test", "dev"), required=True)
    runner.add_argument("--allow-test-reference", action="store_true")
    runner.add_argument("--task-file", type=Path)
    runner.add_argument("--limit", type=int, help="Limit new tasks without changing the saved cohort")
    runner.add_argument("--org", default=DEFAULT_ORG)
    runner.add_argument("--workers", type=int, default=2)
    runner.add_argument("--max-queued", type=int, default=4)
    runner.add_argument("--retries", type=int, default=1)
    runner.add_argument("--retry-infra", action="store_true")
    runner.add_argument(
        "--rejudge", action="store_true", help="Re-evaluate earlier judgments using the saved runs first"
    )
    runner.add_argument("--keep-reviewed", type=Path, help="Retain existing judgments for these reviewed task IDs")
    runner.add_argument("--checkout-timeout", type=float, default=CHECKOUT_TIMEOUT)
    runner.add_argument("--poll-interval", type=float, default=30)
    runner.add_argument("--first-wait", type=float, default=600, help="Seconds to allow a pushed run to appear")
    summary = actions.add_parser("report")
    summary.add_argument("--import-dir", type=Path, required=True)
    summary.add_argument("--results-dir", type=Path, action="append", required=True)
    summary.add_argument("--out", type=Path, required=True)
