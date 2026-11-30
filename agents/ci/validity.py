"""Run and report CRB task validity checks in disposable evaluation workspaces."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
from threading import Condition, Lock
import time
from uuid import uuid4

from . import pilot
from .github_api import ADMIN_ENV, DEFAULT_ORG, EVAL_ENV, GitHubAPI, component, repository, role_token
from .outer_loop import DEFAULT_RUNNER_MAP, NonstandardRunnerError, run_outer_loop
from .task import read_tasks
from .workspace import CHECKOUT_TIMEOUT, WorkspaceTimeoutError, checkout_workspace


CATEGORIES = (
    "usable", "baseline_passed", "baseline_other_failure", "fix_failed",
    "fix_unavailable", "not_runnable", "infra",
)
RETRYABLE = {"api_error", "timeout", "no_signal", "error"}
LARGE_REPOSITORIES = {"conda", "cpython", "scapy"}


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
            self.changed.wait_for(lambda: (
                (not large or not self.large)
                and None not in self.queued.values() and sum(self.queued.values()) <= self.maximum
            ))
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


def _baseline_jobs(task, jobs, *, complete):
    # One matching failed job is sufficient, including when its siblings pass or are cancelled.
    return pilot._job_comparison(
        task.failed_jobs, {"jobs": jobs}, DEFAULT_RUNNER_MAP, validity=True, complete=complete
    )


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
    record = {key: result[key] for key in (
        "verdict", "reason", "actions_url", "queued_seconds", "runner_labels"
    ) if key in result}
    record["runs"] = [dict(id=r["id"], conclusion=r["conclusion"], url=r["html_url"])
                      for r in result.get("workflow_runs", [])]
    record.update(attempts=attempts, elapsed_seconds=round(elapsed, 2))
    record["jobs"] = None if result.get("jobs") is None else [
        {key: job.get(key) for key in ("name", "status", "conclusion", "failed_step")}
        for job in result["jobs"]
    ]
    return record


def _run_arm(task, target, root, work, path, label, lock, queue, token, api, org, polling, checkout_timeout, retries):
    started = time.monotonic()
    state = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"target": target}
    if state["target"] != target:
        raise ValueError("Saved workflow run belongs to a different fork")
    saved = state.get("result")
    if saved and saved["verdict"] not in RETRYABLE:
        return saved
    workflow = None
    try:
        if not state.get("sha"):
            workflow = pilot._artifact(root, "workflows", task.id, ".yml").read_bytes().decode("utf-8")
    except (OSError, ValueError):
        return _arm_record(dict(verdict="checkout_failed", reason="workflow_snapshot"), 0, 0)

    def save_push(sha, start):
        state.update(sha=sha, push_started=start, run_ids=[])
        _atomic_json(path, state)

    def checkpoint(run_ids):
        state["run_ids"] = run_ids
        _atomic_json(path, state)

    earlier = []
    for attempt in range(1, retries + 2):
        options = dict(resume_sha=state.get("sha"), push_started=state.get("push_started"),
                       run_ids=state.get("run_ids", ()), save_push=save_push, checkpoint=checkpoint)
        result = _attempt_arm(task, target, work, label, lock, queue, token, api, org,
                              polling, checkout_timeout, workflow, options)
        if result["verdict"] not in RETRYABLE or attempt > retries:
            break
        earlier.append({key: result[key] for key in (
            "verdict", "reason", "actions_url"
        ) if key in result})
        time.sleep(polling["interval"])
    record = _arm_record(result, attempt, time.monotonic() - started)
    if earlier:
        record["retried_runs"] = earlier
    state["result"] = pilot._safe(record, token)
    _atomic_json(path, state)
    return state["result"]


def _attempt_arm(task, target, work, label, lock, queue, token, api, org,
                 polling, checkout_timeout, workflow, options):
    attempt = uuid4().hex
    large = target.split("/")[1].casefold() in LARGE_REPOSITORIES or len(task.failed_jobs) >= 10
    owned = None

    def remove_workspace():
        nonlocal owned
        if owned is not None:
            if os.name == "nt":
                shutil.rmtree(owned, onerror=pilot._remove_readonly)
            else:
                shutil.rmtree(owned)
            owned = None

    try:
        with queue.observe(attempt, large=large) as set_queued:
            checkout = None
            if not options["resume_sha"]:
                workspace = work / attempt
                workspace.mkdir()
                owned = workspace
                checkout = owned / "checkout"
                failure = _checkout(task, checkout, label, checkout_timeout)
                if failure:
                    return failure
            try:
                return run_outer_loop(
                    task, checkout, workflow, target, f"{attempt}-{label}", org=org, token=token,
                    api=api, push_lock=lock,
                    validity=dict(options, set_queued=set_queued, after_push=remove_workspace), **polling,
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
    if (args.workers < 1 or args.max_queued < 0 or args.retries < 1
            or args.limit is not None and args.limit < 1):
        raise ValueError("Expected positive workers, retries and limit, and a nonnegative queue threshold")
    polling = dict(interval=args.poll_interval, first_wait=args.first_wait)
    if not all(math.isfinite(n) and n > 0 for n in (args.checkout_timeout, *polling.values())):
        raise ValueError("Timeouts and intervals must be finite and positive")
    root = args.import_dir.resolve()
    tasks = _tasks(root, args.split, args.task_file)
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    targets = _targets(plan, args.org)
    unavailable = {item["task_id"]: item["reason"] for item in plan.get("unavailable", [])}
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
        pending = [t for t in tasks if t.id not in prior or (
            args.retry_infra and prior[t.id]["category"] == "infra"
        )][:args.limit]
        completed = 0

        def progress():
            _atomic_json(results / "progress.json", dict(
                split=args.split, running=len(active), completed_this_run=completed,
                elapsed_seconds=round(time.monotonic() - began), updated_at=_utc_now(),
            ))

        def process(task):
            nonlocal completed
            with write_lock:
                active.add(task.id)
                progress()
            started = time.monotonic()
            try:
                row = _evaluate(task, targets, unavailable, locks, queue, work, root, checkpoints,
                                token, api, args, polling)
                row.update(task_id=task.id, split=task.split,
                           elapsed_seconds=round(time.monotonic() - started, 2))
                payload = json.dumps(pilot._safe(row, token), ensure_ascii=False) + "\n"
                with write_lock, path.open("ab") as stream:
                    stream.write(payload.encode("utf-8"))
                    stream.flush()
                    os.fsync(stream.fileno())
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


def _evaluate(task, targets, unavailable, locks, queue, work, root, checkpoints, token, api, args, polling):
    mapping = targets.get(task.id)
    if not mapping or mapping[0].casefold() != task.repo.casefold() or mapping[2] != "ready":
        reason = unavailable.get(task.id, "")
        transient = reason.startswith("GitHub request failed (") and not reason.startswith(
            ("GitHub request failed (404)", "GitHub request failed (410)")
        )
        if transient:
            # A fresh fork plan is needed to retry lookup errors; don't classify these as deleted repositories.
            return dict(category="infra", reason="fork_lookup", baseline=None, fix=None)
        return dict(category="not_runnable", reason="fork_mapping", baseline=None, fix=None)
    target = mapping[1]
    baseline, fix = (
        _run_arm(task, target, root, work, checkpoints / f"{task.id}-{label}.json", label,
                 locks[target.casefold()], queue, token, api, args.org, polling, args.checkout_timeout, args.retries)
        for label in ("baseline", "fix")
    )
    states = _baseline_jobs(task, baseline["jobs"], complete=baseline["verdict"] in {"passed", "failed"})
    reproduced = "reproduced" in states.values()
    return dict(category=classify(baseline, fix, reproduced), baseline_reproduced=reproduced,
                baseline_jobs=[dict(name=name, outcome=outcome) for name, outcome in states.items()],
                baseline=baseline, fix=fix)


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
    for split in ("test", "dev"):
        tasks = _tasks(root, split)
        cohort = [rows.get(t.id, dict(task_id=t.id, split=split, category="pending")) for t in tasks]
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
    lines = ["# CRB validity check", "", f"Updated {_utc_now()}", "",
             "| Split | Completed | Usable | Baseline passed | Different baseline failure | Fix failed | Fix unavailable | Not runnable | Infrastructure | Pending |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for split, counts in [*statuses.items(), ("total", Counter(statuses["test"]) + Counter(statuses["dev"]))]:
        total = sum(counts.values())
        values = [str(counts.get(c, 0)) for c in (*CATEGORIES, "pending")]
        lines.append(f"| {split} | {total - counts.get('pending', 0)}/{total} | " + " | ".join(values) + " |")
    lines.extend(["", f"Running tasks {sum(row['running'] for row in progress)}. Estimated remaining time {eta}.",
                  "Infrastructure observations: " + (", ".join(f"{reason} ({n})" for reason, n in issues.items()) or "none") + ".",
                  "A task is usable when at least one original failed job reproduces at its recorded step "
                  "(or fails when no step was recorded) and the repair workflow succeeds with every job successful or skipped."])
    tmp = output / "STATUS.tmp"
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    tmp.replace(output / "STATUS.md")
    _atomic_json(output / "validity.json", dict(counts=statuses, tasks=data))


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
    runner.add_argument("--checkout-timeout", type=float, default=CHECKOUT_TIMEOUT)
    runner.add_argument("--poll-interval", type=float, default=30)
    runner.add_argument("--first-wait", type=float, default=600, help="Seconds to allow a pushed run to appear")
    summary = actions.add_parser("report")
    summary.add_argument("--import-dir", type=Path, required=True)
    summary.add_argument("--results-dir", type=Path, action="append", required=True)
    summary.add_argument("--out", type=Path, required=True)
