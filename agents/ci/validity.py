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
from .github_api import ADMIN_ENV, DEFAULT_ORG, EVAL_ENV, component, repository, role_token
from .outer_loop import DEFAULT_RUNNER_MAP, run_outer_loop
from .task import read_tasks
from .workspace import CHECKOUT_TIMEOUT, WorkspaceTimeoutError, checkout_workspace


CATEGORIES = (
    "usable", "baseline_passed", "baseline_other_failure", "fix_failed",
    "fix_unavailable", "not_runnable", "infra",
)
RETRYABLE = {"api_error", "timeout", "no_signal", "error"}


class _QueueAdmission:
    def __init__(self, maximum):
        self.maximum = maximum
        self.changed = Condition()
        self.queued = {}

    @contextmanager
    def observe(self, key):
        def update(count):
            with self.changed:
                self.queued[key] = count
                self.changed.notify_all()

        with self.changed:
            self.changed.wait_for(lambda: (
                None not in self.queued.values() and sum(self.queued.values()) <= self.maximum
            ))
            self.queued[key] = None  # Hold the next push until this one becomes visible.
        try:
            yield update
        finally:
            with self.changed:
                del self.queued[key]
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
        "verdict", "reason", "actions_url", "queued_seconds", "cancelled_runs", "cancel_errors", "runner_labels"
    ) if key in result}
    record.update(attempts=attempts, elapsed_seconds=round(elapsed, 2))
    record["jobs"] = None if result.get("jobs") is None else [
        {key: job.get(key) for key in ("name", "status", "conclusion", "failed_step")}
        for job in result["jobs"]
    ]
    return record


def _run_arm(task, target, root, work, label, lock, queue, token, org, polling, checkout_timeout, retries):
    started = time.monotonic()
    try:
        workflow = pilot._artifact(root, "workflows", task.id, ".yml").read_bytes().decode("utf-8")
    except (OSError, ValueError):
        return _arm_record(dict(verdict="checkout_failed", reason="workflow_snapshot"), 0, 0)
    def reproduces(jobs):
        return "reproduced" in _baseline_jobs(task, jobs, complete=False).values()

    earlier = []
    for attempt in range(1, retries + 2):
        result = _attempt_arm(task, target, work, label, lock, queue, token, org,
                              polling, checkout_timeout, workflow, reproduces if label == "baseline" else None)
        if result["verdict"] not in RETRYABLE or attempt > retries:
            break
        earlier.append({key: result[key] for key in (
            "verdict", "reason", "actions_url", "cancelled_runs", "cancel_errors"
        ) if key in result})
        time.sleep(polling["interval"])
    record = _arm_record(result, attempt, time.monotonic() - started)
    if earlier:
        record["retried_runs"] = earlier
    return record


def _attempt_arm(task, target, work, label, lock, queue, token, org,
                 polling, checkout_timeout, workflow, reproduces):
    attempt = uuid4().hex
    owned = work / attempt
    owned.mkdir()
    checkout = owned / "checkout"
    try:
        try:
            checkout_workspace(task, checkout, timeout=checkout_timeout)
        except WorkspaceTimeoutError:
            return dict(verdict="timeout", reason="checkout_timeout")
        except (ValueError, OSError, RuntimeError) as exc:
            return dict(verdict="checkout_failed", reason=pilot._checkout_error(exc)["reason"])
        if label == "fix":
            try:
                failure = pilot._materialize_validity_fix(task, checkout, checkout_timeout)
                if failure:
                    return failure
            except (OSError, RuntimeError, ValueError):
                return dict(verdict="checkout_failed", reason="materialize_fix")
        options = dict(polling)
        with queue.observe(attempt) as set_queued:
            validity = dict(reproduces=reproduces, set_queued=set_queued,
                            queue_timeout=options.pop("queue_timeout"))
            try:
                return run_outer_loop(
                    task, checkout, workflow, target, f"{attempt}-{label}", org=org, token=token,
                    push_lock=lock, validity=validity, **options,
                )
            except (TimeoutError, WorkspaceTimeoutError):
                return dict(verdict="timeout", reason="publish_timeout")
            except (OSError, RuntimeError, ValueError):
                return dict(verdict="push_rejected", reason="prepare_candidate")
    finally:
        if os.name == "nt":
            shutil.rmtree(owned, onerror=pilot._remove_readonly)
        else:
            shutil.rmtree(owned)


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
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def run(args) -> None:
    """Run one split with bounded runner pressure and append one record per finished task."""
    if args.split == "test" and not args.allow_test_reference:
        raise ValueError("Testing this split requires --allow-test-reference")
    if (args.workers < 1 or args.max_queued < 0 or args.retries < 1
            or args.limit is not None and args.limit < 1):
        raise ValueError("Expected positive workers, retries and limit, and a nonnegative queue threshold")
    polling = dict(interval=args.poll_interval, timeout=args.poll_timeout,
                   first_wait=args.first_wait, queue_timeout=args.queue_timeout)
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
    write_lock = Lock()
    active = set()
    began = time.monotonic()

    with pilot._batch_lock(results / ".validity.lock"):
        prior = pilot._latest(path, recover=True, field="category", choices=CATEGORIES)
        pilot._cohort(path, tasks)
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
                row = _evaluate(task, targets, unavailable, locks, queue, work, root,
                                token, args, polling)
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


def _evaluate(task, targets, unavailable, locks, queue, work, root, token, args, polling):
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
        _run_arm(task, target, root, work, label, locks[target.casefold()], queue, token,
                 args.org, polling, args.checkout_timeout, args.retries)
        for label in ("baseline", "fix")
    )
    states = _baseline_jobs(task, baseline["jobs"], complete=(
        baseline["verdict"] in {"passed", "failed"} and baseline.get("reason") != "baseline_reproduced"
    ))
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
    attempts = [attempt for arm in arms for attempt in (*arm.get("retried_runs", []), arm)]
    cancelled = sum(arm.get("cancelled_runs", 0) for arm in attempts)
    cancel_errors = sum(arm.get("cancel_errors", 0) for arm in attempts)
    lines = ["# CRB validity check", "", f"Updated {_utc_now()}", "",
             "| Split | Completed | Usable | Baseline passed | Different baseline failure | Fix failed | Fix unavailable | Not runnable | Infrastructure | Pending |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for split, counts in [*statuses.items(), ("total", Counter(statuses["test"]) + Counter(statuses["dev"]))]:
        total = sum(counts.values())
        values = [str(counts.get(c, 0)) for c in (*CATEGORIES, "pending")]
        lines.append(f"| {split} | {total - counts.get('pending', 0)}/{total} | " + " | ".join(values) + " |")
    lines.extend(["", f"Running tasks {sum(row['running'] for row in progress)}. Estimated remaining time {eta}.",
                  f"Cancellation requests accepted {cancelled}. Cancellation errors {cancel_errors}.",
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
    runner.add_argument("--poll-timeout", type=float, default=3600)
    runner.add_argument("--first-wait", type=float, default=300)
    runner.add_argument("--queue-timeout", type=float, default=10800)
    summary = actions.add_parser("report")
    summary.add_argument("--import-dir", type=Path, required=True)
    summary.add_argument("--results-dir", type=Path, action="append", required=True)
    summary.add_argument("--out", type=Path, required=True)
