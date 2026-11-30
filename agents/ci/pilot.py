"""Development-only pilot for replaying reference repairs in disposable evaluation checkouts."""

import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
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
from threading import Lock
from uuid import uuid4

from .github_api import ADMIN_ENV, DEFAULT_ORG, EVAL_ENV, component, repository, role_token
from .outer_loop import run_outer_loop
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
)
VERDICTS = (
    *OUTER_VERDICTS,
    "apply_failed",
    "checkout_failed",
    "error",
)
ENVIRONMENT_ERRORS = {"checkout_failed", "push_rejected", "api_error", "error"}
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
    patch = json.loads(_artifact(root, "oracle", task.id, ".json").read_text(encoding="utf-8"))["diff"]
    if not isinstance(patch, str):
        raise ValueError("Invalid reference patch format")
    return patch


def _apply_reference(patch, work):
    for options in (("--check",), ()):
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
            # Git can quote entire patch hunks in stderr. Keep only diagnostic categories.
            stderr = result.stderr.decode("utf-8", "replace")
            safe_lines = [
                line
                for line in stderr.splitlines()
                if re.fullmatch(
                    r"error: (?:patch failed: [\w./ +@-]+:\d+|[\w./ +@-]+: (?:patch does not apply|"
                    r"already exists in working directory|does not match index)|corrupt patch at line \d+)",
                    line,
                )
            ]
            if safe_lines:
                return f"git apply exited {result.returncode}: " + " / ".join(safe_lines[:3])[:500]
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


def _evaluate(task, target, work, root, attempt, baseline, lock, token, org, checkout_timeout):
    try:
        checkout_workspace(task, work, timeout=checkout_timeout)
    except Exception as exc:
        return _checkout_error(exc)
    patch = _read_patch(task, root)
    try:
        failure = _apply_reference(patch, work)
    except Exception as exc:
        return _error(exc, patch)
    if failure is not None:
        return dict(verdict="apply_failed", message=failure)
    workflow = _artifact(root, "workflows", task.id, ".yml").read_bytes().decode("utf-8")

    def arm(label):
        try:
            outer = run_outer_loop(
                task, work, workflow, target, f"{attempt}-{label}", org=org, token=token, push_lock=lock
            )
            if outer["verdict"] not in OUTER_VERDICTS:
                raise ValueError("Unexpected outer-loop verdict")
            return {k: outer[k] for k in _OUTER_FIELDS if k in outer}
        except Exception as exc:
            return _error(exc, patch)

    result = arm("repair")
    if baseline:
        try:
            # Applying with --index also tracks new files, so restore removes them for the baseline.
            _git(
                work,
                "restore",
                "--source=" + task.failed_sha,
                "--staged",
                "--worktree",
                "--",
                ".",
                offline=True,
            )
            result["baseline"] = arm("baseline")
        except Exception as exc:
            result["baseline"] = _error(exc, patch)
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


def _latest(path, *, recover=False):
    latest = {}
    with path.open("a+b" if recover else "rb") as stream:
        stream.seek(0)
        for number, raw in enumerate(iter(stream.readline, b""), 1):
            try:
                row = json.loads(raw)
            except (ValueError, UnicodeError):
                if recover and not raw.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(raw))
                    break
                raise ValueError(f"Invalid pilot result on line {number}") from None
            if row.get("verdict") not in VERDICTS:
                raise ValueError(f"Invalid pilot verdict on line {number}")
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
):
    """Append one durable row per attempt. A retry filter selects only matching latest results."""
    root = Path(import_dir).resolve()
    index = _dev_index(read_tasks(root / "tasks/dev.jsonl"))
    ids = list(dict.fromkeys(task_ids))
    if set(ids) - index.keys():
        raise ValueError("Sample contains a task outside the development manifest")
    selected = [index[key] for key in ids]
    if (
        workers < 1
        or not math.isfinite(checkout_timeout)
        or checkout_timeout <= 0
        or set(retry) - set(VERDICTS)
    ):
        raise ValueError("Invalid worker count, checkout timeout or retry filter")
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

    workspace_root = (
        Path(workspace_root).resolve() if workspace_root is not None else root.parent / "pilot-workspaces"
    )
    results_dir = Path(results_dir).resolve()
    runtime_root = Path(__file__).resolve().parents[2]
    inside_other_checkout = any(
        (p / ".git").exists() and not root.is_relative_to(p) and not runtime_root.is_relative_to(p)
        for p in (workspace_root, *workspace_root.parents)
    )
    if (
        inside_other_checkout
        or workspace_root.is_relative_to(root)
        or workspace_root.is_relative_to(root.parent / "workspaces")
    ):
        raise ValueError("Use a separate pilot workspace root")
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "results.jsonl"
    with _batch_lock(results_dir / ".pilot.lock"):
        token = role_token(token_env, forbidden=ADMIN_ENV)
        if token and any(token in field for task in selected for field in (task.id, task.repo)):
            raise ValueError("Credential in public pilot metadata")
        prior = _latest(path, recover=True)
        if prior.keys() - set(ids):
            raise ValueError("Existing results include tasks outside the sample")
        _cohort(path, selected)
        pending = [
            t
            for t in selected
            if (prior.get(t.id, {}).get("verdict") in retry if retry else t.id not in prior)
        ]
        if not pending:
            return path
        if not token:
            raise ValueError("Evaluation token required")
        workspace_root.mkdir(parents=True, exist_ok=True)
        locks = {target.casefold(): Lock() for _, target, _ in targets.values()}
        write_lock = Lock()
        counts = Counter(row["verdict"] for row in prior.values())
        finished = 0

        def process(task):
            nonlocal finished
            attempt = uuid4().hex
            owned = workspace_root / attempt
            created = False
            try:
                try:
                    owned.mkdir()
                    created = True
                    mapping = targets.get(task.id)
                    if (
                        not mapping
                        or mapping[0].casefold() != task.repo.casefold()
                        or mapping[2] not in ("ready", "missing")
                    ):
                        raise ValueError("No usable fork mapping for this task")
                    target = mapping[1]
                    result = _evaluate(
                        task,
                        target,
                        owned / "checkout",
                        root,
                        attempt,
                        with_baseline,
                        locks[target.casefold()],
                        token,
                        org,
                        checkout_timeout,
                    )
                except Exception as exc:
                    result = _error(exc)
                row = _safe(
                    dict(
                        task_id=task.id,
                        repo=task.repo,
                        attempt=attempt,
                        sample_size=len(ids),
                        with_baseline=with_baseline,
                        **result,
                    ),
                    token,
                )
                line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                with write_lock:
                    with path.open("ab") as out:
                        out.write(line)
                        out.flush()
                        os.fsync(out.fileno())
                    if task.id in prior:
                        counts.subtract([prior[task.id]["verdict"]])
                    counts.update([row["verdict"]])
                    finished += 1
                    print(
                        f"Sample {sum(counts.values())}/{len(ids)} (attempt {finished}/{len(pending)}) {dict(+counts)}",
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


def summarize(path):
    rows = _latest(path)
    companion = path.with_suffix(".sample.json")
    cohort = (
        json.loads(companion.read_text(encoding="utf-8"))
        if companion.exists()
        else {k: r["repo"] for k, r in rows.items()}
    )
    n = max([len(cohort), *(r.get("sample_size", 0) for r in rows.values())])
    if rows.keys() - cohort.keys():
        raise ValueError("Result file contains tasks outside the recorded sample")
    counts = {key: 0 for key in VERDICTS}
    times, first, details, pairs = [], [], [], Counter()
    deepened = 0
    for key, repo in cohort.items():
        row = rows.get(key, {})
        verdict = row.get("verdict")
        if verdict:
            counts[verdict] += 1
        if any(
            arm.get("deepened")
            and arm.get("verdict") in ("passed", "failed", "no_signal", "timeout", "api_error")
            for arm in (row, row.get("baseline", {}))
        ):
            deepened += 1
        if verdict in ("passed", "failed"):
            if row.get("elapsed_seconds") is not None:
                times.append(row["elapsed_seconds"])
            if row.get("push_started") and row.get("first_check"):
                first.append(
                    (_timestamp(row["first_check"]) - _timestamp(row["push_started"])).total_seconds()
                )
        baseline = row.get("baseline", {}).get("verdict")
        if row.get("with_baseline") or baseline:
            pairs[baseline or "not_run", verdict] += 1
        details.append(
            dict(
                task_id=key,
                repo=repo,
                verdict=verdict,
                baseline=baseline,
                elapsed_seconds=row.get("elapsed_seconds"),
                actions_url=_report_url(row.get("actions_url")),
            )
        )
    times.sort()
    return dict(
        sample_size=n,
        recorded=len(rows),
        pending=n - len(rows),
        verdicts=counts,
        deepened=deepened,
        overall=_proportion(counts["passed"], n),
        adjusted=_proportion(counts["passed"], n - sum(counts[v] for v in ENVIRONMENT_ERRORS)),
        latency=dict(
            median=median(times) if times else None,
            p90=times[math.ceil(0.9 * len(times)) - 1] if times else None,
            maximum=max(times, default=None),
            first_check_median=median(first) if first else None,
        ),
        baseline_pairs=[dict(baseline=b, repair=r, count=c) for (b, r), c in sorted(pairs.items())],
        effective=pairs["failed", "passed"],
        tasks=details,
    )


def write_report(path, out):
    summary = summarize(path)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    lines = [
        "# Reference repair pilot",
        "",
        f"Recorded {summary['recorded']} of {summary['sample_size']} sampled tasks.",
        "",
        "| Verdict | Tasks |",
        "|---|---:|",
    ]
    lines.extend(f"| {v} | {n} |" for v, n in summary["verdicts"].items())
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
            "The adjusted population excludes checkout_failed, push_rejected, api_error and error.",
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
    if summary["baseline_pairs"]:
        lines.extend(["", "| Baseline | Repair | Tasks |", "|---|---|---:|"])
        lines.extend(f"| {p['baseline']} | {p['repair']} | {p['count']} |" for p in summary["baseline_pairs"])
        lines.extend(["", f"The baseline failed and the repair passed for {summary['effective']} tasks."])
    lines.extend(["", "| Task | Repository | Verdict | Seconds | Actions |", "|---|---|---|---:|---|"])
    for r in summary["tasks"]:
        lines.append(
            f"| {r['task_id']} | {r['repo']} | {r['verdict'] or 'pending'} | "
            f"{r['elapsed_seconds'] if r['elapsed_seconds'] is not None else '—'} | {r['actions_url'] or '—'} |"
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
    run = actions.add_parser("run")
    run.add_argument("--task-file", "--sample", type=Path, required=True)
    run.add_argument("--import-dir", type=Path, required=True)
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument(
        "--workspace-root", type=Path, help="Defaults to pilot-workspaces beside the import directory"
    )
    run.add_argument("--results-dir", type=Path, required=True)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--with-baseline", action="store_true")
    run.add_argument("--retry", choices=VERDICTS, action="append", default=[])
    run.add_argument("--checkout-timeout", type=float, default=CHECKOUT_TIMEOUT)
    run.add_argument("--eval-token-env", default=EVAL_ENV)
    run.add_argument("--org", default=DEFAULT_ORG)
    report = actions.add_parser("report")
    report.add_argument("--results", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True)


def run_cli(args):
    if args.action == "sample":
        ids = sample_tasks(read_tasks(args.tasks), args.count, args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(key + "\n" for key in ids), encoding="utf-8", newline="\n")
    elif args.action == "report":
        write_report(args.results, args.out)
    else:
        keys = [s.strip() for s in args.task_file.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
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
        )
    return 0
