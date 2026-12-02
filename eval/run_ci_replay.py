"""Chronological, resumable CI repair experiments."""

import argparse
import json
import os
import platform
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryFile, mkdtemp
from time import monotonic

from agents.ci.bench.crb_import import parquet_sha256
from agents.ci.bench.task import read_tasks
from agents.ci.environment.local_env import NO_DOSSIER_SIGNATURE
from agents.ci.environment.workspace import remove_readonly
from agents.ci.experiment.pilot import timing_stats
from agents.ci.experiment.replay_config import credential_names, validate_config
from agents.ci.fileio import artifact_path
from agents.ci.github.eval_forks import fork_target, validated_plan
from agents.ci.github.github_api import DEFAULT_ORG
from agents.ci.locks import directory_lock
from agents.ci.redact import redact_text
from agents.ci.repair.fix_flow import initial_result
from agents.ci.repair.task_runner import (
    check_environment,
    credential_cleaner,
    describe_error,
    finish_result,
    run_task,
    save,
)
from agents.ci.repro.docker import _CLIENT_VARS, CONTAINER_LABEL, TIMEOUT_EXIT, docker_control, remove_container
from agents.ci.skills import replay_skills
from eval.run_gaia import REPO_ROOT, _git_commit, _read_json, _wilson, completed_jobs, existing_result, run_worker


def worker_env(config, *, envcheck=False):
    allowed = {"PATH", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "TMPDIR"}
    if os.name == "nt":
        allowed.update(("USERPROFILE", "APPDATA"))
    if config["backend"]["kind"] == "docker":
        allowed.update(_CLIENT_VARS)
    if envcheck:
        allowed.difference_update(name.upper() for name in credential_names(config))
    else:
        allowed.update(credential_names(config))
    return {
        **{k: os.environ[k] for k in os.environ if k in allowed or k.upper() in allowed},
        "PYTHONPATH": str(REPO_ROOT),
        "PYTHONUTF8": "1",
        "NOEMA_AUTO_SKILL_EVOLUTION": "0",
    }


def _remaining(path, start, timeout):
    elapsed, since = _read_json(path) if path.exists() else (0, None)
    now = monotonic()
    if since is not None:
        elapsed += now - since
    return timeout - (now - start - elapsed)


def _cleanup_worker(owned, config, failed):
    errors = []
    if failed and config["backend"]["kind"] == "docker":
        try:
            ids = docker_control(
                "ps", "-aq", "--filter", f"label={CONTAINER_LABEL}", "--filter", f"name=^/noema-ci-{owned.name}-"
            )
            for cid in ids.splitlines():
                remove_container(cid, discard_anonymous=True)
        except Exception:
            errors.append("Worker container cleanup failed.")
    try:
        shutil.rmtree(owned, onerror=remove_readonly)
    except OSError:
        errors.append("Worker workspace cleanup failed.")
    return errors


def run_one(task, config, root, out, work_root, *, url=None):
    directory = artifact_path(out, "tasks", task.id, "")
    directory.mkdir(parents=True, exist_ok=True)
    owned = Path(mkdtemp(prefix="replay-", dir=work_root))
    start = monotonic()
    timer = directory / "outer_clock.json"
    timer.unlink(missing_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "eval.run_ci_replay",
        "worker",
        "--out",
        str(out),
        "--import-dir",
        str(root),
        "--workspace-root",
        str(owned),
        "--task",
        task.id,
    ]
    if url is not None:
        cmd += ["--url", url]
    status, reason = "error", ""
    log = directory / "worker.log"
    clean = credential_cleaner(config)
    try:
        # Only sanitized output may reach the persistent task directory.
        with TemporaryFile() as output:
            try:
                status = run_worker(
                    cmd,
                    cwd=owned,
                    env=worker_env(config),
                    log_path=os.dup(output.fileno()),
                    remaining=lambda: _remaining(timer, start, config["task_timeout_seconds"]),
                )
                result = existing_result(directory)
                if status == "ok" and result is None:
                    status = "crash"
            except Exception as exc:
                status, reason = "error", describe_error(exc, clean)
            if status == "ok":
                log.unlink(missing_ok=True)
            else:
                output.seek(0)
                log.write_bytes(clean(output.read().decode("utf-8", "replace"))[-4000:].encode("utf-8"))
    finally:
        errors = _cleanup_worker(owned, config, status != "ok")
    if status != "ok":
        result = existing_result(directory) if "skills" in config else None
        if result is None:
            result = initial_result(task.id, config["arm"], config["repair"]["model"])
            result["reason"] = reason or f"Worker {status}. See worker.log."
            return finish_result(result, directory, start, errors, config)
    if errors:
        result["cleanup_errors"].extend(errors)
        save(directory / "result.json", result)
    return result


def _now():
    return datetime.now(timezone.utc).isoformat()


def _runtime_config(config, directory):
    directory = Path(directory)
    if config["outer"]["kind"] == "github":
        outer = config["outer"]
        config = config | dict(outer=outer | dict(forks_plan=str((directory / outer["forks_plan"]).resolve())))
    if "skills" in config:
        skills = config["skills"]
        config = config | dict(skills=skills | dict(base_run=str((directory / skills["base_run"]).resolve())))
    return config


def _check_base(config, identity, commit):
    base = Path(config["skills"]["base_run"])
    run = _read_json(base / "run.json")
    ignored = {"run_name", "arm", "skills", "workers", "total_cost_usd"}
    comparable = lambda c: {k: v for k, v in c.items() if k not in ignored}
    if (
        run["config"]["arm"] != "no-skill"
        or comparable(run["config"]) != comparable(identity["config"])
        or not commit
        or run.get("git_commit") != commit
        or run.get("stop_reason") != "complete"
        or any(run.get(k) != identity[k] for k in ("task_ids", "manifest_sha256"))
    ):
        raise ValueError("Incompatible or unfinished no-skill base run")
    for tid in identity["task_ids"]:
        r = existing_result(artifact_path(base, "tasks", tid, ""))
        if (
            not r
            or r.get("task_id") != tid
            or r.get("arm") != "no-skill"
            or r.get("verdict") not in {"fixed", "rejected", "gave_up", "budget_exceeded", "error"}
            or run["tasks"].get(tid) != r["verdict"]
        ):
            raise ValueError(f"Missing or incompatible base result for {tid}")


def _selected_tasks(config_path, config, root):
    manifest = artifact_path(root, "tasks", config["split"], ".jsonl")
    tasks = sorted(read_tasks(manifest), key=lambda t: (t.failed_at, t.id))
    if config.get("task_file"):
        ids = set((Path(config_path).parent / config["task_file"]).read_text(encoding="utf-8").split())
        tasks = [t for t in tasks if t.id in ids]
        if ids - {t.id for t in tasks}:
            raise ValueError("Selected task outside the requested split")
    task_ids = [t.id for t in tasks]
    if len(set(task_ids)) != len(tasks) or any(t.split != config["split"] for t in tasks):
        raise ValueError("Invalid task manifest for the selected split")
    return manifest, tasks


def replay(config_path, root, out, work_root):
    root, out, work_root = (Path(p).resolve() for p in (root, out, work_root))
    config = validate_config(_read_json(config_path))
    manifest, tasks = _selected_tasks(config_path, config, root)
    task_ids = [t.id for t in tasks]
    out.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    with directory_lock(out / ".replay.lock"):
        (out / "tasks").mkdir(exist_ok=True)
        path = out / "run.json"
        identity = dict(config=config, manifest_sha256=parquet_sha256(manifest), task_ids=task_ids)
        record = (
            _read_json(path)
            if path.exists()
            else dict(**identity, git_commit=_git_commit(), platform=platform.platform(), started_at=_now())
        )
        if any(record.get(k) != v for k, v in identity.items()):
            raise ValueError("Cannot resume a different configuration or dataset in this directory")
        # Workers resolve configuration paths in the same context as the original invocation.
        record.setdefault("config_directory", str(Path(config_path).resolve().parent))
        if "skills" in config:
            config = _runtime_config(config, record["config_directory"])
            commit = _git_commit()
            if record["git_commit"] != commit:
                raise ValueError("Cannot resume a skill arm with different code")
            _check_base(config, identity, commit)
        record.update(ended_at=None, stop_reason="running")
        save(path, record)
        results, pending = {}, []
        for task in tasks:
            prev = existing_result(artifact_path(out, "tasks", task.id, ""))
            if prev is None:
                pending.append(task)
            else:
                results[task.id] = prev
        if "skills" in config:
            if list(results) != task_ids[: len(results)]:
                raise ValueError("Skill results must form a chronological prefix")
            for task in tasks[: len(results)]:
                if not results[task.id]["skill_updates_complete"]:
                    if task.id != task_ids[len(results) - 1]:
                        raise ValueError("Later tasks exist after an unfinished skill update")
                    results[task.id] = replay_skills.complete(
                        task, config, out / "tasks" / task.id, credential_cleaner(config)
                    )
        spent = sum(r["usage"]["cost_usd"] for r in results.values())
        limit = config["total_cost_usd"]
        reserve = (config["budget"]["cost_usd"] or 0) * 1.25

        def admit(active):
            return spent < limit and spent + (active + 1) * reserve <= limit

        def execute(task):
            start = monotonic()
            try:
                return run_one(task, config, root, out, work_root)
            except Exception as exc:
                directory = artifact_path(out, "tasks", task.id, "")
                directory.mkdir(exist_ok=True, parents=True)
                if "skills" in config and (saved := existing_result(directory)) is not None:
                    return saved
                result = initial_result(task.id, config["arm"], config["repair"]["model"])
                result["reason"] = describe_error(exc, credential_cleaner(config))
                return finish_result(result, directory, start, [], config)

        for task, future in completed_jobs(pending, config["workers"], execute, admit):
            result = future.result()
            if "skills" in config:
                result = replay_skills.complete(task, config, out / "tasks" / task.id, credential_cleaner(config))
            results[task.id] = result
            spent += result["usage"]["cost_usd"]
        reason = "complete"
        if len(results) < len(tasks):
            reason = "cost_limit" if spent >= limit else "insufficient_headroom"
        record.update(
            ended_at=_now(),
            stop_reason=reason,
            cost_usd=spent,
            cost_over_limit=spent > limit,
            tasks={i: results[i]["verdict"] if i in results else "not_started" for i in task_ids},
        )
        save(path, record)
        return record


def _check_one(task, config_path, config, root, work_root):
    owned = Path(mkdtemp(prefix="envcheck-", dir=work_root))
    result = {"status": "error"}
    deadline = monotonic() + config["task_timeout_seconds"]
    try:
        cmd = [
            sys.executable,
            "-m",
            "eval.run_ci_replay",
            "worker",
            "--envcheck-config",
            str(config_path),
            "--out",
            str(owned),
            "--import-dir",
            str(root),
            "--workspace-root",
            str(owned),
            "--task",
            task.id,
        ]
        status = run_worker(
            cmd,
            cwd=owned,
            env=worker_env(config, envcheck=True),
            log_path=os.devnull,
            remaining=lambda: deadline - monotonic(),
        )
        if status == "ok":
            result = _read_json(owned / "local_env.json")
        else:
            result["reason"] = f"Environment worker {status}."
    finally:
        errors = _cleanup_worker(owned, config, result["status"] == "error")
    if errors:
        result.update(status="error", reason=" ".join(filter(None, [result.get("reason"), *errors])))
    return result


def _blocker_category(reason):
    kind, colon, detail = reason.partition(":")
    action_kind = kind.partition("(")[0].strip()
    if colon and action_kind in ("setup action", "failed action"):
        action = re.split(r"[@(]", detail, maxsplit=1)[0].strip()
        if re.fullmatch(r"(?:docker://)?[\w./-]+(?::[\w.-]+)?", action):
            return f"{action_kind}: {action}"
        return action_kind
    return kind.strip()


def _not_reproduced_reasons(record):
    runs = record["reproduction"]
    missing = NO_DOSSIER_SIGNATURE in record["notes"]
    return {
        "timeout": any(r["exit_code"] == TIMEOUT_EXIT for r in runs),
        "zero exit": any(r["exit_code"] == 0 for r in runs),
        "signature mismatch": not missing
        and any(r["exit_code"] not in (0, TIMEOUT_EXIT, None) and not r["signature_matched"] for r in runs),
        "no dossier signature": missing,
    }


def envcheck(config_path, root, out, work_root):
    config_path, root, out, work_root = (Path(p).resolve() for p in (config_path, root, out, work_root))
    config = validate_config(_read_json(config_path))
    _, tasks = _selected_tasks(config_path, config, root)
    plan = config["outer"].get("forks_plan")
    forks = validated_plan(_read_json(config_path.parent / plan), DEFAULT_ORG) if plan else []
    out.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)
    statuses, blockers, by_repo, failures = Counter(), Counter(), defaultdict(Counter), Counter()
    not_reproduced = Counter()
    with directory_lock(out / ".replay.lock"):
        for task in tasks:
            path = artifact_path(out, "tasks", task.id, "") / "local_env.json"
            if path.exists():
                record = _read_json(path)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    record = _check_one(task, config_path, config, root, work_root)
                except Exception as exc:
                    record = dict(status="error", reason=describe_error(exc, lambda s: redact_text(s)[0]))
                save(path, record)
            status = record["status"]
            statuses[status] += 1
            by_repo[fork_target(task, forks) or task.repo][status] += 1
            if status == "blocked":
                blockers.update(_blocker_category(reason) for reason in record["blockers"])
            if status == "not_reproduced":
                not_reproduced.update(_not_reproduced_reasons(record))
            if status == "setup_failed":
                for step, attempt in enumerate(record["setup"], 1):
                    if attempt["exit_code"] != 0:
                        failures[step, attempt["exit_code"]] += 1
                        break
                else:
                    failures[None, None] += 1
        failed_steps = [dict(step=s, exit_code=code, count=n) for (s, code), n in failures.items()]
        summary = dict(
            total=len(tasks),
            statuses=statuses,
            blockers=blockers,
            by_repo=by_repo,
            failed_steps=failed_steps,
            not_reproduced_reasons=not_reproduced,
        )
        save(out / "envcheck.json", summary)
        lines = ["# Environment check", "", f"Total: {len(tasks)}"]

        def table(columns, rows):
            lines.extend(["", "| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"])
            lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)

        table(["Status", "Tasks"], sorted(statuses.items()))
        table(["Blocker category", "Occurrences"], sorted(blockers.items()))
        table(["Not reproduced reason", "Tasks"], sorted(not_reproduced.items()))
        columns = sorted(statuses)
        table(
            ["Repository", *columns],
            ([repo, *(counts[s] for s in columns)] for repo, counts in sorted(by_repo.items())),
        )
        table(["Setup step", "Exit code", "Tasks"], ((r["step"], r["exit_code"], r["count"]) for r in failed_steps))
        (out / "envcheck.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def _review_outer_pairs(directory):
    trace = directory / "trace.jsonl"
    rounds = {}
    if trace.is_file():
        with trace.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                try:
                    event = json.loads(line)
                except ValueError:
                    break
                if event.get("event") == "flow_gate" and event["gate"] in ("review", "outer") and "round" in event:
                    rounds.setdefault(event["round"], {})[event["gate"]] = event["status"]
    return [(g["review"], g["outer"]) for g in rounds.values() if "review" in g and "outer" in g]


def report(out):
    record = _read_json(out / "run.json")
    rows = [r for i in record["task_ids"] if (r := existing_result(artifact_path(out, "tasks", i, ""))) is not None]
    counts = Counter(r["verdict"] for r in rows)
    n, fixed = len(record["task_ids"]), counts["fixed"]
    lo, hi = _wilson(fixed, n)
    lines = ["| Verdict | Tasks |", "|---|---:|"]
    for v in ("fixed", "rejected", "gave_up", "budget_exceeded", "error"):
        lines.append(f"| {v} | {counts[v]} |")
    lines += [
        f"| Not started | {n - len(rows)} |",
        f"| Triage blocked | {sum(r['triage_blocked'] for r in rows)} |",
        f"| Fixed / selected (95% Wilson) | {fixed}/{n} ({100 * fixed / n:.2f}%, {100 * lo:.2f}–{100 * hi:.2f}%) |"
        if n
        else "| Fixed / selected (95% Wilson) | — |",
        "",
        "| Gate | Fail | Error |",
        "|---|---:|---:|",
    ]
    for gate in ("policy", "inner", "review", "outer"):
        fail, error = (sum(r["gate_counts"][gate][s] for r in rows) for s in ("fail", "error"))
        lines.append(f"| {gate} | {fail} | {error} |")
    environments = Counter(r.get("local_env", {}).get("status", "unrecorded") for r in rows)
    lines += ["", "| Local environment | Tasks |", "|---|---:|"]
    lines.extend(f"| {status} | {count} |" for status, count in sorted(environments.items()))
    pairs = Counter(pair for r in rows for pair in _review_outer_pairs(artifact_path(out, "tasks", r["task_id"], "")))
    lines += ["", "| Review | Outer CI | Candidates |", "|---|---|---:|"]
    lines.extend(f"| {review} | {outer} | {n} |" for (review, outer), n in sorted(pairs.items()))
    for role in ("repair", "review"):
        if effort := record["config"][role].get("reasoning_effort"):
            lines += ["", f"{role.capitalize()} reasoning effort: {effort}"]
    lines += ["", "| Per completed task | Median | P90 |", "|---|---:|---:|"]
    for key in ("cost_usd", "model_calls", "rounds", "wall_seconds"):
        stats = timing_stats([r.get(key, r["usage"].get(key)) for r in rows])
        lines.append(f"| {key} | {stats['median']} | {stats['p90']} |" if rows else f"| {key} | — | — |")
    lines += ["", f"Total cost (USD): {sum(r['usage']['cost_usd'] for r in rows):.6f}"]
    unknown = sorted({m for r in rows for m in r["unknown_prices"]})
    if unknown:
        lines.append("Estimated with default pricing: " + ", ".join(unknown))
    if record["config"]["split"] == "dev":
        lines += ["", "| Task | Verdict |", "|---|---|", *(f"| {r['task_id']} | {r['verdict']} |" for r in rows)]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="noema ci replay")
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("run", "worker", "report", "envcheck"):
        sub = commands.add_parser(name)
        sub.add_argument("--out", type=Path, required=True)
        if name != "report":
            sub.add_argument("--import-dir", type=Path, required=True)
            sub.add_argument("--workspace-root", type=Path, required=True)
        if name in ("run", "envcheck"):
            sub.add_argument("--config", type=Path, required=True)
        elif name == "worker":
            sub.add_argument("--task", required=True)
            sub.add_argument("--url")
            sub.add_argument("--envcheck-config", type=Path)
    args = parser.parse_args(argv)
    if args.action == "envcheck":
        summary = envcheck(args.config, args.import_dir, args.out, args.workspace_root)
        print(args.out / "envcheck.md")
        print(f"Total: {summary['total']}")
    elif args.action == "worker":
        if args.envcheck_config:
            config = validate_config(_read_json(args.envcheck_config))
        else:
            record = _read_json(args.out / "run.json")
            config = _runtime_config(validate_config(record["config"]), record["config_directory"])
        tasks = read_tasks(artifact_path(args.import_dir, "tasks", config["split"], ".jsonl"))
        task = next(t for t in tasks if t.id == args.task)
        if args.envcheck_config:
            check_environment(task, config, args.import_dir, args.workspace_root, args.url)
            return 0
        run_task(
            task,
            config,
            artifact_path(args.out, "tasks", task.id, ""),
            args.workspace_root,
            import_dir=args.import_dir,
            url=args.url,
            container_tag=args.workspace_root.name,
            defer_skill_updates=True,
        )
    else:
        if args.action == "run":
            replay(args.config, args.import_dir, args.out, args.workspace_root)
        markdown = report(args.out)
        (args.out / "report.md").write_text(markdown, encoding="utf-8")
        print(markdown, end="")
    return 0


if __name__ == "__main__":
    main()
