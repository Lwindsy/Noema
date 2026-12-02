"""Command-line interface for Noema CI."""

import argparse
import json
import sys
from pathlib import Path

from . import fileio
from .adapters import get_adapter
from .bench.crb_import import cached_parquet, import_rows, parquet_rows, parquet_sha256, read_log_snapshot
from .bench.task import read_tasks
from .diagnosis.dossier import build_dossier, render_dossier
from .diagnosis.dossier_render import DEFAULT_MAX_TOKENS
from .diagnosis.triage import route, triage
from .experiment import pilot, validity
from .github import eval_forks
from .repair.policy import check_policy


def _load_dossier(args, *, dev_only=False):
    root = args.import_dir.resolve()
    for split in ("dev",) if dev_only else ("dev", "test"):
        manifest = root / "tasks" / f"{split}.jsonl"
        if not manifest.exists():
            continue
        for task in read_tasks(manifest):
            if task.id == args.task:
                if dev_only and (task.split != "dev" or task.log_snapshot != f"logs/{task.id}.txt"):
                    raise ValueError("Expected a development task and its own log snapshot")
                path = (
                    fileio.artifact_path(root, "logs", task.id, ".txt")
                    if dev_only
                    else (root / task.log_snapshot).resolve()
                )
                if path.parent != root / "logs":
                    raise ValueError("Expected a snapshot in the import's logs directory")
                return build_dossier(
                    task,
                    read_log_snapshot(path),
                    args.workspace,
                    max_tokens=getattr(args, "max_tokens", DEFAULT_MAX_TOKENS),
                )
    if dev_only:
        raise ValueError(f"Task outside the development manifest: {args.task}")
    raise ValueError(f"Task not found: {args.task}")


def main(argv: list[str]) -> int:
    if argv[:1] == ["replay"]:
        from eval.run_ci_replay import main as replay_main

        return replay_main(argv[1:])
    parser = argparse.ArgumentParser(prog="noema ci")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("replay", help="Run or report a CI repair experiment")
    eval_forks.register_cli(commands)
    pilot.register_cli(commands)
    validity.register_cli(commands)
    policy = commands.add_parser("policy", help="Check proposed changes against CI repair rules")
    policy.add_argument("--workspace", type=Path, required=True)
    policy.add_argument("--base", required=True)
    policy.add_argument("--language")
    importer = commands.add_parser("import-crb", help="Import CI-Repair-Bench into offline task files")
    importer.add_argument("--out", type=Path, required=True)
    importer.add_argument("--parquet", type=Path, help="Use a local parquet file")
    importer.add_argument("--cache", type=Path, default=Path("local-data/crb"))
    importer.add_argument("--allow-count-mismatch", action="store_true")
    dossier = commands.add_parser("dossier", help="Build an offline failure dossier")
    dossier.add_argument("--import-dir", type=Path, required=True)
    dossier.add_argument("--task", required=True)
    dossier.add_argument("--workspace", type=Path)
    dossier.add_argument("--json", action="store_true")
    dossier.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    classify = commands.add_parser("triage", help="Triage a development CI failure using offline rules")
    classify.add_argument("--task", required=True)
    classify.add_argument("--import-dir", type=Path, required=True)
    classify.add_argument("--workspace", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "policy":
            adapter = get_adapter(args.language, repo=args.workspace)
            if adapter is None:
                raise ValueError("No matching policy adapter; specify a supported --language")
            result = check_policy(args.workspace, args.base, adapter)
            print(json.dumps(result, indent=2))
            return {"pass": 0, "flag": 1, "reject": 2}[result["verdict"]]
        if args.command == "forks":
            return eval_forks.run_cli(args)
        if args.command == "pilot":
            return pilot.run_cli(args)
        if args.command == "validity":
            (validity.run if args.action == "run" else validity.report)(args)
            return 0
        if args.command == "dossier":
            data = _load_dossier(args)
            if args.json:
                print(json.dumps(data, ensure_ascii=False, indent=2))
            else:
                sys.stdout.write(render_dossier(data, args.max_tokens))
            return 0
        if args.command == "triage":
            result = triage(_load_dossier(args, dev_only=True))
            print(json.dumps(dict(result, route=route(result["category"], online=False)), ensure_ascii=False, indent=2))
            return 0
        path = args.parquet or cached_parquet(args.cache)
        stats = import_rows(parquet_rows(path), args.out, parquet_sha256(path))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")

    print(f"Imported {stats['total_rows']} tasks into {args.out}")
    for key, counts in stats["count_mismatches"].items():
        print(f"{key}: expected {counts['expected']}, got {counts['actual']}", file=sys.stderr)
    return int(bool(stats["count_mismatches"]) and not args.allow_count_mismatch)
