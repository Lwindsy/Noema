"""Command-line interface for Noema CI."""

import argparse
from pathlib import Path
import sys

from .crb_import import cached_parquet, import_rows, parquet_rows, parquet_sha256


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="noema ci")
    commands = parser.add_subparsers(dest="command", required=True)
    importer = commands.add_parser("import-crb", help="Import CI-Repair-Bench into offline task files")
    importer.add_argument("--out", type=Path, required=True)
    importer.add_argument("--parquet", type=Path, help="Use a local parquet file")
    importer.add_argument("--cache", type=Path, default=Path("local-data/crb"))
    importer.add_argument("--allow-count-mismatch", action="store_true")
    args = parser.parse_args(argv)
    try:
        path = args.parquet or cached_parquet(args.cache)
        stats = import_rows(parquet_rows(path), args.out, parquet_sha256(path))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")

    print(f"Imported {stats['total_rows']} tasks into {args.out}")
    for key, counts in stats["count_mismatches"].items():
        print(f"{key}: expected {counts['expected']}, got {counts['actual']}", file=sys.stderr)
    return int(bool(stats["count_mismatches"]) and not args.allow_count_mismatch)
