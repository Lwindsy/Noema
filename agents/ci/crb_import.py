"""Import CI-Repair-Bench snapshots for offline evaluation."""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from urllib.request import urlopen
from uuid import uuid4

from .task import Task, read_tasks, utc_timestamp, write_tasks


DATASET_URL = "https://huggingface.co/datasets/ci-benchmark-user/ci-repair-bench/resolve/main/ci_repair_dataset.parquet"
TEST_REPO_THRESHOLD = 6
EXPECTED = {"total_rows": 565, "test_repos": 19, "test_rows": 385, "dev_rows": 180}
ORACLE_FIELDS = ("diff", "changed_files", "error_type", "failure_types", "failure_subtypes", "failure_details")


def cached_parquet(cache: Path) -> Path:
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "ci_repair_dataset.parquet"
    if path.is_file():
        return path
    with tempfile.NamedTemporaryFile(dir=cache, suffix=".part", delete=False) as dest:
        partial = Path(dest.name)
    try:
        with urlopen(DATASET_URL, timeout=90) as response, partial.open("wb") as dest:
            shutil.copyfileobj(response, dest)
            length = response.headers.get("Content-Length")
            if length is not None and dest.tell() != int(length):
                raise OSError("Incomplete parquet download")
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def parquet_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parquet_rows(path: Path) -> Iterator[dict]:
    try:
        from pyarrow.parquet import ParquetFile
    except ImportError as exc:
        raise RuntimeError("Reading parquet requires pyarrow. Install noema[ci].") from exc
    with ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=4):
            yield from batch.to_pylist()


def _task_id(repo_name: str, sha: str, used: set[str]) -> str:
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", repo_name)
    for length in range(8, len(sha) + 1):
        candidate = f"crb-{safe_name}-{sha[:length]}"
        key = candidate.casefold()
        if key not in used:
            used.add(key)
            return candidate
    raise ValueError(f"Cannot generate a unique task ID for {repo_name} at {sha}")


def _write_text(path: Path, text: str) -> None:
    path.write_text(text.replace("\r\n", "\n").replace("\r", "\n"), encoding="utf-8", newline="\n")


def _write_json(path: Path, data: dict) -> None:
    _write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _log_job(log: dict) -> str | None:
    # CRB stores the job label in step_name when job_name is null.
    return log.get("job_name") or log.get("step_name")


def write_log_snapshot(path: Path, segments: Iterable[tuple[str | None, str]]) -> None:
    """Frame job logs by physical LF lines, retaining carriage returns and missing final LFs."""
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for job, body in segments:
            partial = bool(body) and not body.endswith("\n")
            count = body.count("\n") + int(partial)
            suffix = " | no-final-lf" if partial else ""
            label = json.dumps(job, ensure_ascii=False)
            stream.write(f"=== job: {label} | lines: {count}{suffix} ===\n")
            stream.write(body.replace("\\", "\\\\").replace("\r", "\\r"))
            if partial:
                stream.write("\n")


_LOG_HEADER = re.compile(r"=== job: (.+) \| lines: ([0-9]+)( \| no-final-lf)? ===\n")


def read_log_snapshot(path: Path) -> list[tuple[str | None, str]]:
    """Read each counted body verbatim, including lines that resemble segment headers."""
    segments = []
    with path.open(encoding="utf-8", newline="\n") as stream:
        for header in stream:
            match = _LOG_HEADER.fullmatch(header)
            if not match:
                raise ValueError(f"Invalid log header in {path}")
            job = json.loads(match[1])
            if job is not None and not isinstance(job, str):
                raise ValueError(f"Invalid job label in {path}")
            lines = []
            for _ in range(int(match[2])):
                line = stream.readline()
                if not line.endswith("\n"):
                    raise ValueError(f"Truncated log segment in {path}")
                lines.append(line)
            body = "".join(lines)
            if match[3]:
                if not body:
                    raise ValueError(f"Invalid empty log segment in {path}")
                body = body[:-1]
            body = re.sub(r"\\([\\r])", lambda m: "\r" if m[1] == "r" else "\\", body)
            segments.append((job, body))
    return segments


def _write_row(row: dict, out: Path, used: set[str]) -> Task:
    name = row["repo_name"]
    owner = row["repo_owner"]
    if not all(isinstance(part, str) and part.strip() for part in (owner, name)):
        raise ValueError("repo_owner and repo_name must be non-empty strings")
    task_id = _task_id(name, row["sha_fail"], used)
    jobs = row.get("failed_jobs")
    if jobs is None:
        jobs = []
    logs = row.get("logs") or []
    if jobs:
        job_name = jobs[0]["job_name"]
        steps = jobs[0]["steps"]
    else:
        job_name = _log_job(logs[0]) if logs else None
        steps = []
    task = Task(
        id=task_id,
        source="crb",
        split="dev",
        language=row["language"].lower(),
        repo=f"{owner}/{name}",
        failed_sha=row["sha_fail"],
        failed_at=utc_timestamp(row["commit_date"]),
        workflow_path=row["workflow_path"],
        job_name=job_name,
        step_name=steps[0] if steps else None,
        failed_jobs=jobs,
        repro_command=None,
        env=None,
        log_snapshot=f"logs/{task_id}.txt",
        reference_fix_sha=row["sha_success"],
    )
    write_log_snapshot(out / task.log_snapshot, ((_log_job(log), log["log"]) for log in logs))
    _write_text(out / "workflows" / f"{task_id}.yml", row["workflow"])
    _write_json(out / "oracle" / f"{task_id}.json", {k: row[k] for k in ORACLE_FIELDS})
    return task


def import_rows(rows: Iterable[dict], out: Path, sha256: str) -> dict:
    """Stage snapshots as rows arrive, keeping only task metadata for the split."""
    out.parent.mkdir(parents=True, exist_ok=True)
    # A normal mkdir inherits the destination parent's ACL on Windows.
    scratch = out.parent / f".crb-staging-{uuid4().hex}"
    scratch.mkdir()
    try:
        staged = scratch / "dataset"
        for directory in ("tasks", "logs", "workflows", "oracle"):
            (staged / directory).mkdir(parents=True)
        groups = defaultdict(list)
        used = set()
        for number, row in enumerate(rows, 1):
            try:
                task = _write_row(row, staged, used)
            except (TypeError, ValueError, KeyError, IndexError, AttributeError) as exc:
                raise ValueError(f"Invalid CRB row {number}: {exc}") from exc
            groups[row["repo_name"]].append(task)
        stats = _write_splits(groups, staged, sha256)
        _publish(staged, out, scratch / "backup")
        return stats
    finally:
        shutil.rmtree(scratch)


def _write_splits(groups: dict[str, list[Task]], out: Path, sha256: str) -> dict:
    by_split = {"dev": [], "test": []}
    repo_totals = {"dev": 0, "test": 0}
    for group in groups.values():
        split = "test" if len(group) >= TEST_REPO_THRESHOLD else "dev"
        repo_totals[split] += 1
        by_split[split].extend(replace(task, split=split) for task in group)

    splits = {}
    dates = []
    for split, tasks in by_split.items():
        tasks.sort(key=lambda task: (task.failed_at, task.id))
        write_tasks(out / "tasks" / f"{split}.jsonl", tasks)
        dates.extend(task.failed_at for task in tasks)
        splits[split] = {"repos": repo_totals[split], "rows": len(tasks)}

    counts = {
        "total_rows": len(dates),
        "test_repos": repo_totals["test"],
        "test_rows": len(by_split["test"]),
        "dev_rows": len(by_split["dev"]),
    }
    ranked = sorted(groups, key=lambda name: (-len(groups[name]), name))
    stats = {
        "total_rows": len(dates),
        "repo_counts": {name: len(groups[name]) for name in ranked},
        "splits": splits,
        "failed_at": {"min": min(dates, default=None), "max": max(dates, default=None)},
        "parquet_sha256": sha256,
        "count_mismatches": {k: {"expected": v, "actual": counts[k]} for k, v in EXPECTED.items() if counts[k] != v},
    }
    _write_json(out / "stats.json", stats)
    return stats


def _previous_snapshots(out: Path) -> set[Path]:
    paths = set()
    for split in ("dev", "test"):
        index = out / "tasks" / f"{split}.jsonl"
        if index.exists():
            for task in read_tasks(index):
                if not re.fullmatch(r"crb-[A-Za-z0-9._-]+", task.id):
                    raise ValueError(f"Unexpected CRB task ID in {index}: {task.id!r}")
                for directory, ext in (("logs", "txt"), ("workflows", "yml"), ("oracle", "json")):
                    paths.add(Path(directory, f"{task.id}.{ext}"))
    return paths


def _publish(staged: Path, out: Path, backup: Path) -> None:
    if not out.exists():
        staged.rename(out)
        return
    lock = out / ".crb-publish"
    lock.mkdir()
    saved = []
    installed = []
    try:
        new = {p.relative_to(staged) for p in staged.rglob("*") if p.is_file()}
        for directory in ("tasks", "logs", "workflows", "oracle"):
            (out / directory).mkdir(exist_ok=True)
        # Remove obsolete snapshots listed in the previous indexes, preserving unrelated files.
        for rel in sorted(new | _previous_snapshots(out)):
            dest = out / rel
            if dest.is_file():
                (backup / rel).parent.mkdir(parents=True, exist_ok=True)
                dest.rename(backup / rel)
                saved.append(rel)
            if rel in new:
                (staged / rel).rename(dest)
                installed.append(rel)
    except BaseException:
        for rel in reversed(installed):
            (out / rel).unlink()
        for rel in reversed(saved):
            (backup / rel).rename(out / rel)
        raise
    finally:
        lock.rmdir()
