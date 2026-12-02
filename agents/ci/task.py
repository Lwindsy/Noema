"""Validated task records and offline JSON Lines I/O."""

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TypedDict


class FailedJob(TypedDict):
    job_name: str
    steps: list[str]


def utc_timestamp(value: str | datetime) -> str:
    """Require a timestamp with an explicit offset and render it in UTC."""
    try:
        if isinstance(value, str):
            if value.endswith("Z"):
                value = value[:-1] + "+00:00"
            value = datetime.fromisoformat(value)
        if not isinstance(value, datetime) or value.utcoffset() is None:
            raise ValueError
        return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid timestamp (expected an explicit time zone): {value!r}") from exc


@dataclass(frozen=True)
class Task:
    id: str
    source: str
    split: str
    language: str
    repo: str
    failed_sha: str
    failed_at: str
    workflow_path: str
    job_name: str | None
    step_name: str | None
    repro_command: str | None
    env: dict | None
    log_snapshot: str
    reference_fix_sha: str
    failed_jobs: list[FailedJob] = field(default_factory=list)

    def __post_init__(self) -> None:
        for key in ("id", "source", "language", "repo", "workflow_path", "log_snapshot"):
            value = getattr(self, key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{key} must be a non-empty string")
        if self.split not in ("dev", "test"):
            raise ValueError("split must be dev or test")
        for key in ("failed_sha", "reference_fix_sha"):
            value = getattr(self, key)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", value):
                raise ValueError(f"{key} must contain 40 hexadecimal characters")
        if utc_timestamp(self.failed_at) != self.failed_at:
            raise ValueError("failed_at must use UTC YYYY-MM-DDTHH:MM:SSZ")
        for key in ("job_name", "step_name", "repro_command"):
            if not isinstance(getattr(self, key), (str, type(None))):
                raise ValueError(f"{key} must be a string or null")
        if self.env is not None and not isinstance(self.env, dict):
            raise ValueError("env must be an object or null")
        if not isinstance(self.failed_jobs, list):
            raise ValueError("failed_jobs must be a list")
        for job in self.failed_jobs:
            if (
                not isinstance(job, dict)
                or job.keys() != {"job_name", "steps"}
                or not isinstance(job["job_name"], str)
                or not isinstance(job["steps"], list)
                or not all(isinstance(step, str) for step in job["steps"])
            ):
                raise ValueError("failed_jobs entries require a string job_name and a list of string steps")


def read_tasks(path: Path) -> Iterator[Task]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                yield Task(**json.loads(line))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc


def write_tasks(path: Path, tasks: Iterable[Task]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for task in tasks:
            stream.write(json.dumps(asdict(task), ensure_ascii=False) + "\n")
