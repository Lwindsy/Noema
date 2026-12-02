import json
from dataclasses import asdict

import pytest

from agents.ci.bench.task import Task, read_tasks, utc_timestamp, write_tasks


@pytest.fixture
def record():
    return dict(
        id="crb-example-aaaaaaaa",
        source="crb",
        split="dev",
        language="python",
        repo="owner/example",
        failed_sha="a" * 40,
        failed_at="2025-03-30T00:00:00Z",
        workflow_path=".github/workflows/ci.yml",
        job_name="build",
        step_name="tests",
        repro_command=None,
        env=None,
        log_snapshot="logs/crb-example-aaaaaaaa.txt",
        reference_fix_sha="b" * 40,
        failed_jobs=[{"job_name": "build", "steps": ["tests"]}],
    )


def test_task_round_trip(tmp_path, record):
    second = dict(record, repro_command="pytest", env={"image": "python:3.12", "setup": []})
    path = tmp_path / "tasks.jsonl"
    write_tasks(path, (Task(**item) for item in (record, second)))
    assert [asdict(task) for task in read_tasks(path)] == [record, second]
    assert b"\r" not in path.read_bytes()


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("split", "validation"),
        ("failed_sha", "a" * 39),
        ("reference_fix_sha", "x" * 40),
        ("failed_at", "2025-02-30T00:00:00Z"),
        ("env", []),
        ("repro_command", 123),
        ("failed_jobs", None),
        ("failed_jobs", {"job_name": "build", "steps": []}),
        ("failed_jobs", [{}]),
        ("failed_jobs", [{"job_name": 1, "steps": []}]),
        ("failed_jobs", [{"job_name": "build", "steps": "tests"}]),
        ("failed_jobs", [{"job_name": "build", "steps": [4]}]),
        ("failed_jobs", [{"job_name": "build", "steps": [], "diff": "patch"}]),
    ],
)
def test_invalid_field(tmp_path, record, field, invalid):
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps(dict(record, **{field: invalid})), encoding="utf-8")
    with pytest.raises(ValueError, match="tasks.jsonl:1:"):
        list(read_tasks(path))


def test_missing_field_reports_line(tmp_path, record):
    path = tmp_path / "tasks.jsonl"
    complete = json.dumps(record)
    del record["env"]
    path.write_text(complete + "\n" + json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="tasks.jsonl:2:.*env"):
        list(read_tasks(path))


def test_read_first_version_without_failed_jobs(tmp_path, record):
    del record["failed_jobs"]
    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps(record), encoding="utf-8")
    (task,) = read_tasks(path)
    assert task.failed_jobs == []


def test_normalize_offset_across_day_boundary():
    assert utc_timestamp("2025-03-30T00:15:07.999+01:00") == "2025-03-29T23:15:07Z"


@pytest.mark.parametrize("value", ["2025-03-30", "2025-03-30T00:15:07", "yesterday", None])
def test_reject_ambiguous_or_invalid_date(value):
    with pytest.raises(ValueError, match="Invalid timestamp"):
        utc_timestamp(value)
