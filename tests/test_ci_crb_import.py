import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import Mock

import pytest

from agents import main as noema
from agents.ci import cli
from agents.ci.crb_import import import_rows, parquet_rows
from agents.ci.task import read_tasks


def row(repo, number):
    return {
        "repo_owner": "fork-owner", "repo_name": repo, "language": "Python",
        "sha_fail": f"abcdef01{number:032x}", "sha_success": "a" * 40,
        "commit_date": f"2025-02-{number % 3 + 1:02d}T01:00:00+02:00",
        "workflow_path": ".github/workflows/check.yml", "workflow": "name: checks\r\n",
        "failed_jobs": [{"job_name": "build", "steps": ["test", "upload"]}],
        "logs": [{"job_name": "build", "step_name": "test", "log": "first\r\nsecond"},
                 {"job_name": "build", "step_name": "upload", "log": "last\r"}],
        "diff": "reference patch", "changed_files": ["example.py"], "error_type": ["e"],
        "failure_types": ["t"], "failure_subtypes": ["s"], "failure_details": [{"note": "n"}],
    }


def snapshot(out):
    return {p.relative_to(out): p.read_bytes() for p in out.rglob("*") if p.is_file()}


def test_split_case_collisions_and_repeatability(tmp_path):
    rows = [row("Project", i) for i in range(5)] + [row("project", i) for i in range(6)]
    out = tmp_path / "output"
    stats = import_rows(iter(rows), out, "source hash")
    assert stats["repo_counts"] == {"Project": 5, "project": 6}
    assert stats["splits"] == {"dev": {"repos": 1, "rows": 5}, "test": {"repos": 1, "rows": 6}}
    assert stats["total_rows"] == 11
    assert stats["parquet_sha256"] == "source hash"
    assert stats["failed_at"] == {"min": "2025-01-31T23:00:00Z", "max": "2025-02-02T23:00:00Z"}
    tasks = []
    for split in ("dev", "test"):
        records = list(read_tasks(out / "tasks" / f"{split}.jsonl"))
        assert records == sorted(records, key=lambda t: (t.failed_at, t.id))
        assert all(t.split == split and t.language == "python" for t in records)
        assert {t.repo for t in records} == {"fork-owner/" + ("Project" if split == "dev" else "project")}
        tasks.extend(records)
    assert len({t.id.casefold() for t in tasks}) == len(rows)
    assert any(len(t.id.rsplit("-", 1)[1]) > 8 for t in tasks)
    before = snapshot(out)
    assert all(b"\r" not in content for content in before.values())
    import_rows(iter(rows), out, "source hash")
    assert snapshot(out) == before


def test_snapshots_and_oracle(tmp_path):
    original = row("unsafe:name?", 1)
    import_rows([original], tmp_path, "abc")
    task, = read_tasks(tmp_path / "tasks/dev.jsonl")
    assert task.id == "crb-unsafe_name_-abcdef01"
    assert (task.job_name, task.step_name) == ("build", "test")
    assert task.repo == "fork-owner/unsafe:name?"
    assert task.env is task.repro_command is None
    assert task.failed_sha == original["sha_fail"]
    assert task.reference_fix_sha == original["sha_success"]
    assert task.workflow_path == original["workflow_path"]
    assert (tmp_path / task.log_snapshot).read_bytes() == (
        b"=== job: build / step: test ===\nfirst\nsecond\n=== job: build / step: upload ===\nlast\n"
    )
    assert (tmp_path / "workflows" / f"{task.id}.yml").read_bytes() == b"name: checks\n"
    oracle = json.loads((tmp_path / "oracle" / f"{task.id}.json").read_text(encoding="utf-8"))
    fields = {"diff", "changed_files", "error_type", "failure_types", "failure_subtypes", "failure_details"}
    assert oracle == {k: original[k] for k in fields}
    assert fields.isdisjoint(json.loads((tmp_path / "tasks/dev.jsonl").read_text(encoding="utf-8")))


def test_fallback_and_reimport(tmp_path):
    out = tmp_path / "dataset"
    item = dict(row("first", 1), failed_jobs=[], logs=[{"step_name": "lint", "log": "message"}])
    import_rows([item], out, "abc")
    task, = read_tasks(out / "tasks/dev.jsonl")
    assert (task.job_name, task.step_name) == ("lint", "lint")
    unrelated = out / "logs" / "notes.txt"
    unrelated.write_text("keep", encoding="utf-8")
    before = snapshot(out)
    with pytest.raises(ValueError, match="row 2: Invalid timestamp"):
        import_rows([row("second", 2), dict(item, commit_date="invalid")], out, "def")
    assert snapshot(out) == before
    import_rows([row("second", 2)], out, "def")
    assert unrelated.read_bytes() == b"keep"
    assert not (out / task.log_snapshot).exists()
    assert not (out / "oracle" / f"{task.id}.json").exists()
    assert not (out / "workflows" / f"{task.id}.yml").exists()


@pytest.mark.parametrize(("override", "expected_exit"), [([], 1), (["--allow-count-mismatch"], 0)])
def test_console_dispatch(tmp_path, monkeypatch, capsys, override, expected_exit):
    parquet = tmp_path / "fixture.parquet"
    parquet.write_bytes(b"parquet stand-in")
    out = tmp_path / "output"
    reader = Mock(return_value=iter([row("demo", 1)]))
    monkeypatch.setattr(cli, "parquet_rows", reader)
    monkeypatch.setattr(cli, "cached_parquet", Mock(side_effect=AssertionError("unexpected download")))
    monkeypatch.setattr(sys, "argv", ["noema", "ci", "import-crb", "--parquet", str(parquet),
                                      "--out", str(out), *override])
    with pytest.raises(SystemExit) as result:
        noema.main()
    assert result.value.code == expected_exit
    reader.assert_called_once_with(parquet)
    stats = json.loads((out / "stats.json").read_text(encoding="utf-8"))
    assert stats["count_mismatches"]["test_repos"] == {"expected": 19, "actual": 0}
    assert stats["parquet_sha256"] == hashlib.sha256(parquet.read_bytes()).hexdigest()
    assert "total_rows: expected 565, got 1" in capsys.readouterr().err


def test_original_cli_help(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["noema", "--help", "ci"])
    with pytest.raises(SystemExit) as result:
        noema.main()
    assert result.value.code == 0
    assert "Usage: noema [options] [prompt]" in capsys.readouterr().out


def test_optional_dependency_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyarrow", None)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", None)
    with pytest.raises(RuntimeError, match=r"pyarrow.*noema\[ci\]"):
        next(parquet_rows(Path("unused.parquet")))
