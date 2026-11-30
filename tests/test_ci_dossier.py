import json
import os
import subprocess
from dataclasses import replace

import pytest

from agents.ci import cli
from agents.ci.crb_import import write_log_snapshot
from agents.ci.dossier import build_dossier
from agents.ci.dossier_render import estimate_tokens, render_dossier
from agents.ci.redact import redact_text
from agents.ci.task import Task, write_tasks


@pytest.fixture
def task():
    return Task(id="ci-demo", source="crb", split="dev", language="python", repo="sample/repo",
                failed_sha="a" * 40, failed_at="2025-01-01T12:00:00Z", workflow_path="ci.yml",
                job_name="lint", step_name="Check", repro_command=None, env=None,
                log_snapshot="logs/ci-demo.txt", reference_fix_sha="b" * 40,
                failed_jobs=[{"job_name": "lint", "steps": ["Check"]}])


def run(command, output, code=1):
    return (f"##[group]Run {command}\n  shell: bash\n##[endgroup]\n{output}\n"
            f"##[error]Process completed with exit code {code}.")


def test_first_exit_and_complete_command(task):
    log = ("##[group]Run old\n##[endgroup]\nold.py:1:1: F401 old\n##[error]old annotation\n"
           "ï»¿2026-01-01T00:00:00Z ##[group]Run first\n\x1b[31mfirst\x1b[0m\n  second\n  shell: bash\n"
           " env: ignore\n##[endgroup]\nnew.py:4:1: F821 missing\n##[error]Process completed with exit code 7.\n"
           "##[group]Run after\n##[endgroup]\nlater.py:1:1: F401 later\n##[error]Process completed with exit code 9.")
    d = build_dossier(task, [("lint", log)])
    assert d["failing"] == dict(job="lint", step="Check", command="first\n  second", exit_code=7, located_by="exit-code")
    assert [e["file"] for e in d["errors"]] == ["new.py"]
    assert "later" not in d["log_tail"] and "old annotation" not in d["log_tail"]
    assert d["changes"] is None and d["env"] == {}
    assert task.reference_fix_sha not in json.dumps(d) + render_dossier(d)
    assert json.dumps(d) == json.dumps(build_dossier(task, [("lint", log)]))


@pytest.mark.parametrize("language", ["python", "unknown"])
def test_generic_windows_and_error_marker(task, language):
    log = ("##[group]Run builder\n##[endgroup]\ncontext\nfatal: broken stage\nexception in worker\n"
           "##[error]aborted\nnot in the failed window")
    d = build_dossier(replace(task, language=language), [("lint", log)])
    assert d["failing"]["located_by"] == "error-marker" and d["failing"]["exit_code"] is None
    err, = d["errors"]
    assert (err["tool"], err["error_type"], err["message"]) == ("generic", None, "fatal: broken stage")
    assert "exception in worker" in err["context"] and "error: aborted" in err["context"]
    assert d["signature"] == err["signature"] and d["variables"] == err["variables"]


def test_tail_without_a_run_and_no_false_positives(task):
    log = "irrelevant early line\n" + "line\n" * 60 + "##[error]setup stopped\nignored afterwards"
    d = build_dossier(task, [("lint", log)])
    assert d["failing"]["located_by"] == "tail" and d["failing"]["command"] is None
    assert d["errors"][0]["message"] == "error: setup stopped"
    assert "irrelevant" not in d["log_tail"] and "afterwards" not in d["log_tail"]
    benign = "0 errors\n--fail-fast\nRun pre-commit --show-diff-on-failure\ncontinue-on-error: false\nerrors=\"ignore\"\nno failures"
    d = build_dossier(task, [("lint", benign)])
    assert (d["signature"], d["variables"], d["errors"]) == (None, [], [])


def test_tail_keeps_exit_code_and_flags_do_not_hide_diagnostics(task):
    log = "--fail-fast: failed to start worker\n##[error]Process completed with exit code 23."
    d = build_dossier(task, [("lint", log)])
    assert (d["failing"]["located_by"], d["failing"]["exit_code"]) == ("tail", 23)
    assert d["errors"][0]["message"] == "--fail-fast: failed to start worker"


def test_redaction_count_on_single_source_occurrence(task):
    log = run("tool", "##[error]invalid sk-" + "a" * 32)
    d = build_dossier(task, [("lint", log)])
    assert d["redactions"] == 1
    assert "[REDACTED:api_key]" in d["errors"][0]["message"] and "[REDACTED:api_key]" in d["log_tail"]


def test_matrix_order_counts_setup_and_missing_jobs(task):
    names = ["test (3.11, linux)", "not present", "lint"]
    task = replace(task, failed_jobs=[dict(job_name=n, steps=["Check " + n]) for n in names])
    setup = "##[group]Run actions/setup-python@v5\nwith:\n  python-version: {}\n##[endgroup]\n"
    lint = run("ruff check", "a.py:4:1: F821 unknown 'two'\nb.py:8:1: F401 spare")
    primary = run("ruff check", "a.py:1:1: F821 unknown 'one'\na.py:2:1: F821 unknown 'other'")
    d = build_dossier(task, [("lint", setup.format("3.12") + lint), ("unrelated", "##[error]ignore"),
                             (names[0], setup.format("3.11") + primary)])
    assert d["failing"]["job"] == names[0] and d["failing"]["step"] == "Check " + names[0]
    assert d["matrix_affected"] == ["3.11, linux", "lint"]
    assert d["env"] == {"python": "3.11"}
    first, second = d["errors"]
    assert (first["count"], first["jobs"], first["line"], first["variables"]) == (3, [names[0], "lint"], 1, ["one"])
    assert d["variables"] == ["one"] and second["error_type"] == "F401"


@pytest.mark.parametrize("jobs", [[], [{"job_name": "absent", "steps": ["Build"]}]])
def test_unmatched_metadata_falls_back_to_all_segments(task, jobs):
    d = build_dossier(replace(task, failed_jobs=jobs), [("a", "##[error]broken"), ("b", "##[error]broken")])
    assert d["matrix_affected"] == ["a", "b"] and d["failing"]["step"] is None
    assert d["errors"][0]["jobs"] == ["a", "b"] and d["errors"][0]["count"] == 2


@pytest.mark.parametrize(("kind", "credential"), [
    *(("github", prefix + "A" * 32) for prefix in ("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_")),
    ("api_key", "sk-" + "X" * 32), ("api_key", "sk-ant-" + "A" * 32),
    ("aws", "AKIA" + "Y" * 16), ("slack", "xoxb-" + "9" * 20),
    ("pem", "-----BEGIN RSA PRIVATE KEY-----\nsynthetic\n-----END RSA PRIVATE KEY-----"),
    ("authorization", "Authorization: Bearer fake.example"), ("authorization", "Authorization: token fake_token"),
    ("url", "https://demo:fake-pass@"),
])
def test_pure_redaction(kind, credential):
    safe, counts = redact_text(credential)
    assert credential not in safe and f"[REDACTED:{kind}]" in safe
    assert counts == {kind: 1} and redact_text(safe) == (safe, {})


def test_redact_boundaries_metadata_and_context(task):
    ordinary = "hash " + "a1" * 20 + " sk-learn ghp_import task-" + "a" * 32 + " prefix_ghp_" + "B" * 32
    assert redact_text(ordinary) == (ordinary, {})
    secret = "ghp_" + "Z" * 32
    task = replace(task, id=secret, failed_jobs=[dict(job_name=secret, steps=[secret])])
    log = ("##[group]Run actions/setup-python@v5\nwith:\n  python-version: " + secret + "\n##[endgroup]\n"
           + run("tool " + secret, "-----BEGIN PRIVATE KEY-----\n" + "private material\n" * 50
                 + "-----END PRIVATE KEY-----\n##[error]failure " + secret))
    d = build_dossier(task, [(secret, log)])
    for text in [json.dumps(d), render_dossier(d)]:
        assert secret not in text and "private material" not in text
    assert d["redactions"] > 3 and "[REDACTED:github]" in d["env"]["python"]
    assert d["errors"][0]["jobs"] == ["[REDACTED:github]"]


def test_budget_preserves_priority_and_counts(task):
    log = run("ruff check", "first.py:1:1: F401 alpha\nsecond.py:2:1: F821 bravo\nthird.py:1:1: F841 charlie")
    full = build_dossier(task, [("lint", log)])
    text = render_dossier(full)
    assert text.index("Primary error") < text.index("Error 2") < text.index("Affected matrix") < text.index("Log tail") < text.index("Context for error 2")
    budget = text.index("Error 3") - 2
    d = build_dossier(task, [("lint", log)], max_tokens=budget, estimate=len)
    clipped = render_dossier(d, estimate=len)
    assert len(clipped) == d["token_estimate"] <= budget
    assert "bravo" in clipped and "Affected matrix" not in clipped
    assert d["omitted"] == {"errors": 1, "truncated": True}
    assert full["omitted"] == {"errors": 0, "truncated": False}


@pytest.mark.parametrize("limit", [0, 1, 80, 8000])
def test_enormous_single_error(task, limit):
    d = build_dossier(task, [("lint", run("test", "##[error]" + "界" * 12000))], max_tokens=limit)
    assert d["omitted"]["truncated"]
    assert estimate_tokens(render_dossier(d)) == d["token_estimate"] <= limit
    if limit == 0:
        assert d["omitted"]["errors"] == 1


def test_first_parent_changes_and_root_commit(tmp_path, task):
    def git(*args):
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        return subprocess.check_output(["git", "-c", "user.name=CI", "-c", "user.email=demo@example.invalid", *args],
                                       cwd=tmp_path, env=env, timeout=30, encoding="utf-8").strip()
    git("init", "--template=")
    git("commit", "--allow-empty", "-m", "root")
    root = git("rev-parse", "HEAD")
    assert build_dossier(replace(task, failed_sha=root), [], tmp_path)["changes"] is None
    (tmp_path / "item.txt").write_bytes(b"one\n")
    git("add", "item.txt")
    git("commit", "-m", "add item")
    failed = git("rev-parse", "HEAD")
    (tmp_path / "later.txt").write_bytes(b"later\n")
    git("add", "later.txt")
    git("commit", "-m", "later")
    changes = build_dossier(replace(task, failed_sha=failed), [], tmp_path)["changes"]
    assert changes["changed_files"] == ["item.txt"] and "1 insertion" in changes["parent_diffstat"]


def test_cli_text_and_json(tmp_path, task, capsys):
    (tmp_path / "tasks").mkdir()
    (tmp_path / "logs").mkdir()
    write_tasks(tmp_path / "tasks/dev.jsonl", [task])
    write_log_snapshot(tmp_path / task.log_snapshot, [("lint", run("tool", "##[error]broken"))])
    args = ["dossier", "--import-dir", str(tmp_path), "--task", task.id, "--max-tokens", "50"]
    assert cli.main(args + ["--json"]) == 0
    d = json.loads(capsys.readouterr().out)
    assert cli.main(args) == 0
    text = capsys.readouterr().out
    assert d["task_id"] == task.id and text == render_dossier(d) and estimate_tokens(text) <= 50
