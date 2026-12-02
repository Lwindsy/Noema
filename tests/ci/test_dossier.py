import json
import os
import subprocess
from dataclasses import replace
from unittest.mock import patch

import pytest

from agents.ci import cli
from agents.ci.bench.crb_import import write_log_snapshot
from agents.ci.bench.task import Task, write_tasks
from agents.ci.diagnosis.dossier import build_dossier
from agents.ci.diagnosis.dossier_render import estimate_tokens, render_dossier
from agents.ci.redact import omit_host_paths, redact_text


@pytest.fixture
def task():
    return Task(
        id="ci-demo",
        source="crb",
        split="dev",
        language="python",
        repo="sample/repo",
        failed_sha="a" * 40,
        failed_at="2025-01-01T12:00:00Z",
        workflow_path="ci.yml",
        job_name="lint",
        step_name="Check",
        repro_command=None,
        env=None,
        log_snapshot="logs/ci-demo.txt",
        reference_fix_sha="b" * 40,
        failed_jobs=[{"job_name": "lint", "steps": ["Check"]}],
    )


def run(command, output, code=1):
    return (
        f"##[group]Run {command}\n  shell: bash\n##[endgroup]\n{output}\n"
        f"##[error]Process completed with exit code {code}."
    )


def test_first_exit_and_complete_command(task):
    log = (
        "##[group]Run old\n##[endgroup]\nold.py:1:1: F401 old\n##[error]old annotation\n"
        "ï»¿2026-01-01T00:00:00Z ##[group]Run first\n\x1b[31mfirst\x1b[0m\n  second\n  shell: bash\n"
        " env: ignore\n##[endgroup]\nnew.py:4:1: F821 missing\n##[error]Process completed with exit code 7.\n"
        "##[group]Run after\n##[endgroup]\nlater.py:1:1: F401 later\n##[error]Process completed with exit code 9."
    )
    d = build_dossier(task, [("lint", log)])
    assert d["failing"] == dict(
        job="lint", step="Check", command="first\n  second", exit_code=7, located_by="exit-code"
    )
    assert [e["file"] for e in d["errors"]] == ["new.py"]
    assert "later" not in d["log_tail"] and "old annotation" not in d["log_tail"]
    assert d["changes"] is None and d["env"] == {}
    assert task.reference_fix_sha not in json.dumps(d) + render_dossier(d)
    assert json.dumps(d) == json.dumps(build_dossier(task, [("lint", log)]))


@pytest.mark.parametrize("language", ["python", "unknown"])
def test_generic_windows_and_error_marker(task, language):
    log = (
        "##[group]Run builder\n##[endgroup]\ncontext\nfatal: broken stage\nexception in worker\n"
        "##[error]aborted\nnot in the failed window"
    )
    d = build_dossier(replace(task, language=language), [("lint", log)])
    assert d["failing"]["located_by"] == "error-marker" and d["failing"]["exit_code"] is None
    (err,) = d["errors"]
    assert (err["tool"], err["error_type"], err["message"]) == ("generic", None, "fatal: broken stage")
    assert "exception in worker" in err["context"] and "error: aborted" in err["context"]
    assert d["signature"] == err["signature"] and d["variables"] == err["variables"]


def test_tail_without_a_run_and_no_false_positives(task):
    log = "irrelevant early line\n" + "line\n" * 60 + "##[error]setup stopped\nignored afterwards"
    d = build_dossier(task, [("lint", log)])
    assert d["failing"]["located_by"] == "tail" and d["failing"]["command"] is None
    assert d["errors"][0]["message"] == "error: setup stopped"
    assert "irrelevant" not in d["log_tail"] and "afterwards" not in d["log_tail"]
    benign = '0 errors\n--fail-fast\nRun pre-commit --show-diff-on-failure\ncontinue-on-error: false\nerrors="ignore"\nno failures'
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
    d = build_dossier(
        task,
        [
            ("lint", setup.format("3.12") + lint),
            ("unrelated", "##[error]ignore"),
            (names[0], setup.format("3.11") + primary),
        ],
    )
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


@pytest.mark.parametrize(
    ("kind", "credential"),
    [
        *(("github", prefix + "A" * 32) for prefix in ("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_")),
        ("api_key", "sk-" + "X" * 32),
        ("api_key", "sk-ant-" + "A" * 32),
        ("aws", "AKIA" + "Y" * 16),
        ("slack", "xoxb-" + "9" * 20),
        ("pem", "-----BEGIN RSA PRIVATE KEY-----\nsynthetic\n-----END RSA PRIVATE KEY-----"),
        ("authorization", "Authorization: Bearer fake.example"),
        ("authorization", "Authorization: token fake_token"),
        ("url", "https://demo:fake-pass@"),
    ],
)
def test_pure_redaction(kind, credential):
    safe, counts = redact_text(credential)
    assert credential not in safe and f"[REDACTED:{kind}]" in safe
    assert counts == {kind: 1} and redact_text(safe) == (safe, {})


def test_public_api_route_and_host_path_in_one_message():
    assert omit_host_paths("Use /v1/fine_tuning/jobs. See /tmp/private.log") == (
        "Use /v1/fine_tuning/jobs. See [host path omitted]"
    )
    assert omit_host_paths("See /v1/private.log") == "See [host path omitted]"


def test_redact_boundaries_metadata_and_context(task):
    ordinary = "hash " + "a1" * 20 + " sk-learn ghp_import task-" + "a" * 32 + " prefix_ghp_" + "B" * 32
    assert redact_text(ordinary) == (ordinary, {})
    secret = "ghp_" + "Z" * 32
    task = replace(task, id=secret, failed_jobs=[dict(job_name=secret, steps=[secret])])
    log = (
        "##[group]Run actions/setup-python@v5\nwith:\n  python-version: "
        + secret
        + "\n##[endgroup]\n"
        + run(
            "tool " + secret,
            "-----BEGIN PRIVATE KEY-----\n"
            + "private material\n" * 50
            + "-----END PRIVATE KEY-----\n##[error]failure "
            + secret,
        )
    )
    d = build_dossier(task, [(secret, log)])
    for text in [json.dumps(d), render_dossier(d)]:
        assert secret not in text and "private material" not in text
    assert d["redactions"] > 3 and "[REDACTED:github]" in d["env"]["python"]
    assert d["errors"][0]["jobs"] == ["[REDACTED:github]"]


def test_budget_preserves_priority_and_counts(task):
    log = run("ruff check", "first.py:1:1: F401 alpha\nsecond.py:2:1: F821 bravo\nthird.py:1:1: F841 charlie")
    full = build_dossier(task, [("lint", log)])
    text = render_dossier(full)
    assert (
        text.index("Primary error")
        < text.index("Error 2")
        < text.index("Affected matrix")
        < text.index("Log tail")
        < text.index("Context for error 2")
    )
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
        return subprocess.check_output(
            ["git", "-c", "user.name=CI", "-c", "user.email=demo@example.invalid", *args],
            cwd=tmp_path,
            env=env,
            timeout=30,
            encoding="utf-8",
        ).strip()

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


def test_exit_status_is_only_metadata(task):
    d = build_dossier(task, [("lint", run("probe", "no diagnostic", 14))])
    assert d["failing"]["exit_code"] == 14
    assert (d["errors"], d["signature"], d["variables"]) == ([], None, [])
    assert "exit code 14" in d["log_tail"]


def test_generic_traceback_ends_at_the_exception(task):
    frames = [f'  File "level{i}.py", line {i}, in task\n    raise PendingError()' for i in range(1, 9)]
    final = "sample.InvalidLine: unrecognized row 12"
    log = run(
        "probe",
        "Traceback (most recent call last):\n"
        + "\n".join(frames)
        + "\n"
        + final
        + "\n    error detail from this same exception",
    )
    d = build_dossier(replace(task, language="unknown"), [("lint", log)])
    (error,) = d["errors"]
    assert error["message"] == final and error["error_type"] == "sample.InvalidLine"
    assert error["signature"].startswith("generic::sample.InvalidLine::")
    assert error["count"] == 1 and error["context"].endswith(final)
    assert "level8.py" in error["context"] and "level7.py" in error["context"]
    assert "level1.py" not in error["context"]


def test_notebook_trace_and_incomplete_trace_never_emit_headers(task):
    log = run(
        "probe",
        "NameError    Traceback (most recent call last)\nCell In[2], line 4\n----> 4 sample()\n"
        'NameError: missing symbol\nTraceback (most recent call last):\n  File "unfinished.py", line 4',
    )
    (error,) = build_dossier(replace(task, language="unknown"), [("lint", log)])["errors"]
    assert error["error_type"] == "NameError" and error["message"] == "NameError: missing symbol"


def test_hook_signature_is_independent_of_padding(task):
    d = build_dossier(
        task, [("lint", run("hooks", "format-1.....Failed\nformat-1................Failed\nformat-2....Failed"))]
    )
    first, second = d["errors"]
    assert (first["signature"], first["count"]) == ("generic::error::format-1 failed", 2)
    assert second["signature"] == "generic::error::format-2 failed"


def test_generic_skips_diff_but_keeps_subsequent_error(task):
    patch_text = (
        "--- a/source.py\n+++ b/source.py\n@@ -101,2 +101,2 @@ def retry(exception):\n"
        "     raise ValueError(\n-        'an error'\n+        'failed'\nfatal: outside patch"
    )
    d = build_dossier(task, [("lint", run("check", patch_text))])
    assert [e["message"] for e in d["errors"]] == ["fatal: outside patch"]


@pytest.mark.parametrize(
    "line",
    [
        "test_baseexception passed -- running suite",
        "continue_on_error: false",
        "continue-on-error: true",
        "@@ -1 +1 @@ def f(exception):",
    ],
)
def test_generic_ignores_non_diagnostics(task, line):
    assert build_dossier(task, [("lint", run("check", line))])["errors"] == []


def test_primary_prefers_adapter_and_preserves_evidence_order(task):
    d = build_dossier(
        replace(task, failed_jobs=[]),
        [
            ("job A", run("probe", "fatal: an early issue")),
            ("job B", run("ruff check", "x.py:1:1: F821 missing 'name'")),
        ],
    )
    generic, adapter = d["errors"]
    assert [generic["tool"], adapter["tool"]] == ["generic", "ruff"]
    assert (d["signature"], d["variables"]) == (adapter["signature"], adapter["variables"])
    text = render_dossier(d)
    assert "Primary error\nmissing 'name'" in text and text.index("Primary error") < text.index(generic["message"])


@pytest.mark.parametrize("room", [3, 20])
def test_clipped_tail_keeps_the_end(task, room):
    raw = "prefix" + ("x" * 200) + "END"
    full = build_dossier(task, [("lint", raw)], estimate=len)
    text = render_dossier(full, estimate=len)
    budget = text.index("\n\nLog tail\n") + room
    clipped = build_dossier(task, [("lint", raw)], max_tokens=budget, estimate=len)
    text = render_dossier(clipped, estimate=len)
    assert text.endswith("END") and "prefix" not in text
    assert clipped["omitted"] == {"errors": 0, "truncated": True}
    assert len(text) == clipped["token_estimate"] <= budget


@pytest.mark.parametrize(
    ("kind", "secret", "benign"),
    [
        ("authorization", "Authorization: Basic ZmFrZTpmYWtl", "Authorization: Basic"),
        ("pypi", "pypi-" + "A_b-" * 12, "pypi-package"),
        ("npm", "npm_" + "a1" * 18, "npm_" + "b" * 37),
        ("gitlab", "glpat-" + "Ab12" * 5, "glpat-short"),
        ("api_key", "sk-" + "1" * 20, "task-sk-1234567890abcdefghij"),
    ],
)
def test_additional_redactions(kind, secret, benign):
    assert redact_text(secret) == (f"[REDACTED:{kind}]", {kind: 1})
    assert redact_text(benign) == (benign, {})


def test_offline_git_uses_environment_instead_of_new_git_option(tmp_path, task):
    (tmp_path / ".git").mkdir()
    with patch(
        "agents.ci.environment.workspace.subprocess.run",
        return_value=subprocess.CompletedProcess([], 0, task.failed_sha, ""),
    ) as cmd:
        assert build_dossier(task, [], tmp_path)["changes"] is None
    assert "--no-lazy-fetch" not in cmd.call_args.args[0]
    assert cmd.call_args.kwargs["env"]["GIT_NO_LAZY_FETCH"] == "1"
    assert cmd.call_args.kwargs["env"]["GIT_ALLOW_PROTOCOL"] == ""
