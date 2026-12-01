import json
from unittest.mock import Mock

import pytest

from agents.ci import cli
from agents.ci.crb_import import write_log_snapshot
from agents.ci.task import Task, write_tasks
from agents.ci.triage import DECISION_THRESHOLD, MAX_MODEL_REASON, route, triage


def dossier(tool="generic", kind="error", message="Unclassified failure", file=None, changed=None):
    return dict(
        signature="fixture-signature",
        errors=[dict(tool=tool, error_type=kind, message=message, file=file)],
        changes=None if changed is None else dict(changed_files=changed),
    )


@pytest.mark.parametrize(
    "tool,kind,message,path,rule,category",
    [
        (
            "generic",
            "ConnectionResetError",
            "peer closed the connection",
            None,
            "connection",
            "env-transient",
        ),
        ("generic", "error", "Connection timed out", None, "connection", "env-transient"),
        ("generic", "error", "Temporary failure in name resolution", None, "dns", "env-transient"),
        ("generic", "error", "The hosted runner lost communication", None, "runner-lost", "env-transient"),
        ("python", "OSError", "No space left on device", "build.py", "disk-full", "env-transient"),
        (
            "generic",
            "error",
            "toomanyrequests: image pull rate limit",
            None,
            "image-throttle",
            "env-transient",
        ),
        ("pip", "error", "HTTP 429 from the package index", None, "registry-http", "env-transient"),
        ("generic", "error", "PyPI returned 503 Service Unavailable", None, "registry-http", "env-transient"),
        (
            "pip",
            "DistributionNotFound",
            "No matching distribution found for demo",
            None,
            "dependency-resolution",
            "env-persistent",
        ),
        (
            "pip",
            "ResolutionImpossible",
            "Two requirements conflict",
            None,
            "dependency-resolution",
            "env-persistent",
        ),
        (
            "generic",
            "error",
            "Package demo requires a different Python",
            None,
            "python-requirement",
            "env-persistent",
        ),
        ("generic", "error", "Python 3.9 is not installed", None, "tool-version", "env-persistent"),
        (
            "python",
            "ImportError",
            "cannot import name 'Thing' from 'vendor' (/opt/env/site-packages/vendor/__init__.py)",
            "src/cli.py",
            "installed-import",
            "env-persistent",
        ),
        ("black", "would-reformat", "Would reformat lib/fmt.py", "lib/fmt.py", "static-file", "code"),
        ("ruff", "F401", "Unused import", "/home/runner/work/demo/demo/src/lint.py", "static-file", "code"),
        ("pyright", "reportType", "Unexpected type", r"D:\a\demo\demo\src\types.py", "static-file", "code"),
        ("pre-commit", "style", "Hook modified files", None, "hook-modified", "code"),
        ("python", "NameError", "unknown variable", "src/main.py", "local-exception", "code"),
        ("generic", "SyntaxError", "invalid syntax", "src/tool.py", "local-exception", "code"),
    ],
)
def test_log_decisions_short_circuit(tool, kind, message, path, rule, category):
    later = Mock(side_effect=AssertionError("unexpected provider"))
    result = triage(dossier(tool, kind, message, path), history=later, read_tests=later, rerun=later)
    assert (result["category"], result["level"]) == (category, "log-rules")
    assert result["confidence"] >= DECISION_THRESHOLD and result["trail"][0]["rule"] == rule
    assert len(result["trail"]) == 1
    later.assert_not_called()


@pytest.mark.parametrize("tool", ["pytest", "unittest"])
def test_test_diagnostic_wins_over_incidental_retry(tool):
    data = dossier(tool, "AssertionError", "expected HTTP 503", "tests/test_api.py")
    data["log_tail"] = "Retry warning: connection reset, retry succeeded"
    data["errors"].insert(0, dict(tool="generic", error_type="ConnectionResetError", message="retry warning"))
    result = triage(data)
    assert (result["category"], result["level"]) == ("unknown", "none")
    assert result["trail"][0]["category"] == "code" and result["trail"][0]["confidence"] < DECISION_THRESHOLD
    assert result == triage(data)
    assert [op["level"] for op in result["trail"]] == [
        "log-rules",
        "diff-relevance",
        "history",
        "read-tests",
        "rerun",
    ]
    assert all("Skipped" in op["reason"] for op in result["trail"][2:])


def test_import_origin_needs_evidence_and_respects_local_modules():
    data = dossier(
        "python",
        "ModuleNotFoundError",
        "No module named 'local_pkg'",
        "src/entry.py",
        ["src/local_pkg/__init__.py"],
    )
    assert triage(data)["trail"][0]["category"] == "uncertain"
    data["changes"] = None
    assert triage(data)["category"] == "unknown"
    data["errors"][0].update(
        message="cannot import name 'x' from 'local_pkg' (/opt/site-packages/local_pkg/mod.py)"
    )
    data["changes"] = dict(changed_files=["src/local_pkg.py"])
    assert triage(data)["trail"][0]["category"] == "uncertain"


@pytest.mark.parametrize(
    "file",
    [
        "/other/project/a.py",
        "../outside.py",
        ".venv/lib/site-packages/x/a.py",
        "~/external.py",
        "file:///tmp/external.py",
    ],
)
def test_external_static_location_is_not_repository_evidence(file):
    assert triage(dossier("ruff", "F401", "unused", file))["category"] == "unknown"


@pytest.mark.parametrize(
    "changed,rule,category",
    [
        (["src/core/reader.py"], "changed-file", "code"),
        (["src/core/sibling.py"], "same-package", "code"),
        (["README.md", "docs/guide.rst"], "docs-only", "unknown"),
        (["src/core2/reader.py"], None, "unknown"),
        (None, None, "unknown"),
    ],
)
def test_diff_evidence(changed, rule, category):
    data = dossier("pytest", "AssertionError", "wrong value", "src/core/reader.py", changed)
    result = triage(data)
    assert result["trail"][1]["rule"] == rule and result["category"] == category
    if rule == "docs-only":
        assert result["trail"][1]["confidence"] < DECISION_THRESHOLD


def test_changed_failed_test_in_addition_to_primary_location():
    data = dossier("python", "RuntimeError", "invalid", "src/reader.py", ["tests/test_read.py"])
    data["errors"].append(
        dict(tool="pytest", error_type="Failed", message="failed", file="tests/test_read.py")
    )
    assert triage(data)["trail"][-1]["rule"] == "changed-file"


def test_static_error_mentions_a_network_symbol():
    result = triage(dossier("ruff", "F401", "Unused import ConnectionResetError", "src/net.py"))
    assert result["category"] == "code" and result["trail"][0]["rule"] == "static-file"


def test_history_requires_unchanged_revision_or_sustained_onset():
    def row(sha, failed):
        return dict(sha=sha, conclusion="failure" if failed else "success", has_signature=failed)

    data = dossier("pytest", "AssertionError", "assertion failed")
    for history, category in [
        ([row("a", True), row("a", False)], "flaky"),
        ([row("a", False), row("b", True), row("c", True)], "code"),
        ([row("a", True), row("b", False), row("c", True)], "unknown"),
        ([row("a", True)], "unknown"),
    ]:
        reader = Mock(return_value=history)
        later = Mock(return_value=None)
        result = triage(data, history=reader, read_tests=later)
        reader.assert_called_once_with("fixture-signature")
        assert result["category"] == category
        if category != "unknown":
            later.assert_not_called()
            assert result["level"] == "history"


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"category": "invalid", "confidence": 0.9, "reason": "ok"},
        *(
            dict(category="code", confidence=v, reason="ok")
            for v in (float("nan"), float("inf"), True, 1.1, -0.01, "1")
        ),
        *(dict(category="code", confidence=1, reason=v) for v in (" ", None, "x" * (MAX_MODEL_REASON + 1))),
    ],
)
def test_invalid_model_opinion_is_recorded_and_cascade_continues(bad):
    result = triage(dossier(), read_tests=lambda d, t: bad, rerun=lambda: dict(conclusion="success"))
    assert result["trail"][3]["category"] == "uncertain" and "invalid" in result["trail"][3]["reason"]
    assert result["level"] == "rerun" and result["category"] == "flaky"


def test_model_observes_prior_trail_and_cannot_rewrite_it():
    data = dossier()

    def read_tests(copy, trail):
        assert len(trail) == 3 and copy == data
        copy["errors"].clear()
        trail.clear()
        return dict(
            category="env-persistent",
            confidence=DECISION_THRESHOLD,
            reason="The fixture requires an incompatible dependency.",
        )

    rerun = Mock()
    result = triage(data, read_tests=read_tests, rerun=rerun)
    assert (
        result["category"] == "env-persistent"
        and result["level"] == "read-tests"
        and len(result["trail"]) == 4
    )
    assert data["errors"]
    rerun.assert_not_called()


@pytest.mark.parametrize(
    "data,observation,model,expected",
    [
        (
            dossier("generic", "TimeoutError", "operation timed out"),
            dict(conclusion="success"),
            None,
            "env-transient",
        ),
        (dossier(), dict(conclusion="success"), None, "flaky"),
        (dossier(), dict(conclusion="failure", signature="fixture-signature"), None, "code"),
        (
            dossier("pytest", "AssertionError", "wrong"),
            dict(conclusion="failure", signature="fixture-signature"),
            dict(category="env-persistent", confidence=0.74, reason="Dependency mismatch suspected."),
            "env-persistent",
        ),
        (dossier(), dict(conclusion="failure", signature="changed"), None, "unknown"),
        (dossier(), dict(conclusion="cancelled"), None, "unknown"),
    ],
)
def test_whole_job_rerun(data, observation, model, expected):
    rerun = Mock(return_value=observation)
    result = triage(data, read_tests=(lambda *_: model) if model else None, rerun=rerun)
    rerun.assert_called_once_with()
    assert result["category"] == expected


def test_no_errors_and_unknown():
    data = dict(errors=[], signature=None, changes=dict(changed_files=["src/thing.py"]))
    result = triage(data)
    assert result["category"] == "unknown" and result["level"] == "none"
    assert all(r["category"] == "uncertain" for r in result["trail"])


@pytest.mark.parametrize(
    "category,online,expected",
    [
        ("env-transient", True, "rerun"),
        ("env-transient", False, "report"),
        ("flaky", True, "report"),
        ("unknown", False, "report"),
        ("code", True, "repair"),
        ("env-persistent", False, "repair"),
    ],
)
def test_routing(category, online, expected):
    assert route(category, online=online) == expected
    with pytest.raises(ValueError):
        route("other", online=online)


def test_cli_accepts_only_development_snapshots(tmp_path, monkeypatch, capsys):
    def task(key, split):
        return Task(
            key,
            "crb",
            split,
            "python",
            "owner/project",
            "a" * 40,
            "2024-01-01T00:00:00Z",
            ".github/workflows/test.yml",
            None,
            None,
            None,
            None,
            f"logs/{key}.txt",
            "b" * 40,
        )

    (tmp_path / "tasks").mkdir()
    (tmp_path / "logs").mkdir()
    write_tasks(tmp_path / "tasks/dev.jsonl", [task("local", "dev")])
    write_tasks(tmp_path / "tasks/test.jsonl", [task("held-out", "test")])
    write_log_snapshot(tmp_path / "logs/local.txt", [("style", "would reformat src/one.py")])
    args = ["ci", "triage", "--import-dir", str(tmp_path), "--task"]
    assert cli.main(args[1:] + ["local"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["category"] == "code" and result["route"] == "repair"
    monkeypatch.setattr(cli, "read_log_snapshot", lambda *_: pytest.fail("unexpected log access"))
    for key in ("held-out", "missing"):
        with pytest.raises(SystemExit) as exc:
            cli.main(args[1:] + [key])
        assert exc.value.code != 0 and "development" in capsys.readouterr().err
    write_tasks(tmp_path / "tasks/dev.jsonl", [task("wrong-split", "test")])
    with pytest.raises(SystemExit):
        cli.main(args[1:] + ["wrong-split"])
