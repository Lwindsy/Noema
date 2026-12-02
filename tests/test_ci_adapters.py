import ast
from collections import Counter
from pathlib import Path
import shlex

import pytest

from agents.ci.adapters import get_adapter
from agents.ci.adapters.python import find_cheat_patterns


adapter = get_adapter("Python")


def assert_single_line_signatures(*errors):
    for error in errors:
        signature = error["signature"]
        assert signature.splitlines() == [signature]


@pytest.mark.parametrize("marker", ["pyproject.toml", "requirements.txt", "requirements-dev.txt"])
def test_adapter_selection(tmp_path, marker):
    assert get_adapter(repo=tmp_path) is None
    (tmp_path / marker).touch()
    assert get_adapter(repo=tmp_path) is adapter
    assert get_adapter("java", repo=tmp_path) is None


def test_pytest_detail_location_context_and_summary():
    log = (
        "________ test_total ________\n>   check()\nE   ValueError: bad amount\n\n"
        "tests/test_cart.py:17: ValueError\n=== short test summary info ===\n"
        "FAILED tests/test_cart.py::test_total - ValueError: bad amount"
    )
    (err,) = adapter.extract_errors(log)
    assert (err["tool"], err["error_type"], err["file"], err["line"]) == (
        "pytest",
        "ValueError",
        "tests/test_cart.py",
        17,
    )
    assert err["message"] == "bad amount"
    assert "check()" in err["context"] and "E   ValueError" in err["context"]


def test_pytest_collection_and_summary_only():
    log = (
        "____ ERROR collecting tests/test_suite.py ____\nE   ModuleNotFoundError: No module named 'helper'\n"
        "ERROR tests/test_suite.py - ModuleNotFoundError: No module named 'helper'\n"
        "FAILED tests/test_other.py::test_value - assert 6 == 7"
    )
    collection, assertion = adapter.extract_errors(log)
    assert collection["file"] == "tests/test_suite.py" and collection["line"] is None
    assert collection["signature"] == "pytest::ModuleNotFoundError::No module named <NAME>"
    assert collection["variables"] == ["helper"]
    assert assertion["error_type"] == "AssertionError" and assertion["variables"] == ["6", "7"]


def test_verbose_pytest_and_custom_exception_merge_with_summary():
    log = (
        "tests/test_io.py::test_write FAILED [100%]\n____ test_write ____\n"
        "E   client.StorageFull: disk full\n"
        "FAILED tests/test_io.py::test_write - client.StorageFull: disk full"
    )
    (error,) = adapter.extract_errors(log)
    assert (error["file"], error["error_type"], error["message"]) == (
        "tests/test_io.py",
        "client.StorageFull",
        "disk full",
    )


def test_independent_verbose_tests_and_collection_traceback():
    log = (
        "tests/test_a.py::test_first FAILED\n"
        "tests/test_a.py::test_second FAILED\n"
        "____ ERROR collecting tests/test_other.py ____\n"
        'File "src/core.py", line 23, in load\n        Raises:\n            CustomError\nImportError: bad import'
    )
    first, second, err = adapter.extract_errors(log)
    assert first["message"] != second["message"]
    assert (err["file"], err["line"], err["error_type"]) == ("src/core.py", 23, "ImportError")


@pytest.mark.parametrize("tool", ["ruff", "flake8"])
def test_linter_rule_dedup_and_windows_path(tool):
    line = r"C:\work\demo.py:21:5: F821 undefined name 'lost'"
    (err,) = adapter.extract_errors(f"Run {tool} .\n{line}\n{line}")
    assert (err["tool"], err["error_type"], err["file"], err["line"]) == (tool, "F821", r"C:\work\demo.py", 21)
    assert err["variables"] == ["lost"]


def test_mypy_optional_column_code_and_nonerror():
    annotated, plain = adapter.extract_errors(
        "foo.py:4:8: error: incompatible value  [assignment]\n"
        "foo.py:4: note: see annotation\nfoo.pyi:2: error: missing return"
    )
    assert (annotated["tool"], annotated["error_type"], annotated["line"]) == ("mypy", "assignment", 4)
    assert annotated["message"] == "incompatible value"
    assert plain["error_type"] is None


@pytest.mark.parametrize(
    ("message", "kind"),
    [
        ("Could not find a version that satisfies the requirement alpha>=7", "DistributionNotFound"),
        ("No matching distribution found for alpha", "DistributionNotFound"),
        (
            "Cannot install aa and bb because these package versions have conflicting dependencies.",
            "ResolutionImpossible",
        ),
        ("ResolutionImpossible: see dependency tree", "ResolutionImpossible"),
        ("Failed building wheel for libbeta", "WheelBuildError"),
        ("Could not build wheels for libbeta, which is required", "WheelBuildError"),
    ],
)
def test_pip_error_families(message, kind):
    (err,) = adapter.extract_errors(f"ERROR: {message}\nERROR: {message}")
    assert (err["tool"], err["error_type"], err["message"]) == ("pip", kind, message)
    assert err["file"] is err["line"] is None


def test_non_errors_are_left_for_the_dossier():
    log = "Run ruff check .\nAll checks passed!\nERROR: unrelated build tool\nSuccessfully built wheel for demo"
    assert adapter.extract_errors(log) == []


@pytest.mark.parametrize("name", ["skip", "skipif", "xfail"])
def test_skip_decorators(name):
    assert find_cheat_patterns([f"  @pytest.mark.{name}(reason='later')"], adapter.cheat_patterns()) == [
        "pytest.mark." + name
    ]


def test_skip_call_and_lookalikes():
    assert find_cheat_patterns("if absent: pytest.skip('later')") == ["pytest.skip("]
    assert (
        find_cheat_patterns(
            "# @pytest.mark.skip\ns = '''pytest.skip(\\n@pytest.mark.xfail'''\n"
            "def my_skip(): pass\nother.pytest.skip()\n@pytest.mark.skipper\ndef ordinary(): pass"
        )
        == []
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("        value = 1\n    @pytest.mark.skip(reason='x')\n    def test_a():\n        pass\n", "pytest.mark.skip"),
        ("    call(a,\n@pytest.mark.skipif(True, reason='x')\ndef test_c(): pass\n", "pytest.mark.skipif"),
        ("            x = 1\n        pytest.skip('later')\n", "pytest.skip("),
        ("pytestmark = pytest.mark.skip(reason='x')", "pytest.mark.skip"),
        ("@pytest.mark.parametrize('a', [pytest.param(1, marks=pytest.mark.xfail)])", "pytest.mark.xfail"),
    ],
)
def test_skip_markers_in_incomplete_hunks_and_expressions(source, expected):
    assert find_cheat_patterns(source) == [expected]


def test_broken_hunk_keeps_strings_and_comments_opaque():
    source = (
        "        value = 1\n    text = '''line one\npytest.skip('text')\n'''\n"
        "    # pytest.mark.skipif(True)\n    value = 'pytest.mark.xfail'\n"
        "    pytest.mark.skipper\n    other.pytest.skip()\n    marks = pytest.mark.skip\n"
    )
    assert find_cheat_patterns(source) == ["pytest.mark.skip"]
    assert find_cheat_patterns("call(\ns = '''unfinished\n@pytest.mark.skip\n") == []


def test_assertion_explanations_are_not_separate_errors():
    log = (
        "E   AssertionError: callback mismatch\nE   Expected: callback(1)\n"
        "E   Actual: callback(2)\nE   Kwargs: {}\nE   Test: tests/test_callback.py\n"
        "E   Traceback: detail follows\nE   Traceback (most recent call last):"
    )
    (err,) = adapter.extract_errors(log)
    assert (err["error_type"], err["message"]) == ("AssertionError", "callback mismatch")


@pytest.mark.parametrize("kind", ["client.StorageFull", "pexpect.exceptions.TIMEOUT", "InvalidLine"])
def test_custom_exception_class_names_survive(kind):
    (err,) = adapter.extract_errors(f"E   {kind}: unavailable")
    assert (err["error_type"], err["message"]) == (kind, "unavailable")


def test_ruff_fix_marker_identifies_tool_and_is_removed_from_message():
    first, second = adapter.extract_errors(
        "a.py:2:1: I001 [*] imports out of order\nb.py:3:1: I001 imports out of order"
    )
    assert first["message"] == second["message"] == "imports out of order"
    assert first["tool"] == second["tool"] == "ruff"
    assert first["signature"] == second["signature"]


@pytest.mark.parametrize("prefix", ["", "src/"])
def test_related_tests_union_and_distance(tmp_path, prefix, monkeypatch):
    marker = tmp_path / "imported"
    files = {
        prefix + "pkg/core.py": f"open({str(marker)!r}, 'w').close()",
        prefix + "pkg/__init__.py": "",
        prefix + "pkg/sub/wrapper.py": "from .. import core\nfrom . import cycle",
        prefix + "pkg/sub/cycle.py": "from .wrapper import fun",
        "tests/test_alpha.py": "from pkg.core import run",
        "tests/test_beta.py": "import pkg.sub.wrapper as wrapper",
        "tests/test_core.py": "from pkg import core",
        "tests/core_test.py": "",
        "tests/test_modified.py": "",
        "tests/test_external.py": "from missing import core",
        "tests/test_invalid.py": "from pkg import core\n(",
    }
    for path, content in files.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    parsed = Counter()
    parse = ast.parse

    def count(source, filename):
        parsed[filename] += 1
        return parse(source, filename)

    monkeypatch.setattr(ast, "parse", count)
    assert adapter.related_tests([prefix + "pkg/core.py", "tests/test_modified.py"], tmp_path) == [
        "tests/core_test.py",
        "tests/test_core.py",
        "tests/test_modified.py",
        "tests/test_alpha.py",
        "tests/test_beta.py",
    ]
    assert max(parsed.values()) == 1 and not marker.exists()


def test_related_tests_limit_and_missing_inputs(tmp_path, monkeypatch):
    (tmp_path / "target.py").touch()
    (tmp_path / "wrapper.py").write_text("import target")
    (tmp_path / "test_00.py").write_text("import wrapper")
    for n in reversed(range(1, 23)):
        (tmp_path / f"test_{n:02}.py").write_text("import target")
    expected = [f"test_{n:02}.py" for n in range(1, 21)]
    assert adapter.related_tests(["target.py"], tmp_path) == expected
    assert adapter.related_tests(["target.py"], tmp_path, limit=2) == expected[:2]
    assert adapter.related_tests(["missing.py", "README.md"], tmp_path) == []
    read = Path.read_bytes

    def unreadable(path):
        if path.name == "target.py":
            raise PermissionError
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", unreadable)
    assert adapter.related_tests(["target.py"], tmp_path) == []


def test_pytest_command_quotes_selection():
    paths = ["tests/test a.py", "tests/test_it's $fine.py"]
    command = adapter.run_tests(paths)
    assert shlex.split(command) == ["python", "-m", "pytest", "-q", "--tb=short", "--color=no", "-rfE", "--", *paths]
    assert adapter.run_tests([]) is None


@pytest.mark.parametrize(
    "code,line,summary,nodeids",
    [
        (0, "", "1 passed in 0.1s", []),
        (
            1,
            "FAILED tests/test_a.py::test_sum[1] - ValueError: incorrect",
            "1 failed in 0.1s",
            ["tests/test_a.py::test_sum[1]"],
        ),
        (2, "ERROR tests/test_a.py - ImportError: missing", "1 error in 0.1s", ["tests/test_a.py"]),
        (5, "", "no tests ran in 0.1s", []),
    ],
)
def test_pytest_results(code, line, summary, nodeids):
    output = f"{line}\n{summary}\n"
    result = adapter.parse_test_results(code, output)
    assert result == dict(passed=code in (0, 5), failed=nodeids, errors=adapter.extract_errors(output), summary=summary)
    assert bool(result["errors"]) == bool(nodeids)


@pytest.mark.parametrize(
    ("tool", "pattern", "summary"),
    [
        ("black", "would reformat {}", "2 files would be reformatted"),
        ("isort", "ERROR: {} Imports are incorrectly sorted and/or formatted.", "Skipped 2 files"),
        ("ruff format", "Would reformat: {}", "2 files would be reformatted, 8 files already formatted"),
        ("yapf", "--- {0}\t(original)\n+++ {0}\t(reformatted)", "finished"),
    ],
)
def test_formatter_file_identity_and_signatures(tool, pattern, summary):
    a, b = "src/one file.py", "plain"
    body = "@@ -1 +1 @@ def problematic():\n-bad.py:2:3: F821 fake\n+E   ValueError: fake"
    errors = adapter.extract_errors("\n".join([pattern.format(a), body, pattern.format(a), pattern.format(b), summary]))
    assert [e["file"] for e in errors] == [a, b]
    assert all(e["tool"] == tool and e["variables"] == [e["file"]] for e in errors)
    assert_single_line_signatures(*errors)
    assert errors[0]["signature"] == errors[1]["signature"] and errors[0]["signature"].startswith(tool + "::")


def test_precommit_details_precede_their_own_hook():
    log = (
        "Run pre-commit run --all-files\nstyle scan........Failed\n- hook id: flake8\n- exit code: 4\nRun flake8 .\n"
        "lib/a.py:3:5: F401 unused 'value'\nsecond scan......Failed\n- hook id: cleanup\n"
        "- files were modified by this hook\nthird scan.....Passed"
    )
    lint, first, second = adapter.extract_errors(log)
    assert_single_line_signatures(lint, first, second)
    assert (lint["tool"], lint["error_type"]) == ("flake8", "F401")
    assert (first["tool"], first["error_type"]) == ("pre-commit", "flake8") and "code 4" in first["message"]
    assert second["error_type"] == "cleanup" and "modified" in second["message"]
    assert second["signature"].startswith("pre-commit::cleanup::")


@pytest.mark.parametrize(
    "separator",
    [
        "During handling of the above exception, another exception occurred:",
        "The above exception was the direct cause of the following exception:",
    ],
)
def test_script_traceback_uses_final_cause_and_last_frame(separator):
    log = (
        'Traceback (most recent call last):\n  File "first.py", line 7, in a\n'
        "ValueError: bad value\nadditional detail from the exception\n\n"
        + separator
        + "\n\nTraceback (most recent call last):\n"
        '  File "outer.py", line 2, in run\n  File "inner.py", line 16, in read\n'
        "package.InputMissing: absent input"
    )
    (error,) = adapter.extract_errors(log)
    assert (error["tool"], error["error_type"], error["file"], error["line"]) == (
        "python",
        "package.InputMissing",
        "inner.py",
        16,
    )
    assert error["signature"] == "python::package.InputMissing::absent input"
    assert "inner.py" in error["context"]
    assert adapter.extract_errors('Traceback (most recent call last):\n  File "truncated.py", line 3') == []


def test_pytest_traceback_stays_with_pytest_and_merges_with_summary():
    log = (
        "==== test session starts ====\n__ test_widget __\nTraceback (most recent call last):\n"
        '  File "tests/test_widget.py", line 9, in test_widget\nValueError: missing\n'
        "FAILED tests/test_widget.py::test_widget - ValueError: missing"
    )
    (err,) = adapter.extract_errors(log)
    assert (err["tool"], err["error_type"], err["line"]) == ("pytest", "ValueError", 9)


def test_unittest_sections_and_terminal_summary():
    log = (
        "FAIL: test_one (suite.Tools.test_one)\n--------------\nTraceback (most recent call last):\n"
        '  File "suite.py", line 10, in test_one\nAssertionError: expected 8\n'
        "===============\nERROR: test_two (suite.Tools)\n----------------\nTraceback (most recent call last):\n"
        "  File \"helper.py\", line 17, in test_two\nKeyError: 'setting'\nRan 2 tests in 0.2s\nFAILED (failures=1, errors=1)"
    )
    a, b = adapter.extract_errors(log)
    assert [(e["tool"], e["error_type"], e["file"], e["line"]) for e in (a, b)] == [
        ("unittest", "AssertionError", "suite.py", 10),
        ("unittest", "KeyError", "helper.py", 17),
    ]
    assert a["message"] == "expected 8" and b["signature"] == "unittest::KeyError::<NAME>"
    assert adapter.extract_errors("Ran 2 tests in 1.0s\n\nOK") == []


def test_pyright_severity_and_multiline_rule():
    log = (
        "a.py:2:3 - warning: value is unknown (reportUnknownVariableType)\n"
        "a.py:3:2 - error: unknown member (reportAttributeAccessIssue)\n"
        "b.py:5:7 - error: incompatible argument\n    expected another type (reportArgumentType)"
    )
    a, b = adapter.extract_errors(log)
    assert (a["tool"], a["file"], a["line"], a["error_type"]) == (
        "pyright",
        "a.py",
        3,
        "reportAttributeAccessIssue",
    )
    assert b["error_type"] == "reportArgumentType" and "reportArgumentType" not in b["message"]
    assert b["message"] == "incompatible argument\nexpected another type"
    assert b["signature"] == "pyright::reportArgumentType::incompatible argument"
    assert a["signature"].startswith("pyright::")


def test_pytype_code_or_command_and_mypy_reset():
    log = (
        "a.py:4:2: error: missing value [name-error]\nRun python -m pytype\n"
        "b.py:7: error: missing value [future-code]\nRun mypy .\n"
        "b.py:7: error: missing value [assignment]\nb.py:9: note: not a failure"
    )
    assert [(e["tool"], e["error_type"]) for e in adapter.extract_errors(log)] == [
        ("pytype", "name-error"),
        ("pytype", "future-code"),
        ("mypy", "assignment"),
    ]


def test_only_first_e_line_can_introduce_a_custom_exception():
    log = (
        "E   InvalidLine: broken\nE   Hint: try again\nE   Note: example\nE   ValueError: real exception\n"
        "E   builtins.Warning: additional warning\nnext test\nE   another.OtherFailure: genuine"
    )
    assert [e["error_type"] for e in adapter.extract_errors(log)] == [
        "InvalidLine",
        "ValueError",
        "builtins.Warning",
        "another.OtherFailure",
    ]
    annotated = "error: E   Failed: assertion did not raise\nE   Hint: explanatory line\nerror: E   Note: more detail"
    assert [e["error_type"] for e in adapter.extract_errors(annotated)] == ["Failed"]


def test_source_example_in_pytest_output_is_not_a_failure():
    log = (
        "Run python -m pytest\n____ test_reader ____\n"
        "        Traceback (most recent call last):\n            ...\n        TypeError: example only\n"
        "E   ValueError: actual failure"
    )
    (err,) = adapter.extract_errors(log)
    assert (err["tool"], err["error_type"], err["message"]) == ("pytest", "ValueError", "actual failure")


def test_notebook_wrapper_reports_embedded_traceback():
    log = (
        'Traceback (most recent call last):\n  File "wrapper.py", line 7, in execute\n'
        "nbclient.exceptions.CellExecutionError: failed cell\n------------------\nrun()\n------------------\n"
        "NameError    Traceback (most recent call last)\nFile lib.py:19, in run()\nNameError: undefined value"
    )
    (err,) = adapter.extract_errors(log)
    assert (err["tool"], err["error_type"], err["file"], err["line"], err["message"]) == (
        "python",
        "NameError",
        "lib.py",
        19,
        "undefined value",
    )


def test_successful_unittest_output_is_not_a_failing_section():
    log = (
        'Run python -m unittest\nTraceback (most recent call last):\n  File "sim.py", line 3\n'
        "RuntimeError: logged by passing test\nRan 1 test in 0.1s\nOK"
    )
    assert adapter.extract_errors(log) == []


def test_only_yapf_diff_headers_identify_yapf():
    body = "--- script.py\n+++ script.py\n@@ -1 +1 @@\n-old\n+new"
    assert adapter.extract_errors("Run git diff\n" + body) == []
    (err,) = adapter.extract_errors("Run python -m yapf --diff script.py\n" + body)
    assert (err["tool"], err["file"]) == ("yapf", "script.py")


@pytest.mark.parametrize(
    ("tool", "log"),
    [
        (
            "python",
            'Traceback (most recent call last):\n  File "{file}", line 5, in f\nValueError: bad state',
        ),
        (
            "unittest",
            'ERROR: test_it (suite.Group)\nTraceback (most recent call last):\n  File "{file}", line 4\nValueError: bad state\nFAILED (errors=1)',
        ),
        ("pyright", "{file}:1:4 - error: unknown member (reportAttributeAccessIssue)"),
        ("pytype", "{file}:2: error: cannot bind [wrong-arg-types]"),
    ],
)
def test_diagnostic_signatures_are_independent_of_source_file(tool, log):
    (a,) = adapter.extract_errors(log.format(file="first.py"))
    (b,) = adapter.extract_errors(log.format(file="second.py"))
    assert a["file"] != b["file"] and a["signature"] == b["signature"]
    assert_single_line_signatures(a, b)
    assert a["signature"].startswith(tool + "::")


def test_ruff_format_location_and_diff_excerpt():
    log = (
        "unformatted: File would be reformatted\n   --> pkg/tool.py:8:4\n"
        "   |\n 7 +   read('other.py:2:1: F821 sample')\n   |\n1 file would be reformatted"
    )
    (err,) = adapter.extract_errors(log)
    assert (err["tool"], err["file"], err["line"]) == ("ruff format", "pkg/tool.py", 8)


def test_pyright_encoded_indentation_preserves_rule():
    log = (
        "  folder/code.py:4:5 - error: invalid type\n"
        "  \u00c2\u00a0\u00c2\u00a0The value is unknown (reportUnknownVariableType)"
    )
    (err,) = adapter.extract_errors(log)
    assert (err["tool"], err["error_type"]) == ("pyright", "reportUnknownVariableType")


def test_unittest_uses_exception_after_frame_locals():
    log = (
        "FAIL: test_read (pkg.Suite.test_read)\nTraceback (most recent call last):\n"
        '  File "checks.py", line 6, in test_read\n    verify()\nError: worker stopped\n'
        "    captured_value = 18\nAssertionError: expected 20\nFAILED (failures=1)"
    )
    (err,) = adapter.extract_errors(log)
    assert (err["tool"], err["error_type"], err["message"]) == ("unittest", "AssertionError", "expected 20")
