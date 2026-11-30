import pytest

from agents.ci.adapters import get_adapter
from agents.ci.adapters.python import find_cheat_patterns


adapter = get_adapter("Python")


@pytest.mark.parametrize("marker", ["pyproject.toml", "requirements.txt", "requirements-dev.txt"])
def test_adapter_selection(tmp_path, marker):
    assert get_adapter(repo=tmp_path) is None
    (tmp_path / marker).touch()
    assert get_adapter(repo=tmp_path) is adapter
    assert get_adapter("java", repo=tmp_path) is None


def test_pytest_detail_location_context_and_summary():
    log = ("________ test_total ________\n>   check()\nE   ValueError: bad amount\n\n"
           "tests/test_cart.py:17: ValueError\n=== short test summary info ===\n"
           "FAILED tests/test_cart.py::test_total - ValueError: bad amount")
    err, = adapter.extract_errors(log)
    assert (err["tool"], err["error_type"], err["file"], err["line"]) == ("pytest", "ValueError", "tests/test_cart.py", 17)
    assert err["message"] == "bad amount"
    assert "check()" in err["context"] and "E   ValueError" in err["context"]


def test_pytest_collection_and_summary_only():
    log = ("____ ERROR collecting tests/test_suite.py ____\nE   ModuleNotFoundError: No module named 'helper'\n"
           "ERROR tests/test_suite.py - ModuleNotFoundError: No module named 'helper'\n"
           "FAILED tests/test_other.py::test_value - assert 6 == 7")
    collection, assertion = adapter.extract_errors(log)
    assert collection["file"] == "tests/test_suite.py" and collection["line"] is None
    assert collection["signature"] == "pytest::ModuleNotFoundError::No module named <NAME>"
    assert collection["variables"] == ["helper"]
    assert assertion["error_type"] == "AssertionError" and assertion["variables"] == ["6", "7"]


def test_verbose_pytest_and_custom_exception_merge_with_summary():
    log = ("tests/test_io.py::test_write FAILED [100%]\n____ test_write ____\n"
           "E   client.StorageFull: disk full\n"
           "FAILED tests/test_io.py::test_write - client.StorageFull: disk full")
    error, = adapter.extract_errors(log)
    assert (error["file"], error["error_type"], error["message"]) == ("tests/test_io.py", "client.StorageFull", "disk full")


def test_independent_verbose_tests_and_collection_traceback():
    log = ("tests/test_a.py::test_first FAILED\n"
           "tests/test_a.py::test_second FAILED\n"
           "____ ERROR collecting tests/test_other.py ____\n"
           'File "src/core.py", line 23, in load\n        Raises:\n            CustomError\nImportError: bad import')
    first, second, err = adapter.extract_errors(log)
    assert first["message"] != second["message"]
    assert (err["file"], err["line"], err["error_type"]) == ("src/core.py", 23, "ImportError")


@pytest.mark.parametrize("tool", ["ruff", "flake8"])
def test_linter_rule_dedup_and_windows_path(tool):
    line = r"C:\work\demo.py:21:5: F821 undefined name 'lost'"
    err, = adapter.extract_errors(f"Run {tool} .\n{line}\n{line}")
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


@pytest.mark.parametrize(("message", "kind"), [
    ("Could not find a version that satisfies the requirement alpha>=7", "DistributionNotFound"),
    ("No matching distribution found for alpha", "DistributionNotFound"),
    ("Cannot install aa and bb because these package versions have conflicting dependencies.", "ResolutionImpossible"),
    ("ResolutionImpossible: see dependency tree", "ResolutionImpossible"),
    ("Failed building wheel for libbeta", "WheelBuildError"),
    ("Could not build wheels for libbeta, which is required", "WheelBuildError"),
])
def test_pip_error_families(message, kind):
    err, = adapter.extract_errors(f"ERROR: {message}\nERROR: {message}")
    assert (err["tool"], err["error_type"], err["message"]) == ("pip", kind, message)
    assert err["file"] is err["line"] is None


def test_non_errors_are_left_for_the_dossier():
    log = "Run ruff check .\nAll checks passed!\nERROR: unrelated build tool\nSuccessfully built wheel for demo"
    assert adapter.extract_errors(log) == []


@pytest.mark.parametrize("name", ["skip", "skipif", "xfail"])
def test_skip_decorators(name):
    assert find_cheat_patterns([f"  @pytest.mark.{name}(reason='later')"], adapter.cheat_patterns()) == [
        "@pytest.mark." + name
    ]


def test_skip_call_and_lookalikes():
    assert find_cheat_patterns("if absent: pytest.skip('later')") == ["pytest.skip("]
    assert find_cheat_patterns(
        "# @pytest.mark.skip\ns = '''pytest.skip(\\n@pytest.mark.xfail'''\n"
        "def my_skip(): pass\nother.pytest.skip()\n@pytest.mark.skipper\ndef ordinary(): pass"
    ) == []


@pytest.mark.parametrize(("method", "args"), [("env_spec", ({}, None)), ("related_tests", ([],)), ("run_tests", ([],))])
def test_repair_layer_reports_unimplemented(method, args):
    with pytest.raises(NotImplementedError):
        getattr(adapter, method)(*args)
