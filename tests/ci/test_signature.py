import pytest

from agents.ci.adapters import get_adapter
from agents.ci.diagnosis.signature import failure_signature


def test_names_are_separate_from_signature_and_in_source_order():
    rules = get_adapter("python").signature_rules()
    a, words = failure_signature("pytest", "ImportError", "cannot import name 'alpha' from 'pkg_one'", rules)
    b, other = failure_signature("pytest", "ImportError", "cannot import name beta from pkg_two", rules)
    assert a == b == "pytest::ImportError::cannot import name <NAME> from <NAME>"
    assert words == ["alpha", "pkg_one"] and other == ["beta", "pkg_two"]
    assert failure_signature("pytest", "NameError", "name 'alpha' is not defined", rules)[0] != a
    assert failure_signature("pytest", "ImportError", "unexpected import 'alpha'", rules)[0] != a


@pytest.mark.parametrize("separator", ["\n", "\r\n", "\r", "\u2028"])
def test_only_first_line_contributes_to_key_and_variables(separator):
    assert failure_signature("tool", "failure", "failed at 3" + separator + "additional detail 9") == (
        "tool::failure::failed at <N>",
        ["3"],
    )


def test_paths_numbers_versions_addresses_in_order():
    message = r"at C:\src\demo.py line 31: 4 failures under /tmp/aa on 3.12.1 near 0xA32F"
    sig, values = failure_signature("tool", "failure", message)
    assert sig == "tool::failure::at <PATH> line <N>: <N> failures under <PATH> on <VER> near <ADDR>"
    assert values == [r"C:\src\demo.py", "31", "4", "/tmp/aa", "3.12.1", "0xA32F"]


def test_repetitions_and_quoted_path_with_spaces():
    sig, values = failure_signature("tool", "format", "check '/tmp/a b/x.py' at line 8 or line 8")
    assert sig == "tool::format::check <PATH> at line <N> or line <N>"
    assert values == ["/tmp/a b/x.py", "8", "8"]
    assert failure_signature("tool", "lookup", "missing 'symbol'")[1] == ["symbol"]


def test_assertions_with_different_string_literals_share_template():
    for left, right in [("left side", "right side"), ("other data", ""), ("escaped\\' quote", "value!")]:
        sig, values = failure_signature("pytest", "AssertionError", f"assert '{left}' == '{right}'")
        assert sig == "pytest::AssertionError::assert <STR> == <STR>"
        assert values == [left, right]
    assert failure_signature("t", "e", "can't read b'a b'") == ("t::e::can't read b<STR>", ["a b"])


@pytest.mark.parametrize("expr", ["Any | Widget | int | None", "Optional[bool]"])
def test_mypy_type_expressions_share_template(expr):
    sig, values = failure_signature("mypy", "union-attr", f'Item "int" of "{expr}" has no attribute "field"')
    assert sig == "mypy::union-attr::Item <NAME> of <STR> has no attribute <NAME>"
    assert values == ["int", expr, "field"]


def test_pip_local_versions_and_release_lists():
    rules = get_adapter("python").signature_rules()
    prefix = "No matching distribution found for libdemo=="
    for version, releases in [("2.1.0+cu118", ["1.0", "1.1", "1.2"]), ("3.1+cpu.2", ["0.1"])]:
        sig, values = failure_signature(
            "pip", "missing", prefix + version + " (from versions: " + ", ".join(releases) + ")", rules
        )
        assert sig == "pip::missing::No matching distribution found for <NAME>==<VER> (from versions: <VER>)"
        assert values == ["libdemo", version, *releases]


def test_collapse_only_adjacent_identical_placeholders_separated_by_commas():
    sig, values = failure_signature("tool", "failure", "'a', 'b', 2, 3; 5")
    assert sig == "tool::failure::<NAME>, <N>; <N>"
    assert values == ["a", "b", "2", "3", "5"]


def test_escaped_windows_drive_path_is_preserved_as_a_variable():
    path = r"D:\\build agent\\temp\\input.csv"
    sig, values = failure_signature("python", "OSError", f"could not read '{path}'")
    assert sig == "python::OSError::could not read <PATH>" and values == [path]
    assert failure_signature("python", "OSError", r"invalid 'C:\\(cache)\\file'")[0].endswith("invalid <PATH>")
    assert failure_signature("python", "OSError", r"invalid 'D: label'")[0].endswith("invalid <STR>")
    assert failure_signature("python", "OSError", r"invalid 'not a path\\n'")[0].endswith("invalid <STR>")
    assert failure_signature("python", "ValueError", r"input 'hello\\nworld'")[0].endswith("input <STR>")
