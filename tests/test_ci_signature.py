from agents.ci.adapters import get_adapter
from agents.ci.signature import failure_signature


def test_names_are_separate_from_signature_and_in_source_order():
    rules = get_adapter("python").signature_rules()
    a, words = failure_signature("pytest", "ImportError", "cannot import name 'alpha' from 'pkg_one'", rules)
    b, other = failure_signature("pytest", "ImportError", "cannot import name beta from pkg_two", rules)
    assert a == b == "pytest::ImportError::cannot import name <NAME> from <NAME>"
    assert words == ["alpha", "pkg_one"] and other == ["beta", "pkg_two"]
    assert failure_signature("pytest", "NameError", "name 'alpha' is not defined", rules)[0] != a
    assert failure_signature("pytest", "ImportError", "unexpected import 'alpha'", rules)[0] != a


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
