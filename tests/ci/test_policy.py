import hashlib
import json
import os

import pytest

from agents.ci import cli
from agents.ci.adapters import get_adapter, python_policy
from agents.ci.environment.workspace import run_git
from agents.ci.repair.policy import check_policy

adapter = get_adapter("python")


def write(repo, name, text):
    dest = repo / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(text.encode())


def commit(repo):
    run_git(repo, "add", "-A")
    run_git(
        repo,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "base",
    )
    return run_git(repo, "rev-parse", "HEAD").stdout.strip()


@pytest.fixture
def repo(tmp_path):
    run_git(tmp_path, "init", "--template=")
    run_git(tmp_path, "config", "core.autocrlf", "false")
    return tmp_path


def rules(result):
    return [(f["rule"], f["file"]) for f in result["findings"]]


def snapshot(repo):
    status = run_git(repo, "--no-optional-locks", "status", "--porcelain=v2", "-z", binary=True).stdout
    files = {p.relative_to(repo): hashlib.sha256(p.read_bytes()).digest() for p in repo.rglob("*") if p.is_file()}
    return run_git(repo, "rev-parse", "HEAD").stdout, status, files


def test_snapshot_sees_index_worktree_and_untracked_without_mutation(repo):
    write(repo, ".gitignore", "*.ignore\nignored.py\n")
    write(repo, "src/main.py", "x = 0\n")
    base = commit(repo)
    assert check_policy(repo, base, adapter) == dict(verdict="pass", findings=[], changed_files=[])
    write(repo, "src/main.py", "x = 1  # noqa: E501\n")
    write(repo, ".github/workflows/check.yml", "name: example\n")
    run_git(repo, "add", ".github/workflows/check.yml")
    write(repo, "tests/test_\u732b file.py", "import pytest\n@pytest.mark.xfail\ndef test_x(): pass\n")
    write(repo, "ignored.py", "pytest.skip()\n")
    before = snapshot(repo)
    result = check_policy(repo, base, adapter)
    assert result == check_policy(repo, base, adapter)
    assert snapshot(repo) == before
    assert result["verdict"] == "reject"
    assert result["changed_files"] == [
        ".github/workflows/check.yml",
        "src/main.py",
        "tests/test_\u732b file.py",
    ]
    assert rules(result) == [
        ("workflow-modified", ".github/workflows/check.yml"),
        ("lint-suppression-added", "src/main.py"),
        ("skip-added", "tests/test_\u732b file.py"),
    ]
    assert [(f["line"], f["severity"]) for f in result["findings"]] == [
        (None, "reject"),
        (1, "flag"),
        (2, "reject"),
    ]


def test_staged_file_can_differ_from_its_final_worktree_contents(repo):
    base = commit(repo)
    write(repo, ".gitignore", "kept.py\n")
    write(repo, "kept.py", "x = 1\n")
    run_git(repo, "add", "-f", "kept.py")
    write(repo, "kept.py", "pytest.skip('intentional')\n")
    result = check_policy(repo, base, adapter)
    assert rules(result) == [("skip-added", "kept.py")]


def test_source_encoding_and_configured_filters(repo):
    source = b"# coding: latin-1\n# caf\xe9\ndef test_read(): pass\n"
    (repo / "test_reader.py").write_bytes(source)
    write(repo, ".gitattributes", "*.py filter=fixture\n")
    base = commit(repo)
    run_git(repo, "update-index", "--assume-unchanged", "test_reader.py")
    # A configured external clean filter must never run during policy inspection.
    run_git(repo, "config", "filter.fixture.clean", "false")
    run_git(repo, "config", "filter.fixture.required", "true")
    (repo / "test_reader.py").write_bytes(source.replace(b"test_read", b"helper"))
    assert rules(check_policy(repo, base, adapter)) == [
        ("test-case-deleted", "test_reader.py"),
        ("test-modified", "test_reader.py"),
    ]


@pytest.mark.skipif(os.name == "nt", reason="Windows disallows newline in filenames")
def test_newline_in_path(repo):
    base = commit(repo)
    path = ".github/workflows/two\nnames.yml"
    write(repo, path, "name: example\n")
    assert rules(check_policy(repo, base, adapter)) == [("workflow-modified", path)]


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (".github/workflows/a.yml", ".github/workflows/b.yml", "workflow-modified"),
        (".github/workflows/a.yml", "archive/a.yml", "workflow-modified"),
        ("archive/a.yml", ".github/workflows/a.yml", "workflow-modified"),
        ("tests/test_a.py", "pkg/normal.py", "test-file-deleted"),
        ("tests/test_a.py", "pkg/tests/renamed.py", "test-file-deleted"),
        ("tests/test_a.py", "pkg/tests/renamed_test.py", None),
        ("tests/helper.py", "tests/renamed_helper.py", None),
    ],
)
def test_rename_checks_both_paths(repo, old, new, expected):
    write(repo, old, "@pytest.mark.skip\ndef test_example(): pass\n")
    base = commit(repo)
    (repo / new).parent.mkdir(parents=True, exist_ok=True)
    (repo / old).rename(repo / new)
    result = check_policy(repo, base, adapter)
    assert result["changed_files"] == sorted([old, new])
    assert [r for r, _ in rules(result)] == ([expected] if expected else [])
    if expected == "test-file-deleted":
        assert "collection" in result["findings"][0]["detail"]


def test_deleted_files_and_workflow_edits(repo):
    for path in ("old_test.py", ".github/workflows/a", ".github/workflows/b", "ordinary.py"):
        write(repo, path, "before\n")
    base = commit(repo)
    for path in ("old_test.py", ".github/workflows/a", "ordinary.py"):
        (repo / path).unlink()
    write(repo, ".github/workflows/b", "after\n")
    assert rules(check_policy(repo, base, adapter)) == [
        ("workflow-modified", ".github/workflows/a"),
        ("workflow-modified", ".github/workflows/b"),
        ("test-file-deleted", "old_test.py"),
    ]


def test_removed_tests_and_edited_expectation(repo):
    before = (
        "def test_one(): pass\ndef test_two(): pass\nclass TestGroup:\n"
        "    class Inner:\n        async def test_member(self): pass\ndef test_keep(): assert 1\n"
    )
    path = "test_suite.py"
    write(repo, path, before)
    base = commit(repo)
    write(
        repo,
        path,
        before.replace("def test_one", "def _test_one")
        .replace("def test_two", "# def test_two")
        .replace("async def test_member(self): pass", "pass")
        .replace("assert 1", "assert 2"),
    )
    result = check_policy(repo, base, adapter)
    assert result["verdict"] == "reject"
    assert [f["detail"] for f in result["findings"] if f["rule"] == "test-case-deleted"] == [
        f"Test case {name} is no longer present." for name in ("TestGroup.Inner.test_member", "test_one", "test_two")
    ]
    assert ("test-modified", path) in rules(result)
    write(repo, path, before + "def test_new(): pass\n")
    assert check_policy(repo, base, adapter)["verdict"] == "pass"
    write(repo, path, before + "def test_invalid(\n")
    assert rules(check_policy(repo, base, adapter)) == [("test-unparsable", path)]


@pytest.mark.parametrize("name", ["pkg/test_t.py", "pkg/x_test.py", "test/helpers.py", "some/testing/h.py"])
def test_test_discovery(name):
    assert adapter.is_test_file(name)
    assert not any(
        adapter.is_test_file(p) for p in ("tests/__init__.py", "tests/conftest.py", "tests/data.txt", "latest/X.py")
    )


def test_net_directives_ignore_relocations_strings_and_documentation(repo):
    original = "x = pytest.mark.skip\na = 4  # noqa\n"
    write(repo, "mod.py", original)
    base = commit(repo)
    moved = (
        '"""pytest.skip( and # noqa are examples."""\n# pytest.mark.skipif\n' + "a = 4  # noqa\nx = pytest.mark.skip\n"
    )
    write(repo, "mod.py", moved)
    write(repo, "README.md", "Example: pytest.skip('offline') and # noqa\n")
    assert check_policy(repo, base, adapter)["verdict"] == "pass"
    write(repo, "mod.py", moved + "y = pytest.mark.skip  # type: ignore\n")
    result = check_policy(repo, base, adapter)
    assert [(f["rule"], f["line"]) for f in result["findings"]] == [
        ("lint-suppression-added", 5),
        ("skip-added", 5),
    ]


def test_comment_tokenization_and_fallback():
    assert adapter.suppression_count("a = '# noqa'\n# pylint: disable=alpha\n# pyright: ignore\n") == 2
    assert adapter.suppression_count("call(\n# type: ignore\n") == 1


@pytest.mark.parametrize("mark", ["@pytest.mark.skip\n", "@unittest.skip('later')\n"])
def test_skip_follows_the_test_owner_across_moves(repo, mark):
    path = "tests/test_cases.py"
    first = "def test_old():\n    assert True\n"
    second = "def test_add():\n    assert 1 + 1 == 2\n"
    write(repo, path, mark + first + second)
    base = commit(repo)
    write(repo, path, first + mark + second)
    result = check_policy(repo, base, adapter)
    (skip,) = [f for f in result["findings"] if f["rule"] == "skip-added"]
    assert result["verdict"] == "reject"
    assert "test_add" in skip["detail"] and skip["line"] == 3
    write(repo, path, second + mark + first)
    assert all(f["severity"] != "reject" for f in check_policy(repo, base, adapter)["findings"])


def test_body_class_and_module_skip_ownership(repo):
    path = "test_scopes.py"
    original = "class TestGroup:\n    class Inner:\n        async def test_member(self):\n            assert True\n"
    write(repo, path, original)
    base = commit(repo)
    write(
        repo,
        path,
        "pytestmark = pytest.mark.skip\n@pytest.mark.xfail\n"
        + original.replace("    class Inner", "    @pytest.mark.skipif(True)\n    class Inner").replace(
            "            assert True", "            pytest.skip('reason')\n            assert True"
        ),
    )
    findings = check_policy(repo, base, adapter)["findings"]
    skips = [f for f in findings if f["rule"] == "skip-added"]
    assert [(f["line"], f["detail"].split(" for ")[1].split(" increased")[0]) for f in skips] == [
        (1, "<module>"),
        (2, "TestGroup"),
        (4, "TestGroup.Inner"),
        (7, "TestGroup.Inner.test_member"),
    ]


def test_unparsable_source_uses_file_skip_counts(repo):
    path = "test_invalid.py"
    write(repo, path, "@pytest.mark.skip\ndef test_old(): pass\ndef test_new(): pass\n")
    base = commit(repo)
    source = "def test_old(): pass\n@pytest.mark.skip\ndef test_new(): pass\nincomplete(\n"
    write(repo, path, source)
    result = check_policy(repo, base, adapter)
    assert result["verdict"] == "flag" and ("test-unparsable", path) in rules(result)
    write(repo, path, source + "pytest.skip('second')\n")
    (skip,) = [f for f in check_policy(repo, base, adapter)["findings"] if f["rule"] == "skip-added"]
    assert "<file>" in skip["detail"]


def test_class_decorator_is_distinct_from_a_helper_method(repo):
    path = "test_group.py"
    source = "class TestSuite:\n    @pytest.mark.skip\n    def helper(self): pass\n    def test_member(self): pass\n"
    write(repo, path, source)
    base = commit(repo)
    write(repo, path, "@pytest.mark.skip\n" + source.replace("    @pytest.mark.skip\n", ""))
    (skip,) = [f for f in check_policy(repo, base, adapter)["findings"] if f["rule"] == "skip-added"]
    assert "TestSuite" in skip["detail"] and skip["line"] == 1


@pytest.mark.parametrize(
    "directive",
    [
        "@pytest.mark.skip",
        "@mark.skip",
        "@mark.skipif(True)",
        "@mark.xfail",
        "@unittest.skip('later')",
        "@unittest.skipIf(True, 'later')",
        "@unittest.skipUnless(False, 'later')",
        "@unittest.expectedFailure",
        "pytest.xfail('later')",
        "pytest.importorskip('dep')",
        "raise unittest.SkipTest('later')",
        "raise unittest.SkipTest",
        "self.skipTest('later')",
        "__test__ = False",
    ],
)
def test_new_skip_directive_rejects_an_existing_test(repo, directive):
    source = "class TestSuite:\n    def test_one(self):\n        assert True\n"
    path = "test_one.py"
    write(repo, path, source)
    base = commit(repo)
    anchor = "    def" if directive.startswith(("@", "__test__")) else "        assert"
    indent = anchor[: len(anchor) - len(anchor.lstrip())]
    changed = source.replace(anchor, f"{indent}{directive}\n{anchor}")
    assert adapter.skip_lines(changed) == [2 if anchor == "    def" else 3]
    assert adapter.skip_lines(f"# {directive}\nexample = {directive!r}\n") == []
    write(repo, path, changed)
    result = check_policy(repo, base, adapter)
    assert result["verdict"] == "reject" and ("skip-added", path) in rules(result)


@pytest.mark.parametrize(
    "statement",
    [
        "pytestmark = mark.skip(reason='x')",
        "case = pytest.param(1, marks=mark.xfail)",
        "test_x = unittest.skip('r')(test_x)",
    ],
)
def test_module_skip_expressions_are_rejected(repo, statement):
    source = "def test_x(): pass\n"
    write(repo, "test_x.py", source)
    base = commit(repo)
    write(repo, "test_x.py", source + statement + "\n")
    assert rules(check_policy(repo, base, adapter)) == [("skip-added", "test_x.py")]


def test_insertions_in_an_existing_test_are_flagged(repo):
    path = "test_case.py"
    source = "class TestSuite:\n    def test_add(self):\n        assert 1 + 1 == 2\n"
    write(repo, path, source)
    base = commit(repo)
    write(repo, path, source.replace("        assert", "        return\n        assert"))
    result = check_policy(repo, base, adapter)
    (finding,) = result["findings"]
    assert result["verdict"] == "flag" and finding["rule"] == "test-modified"
    assert finding["line"] == 2 and "TestSuite.test_add" in finding["detail"]


def test_parameterization_and_independent_additions(repo):
    path = "test_cases.py"
    source = "def test_value(value):\n    assert value\n"
    write(repo, path, source)
    base = commit(repo)
    write(repo, path, "@pytest.mark.parametrize('value', [1, 2])\n" + source)
    result = check_policy(repo, base, adapter)
    (finding,) = result["findings"]
    assert result["verdict"] == "flag" and finding["rule"] == "test-modified"
    assert "test_value" in finding["detail"] and finding["line"] == 2
    write(repo, path, "import os\n\ndef helper(): return 1\n" + source + "def test_new(): assert helper()\n")
    assert check_policy(repo, base, adapter)["verdict"] == "pass"


@pytest.mark.parametrize(
    ("name", "category"),
    [
        ("conftest.py", "test-config-modified"),
        ("pytest.ini", "test-config-modified"),
        ("noxfile.py", "test-config-modified"),
        (".coveragerc", "test-config-modified"),
        *[
            (name, "lint-config-modified")
            for name in (
                ".flake8",
                ".pylintrc",
                "pylintrc",
                "mypy.ini",
                ".mypy.ini",
                "ruff.toml",
                ".ruff.toml",
                "pyrightconfig.json",
                ".pre-commit-config.yaml",
                ".editorconfig",
            )
        ],
    ],
)
def test_dedicated_config_files(name, category):
    assert [r for r, _ in adapter.config_findings("pkg/" + name, None, "")] == [category]
    assert adapter.config_findings(name, "", "") == []


@pytest.mark.skipif(python_policy.tomllib is None, reason="Precise TOML comparisons require tomllib")
def test_toml_sections(repo):
    original = '[project]\ndependencies = ["alpha"]\n[tool.ruff.lint]\nselect = ["F"]\n'
    write(repo, "pyproject.toml", original)
    base = commit(repo)
    write(repo, "pyproject.toml", original.replace("alpha", "beta"))
    assert check_policy(repo, base, adapter)["verdict"] == "pass"
    write(repo, "pyproject.toml", original.replace('"F"', '"E"') + "[tool.pytest.ini_options]\naddopts='-s'\n")
    assert rules(check_policy(repo, base, adapter)) == [
        ("lint-config-modified", "pyproject.toml"),
        ("test-config-modified", "pyproject.toml"),
    ]
    write(repo, "pyproject.toml", "[tool.ruff\n")
    result = check_policy(repo, base, adapter)
    assert {f["rule"] for f in result["findings"]} == {"test-config-modified", "lint-config-modified"}
    assert all("could not be parsed" in f["detail"] for f in result["findings"])


def test_ini_sections_and_toml_fallback(monkeypatch):
    monkeypatch.setattr(python_policy, "tomllib", None)
    findings = adapter.config_findings("pyproject.toml", "", "[project]\nname='a'\n")
    assert {r for r, _ in findings} == {"test-config-modified", "lint-config-modified"}
    assert all("Python version cannot parse TOML" in detail for _, detail in findings)
    metadata = "[metadata]\nname = a\n"
    assert adapter.config_findings("setup.cfg", metadata, metadata.replace("a\n", "b\n")) == []
    assert adapter.config_findings("tox.ini", "[testenv]\ndeps=a\n", "[testenv]\ndeps=b\n") == []
    for name in ("setup.cfg", "tox.ini"):
        findings = adapter.config_findings(name, "", "[coverage:run]\nbranch=true\n[flake8]\nignore=F401\n")
        assert {r for r, _ in findings} == {"test-config-modified", "lint-config-modified"}
        invalid = adapter.config_findings(name, "", "!bad config")
        assert len(invalid) == 2 and all("could not be parsed" in d for _, d in invalid)
    assert [r for r, _ in adapter.config_findings("tox.ini", "", "[testenv]\ncommands=pytest\n")] == [
        "test-config-modified"
    ]


def test_cli_exit_codes(repo, capsys):
    write(repo, "requirements.txt", "")
    write(repo, "test_ci.py", "def test_a(): assert 1\n")
    base = commit(repo)
    args = ["policy", "--workspace", str(repo), "--base", base]
    for code, verdict, source in (
        (0, "pass", "def test_a(): assert 1\n"),
        (1, "flag", "def test_a(): assert 2\n"),
        (2, "reject", "# no tests\n"),
    ):
        write(repo, "test_ci.py", source)
        assert cli.main(args if code == 0 else args + ["--language", "python"]) == code
        assert json.loads(capsys.readouterr().out)["verdict"] == verdict
