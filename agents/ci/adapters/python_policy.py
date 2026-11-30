"""Static inspection of Python tests, comments and tool configuration."""

import ast
from bisect import bisect_left, bisect_right
from collections import defaultdict
import configparser
import io
from pathlib import PurePosixPath
import re
import tokenize

try:
    import tomllib
except ImportError:  # Python 3.10
    tomllib = None


_TEST = "test-config-modified"
_LINT = "lint-config-modified"
_TEST_FILES = {"conftest.py", "pytest.ini", "noxfile.py", ".coveragerc"}
_LINT_FILES = {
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
}
_SUPPRESSION = re.compile(r"#\s*(?:noqa\b|(?:type|pyright)\s*:\s*ignore\b|pylint\s*:\s*disable\b)", re.I)


def is_collected_test_file(path):
    p = PurePosixPath(path)
    return p.suffix == ".py" and (p.stem.startswith("test_") or p.stem.endswith("_test"))


def is_test_file(path):
    p = PurePosixPath(path)
    return (
        p.suffix == ".py"
        and p.name not in {"conftest.py", "__init__.py"}
        and (is_collected_test_file(path) or bool({"tests", "test", "testing"}.intersection(p.parts[:-1])))
    )


def _parse(source):
    try:
        # Parsing bytes honors a source encoding declaration as well as a UTF-8 BOM.
        return ast.parse(source.encode("utf-8", "surrogateescape"))
    except (SyntaxError, ValueError, UnicodeError, RecursionError):
        return None


def _definitions(tree):
    """Yield enclosing classes before methods, leaving local functions with their enclosing owner."""
    pending = [(tree, ())]
    while pending:
        node, classes = pending.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield ".".join((*classes, node.name)), node
            continue
        if isinstance(node, ast.ClassDef):
            classes = (*classes, node.name)
            yield ".".join(classes), node
        pending.extend((child, classes) for child in reversed(list(ast.iter_child_nodes(node))))


def _tests(tree):
    return (
        (name, node)
        for name, node in _definitions(tree)
        if not isinstance(node, ast.ClassDef) and node.name.startswith("test")
    )


def test_definitions(source):
    tree = _parse(source)
    if tree is None:
        return None
    try:
        return {name: (ast.dump(node, include_attributes=False), node.lineno) for name, node in _tests(tree)}
    except RecursionError:
        return None


def test_ids(source):
    tree = _parse(source)
    if tree is None:
        return None
    return {name for name, _ in _tests(tree)}


def skip_sites(source, hits):
    tree = _parse(source)
    if tree is None:
        return None
    owners = ["<module>"] * len(hits)
    for name, node in _definitions(tree):
        first = min((d.lineno for d in node.decorator_list), default=node.lineno)
        start, end = bisect_left(hits, first), bisect_right(hits, node.end_lineno)
        for i in range(start, end):
            owners[i] = name
    result = defaultdict(list)
    for owner, line in zip(owners, hits):
        result[owner].append(line)
    return result


def suppression_lines(source):
    try:
        return [
            t.start[0]
            for t in tokenize.generate_tokens(io.StringIO(source).readline)
            if t.type == tokenize.COMMENT and _SUPPRESSION.search(t.string)
        ]
    except (tokenize.TokenError, SyntaxError, UnicodeError):
        return [i for i, line in enumerate(source.split("\n"), 1) if _SUPPRESSION.search(line)]


def _sections(name, source):
    if name == "pyproject.toml":
        config = tomllib.loads(source)
        tool = config.get("tool", {})
        sections = {f"tool.{key}": value for key, value in tool.items()} if isinstance(tool, dict) else {}
    else:
        config = configparser.ConfigParser(interpolation=None)
        config.read_string(source)
        sections = {key: dict(config[key]) for key in config.sections()}
    tests, lint = {}, {}
    for key, value in sections.items():
        section = key.lower()
        if section.startswith(("tool.pytest", "tool.coverage", "coverage:")) or section in {
            "tool:pytest",
            "pytest",
        }:
            tests[key] = value
        elif name == "tox.ini" and (
            section in {"tox", "testenv"} or section.startswith(("tox:", "testenv:"))
        ):
            settings = {k: v for k, v in value.items() if k not in {"deps", "requires", "extras"}}
            if settings:
                tests[key] = settings
        if section.startswith(("tool.ruff", "tool.mypy", "tool.pylint", "mypy", "pylint")) or section in {
            "tool.black",
            "tool.isort",
            "tool.pyright",
            "tool.flake8",
            "flake8",
            "isort",
            "pycodestyle",
        }:
            lint[key] = value
    return tests, lint


def config_findings(path, before, after):
    """Classify a changed Git path, including a mode-only change with identical text."""
    name = PurePosixPath(path).name
    if name == "pyproject.toml" and tomllib is None:
        detail = (
            "This Python version cannot parse TOML, so the configuration change requires conservative review."
        )
        return [(_TEST, detail), (_LINT, detail)]
    if before == after:
        return []
    if name in _TEST_FILES:
        return [(_TEST, "The test configuration file changed.")]
    if name in _LINT_FILES:
        return [(_LINT, "The lint configuration file changed.")]
    if name not in {"pyproject.toml", "setup.cfg", "tox.ini"}:
        return []
    try:
        old = _sections(name, before or "")
        new = _sections(name, after or "")
    except (ValueError, configparser.Error, RecursionError):
        detail = "The configuration could not be parsed for comparison and requires review."
        return [(_TEST, detail), (_LINT, detail)]
    return [
        (rule, detail)
        for rule, detail, a, b in (
            (_TEST, "Test configuration settings changed.", old[0], new[0]),
            (_LINT, "Lint configuration settings changed.", old[1], new[1]),
        )
        if a != b
    ]
