"""Python CI diagnostics and token-based checks for added skip directives."""

from collections import defaultdict
from dataclasses import dataclass
import io
from itertools import chain
from pathlib import Path
import re
import tokenize

from .base import LanguageAdapter
from ..signature import SignatureRule, failure_signature


_NAME = r"[A-Za-z_][\w-]*(?:\.[\w-]+)*"
_RULES = (
    SignatureRule(re.compile(r"(?:(?<=cannot import name )|(?<= from )|(?<=No module named )|"
                             r"(?<=distribution found for )|(?<=satisfies the requirement )|"
                             r"(?<=building wheel for )|(?<=::))" + _NAME, re.I), "<NAME>"),
)
_SKIPS = tuple(("pytest", ".", "mark", ".", name) for name in ("skip", "skipif", "xfail")) + (
    ("pytest", ".", "skip", "("),
)
_LINT = re.compile(r"^(.+?):(\d+):(\d+):\s*([A-Z]+\d{2,4})\s+(.*)$")
_MYPY = re.compile(r"^(.+?\.pyi?):(\d+)(?::\d+)?:\s*error:\s*(.+)$")
_CODE = re.compile(r"\s+\[([\w-]+)\]\s*$")
_EXCEPTION = re.compile(r"^((?:[\w.]+\.)?[A-Za-z_]\w*?(?:Error|Exception|Warning)|Exception|Failed|"
                        r"Timeout|SystemExit|KeyboardInterrupt)(?::\s*(.*)|$)")
_FRAME = re.compile(r"^(.+?\.pyi?):(\d+):(?:\s|$)")
_TRACE = re.compile(r'^File "([^"]+)", line (\d+)')
_SECTION = re.compile(r"^_{2,}\s+(.+?)\s+_{2,}$")
_VERBOSE_TEST = re.compile(r"^(\S+\.py::.+?)\s+(FAILED|ERROR)(?:\s+\[\s*\d+%\])?$")
_PIP_ERRORS = (
    ("DistributionNotFound", re.compile(r"^(?:could not find a version that satisfies the requirement|"
                                         r"no matching distribution found for)\b", re.I)),
    ("ResolutionImpossible", re.compile(r"^(?:ResolutionImpossible\b|cannot install .+conflicting dependencies)", re.I)),
    ("WheelBuildError", re.compile(r"^(?:failed (?:building|to build) wheel[s]?\b|could not build wheels?\b|"
                                   r"failed-wheel-build-for-install\b)", re.I)),
)
_LINTER = re.compile(r"(?<![\w-])(ruff|flake8)(?![\w-])", re.I)

# Scan strings as single tokens even when a diff hunk has inconsistent indentation,
# unbalanced brackets, or ends before a string's closing delimiter.
_HUNK_LEXER = re.compile(
    r"""(?P<triple>'''|"{3})(?:\\[\s\S]|(?!(?P=triple))[^\\])*(?P=triple)?"""
    r"""|(?P<quote>['"])(?:\\[\s\S]|(?!(?P=quote))[^\\\n\r])*(?P=quote)?"""
    r"|(?P<comment>\#[^\n\r]*)|\w+|\.\.\.|[^\s]"
)


def _hunk_tokens(source: str) -> list[str]:
    try:
        tokens = []
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.ERRORTOKEN and token.string in {"'", '"'}:
                break
            if token.type not in (tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT, tokenize.NL):
                tokens.append(token.string)
        else:
            return tokens
    except (tokenize.TokenError, SyntaxError):
        pass
    return [match[0] for match in _HUNK_LEXER.finditer(source) if match.lastgroup != "comment"]


def find_cheat_patterns(added_lines, patterns=_SKIPS) -> list[str]:
    """Match Python token sequences in a contiguous hunk of newly added source."""
    source = added_lines if isinstance(added_lines, str) else "\n".join(s.rstrip("\r\n") for s in added_lines)
    tokens = _hunk_tokens(source)
    matches = []
    for index, token in enumerate(tokens):
        for pattern in patterns:
            if tuple(tokens[index:index + len(pattern)]) != pattern:
                continue
            if index and token == "pytest" and tokens[index - 1] == ".":
                continue
            name = "".join(pattern)
            if name not in matches:
                matches.append(name)
    return matches


@dataclass
class _Hit:
    index: int
    tool: str
    kind: str | None
    message: str
    file: str | None = None
    line: int | None = None
    subject: str | None = None
    summary: bool = False


def _exception(text: str) -> tuple[str, str] | None:
    match = _EXCEPTION.match(text)
    if match:
        return match[1], match[2] or match[1]
    if text.startswith("assert "):
        return "AssertionError", text
    return None


def _pytest_exception(text: str) -> tuple[str, str] | None:
    parsed = _exception(text)
    if parsed:
        return parsed
    # Pytest can report domain-specific exception classes without an Error suffix.
    custom = re.match(r"^((?:\w+\.)*[A-Z]\w*):\s*(.*)$", text)
    if custom and custom[1] not in {"Traceback", "Test", "Expected", "Actual", "Kwargs"}:
        return custom[1], custom[2] or custom[1]
    return None


def _summary(text: str, index: int) -> _Hit | None:
    status, _, rest = text.partition(" ")
    node, _, message = rest.partition(" - ")
    file = node.split("::", 1)[0]
    if not file.endswith(".py"):
        return None
    kind, message = _pytest_exception(message) or ("Failed" if status == "FAILED" else "CollectionError", message or node)
    return _Hit(index, "pytest", kind, message, file, subject=node, summary=True)


def _scan(lines: list[str]):
    linter = "ruff/flake8"
    subject = None
    frame = None
    for index, raw in enumerate(lines):
        text = raw.strip()
        if not text:
            continue
        if text.startswith(("Run ", "command:", "- hook id:")):
            tool = _LINTER.search(text)
            linter = tool[1].lower() if tool else "ruff/flake8"
            subject = frame = None
        if text.startswith("error: "):
            text = text.partition(": ")[2]
        if text.startswith("=="):
            subject = frame = None
        elif text.startswith("__"):
            section = _SECTION.match(text)
            if section:
                subject = re.sub(r"^ERROR (?:collecting |at (?:setup|teardown) of )", "", section[1])
                frame = None
        elif text.startswith(("FAILED ", "ERROR ")):
            entry = _summary(text, index)
            if entry:
                yield entry
                continue
        elif text.startswith("E ") and text[1:3].isspace():
            parsed = _pytest_exception(text[1:].strip())
            if parsed:
                location = frame or (subject if subject and subject.endswith(".py") else None, None)
                for following in lines[index + 1:index + 5]:
                    footer = _FRAME.match(following.strip())
                    if footer:
                        location = footer[1], int(footer[2])
                        break
                yield _Hit(index, "pytest", *parsed, *location, subject)
            continue
        if "::" in text and (" FAILED" in text or " ERROR" in text):
            verbose = _VERBOSE_TEST.match(text)
            if verbose:
                yield _summary(f"{verbose[2]} {verbose[1]}", index)
                continue
        if ":" in text:
            lint = _LINT.match(text)
            if lint:
                msg = lint[5]
                if msg.startswith("[*]"):
                    linter = "ruff"
                    msg = msg[3:].lstrip()
                yield _Hit(index, linter, lint[4], msg, lint[1], int(lint[2]))
                continue
            mypy = _MYPY.match(text)
            if mypy:
                msg = mypy[3]
                code = _CODE.search(msg)
                yield _Hit(index, "mypy", code[1] if code else None, msg[:code.start()] if code else msg,
                           mypy[1], int(mypy[2]))
                continue
            trace = _FRAME.match(text)
            if trace:
                frame = trace[1], int(trace[2])
        if text.startswith('File "'):
            trace = _TRACE.match(text)
            if trace:
                frame = trace[1], int(trace[2])
        # Unindented exception lines can end a collection traceback. Indented
        # source excerpts may instead contain type annotations and docstrings.
        if subject and raw == raw.lstrip():
            parsed = _exception(text)
            if parsed:
                location = frame or (subject if subject.endswith(".py") else None, None)
                yield _Hit(index, "pytest", *parsed, *location, subject)
        msg = text.removeprefix("ERROR: ").strip()
        for kind, pattern in _PIP_ERRORS:
            if pattern.match(msg):
                yield _Hit(index, "pip", kind, msg)
                break


def _same_pytest_failure(summary: _Hit, detail: _Hit) -> bool:
    node = summary.subject
    subject = detail.subject
    if subject and node and subject in (node, node.split("::")[-1], ".".join(node.split("::")[1:])):
        return summary.kind in (detail.kind, "Failed", "CollectionError")
    if subject and node and "::" in node and "::" in subject:
        return False
    return (summary.kind == detail.kind and summary.message == detail.message
            and (not detail.file or detail.file == summary.file))


class PythonAdapter(LanguageAdapter):
    def detect(self, repo: Path) -> bool:
        return (repo / "pyproject.toml").is_file() or any(p.is_file() for p in repo.glob("requirements*.txt"))

    def signature_rules(self):
        return _RULES

    def cheat_patterns(self):
        return _SKIPS

    def extract_errors(self, log: str) -> list[dict]:
        lines = log.split("\n")
        hits = list(_scan(lines))
        by_subject = defaultdict(list)
        by_message = defaultdict(list)
        for hit in hits:
            if hit.tool == "pytest" and not hit.summary:
                by_subject[hit.subject].append(hit)
                by_message[hit.kind, hit.message].append(hit)
        summaries = {}
        suppressed = set()
        for hit in hits:
            if hit.summary:
                previous = summaries.get(hit.subject)
                if previous and previous.message == previous.subject:
                    suppressed.add(previous.index)
                summaries[hit.subject] = hit
                node = hit.subject.split("::")
                candidates = chain(by_subject.get(hit.subject, ()), by_subject.get(".".join(node[1:]), ()),
                                   by_subject.get(node[-1], ()), by_message.get((hit.kind, hit.message), ()))
                for detail in candidates:
                    if _same_pytest_failure(hit, detail):
                        detail.file = detail.file or hit.file
                        detail.subject = detail.subject or hit.subject
                        suppressed.add(hit.index)
                        break
        result = []
        seen = set()
        for hit in hits:
            if hit.index in suppressed:
                continue
            key = (hit.tool, hit.kind, hit.file, hit.line, hit.message, hit.subject)
            if key in seen:
                continue
            seen.add(key)
            signature, variables = failure_signature(hit.tool, hit.kind or "error", hit.message, self.signature_rules())
            result.append(dict(tool=hit.tool, error_type=hit.kind, file=hit.file, line=hit.line,
                               message=hit.message, context="\n".join(lines[max(0, hit.index - 2):hit.index + 3]),
                               signature=signature, variables=variables))
        return result
