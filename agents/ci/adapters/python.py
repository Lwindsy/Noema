"""Python CI diagnostics and token-based checks for added skip directives."""

import io
import re
import shlex
import tokenize
from collections import defaultdict
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

from ..diagnosis.signature import SignatureRule, failure_signature
from . import python_policy
from .base import LanguageAdapter
from .logblocks import FAILED_HOOK, HUNK_HEADER, TRACE_HEADER, after_hunk, trace_terminal
from .python_env import env_spec
from .python_related import related_tests

_NAME = r"[A-Za-z_][\w-]*(?:\.[\w-]+)*"
_RULES = (
    SignatureRule(
        re.compile(
            r"(?:(?<=cannot import name )|(?<= from )|(?<=No module named )|"
            r"(?<=distribution found for )|(?<=satisfies the requirement )|"
            r"(?<=building wheel for )|(?<=::))" + _NAME,
            re.I,
        ),
        "<NAME>",
    ),
)
_SKIPS = (
    *(("pytest", ".", "mark", ".", name) for name in ("skip", "skipif", "xfail")),
    *(("mark", ".", name) for name in ("skip", "skipif", "xfail")),
    *(("pytest", ".", name, "(") for name in ("skip", "xfail", "importorskip")),
    *(("unittest", ".", name) for name in ("skip", "skipIf", "skipUnless", "expectedFailure", "SkipTest")),
    ("self", ".", "skipTest", "("),
    ("__test__", "=", "False"),
)
_LINT = re.compile(r"^(.+?):(\d+):(\d+):\s*([A-Z]+\d{2,4})\s+(.*)$")
_MYPY = re.compile(r"^(.+?\.pyi?):(\d+)(?::\d+)?:\s*error:\s*(.+)$")
_CODE = re.compile(r"\s+\[([\w-]+)\]\s*$")
_EXCEPTION = re.compile(
    r"^((?:[\w.]+\.)?[A-Za-z_]\w*?(?:Error|Exception|Warning)|Exception|Failed|"
    r"Timeout|SystemExit|KeyboardInterrupt)(?::\s*(.*)|$)"
)
_FRAME = re.compile(r"^(.+?\.pyi?):(\d+):(?:\s|$)")
_TRACE = re.compile(r'^File "([^"]+)", line (\d+)')
_SECTION = re.compile(r"^_{2,}\s+(.+?)\s+_{2,}$")
_VERBOSE_TEST = re.compile(r"^(\S+\.py::.+?)\s+(FAILED|ERROR)(?:\s+\[\s*\d+%\])?$")
_PIP_ERRORS = (
    (
        "DistributionNotFound",
        re.compile(
            r"^(?:could not find a version that satisfies the requirement|"
            r"no matching distribution found for)\b",
            re.I,
        ),
    ),
    (
        "ResolutionImpossible",
        re.compile(r"^(?:ResolutionImpossible\b|cannot install .+conflicting dependencies)", re.I),
    ),
    (
        "WheelBuildError",
        re.compile(
            r"^(?:failed (?:building|to build) wheel[s]?\b|could not build wheels?\b|"
            r"failed-wheel-build-for-install\b)",
            re.I,
        ),
    ),
)
_LINTER = re.compile(r"(?<![\w-])(ruff|flake8)(?![\w-])", re.I)
_PYRIGHT = re.compile(r"^(.+?):(\d+):(\d+)\s+-\s+error:\s*(.+)$")
_RIGHT_CODE = re.compile(r"\s*\((report[A-Z]\w*)\)$")
_RIGHT_INDENT = re.compile(r"^(?:[ \t\u00a0]|\u00c2\u00a0)+")
_PYTYPE = re.compile(r"\bpytype\b", re.I)
_PYTYPE_CODES = {
    "annotation-type-mismatch",
    "attribute-error",
    "bad-concrete-type",
    "bad-return-type",
    "bad-slots",
    "bad-unpacking",
    "base-class-error",
    "container-type-mismatch",
    "duplicate-keyword-argument",
    "ignored-abstractmethod",
    "import-error",
    "invalid-annotation",
    "invalid-function-definition",
    "invalid-signature-mutation",
    "missing-parameter",
    "module-attr",
    "mro-error",
    "name-error",
    "not-indexable",
    "pyi-error",
    "unsupported-operands",
    "wrong-arg-count",
    "wrong-arg-types",
    "wrong-keyword-args",
}
_UNIT = re.compile(r"^(?:FAIL|ERROR): (\w+ \((?:\w+\.)+\w+\)(?: .*)?)$")
_UNIT_SUMMARY = re.compile(r"^FAILED \((?=[^)]*(?:failures|errors)=)\w+=\d+(?:, \w+=\d+)*\)$")
_CHAIN = {
    "During handling of the above exception, another exception occurred:",
    "The above exception was the direct cause of the following exception:",
}
_HOOK_END = re.compile(r"\.{3,}.*(?:Passed|Skipped)$", re.I)
_ARROW = re.compile(r"^-->\s+(.+):(\d+):\d+$")
_NOTEBOOK_FRAME = re.compile(r"^File (.+?):(\d+)(?:,|$)")
_PYTEST_COMMAND = re.compile(r"(?:^|[\s/\\])(?:pytest(?:\.exe)?|py\.test)(?=\s|$)")

# Scan strings as single tokens even when a diff hunk has inconsistent indentation,
# unbalanced brackets, or ends before a string's closing delimiter.
_HUNK_LEXER = re.compile(
    r"""(?P<triple>'''|"{3})(?:\\[\s\S]|(?!(?P=triple))[^\\])*(?P=triple)?"""
    r"""|(?P<quote>['"])(?:\\[\s\S]|(?!(?P=quote))[^\\\n\r])*(?P=quote)?"""
    r"|(?P<comment>\#[^\n\r]*)|\w+|\.\.\.|[^\s]"
)


def _hunk_tokens(source: str) -> list[tuple[str, int]]:
    try:
        tokens = []
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.ERRORTOKEN and token.string in {"'", '"'}:
                break
            if token.type not in (tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT, tokenize.NL):
                tokens.append((token.string, token.start[0]))
        else:
            return tokens
    except (tokenize.TokenError, SyntaxError, UnicodeError):
        pass
    tokens = []
    line = 1
    end = 0
    for match in _HUNK_LEXER.finditer(source):
        line += source.count("\n", end, match.start())
        if match.lastgroup != "comment":
            tokens.append((match[0], line))
        line += match[0].count("\n")
        end = match.end()
    return tokens


def _skip_matches(source, patterns):
    located = _hunk_tokens(source)
    tokens = [value for value, _ in located]
    for index, (token, line) in enumerate(located):
        for pattern in patterns:
            if tuple(tokens[index : index + len(pattern)]) != pattern:
                continue
            if index and tokens[index - 1] == "." and token in {"pytest", "mark", "unittest", "self", "__test__"}:
                continue
            yield "".join(pattern), line


def find_cheat_patterns(added_lines, patterns=_SKIPS) -> list[str]:
    """Match Python token sequences in a contiguous hunk of newly added source."""
    source = added_lines if isinstance(added_lines, str) else "\n".join(s.rstrip("\r\n") for s in added_lines)
    return list(dict.fromkeys(name for name, _ in _skip_matches(source, patterns)))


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
    context: str | None = None
    path_template: str | None = None


def _exception(text: str) -> tuple[str, str] | None:
    match = _EXCEPTION.match(text)
    if match:
        return match[1], match[2] or match[1]
    if text.startswith("assert "):
        return "AssertionError", text
    return None


def _pytest_exception(text: str, *, custom_allowed=True) -> tuple[str, str] | None:
    parsed = _exception(text)
    if parsed:
        return parsed
    # Pytest can report domain-specific exception classes without an Error suffix.
    custom = re.match(r"^((?:\w+\.)*[A-Z]\w*):\s*(.*)$", text)
    if custom and (custom_allowed or custom[1].endswith(("Error", "Exception", "Warning"))):
        return custom[1], custom[2] or custom[1]
    return None


def _summary(text: str, index: int) -> _Hit | None:
    status, _, rest = text.partition(" ")
    node, _, message = rest.partition(" - ")
    file = node.split("::", 1)[0]
    if not file.endswith(".py"):
        return None
    kind, message = _pytest_exception(message) or (
        "Failed" if status == "FAILED" else "CollectionError",
        message or node,
    )
    return _Hit(index, "pytest", kind, message, file, subject=node, summary=True)


def _trace_hit(lines, start, trace, tool, subject):
    terminal = trace_terminal(lines, start, trace["notebook"])
    if not terminal:
        return None
    end, kind = terminal
    while True:
        next_line = end + 1
        while next_line < len(lines) and not lines[next_line].strip():
            next_line += 1
        if (
            next_line < len(lines)
            and kind.rsplit(".", 1)[-1] == "CellExecutionError"
            and lines[next_line].startswith("---")
        ):
            # Notebook execution errors can embed a formatted traceback after the failing cell.
            while next_line < len(lines):
                inner = TRACE_HEADER.fullmatch(lines[next_line].strip())
                if inner or lines[next_line].startswith(("Run ", "error: ")):
                    break
                next_line += 1
            following = inner if inner and inner["notebook"] else None
        else:
            # Exception messages and notes can span lines before the chain separator.
            if next_line == end + 1:
                while next_line < len(lines):
                    extra = lines[next_line].strip()
                    if (
                        not extra
                        or extra in _CHAIN
                        or TRACE_HEADER.fullmatch(extra)
                        or extra.startswith(("Run ", "FAIL:", "ERROR:", "error:", "=="))
                    ):
                        break
                    next_line += 1
                while next_line < len(lines) and not lines[next_line].strip():
                    next_line += 1
            if next_line >= len(lines) or lines[next_line].strip() not in _CHAIN:
                break
            next_line += 1
            while next_line < len(lines) and not lines[next_line].strip():
                next_line += 1
            following = TRACE_HEADER.fullmatch(lines[next_line].strip()) if next_line < len(lines) else None
        terminal = trace_terminal(lines, next_line, following["notebook"]) if following else None
        if not terminal:
            break
        start = next_line
        end, kind = terminal
    if tool == "unittest" and kind == "Error":
        # A concurrent runner can print a generic status before the frame locals finish.
        following = end + 1
        while following < len(lines) and lines[following][:1].isspace():
            following += 1
        if following > end + 1 and following < len(lines):
            typed = _EXCEPTION.fullmatch(lines[following].strip())
            if typed:
                end, kind = following, typed[1]
    file = number = None
    for pos in range(end - 1, start, -1):
        frame = _TRACE.match(lines[pos].strip()) or _NOTEBOOK_FRAME.match(lines[pos].strip())
        if frame:
            file, number = frame[1], int(frame[2])
            break
    final = lines[end].strip().removeprefix("error: ")
    context = "\n".join(lines[max(start, end - 6) : end + 1])
    return _Hit(end, tool, kind, final[len(kind) :].removeprefix(":").lstrip(), file, number, subject, context=context)


def _hook_hit(lines, start, name, precommit):
    hook_id = code = None
    modified = False
    end = start + 1
    while end < len(lines):
        text = lines[end].strip()
        if not text.startswith("- "):
            break
        if text.startswith("- hook id: "):
            hook_id = text.partition(":")[2].strip()
        elif text.startswith("- exit code: "):
            code = text.partition(":")[2].strip()
        elif text == "- files were modified by this hook":
            modified = True
        end += 1
    if hook_id or code or modified or precommit:
        if modified:
            message = "Hook modified files"
        elif code and code != "0":
            message = f"Hook exited with code {code}"
        else:
            message = "Hook failed"
        if not hook_id:
            message = f"{name}: {message}"
        return _Hit(start, "pre-commit", hook_id, message, context="\n".join(lines[start:end]))


def _format_hit(index, tool, path, number=None):
    template = "Unsorted imports in <PATH>" if tool == "isort" else "Would reformat <PATH>"
    kind = "unsorted-imports" if tool == "isort" else "would-reformat"
    return _Hit(index, tool, kind, template.replace("<PATH>", path), path, number, path_template=template)


def _formatter(lines, index, text, yapf_diff):
    if text.startswith("would reformat "):
        return _format_hit(index, "black", text[len("would reformat ") :])
    if text.startswith("Would reformat: "):
        return _format_hit(index, "ruff format", text[len("Would reformat: ") :])
    if text.startswith("ERROR: ") and text.endswith(" Imports are incorrectly sorted and/or formatted."):
        return _format_hit(index, "isort", text[7:].removesuffix(" Imports are incorrectly sorted and/or formatted."))
    if index + 1 < len(lines):
        right = lines[index + 1]
        if text == "unformatted: File would be reformatted":
            arrow = _ARROW.match(right.strip())
            if arrow:
                return _format_hit(index, "ruff format", arrow[1], int(arrow[2]))
        if lines[index].startswith("--- ") and right.startswith("+++ "):
            if yapf_diff or (text.endswith("\t(original)") and right.endswith("\t(reformatted)")):
                return _format_hit(index, "yapf", right[4:].rsplit("\t", 1)[0])


def _pyright_hit(lines, index, diagnostic):
    parts = [diagnostic[4]]
    indent = len(lines[index]) - len(lines[index].lstrip())
    pos = index + 1
    code = _RIGHT_CODE.search(parts[-1])
    while not code and pos < len(lines):
        line = lines[pos]
        prefix = _RIGHT_INDENT.match(line)
        if (
            not prefix
            or prefix.end() <= indent
            or not line[prefix.end() :].strip()
            or re.search(r"\d\s+- (?:error|warning|information):", line)
        ):
            break
        parts.append(line[prefix.end() :].rstrip())
        pos += 1
        code = _RIGHT_CODE.search(parts[-1])
    if code:
        parts[-1] = parts[-1][: code.start()].rstrip()
    return _Hit(
        index,
        "pyright",
        code[1] if code else None,
        "\n".join(parts).rstrip(),
        diagnostic[1],
        int(diagnostic[2]),
    ), pos


def _scan(lines: list[str]):
    linter = "ruff/flake8"
    subject = None
    frame = None
    hook = unit = None
    in_pytest = previous_e = False
    in_unittest = had_unit = False
    use_pytype = yapf_diff = ruff_frame = False
    precommit = False
    pos = 0
    while pos < len(lines):
        index = pos
        pos += 1
        raw = lines[index]
        text = raw.strip().removeprefix("error: ")
        is_e = text == "E" or text.startswith(("E  ", "E\t"))
        first_e, previous_e = is_e and not previous_e, is_e
        if not text:
            continue
        if raw.startswith("@@"):
            header = HUNK_HEADER.match(raw)
            if header:
                pos = after_hunk(lines, index, header)
            continue
        if ruff_frame:
            if re.match(r"^(?:\d+\s*)?[|+-](?:\s|$)", text):
                continue
            ruff_frame = False
        failed_hook = FAILED_HOOK.fullmatch(text) if "..." in text and text[-6:].lower() == "failed" else None
        if hook and (
            failed_hook
            or (text.endswith(("Passed", "Skipped")) and _HOOK_END.search(text))
            or text.startswith(
                ("Process completed with exit code ", "Run pre-commit run ", "All changes made by hooks:")
            )
        ):
            yield hook
            hook = None
        if failed_hook:
            hook = _hook_hit(lines, index, failed_hook[1].rstrip(), precommit)
            continue
        if text.startswith(("Run ", "command:", "- hook id:")):
            if unit:
                yield unit
            if not text.startswith("- hook id:"):
                precommit = bool(re.search(r"\bpre-commit\s+run\b", text))
            tool = _LINTER.search(text)
            linter = tool[1].lower() if tool else "ruff/flake8"
            use_pytype = bool(_PYTYPE.search(text))
            in_pytest = bool(_PYTEST_COMMAND.search(text)) and " install " not in text
            in_unittest = bool(re.search(r"\s-m\s+unittest\b", text))
            yapf_diff = bool(re.search(r"\byapf\b", text) and "--diff" in text)
            had_unit = False
            unit = None
            subject = frame = None
        if text.startswith("=") and ("test session starts" in text or "short test summary info" in text):
            in_pytest = True
        elif text.startswith("==") and re.search(r"\bin [\d.]+s", text):
            in_pytest = False
        if text.startswith("--") and " Captured " in text:
            in_pytest = True
        unit_header = _UNIT.match(text)
        if unit_header:
            if unit:
                yield unit
            unit = _Hit(
                index,
                "unittest",
                "Failed" if text.startswith("FAIL:") else "Error",
                unit_header[1],
                subject=unit_header[1],
            )
            had_unit = True
            in_unittest = True
            subject = frame = None
            continue
        if _UNIT_SUMMARY.fullmatch(text):
            if unit:
                yield unit
            elif not had_unit:
                yield _Hit(index, "unittest", "Failed", text)
            unit = None
            had_unit = False
            in_unittest = False
            continue
        if text == "OK" or text.startswith("OK ("):
            in_unittest = False
        if "Traceback" in text:
            trace = TRACE_HEADER.fullmatch(text)
            if trace:
                if not unit and (in_pytest or subject or in_unittest):
                    # Pytest prints source examples and captured stderr. Its E lines,
                    # unindented failure details and test summaries carry the diagnostic.
                    continue
                trace_tool = "unittest" if unit else "python"
                hit = _trace_hit(lines, index, trace, trace_tool, unit.subject if unit else subject)
                if hit:
                    if unit:
                        hit.context = lines[unit.index] + "\n" + hit.context
                        unit = None
                    yield hit
                    pos = hit.index + 1
                continue
        if text.startswith(("would reformat ", "Would reformat: ", "unformatted:", "ERROR: ", "--- ")):
            formatted = _formatter(lines, index, text, yapf_diff)
            if formatted:
                yield formatted
                if formatted.tool == "ruff format" and formatted.line is not None:
                    ruff_frame = True
                    pos += 1
                continue
        if raw.startswith(("--- ", "+++ ")):
            continue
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
        elif is_e:
            parsed = _pytest_exception(text[1:].strip(), custom_allowed=first_e)
            if parsed:
                location = frame or (subject if subject and subject.endswith(".py") else None, None)
                for following in lines[index + 1 : index + 5]:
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
            right = _PYRIGHT.match(text) if " - error:" in text else None
            if right:
                hit, pos = _pyright_hit(lines, index, right)
                yield hit
                continue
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
                tool = "pytype" if use_pytype or (code and code[1] in _PYTYPE_CODES) else "mypy"
                yield _Hit(
                    index,
                    tool,
                    code[1] if code else None,
                    msg[: code.start()] if code else msg,
                    mypy[1],
                    int(mypy[2]),
                )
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
    if unit:
        yield unit
    if hook:
        yield hook


def _same_pytest_failure(summary: _Hit, detail: _Hit) -> bool:
    node = summary.subject
    subject = detail.subject
    if subject and node and subject in (node, node.split("::")[-1], ".".join(node.split("::")[1:])):
        return summary.kind in (detail.kind, "Failed", "CollectionError")
    if subject and node and "::" in node and "::" in subject:
        return False
    return (
        summary.kind == detail.kind
        and summary.message == detail.message
        and (not detail.file or detail.file == summary.file)
    )


class PythonAdapter(LanguageAdapter):
    env_spec = staticmethod(env_spec)
    related_tests = staticmethod(related_tests)

    @staticmethod
    def is_dependency_file(path):
        name = Path(path).name.lower()
        return (
            name.startswith(("requirements", "constraints"))
            and name.endswith((".txt", ".in"))
            or name.startswith("pipfile")
            or name
            in {
                "pyproject.toml",
                "setup.py",
                "setup.cfg",
                "poetry.lock",
                "uv.lock",
                "pdm.lock",
                "environment.yml",
                "environment.yaml",
            }
        )

    def run_tests(self, selection, *, report_passes=False):
        if not selection:
            return None
        report = "-rfEp" if report_passes else "-rfE"
        return shlex.join(["python", "-m", "pytest", "-q", "--tb=short", "--color=no", report, "--", *selection])

    def parse_test_results(self, exit_code, output, *, report_passes=False):
        lines = output.rstrip().splitlines()
        failed = []
        errors = self.extract_errors(output, failed_nodeids=failed)
        result = dict(
            passed=exit_code in (0, 5),
            failed=failed,
            errors=errors,
            summary=lines[-1] if lines else f"pytest exited with code {exit_code}",
        )
        if report_passes:
            result["passed_ids"] = [s.removeprefix("PASSED ") for s in lines if s.startswith("PASSED ")]
        return result

    is_test_file = staticmethod(python_policy.is_test_file)
    is_collected_test_file = staticmethod(python_policy.is_collected_test_file)
    test_ids = staticmethod(python_policy.test_ids)
    test_definitions = staticmethod(python_policy.test_definitions)
    skip_sites = staticmethod(python_policy.skip_sites)
    config_findings = staticmethod(python_policy.config_findings)
    suppression_lines = staticmethod(python_policy.suppression_lines)

    def is_policy_source(self, path, source):
        return path.endswith((".py", ".pyi")) or (source.startswith("#!") and "python" in source.split("\n", 1)[0])

    def skip_lines(self, source):
        return [line for _, line in _skip_matches(source, self.cheat_patterns())]

    def detect(self, repo: Path) -> bool:
        return (repo / "pyproject.toml").is_file() or any(p.is_file() for p in repo.glob("requirements*.txt"))

    def signature_rules(self):
        return _RULES

    def cheat_patterns(self):
        return _SKIPS

    def extract_errors(self, log: str, *, failed_nodeids: list[str] | None = None) -> list[dict]:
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
                candidates = chain(
                    by_subject.get(hit.subject, ()),
                    by_subject.get(".".join(node[1:]), ()),
                    by_subject.get(node[-1], ()),
                    by_message.get((hit.kind, hit.message), ()),
                )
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
            signature, variables = failure_signature(
                hit.tool, hit.kind or "error", hit.path_template or hit.message, self.signature_rules()
            )
            if hit.path_template:
                variables = [hit.file]
            result.append(
                dict(
                    tool=hit.tool,
                    error_type=hit.kind,
                    file=hit.file,
                    line=hit.line,
                    message=hit.message,
                    context=hit.context or "\n".join(lines[max(0, hit.index - 2) : hit.index + 3]),
                    signature=signature,
                    variables=variables,
                )
            )
        if failed_nodeids is not None:
            failed_nodeids.extend(summaries)
        return result
