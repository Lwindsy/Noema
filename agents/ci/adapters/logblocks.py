"""Shared boundaries for traceback, hook and unified diff sections in cleaned job logs."""

import re


EXIT_STATUS = re.compile(r"(?:error:\s*)?Process completed with exit code -?\d+\.?", re.I)
HUNK_HEADER = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
FAILED_HOOK = re.compile(r"^(.+?)\.{3,}\s*Failed$", re.I)
TRACE_HEADER = re.compile(
    r"^(?:error:\s*)?(?:(?P<notebook>[\w.]+)\s+)?Traceback \(most recent call last\):?$", re.I
)
_EXCEPTION_LINE = re.compile(r"^((?:[A-Za-z_]\w*\.)*[A-Z]\w*)(?::.*)?$")


def trace_terminal(lines, start, notebook_type):
    indent = len(lines[start]) - len(lines[start].lstrip())
    for pos in range(start + 1, len(lines)):
        body = lines[pos]
        text = body.strip()
        if TRACE_HEADER.fullmatch(text) or EXIT_STATUS.fullmatch(text) or HUNK_HEADER.match(body):
            break
        if not text or len(body) - len(body.lstrip()) > indent:
            continue
        exception = _EXCEPTION_LINE.fullmatch(text.removeprefix("error: "))
        if exception and (not notebook_type or exception[1] == notebook_type):
            return pos, exception[1]
        # Notebook tracebacks also contain unindented frame headings and source.
        if not notebook_type:
            break
    return None


def after_hunk(lines, start, header):
    """Skip only the body rows accounted for by a unified diff's old and new ranges."""
    old, new = (int(size or 1) for size in header.groups())
    index = start + 1
    while index < len(lines) and (old or new):
        line = lines[index]
        if line.startswith(("+", "-", " ")):
            old = max(0, old - int(line[0] != "+"))
            new = max(0, new - int(line[0] != "-"))
        elif not line.startswith("\\ No newline"):
            break
        index += 1
    return index
