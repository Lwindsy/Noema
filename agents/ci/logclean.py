"""Deterministic cleanup of a single GitHub Actions job log."""

import re


_ANSI = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[ -/]*[0-~])")
_TIMESTAMP = re.compile(r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?Z ?")
_MARKER = re.compile(r"^(\s*)##\[([\w-]+)(?: ([^]\n]*))?\]")
_PROGRESS = re.compile(
    r"^\s*(?:\d{1,3}%\|.*\||[━╺╸─█▓░▏▎▍▌▋▊▉|#=][━╺╸─█▓░▏▎▍▌▋▊▉|#=> -]+\s*[\d.]+\s*(?:/|[kMGT]?i?B\b)|"
    r"(?:Receiving objects|Resolving deltas|Counting objects):\s*\d+%|Received \d+ of \d+ \(|"
    r"\d+[KM]\s+\.{5,}.*\d+%|Downloading\s+\S+.*\s\d+%\s*(?:$|\|))"
)


def runner_line(line: str) -> str:
    """Remove transport decoration while retaining the raw GitHub Actions markers."""
    if "\x1b" in line:
        line = _ANSI.sub("", line)
    return _TIMESTAMP.sub("", line.rstrip("\r").removeprefix("\ufeff").removeprefix("ï»¿"), count=1)


def clean_log(raw: str) -> str:
    """Keep group titles and commands as plain text, and prefix annotations with their severity.

    Empty group markers and progress rows disappear. An overwritten line keeps its last
    display state. Other lines retain their indentation, order and final LF when present.
    """
    raw = raw.replace("\r\n", "\n")
    if "\x1b" in raw:
        raw = _ANSI.sub("", raw)
    result = []
    lines = raw.split("\n")
    for index, line in enumerate(lines):
        overwritten = "\r" in line
        if overwritten:
            line = line.rstrip("\r").rsplit("\r", 1)[-1]
        line = line.removeprefix("\ufeff").removeprefix("ï»¿")
        line = _TIMESTAMP.sub("", line, count=1)
        marker = _MARKER.match(line) if "##[" in line else None
        if marker:
            indent, kind, fields = marker.groups()
            kind = kind.lower()
            content = line[marker.end() :]
            if not content and not fields and kind in {"group", "endgroup"}:
                continue
            prefix = "" if kind in {"group", "endgroup", "command", "section"} else kind + ": "
            line = indent + prefix + " ".join(part for part in (fields, content) if part)
        elif not overwritten and _PROGRESS.match(line):
            continue
        result.append(line)
        if index + 1 < len(lines):
            result.append("\n")
    return "".join(result)
