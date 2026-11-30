"""Build offline CI failure dossiers from the failed jobs, logs and commit."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

from .adapters import get_adapter
from .dossier_render import DEFAULT_MAX_TOKENS, estimate_tokens, primary_error, render_dossier, render_with_stats
from .logclean import clean_log, runner_line
from .redact import redact_pem_blocks, redact_text
from .signature import failure_signature
from .task import Task
from .workspace import _git


__all__ = ["build_dossier", "render_dossier"]

FALLBACK_LINES = 40
LOG_TAIL_LINES = 20
CONTEXT_RADIUS = 2
MAX_GENERIC_ERRORS = 8
MAX_CHANGED_FILES = 100
_RUN = "##[group]Run "
_EXIT = re.compile(r"^##\[error\]Process completed with exit code (-?\d+)\b", re.I)
_SETUP = re.compile(r"actions/setup-([\w-]+)@\S+", re.I)
_KEYWORD = re.compile(r"\b(?:(?i:errors?|fail(?:ed|ure|ures)?|exceptions?|traceback|fatal|would (?:be reformatted|reformat)|"
                      r"incorrectly sorted)|[A-Z]\w*(?:Error|Exception))\b")
_BENIGN = re.compile(r"\b(?:0|no)\s+(?:errors?|failures?|failed|exceptions?)\b|--[\w-]+|"
                     r"\bcontinue[-_]on[-_]error\s*:\s*(?:true|false)|\berrors\s*=\s*['\"]ignore['\"]", re.I)
_STATUS = re.compile(r"(?:error:\s*)?Process completed with exit code -?\d+\.?", re.I)
_HUNK = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
_HOOK = re.compile(r"^(.+?)\.{3,}\s*Failed$", re.I)
_TRACE = re.compile(r"^(?:error:\s*)?(?:(?P<notebook>[\w.]+)\s+)?Traceback \(most recent call last\):?$", re.I)
_EXCEPTION_LINE = re.compile(r"^((?:[A-Za-z_]\w*\.)*[A-Z]\w*)(?::.*)?$")


def _group(lines, start):
    for index in range(start + 1, len(lines)):
        text = runner_line(lines[index])
        if text.startswith("##["):
            break
        yield text


def _command(lines, start):
    title = runner_line(lines[start])[len(_RUN):]
    command = [title]
    for index, line in enumerate(_group(lines, start)):
        if re.match(r"\s*(?:shell|env|with):", line):
            break
        if index == 0 and line.strip() == title.strip():
            continue
        command.append(line)
    return "\n".join(command).rstrip("\n")


def _setup_version(lines, start, name):
    in_with = False
    for line in _group(lines, start):
        if line.strip() == "with:":
            in_with = True
        elif in_with:
            if line and not line[0].isspace():
                break
            key, sep, value = line.strip().partition(":")
            if sep and key == name + "-version" and value.strip():
                return value.strip()
    return None


def _locate(raw):
    lines = raw.split("\n")
    run = first_error = exit_marker = None
    env = {}
    for index, line in enumerate(lines):
        if "##[" not in line:
            continue
        text = runner_line(line)
        if text.startswith(_RUN):
            run = index
            setup = _SETUP.fullmatch(text[len(_RUN):].strip())
            if setup:
                name = setup[1].lower()
                version = _setup_version(lines, index, name)
                if version:
                    env[name] = version
        elif text.startswith("##[error]"):
            if first_error is None:
                first_error = run, index, None
            code = _EXIT.match(text)
            if code:
                exit_marker = run, index, int(code[1])
                break
    start, end, code = exit_marker or first_error or (None, len(lines) - 1, None)
    command = None
    if start is None:
        method = "tail"
        start = max(0, end - FALLBACK_LINES + 1)
    else:
        method = "exit-code" if exit_marker else "error-marker"
        command = _command(lines, start)
    return clean_log("\n".join(lines[start:end + 1])), command, code, method, env


def _trace_terminal(lines, start, notebook_type):
    indent = len(lines[start]) - len(lines[start].lstrip())
    for pos in range(start + 1, len(lines)):
        body = lines[pos]
        text = body.strip()
        if _TRACE.fullmatch(text) or _STATUS.fullmatch(text) or _HUNK.match(body):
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


def _generic_candidates(lines):
    old = new = index = 0
    while index < len(lines):
        pos = index
        line = lines[pos]
        index += 1
        hunk = _HUNK.match(line) if line.startswith("@@") else None
        if hunk:
            old, new = (int(size or 1) for size in hunk.groups())
            continue
        if old or new:
            if line.startswith("\\ No newline"):
                continue
            if line.startswith(("+", "-", " ")):
                old = max(0, old - int(line[0] != "+"))
                new = max(0, new - int(line[0] != "-"))
                continue
            old = new = 0
        message = line.strip()
        if line.startswith(("--- ", "+++ ", "@@ ")) or _STATUS.fullmatch(message):
            continue
        trace = _TRACE.fullmatch(message)
        if trace:
            terminal = _trace_terminal(lines, pos, trace["notebook"])
            if terminal:
                end, kind = terminal
                yield max(pos, end - 6), end + 1, lines[end].strip().removeprefix("error: "), kind, False
                index = end + 1
                indent = len(lines[end]) - len(lines[end].lstrip())
                while index < len(lines) and lines[index].strip() and len(lines[index]) - len(lines[index].lstrip()) > indent:
                    index += 1
            continue
        start = max(0, pos - CONTEXT_RADIUS)
        end = min(len(lines), pos + CONTEXT_RADIUS + 1)
        hook = _HOOK.fullmatch(message) if "..." in message else None
        if hook:
            yield start, end, hook[1].rstrip() + " failed", None, False
        elif message.lower().startswith("error:") or _KEYWORD.search(_BENIGN.sub("", line)):
            yield start, end, message, None, True


def _generic_errors(log):
    lines = log.split("\n")
    windows = []
    for start, end, message, kind, mergeable in _generic_candidates(lines):
        if mergeable and windows and windows[-1][-1] and start <= windows[-1][1]:
            windows[-1][1] = max(end, windows[-1][1])
        elif len(windows) < MAX_GENERIC_ERRORS:
            windows.append([start, end, message, kind, mergeable])
        else:
            break
    errors = []
    for start, end, message, kind, mergeable in windows:
        if not mergeable and kind is None:
            sig, variables = "generic::error::" + message, []
        else:
            sig, variables = failure_signature("generic", kind or "error", message)
        errors.append(dict(tool="generic", error_type=kind, file=None, line=None, message=message,
                           context="\n".join(lines[start:end]), signature=sig, variables=variables))
    return errors


@dataclass
class JobEvidence:
    failing: dict
    errors: list
    tail: str
    env: dict
    redactions: dict


def analyze_jobs(task: Task, segments: list[tuple[str | None, str]]):
    """Yield evidence for matched failed jobs in metadata order, or all segments on a miss."""
    grouped = defaultdict(list)
    for name, raw in segments:
        grouped[name].append(raw)
    selected = [(job["job_name"], job["steps"][0] if job["steps"] else None, raw)
                for job in task.failed_jobs for raw in grouped.pop(job["job_name"], ())]
    if not selected:
        selected = [(name, None, raw) for name, raw in segments]
    adapter = get_adapter(task.language)
    for name, step, raw in selected:
        # Mask multiline credentials before a step or context window can split them.
        safe, pem_count = redact_pem_blocks(raw)
        clean, command, code, method, env = _locate(safe)
        clean, counts = redact_text(clean)
        if pem_count:
            counts["pem"] = counts.get("pem", 0) + pem_count
        errors = adapter.extract_errors(clean) if adapter else []
        yield JobEvidence(dict(job=name, step=step, command=command, exit_code=code, located_by=method),
                          errors or _generic_errors(clean), "\n".join(clean.split("\n")[-LOG_TAIL_LINES:]),
                          env, counts)


def _changes(workspace: Path | None, sha: str):
    if workspace is None:
        return None
    if not (workspace / ".git").is_dir():
        raise ValueError("Expected a Git workspace directory")
    history = _git(workspace, "rev-list", "--parents", "-n", "1", sha, "--", offline=True).stdout.split()
    if len(history) < 2:
        return None
    diff = ("diff", "--no-ext-diff", "--no-textconv")
    pair = (history[1], sha, "--")
    stat = _git(workspace, *diff, "--stat", *pair, offline=True).stdout.rstrip().splitlines()
    names = _git(workspace, *diff, "--name-only", "-z", *pair, offline=True).stdout.split("\0")
    return {"parent_diffstat": stat[-1].strip() if stat else "", "changed_files": [n for n in names if n][:MAX_CHANGED_FILES]}


def primary_signature(errors):
    first = primary_error(errors)
    return (first["signature"], first["variables"]) if first else (None, [])


def _sanitize(value, counts):
    if isinstance(value, str):
        safe, hits = redact_text(value)
        counts.update(hits)
        return safe
    if isinstance(value, list):
        return [_sanitize(item, counts) for item in value]
    if isinstance(value, dict):
        return {_sanitize(k, counts): _sanitize(v, counts) for k, v in value.items()}
    return value


def assemble_dossier(task: Task, jobs: list[JobEvidence], workspace: Path | None = None, *,
                     max_tokens=DEFAULT_MAX_TOKENS, estimate=estimate_tokens):
    """Merge first-seen evidence and return the dossier plus substitution counts by kind."""
    counts = Counter()
    merged = {}
    matrix = []
    for job in jobs:
        counts.update(job.redactions)
        name = job.failing["job"]
        if name:
            suffix = re.search(r"\(([^()]*)\)\s*$", name)
            label = suffix[1] if suffix else name
            if label not in matrix:
                matrix.append(label)
        for error in job.errors:
            entry = merged.setdefault(error["signature"], dict(error, count=0, jobs=[]))
            entry["count"] += 1
            if name not in entry["jobs"]:
                entry["jobs"].append(name)
    errors = list(merged.values())
    first = jobs[0] if jobs else JobEvidence(
        dict(job=task.job_name, step=task.step_name, command=None, exit_code=None, located_by="tail"), [], "", {}, {})
    data = _sanitize(dict(task_id=task.id, failing=first.failing, matrix_affected=matrix, errors=errors,
                          log_tail=first.tail, changes=_changes(workspace, task.failed_sha), env=first.env), counts)
    data["signature"], data["variables"] = primary_signature(data["errors"])
    data["redactions"] = sum(counts.values())
    _, data["token_estimate"], data["omitted"] = render_with_stats(data, max_tokens, estimate)
    return data, counts


def build_dossier(task: Task, segments: list[tuple[str | None, str]], workspace: Path | None = None, *,
                  max_tokens: int = DEFAULT_MAX_TOKENS, estimate=estimate_tokens) -> dict:
    """Return all structured evidence and the omission metadata for its bounded rendering."""
    return assemble_dossier(task, list(analyze_jobs(task, segments)), workspace,
                            max_tokens=max_tokens, estimate=estimate)[0]
