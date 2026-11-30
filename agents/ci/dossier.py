"""Build offline CI failure dossiers from the failed jobs, logs and commit."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import re

from .adapters import get_adapter
from .dossier_render import DEFAULT_MAX_TOKENS, estimate_tokens, render_dossier, render_with_stats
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
_KEYWORD = re.compile(r"\b(?:errors?|fail(?:ed|ure|ures)?|exceptions?|traceback|fatal|would reformat|"
                      r"incorrectly sorted|\w+(?:Error|Exception))\b", re.I)
_BENIGN = re.compile(r"\b(?:0|no)\s+(?:errors?|failures?|failed|exceptions?)\b|--[\w-]+|"
                     r"\bcontinue-on-error\s*:\s*(?:true|false)|\berrors\s*=\s*['\"]ignore['\"]", re.I)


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


def _generic_errors(log):
    lines = log.split("\n")
    windows = []
    for index, line in enumerate(lines):
        if not (line.lstrip().lower().startswith("error:") or _KEYWORD.search(_BENIGN.sub("", line))):
            continue
        start = max(0, index - CONTEXT_RADIUS)
        end = min(len(lines), index + CONTEXT_RADIUS + 1)
        if windows and start <= windows[-1][1]:
            windows[-1][1] = end
        elif len(windows) < MAX_GENERIC_ERRORS:
            windows.append([start, end, index])
        else:
            break
    errors = []
    for start, end, index in windows:
        message = lines[index].strip()
        sig, variables = failure_signature("generic", "error", message)
        errors.append(dict(tool="generic", error_type=None, file=None, line=None, message=message,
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
    args = ("--no-lazy-fetch",)
    history = _git(workspace, *args, "rev-list", "--parents", "-n", "1", sha, "--").stdout.split()
    if len(history) < 2:
        return None
    diff = (*args, "diff", "--no-ext-diff", "--no-textconv")
    pair = (history[1], sha, "--")
    stat = _git(workspace, *diff, "--stat", *pair).stdout.rstrip().splitlines()
    names = _git(workspace, *diff, "--name-only", "-z", *pair).stdout.split("\0")
    return {"parent_diffstat": stat[-1].strip() if stat else "", "changed_files": [n for n in names if n][:MAX_CHANGED_FILES]}


def primary_signature(errors):
    return (errors[0]["signature"], errors[0]["variables"]) if errors else (None, [])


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
