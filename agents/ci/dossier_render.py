"""Render offline evidence in priority order under an estimated token budget."""

import json
import re


DEFAULT_MAX_TOKENS = 8000
_NON_ASCII = re.compile(r"[^\x00-\x7f]+")


def estimate_tokens(text: str) -> int:
    """Charge a quarter token per ASCII character and one per other character, rounded up."""
    non_ascii = sum(m.end() - m.start() for m in _NON_ASCII.finditer(text))
    return (len(text) + 3 * non_ascii + 3) // 4


def _display(value) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _blocks(data):
    failing = data["failing"]
    yield None, "", "\n".join([
        "Failure", f"Job: {_display(failing['job'])}", f"Step: {_display(failing['step'])}",
        f"Command: {_display(failing['command'])}", f"Exit code: {_display(failing['exit_code'])}",
        f"Located by: {failing['located_by']}", f"Task: {data['task_id']}",
    ])
    errors = data["errors"]
    if errors:
        first = errors[0]
        details = [f"{key}: {_display(first[key])}" for key in
                   ("tool", "error_type", "file", "line", "signature", "variables", "count", "jobs", "context")]
        yield 0, "\n\nPrimary error\n", _display(first["message"]) + "\n" + "\n".join(details)
    for number, error in enumerate(errors[1:], 1):
        yield number, f"\n\nError {number + 1}\n", _display(error["message"])
    for title, key in (("Environment", "env"), ("Affected matrix", "matrix_affected"), ("Changes", "changes")):
        if data[key]:
            yield None, f"\n\n{title}\n", _display(data[key])
    if data["log_tail"]:
        yield None, "\n\nLog tail\n", data["log_tail"]
    for number, error in enumerate(errors[1:], 2):
        if error["context"]:
            yield None, f"\n\nContext for error {number}\n", error["context"]


def render_with_stats(data: dict, max_tokens: int | None, estimate=estimate_tokens) -> tuple[str, int, dict]:
    """Count omissions against error messages visible in the rendered text; JSON retains the evidence."""
    if max_tokens is not None and max_tokens < 0:
        raise ValueError("max_tokens must be non-negative")
    parts = []
    shown = 0
    truncated = False
    for error_index, heading, body in _blocks(data):
        block = heading + body
        if max_tokens is not None:
            prefix = "".join(parts)
            if estimate(prefix + block) > max_tokens:
                low, high = 0, len(block)
                while low < high:
                    mid = (low + high + 1) // 2
                    if estimate(prefix + block[:mid]) <= max_tokens:
                        low = mid
                    else:
                        high = mid - 1
                parts.append(block[:low])
                shown += int(error_index is not None and low > len(heading))
                truncated = True
                break
        parts.append(block)
        shown += int(error_index is not None)
    text = "".join(parts)
    return text, estimate(text), {"errors": len(data["errors"]) - shown, "truncated": truncated}


def render_dossier(data: dict, max_tokens: int | None = None, *, estimate=estimate_tokens) -> str:
    """Render with the build-time budget unless an explicit limit is supplied."""
    limit = data.get("token_estimate", DEFAULT_MAX_TOKENS) if max_tokens is None else max_tokens
    return render_with_stats(data, limit, estimate)[0]
