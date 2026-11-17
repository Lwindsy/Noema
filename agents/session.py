# Sessions persist along two paths: complete recoverable sessions in the user directory and fold audits in the project.
# Overwrite full sessions by id; retain both a JSONL fold timeline and a latest snapshot.
# This layer handles file formats and paths; the agent decides save timing and runtime state.


#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

from typing import Any
import json

SESSION_DIR = Path.home() / ".noema" / "sessions"



# Create the user-level full-session directory only when needed.
def _ensure_dir() -> None:
    SESSION_DIR.mkdir(parents=True, exist_ok=True)


# Locate and create the project's fold-record directory so task state can be tracked with the project.
def get_project_session_dir() -> Path:
    d = Path.cwd() / ".noema" / "sessions"
    d.mkdir(parents=True, exist_ok=True)
    return d


# Save complete state by session id; default=str tolerates values that are not directly serializable.
def save_session(session_id: str, data: dict[str, Any]) -> None:
    _ensure_dir()
    (SESSION_DIR / f"{session_id}.json").write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


# Append each fold state to historical JSONL and overwrite latest JSON for both auditing and quick access.
def save_folded_session_memory(session_id: str, record: dict[str, Any]) -> None:
    d = get_project_session_dir()
    line = json.dumps(record, ensure_ascii=False, default=str)
    # JSONL is cumulative audit history; latest JSON holds current state. Write them separately for their distinct purposes.
    with (d / f"{session_id}.folded-memory.jsonl").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    (d / f"{session_id}.folded-memory.latest.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )


# Read a full snapshot by id; return None for missing or corrupt files so callers can report restore failures.
def load_session(session_id: str) -> dict[str, Any] | None:
    path = SESSION_DIR / f"{session_id}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


# Scan full-session files but return only metadata, avoiding loading all message content into session-list results.
def list_sessions() -> list[dict[str, Any]]:
    _ensure_dir()
    results = []
    for f in SESSION_DIR.glob("*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            if "metadata" in data:
                results.append(data["metadata"])
        except Exception:
            pass
    return results


# Select the latest session by metadata.startTime descending; return None for an empty directory.
def get_latest_session_id() -> str | None:
    sessions = list_sessions()
    if not sessions:
        return None
    # Sort by session start time rather than the file's last write time.
    sessions.sort(key=lambda s: s.get("startTime", ""), reverse=True)
    return sessions[0].get("id")
