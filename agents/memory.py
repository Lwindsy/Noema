# Partition long-term memory by a working-directory hash, separately from per-session folding in session_memory.py.
# Storage: Markdown entries -> MEMORY.md index. Recall: candidate summaries -> side_query filtering -> content injection.
# The agent deduplicates injected paths and enforces the session budget; prefetch results can be consumed once when ready.

"""File-based memory system.

Design:
1. Each project has its own memory directory, keyed by the working-directory hash.
2. Each memory is a Markdown file with YAML frontmatter metadata.
3. MEMORY.md is an automatically generated index exposed in the system prompt.
4. Scan memory headers, then use a side query to select relevant entries.
5. Inject recalled memory as <system-reminder> blocks into the current conversation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .frontmatter import format_frontmatter, parse_frontmatter

# A side query is an async function taking system and user prompts and returning model text.
# Use Any here to avoid introducing complex Awaitable constraints at runtime.
SideQueryFn = Callable[[str, str], Any]  # actually Awaitable[str]


VALID_TYPES = {"user", "feedback", "project", "reference"}
MAX_INDEX_LINES = 200  # Maximum MEMORY.md lines injected into the system prompt.
MAX_INDEX_BYTES = 25000  # Maximum MEMORY.md bytes injected into the system prompt.
MIN_CJK_PREFETCH_CHARS = 4
_CJK_PREFETCH_CHAR = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")


class MemoryEntry:
    """Complete memory entry for /memory listing and CRUD operations."""

    __slots__ = ("name", "description", "type", "filename", "content")

    # Store parsed metadata and content; filename remains relative for later deletion and index references.
    def __init__(self, name: str, description: str, type: str, filename: str, content: str):
        self.name = name
        self.description = description
        self.type = type
        self.filename = filename
        self.content = content


def _project_hash() -> str:
    """Hash the working directory consistently to isolate memory by project."""
    return hashlib.sha256(str(Path.cwd()).encode()).hexdigest()[:16]


def get_memory_dir() -> Path:
    """Return the project's memory directory, creating it if needed."""
    d = Path.home() / ".noema" / "projects" / _project_hash() / "memory"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _get_index_path() -> Path:
    """MEMORY.md indexes memory files in the current project."""
    return get_memory_dir() / "MEMORY.md"


def _slugify(text: str) -> str:
    """Convert a memory name to a short filename-friendly slug."""
    s = re.sub(r"[^a-z0-9]+", "_", text.lower())
    s = s.strip("_")
    return s[:40]


def list_memories() -> list[MemoryEntry]:
    """Read all project memory files, sorted by modification time descending."""
    d = get_memory_dir()
    entries: list[MemoryEntry] = []
    for f in sorted(d.glob("*.md")):
        # MEMORY.md is an index, not an actual memory entry.
        if f.name == "MEMORY.md":
            continue
        try:
            result = parse_frontmatter(f.read_text(encoding="utf-8"))
            meta = result.meta
            # Files without name/type are not valid memory entries.
            if not meta.get("name") or not meta.get("type"):
                continue
            # Fall back to project for invalid types so malformed entries do not break listing.
            t = meta["type"] if meta["type"] in VALID_TYPES else "project"
            entries.append(
                MemoryEntry(
                    name=meta["name"],
                    description=meta.get("description", ""),
                    type=t,
                    filename=f.name,
                    content=result.body,
                )
            )
        except Exception:
            pass
    # Sort recently modified memories first for /memory display.
    entries.sort(key=lambda e: (d / e.filename).stat().st_mtime, reverse=True)
    return entries


def save_memory(name: str, description: str, type: str, content: str) -> str:
    """Save a memory entry and refresh the MEMORY.md index."""
    d = get_memory_dir()
    filename = f"{type}_{_slugify(name)}.md"
    text = format_frontmatter({"name": name, "description": description, "type": type}, content)
    (d / filename).write_text(text, encoding="utf-8")
    _update_memory_index()
    return filename


def delete_memory(filename: str) -> bool:
    """Delete memory by filename and refresh the index on success."""
    filepath = get_memory_dir() / filename
    if not filepath.exists():
        return False
    filepath.unlink()
    _update_memory_index()
    return True


def _update_memory_index() -> None:
    """Regenerate MEMORY.md from the current memory files."""
    memories = list_memories()
    lines = ["# Memory Index", ""]
    for m in memories:
        lines.append(f"- **[{m.name}]({m.filename})** ({m.type}) — {m.description}")
    _get_index_path().write_text("\n".join(lines), encoding="utf-8")


def load_memory_index() -> str:
    """Read MEMORY.md with length limits before system-prompt injection."""
    index_path = _get_index_path()
    if not index_path.exists():
        return ""
    content = index_path.read_text(encoding="utf-8")
    lines = content.split("\n")
    if len(lines) > MAX_INDEX_LINES:
        content = "\n".join(lines[:MAX_INDEX_LINES]) + "\n\n[... truncated, too many memory entries ...]"
    if len(content.encode()) > MAX_INDEX_BYTES:
        # The threshold is measured in bytes, but slicing uses characters; this is approximate, not strict UTF-8 truncation.
        content = content[:MAX_INDEX_BYTES] + "\n\n[... truncated, index too large ...]"
    return content


# ─── Memory Header (lightweight scan) ──────────────────────


class MemoryHeader:
    """Lightweight memory summary containing only metadata needed for recall filtering."""

    __slots__ = ("filename", "file_path", "mtime_ms", "description", "type")

    # Store lightweight candidate metadata; mtime_ms uses milliseconds rather than stat's seconds.
    def __init__(self, filename: str, file_path: str, mtime_ms: float, description: str | None, type: str | None):
        self.filename = filename
        self.file_path = file_path
        self.mtime_ms = mtime_ms
        self.description = description
        self.type = type


MAX_MEMORY_FILES = 200  # Maximum number of memory files considered for recall.
MAX_MEMORY_BYTES_PER_FILE = 4096  # Maximum bytes injected from one memory entry.
MAX_SESSION_MEMORY_BYTES = 60 * 1024  # Maximum total memory injected in one session.


def scan_memory_headers() -> list[MemoryHeader]:
    """Read a memory file and parse only its first 30 lines into a low-cost recall summary."""
    d = get_memory_dir()
    headers: list[MemoryHeader] = []
    for f in d.glob("*.md"):
        if f.name == "MEMORY.md":
            continue
        try:
            stat = f.stat()
            # The implementation reads the whole file but parses only the first 30 lines, reducing model input rather than disk reads.
            raw = f.read_text(encoding="utf-8")
            # Parse only the first 30 lines, which generally cover frontmatter.
            first30 = "\n".join(raw.split("\n")[:30])
            result = parse_frontmatter(first30)
            meta = result.meta
            t = meta.get("type")
            headers.append(
                MemoryHeader(
                    filename=f.name,
                    file_path=str(f),
                    mtime_ms=stat.st_mtime * 1000,
                    description=meta.get("description"),
                    type=t if t in VALID_TYPES else None,
                )
            )
        except Exception:
            pass
    headers.sort(key=lambda h: h.mtime_ms, reverse=True)
    return headers[:MAX_MEMORY_FILES]


def format_memory_manifest(headers: list[MemoryHeader]) -> str:
    """Format memory summaries into a manifest for the side query."""
    lines = []
    for h in headers:
        tag = f"[{h.type}] " if h.type else ""
        ts = datetime.fromtimestamp(h.mtime_ms / 1000, tz=timezone.utc).isoformat()
        if h.description:
            lines.append(f"- {tag}{h.filename} ({ts}): {h.description}")
        else:
            lines.append(f"- {tag}{h.filename} ({ts})")
    return "\n".join(lines)


# ─── Memory Age / Freshness ────────────────────────────────


def memory_age(mtime_ms: float) -> str:
    """Convert modification time into a readable relative age."""
    days = max(0, int((time.time() * 1000 - mtime_ms) / 86_400_000))
    if days == 0:
        return "today"
    if days == 1:
        return "yesterday"
    return f"{days} days ago"


def memory_freshness_warning(mtime_ms: float) -> str:
    """Warn that old memory may be stale and the current code should be checked first."""
    days = max(0, int((time.time() * 1000 - mtime_ms) / 86_400_000))
    if days <= 1:
        return ""
    return (
        f"This memory is {days} days old. Memories are point-in-time observations, "
        "not live state — claims about code behavior may be outdated. "
        "Verify against current code before asserting as fact."
    )


SELECT_MEMORIES_PROMPT = """You are selecting memories that will be useful to an AI coding assistant as it processes a user's query. You will be given the user's query and a list of available memory files with their filenames and descriptions.

Return a JSON object with a "selected_memories" array of filenames for the memories that will clearly be useful (up to 5). Only include memories that you are certain will be helpful based on their name and description.
- If you are unsure if a memory will be useful, do not include it.
- If no memories would clearly be useful, return an empty array."""


class RelevantMemory:
    """Complete recalled memory ready for conversation injection."""

    __slots__ = ("path", "content", "mtime_ms", "header")

    # Store content, source path, and freshness data for agent deduplication and accounting.
    def __init__(self, path: str, content: str, mtime_ms: float, header: str):
        self.path = path
        self.content = content
        self.mtime_ms = mtime_ms
        self.header = header

    @property
    def size(self) -> int:
        """Memory content size in bytes for the agent's session injection budget."""
        return len(self.content.encode())


async def select_relevant_memories(
    query: str,
    side_query: SideQueryFn,
    already_surfaced: set[str],
) -> list[RelevantMemory]:
    """Select memories most relevant to the current query.

    1. Read memory files and extract headers, sending only summaries to the selector.
    2. Exclude memory already injected during this session.
    3. Ask the side query to select at most five filenames.
    4. Read the selected content, truncating oversized files.
    5. Return RelevantMemory entries to the injection layer."""

    # Scan all memory-file headers.
    headers = scan_memory_headers()

    if not headers:
        return []

    # Exclude memory already surfaced.
    candidates = [h for h in headers if h.file_path not in already_surfaced]
    if not candidates:
        return []

    # The manifest is a candidate-summary list for the side query.
    manifest = format_memory_manifest(candidates)

    # Ask side_query to select relevant memory using filenames and descriptions.
    try:
        text = await side_query(
            SELECT_MEMORIES_PROMPT,
            f"Query: {query}\n\nAvailable memories:\n{manifest}",
        )

        # The side query may include explanations, so extract only its JSON object.
        match = re.search(r"\{[\s\S]*\}", text)
        if not match:
            return []

        # Parse JSON to obtain the selected memory filenames.
        parsed = json.loads(match.group(0))
        selected_filenames = set(parsed.get("selected_memories", []))
        # Filter candidates by filename and take at most five.
        selected = [h for h in candidates if h.filename in selected_filenames][:5]

        result: list[RelevantMemory] = []
        for h in selected:
            # Read each selected memory file.
            content = Path(h.file_path).read_text(encoding="utf-8")
            # Truncate large files so one memory does not consume too much context.
            if len(content.encode()) > MAX_MEMORY_BYTES_PER_FILE:
                # This also truncates by characters, so encoded Chinese may exceed the byte constant; callers account for the total budget.
                content = content[:MAX_MEMORY_BYTES_PER_FILE] + "\n\n[... truncated, memory file too large ...]"

            # Generate a header from modification time, adding a freshness warning for older memory.
            freshness = memory_freshness_warning(h.mtime_ms)
            header_text = (
                f"{freshness}\n\nMemory: {h.file_path}:"
                if freshness
                else f"Memory (saved {memory_age(h.mtime_ms)}): {h.file_path}:"
            )
            # Return RelevantMemory entries, later formatted as <system-reminder> blocks.
            result.append(
                RelevantMemory(
                    path=h.file_path,
                    content=content,
                    mtime_ms=h.mtime_ms,
                    header=header_text,
                )
            )
        return result
    except Exception as e:
        # Recall failures must not affect the main conversation; silence cancellation errors.
        if "cancel" in str(e).lower():
            return []
        print(f"[memory] semantic recall failed: {e}")
        return []


class MemoryPrefetch:
    """Wrap an asynchronous memory recall task for polling by the agent loop."""

    # Create an unconsumed prefetch handle whose ready state comes directly from the underlying Task.
    def __init__(self, task: asyncio.Task):
        self.task = task
        # consumed records whether the result has been injected, preventing repeated use of the same task result.
        self.consumed = False

    @property
    def settled(self) -> bool:
        """Whether the task has completed."""
        return self.task.done()


def start_memory_prefetch(
    query: str,
    side_query: SideQueryFn,
    already_surfaced: set[str],
    session_memory_bytes: int,
) -> MemoryPrefetch | None:
    """Start memory recall asynchronously before the main model responds.

    Return a MemoryPrefetch handle rather than memory content. The agent loop checks completion later and injects the retrieved memory into the current message."""

    # Skip short commands while allowing longer CJK queries without spaces.
    stripped_query = query.strip()
    if (
        not re.search(r"\s", stripped_query)
        and len(_CJK_PREFETCH_CHAR.findall(stripped_query)) < MIN_CJK_PREFETCH_CHARS
    ):
        return None

    # Memory usage in the current session must stay within budget.
    if session_memory_bytes >= MAX_SESSION_MEMORY_BYTES:
        return None

    # The memory directory must contain actual memory files.
    d = get_memory_dir()
    has_memories = any(f.suffix == ".md" and f.name != "MEMORY.md" for f in d.iterdir())
    if not has_memories:
        return None

    # When eligible, start an asynchronous recall task alongside the main model request.
    # Return a handle rather than awaiting it; the model proceeds while later iterations inject memory once ready.
    task = asyncio.create_task(select_relevant_memories(query, side_query, already_surfaced))
    return MemoryPrefetch(task)


def format_memories_for_injection(memories: list[RelevantMemory]) -> str:
    """Wrap recalled memory in system-reminder blocks for user-message injection."""
    parts = []
    for m in memories:
        parts.append(f"<system-reminder>\n{m.header}\n\n{m.content}\n</system-reminder>")
    return "\n\n".join(parts)


def build_memory_prompt_section() -> str:
    """Build the Memory System section of the system prompt.

    Describe memory locations, supported types, saving with write_file, content that should not be saved, and entries currently listed in MEMORY.md."""
    index = load_memory_index()
    memory_dir = str(get_memory_dir())

    return f"""# Memory System

You have a persistent, file-based memory system at `{memory_dir}`.

## Memory Types
- **user**: User's role, preferences, knowledge level
- **feedback**: Corrections and guidance from the user (include Why + How to apply)
- **project**: Ongoing work, goals, deadlines, decisions
- **reference**: Pointers to external resources (URLs, tools, dashboards)

## How to Save Memories
Use the write_file tool to create a memory file with YAML frontmatter:

```markdown
---
name: memory name
description: one-line description
type: user|feedback|project|reference
---
Memory content here.
```

Save to: `{memory_dir}/`
Filename format: `{{type}}_{{slugified_name}}.md`

The MEMORY.md index is auto-updated when you write to the memory directory — do NOT update it manually.

## What NOT to Save
- Code patterns or architecture (read the code instead)
- Git history (use git log)
- Anything already in CLAUDE.md
- Ephemeral task details

## When to Recall
When the user asks you to remember or recall, or when prior context seems relevant.
{chr(10) + "## Current Memory Index" + chr(10) + index if index else chr(10) + "(No memories saved yet.)"}"""
