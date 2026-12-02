#!/usr/bin/env python3
# The tool layer contains schemas, handlers, permission decisions, and centralized dispatch.
# The agent calls check_permission before execution; execute_tool enforces runtime constraints such as prior file reads.
# Path fallback repairs nonexistent absolute paths, not sandbox boundaries; dangerous-command detection is only regex-based.
# get_active_tool_definitions is defined again below; the later definition is used at runtime.

from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
from pathlib import Path

from tqdm.utils import IS_WIN

from agents.memory import get_memory_dir

ToolDef = dict  # Anthropic tool schema dict
# Permission modes.
PermissionMode = str  # "default" | "plan" | "acceptEdits" | "bypassPermissions" | "dontAsk"

READ_TOOLS = {"read_file", "list_files", "grep_search", "compact_context"}
EDIT_TOOLS = {"write_file", "edit_file", "skill_evolve", "skill_create"}


# Concurrency-safe tools can run in parallel: read-only, without side effects.
CONCURRENCY_SAFE_TOOLS = {"read_file", "list_files", "grep_search"}


# Tool definitions.
tool_definitions: list[ToolDef] = [
    {
        "name": "read_file",
        "description": "Read the contents of a file. Returns the file content with line numbers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to read"},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write content to a file. Creates the file if it doesn't exist, overwrites if it does.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to write"},
                "content": {"type": "string", "description": "The content to write to the file"},
            },
            "required": ["file_path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": "Edit a file by replacing an exact string match with new content. The old_string must match exactly (including whitespace and indentation).",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to edit"},
                "old_string": {"type": "string", "description": "The exact string to find and replace"},
                "new_string": {"type": "string", "description": "The string to replace it with"},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
    },
    {
        "name": "list_files",
        "description": "List files matching a glob pattern. Returns matching file paths.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": 'Glob pattern to match files (e.g., "**/*.ts", "src/**/*")',
                },
                "path": {
                    "type": "string",
                    "description": "Base directory to search from. Defaults to current directory.",
                },
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "grep_search",
        "description": "Search for a pattern in files. Returns matching lines with file paths and line numbers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "The regex pattern to search for"},
                "path": {
                    "type": "string",
                    "description": "Directory or file to search in. Defaults to current directory.",
                },
                "include": {"type": "string", "description": 'File glob pattern to include (e.g., "*.ts", "*.py")'},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "run_shell",
        "description": "Execute a shell command and return its output. Use this for running tests, installing packages, git operations, etc.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The shell command to execute"},
                "timeout": {"type": "number", "description": "Timeout in milliseconds (default: 30000)"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "skill",
        "description": "Invoke a registered skill by name. Skills are prompt templates loaded from .noema/skills/. Returns the skill's resolved prompt to follow.",
        "input_schema": {
            "type": "object",
            "properties": {
                "skill_name": {"type": "string", "description": "The name of the skill to invoke"},
                "args": {"type": "string", "description": "Optional arguments to pass to the skill"},
            },
            "required": ["skill_name"],
        },
    },
    {
        "name": "compact_context",
        "description": "Compact the current conversation context into structured session memory when the context is long, tool results are noisy, or a strategy reset is useful. This preserves task progress, current next steps, and tool-use experience, then continues from the folded memory.",
        "input_schema": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Brief reason for compacting now, such as long context, many tool calls, repeated failures, or strategy change.",
                },
            },
        },
    },
    {
        "name": "skill_evolve",
        "description": "Persist an explicit reusable user correction or workflow preference into an existing skill. Creates a version snapshot before editing the skill.",
        "input_schema": {
            "type": "object",
            "properties": {
                "skill_name": {"type": "string", "description": "The registered skill name to evolve"},
                "lesson": {"type": "string", "description": "Durable reusable rule to add to the skill"},
                "rationale": {"type": "string", "description": "Why this lesson should affect future similar tasks"},
                "target": {
                    "type": "string",
                    "enum": ["active", "project", "user"],
                    "description": "Which skill file to update. Defaults to active.",
                },
            },
            "required": ["skill_name", "lesson"],
        },
    },
    {
        "name": "skill_create",
        "description": "Create a new reusable skill from explicit durable workflow guidance when no suitable existing skill exists.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Concise reusable skill name"},
                "description": {
                    "type": "string",
                    "description": "One-sentence description of what the skill does and when to use it",
                },
                "instructions": {
                    "type": "string",
                    "description": "Reusable SKILL.md body. Focus on durable method, constraints, and workflow, not one-off task content.",
                },
                "when_to_use": {"type": "string", "description": "Trigger condition for auto-invocation"},
                "target": {
                    "type": "string",
                    "enum": ["project", "user"],
                    "description": "Where to create the skill. Defaults to project.",
                },
                "context": {
                    "type": "string",
                    "enum": ["inline", "fork"],
                    "description": "Skill execution mode. Defaults to inline.",
                },
                "user_invocable": {
                    "type": "boolean",
                    "description": "Whether users can invoke it manually with /<skill>. Defaults to false.",
                },
                "allowed_tools": {
                    "type": "string",
                    "description": "Optional comma-separated allowed tools for fork mode",
                },
                "evidence": {
                    "type": "string",
                    "description": "Short user-provided evidence showing why this is reusable",
                },
            },
            "required": ["name", "description", "instructions"],
        },
    },
    {
        "name": "enter_plan_mode",
        "description": "Enter plan mode to switch to a read-only planning phase. In plan mode, you can only read files and write to the plan file.",
        "input_schema": {"type": "object", "properties": {}},
        "deferred": True,
    },
    {
        "name": "exit_plan_mode",
        "description": "Exit plan mode after you have finished writing your plan to the plan file.",
        "input_schema": {"type": "object", "properties": {}},
        "deferred": True,
    },
    {
        "name": "agent",
        "description": "Launch a sub-agent to handle a task autonomously. Sub-agents have isolated context and return their result. Types: 'explore' (read-only), 'plan' (read-only, structured planning), 'general' (full tools).",
        "input_schema": {
            "type": "object",
            "properties": {
                "description": {
                    "type": "string",
                    "description": "Short (3-5 word) description of the sub-agent's task",
                },
                "prompt": {"type": "string", "description": "Detailed task instructions for the sub-agent"},
                "type": {
                    "type": "string",
                    "enum": ["explore", "plan", "general"],
                    "description": "Agent type. Default: general",
                },
            },
            "required": ["description", "prompt"],
        },
    },
    # ─── Tool search (deferred tool loader) ─────────────────────
    {
        "name": "tool_search",
        "description": "Search for available tools by name or keyword. Returns full schema definitions for matching deferred tools so you can use them.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Tool name or search keywords"},
            },
            "required": ["query"],
        },
    },
]


# ---------------------- Tool invocation ----------------------------


# Retain existing paths; for invalid absolute paths, try mapping suffixes into the project to tolerate model path errors.
def _resolve_tool_path(raw_path: str, *, must_exist: bool = True) -> Path:
    path = Path(raw_path)
    if path.exists() or not path.is_absolute():
        return path

    parts = path.parts
    cwd = Path.cwd()
    # Remove invalid path prefixes one segment at a time and try project paths; this is fallback mapping, not access validation.
    for i in range(1, len(parts)):
        candidate = cwd.joinpath(*parts[i:])
        if must_exist and candidate.exists():
            return candidate
        if not must_exist and candidate.parent.exists():
            return candidate

    return path


# Read a file and add line numbers.
# Read files with one-based line numbers so the model can locate later edits.
def _read_file(inp: dict) -> str:
    try:
        path = _resolve_tool_path(inp["file_path"])
        content = path.read_text(encoding="utf-8", errors="replace")
        lines = content.split("\n")
        numbered = "\n".join(f"{i + 1:4d} | {line}" for i, line in enumerate(lines))
        return numbered
    except Exception as e:
        return f"Error reading file: {e}"


# Create parent directories, write complete content, and try refreshing the index when saving a memory entry.
def _write_file(inp: dict) -> str:
    try:
        path = _resolve_tool_path(inp["file_path"], must_exist=False)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(inp["content"], encoding="utf-8")
        _auto_update_memory_index(str(path))
        lines = inp["content"].split("\n")
        line_count = len(lines)
        preview = "\n".join(f"{i + 1:4d} | {l}" for i, l in enumerate(lines[:30]))
        trunc = f"\n  ... ({line_count} lines total)" if line_count > 30 else ""
        return f"Successfully wrote to {inp['file_path']} ({line_count} lines)\n\n{preview}{trunc}"
    except Exception as e:
        return f"Error writing file: {e}"


# Rebuild indexes only for ordinary Markdown entries in the memory directory; index failures do not invalidate file writes.
def _auto_update_memory_index(file_path: str) -> None:
    try:
        mem_dir = str(get_memory_dir())
        if file_path.startswith(mem_dir) and file_path.endswith(".md") and not file_path.endswith("MEMORY.md"):
            mem_path = Path(mem_dir)
            lines = ["# Memory Index", ""]
            for f in sorted(mem_path.glob("*.md")):
                if f.name == "MEMORY.md":
                    continue
                try:
                    raw = f.read_text(encoding="utf-8")
                    name_match = re.search(r"^name:\s*(.+)$", raw, re.MULTILINE)
                    type_match = re.search(r"^type:\s*(.+)$", raw, re.MULTILINE)
                    desc_match = re.search(r"^description:\s*(.+)$", raw, re.MULTILINE)
                    if name_match and type_match:
                        n = name_match.group(1).strip()
                        t = type_match.group(1).strip()
                        d = desc_match.group(1).strip()
                        lines.append(f"- **[{n}]({f.name})** ({t}) — {d}")
                except Exception:
                    pass
            (mem_path / "MEMORY.md").write_text("\n".join(lines), encoding="utf-8")
    except Exception:
        pass


# ---------------------- Edit helpers: quote normalization and diffs ----------------------


# Normalize Unicode quote characters to standard ASCII quotes.
# Normalize common curly quotes without shifting positions, tolerating typographic quotes from model output.
def _normalize_quotes(s: str) -> str:
    s = re.sub("[\u2018\u2019\u2032]", "'", s)
    s = re.sub("[\u201c\u201d\u2033]", '"', s)
    return s


# Find the matching string.
# Try exact matching, then normalized quotes; return the original file slice rather than normalized content.
def _find_actual_string(file_content: str, search_string: str) -> str | None:
    if search_string in file_content:
        return search_string
    # These are one-to-one character replacements, so normalized positions still map to original content.
    norm_search = _normalize_quotes(search_string)
    norm_file = _normalize_quotes(file_content)
    idx = norm_file.find(norm_search)
    if idx != -1:
        return file_content[idx : idx + len(search_string)]
    return None


# Generate a simple text diff.
# Generate a compact terminal diff from the replacement position without applying a patch.
def _generate_diff(old_content: str, old_string: str, new_string: str) -> str:
    before_change = old_content.split(old_string)[0]
    line_num = before_change.count("\n") + 1
    old_lines = old_string.split("\n")
    new_lines = new_string.split("\n")

    parts = [f"@@ -{line_num},{len(old_lines)} +{line_num},{len(new_lines)} @@"]
    for l in old_lines:
        parts.append(f"- {l}")
    for l in new_lines:
        parts.append(f"+ {l}")
    return "\n".join(parts)


# Edit a file.
# Locate the old text, write one replacement, and return a diff or an error the model can use to retry.
def _edit_file(inp: dict) -> str:
    try:
        path = _resolve_tool_path(inp["file_path"])
        content = path.read_text(encoding="utf-8", errors="replace")

        actual = _find_actual_string(content, inp["old_string"])
        if not actual:
            return f"Error: old_string not found in {inp['file_path']}"

        occurrences = content.count(inp["old_string"])
        if occurrences > 1:
            return f"Error: old_string found {occurrences} times in {inp['file_path']}. Must be unique."

        new_content = content.replace(actual, inp["new_string"], 1)
        path.write_text(new_content, encoding="utf-8")

        diff = _generate_diff(content, actual, inp["new_string"])

        quote_note = " (matched via quote normalization)" if actual != inp["old_string"] else ""

        return f"Successfully edited {inp['file_path']}{quote_note}\n\n{diff}"
    except Exception as e:
        return f"Error editing file: {e}"


# List files by glob, skipping selected dependency/Git paths and bounding results to limit context size.
def _list_files(inp: dict) -> str:
    try:
        base = _resolve_tool_path(inp.get("path") or ".")
        pattern = inp["pattern"]
        files = []
        for p in base.glob(pattern):
            if p.is_file():
                rel = str(p.relative_to(base) if base != Path(".") else p)

                if "node_modules" in rel or ".git" in rel.split(os.sep):
                    continue
                files.append(rel)
                if len(files) >= 200:
                    break
        if not files:
            return "No files found matching the pattern."
        result = "\n".join(files[:200])

        if len(files) > 200:
            result += f"\n...and {len(files) - 200} more files are found ..."
        return result
    except Exception as e:
        return f"Error listing files: {e}"


# Prefer grep outside Windows; fall back to Python regex traversal if unavailable or unsuccessful.
def _grep_search(inp: dict) -> str:
    pattern = inp["pattern"]
    path = str(_resolve_tool_path(inp.get("path") or "."))
    include = inp.get("include")

    if not IS_WIN:
        try:
            args = ["grep", "--line-number", "--color=never", "-r"]
            if include:
                args.append(f"--include={include}")
            args.extend(["--", pattern, path])

            result = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=10)
            if result.returncode == 1:
                return "No matches found."
            if result.returncode == 0:
                lines = [l for l in result.stdout.split("\n") if l]
                output = "\n".join(lines[:100])
                if len(lines) > 100:
                    output += f"\n... and {len(lines) - 100} more matches"
                return output
        except Exception:
            pass

    return _grep_python(pattern, path, include)


# Run portable text search, skipping hidden entries and limiting matches to bound result size.
def _grep_python(pattern: str, directory: str, include: str | None) -> str:
    regex = re.compile(pattern)
    include_pattern = include
    matches: list[str] = []

    # Recursively scan accessible regular files, skipping unreadable directories or files.
    def walk(d: str) -> None:
        if len(matches) >= 200:
            return
        try:
            entries = os.listdir(d)
        except Exception:
            return
        for name in entries:
            if name.startswith(".") or name == "node_modules":
                continue
            full = os.path.join(d, name)
            if os.path.isdir(full):
                walk(full)
                continue
            if include_pattern and not fnmatch.fnmatch(name, include_pattern):
                continue
            try:
                text = Path(full).read_text(encoding="utf-8", errors="replace")
                for i, line in enumerate(text.split("\n")):
                    if regex.search(line):
                        matches.append(f"{full}:{i + 1}:{line}")
                        if len(matches) >= 200:
                            return
            except Exception:
                pass

    walk(directory)
    if not matches:
        return "No matches found."
    output = "\n".join(matches[:100])
    if len(matches) > 100:
        output += f"\n... and {len(matches) - 100} more matches"
    return output


# Truncate oversized tool results.

MAX_RESULT_CHARS = 50000


# Keep both ends of long results; this limit counts characters, while the agent persists complete oversized output.
def _truncate_result(result: str) -> str:
    if len(result) <= MAX_RESULT_CHARS:
        return result
    keep_each = (MAX_RESULT_CHARS - 60) // 2
    return result[:keep_each] + f"\n\n[... truncated {len(result) - keep_each * 2} chars ...]\n\n" + result[-keep_each:]


# ---------------------- Deferred tool activation ----------------------
_activated_tools: set[str] = set()


# Clear process-wide deferred-tool activation for new sessions or tests.
def reset_activated_tools() -> None:
    _activated_tools.clear()


# Expose only active tools and remove the internal deferred flag unsupported by the API.
def get_active_tool_definitions(all_tools: list[ToolDef] | None = None) -> list[ToolDef]:
    tools = all_tools if all_tools is not None else tool_definitions
    return [
        {k: v for k, v in t.items() if k != "deferred"}
        for t in tools
        if not t.get("deferred") or t["name"] in _activated_tools
    ]


# List inactive deferred tools for system prompts and tool-discovery entry points.
def get_deferred_tool_names(all_tools: list[ToolDef] | None = None) -> list[str]:
    tools = all_tools if all_tools is not None else tool_definitions
    return [t["name"] for t in tools if t.get("deferred") and t["name"] not in _activated_tools]


# Execute a shell command.
# Convert the tool's millisecond timeout to seconds and return captured stdout, stderr, and exit code as text.
def _run_shell(inp: dict) -> str:
    try:
        timeout_ms = inp.get("timeout", 30000)
        # The tool schema uses milliseconds; subprocess.run expects seconds.
        timeout_s = timeout_ms / 1000
        result = subprocess.run(
            inp["command"],
            shell=True,
            capture_output=True,
            text=True,
            # Decode with the platform encoding but never crash on undecodable output
            # (common on Windows when a tool prints UTF-8 into a GBK console).
            errors="replace",
            timeout=timeout_s,
        )
        output = result.stdout or ""
        if result.returncode != 0:
            stderr = f"\nStderr: {result.stderr}" if result.stderr else ""
            stdout = f"\nStdout: {result.stdout}" if result.stdout else ""
            return f"Command failed (exit code {result.returncode}){stdout}{stderr}"
        return output or "(no output)"
    except subprocess.TimeoutExpired:
        return f"Command timed out after {inp.get('timeout', 30000)}ms"
    except Exception as e:
        return f"Error: {e}"


# Dangerous-command detection patterns.

# Risk analysis lives in shell_safety: it tokenizes the command, unwraps nested shells
# and inspects inline interpreter code instead of regex-matching the raw string.
from .shell_safety import is_dangerous, split_simple_commands  # noqa: E402


# Permission rules.
# Parse tool(pattern) rules; a rule without arguments matches the entire tool.
def _parse_rule(rule: str) -> dict:
    m = re.match(r"^([a-z_]+)\((.+)\)$", rule)
    if m:
        return {"tool": m.group(1), "pattern": m.group(2)}
    return {"tool": rule, "pattern": None}


# Tolerate missing or corrupt JSON configuration; None means that source provides no usable rules.
def _load_settings(file_path: Path) -> dict | None:
    if not file_path.exists():
        return None
    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except Exception:
        return None


_cached_rules: dict | None = None


# Merge user-level and project-level allow
# and deny rules and cache them; apply precedence when deciding permissions.
def load_permission_rules() -> dict:
    global _cached_rules
    if _cached_rules is not None:
        return _cached_rules

    allow: list[dict] = []
    deny: list[dict] = []

    user_settings = _load_settings(Path.home() / ".noema" / "settings.json")
    project_settings = _load_settings(Path.cwd() / ".noema" / "settings.json")

    for settings in [user_settings, project_settings]:
        if not settings or "permissions" not in settings:
            continue
        perms = settings["permissions"]
        for r in perms.get("allow", []):
            allow.append(_parse_rule(r))
        for r in perms.get("deny", []):
            deny.append(_parse_rule(r))

    _cached_rules = {"allow": allow, "deny": deny}
    return _cached_rules


# Match the tool name, then match shell commands or file paths exactly or by a trailing-star prefix.
def _matches_rule(rule: dict, tool_name: str, inp: dict) -> bool:
    if rule["tool"] != tool_name:
        return False
    if rule["pattern"] is None:
        return True

    value = ""
    if tool_name == "run_shell":
        value = inp.get("command", "")
    elif "file_path" in inp:
        value = inp["file_path"]
    else:
        return True

    pattern = rule["pattern"]
    if pattern.endswith("*"):
        return value.startswith(pattern[:-1])
    return value == pattern


# Check all deny rules before allow rules so explicit denials take precedence.
def _check_permission_rules(tool_name: str, inp: dict) -> str | None:
    rules = load_permission_rules()
    # Compound shell commands are judged per simple command: any denied part denies the whole
    # command, and allow rules apply only if every part is allowed. Otherwise an allow rule
    # for `npm test*` would also auto-approve `npm test; rm -rf ~`. Commands that cannot be
    # split reliably (substitution, heredoc) are never auto-allowed.
    candidates = [inp]
    allow_possible = True
    if tool_name == "run_shell":
        parts = split_simple_commands(inp.get("command", ""))
        if parts is None:
            allow_possible = False
        elif parts:
            candidates = [inp] + [{**inp, "command": part} for part in parts]
    for rule in rules["deny"]:
        if any(_matches_rule(rule, tool_name, c) for c in candidates):
            return "deny"
    if not allow_possible or not rules["allow"]:
        return None
    checked = candidates[1:] if len(candidates) > 1 else candidates
    if all(any(_matches_rule(rule, tool_name, c) for rule in rules["allow"]) for c in checked):
        return "allow"
    return None


# Return an allow, deny, or
# deny
# confirm decision without executing tools or asking the user here.
# Current order: bypass, explicit rules, read-only tools, mode restrictions, then operation-specific confirmation.
def check_permission(
    tool_name: str,
    inp: dict,
    mode: str = "default",
    plan_file_path: str | None = None,
) -> dict:
    """Returns {"action": "allow"|"deny"|"confirm", "message": ...}"""
    # This is the highest-priority branch and returns before explicit user/project allow
    # or deny rules.
    if mode == "bypassPermissions":
        return {"action": "allow"}

    rule_result = _check_permission_rules(tool_name, inp)
    if rule_result == "deny":
        return {"action": "deny", "message": f"Denied by permission rule for {tool_name}"}
    if rule_result == "allow":
        return {"action": "allow"}

    if tool_name in READ_TOOLS:
        return {"action": "allow"}

    # Plan mode permits writing its designated file; earlier explicit rules override these default mode constraints.
    if mode == "plan":
        if tool_name in EDIT_TOOLS:
            file_path = inp.get("file_path") or inp.get("path")
            if plan_file_path and file_path == plan_file_path:
                return {"action": "allow"}
            return {"action": "deny", "message": f"Blocked in plan mode: {tool_name}"}
        if tool_name == "run_shell":
            return {"action": "deny", "message": "Shell commands blocked in plan mode"}

    if tool_name in ("enter_plan_mode", "exit_plan_mode"):
        return {"action": "allow"}

    if mode == "acceptEdits" and tool_name in EDIT_TOOLS:
        return {"action": "allow"}

    needs_confirm = False
    confirm_message = ""

    if tool_name == "run_shell" and is_dangerous(inp.get("command", "")):
        needs_confirm = True
        confirm_message = inp.get("command", "")
    elif tool_name == "write_file" and not _resolve_tool_path(inp.get("file_path", ""), must_exist=False).exists():
        needs_confirm = True
        confirm_message = f"write new file: {inp.get('file_path', '')}"
    elif tool_name == "edit_file" and not _resolve_tool_path(inp.get("file_path", "")).exists():
        needs_confirm = True
        confirm_message = f"edit non-existent file: {inp.get('file_path', '')}"
    elif tool_name == "skill_evolve":
        needs_confirm = True
        confirm_message = f"evolve skill: {inp.get('skill_name', '')}"
    elif tool_name == "skill_create":
        needs_confirm = True
        confirm_message = f"create skill: {inp.get('name', '')}"

    # dontAsk denies operations that would require confirmation; it does not automatically approve them.
    if needs_confirm:
        if mode == "dontAsk":
            return {"action": "deny", "message": f"Auto-denied (dontAsk mode): {confirm_message}"}
        return {"action": "confirm", "message": confirm_message}

    return {"action": "allow"}


# ---------------------- Execute tool calls ----------------------
# The agent and skill tools are handled in agent.py to avoid circular dependencies.


# Dispatch built-in tools and track read timestamps; reject overwrites when a file changed externally after being read.
# The agent layer handles agent, skill, MCP, and context tools to avoid making the tool layer depend on the whole runtime.
async def execute_tool(name: str, inp: dict, read_file_state: dict[str, float] | None = None) -> str:
    if name == "read_file":
        result = _read_file(inp)
        if read_file_state is not None and not result.startswith("Error"):
            abs_path = str(_resolve_tool_path(inp["file_path"]).resolve())
            try:
                read_file_state[abs_path] = os.path.getmtime(abs_path)
            except OSError:
                pass
        return _truncate_result(result)

    # Compare the read version with current mtime to reduce the chance of overwriting fresh external changes.
    if name in ("write_file", "edit_file") and read_file_state is not None:
        abs_path = str(_resolve_tool_path(inp["file_path"], must_exist=(name == "edit_file")).resolve())
        if os.path.exists(abs_path):
            if abs_path not in read_file_state:
                verb = "writing" if name == "write_file" else "editing"
                return f"Error: You must read this file before {verb}. Use read_file first to see its current contents."
            if os.path.getmtime(abs_path) != read_file_state[abs_path]:
                verb = "writing" if name == "write_file" else "editing"
                return f"Warning: {inp['file_path']} was modified externally since your last read. Please read_file again before {verb}."

    # Search for and activate deferred tools.
    # Deferred tools expose their complete schema in later model requests only after a search activates them.
    if name == "tool_search":
        query = (inp.get("query") or "").lower()
        deferred = [t for t in tool_definitions if t.get("deferred")]
        matches = [t for t in deferred if query in t["name"].lower() or query in (t.get("description") or "").lower()]
        if not matches:
            return "No matching deferred tools found."

        for m in matches:
            _activated_tools.add(m["name"])

        return json.dumps(
            [
                {"name": t["name"], "description": t.get("description", ""), "input_schema": t["input_schema"]}
                for t in matches
            ],
            indent=2,
        )
    if name == "skill_evolve":
        from .skills import evolve_skill

        result = evolve_skill(
            skill_name=inp.get("skill_name", ""),
            lesson=inp.get("lesson", ""),
            rationale=inp.get("rationale", ""),
            target=inp.get("target", "active"),
        )
        return _truncate_result(json.dumps(result, ensure_ascii=False, indent=2))

    if name == "skill_create":
        from .skills import create_skill

        result = create_skill(
            name=inp.get("name", ""),
            description=inp.get("description", ""),
            instructions=inp.get("instructions", ""),
            when_to_use=inp.get("when_to_use", "") or inp.get("when-to-use", ""),
            target=inp.get("target", "project"),
            context=inp.get("context", "inline"),
            user_invocable=bool(inp.get("user_invocable", False)),
            allowed_tools=inp.get("allowed_tools"),
            evidence=inp.get("evidence", ""),
        )
        return _truncate_result(json.dumps(result, ensure_ascii=False, indent=2))

    handlers: dict = {
        "write_file": _write_file,
        "edit_file": _edit_file,
        "list_files": _list_files,
        "grep_search": _grep_search,
        "run_shell": _run_shell,
    }
    handler = handlers.get(name)

    if not handler:
        return f"Unknown tool: {name}"

    result = _truncate_result(handler(inp))

    # Update the timestamp.
    if name in ("write_file", "edit_file") and read_file_state is not None and not result.startswith("Error"):
        abs_path = str(_resolve_tool_path(inp["file_path"], must_exist=False).resolve())
        try:
            read_file_state[abs_path] = os.path.getmtime(abs_path)
        except OSError:
            pass

    return result


# Clear merged permission-rule caches so the next check rereads settings.
def reset_permission_cache() -> None:
    global _cached_rules
    _cached_rules = None
