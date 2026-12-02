"""Workspace-scoped tools for a CI repair, independent of the model dispatcher."""

from contextlib import contextmanager
import codecs
from copy import deepcopy
from dataclasses import dataclass, fields
import errno
from fnmatch import fnmatchcase
from functools import lru_cache
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import stat
from threading import RLock
from time import monotonic
from uuid import uuid4

from agents.tools import ToolDef, _find_actual_string, _generate_diff


@dataclass(frozen=True)
class ToolLimits:
    max_read_lines: int = 200
    max_read_bytes: int = 32768
    max_list_entries: int = 200
    max_search_results: int = 100
    max_search_line_bytes: int = 512
    max_write_bytes: int = 262144
    default_timeout: int = 60
    max_timeout: int = 600
    max_output_bytes: int = 32768
    max_search_seconds: int = 5
    max_list_seconds: int = 5

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{field.name} must be a positive integer")


def _arg(kind, description, **options):
    return dict(type=kind, description=description, **options)


def _tool(name, description, properties, required):
    return dict(
        name=name,
        description=description,
        input_schema=dict(
            type="object", properties=properties, required=required, additionalProperties=False
        ),
    )


_FILE = _arg("string", "File path relative to the repair workspace.")
_DIR = _arg("string", "Workspace-relative directory to inspect. Defaults to the workspace root.")
_DEFS = [
    _tool(
        "read_file",
        "Read a window of UTF-8 file content before editing it. Only workspace files outside .git are accessible.",
        dict(
            file_path=_FILE,
            start_line=_arg("integer", "First line to return, starting at 1.", minimum=1),
            num_lines=_arg("integer", "Number of lines requested, capped by the read limits.", minimum=1),
        ),
        ["file_path"],
    ),
    _tool(
        "list_files",
        "List directory entries, or find files by a relative glob. Paths outside the workspace and Git metadata are excluded.",
        dict(path=_DIR, pattern=_arg("string", "Optional file glob relative to path, e.g. **/*.py.")),
        [],
    ),
    _tool(
        "search",
        "Search workspace text files for literal text within each line's byte limit. For regular expressions, use run_command with grep -rnE in the timeout-limited container.",
        dict(
            text=_arg("string", "Literal text to find, including any punctuation."),
            ignore_case=_arg("boolean", "Use case-insensitive matching. Defaults to false."),
            path=_DIR,
            include=_arg("string", "Optional filename glob such as *.py."),
        ),
        ["text"],
    ),
    _tool(
        "write_file",
        "Create a file or replace its entire content. Call record_hypothesis first and read an existing file before writing. Stale reads, oversized writes, workflow changes and Git metadata are refused.",
        dict(file_path=_FILE, content=_arg("string", "Complete UTF-8 content to write.")),
        ["file_path", "content"],
    ),
    _tool(
        "edit_file",
        "Replace a unique text match in an existing file after reading it. An active hypothesis from record_hypothesis is required. The same workspace, freshness, workflow and size restrictions as write_file apply.",
        dict(
            file_path=_FILE,
            old_string=_arg("string", "Exact existing text including indentation."),
            new_string=_arg("string", "Replacement text, which may be empty."),
        ),
        ["file_path", "old_string", "new_string"],
    ),
    _tool(
        "run_command",
        "Run a command through the reproduction container backend. Use it for reproduction and diagnostics. Timeout and returned output are bounded.",
        dict(
            cmd=_arg("string", "Command for the current container environment."),
            timeout=_arg(
                "number", "Positive timeout in seconds, capped at the configured maximum.", exclusiveMinimum=0
            ),
        ),
        ["cmd"],
    ),
    _tool(
        "run_tests",
        "Run the selected related tests through the provided test runner. The flow records the structured result. Only available when a runner is configured.",
        dict(selection=_arg("array", "Test selectors for the configured runner.", items={"type": "string"})),
        ["selection"],
    ),
    _tool(
        "query_skill",
        "Look up existing repair guidance for a failure. Only available when skill lookup is enabled.",
        dict(query=_arg("string", "Failure signature or search text to look up.")),
        ["query"],
    ),
    _tool(
        "record_hypothesis",
        "Record a hypothesis before modifying files. To replace the active hypothesis, supply the evidence that refutes it. Invalid or unbounded scopes are rejected.",
        dict(
            hypothesis=_arg("string", "The suspected root cause of the CI failure."),
            evidence=_arg("array", "Observations supporting that cause.", items={"type": "string"}),
            verification=_arg("string", "The observation that would confirm the hypothesis."),
            expected_scope=_arg(
                "array",
                "Specific repository files, directories or named globs expected to change.",
                items={"type": "string"},
            ),
            refuted_by=_arg(
                ["string", "null"],
                "Evidence disproving the active hypothesis, required only when replacing it.",
            ),
        ),
        ["hypothesis", "evidence", "verification", "expected_scope"],
    ),
    _tool(
        "finish",
        "End this repair. Submit requires an active hypothesis. The flow then checks the repair and rejects workflow edits, deleted tests and added skips. Give up when the evidence or remaining budget cannot support a repair. Further tool calls are refused.",
        dict(
            outcome=_arg("string", "Submit for checks or give up with a report.", enum=["submit", "give_up"]),
            summary=_arg(
                "string",
                "Summarize the result and evidence. Describe any required workflow change here for a human.",
            ),
        ),
        ["outcome", "summary"],
    ),
]


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _validate(args, schema, *, validate_values=True):
    if not isinstance(args, dict):
        raise ValueError("Tool input must be an object")
    for key in schema["required"]:
        if key not in args:
            raise ValueError(f"Missing required field {key}")
    if args.keys() - schema["properties"].keys():
        raise ValueError("Unexpected input field")
    if not validate_values:
        return
    for key, value in args.items():
        prop = schema["properties"][key]
        kind = prop["type"]
        if kind == "string" and not isinstance(value, str):
            raise ValueError(f"{key} must be a string")
        if kind == "boolean" and type(value) is not bool:
            raise ValueError(f"{key} must be a boolean")
        if kind == "integer" and (type(value) is not int or value < 1):
            raise ValueError(f"{key} must be a positive integer")
        if kind == "number" and (type(value) not in (int, float) or not math.isfinite(value) or value <= 0):
            raise ValueError(f"{key} must be a positive finite number")
        if kind == "array" and (not isinstance(value, list) or not all(isinstance(s, str) for s in value)):
            raise ValueError(f"{key} must be an array of strings")
        if "enum" in prop and value not in prop["enum"]:
            raise ValueError(f"{key} must be one of {', '.join(prop['enum'])}")


def _glob(parts, pattern):
    @lru_cache(None)
    def match(i, j):
        if j == len(pattern):
            return i == len(parts)
        if pattern[j] == "**":
            return match(i, j + 1) or (i < len(parts) and match(i + 1, j))
        return i < len(parts) and fnmatchcase(parts[i], pattern[j]) and match(i + 1, j + 1)

    return match(0, 0)


def _prefix(data, limit):
    return data[:limit].decode("utf-8", "ignore")


def _bounded_output(text, limit):
    raw = text.encode("utf-8")
    if len(raw) <= limit:
        return text
    half = limit // 2
    head = _prefix(raw, limit - half)
    tail = raw[len(raw) - half :].decode("utf-8", "ignore")
    omitted = len(raw) - len(head.encode()) - len(tail.encode())
    return f"{head}\n[... {omitted} bytes omitted ...]\n{tail}"


def _version(info):
    return (info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size)


class _ScanExpired(Exception):
    """The traversal reached its monotonic deadline."""


class RepairTools:
    def __init__(
        self,
        workspace,
        state,
        backend,
        env,
        *,
        test_runner=None,
        clean_output=None,
        skill_lookup=None,
        skills_injected=(),
        limits=None,
        clock=monotonic,
    ):
        self.workspace = Path(workspace).resolve(strict=True)
        if not self.workspace.is_dir():
            raise ValueError("Expected a workspace directory")
        self.state, self.backend, self.env = state, backend, env
        self.test_runner, self.skill_lookup = test_runner, skill_lookup
        self.skills_injected = frozenset(skills_injected or ())
        self.declared_skills = None
        self.clean_output = clean_output
        self.limits = limits if limits is not None else ToolLimits()
        self._clock = clock
        self.finished = None
        self.calls = []
        self.test_results = []
        self._reads = {}
        self._lock = RLock()
        self._schemas = {
            d["name"]: d
            for d in _DEFS
            if not (d["name"] == "run_tests" and test_runner is None)
            and not (d["name"] == "run_command" and backend is None)
            and not (d["name"] == "query_skill" and skill_lookup is None)
        }
        if self.skills_injected:
            finish = self._schemas["finish"] = deepcopy(self._schemas["finish"])
            finish["input_schema"]["properties"]["skills_used"] = _arg(
                "array", "List only the injected skills whose instructions you actually followed.",
                items={"type": "string"},
            )

    def definitions(self) -> list[ToolDef]:
        return deepcopy(list(self._schemas.values()))

    def reopen(self):
        """Resume tool use after a submitted repair receives gate feedback."""
        with self._lock:
            if not self.finished or self.finished["outcome"] != "submit":
                raise ValueError("Only a submitted repair can be reopened")
            self.finished = None

    def execute(self, name, input) -> str:
        with self._lock:
            return self._execute(name, input)

    def _execute(self, name, input):
        start = self._clock()
        ok, size = False, 0
        try:
            try:
                size = len(_json(input).encode())
            except (TypeError, ValueError, RecursionError):
                pass
            if not isinstance(name, str) or name not in self._schemas:
                raise ValueError("unknown tool")
            if self.finished is not None:
                raise ValueError("Repair already finished")
            _validate(input, self._schemas[name]["input_schema"], validate_values=name != "record_hypothesis")
            if name in ("write_file", "edit_file") and not self._has_active_hypothesis():
                raise ValueError(
                    "Call record_hypothesis to establish an active hypothesis before modifying files"
                )
            value = getattr(self, "_" + name)(**input)
            result = value if isinstance(value, str) else _json(value)
            ok = True
        except Exception as exc:
            result = f"Error: {self._error_detail(exc, name, input)}"
            if self.clean_output:
                result = self.clean_output(result)[:4000]
        self.calls.append(
            dict(
                name=name if isinstance(name, str) else "<invalid>",
                ok=ok,
                seconds=self._clock() - start,
                input_bytes=size,
                output_bytes=len(result.encode("utf-8", "replace")),
            )
        )
        return result

    def _error_detail(self, exc, name, args):
        if isinstance(exc, OSError):
            number = exc.errno
            reason = (
                os.strerror(number)
                if type(number) is int and number in errno.errorcode
                else "I/O operation failed"
            )
            path = args.get("file_path", args.get("path")) if isinstance(args, dict) else None
            if (
                isinstance(path, str)
                and path
                and not PureWindowsPath(path).anchor
                and not path.startswith("~")
            ):
                return f"{reason}: {path}"
            return reason

        message = str(exc)
        for root in (
            str(self.workspace).replace("\\", "\\\\"),
            str(self.workspace),
            self.workspace.as_posix(),
        ):
            message = message.replace(root, "<workspace>")
        # A provider's unstructured diagnostic can contain paths outside the checkout.
        # Only workspace-qualified path tokens are known to be safe to repeat.
        masked = re.sub(r"""<workspace>(?:[/\\][^\s'"<>]*)?""", "<workspace>", message)
        if name in ("run_command", "run_tests", "query_skill"):
            if "/" in masked or "\\" in masked:
                return "Tool failed with a path-specific diagnostic"
            return masked
        if re.search(r"[A-Za-z]:[\\/]|\\\\|(?<![\w./\\-])/", masked):
            return "Tool failed with a path-specific diagnostic"
        return message

    def _checked(self, candidate, *, write=False):
        resolved = candidate.resolve()
        for path in (candidate, resolved):
            if not path.is_relative_to(self.workspace):
                raise ValueError("Path leaves the workspace")
            parts = [s.casefold() for s in path.relative_to(self.workspace).parts]
            if ".git" in parts:
                raise ValueError("Git metadata is restricted")
            if write and parts[:2] == [".github", "workflows"]:
                raise ValueError(
                    "Describe required workflow changes in the finish summary for a human to apply"
                )
        return resolved

    def _parts(self, raw, *, pattern=False):
        win = PureWindowsPath(raw)
        if not raw or raw.startswith("~") or "\0" in raw or win.drive or win.root:
            raise ValueError("Expected a workspace-relative path")
        parts = raw.replace("\\", "/").split("/")
        if any(PureWindowsPath(part).drive for part in parts):
            raise ValueError("Drive-qualified components are not allowed")
        if (
            os.name == "nt"
            and not pattern
            and any(
                part not in ("", ".", "..")
                and (
                    part.endswith((" ", "."))
                    or ":" in part
                    or (
                        os.path.isreserved(part)
                        if hasattr(os.path, "isreserved")
                        else PureWindowsPath(part).is_reserved()
                    )
                )
                for part in parts
            )
        ):
            raise ValueError("Invalid Windows path component")
        return parts

    def _path(self, raw, *, write=False):
        return self._checked(self.workspace.joinpath(*self._parts(raw)), write=write)

    @contextmanager
    def _directory(self, path, *, create=False):
        """Pin resolved POSIX directories for enumeration, reads and writes."""
        parts = path.relative_to(self.workspace).parts
        if os.name != "posix":
            current = self.workspace
            for part in parts:
                current = current / part
                if self._checked(current) != current:
                    raise ValueError("Directory path changed")
                if create:
                    current.mkdir(exist_ok=True)
            if self._checked(path) != path:
                raise ValueError("Directory path changed")
            yield None
            return
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open(self.workspace, flags)
        try:
            for part in parts:
                if create:
                    try:
                        os.mkdir(part, dir_fd=fd)
                    except FileExistsError:
                        pass
                child = os.open(part, flags, dir_fd=fd)
                os.close(fd)
                fd = child
            yield fd
        finally:
            os.close(fd)

    @contextmanager
    def _parent(self, path, *, create=False):
        if path == self.workspace:
            raise ValueError("Expected a regular file")
        with self._directory(path.parent, create=create) as fd:
            yield fd, path.name if fd is not None else str(path)

    @contextmanager
    def _open(self, path):
        with self._parent(path) as (parent, name):
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Expected a regular file")
            flags = (
                os.O_RDONLY
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_NONBLOCK", 0)
                | getattr(os, "O_BINARY", 0)
            )
            with os.fdopen(os.open(name, flags, dir_fd=parent), "rb") as stream:
                if not os.path.samestat(info, os.fstat(stream.fileno())) or self._checked(path) != path:
                    raise ValueError("File path changed; read_file again")
                yield stream

    def _read_file(self, file_path, start_line=1, num_lines=None):
        path = self._path(file_path)
        limit = self.limits.max_read_bytes
        count = min(num_lines or self.limits.max_read_lines, self.limits.max_read_lines)
        data = bytearray()
        total = 0
        n = 1
        last_line = last_shown = start_line - 1
        with self._open(path) as stream:
            version = _version(os.fstat(stream.fileno()))
            for piece in iter(lambda: stream.readline(65536), b""):
                if n >= start_line:
                    total += len(piece)
                    last_line = n
                    if n < start_line + count and len(data) < limit:
                        data.extend(piece[: limit - len(data)])
                        last_shown = n
                if piece.endswith(b"\n"):
                    n += 1
            if version != _version(os.fstat(stream.fileno())):
                raise ValueError("File changed during read; read_file again")
        text = codecs.getincrementaldecoder("utf-8")().decode(data, final=len(data) == total)
        self._reads[path] = version
        omitted = total - len(text.encode())
        if omitted:
            text += f"\n[... {omitted} bytes omitted, {last_line - last_shown} additional complete lines ...]"
        return text

    def _check_time(self, deadline):
        if self._clock() >= deadline:
            raise _ScanExpired

    def _entries(self, base, recursive, deadline):
        if not base.is_dir():
            raise ValueError("Expected a directory")

        def walk(directory, display, ancestors):
            with self._directory(directory) as fd:
                names = []
                with os.scandir(fd if fd is not None else directory) as scan:
                    for child in scan:
                        self._check_time(deadline)
                        names.append(child.name)
                names.sort()
            for name in names:
                self._check_time(deadline)
                entry, relative_entry = directory / name, display / name
                try:
                    real = self._checked(entry)
                    mode = real.stat().st_mode
                except (OSError, ValueError, RuntimeError):
                    continue
                self._check_time(deadline)
                if stat.S_ISDIR(mode):
                    yield relative_entry, real, True
                    if recursive and real not in ancestors:
                        yield from walk(real, relative_entry, ancestors | {real})
                elif stat.S_ISREG(mode):
                    yield relative_entry, real, False

        self._check_time(deadline)
        yield from walk(base, base, {base})
        self._check_time(deadline)

    def _list_files(self, path=".", pattern=None):
        deadline = self._clock() + self.limits.max_list_seconds
        base = self._path(path)
        parts = None
        if pattern is not None:
            parts = tuple(p for p in self._parts(pattern, pattern=True) if p not in ("", "."))
            if ".." in parts:
                raise ValueError("Glob must stay below its base directory")
        entries = []
        try:
            for entry, _, directory in self._entries(base, parts is not None, deadline):
                if parts is not None and (directory or not _glob(entry.relative_to(base).parts, parts)):
                    continue
                if len(entries) == self.limits.max_list_entries:
                    return dict(entries=entries, truncated=True)
                entries.append(entry.relative_to(self.workspace).as_posix() + ("/" if directory else ""))
        except _ScanExpired:
            return dict(entries=entries, truncated=True, reason="time_limit")
        return dict(entries=entries, truncated=False)

    def _search_lines(self, stream, deadline):
        limit = self.limits.max_search_line_bytes
        line_number = 0
        while True:
            self._check_time(deadline)
            raw = stream.readline(limit + 2)  # Room for a full prefix followed by CRLF.
            if not raw:
                return
            line_number += 1
            content = raw.removesuffix(b"\n").removesuffix(b"\r")
            prefix = content[:limit]
            if b"\0" in prefix:
                return
            truncated = len(content) > limit
            line = codecs.getincrementaldecoder("utf-8")().decode(prefix, final=not truncated)
            yield line_number, line, truncated
            # Discard the remainder without matching it or allocating a whole line.
            while raw and not raw.endswith(b"\n"):
                self._check_time(deadline)
                raw = stream.readline(65536)

    def _search(self, text, path=".", include="*", ignore_case=False):
        deadline = self._clock() + self.limits.max_search_seconds
        base = self._path(path)
        needle = text.casefold() if ignore_case else text
        matches = []
        try:
            for entry, real, directory in self._entries(base, True, deadline):
                if directory or not fnmatchcase(entry.name, include):
                    continue
                try:
                    with self._open(real) as stream:
                        for n, line, truncated in self._search_lines(stream, deadline):
                            if needle not in (line.casefold() if ignore_case else line):
                                continue
                            if len(matches) == self.limits.max_search_results:
                                return dict(matches=matches, truncated=True)
                            matches.append(
                                dict(
                                    file=entry.relative_to(self.workspace).as_posix(),
                                    line=n,
                                    text=line,
                                    truncated=truncated,
                                )
                            )
                except (OSError, UnicodeError):
                    continue
        except _ScanExpired:
            return dict(matches=matches, truncated=True, reason="time_limit")
        return dict(matches=matches, truncated=False)

    def _writable(self, path, parent, name):
        if self._checked(path, write=True) != path:
            raise ValueError("File path changed; read_file again")
        try:
            info = os.stat(name, dir_fd=parent, follow_symlinks=False)
        except FileNotFoundError:
            return None
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("Expected a regular file")
        if path not in self._reads:
            raise ValueError("Use read_file before modifying an existing file")
        if self._reads[path] != _version(info):
            raise ValueError("File was modified externally; use read_file again")
        return info

    def _store(self, path, data, *, create):
        if len(data) > self.limits.max_write_bytes:
            raise ValueError("File exceeds the write byte limit")
        with self._parent(path, create=create) as (parent, name):
            info = self._writable(path, parent, name)
            if info is None and not create:
                raise ValueError("File no longer exists")
            tmp_name = f".noema-edit-{uuid4().hex}.tmp"
            tmp = tmp_name if parent is not None else str(path.parent / tmp_name)
            fd = os.open(
                tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666, dir_fd=parent
            )
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(data)
                    if info is not None and os.name == "posix":
                        os.fchmod(stream.fileno(), stat.S_IMODE(info.st_mode))
                if self._writable(path, parent, name) is None:
                    if info is not None:
                        raise ValueError("File disappeared; use read_file again")
                    os.link(tmp, name, src_dir_fd=parent, dst_dir_fd=parent)
                else:
                    os.replace(tmp, name, src_dir_fd=parent, dst_dir_fd=parent)
                self._reads[path] = _version(os.stat(name, dir_fd=parent, follow_symlinks=False))
            finally:
                try:
                    os.unlink(tmp, dir_fd=parent)
                except FileNotFoundError:
                    pass

    def _write_file(self, file_path, content):
        path = self._path(file_path, write=True)
        if len(content) > self.limits.max_write_bytes:
            raise ValueError("File exceeds the write byte limit")
        data = content.encode()
        self._store(path, data, create=True)
        return dict(file=file_path, bytes=len(data))

    def _edit_file(self, file_path, old_string, new_string):
        path = self._path(file_path, write=True)
        with self._parent(path) as (parent, name):
            if self._writable(path, parent, name) is None:
                raise ValueError("Expected an existing file to edit")
        with self._open(path) as stream:
            # Quote normalization preserves character count; UTF-8 needs at most
            # four bytes per replaced character. Larger sources cannot fit after one edit.
            maximum = self.limits.max_write_bytes + 4 * len(old_string)
            raw = stream.read(maximum + 1)
            if len(raw) > maximum:
                raise ValueError("Edited file exceeds the write byte limit")
            content = raw.decode("utf-8")
        actual = _find_actual_string(content, old_string)
        if not actual and "\r\n" in content and "\n" in old_string:
            # Accept the LF spelling used by the runtime's universal-newline reader.
            crlf_old = old_string.replace("\r\n", "\n").replace("\n", "\r\n")
            actual = _find_actual_string(content, crlf_old)
            if actual:
                new_string = new_string.replace("\r\n", "\n").replace("\n", "\r\n")
        if not actual:
            raise ValueError("old_string not found")
        if content.count(actual) != 1:
            raise ValueError("old_string must match uniquely")
        self._store(path, content.replace(actual, new_string, 1).encode(), create=False)
        return _generate_diff(content, actual, new_string)

    def _run_command(self, cmd, timeout=None):
        if not cmd.strip():
            raise ValueError("cmd must not be blank")
        code, output = self.backend.run(
            self.env, cmd, min(timeout or self.limits.default_timeout, self.limits.max_timeout)
        )
        if self.clean_output:
            output = self.clean_output(output)[-4000:]
        return dict(exit_code=code, output=_bounded_output(output, self.limits.max_output_bytes))

    def _run_tests(self, selection):
        result = _json(self.test_runner(selection))
        self.test_results.append(json.loads(result))
        return result

    def _query_skill(self, query):
        return self.skill_lookup(query)

    def _record_hypothesis(self, **kwargs):
        return self.state.record_hypothesis(**kwargs)

    def _has_active_hypothesis(self):
        return any(h["status"] == "active" for h in self.state.hypotheses)

    def _finish(self, outcome, summary, skills_used=()):
        if not summary.strip():
            raise ValueError("Provide a finish summary")
        if outcome == "submit" and not self._has_active_hypothesis():
            raise ValueError("submit requires an active hypothesis")
        self.finished = dict(outcome=outcome, summary=summary)
        declared = [name for name in skills_used if name in self.skills_injected]
        if self.skills_injected:
            self.finished["skills_used"] = declared
        if self.declared_skills is None:
            self.declared_skills = []
        self.declared_skills.extend(declared)
        return self.finished
