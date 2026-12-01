"""Durable, append-only repair evidence and flow-owned stopping criteria."""

from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from decimal import Decimal
from fnmatch import fnmatchcase
import json
import math
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from uuid import uuid4

from .locks import directory_lock
from .redact import redact_text
from .worktree_diff import worktree_patch


MAX_TEXT = 2000
MAX_EVIDENCE = 20
MAX_SCOPE = 50
MAX_EXCERPT = 4000
BUDGET_KEYS = ("turns", "cost_usd", "seconds", "outer_ci_runs", "hypotheses")
GATES = ("policy", "inner", "review", "outer")
_STATE = {"task_id", "dossier", "triage", "hypotheses", "attempts", "budget_used", "review_blind"}
_HYPOTHESIS = {
    "id",
    "hypothesis",
    "evidence",
    "verification",
    "expected_scope",
    "status",
    "refuted_by",
    "supersedes",
}
_ATTEMPT = {
    "review_blind",
    "round",
    "hypothesis_id",
    "diff_ref",
    "changed_files",
    "gate_failed",
    "failure_excerpt",
    "error_signature",
}


def _text(value, field):
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT:
        raise ValueError(f"{field} must be a nonblank string of at most {MAX_TEXT} characters")


def _strings(values, field, limit):
    if not isinstance(values, list) or not 1 <= len(values) <= limit:
        raise ValueError(f"{field} must be a list of 1 to {limit} strings")
    for value in values:
        _text(value, field)


def _scope(patterns):
    _strings(patterns, "expected_scope", MAX_SCOPE)
    for pattern in patterns:
        if not pattern.strip("*?[]/."):
            raise ValueError("expected_scope must name a specific file, directory, or pattern such as 'src/*.py'")
        parts = pattern.split("/")
        if (
            pattern.startswith("/")
            or "\\" in pattern
            or "\0" in pattern
            or ".." in parts
            or any(PureWindowsPath(part).drive for part in parts)
        ):
            raise ValueError(
                "expected_scope requires repository-relative POSIX paths or patterns without '..' or drive letters"
            )


def _hypothesis_fields(hypothesis, evidence, verification, expected_scope):
    _text(hypothesis, "hypothesis")
    _strings(evidence, "evidence", MAX_EVIDENCE)
    _text(verification, "verification")
    _scope(expected_scope)


def _amount(key, value):
    if type(value) not in (int, float) or value < 0 or (type(value) is float and not math.isfinite(value)):
        raise ValueError(f"{key} must be a finite nonnegative number")
    if key in ("turns", "outer_ci_runs", "hypotheses") and type(value) is not int:
        raise ValueError(f"{key} must be an integer count")


def _budget(values, *, limits=False):
    if not isinstance(values, Mapping) or set(values) != set(BUDGET_KEYS):
        raise ValueError(f"Budget fields must be exactly {', '.join(BUDGET_KEYS)}")
    for key in BUDGET_KEYS:
        if not (limits and values[key] is None):
            _amount(key, values[key])


class Budget:
    def __init__(self, limits):
        _budget(limits, limits=True)
        self._limits = dict(limits)

    @property
    def limits(self):
        return self._limits.copy()

    def exhausted(self, budget_used):
        _budget(budget_used)
        return next(
            (k for k in BUDGET_KEYS if self._limits[k] is not None and budget_used[k] >= self._limits[k]),
            None,
        )


def _encode(data):
    try:
        return (json.dumps(data, ensure_ascii=True, indent=2, allow_nan=False) + "\n").encode("ascii")
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError("State must contain finite JSON values") from exc


def _json_copy(value):
    copy = json.loads(_encode(value))
    if copy != value:
        raise ValueError("State requires JSON objects with string keys and JSON arrays")
    return copy


def _read(directory):
    def fields(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON field in repair state")
        return result

    def invalid(value):
        raise ValueError(f"Invalid JSON number {value}")

    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            invalid(value)
        return number

    data = json.loads(
        (directory / "state.json").read_bytes(),
        object_pairs_hook=fields,
        parse_constant=invalid,
        parse_float=finite,
    )
    if isinstance(data, dict) and isinstance(data.get("attempts"), list):
        for attempt in data["attempts"]:
            if isinstance(attempt, dict):
                attempt.setdefault("review_blind", None)
    return data


def _write(path, content):
    temp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temp.open("xb") as out:
            out.write(content)
            out.flush()
            os.fsync(out.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _fields(record, keys, label):
    if not isinstance(record, dict) or set(record) != keys:
        raise ValueError(f"Invalid {label} fields")


def _diff_path(directory, number):
    path = directory / "attempts" / f"{number}.diff"
    if path.resolve() != path:
        raise ValueError("Diff references must stay inside the state directory")
    return path


def _gate(gate, signature):
    if gate is not None and gate not in GATES:
        raise ValueError(f"gate_failed must be null or one of {', '.join(GATES)}")
    if signature is not None and not isinstance(signature, str):
        raise ValueError("error_signature must be a string or null")


def _validate(data, directory):
    _fields(data, _STATE, "state")
    _text(data["task_id"], "task_id")
    if not all(isinstance(data[k], dict) for k in ("dossier", "triage")):
        raise ValueError("dossier and triage must be JSON objects")
    if not all(isinstance(data[k], list) for k in ("hypotheses", "attempts")):
        raise ValueError("hypotheses and attempts must be lists")
    _budget(data["budget_used"])
    records = data["hypotheses"]
    replacements = 0
    previous = None
    for n, h in enumerate(records, 1):
        _fields(h, _HYPOTHESIS, "hypothesis")
        _hypothesis_fields(h["hypothesis"], h["evidence"], h["verification"], h["expected_scope"])
        if type(h["id"]) is not int or h["id"] != n or h["status"] not in ("active", "refuted", "confirmed"):
            raise ValueError("Invalid hypothesis id or status")
        link = h["supersedes"]
        if previous is not None and previous["status"] == "refuted":
            if type(link) is not int or link != n - 1:
                raise ValueError("supersedes must identify the refuted hypothesis")
            replacements += 1
        elif link is not None:
            raise ValueError("Unexpected supersedes link")
        if h["status"] == "refuted":
            _text(h["refuted_by"], "refuted_by")
            if n == len(records):
                raise ValueError("Refuted hypothesis has no successor")
        elif h["refuted_by"] is not None or (h["status"] == "active" and n != len(records)):
            raise ValueError("Invalid hypothesis history")
        previous = h
    if replacements != data["budget_used"]["hypotheses"]:
        raise ValueError("Hypothesis budget does not match the recorded replacements")
    last_id = 1
    for n, a in enumerate(data["attempts"], 1):
        _fields(a, _ATTEMPT, "attempt")
        if type(a["round"]) is not int or a["round"] != n or a["diff_ref"] != f"attempts/{n}.diff":
            raise ValueError("Invalid attempt round or diff_ref")
        if type(a["hypothesis_id"]) is not int or not last_id <= a["hypothesis_id"] <= len(records):
            raise ValueError("Invalid attempt hypothesis_id")
        last_id = a["hypothesis_id"]
        _gate(a["gate_failed"], a["error_signature"])
        if not isinstance(a["failure_excerpt"], str) or len(a["failure_excerpt"]) > MAX_EXCERPT:
            raise ValueError("Invalid failure_excerpt")
        paths = a["changed_files"]
        if (
            not isinstance(paths, list)
            or not all(
                isinstance(p, str)
                and p
                and not p.startswith("/")
                and "\0" not in p
                and ".." not in p.split("/")
                for p in paths
            )
            or paths != sorted(set(paths))
        ):
            raise ValueError("Invalid changed_files")
        if not _diff_path(directory, n).is_file():
            raise ValueError(f"Missing diff for attempt {n}")


class FixState:
    """Persist successful transitions immediately and expose independent snapshots to callers."""

    def __init__(self, directory, data):
        self._directory = directory
        self._data = data

    @classmethod
    def create(cls, directory, task_id, dossier, triage):
        directory = Path(directory).resolve()
        data = dict(
            task_id=task_id,
            dossier=_json_copy(dossier),
            triage=_json_copy(triage),
            hypotheses=[],
            attempts=[],
            budget_used=dict(turns=0, cost_usd=0.0, seconds=0, outer_ci_runs=0, hypotheses=0),
            review_blind=None,
        )
        _validate(data, directory)
        directory.mkdir(parents=True, exist_ok=True)
        with directory_lock(directory / ".fix-state.lock"):
            path = directory / "state.json"
            if path.exists() or path.is_symlink():
                raise ValueError("Repair state already exists")
            _write(path, _encode(data))
        return cls(directory, data)

    @classmethod
    def load(cls, directory):
        directory = Path(directory).resolve()
        data = _read(directory)
        _validate(data, directory)
        return cls(directory, data)

    def to_dict(self):
        return deepcopy(self._data)

    def __eq__(self, other):
        if not isinstance(other, FixState):
            return NotImplemented
        return self._data == other._data

    @property
    def directory(self):
        """The directory containing the durable state and attempt artifacts."""
        return self._directory

    @property
    def task_id(self):
        return self._data["task_id"]

    @property
    def dossier(self):
        return deepcopy(self._data["dossier"])

    @property
    def triage(self):
        return deepcopy(self._data["triage"])

    @property
    def hypotheses(self):
        return deepcopy(self._data["hypotheses"])

    @property
    def attempts(self):
        return deepcopy(self._data["attempts"])

    @property
    def budget_used(self):
        return self._data["budget_used"].copy()

    @property
    def review_blind(self):
        return deepcopy(self._data["review_blind"])

    @contextmanager
    def _edit(self):
        with directory_lock(self._directory / ".fix-state.lock"):
            if _read(self._directory) != self._data:
                raise ValueError("Repair state changed on disk; reload before writing")
            data = self.to_dict()
            yield data
            _write(self._directory / "state.json", _encode(data))
            self._data = data

    def save(self):
        with self._edit():
            pass

    def record_hypothesis(self, hypothesis, evidence, verification, expected_scope, refuted_by=None):
        _hypothesis_fields(hypothesis, evidence, verification, expected_scope)
        with self._edit() as data:
            records = data["hypotheses"]
            link = None
            if records and records[-1]["status"] == "active":
                _text(refuted_by, "refuted_by")
                records[-1].update(status="refuted", refuted_by=refuted_by)
                link = records[-1]["id"]
                data["budget_used"]["hypotheses"] += 1
            elif refuted_by is not None:
                raise ValueError("refuted_by requires an active hypothesis")
            record = dict(
                id=len(records) + 1,
                hypothesis=hypothesis,
                evidence=evidence.copy(),
                verification=verification,
                expected_scope=expected_scope.copy(),
                status="active",
                refuted_by=None,
                supersedes=link,
            )
            records.append(record)
        return deepcopy(record)

    @staticmethod
    def _active(data):
        records = data["hypotheses"]
        if not records or records[-1]["status"] != "active":
            raise ValueError("An active hypothesis is required")
        return records[-1]

    def confirm_hypothesis(self):
        with self._edit() as data:
            self._active(data)["status"] = "confirmed"

    def record_attempt(self, workspace, base, gate_failed, failure_excerpt, error_signature):
        _gate(gate_failed, error_signature)
        if not isinstance(failure_excerpt, str):
            raise ValueError("failure_excerpt must be a string")
        if self._directory.is_relative_to(Path(workspace).resolve()):
            raise ValueError("Store repair state outside the inspected worktree")
        with self._edit() as data:
            hypothesis = self._active(data)
            number = len(data["attempts"]) + 1
            patch, paths = worktree_patch(workspace, base)
            dest = _diff_path(self._directory, number)
            dest.parent.mkdir(exist_ok=True)
            if dest.exists():
                # The diff can survive an interrupted JSON publication. Reuse only identical bytes.
                if dest.read_bytes() != patch:
                    raise ValueError(f"A different diff already exists for attempt {number}")
            else:
                _write(dest, patch)
            record = dict(
                round=number,
                hypothesis_id=hypothesis["id"],
                diff_ref=f"attempts/{number}.diff",
                changed_files=paths,
                gate_failed=gate_failed,
                failure_excerpt=failure_excerpt[:MAX_EXCERPT],
                error_signature=error_signature,
                review_blind=data["review_blind"],
            )
            data["attempts"].append(record)
            data["review_blind"] = None
        return deepcopy(record)

    def set_review_blind(self, result):
        if result is None:
            raise ValueError("A blind review result cannot be null")
        with self._edit() as data:
            if data["review_blind"] is not None:
                raise ValueError("The blind review is already recorded")
            data["review_blind"] = _json_copy(result)

    def charge(self, turns=0, cost_usd=0.0, seconds=0.0, outer_ci_runs=0):
        amounts = dict(turns=turns, cost_usd=cost_usd, seconds=seconds, outer_ci_runs=outer_ci_runs)
        with self._edit() as data:
            used = data["budget_used"]
            for key, amount in amounts.items():
                _amount(key, amount)
                if type(amount) is float or type(used[key]) is float:
                    total = float(Decimal(str(used[key])) + Decimal(str(amount)))
                else:
                    total = used[key] + amount
                _amount(key, total)
                used[key] = total

    def repeated_failure(self):
        last = self._data["attempts"][-2:]
        if len(last) != 2:
            return False
        a, b = last
        return bool(
            a["gate_failed"]
            and a["gate_failed"] == b["gate_failed"]
            and (a["error_signature"] or "").strip()
            and a["error_signature"] == b["error_signature"]
        )


def scope_findings(changed_files, expected_scope):
    _scope(expected_scope)
    patterns = [str(PurePosixPath(item)) for item in expected_scope]

    def matches(path, pattern):
        return (
            path == pattern
            or path.startswith(pattern + "/")
            or (any(c in pattern for c in "*?[") and fnmatchcase(path, pattern))
        )

    return [
        dict(
            rule="out-of-scope",
            severity="flag",
            file=p,
            line=None,
            detail="The changed path is outside the active hypothesis scope.",
        )
        for p in sorted(set(changed_files))
        if not any(matches(p, pat) for pat in patterns)
    ]


def render_report(state, reason):
    """Render untrusted evidence as redacted literal blocks under fixed headings."""
    data = state.to_dict()
    lines = ["# Repair report", ""]

    def block(label, text):
        safe, _ = redact_text(text)
        longest = max((len(run) for run in re.findall(r"`+", safe)), default=0)
        fence = "`" * max(3, longest + 1)
        lines.extend([label, "", fence, safe, fence, ""])

    block("Task", data["task_id"])
    block("Stop reason", reason)
    lines.extend(["## Hypotheses", ""])
    for h in data["hypotheses"]:
        lines.extend([f"### Hypothesis {h['id']}", ""])
        block("Hypothesis", h["hypothesis"])
        block("Evidence", "\n".join(h["evidence"]))
        block("Verification", h["verification"])
        block("Expected scope", "\n".join(h["expected_scope"]))
        lines.extend([f"Status is {h['status']}.", ""])
        if h["refuted_by"] is not None:
            block("Refuting evidence", h["refuted_by"])
    lines.extend(["## Attempts", ""])
    for a in data["attempts"]:
        lines.extend([f"### Round {a['round']}", "", f"Hypothesis {a['hypothesis_id']}.", ""])
        block("Changed files", "\n".join(a["changed_files"]) or "(none)")
        lines.extend([f"Failed gate is {a['gate_failed']}." if a["gate_failed"] else "All gates passed.", ""])
        block("Failure excerpt", a["failure_excerpt"] or "(none)")
    lines.extend(["## Most likely cause", ""])
    latest = next((h for h in reversed(data["hypotheses"]) if h["status"] in ("confirmed", "active")), None)
    if latest:
        block(f"Hypothesis {latest['id']}", latest["hypothesis"])
    else:
        lines.extend(["No active or confirmed hypothesis is recorded.", ""])
    lines.extend(["## Budget usage", ""])
    lines.extend(f"- {key} used {data['budget_used'][key]}" for key in BUDGET_KEYS)
    return "\n".join(lines) + "\n"
