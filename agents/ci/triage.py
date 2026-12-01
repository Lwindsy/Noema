"""Classify CI failures from progressively more expensive evidence."""

from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import PurePosixPath
import re

from .dossier_render import primary_error


DECISION_THRESHOLD = 0.80
MAX_MODEL_REASON = 400
CATEGORIES = ("code", "env-transient", "env-persistent", "flaky", "unknown")
_TESTS = {"pytest", "unittest"}
_STATIC = {
    "black",
    "isort",
    "yapf",
    "ruff format",
    "ruff",
    "flake8",
    "ruff/flake8",
    "mypy",
    "pytype",
    "pyright",
    "pylint",
    "pre-commit",
}
_SITE = re.compile(r"(?:^|/)(?:site|dist)-packages/([\w]+)", re.I)


def _repo_path(value):
    if not isinstance(value, str) or not value:
        return None
    path = value.replace("\\", "/")
    if (
        _SITE.search(path)
        or ".." in path.split("/")
        or path.startswith(("<", "~"))
        or re.match(r"^[A-Za-z][\w+.-]*://", path)
    ):
        return None
    path = path.removeprefix("/github/workspace/")
    checkout = re.match(r"^(?:/home/runner/work/|/__w/|[A-Za-z]:/a/)([^/]+)/\1/(.+)$", path, re.I)
    if checkout:
        path = checkout[2]
    if path.startswith("/") or re.match(r"^[A-Za-z]:", path):
        return None
    result = PurePosixPath(path)
    if not result.parts or any(p in {".git", ".venv", "venv"} for p in result.parts):
        return None
    return result


def _changed(dossier):
    return {path for s in (dossier.get("changes") or {}).get("changed_files", []) if (path := _repo_path(s))}


def _installed_import(dossier, error):
    if (error.get("error_type") or "").split(".")[-1] not in {"ImportError", "ModuleNotFoundError"}:
        return False
    message = error.get("message", "")
    module = re.search(r"""(?:no module named|from)\s+['"](\w+)(?:\.\w+)*['"]""", message, re.I)
    if not module:
        return False
    name = module[1]
    paths = _changed(dossier) | {p for e in dossier["errors"] if (p := _repo_path(e.get("file")))}
    if any(name in p.parts[:-1] or p.name == name + ".py" for p in paths):
        return False
    locations = (message + " " + (error.get("file") or "")).replace("\\", "/")
    return name in _SITE.findall(locations)


@dataclass(frozen=True)
class Rule:
    name: str
    category: str
    confidence: float
    reason: str

    def opinion(self):
        return dict(rule=self.name, category=self.category, confidence=self.confidence, reason=self.reason)


# Only the primary diagnostic's type and message are searched, never its surrounding log.
_SIGNALS = (
    (
        Rule(
            "connection",
            "env-transient",
            0.93,
            "The primary failure reports a network connection reset or timeout.",
        ),
        re.compile(
            r"connectionreseterror|connecttimeout|readtimeout|connection (?:was )?(?:reset|timed out)|connection timeout|read timed out|timed out (?:while )?connecting",
            re.I,
        ),
    ),
    (
        Rule("dns", "env-transient", 0.94, "Name resolution failed in the primary diagnostic."),
        re.compile(
            r"temporary failure in name resolution|name or service not known|could not resolve host|failed to resolve host|nodename nor servname provided|getaddrinfo failed",
            re.I,
        ),
    ),
    (
        Rule("runner-lost", "env-transient", 0.96, "The runner lost contact or received a shutdown signal."),
        re.compile(
            r"runner.{0,65}(?:lost (?:contact|communication)|disconnect|shutdown signal|shut down)|lost (?:contact|communication) with (?:the )?runner",
            re.I,
        ),
    ),
    (
        Rule("disk-full", "env-transient", 0.95, "The runner reported exhausted disk space."),
        re.compile(r"\bENOSPC\b|no space left on device|disk (?:is )?full", re.I),
    ),
    (
        Rule("image-throttle", "env-transient", 0.95, "The container image pull was rate limited."),
        re.compile(
            r"pull rate limit|toomanyrequests.{0,80}(?:image|pull)|(?:pulling|pull) (?:an? )?image.{0,80}(?:429|rate limit|too many requests)",
            re.I,
        ),
    ),
    (
        Rule(
            "dependency-resolution",
            "env-persistent",
            0.95,
            "The dependency resolver found no compatible distribution or version set.",
        ),
        re.compile(
            r"\b(?:ResolutionImpossible|DistributionNotFound)\b|no matching distribution found|could not find a version that satisfies|conflicting dependencies|dependency conflict",
            re.I,
        ),
    ),
    (
        Rule(
            "python-requirement",
            "env-persistent",
            0.94,
            "The selected interpreter does not satisfy the package's Python requirement.",
        ),
        re.compile(
            r"requires a different python|requires[- ]python\s*(?:[:=<>!~]|version|['\"])|python version.{0,80}(?:not (?:compatible|supported)|does not satisfy)",
            re.I,
        ),
    ),
    (
        Rule(
            "tool-version",
            "env-persistent",
            0.90,
            "The requested tool or interpreter version is unavailable.",
        ),
        re.compile(
            r"(?:python|interpreter|tool)\s+(?:version\s+)?['\"]?\d[\w.\-]*['\"]?.{0,80}(?:not found|not available|unavailable|not installed)|version\s+['\"]?\d[\w.\-]*['\"]?.{0,60}(?:was not found|not available).{0,50}(?:architecture|runner|interpreter)|could not find (?:a )?python interpreter",
            re.I,
        ),
    ),
)
_RULES = {
    r.name: r
    for r in (
        Rule(
            "registry-http",
            "env-transient",
            0.93,
            "A package registry returned a server or throttling error.",
        ),
        Rule(
            "installed-import",
            "env-persistent",
            0.88,
            "The failing import identifies the dependency in an installed package location.",
        ),
        Rule("static-file", "code", 0.96, "A static check identifies a problem in a repository file."),
        Rule("hook-modified", "code", 0.92, "The failing hook reports that it modified repository files."),
        Rule("local-exception", "code", 0.90, "A repository source file has a syntax or name error."),
        Rule(
            "test-symptom",
            "code",
            0.55,
            "A test failed, but the diagnostic alone does not establish a deterministic cause.",
        ),
        Rule(
            "timeout-hint",
            "env-transient",
            0.55,
            "A timeout is reported without conclusive infrastructure evidence.",
        ),
        Rule("changed-file", "code", 0.92, "A diagnosed file was changed by the failing commit."),
        Rule(
            "same-package",
            "code",
            0.82,
            "A changed source file lies in the same package directory as a diagnosed file.",
        ),
        Rule("docs-only", "flaky", 0.35, "Only documentation changed and the failing test is elsewhere."),
        Rule("same-sha-mixed", "flaky", 0.95, "The same commit both passed and failed with this signature."),
        Rule(
            "failure-onset",
            "code",
            0.88,
            "After a commit boundary the signature appeared on consecutive failing runs.",
        ),
        Rule("rerun-passed", "flaky", 0.90, "An unchanged full-job rerun passed."),
        Rule(
            "rerun-transient",
            "env-transient",
            0.90,
            "An unchanged full-job rerun passed after a transient fault indication.",
        ),
        Rule(
            "rerun-repeated",
            "code",
            0.91,
            "An unchanged full-job rerun reproduced the same failure signature.",
        ),
    )
}


def _uncertain(reason):
    return dict(rule=None, category="uncertain", confidence=0.0, reason=reason)


def _log(dossier, error):
    if not error:
        return _uncertain("The dossier has no diagnostic.")
    tool = error["tool"]
    kind = error.get("error_type") or ""
    text = kind + " " + (error.get("message") or "")
    if tool in _TESTS:
        return _RULES["test-symptom"].opinion()
    path = _repo_path(error.get("file"))
    if path and tool in _STATIC:
        return _RULES["static-file"].opinion()
    if tool == "pre-commit" and "hook modified files" in text.lower():
        return _RULES["hook-modified"].opinion()
    if path and kind.rsplit(".", 1)[-1] in {
        "SyntaxError",
        "IndentationError",
        "TabError",
        "NameError",
        "UnboundLocalError",
    }:
        return _RULES["local-exception"].opinion()
    if (
        tool == "pip" or re.search(r"pypi|registry|package index|files\.pythonhosted\.org", text, re.I)
    ) and re.search(
        r"\b(?:HTTP(?:/[\d.]+)?(?: error| status)?\s*[:=]?\s*(?:5\d\d|429)|(?:5\d\d|429)\s+(?:server error|too many requests|bad gateway|service unavailable)|(?:status(?: code)?|returned|responded with)\s*[:=]?\s*(?:5\d\d|429))\b",
        text,
        re.I,
    ):
        return _RULES["registry-http"].opinion()
    for rule, pattern in _SIGNALS:
        if pattern.search(text):
            return rule.opinion()
    if _installed_import(dossier, error):
        return _RULES["installed-import"].opinion()
    if re.search(r"\bTimeoutError\b|\btimed out\b", text, re.I):
        return _RULES["timeout-hint"].opinion()
    return _uncertain("The primary diagnostic does not establish a failure class.")


def _docs(path):
    return (
        path.suffix.lower() in {".md", ".rst", ".adoc"}
        or path.parts[0].lower() in {"doc", "docs"}
        and path.suffix.lower() in {".txt", ".png", ".jpg", ".svg"}
    )


def _diff(dossier, error):
    changed = _changed(dossier)
    if not error or not changed:
        return _uncertain("No diagnostic or changed-file evidence is available.")
    tests = [e for e in dossier["errors"] if e["tool"] in _TESTS]
    paths = {p for e in [error, *tests] if (p := _repo_path(e.get("file")))}
    if changed & paths:
        return _RULES["changed-file"].opinion()
    if tests and all(_docs(p) for p in changed):
        return _RULES["docs-only"].opinion()
    if any(
        p.parent != PurePosixPath(".") and p.parent == c.parent
        for p in paths
        for c in changed
        if not _docs(c)
    ):
        return _RULES["same-package"].opinion()
    return _uncertain("The changed paths do not locate the cause of the primary failure.")


def _history(rows):
    """Consume observations available at failure time, ordered oldest to newest."""
    if not isinstance(rows, list) or not rows:
        return _uncertain("No past observations were supplied.")
    by_sha = {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("sha"), str)
            or not row["sha"]
            or type(row.get("has_signature")) is not bool
            or row.get("conclusion") not in ("failure", "success")
            or (row["conclusion"] == "success" and row["has_signature"])
        ):
            return _uncertain("History lacks comparable observations.")
        outcome = (row["conclusion"], row["has_signature"])
        by_sha.setdefault(row["sha"], set()).add(outcome)
    if any({("success", False), ("failure", True)} <= outcomes for outcomes in by_sha.values()):
        return _RULES["same-sha-mixed"].opinion()
    start = next((i for i, r in enumerate(rows) if r["has_signature"]), len(rows))
    if (
        0 < start <= len(rows) - 2
        and rows[start]["sha"] != rows[start - 1]["sha"]
        and all(r["has_signature"] for r in rows[start:])
    ):
        return _RULES["failure-onset"].opinion()
    return _uncertain("History does not distinguish an intermittent failure from a regression.")


def _model(answer):
    if isinstance(answer, dict):
        cls, score, reason = answer.get("category"), answer.get("confidence"), answer.get("reason")
        if (
            cls in CATEGORIES
            and type(score) in (float, int)
            and 0 <= score <= 1
            and math.isfinite(score)
            and isinstance(reason, str)
            and reason.strip()
            and len(reason) <= MAX_MODEL_REASON
        ):
            if cls == "unknown":
                return _uncertain(reason.strip())
            return dict(rule="model-opinion", category=cls, confidence=float(score), reason=reason.strip())
    return _uncertain("The test reader returned an invalid opinion.")


def _rerun(result, signature, trail):
    if not isinstance(result, dict):
        return _uncertain("The full-job rerun returned no usable result.")
    if result.get("conclusion") == "success":
        name = "rerun-transient" if trail[0]["category"] == "env-transient" else "rerun-passed"
        return _RULES[name].opinion()
    if result.get("conclusion") == "failure" and result.get("signature") == signature:
        opinion = _RULES["rerun-repeated"].opinion()
        prior = max(
            (x for x in trail if x["category"] in ("code", "env-persistent", "env-transient")),
            key=lambda x: x["confidence"],
            default=None,
        )
        if prior:
            opinion["category"] = prior["category"]
        return opinion
    return _uncertain("The full-job rerun did not reproduce the original signature or pass.")


def triage(dossier, *, history=None, read_tests=None, rerun=None):
    """Stop at the first decisive opinion.

    History supplies past observations in chronological order through the failure being diagnosed.
    The reader receives a copy of the dossier and prior opinions. The rerun provider takes no
    test selector and returns the whole job's conclusion and resulting signature.
    """
    error = primary_error(dossier.get("errors", []))
    signature = dossier.get("signature") or (error or {}).get("signature")
    trail = []
    for level in ("log-rules", "diff-relevance", "history", "read-tests", "rerun"):
        if level == "log-rules":
            opinion = _log(dossier, error)
        elif level == "diff-relevance":
            opinion = _diff(dossier, error)
        else:
            provider = {"history": history, "read-tests": read_tests, "rerun": rerun}[level]
            if provider is None:
                opinion = _uncertain("Skipped because no provider was configured.")
            elif level != "read-tests" and not (error and signature):
                opinion = _uncertain("Skipped because no original diagnostic signature is available.")
            else:
                try:
                    if level == "history":
                        opinion = _history(history(signature))
                    elif level == "read-tests":
                        opinion = _model(read_tests(deepcopy(dossier), deepcopy(trail)))
                    else:
                        opinion = _rerun(rerun(), signature, trail)
                except Exception:
                    opinion = _uncertain("The evidence provider failed to return a usable observation.")
        trail.append(dict(level=level, **opinion))
        if opinion["confidence"] >= DECISION_THRESHOLD and opinion["category"] != "uncertain":
            return dict(
                category=opinion["category"],
                confidence=opinion["confidence"],
                reason=opinion["reason"],
                level=level,
                trail=trail,
            )
    return dict(
        category="unknown",
        confidence=0.0,
        reason="No level reached the decision threshold.",
        level="none",
        trail=trail,
    )


def route(category, *, online):
    if category == "env-transient":
        return "rerun" if online else "report"
    if category in ("code", "env-persistent"):
        return "repair"
    if category in ("flaky", "unknown"):
        return "report"
    raise ValueError("Invalid triage category")
