"""Adapt a candidate's observed CI verdict and new diagnostics to the repair flow."""

import json
import math
import re
from dataclasses import replace
from urllib.parse import quote, unquote
from uuid import uuid4

from ..diagnosis.dossier import analyze_jobs
from ..diagnosis.dossier_render import primary_error
from ..diagnosis.logclean import runner_line
from ..github.github_api import (
    ADMIN_ENV,
    DEFAULT_ORG,
    EVAL_ENV,
    PARTIAL_LOG_TAIL,
    GitHubAPI,
    component,
    credential_forms,
    job_log,
    role_token,
)
from ..redact import redact_text
from ..repair.fix_state import MAX_EXCERPT
from ..workflow.job_identity import DEFAULT_RUNNER_MAP, job_name_candidates, normalize_job_name
from .outer_loop import rewrite_runners, run_outer_loop

DEFAULT_LOG_JOBS = 3
DEFAULT_LOG_BYTES = 256 * 1024
DEFAULT_LOG_TIMEOUT = 30
_NEW_REF = re.compile(r"\*\s*\[new\s+(?:tag|branch)\]", re.I)
_URL = re.compile(r"(?:https?://|ssh://|git://|git@github\.com:)[^\s<>\"']+", re.I)
_HEX = re.compile(r"(?<![0-9a-f])[0-9a-f]{7,40}(?![0-9a-f])", re.I)


def _feedback_filter(run, repo, run_id, base, token):
    private = {s for s in (repo, run.get("branch"), run_id, run.get("actions_url")) if s}
    for row in [*(run.get("workflow_runs") or []), *(run.get("jobs") or [])]:
        if row.get("html_url"):
            private.add(row["html_url"])
    literals = private | {quote(s, safe="") for s in private} | {s.replace("/", "\\") for s in private}
    patterns = [re.escape(s) for s in sorted(literals, key=len, reverse=True)]
    owner = repo.partition("/")[0]
    patterns.append(r"(?<![\w-])" + re.escape(owner) + r"(?![\w-])")
    hidden = re.compile("|".join(patterns), re.I)
    commits = [s.lower() for s in (run.get("sha"), base) if s]
    secrets = credential_forms(token)

    def safe_url(match):
        url = unquote(match[0]).lower()
        if (
            repo.lower() in url
            or "/actions/runs/" in url
            or ".blob.core.windows.net/" in url
            or "results-receiver.actions.githubusercontent.com/" in url
        ):
            return "[evaluation]"
        return match[0]

    def safe_hash(match):
        value = match[0].lower()
        if len(value) == 40 or any(sha.startswith(value) for sha in commits):
            return "[commit]"
        return match[0]

    def clean(value):
        lines = map(runner_line, value.split("\n"))
        value = "\n".join(line for line in lines if not _NEW_REF.search(line))
        for secret in secrets:
            value = value.replace(secret, "[REDACTED]")
        value = hidden.sub("[evaluation]", _URL.sub(safe_url, value))
        return redact_text(_HEX.sub(safe_hash, value))[0]

    return clean


def _representatives(jobs, workflow, mapping, maximum):
    if not maximum or not jobs:
        return
    names = {normalize_job_name(job["name"]) for job in jobs}
    pinned = rewrite_runners(workflow, mapping)[0]
    try:
        identities = job_name_candidates(names, pinned)
    except ValueError:
        # Without YAML, a custom display expression can hide the matrix family entirely.
        identities = {}
        if "matrix." in workflow and "name:" in workflow:
            maximum = 1

    seen = set()
    for job in jobs:
        if type(job.get("id")) is not int or job["id"] <= 0:
            continue
        name = normalize_job_name(job["name"])
        matches = identities.get(name, ())
        keys = {key for key, _ in matches}
        if len(keys) == 1 and (" / " not in name or any(kind == "exact" for _, kind in matches)):
            family = ("workflow", next(iter(keys)))
        else:
            family = ("display", re.sub(r"\s+\([^()\n]+\)$", "", name))
        if family not in seen:
            yield job
            seen.add(family)
            if len(seen) == maximum:
                break


def _excerpt(listing, diagnostic, tail, limit):
    sections = [text for text in (listing, diagnostic, "Log tail\n" + tail if tail else "") if text]
    # Share space among long sections after satisfying the short ones.
    available = max(0, limit - 2 * (len(sections) - 1))
    for index, slot in enumerate(sorted(range(len(sections)), key=lambda i: len(sections[i]))):
        size = min(len(sections[slot]), available // (len(sections) - index))
        available -= size
        if tail and slot == len(sections) - 1:
            sections[slot] = sections[slot][-size:] if size else ""
        else:
            sections[slot] = sections[slot][:size]
    return "\n\n".join(sections)[:limit]


def _failure_feedback(task, failures, segments, clean, limit):
    identities = sorted(
        {(clean(job.get("name") or "unknown job"), clean(job.get("failed_step") or "unknown step")) for job in failures}
    ) or [("unknown job", "unknown step")]
    listing = "Failed jobs and steps\n" + "\n".join(f"{name} / {step}" for name, step in identities)
    # Analyze every sampled failure, including jobs absent from the original failure metadata.
    evidence = list(analyze_jobs(replace(task, failed_jobs=[]), segments))
    error = primary_error([err for job in evidence for err in job.errors])
    if error:
        signature = clean(error["signature"])
        location = error.get("file") or ""
        if location and error.get("line") is not None:
            location += f":{error['line']}"
        heading = f"Primary error ({error['tool']})"
        diagnostic = (f"{heading} at {location}" if location else heading) + "\n" + error["message"]
        tail = next(job.tail for job in evidence if error in job.errors)
    else:
        signature = "outer::" + json.dumps(identities, ensure_ascii=False, separators=(",", ":"))
        diagnostic = ""
        tail = evidence[0].tail if evidence else ""
    return dict(
        status="fail",
        reason="Outer CI reported a failed check.",
        signature=signature,
        excerpt=_excerpt(listing, clean(diagnostic), clean(tail), limit),
    )


def make_outer_gate(
    task,
    eval_repo,
    workflow_text,
    *,
    arm,
    org=DEFAULT_ORG,
    token_env=EVAL_ENV,
    interval=30,
    timeout=3600,
    first_wait=300,
    runner_map=None,
    push_lock=None,
    max_jobs=DEFAULT_LOG_JOBS,
    max_log_bytes=DEFAULT_LOG_BYTES,
    log_timeout=DEFAULT_LOG_TIMEOUT,
    max_excerpt=MAX_EXCERPT,
    api=None,
    fetch_log=None,
):
    """Return a run_fix gate. The flow owns run accounting and the full observation record."""
    if component(arm).startswith(".") or ".." in arm:
        raise ValueError("Invalid experiment arm in branch name")
    if (
        type(max_jobs) is not int
        or max_jobs < 0
        or type(max_log_bytes) is not int
        or max_log_bytes <= 0
        or type(max_excerpt) is not int
        or max_excerpt <= 0
        or not math.isfinite(log_timeout)
        or log_timeout <= 0
    ):
        raise ValueError("Invalid outer-gate log limits")
    mapping = DEFAULT_RUNNER_MAP if runner_map is None else runner_map
    fetch = fetch_log or job_log

    def outer(workspace, base, state, attempt):
        if base != task.failed_sha or (attempt != "confirm" and (type(attempt) is not int or attempt < 1)):
            raise ValueError("Expected the task's failed commit and a positive repair round or 'confirm'")
        run_id = f"{arm}-{attempt}-{uuid4().hex}"
        token = role_token(token_env, forbidden=ADMIN_ENV)
        client = api if api is not None else GitHubAPI(token)
        run = run_outer_loop(
            task,
            workspace,
            workflow_text,
            eval_repo,
            run_id,
            org=org,
            token=token,
            token_env=token_env,
            api=client,
            interval=interval,
            timeout=timeout,
            first_wait=first_wait,
            early_failure=False,
            runner_map=mapping,
            push_lock=push_lock,
        )
        verdict = run["verdict"]
        result = dict(wait_seconds=run.get("elapsed_seconds") or 0, run=run)
        if verdict == "passed":
            return dict(result, status="pass")
        clean = _feedback_filter(run, eval_repo, run_id, base, token)
        if verdict != "failed":
            reason = ": ".join(filter(None, (verdict, run.get("reason"))))
            return dict(result, status="infra", reason=clean(reason))

        jobs = sorted(
            (j for j in run.get("jobs") or [] if j.get("conclusion") == "failure"),
            key=lambda j: (j["name"], j.get("failed_step") or "", j["id"] if type(j.get("id")) is int else 0),
        )
        segments = []
        for job in _representatives(jobs, workflow_text, mapping, max_jobs):
            data = fetch(client, eval_repo, job["id"], max_bytes=max_log_bytes, timeout=log_timeout)
            if data and data.startswith(PARTIAL_LOG_TAIL):
                # The cutoff may have removed the tag or branch marker from this line.
                data = data[len(PARTIAL_LOG_TAIL) :].partition(b"\n")[2]
            if data:
                segments.append((clean(job["name"]), clean(data.decode("utf-8", "replace"))))
        failures = jobs or [c for c in run.get("checks") or [] if c.get("conclusion") == "failure"]
        return dict(result, **_failure_feedback(task, failures, segments, clean, max_excerpt))

    return outer
