"""Recognize failed Git tag steps from run metadata and archived commands."""

import re

from .job_identity import require_yaml


_TAG_COMMAND = re.compile(
    r"(?:^|[;&|])\s*git\s+(?:describe\b|fetch\b[^\r\n;&|]*"
    r"(?:(?<![\w-])--tags\b|refs/tags/))",
    re.I | re.M,
)
_TAG_STEP = re.compile(
    r"(?:get|fetch|retrieve|load)\s+(?:(?:git|repository|remote)\s+)?tags?"
    r"(?:\s+from\s+(?:origin|upstream))?",
    re.I,
)


def _archived_step_commands(workflow):
    try:
        yaml = require_yaml()
    except ValueError:
        return {}
    try:
        parsed = yaml.safe_load(workflow)
    except (yaml.YAMLError, ValueError, RecursionError):
        return {}
    jobs = parsed.get("jobs") if isinstance(parsed, dict) else None
    commands = {}
    for job in jobs.values() if isinstance(jobs, dict) else ():
        steps = job.get("steps") if isinstance(job, dict) else None
        for step in steps if isinstance(steps, list) else ():
            if not isinstance(step, dict):
                continue
            name, command = step.get("name"), step.get("run")
            if isinstance(name, str):
                tag_command = isinstance(command, str) and bool(_TAG_COMMAND.search(command))
                commands.setdefault(name.strip(), []).append(tag_command)
    return commands


def failed_tag_steps(arm, workflow):
    """Return observable failed tag step names without inferring the tool's stderr."""
    names = set()
    for job in arm.get("jobs") or ():
        name = job.get("failed_step")
        actual_failures = job.get("failed_steps")
        if (
            job.get("status") == "completed"
            and job.get("conclusion") == "failure"
            and isinstance(name, str)
            and (actual_failures is None or name in actual_failures)
        ):
            names.add(name.strip())
    tagged = {name for name in names if _TAG_STEP.fullmatch(name) or _TAG_COMMAND.search(name.removeprefix("Run "))}
    if names - tagged:
        commands = _archived_step_commands(workflow)
        tagged.update(name for name in names - tagged if commands.get(name) and all(commands[name]))
    return sorted(tagged)
