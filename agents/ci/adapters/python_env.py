"""Derive a Python reproduction specification from a located workflow failure."""

import re

from ..job_identity import _EXPRESSION, render_value
from ..repro.docker import DEFAULT_IMAGE


def _wayback_url(service):
    if not isinstance(service, dict) or not re.fullmatch(
        r"ghcr\.io/waleko/pypi-wayback(?::[\w][\w.-]{0,127})?", str(service.get("image", "")), re.ASCII
    ):
        return None
    ports = service.get("ports")
    if isinstance(ports, list) and len(ports) == 1:
        port = re.fullmatch(r"([0-9]{1,5}):8080", str(ports[0]))
        if port and 0 < int(port[1]) <= 65535:
            return f"http://localhost:{port[1]}"
    return None


def env_spec(workflow, repo):
    """Describe the archived steps through the failure without executing them."""
    blockers = list(workflow["blockers"])
    spec = dict(image=DEFAULT_IMAGE, setup=[], env={}, repro_command="", repro_env={},
                repro_working_directory=None, pypi_wayback=None, blockers=blockers, notes=[])
    if blockers:
        return spec
    job, matrix = workflow["job"], workflow["matrix"]
    root, end = workflow["workflow"], workflow["step_index"]

    def private_secrets(expression):
        return [s for s in re.findall(r"\bsecrets\.([\w-]+)", expression, re.I) if s.upper() != "GITHUB_TOKEN"]

    def resolve(value, env, *, version=False):
        if isinstance(value, dict):
            return {k: resolve(v, env) for k, v in value.items()}
        if isinstance(value, list):
            return [resolve(v, env) for v in value]
        for expression in _EXPRESSION.findall(str(value)):
            blockers.extend(f"secret: {s}" for s in private_secrets(expression))
        text = render_value(value, matrix, env, runner_os="Linux")
        for expression in _EXPRESSION.findall(text):
            if not private_secrets(expression) and not version:
                blockers.append(f"unresolved expression: {expression}")
        return text

    if "container" in job:
        blockers.append("job container")
    for service, definition in job.get("services", {}).items():
        if service == "pypi_wayback":
            spec["pypi_wayback"] = _wayback_url(definition)
            if spec["pypi_wayback"] is not None:
                continue
        blockers.append(f"service: {service}")
    for key in ("services", "container"):
        if key in job:
            resolve(job[key], {})
    env = resolve(root.get("env", {}), {})
    env.update(resolve(job.get("env", {}), env))
    spec["env"] = env
    versions = set()
    defaults = {**root.get("defaults", {}).get("run", {}), **job.get("defaults", {}).get("run", {})}
    for i, step in enumerate(job["steps"][:end + 1]):
        overrides = resolve(step.get("env", {}), env)
        if i == end:
            spec["repro_env"] = overrides
        scope = {**env, **overrides}
        if "if" in step:
            blockers.append("conditional step")
            blockers.extend(f"secret: {s}" for s in private_secrets(str(step["if"])))
        uses = step.get("uses", "")
        action = uses.partition("@")[0].lower()
        for key, value in step.items():
            if key not in {"with", "env", "if", "run", "working-directory"}:
                resolve(value, scope)
        inputs = dict(step.get("with", {}))
        if action == "actions/setup-python" and i < end:
            versions.add(resolve(inputs.pop("python-version", ""), scope, version=True).strip())
        resolve(inputs, scope)
        if uses:
            if i == end:
                blockers.append(f"failed action: {uses}")
            elif action not in {"actions/checkout", "actions/setup-python", "actions/cache"}:
                blockers.append(f"setup action: {uses}")
            continue
        command = resolve(step["run"], scope)
        directory = step.get("working-directory", defaults.get("working-directory"))
        directory = resolve(directory, scope) if directory is not None else None
        if i < end:
            name = step.get("name", "Run " + command.partition("\n")[0])
            spec["setup"].append(dict(name=resolve(name, scope), run=command, working_directory=directory, env=overrides))
        else:
            spec["repro_command"] = command
            spec["repro_working_directory"] = directory
    if len(versions) == 1 and re.fullmatch(r"\d+\.\d+(?:\.\d+)?", version := versions.pop()):
        spec["image"] = f"python:{version}"
    else:
        spec["notes"].append(f"No unique exact setup-python version; using {DEFAULT_IMAGE}.")
    spec["blockers"] = list(dict.fromkeys(blockers))
    return spec
