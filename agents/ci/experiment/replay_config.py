"""Strict JSON configuration for CI repair experiments."""

import math
import re
from urllib.parse import urlsplit

from ..github.github_api import ADMIN_ENV
from ..repair.fix_state import Budget


def _fields(data, required, optional=None):
    optional = optional or {}
    if not isinstance(data, dict):
        raise ValueError("Expected a configuration object")
    if missing := required.keys() - data.keys():
        raise ValueError("Missing configuration fields: " + ", ".join(sorted(missing)))
    if data.keys() - required.keys() - optional.keys():
        raise ValueError("Unknown configuration field")
    for key, check in (required | optional).items():
        if key in data and not check(data[key]):
            raise ValueError(f"Invalid configuration field: {key}")


def _text(x):
    return isinstance(x, str) and bool(x.strip())


def _amount(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def _env(x):
    return _text(x) and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", x)


def _endpoint(x):
    if not _text(x):
        return False
    url = urlsplit(x)
    return url.scheme in ("https", "http") and url.hostname and url.username is None and not (url.query or url.fragment)


def validate_config(data):
    obj = lambda x: isinstance(x, dict)
    positive = lambda x: _amount(x) and x > 0
    count = lambda x: type(x) is int and x >= 0
    _fields(
        data,
        dict(
            run_name=_text,
            arm=lambda x: x in ("no-skill", "repo-skill", "layered-skill"),
            split=lambda x: x in ("dev", "test"),
            repair=obj,
            review=obj,
            budget=obj,
            total_cost_usd=_amount,
            max_rounds=lambda x: x is None or count(x),
            workers=lambda x: count(x) and x > 0,
            task_timeout_seconds=positive,
            triage_gate=lambda x: x in ("enforce", "record"),
            review_gate=lambda x: x in ("enforce", "record"),
            inner=obj,
            backend=obj,
            outer=obj,
        ),
        dict(
            triage=lambda x: x is None or obj(x),
            allow_test=lambda x: type(x) is bool,
            task_file=_text,
            learning=obj,
            skills=obj,
        ),
    )
    if "learning" in data:
        _fields(data["learning"], dict(ci_passes=lambda x: type(x) is int and x in (1, 2)))
    if data["arm"] == "no-skill":
        if "skills" in data:
            raise ValueError("The no-skill arm cannot configure skills")
    else:
        if data["workers"] != 1 or "learning" not in data:
            raise ValueError("Skill arms require one worker and learning.ci_passes")
        threshold = lambda x: count(x) and x > 0
        _fields(
            data.get("skills"),
            dict(
                base_run=_text,
                top_k=count,
                max_selected=count,
                max_chars=count,
                promote_after=threshold,
                retire_after=threshold,
                repo_identity=lambda x: x in ("eval_repo", "task"),
            ),
        )
        if data["skills"]["repo_identity"] == "eval_repo" and data["outer"].get("kind") != "github":
            raise ValueError("eval_repo identity requires an outer forks_plan")
    for role in ("repair", "review", "triage"):
        if data.get(role) is not None:
            _fields(
                data[role],
                dict(
                    model=_text, protocol=lambda x: x in ("openai", "anthropic"), api_base=_endpoint, api_key_env=_env
                ),
                {"reasoning_effort": _text} if role != "triage" and data[role].get("protocol") == "openai" else {},
            )
    Budget(data["budget"])
    if data["split"] == "test" and not data.get("allow_test"):
        raise ValueError("The test split requires allow_test: true")
    if data["budget"]["cost_usd"] is None and data["workers"] != 1:
        raise ValueError("Unlimited task cost requires one worker")
    local = data["inner"].get("kind") == "local"
    if local:
        _fields(
            data["inner"],
            dict(kind=lambda x: x == "local", setup_timeout_seconds=positive, command_timeout_seconds=positive),
        )
        if data["backend"].get("kind") != "docker":
            raise ValueError("The local inner gate requires a Docker backend")
    else:
        _fields(data["inner"], dict(kind=lambda x: x == "skip", reason=_text))
    for key in ("backend", "outer"):
        section = data[key]
        if section.get("kind") == "none":
            _fields(section, dict(kind=lambda x: x == "none"))
        elif key == "backend":
            image = {} if local else dict(image=_text)
            _fields(
                section,
                dict(kind=lambda x: x == "docker", network=lambda x: x == "setup", **image),
                dict(
                    image=_text,
                    cpus=positive,
                    memory=lambda x: _text(x) and re.fullmatch(r"[1-9]\d*[bkmg]?", x, re.I),
                    pids_limit=lambda x: count(x) and x > 0,
                    max_output_bytes=count,
                    pull_timeout=positive,
                ),
            )
        else:
            _fields(
                section,
                dict(
                    kind=lambda x: x == "github",
                    forks_plan=_text,
                    token_env=lambda x: _env(x) and x.upper() != ADMIN_ENV,
                ),
                dict(interval=positive, timeout=positive, first_wait=_amount),
            )
    return data


def credential_names(config):
    names = {config[role]["api_key_env"] for role in ("repair", "review", "triage") if config.get(role)}
    if config["outer"]["kind"] == "github":
        names.add(config["outer"]["token_env"])
    return names
