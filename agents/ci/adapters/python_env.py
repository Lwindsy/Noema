"""Derive a Python reproduction specification from a located workflow failure."""

import re
import shlex
from pathlib import Path

from ..repro.docker import DEFAULT_IMAGE, WORKDIR
from ..workflow.actions_expression import EXPRESSION_TOKEN, Partial
from ..workflow.job_identity import EXPRESSION_PATTERN, REPLAY_EVENT, evaluate_condition, parse_workflow, render_value
from .python_policy import tomllib

_SKIP = {
    "actions/checkout",  # The failure checkout is already mounted.
    "actions/cache",  # Start with a cold dependency cache.
    "actions/cache/restore",  # A cold run restores no cache entries.
    "actions/cache/save",  # Saving a cache affects future jobs only.
    "actions/upload-artifact",  # Publishing a copy does not install anything.
}
_UV_CACHE = set(
    """enable-cache cache-dependency-glob restore-cache save-cache cache-suffix cache-local-path
                   prune-cache cache-python ignore-nothing-to-cache""".split()
)
_PIP = "python -m pip install "


def _inside(repo, relative):
    root = Path(repo).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("path outside checkout")
    return path


def _toml(repo, relative):
    if repo is None or not (path := _inside(repo, relative)).is_file():
        return {}
    if tomllib is None:
        raise ValueError("TOML version discovery unavailable")
    with path.open("rb") as stream:
        return tomllib.load(stream)


def _install(package, version):
    if version and version != "latest":
        if re.fullmatch(r"\d+(?:\.\d+)+(?:[ab]|rc)?\d*", version):
            version = "==" + version
        elif not re.fullmatch(r"(?:(?:==|~=|!=|[<>]=?)\s*\d[\w.*-]*\s*,?\s*)+", version):
            raise ValueError("unsupported version: " + version)
        package += version
    return _PIP + "--upgrade " + shlex.quote(package)


def _uv(inputs, repo):
    directory = inputs.pop("working-directory", ".") or "."
    if directory == WORKDIR or directory.startswith(WORKDIR + "/"):
        directory = directory[len(WORKDIR) :].lstrip("/") or "."
    if Path(directory).is_absolute() or ".." in Path(directory).parts:
        raise ValueError("unsupported input: working-directory")
    versions = inputs.pop("version", "")
    python = inputs.pop("python-version", "")
    if inputs.pop("activate-environment", "false").lower() != "false":
        raise ValueError("unsupported input: activate-environment")
    if inputs:
        raise ValueError("unsupported input: " + ", ".join(sorted(inputs)))
    if not versions:
        relative = Path(directory)
        if repo is not None and _inside(repo, relative / "uv.toml").is_file():
            settings = _toml(repo, relative / "uv.toml")
        else:
            settings = _toml(repo, relative / "pyproject.toml").get("tool", {}).get("uv", {})
        versions = settings.get("required-version", "")
    return _install("uv", versions), directory, python


def _black(inputs, ref, repo):
    if inputs["use_pyproject"] != "false" or inputs["output-file"]:
        raise ValueError("unsupported input: " + ("output-file" if inputs["output-file"] else "use_pyproject"))
    version = inputs["version"]
    package = "black[colorama,jupyter]" if inputs["jupyter"] == "true" else "black[colorama]"
    if version or re.fullmatch(r"\d+\.\d+\.\d+", ref):
        install = _install(package, version or ref)
    else:
        install = _PIP + shlex.quote(f"{package} @ git+https://github.com/psf/black.git@{ref}")
    args = inputs["black_args"] or (inputs["options"] + " " + inputs["src"])
    return [install], shlex.join(["black", *shlex.split(args)])


def _ruff(inputs, ref, repo):
    src = inputs["src"].split()
    if any(re.search(r"[*?\[\]]", path) for path in src):
        raise ValueError("unsupported input: src glob")
    version = inputs["version"]
    if not version and repo is not None and src:
        path = _inside(repo, src[0])
        root = Path(repo).resolve()
        while path.is_relative_to(root):
            project = _inside(root, path / "pyproject.toml")
            if project.is_file():
                data = _toml(root, project.relative_to(root))
                deps = data.get("project", {})
                groups = [
                    deps.get("dependencies", []),
                    *deps.get("optional-dependencies", {}).values(),
                    *data.get("dependency-groups", {}).values(),
                ]
                poetry = data.get("tool", {}).get("poetry", {})
                for group in [poetry, *poetry.get("group", {}).values()]:
                    constraint = group.get("dependencies", {}).get("ruff")
                    if isinstance(constraint, str):
                        groups.append(["ruff " + constraint])
                version = next(
                    (
                        s[4:].strip()
                        for group in groups
                        for s in group
                        if isinstance(s, str) and re.match(r"^ruff(?=[\s=~!<>^])", s, re.I)
                    ),
                    "",
                )
                break
            path = path.parent
    return [_install("ruff", version)], shlex.join(["ruff", *inputs["args"].split(), *src])


_SPELL_OPTIONS = dict(
    builtin="--builtin",
    config="--config",
    exclude_file="--exclude-file",
    ignore_words_file="--ignore-words",
    ignore_words_list="--ignore-words-list",
    uri_ignore_words_list="--uri-ignore-words-list",
    skip="--skip",
)


def _codespell(inputs, ref, repo):
    url = f"https://raw.githubusercontent.com/codespell-project/actions-codespell/{ref}/requirements.txt"
    args = ["codespell", "--count"]
    for key in ("check_filenames", "check_hidden"):
        if inputs[key]:
            args.append("--" + key.replace("_", "-"))
    for key, flag in _SPELL_OPTIONS.items():
        if inputs[key]:
            args.extend([flag, inputs[key]])
    command = shlex.join(args)
    if inputs["path"]:
        command = "targets=" + shlex.quote(inputs["path"]) + "; " + command + " $targets"
    return [_PIP + "-r " + shlex.quote(url)], command


def _typos(inputs, ref, repo):
    if not re.fullmatch(r"v\d+\.\d+\.\d+", ref):
        raise ValueError("typos release tag required")
    url = f"https://github.com/crate-ci/typos/releases/download/{ref}/typos-{ref}-$(uname -m)-unknown-linux-musl.tar.gz"
    install = (
        f'archive=$(mktemp) && curl -fsSL "{url}" -o "$archive" && mkdir -p "$HOME/.local/bin"'
        ' && tar -xzf "$archive" -C "$HOME/.local/bin" ./typos && rm "$archive"'
    )
    args = []
    for key in ("isolated", "write_changes"):
        if inputs[key] == "true":
            args.append("--" + key.replace("_", "-"))
    if inputs["config"]:
        args.extend(["--config", inputs["config"]])
    command = ("typos $targets " + shlex.join(args)).rstrip()
    run = "targets=" + shlex.quote(inputs["files"] or ".") + "; " + command
    if inputs["write_changes"] == "true":
        run += " --format json >/dev/null || true\n" + command
    return [install], run


def _pre_commit_hooks(inputs):
    hooks = ["pre-commit", "install-hooks"]
    words = shlex.split(inputs["extra_args"])
    for i, word in enumerate(words):
        if word in ("-c", "--config") and i + 1 < len(words):
            hooks.extend(["--config", words[i + 1]])
        elif word.startswith("--config="):
            hooks.extend(["--config", word.partition("=")[2]])
    return shlex.join(hooks)


# A command sequence ends with the offline check. Version-dependent actions build their plan from the ref.
_CHECKS = {
    "pre-commit/action": (
        dict(extra_args="--all-files"),
        (
            _PIP + "pre-commit",
            _pre_commit_hooks,
            lambda inputs: "pre-commit run --show-diff-on-failure --color=always " + inputs["extra_args"],
        ),
    ),
    "psf/black": (
        {
            "options": "--check --diff",
            "src": ".",
            "version": "",
            "jupyter": "false",
            "black_args": "",
            "use_pyproject": "false",
            "output-file": "",
            "summary": "true",
        },
        _black,
    ),
    "astral-sh/ruff-action": (dict(args="check", src=".", version=""), _ruff),
    "codespell-project/actions-codespell": (
        dict.fromkeys([*_SPELL_OPTIONS, "check_filenames", "check_hidden", "path"], ""),
        _codespell,
    ),
    "crate-ci/typos": (dict(files=".", isolated="false", write_changes="false", config=""), _typos),
}


def _composite(repo, uses):
    if repo is None:
        raise FileNotFoundError
    for filename in ("action.yml", "action.yaml"):
        path = _inside(repo, Path(uses) / filename)
        if path.is_file():
            action = parse_workflow(path.read_text(encoding="utf-8"), preserve_versions=True)
            runs = action.get("runs") if isinstance(action, dict) else None
            if not isinstance(runs, dict) or runs.get("using") != "composite":
                raise ValueError("not a composite action")
            return action.get("inputs", {}), runs["steps"]
    raise FileNotFoundError


def _shell_command(shell, command):
    if shell in ("", "sh"):
        return command
    if shell == "bash":
        return "bash --noprofile --norc -eo pipefail -c " + shlex.quote(command)
    if re.fullmatch(r"(?:bash|sh)(?:\s+(?:-[elux]+|--noprofile|--norc|-o\s+pipefail))*\s+\{0\}", shell):
        prefix = shlex.join(shell.split()[:-1])
        return (
            """script=$(mktemp) && trap 'rm -f "$script"' EXIT && printf '%s\\n' """
            + shlex.quote(command)
            + f' > "$script" && {prefix} "$script"'
        )
    raise ValueError(f"unsupported shell: {shell}")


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
    spec = dict(
        image=DEFAULT_IMAGE,
        setup=[],
        env={},
        repro_command="",
        repro_env={},
        repro_working_directory=None,
        pypi_wayback=None,
        blockers=blockers,
        notes=[],
    )
    if blockers:
        return spec
    job, matrix = workflow["job"], workflow["matrix"]
    root, end = workflow["workflow"], workflow["step_index"]

    # Replay pushes a branch. Keep unobserved push payload fields unknown.
    github = dict(
        workspace=WORKDIR,
        event_name=REPLAY_EVENT,
        ref_type="branch",
        head_ref="",
        base_ref="",
        event=Partial(pull_request=None, inputs=None),
    )

    def private_secrets(expression):
        tokens = EXPRESSION_TOKEN.findall(expression)
        for i, token in enumerate(tokens):
            if token.lower() != "secrets" or (i and tokens[i - 1] == "."):
                continue
            tail = tokens[i + 1 : i + 4]
            if len(tail) >= 2 and tail[0] == ".":
                key = tail[1]
            elif len(tail) == 3 and tail[0] == "[" and tail[2] == "]" and tail[1].startswith("'"):
                key = tail[1][1:-1]
            else:
                continue
            if re.fullmatch(r"[\w-]+", key) and key.upper() != "GITHUB_TOKEN":
                yield key

    def step_context(bindings):
        if bindings is None:
            return dict(github=github, inputs={})
        inputs, action_path = bindings
        return dict(github=dict(github, action_path=action_path), inputs=inputs)

    def resolve(value, env, *, version=False, bindings=None):
        if isinstance(value, dict):
            return {k: resolve(v, env, bindings=bindings) for k, v in value.items()}
        if isinstance(value, list):
            return [resolve(v, env, bindings=bindings) for v in value]
        text = render_value(value, matrix, env, runner_os="Linux", **step_context(bindings))
        for expression in EXPRESSION_PATTERN.findall(text):
            secrets = list(private_secrets(expression))
            if secrets:
                blockers.extend(f"secret: {s}" for s in secrets)
            elif not version:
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
    exports = {}

    def expand(step, observed_failure, inherited, bindings, depth):
        scope = env | exports | inherited
        if "if" in step and not observed_failure:
            expr = step["if"]
            active = evaluate_condition(expr, matrix=matrix, env=scope, **step_context(bindings))
            if active is not True:
                if active is not False:
                    blockers.append("conditional step")
                    blockers.extend(f"secret: {s}" for s in private_secrets(str(expr)))
                return
        uses = step.get("uses", "")
        action = uses.partition("@")[0].lower()
        step_env = step.get("env", {})
        if not isinstance(step_env, dict):
            blockers.append("unresolved expression: " + str(step_env))
            return
        if not observed_failure and action in _SKIP:
            return
        scoped = inherited | resolve(step_env, scope, bindings=bindings)
        overrides = exports | scoped
        scope = env | overrides
        if uses.startswith("./"):
            label = f"{'failed' if observed_failure else 'setup'} action: {uses}"
            try:
                if depth >= 8:
                    raise ValueError("composite depth limit")
                declared, steps = _composite(repo, uses)
                if not isinstance(steps, list) or not all(isinstance(s, dict) for s in steps):
                    raise ValueError("invalid composite steps")
                values = {k: v.get("default", "") for k, v in declared.items()}
                values.update(step.get("with", {}))
                nested = resolve(values, scope, bindings=bindings), WORKDIR + "/" + Path(uses).as_posix()
                for child in steps:
                    yield from expand(child, False, scoped, nested, depth + 1)
            except FileNotFoundError:
                blockers.append(label)
            except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
                blockers.append(f"{label} ({exc})")
            return

        # Conditions in later leaves must see exports before the final reproduction leaf is inferred.
        if action == "astral-sh/setup-uv":
            python = resolve(step.get("with", {}).get("python-version", ""), scope, bindings=bindings)
            if python:
                exports["UV_PYTHON"] = python
        yield step, scope, overrides, bindings

    def process(leaf, failed):
        step, scope, overrides, bindings = leaf

        def field(value):
            return resolve(value, scope, bindings=bindings)

        def setup(command, directory=None):
            name = field(step["name"]) if "name" in step else "Run " + command.partition("\n")[0]
            spec["setup"].append(dict(name=name, run=command, working_directory=directory, env=overrides))

        uses = step.get("uses", "")
        action, _, ref = uses.partition("@")
        action = action.lower()
        for key, value in step.items():
            if key not in {"with", "env", "if", "run", "working-directory", "shell"}:
                field(value)
        inputs = dict(step.get("with", {}))
        if action == "actions/setup-python" and not failed:
            versions.add(resolve(inputs.pop("python-version", ""), scope, version=True, bindings=bindings).strip())
            field(inputs)
            return
        if uses:
            label = f"{'failed' if failed else 'setup'} action: {uses}"
            try:
                if action == "astral-sh/setup-uv" and not failed:
                    install, directory, python = _uv(
                        field({k: v for k, v in inputs.items() if k not in _UV_CACHE}), repo
                    )
                    setup(install, directory if directory != "." else None)
                    if python:
                        versions.add(python.strip())
                    return
                if failed and action in _CHECKS:
                    supported, translate = _CHECKS[action]
                    unknown = inputs.keys() - supported.keys()
                    if unknown:
                        raise ValueError("unsupported input: " + ", ".join(sorted(unknown)))
                    if not re.fullmatch(r"[\w./-]+", ref):
                        raise ValueError("unsupported action ref")
                    values = supported | field(inputs)
                    if callable(translate):
                        installs, command = translate(values, ref, repo)
                    else:
                        *installs, command = [item(values) if callable(item) else item for item in translate]
                    for install in installs:
                        setup(install)
                    spec.update(repro_command=command, repro_env=overrides)
                    return
                field(inputs)
            except FileNotFoundError:
                pass
            except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError) as exc:
                label += f" ({exc})"
            blockers.append(label)
            return
        run_defaults = defaults if bindings is None else {}
        shell = field(step.get("shell", run_defaults.get("shell", "")))
        try:
            command = _shell_command(shell, field(step["run"]))
        except ValueError as exc:
            blockers.append(str(exc))
            return
        directory = step.get("working-directory", run_defaults.get("working-directory"))
        directory = field(directory) if directory is not None else None
        if failed:
            spec.update(repro_command=command, repro_env=overrides, repro_working_directory=directory)
        else:
            setup(command, directory)

    for i, step in enumerate(job["steps"][: end + 1]):
        failed = i == end
        leaves = list(expand(step, failed, {}, None, 0))
        if failed and step.get("uses", "").startswith("./"):
            if leaves:
                spec["notes"].append(f"Inferred reproduction from the last executable step of {step['uses']}.")
            elif not blockers:
                blockers.append(f"failed action: {step['uses']} (no executable composite step)")
        for index, leaf in enumerate(leaves):
            process(leaf, failed and index == len(leaves) - 1)
    if len(versions) == 1 and re.fullmatch(r"\d+\.\d+(?:\.\d+)?", version := versions.pop()):
        spec["image"] = f"python:{version}"
    else:
        spec["notes"].append(f"No unique exact setup-python version; using {DEFAULT_IMAGE}.")
    spec["blockers"] = list(dict.fromkeys(blockers))
    return spec
