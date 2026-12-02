"""Resolve candidate job names from the archived workflow's YAML values."""

import re
from itertools import product

from .actions_expression import UNKNOWN as _UNKNOWN
from .actions_expression import DisplayValue, Partial, evaluate, truth
from .actions_expression import scalar as _scalar

DEFAULT_RUNNER_MAP = {"ubuntu-latest": "ubuntu-24.04"}
REPLAY_EVENT = "push"

# Quoted text may itself contain the closing braces (e.g. format templates).
EXPRESSION_PATTERN = re.compile(r"(\$\{\{(?:'(?:[^']|'')*'|[^'}]|}(?!}))*}})", re.S)


class _Matrix(dict):
    partial = False


def require_yaml():
    """Load the optional YAML dependency only for validity checks."""
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("Workflow job identity requires PyYAML. Install noema[ci].") from exc
    return yaml


def _static(value):
    if isinstance(value, dict):
        return all(isinstance(key, str) and _static(item) for key, item in value.items())
    if isinstance(value, list):
        return all(_static(item) for item in value)
    return (isinstance(value, str) and "${{" not in value) or type(value) in {int, float, bool, type(None)}


def _matrix_rows(strategy):
    if not isinstance(strategy, dict):
        return None
    if "matrix" not in strategy:
        return [({}, {})]
    matrix = strategy["matrix"]
    if not isinstance(matrix, dict) or not _static(matrix):
        return None
    axes = {key: values for key, values in matrix.items() if key not in {"include", "exclude"}}
    includes, excludes = matrix.get("include", []), matrix.get("exclude", [])
    if not all(
        isinstance(items, list) and all(isinstance(item, dict) for item in items) for items in (includes, excludes)
    ) or any(not isinstance(values, list) for values in axes.values()):
        return None

    def equal(left, right):
        return type(left) is type(right) and left == right

    originals = [dict(zip(axes, values)) for values in product(*axes.values())] if axes else []
    rows = [
        (original, dict(original))
        for original in originals
        if not any(
            all(key in original and equal(original[key], value) for key, value in rule.items()) for rule in excludes
        )
    ]
    added = []
    for item in includes:
        eligible = [
            merged
            for original, merged in rows
            if all(key not in original or equal(original[key], value) for key, value in item.items())
        ]
        if eligible:
            for merged in eligible:
                merged.update(item)
        else:
            added.append((item, item))
    return rows + added


def _contexts(matrix, env, runner_os, github):
    # Local Linux containers target x86-64; use /tmp for runner scratch and /opt/hostedtoolcache for tools.
    runner = Partial(os=runner_os, arch="X64", debug="", temp="/tmp", tool_cache="/opt/hostedtoolcache")
    if isinstance(env, dict):
        env = {k: _scalar(v) for k, v in env.items()}
    return dict(
        matrix=matrix if matrix is not None else _UNKNOWN,
        env=env,
        runner=runner if runner_os else _UNKNOWN,
        github=Partial(getattr(matrix, "github", {}) | (github or {})),
        strategy=getattr(matrix, "strategy", _UNKNOWN),
        secrets=Partial(github_token=""),
    )


def mapped_job_name(name, mapping):
    if not mapping:
        return name
    pattern = "|".join(re.escape(key) for key in sorted(mapping, key=len, reverse=True))
    return re.sub(
        r"(?<![\w.-])(?:" + pattern + r")(?![\w.-])", lambda match: mapping[match[0].casefold()], name, flags=re.I
    )


def normalize_job_name(name):
    # Compare display text after trimming outer whitespace on both sides. PyYAML
    # still decodes YAML block chomping and indentation before this comparison.
    return name.strip()


def _name_pattern(display, matrix, github=None):
    parts = EXPRESSION_PATTERN.split(normalize_job_name(display))
    literals = [parts[0]]
    for expression, literal in zip(parts[1::2], parts[2::2], strict=True):
        literals.extend((_scalar(evaluate(expression[3:-2], _contexts(matrix, _UNKNOWN, None, github))), literal))
    if _UNKNOWN not in literals:
        name = normalize_job_name("".join(literals))
        return re.escape(mapped_job_name(name, DEFAULT_RUNNER_MAP)), False
    return "".join(
        r"[\s\S]*" if value is _UNKNOWN else re.escape(mapped_job_name(value, DEFAULT_RUNNER_MAP)) for value in literals
    ), True


def _default_pattern(key, original, matrix, *, nested=False):
    # GitHub's default matrix job names use the job ID and the original axes.
    # Try the merged values as well for include-provided display suffixes.
    variants = set()
    for values in (original.values(), matrix.values()):
        parts = [
            _scalar(item)
            for value in values
            for item in (value.values() if nested and isinstance(value, dict) else [value])
        ]
        if _UNKNOWN not in parts:
            parts = [part for part in parts if part != ""]
            display = f"{key} ({', '.join(parts)})" if parts else key
            variants.add(re.escape(mapped_job_name(display, DEFAULT_RUNNER_MAP)))
    return "(?:" + "|".join(sorted(variants)) + ")" if variants else None


def job_name_candidates(names, workflow):
    """Return compatible job IDs, including unresolved candidates and repeated variants."""
    matches = _job_matches(names, parse_workflow(workflow))
    return {name: [(key, kind) for key, kind, _ in rows] for name, rows in matches.items()}


def parse_workflow(workflow, *, preserve_versions=False):
    yaml = require_yaml()
    loader = yaml.SafeLoader
    if preserve_versions:
        # Keep the spelling of unquoted Python versions such as 3.10.
        class VersionLoader(yaml.SafeLoader):
            pass

        VersionLoader.add_constructor("tag:yaml.org,2002:float", yaml.SafeLoader.construct_scalar)
        loader = VersionLoader
    try:
        return yaml.load(workflow, Loader=loader)
    except (yaml.YAMLError, ValueError, RecursionError):
        return None


def _job_matches(names, parsed, *, locating=False, github=None):
    result = {name: [] for name in names}
    jobs = parsed.get("jobs") if isinstance(parsed, dict) else None
    if not isinstance(jobs, dict):
        return result
    for key, job in jobs.items():
        if not isinstance(key, str) or not isinstance(job, dict):
            continue
        try:
            rows = _matrix_rows(job.get("strategy", {}))
        except RecursionError:
            rows = None
        display = job.get("name")
        if display is not None and not isinstance(display, str):
            for candidates in result.values():
                candidates.append((key, "possible", None))
            continue
        patterns = []
        for index, (original, matrix) in enumerate(rows if rows is not None else [({}, None)]):
            if locating and matrix is not None:
                matrix = _Matrix(matrix)
                if "matrix" in job.get("strategy", {}):
                    matrix.strategy = Partial({"job-index": index, "job-total": len(rows)})
            if display is None or "${{" not in display:
                label = normalize_job_name(display if display is not None else key)
                literal = re.escape(mapped_job_name(label, DEFAULT_RUNNER_MAP))
                pattern = _default_pattern(label, original, matrix, nested=locating) if matrix is not None else None
                uncertain = pattern is None
                if uncertain:
                    if display is not None and label:
                        # Matrix expansion may be unknown even when the declared name is fixed.
                        patterns.append((re.compile(literal), False, None))
                        pattern = literal + r" \([\s\S]*\)"
                    else:
                        pattern = literal + r"(?: \([\s\S]*\))?"
                elif display is not None:
                    pattern = "(?:" + literal + "|" + pattern + ")"
            else:
                pattern, uncertain = _name_pattern(display, matrix, github)
                uncertain |= rows is None
            patterns.append((re.compile(pattern), uncertain, matrix))
        for name, candidates in result.items():
            candidates.extend(
                (key, "possible" if uncertain else "exact", matrix)
                for pattern, uncertain, matrix in patterns
                if pattern.fullmatch(name)
            )
            if "uses" in job and any(re.match(pattern.pattern + r" / ", name) for pattern, _, _ in patterns):
                candidates.append((key, "possible", None))
    return result


def render_value(value, matrix, env, *, runner_os=None, github=None, inputs=_UNKNOWN):
    """Substitute known values, leaving unresolved expressions available for diagnostics."""
    contexts = _contexts(matrix, env, runner_os, github)
    contexts["inputs"] = inputs

    def replace(match):
        resolved = _scalar(evaluate(match[0][3:-2], contexts))
        return match[0] if resolved is _UNKNOWN else resolved

    return EXPRESSION_PATTERN.sub(replace, _scalar(value))


def evaluate_condition(expression, *, matrix, env, github=None, before_failure=True, inputs=_UNKNOWN):
    """Evaluate an archived step condition; None means the outcome depends on missing evidence."""
    if not isinstance(expression, str):
        return None if isinstance(expression, (dict, list)) else truth(expression)
    text = expression.strip()
    if EXPRESSION_PATTERN.fullmatch(text):
        text = text[3:-2]
    contexts = _contexts(matrix, env, "Linux", github)
    contexts["inputs"] = inputs
    result = truth(evaluate(text, contexts, before_failure=before_failure))
    return None if result is _UNKNOWN else result


def _infer_matrix(job, key, name):
    """Only capture spans with identical boundaries in the leftmost and rightmost alignments."""
    matrix = _Matrix()
    matrix.partial = True
    display = job.get("name", key)
    if not isinstance(display, str):
        return matrix
    parts = EXPRESSION_PATTERN.split(display.strip())
    if len(parts) == 1:
        strategy = job.get("strategy")
        axes = strategy.get("matrix") if isinstance(strategy, dict) else None
        if not isinstance(axes, dict) or not name.startswith(display + " (") or not name.endswith(")"):
            return matrix
        keys = [k for k in axes if k not in ("include", "exclude")]
        # An include-only row can use different keys or a different display order.
        includes = axes.get("include", [])
        if not isinstance(includes, list) or any(not isinstance(row, dict) or list(row) != keys for row in includes):
            return matrix
        values = name[len(display) + 2 : -1].split(", ")
        if len(keys) == len(values) and all(values):
            matrix.update(zip(keys, map(DisplayValue, values)))
        return matrix
    literals = parts[::2]
    if not name.startswith(literals[0]) or not name.endswith(literals[-1]):
        return matrix
    first, last = [0], [len(name) - len(literals[-1])]
    for i, delimiter in enumerate(literals[1:-1], 1):
        first.append(name.find(delimiter, first[-1] + len(literals[i - 1])))
    for delimiter in reversed(literals[1:-1]):
        last.append(name.rfind(delimiter, 0, last[-1]))
    last = [0, *reversed(last)]
    first.append(last[-1])
    if -1 in first or -1 in last or any(a > b for a, b in zip(first, last)):
        return matrix
    captures = {}
    for i, expr in enumerate(parts[1::2]):
        ref = re.fullmatch(r"matrix((?:\.[\w-]+|\['[\w-]+'\])+)", expr[3:-2].strip(), re.I)
        if ref and first[i : i + 2] == last[i : i + 2]:
            path = tuple(re.findall(r"[\w-]+", ref[1]))
            captures.setdefault(path, set()).add(name[first[i] + len(literals[i]) : first[i + 1]])
    for path, values in captures.items():
        target = matrix
        for field in path[:-1]:
            target = target.setdefault(field, Partial()) if isinstance(target, dict) else None
        if isinstance(target, dict) and len(values) == 1:
            target[path[-1]] = DisplayValue(next(iter(values)))
    return matrix


def _runner_blocker(runner, matrix):
    if isinstance(runner, str) and EXPRESSION_PATTERN.fullmatch(runner.strip()):
        runner = evaluate(runner.strip()[3:-2], _contexts(matrix, _UNKNOWN, None, None))
    if isinstance(runner, dict):
        runner = runner.get("labels", [])
    labels = [
        render_value(v, matrix, _UNKNOWN).lower()
        for v in (runner if isinstance(runner, list) else [runner])
        if isinstance(v, str)
    ]
    if any(re.fullmatch(r"linux|ubuntu-[\w.-]+", label) for label in labels):
        return None
    if any(re.fullmatch(r"windows(?:-[\w.-]+)?|macos(?:-[\w.-]+)?", label) for label in labels):
        return "runner not Linux"
    return "runner unknown"


def _env_map(value, matrix, env):
    if isinstance(value, str) and EXPRESSION_PATTERN.fullmatch(value.strip()):
        value = evaluate(value.strip()[3:-2], _contexts(matrix, env, "Linux", None))
    if isinstance(value, Partial) or getattr(value, "partial", False):
        return None
    return value if isinstance(value, dict) else None


def _step_scope(inherited, overrides, matrix):
    return inherited | {
        k: render_value(v, matrix, inherited, runner_os="Linux")
        for k, v in overrides.items()
        if _scalar(v) is not _UNKNOWN
    }


def _step_index(steps, recorded, matrix, env):
    names = []
    possible = []
    for step in steps:
        command = str(step.get("run") or step.get("uses") or "").strip()
        default = "Run " + command.split("\n", 1)[0]
        label = step.get("name", default)
        step_env = _env_map(step.get("env", {}), matrix, env)
        scope = _UNKNOWN if step_env is None else _step_scope(env, step_env, matrix)
        rendered = render_value(label, matrix, scope, runner_os="Linux").strip()
        labels = {str(label).strip(), rendered}
        if "name" not in step and "run" in step:
            command = render_value(step["run"], matrix, scope, runner_os="Linux")
            labels.add("Run " + command.strip().partition("\n")[0])
        names.append(labels)
        parts = EXPRESSION_PATTERN.split(rendered)
        possible.append(re.compile(r"[\s\S]*".join(map(re.escape, parts[::2]))) if len(parts) > 1 else None)
    for name in recorded:
        hits = [i for i, labels in enumerate(names) if name.strip() in labels]
        if len(hits) == 1 and not any(p and p.fullmatch(name.strip()) for i, p in enumerate(possible) if i != hits[0]):
            return hits[0]
    return None


def locate_failure(task, workflow):
    """Locate the first uniquely matched failed step in a Linux job."""
    parsed = parse_workflow(workflow, preserve_versions=True)
    failures = task.failed_jobs or [
        {"job_name": task.job_name or "", "steps": [task.step_name] if task.step_name else []}
    ]
    names = [mapped_job_name(normalize_job_name(f["job_name"]), DEFAULT_RUNNER_MAP) for f in failures]
    # The replay can run in a fork. Only the caller knows the executing repository.
    github = {
        k: v
        for k, v in (
            ("sha", getattr(task, "failed_sha", None)),
            ("workflow", (parsed or {}).get("name") if isinstance(parsed, dict) else None),
        )
        if v is not None
    }
    if "workflow" not in github and getattr(task, "workflow_path", None):
        github["workflow"] = task.workflow_path
    matches = _job_matches(names, parsed, locating=True, github=github)
    reasons = []
    for name, failure in zip(names, failures):
        candidates = matches[name]
        if len({key for key, _, _ in candidates}) != 1:
            reasons.append("job not located")
            continue
        key, _, matrix = candidates[0]
        job = parsed["jobs"][key]
        if "uses" in job:
            reasons.append("reusable workflow job")
            continue
        if matrix is None or len(candidates) != 1:
            matrix = _infer_matrix(job, key, normalize_job_name(failure["job_name"]))
            if all(row is not None for _, _, row in candidates):
                # Ambiguous static rows only establish values common to every row.
                rows = [row for _, _, row in candidates]
                matrix.clear()
                matrix.update(
                    {k: v for k, v in rows[0].items() if all(k in r and repr(r[k]) == repr(v) for r in rows[1:])}
                )
        matrix.github = dict(github, job=key)
        if blocker := _runner_blocker(job.get("runs-on"), matrix):
            reasons.append(blocker)
            continue
        root_env = _env_map(parsed.get("env", {}), matrix, {})
        job_env = _env_map(job.get("env", {}), matrix, root_env)
        if root_env is None or job_env is None:
            reasons.append("unresolved expression: " + str(parsed.get("env") if root_env is None else job.get("env")))
            continue
        env = _step_scope(_step_scope({}, root_env, matrix), job_env, matrix)
        steps = job.get("steps", [])
        index = _step_index(steps, failure["steps"], matrix, env)
        if index is not None:
            # The environment adapter consumes mappings, including whole-object matrix substitutions.
            steps = list(steps)
            for i, step in enumerate(steps[: index + 1]):
                if "env" in step and not isinstance(step["env"], dict):
                    mapping = _env_map(step["env"], matrix, env)
                    if mapping is not None:
                        steps[i] = dict(step, env=mapping)
            return dict(
                workflow=dict(parsed, env=root_env),
                job=dict(job, env=job_env, steps=steps),
                matrix=matrix,
                step_index=index,
                blockers=[],
            )
        reasons.append("step not located")
    return dict(blockers=list(dict.fromkeys(reasons)) or ["job not located"])
