"""Resolve candidate job names from the archived workflow's YAML values."""

from itertools import product
import re

from .outer_loop import DEFAULT_RUNNER_MAP
from .pilot import _mapped_job_name


_EXPRESSION = re.compile(r"(\$\{\{.*?\}\})", re.S)
_MATRIX_KEY = r"matrix\.([\w-]+(?:\.[\w-]+)*)"
_REFERENCE = re.compile(_MATRIX_KEY)
_STRING = r"'((?:[^']|'')*)'"
_CHOICE = re.compile(_MATRIX_KEY + r"(?:\s*==\s*" + _STRING + r")?\s*&&\s*(.+?)\s*\|\|\s*(.+)")
_FORMAT = re.compile(r"format\(\s*" + _STRING + r"\s*,\s*" + _MATRIX_KEY + r"\s*\)")
_UNKNOWN = object()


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
    if not all(isinstance(items, list) and all(isinstance(item, dict) for item in items)
               for items in (includes, excludes)) or any(not isinstance(values, list) for values in axes.values()):
        return None

    def equal(left, right):
        return type(left) is type(right) and left == right

    originals = [dict(zip(axes, values)) for values in product(*axes.values())] if axes else []
    rows = [(original, dict(original)) for original in originals if not any(
        all(key in original and equal(original[key], value) for key, value in rule.items()) for rule in excludes
    )]
    added = []
    for item in includes:
        eligible = [merged for original, merged in rows if all(
            key not in original or equal(original[key], value) for key, value in item.items()
        )]
        if eligible:
            for merged in eligible:
                merged.update(item)
        else:
            added.append((item, item))
    return rows + added


def _lookup(matrix, key):
    if matrix is None:
        return _UNKNOWN
    value = matrix
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            # GitHub dereferences a missing property to an empty string.
            return None
        value = value[part]
    return value


def _scalar(value):
    if isinstance(value, bool):
        return str(value).lower()
    if value is None:
        return ""
    if isinstance(value, (str, int, float)):
        return str(value)
    return _UNKNOWN


def _term(expression, matrix):
    if ref := _REFERENCE.fullmatch(expression):
        return _lookup(matrix, ref[1])
    if literal := re.fullmatch(_STRING, expression):
        return literal[1].replace("''", "'")
    if format_call := _FORMAT.fullmatch(expression):
        template = format_call[1].replace("''", "'")
        argument = _scalar(_lookup(matrix, format_call[2]))
        if argument is not _UNKNOWN and re.fullmatch(r"(?:[^{}]|\{0\})+", template):
            return template.replace("{0}", argument)
    return _UNKNOWN


def _render(expression, matrix):
    if choice := _CHOICE.fullmatch(expression):
        key, expected, if_true, if_false = choice.groups()
        value = _lookup(matrix, key)
        if expected is not None:
            if not isinstance(value, str):
                return _UNKNOWN
            condition = value.casefold() == expected.replace("''", "'").casefold()
        elif value is None or type(value) in {str, int, float, bool}:
            condition = bool(value)
        else:
            return _UNKNOWN
        if condition:
            result = _term(if_true.strip(), matrix)
            if _scalar(result) is _UNKNOWN or result:
                return result
        return _term(if_false.strip(), matrix)
    return _term(expression, matrix)


def normalize_job_name(name):
    # Compare display text after trimming outer whitespace on both sides. PyYAML
    # still decodes YAML block chomping and indentation before this comparison.
    return name.strip()


def _name_pattern(display, matrix):
    parts = _EXPRESSION.split(normalize_job_name(display))
    literals = [parts[0]]
    for expression, literal in zip(parts[1::2], parts[2::2], strict=True):
        literals.extend((_scalar(_render(expression[3:-2].strip(), matrix)), literal))
    if _UNKNOWN not in literals:
        name = normalize_job_name("".join(literals))
        return re.escape(_mapped_job_name(name, DEFAULT_RUNNER_MAP)), False
    return "".join(r"[\s\S]*" if value is _UNKNOWN else re.escape(_mapped_job_name(value, DEFAULT_RUNNER_MAP))
                   for value in literals), True


def _default_pattern(key, original, matrix):
    # GitHub's default matrix job names use the job ID and the original axes.
    # Try the merged values as well for include-provided display suffixes.
    variants = set()
    for values in (original.values(), matrix.values()):
        parts = [_scalar(value) for value in values]
        if _UNKNOWN not in parts:
            parts = [part for part in parts if part != ""]
            display = f"{key} ({', '.join(parts)})" if parts else key
            variants.add(re.escape(_mapped_job_name(display, DEFAULT_RUNNER_MAP)))
    return "(?:" + "|".join(sorted(variants)) + ")" if variants else None


def job_name_candidates(names, workflow):
    """Return compatible job IDs, including unresolved candidates and repeated variants."""
    yaml = require_yaml()
    result = {name: [] for name in names}
    try:
        parsed = yaml.safe_load(workflow)
    except (yaml.YAMLError, ValueError, RecursionError):
        parsed = None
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
                candidates.append((key, "possible"))
            continue
        patterns = []
        for original, matrix in rows if rows is not None else [({}, None)]:
            if display is None or "${{" not in display:
                label = normalize_job_name(display if display is not None else key)
                literal = re.escape(_mapped_job_name(label, DEFAULT_RUNNER_MAP))
                pattern = _default_pattern(label, original, matrix) if matrix is not None else None
                uncertain = pattern is None
                if uncertain:
                    if display is not None and label:
                        # Matrix expansion may be unknown even when the declared name is fixed.
                        patterns.append((re.compile(literal), False))
                        pattern = literal + r" \([\s\S]*\)"
                    else:
                        pattern = literal + r"(?: \([\s\S]*\))?"
                elif display is not None:
                    pattern = "(?:" + literal + "|" + pattern + ")"
            else:
                pattern, uncertain = _name_pattern(display, matrix)
                uncertain |= rows is None
            patterns.append((re.compile(pattern), uncertain))
        for name, candidates in result.items():
            matches = [uncertain for pattern, uncertain in patterns if pattern.fullmatch(name)]
            candidates.extend((key, "possible" if uncertain else "exact") for uncertain in matches)
            if "uses" in job and any(re.match(pattern.pattern + r" / ", name) for pattern, _ in patterns):
                candidates.append((key, "possible"))
    return result
