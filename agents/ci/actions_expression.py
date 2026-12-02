"""Evaluate the supported GitHub Actions expression syntax without executing workflow code."""

import math
import operator
import re
from string import Formatter

UNKNOWN, _TRUTHY, _FALSY = object(), object(), object()
_UNRESOLVED = (UNKNOWN, _TRUTHY, _FALSY)
_NUMBER = r"-?(?:0[xX][0-9a-fA-F]+|(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?)"
EXPRESSION_TOKEN = re.compile(r"'(?:[^']|'')*'|" + _NUMBER + r"|[a-zA-Z_][\w-]*|&&|\|\||==|!=|<=|>=|[<>!.,()[\]]|\S")
_COMPARE = {
    "==": operator.eq,
    "!=": operator.ne,
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
}
_LEVEL = {"||": 1, "&&": 2, "==": 3, "!=": 3, "<": 4, "<=": 4, ">": 4, ">=": 4}


class Partial(dict):
    """Unrecorded properties in this context have unknown values."""


class DisplayValue(str):
    """A matrix value recovered from a display name has lost its scalar type."""

    def alternatives(self):
        text = str(self)
        if text in ("true", "false"):
            return (text, text == "true")
        if not text:
            return ("", None)
        number = _number(text)
        return (text,) if math.isnan(number) else (text, number)


def scalar(value):
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (str, int, float)):
        return str(value)
    return UNKNOWN


def truth(value):
    if value is UNKNOWN:
        return UNKNOWN
    if isinstance(value, DisplayValue):
        options = {bool(option) for option in value.alternatives()}
        return options.pop() if len(options) == 1 else UNKNOWN
    if isinstance(value, (dict, list)):
        return True
    return value is not _FALSY and bool(value)


def _number(value):
    if value is None or value == "":
        return 0
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str) and re.fullmatch(_NUMBER, value.strip()):
        return int(value, 16) if "x" in value.lower() else float(value)
    return math.nan


def _compare(op, left, right):
    if left in _UNRESOLVED or right in _UNRESOLVED:
        return UNKNOWN
    if isinstance(left, DisplayValue) or isinstance(right, DisplayValue):
        options = {
            _compare(op, a, b)
            for a in (left.alternatives() if isinstance(left, DisplayValue) else (left,))
            for b in (right.alternatives() if isinstance(right, DisplayValue) else (right,))
        }
        return options.pop() if len(options) == 1 else UNKNOWN
    if isinstance(left, str) and isinstance(right, str):
        return _COMPARE[op](left.casefold(), right.casefold())
    if isinstance(left, (dict, list)) and type(left) is type(right):
        if left is right:
            return op in {"==", "<=", ">="}
        return op == "!="
    return _COMPARE[op](_number(left), _number(right))


def _binary(op, left, right):
    if op in _COMPARE:
        return _compare(op, left, right)
    test = truth(left)
    if test is UNKNOWN:
        # All outcomes can share a truth value even when their operand values differ.
        if op == "&&" and truth(right) is False:
            return _FALSY
        if op == "||" and truth(right) is True:
            return _TRUTHY
        return UNKNOWN
    return right if test == (op == "&&") else left


def _property(value, key):
    if value in _UNRESOLVED or key in _UNRESOLVED:
        return UNKNOWN
    if isinstance(value, dict) and isinstance(key, str):
        for name, item in value.items():
            if isinstance(name, str) and name.casefold() == key.casefold():
                # Archived env values can themselves contain unresolved expressions.
                return UNKNOWN if isinstance(item, str) and "${{" in item else item
        return UNKNOWN if isinstance(value, Partial) or getattr(value, "partial", False) else None
    if isinstance(value, list):
        index = _number(key)
        if 0 <= index < len(value) and int(index) == index:
            return value[int(index)]
    return None


def _function(name, args, before_failure):
    if not args and name in {"always", "success", "failure", "cancelled"}:
        return name in {"always", "success"} if before_failure else UNKNOWN
    if name == "contains" and len(args) == 2 and isinstance(args[0], list):
        matches = [_compare("==", item, args[1]) for item in args[0]]
        return True if True in matches else UNKNOWN if UNKNOWN in matches else False
    strings = [scalar(value) for value in args]
    if name == "format" and strings and isinstance(strings[0], str):
        parts = []
        for literal, field, spec, conv in Formatter().parse(strings[0]):
            parts.append(literal)
            if field is not None:
                if not field.isascii() or not field.isdigit() or spec or conv or int(field) >= len(strings) - 1:
                    return UNKNOWN
                replacement = strings[int(field) + 1]
                if replacement is UNKNOWN:
                    return UNKNOWN
                parts.append(replacement)
        return "".join(parts)
    if len(args) == 2 and UNKNOWN not in strings:
        left, right = (s.casefold() for s in strings)
        if name == "contains":
            return right in left
        if name == "startswith":
            return left.startswith(right)
        if name == "endswith":
            return left.endswith(right)
    return UNKNOWN


def evaluate(text, contexts, *, before_failure=False):
    tokens = iter(EXPRESSION_TOKEN.findall(text))
    token = next(tokens, "")

    def take(expected=None):
        nonlocal token
        if not token or expected is not None and token != expected:
            raise ValueError("Missing or unexpected expression token")
        previous, token = token, next(tokens, "")
        return previous

    def parse(level=1):
        head = take()
        if head == "!":
            value = truth(parse(5))
            value = UNKNOWN if value is UNKNOWN else not value
        elif head == "(":
            value = parse()
            take(")")
        elif head.startswith("'") and len(head) > 1:
            value = head[1:-1].replace("''", "'")
        elif re.fullmatch(_NUMBER, head):
            value = _number(head)
            if isinstance(value, float) and value.is_integer():
                value = int(value)
        elif re.fullmatch(r"[a-zA-Z_][\w-]*", head):
            name = head.casefold()
            if token == "(":
                take("(")
                args = [] if token == ")" else [parse()]
                while token == ",":
                    take(",")
                    args.append(parse())
                take(")")
                try:
                    value = _function(name, args, before_failure)
                except ValueError:
                    value = UNKNOWN
            else:
                value = contexts.get(name, {"true": True, "false": False, "null": None}.get(name, UNKNOWN))
        else:
            raise ValueError("Invalid expression operand")
        while token in (".", "["):
            if take() == ".":
                key = take()
                if not re.fullmatch(r"[a-zA-Z_][\w-]*", key):
                    raise ValueError("Invalid property name")
            else:
                key = parse()
                take("]")
            value = _property(value, key)
        while _LEVEL.get(token, 0) >= level:
            op = take()
            value = _binary(op, value, parse(_LEVEL[op] + 1))
        return value

    try:
        result = parse()
        return UNKNOWN if token else result
    except (ValueError, OverflowError, RecursionError):
        return UNKNOWN
