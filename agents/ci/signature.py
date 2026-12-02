"""Build failure signatures while retaining the original values in message order."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class SignatureRule:
    """Replace the match with a placeholder. Capture group one can exclude surrounding quotes."""

    pattern: re.Pattern
    placeholder: str


_PATH = r"(?:[A-Za-z]:[\\/]|\.{0,2}/|[\w.-]+[\\/])"
_FILENAME = r"[\w.-]+\.(?:pyi?|toml|json|ya?ml|ini|cfg|txt|whl)"
_QUOTED = re.compile(
    r"""(?<!\w)(?i:br|rb|fr|rf|[rubf])?(?P<single>'(?:\\.|[^'\\\n])*')"""
    r"""|"(?:\\.|[^"\\\n])*"|\x60(?:\\.|[^\x60\\\n])*\x60"""
)
_NAME = re.compile(r"[A-Za-z_][\w-]*(?:\.[\w-]+)*")
_COMMON = (
    SignatureRule(re.compile(r"(?<!\w)" + _PATH + r"[\w./\\@~+-]+"), "<PATH>"),
    SignatureRule(re.compile(r"(?<![\w.])" + _FILENAME + r"\b"), "<PATH>"),
    SignatureRule(re.compile(r"\b0[xX][0-9a-fA-F]+\b"), "<ADDR>"),
    SignatureRule(
        re.compile(
            r"(?<![\w.])v?\d+(?:\.\d+)+(?:[-.]?(?:a|b|rc|post|dev)\d+)?"
            r"(?:\+[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*)?\b"
        ),
        "<VER>",
    ),
    SignatureRule(re.compile(r"\b\d+\b"), "<N>"),
)


def failure_signature(
    tool: str, error_type: str, message: str, rules: tuple[SignatureRule, ...] = ()
) -> tuple[str, list[str]]:
    """Build a single-line lookup key and its variables from the first diagnostic line."""
    message = next(iter(message.splitlines()), "")
    matches = []
    for match in _QUOTED.finditer(message):
        start = match.start("single") if match["single"] is not None else match.start()
        value = message[start + 1 : match.end() - 1]
        if (
            re.match(r"[A-Za-z]:[\\/]", value)
            or re.match(_PATH + r"(?=[\w.~@+-])", value)
            or re.fullmatch(_FILENAME, value)
        ):
            placeholder = "<PATH>"
        elif _NAME.fullmatch(value):
            placeholder = "<NAME>"
        else:
            placeholder = "<STR>"
        matches.append((start, -1, match.end(), placeholder, value))
    for priority, rule in enumerate((*_COMMON, *rules)):
        for match in rule.pattern.finditer(message):
            value = match[1] if match.lastindex else match[0]
            matches.append((match.start(), priority, match.end(), rule.placeholder, value))
    parts = []
    variables = []
    cursor = 0
    previous = None
    for start, _, end, placeholder, value in sorted(matches):
        if start >= cursor:
            separator = message[cursor:start]
            if previous != placeholder or separator.strip() != ",":
                parts.extend((separator, placeholder))
            variables.append(value)
            cursor = end
            previous = placeholder
    parts.append(message[cursor:])
    key = f"{tool}::{error_type}::{''.join(parts)}"
    return " ".join(key.splitlines()), variables
