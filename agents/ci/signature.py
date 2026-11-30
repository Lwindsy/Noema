"""Build failure signatures while retaining the original values in message order."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class SignatureRule:
    """Replace the match with a placeholder. Capture group one can exclude surrounding quotes."""

    pattern: re.Pattern
    placeholder: str


_PATH = r"(?:[A-Za-z]:[\\/]|\.{0,2}/|[\w.-]+[\\/])"
_COMMON = (
    SignatureRule(re.compile(r"""["'](""" + _PATH + r"""[^"'\n]+)["']"""), "<PATH>"),
    SignatureRule(re.compile(r"""["']([\w.-]+\.(?:pyi?|toml|json|ya?ml|ini|cfg|txt|whl))["']"""), "<PATH>"),
    SignatureRule(re.compile(r"(?<!\w)" + _PATH + r"[\w./\\@~+-]+"), "<PATH>"),
    SignatureRule(re.compile(r"(?<![\w.])[\w-]+\.(?:pyi?|toml|json|ya?ml|ini|cfg|txt|whl)\b"), "<PATH>"),
    SignatureRule(re.compile(r"\b0[xX][0-9a-fA-F]+\b"), "<ADDR>"),
    SignatureRule(re.compile(r"(?<![\w.])v?\d+(?:\.\d+)+(?:[-+]?(?:a|b|rc|post|dev)\d+)?\b"), "<VER>"),
    SignatureRule(re.compile(r"\b\d+\b"), "<N>"),
    SignatureRule(re.compile(r"""['"\x60]([A-Za-z_][\w-]*(?:\.[\w-]+)*)['"\x60]"""), "<NAME>"),
)


def failure_signature(tool: str, error_type: str, message: str,
                      rules: tuple[SignatureRule, ...] = ()) -> tuple[str, list[str]]:
    matches = []
    for priority, rule in enumerate((*_COMMON, *rules)):
        for match in rule.pattern.finditer(message):
            value = match[1] if match.lastindex else match[0]
            matches.append((match.start(), priority, match.end(), rule.placeholder, value))
    parts = []
    variables = []
    cursor = 0
    for start, _, end, placeholder, value in sorted(matches):
        if start >= cursor:
            parts.extend((message[cursor:start], placeholder))
            variables.append(value)
            cursor = end
    parts.append(message[cursor:])
    return f"{tool}::{error_type}::{''.join(parts)}", variables
