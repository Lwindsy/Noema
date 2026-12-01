"""Remove credentials from CI evidence without retaining their original values."""

from collections import Counter
import re


_PATH_IN_LINE = re.compile(r"(?P<public></[A-Za-z][\w:-]*>|/v1/[a-z_]+(?:/[a-z_]+)*/?"
                           r"""(?=$|\s|[.,;:'")\]]+(?=\s|$)))|"""
                           r"(?:[A-Za-z]:[\\/]|\\\\|(?<![\w/.~-])/(?!/)).*")


def omit_host_paths(text):
    return _PATH_IN_LINE.sub(lambda m: m["public"] or "[host path omitted]", text)


_PEM = re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----[\s\S]*?"
                  r"(?:-----END (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|\Z)")
_CREDENTIAL = re.compile(
    r"\b(?:"
    r"(?P<authorization>[Aa](?i:uthorization:[ \t]*(?:Basic|Bearer|token)[ \t]+)[A-Za-z0-9._~+/=-]+)"
    r"|(?P<url>https?://(?!\[REDACTED:url\]@)[^/@:\s]+:[^/@\s]+@)"
    r"|(?P<github>(?:gh[pousr]_|github_pat_)[a-zA-Z0-9_]{16,})"
    r"|(?P<api_key>(?<!-)sk-(?:ant-)?[A-Za-z0-9_-]{20,})"
    r"|(?P<pypi>pypi-[A-Za-z0-9_-]{32,})"
    r"|(?P<npm>npm_[A-Za-z0-9]{36}(?!\w))"
    r"|(?P<gitlab>glpat-[A-Za-z0-9_-]{20,})"
    r"|(?P<aws>AKIA[A-Z0-9]{16}\b)"
    r"|(?P<slack>xox[a-z]-[a-zA-Z0-9-]{8,}))"
)


def redact_pem_blocks(text: str) -> tuple[str, int]:
    return _PEM.subn("[REDACTED:pem]", text)


def clean_fields(value, clean):
    if isinstance(value, str):
        return clean(value)
    if isinstance(value, list):
        return [clean_fields(v, clean) for v in value]
    if isinstance(value, dict):
        return {clean(k): clean_fields(v, clean) for k, v in value.items()}
    return value


def redact_text(text: str) -> tuple[str, dict[str, int]]:
    """Return sanitized text and substitution counts by credential kind."""
    counts = Counter()
    text, pem_count = redact_pem_blocks(text)
    if pem_count:
        counts["pem"] = pem_count

    def replace(match):
        kind = match.lastgroup
        counts[kind] += 1
        marker = f"[REDACTED:{kind}]"
        if kind == "url":
            return match[0].partition("://")[0] + "://" + marker + "@"
        return marker

    return _CREDENTIAL.sub(replace, text), dict(counts)
