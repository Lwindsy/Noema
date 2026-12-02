# Shared lightweight frontmatter reader/writer for memory, skills, and custom agents.
# Handle only single-line key: value entries between --- delimiters, without full YAML, nested values, or multiline scalars.
# Values remain strings when read; callers convert booleans, tool lists, and other types.

"""Shared YAML frontmatter parser for memory and skills files.
Handles simple `key: value` pairs between `---` delimiters."""

from dataclasses import dataclass, field


# Return metadata separately from Markdown content; each instance gets an independent default metadata dictionary.
@dataclass
class FrontmatterResult:
    meta: dict[str, str] = field(default_factory=dict)
    body: str = ""


# Parse metadata only with complete opening and closing delimiters; otherwise retain the entire text as content.
def parse_frontmatter(content: str) -> FrontmatterResult:
    lines = content.split("\n")
    if not lines or lines[0].strip() != "---":
        return FrontmatterResult(body=content)

    end_idx = -1
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx == -1:
        return FrontmatterResult(body=content)

    meta: dict[str, str] = {}
    for i in range(1, end_idx):
        # Split only at the first colon, preserving later colons; do not infer JSON, quoting, or boolean types.
        colon_idx = lines[i].find(":")
        if colon_idx == -1:
            continue
        key = lines[i][:colon_idx].strip()
        value = lines[i][colon_idx + 1 :].strip()
        if key:
            meta[key] = value

    body = "\n".join(lines[end_idx + 1 :]).strip()
    return FrontmatterResult(meta=meta, body=body)


# Serialize string metadata into a simple frontmatter block and append content, without YAML escaping or type inference.
def format_frontmatter(meta: dict[str, str], body: str) -> str:
    lines = ["---"]
    for key, value in meta.items():
        lines.append(f"{key}: {value}")
    lines.append("---")
    lines.append("")
    lines.append(body)
    return "\n".join(lines)
