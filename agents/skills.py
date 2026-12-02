# Skill runtime entry: load SKILL.md, retrieve candidates, build invocation prompts, and wrap creation and evolution.
# User-level skills win name collisions during discovery; clear caches after successful edits or pruning to avoid stale content.
# Retrieval supplies suggestions and identity references; a matching skill's full instructions are not automatically mandatory.

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .frontmatter import parse_frontmatter
from .skill_evolution import (
    create_skill_file,
    evolve_skill_file,
    format_skill_stats,
    record_online_skill_provenance,
    record_skill_feedback,
    record_skill_invocation,
    record_skill_usage_judgments,
)


# Store skill metadata, content, source, and directory for retrieval, manual invocation, and fork execution.
@dataclass
class SkillDefinition:
    # Unified in-memory skill representation parsed from SKILL.md frontmatter and content.
    name: str
    description: str
    when_to_use: str | None = None
    allowed_tools: list[str] | None = None
    user_invocable: bool = True
    context: str = "inline"  # "inline" or "fork"
    prompt_template: str = ""
    source: str = "project"  # "project" or "user"
    skill_dir: str = ""


# Scan skills on first access, then reuse the cache; changes require a restart or reset.
_cached_skills: list[SkillDefinition] | None = None


# Resolve the named skill's prompt and execution constraints, recording an explicit invocation event.
def execute_skill(skill_name: str, args: object) -> dict | None:
    # Skill tool entry: find a skill by name and return its resolved prompt and execution configuration.
    skill = get_skill_by_name(skill_name)
    if not skill:
        return None

    record_skill_invocation(
        skill_name=skill.name,
        source=skill.source,
        context=skill.context,
        args=args,
    )

    return {
        "prompt": resolve_skill_prompt(skill, args),
        "allowed_tools": skill.allowed_tools,
        "context": skill.context,
        "source": skill.source,
        "skill_dir": skill.skill_dir,
    }


# Substitute user arguments and skill-directory placeholders while preserving the rest of the template.
def resolve_skill_prompt(skill: SkillDefinition, args: object) -> str:
    import re

    prompt = skill.prompt_template
    # SKILL.md content can reference user arguments with $ARGUMENTS or ${ARGUMENTS}.
    prompt = re.sub(r"\$ARGUMENTS|\$\{ARGUMENTS\}", str(args or ""), prompt)
    # Allow skills to reference their own directory, such as sibling references/scripts files.
    prompt = prompt.replace("${CLAUDE_SKILL_DIR}", skill.skill_dir)
    return prompt


# Look up the parsed name exactly using the discovery cache instead of rereading disk.
def get_skill_by_name(skill_name: str) -> SkillDefinition | None:
    # Find a skill by its frontmatter name, falling back to its directory name.
    for s in discover_skills():
        if s.name == skill_name:
            return s
    return None


# Load user skills before project skills, retain user versions on collision, and cache results in-process.
def discover_skills() -> list[SkillDefinition]:
    global _cached_skills
    if _cached_skills is not None:
        return _cached_skills

    skills: dict[str, SkillDefinition] = {}
    # Highest priority: user skills at ~/.noema/skills/<name>/SKILL.md.
    user_dir = Path.home() / ".noema" / "skills"
    _load_skills_from_dir(user_dir, "user", skills)
    # Lower priority: project skills at <cwd>/.noema/skills/<name>/SKILL.md.
    project_dir = Path.cwd() / ".noema" / "skills"
    _load_skills_from_dir(project_dir, "project", skills, overwrite=False)

    _cached_skills = list(skills.values())
    return _cached_skills


# Recognize only SKILL.md in child directories; overwrite determines whether same-name definitions can be replaced.
def _load_skills_from_dir(
    base_dir: Path, source: str, skills: dict[str, SkillDefinition], overwrite: bool = True
) -> None:
    # Load directory-based skills, not individual files such as .noema/skills/foo.md.
    if not base_dir.is_dir():
        return
    for entry in base_dir.iterdir():
        if not entry.is_dir():
            continue
        # The filename must be SKILL.md with matching case.
        skill_file = entry / "SKILL.md"
        if not skill_file.exists():
            continue
        skill = _parse_skill_file(skill_file, source, str(entry))
        if skill:
            # Project loading uses overwrite=False so it cannot replace same-name user skills.
            if not overwrite and skill.name in skills:
                continue
            skills[skill.name] = skill


# Convert simple frontmatter into runtime configuration; return None on failure so one bad skill does not block discovery.
def _parse_skill_file(file_path: Path, source: str, skill_dir: str) -> SkillDefinition:
    try:
        # SKILL.md consists of frontmatter configuration and Markdown instructions.
        raw = file_path.read_text(encoding="utf-8")
        result = parse_frontmatter(raw)
        meta = result.meta

        # Default name to the directory, user-invocable to true, and context to inline.
        name = meta.get("name") or file_path.parent.name or "unknown"
        user_invocable = meta.get("user-invocable", "true") != "false"
        context = "fork" if meta.get("context") == "fork" else "inline"

        allowed_tools: list[str] | None = None
        if "allowed-tools" in meta:
            raw_tools = meta["allowed-tools"]
            # allowed-tools accepts a JSON array string or comma-separated text.
            if raw_tools.startswith("["):
                try:
                    allowed_tools = json.loads(raw_tools)
                except Exception:
                    allowed_tools = [s.strip() for s in raw_tools.strip("[]").split(",")]
            else:
                allowed_tools = [s.strip() for s in raw_tools.split(",")]

        return SkillDefinition(
            name=name,
            description=meta.get("description", ""),
            when_to_use=meta.get("when_to_use") or meta.get("when-to-use"),
            allowed_tools=allowed_tools,
            user_invocable=user_invocable,
            context=context,
            prompt_template=result.body,
            source=source,
            skill_dir=skill_dir,
        )

    except Exception:
        return None


# Build the system prompt from catalog summaries and invocation conventions without loading every skill's full instructions.
def build_skill_descriptions() -> str:
    # Include loaded skills in the system prompt so the model knows what is available.
    skills = discover_skills()

    lines = ["# Available Skills", ""]
    if not skills:
        lines.append("(No skills are currently registered.)")
        lines.append("")
    # Skills with user_invocable=True are primarily invoked manually using /<name>.
    invocable = [s for s in skills if s.user_invocable]
    # Skills with user_invocable=False are automatic candidates; the model uses when_to_use to decide whether to call the skill tool.
    auto_only = [s for s in skills if not s.user_invocable]

    if invocable:
        lines.append("User-invocable skills (user types /<name> to invoke):")
        for s in invocable:
            lines.append(f"- **/{s.name}**: {s.description}")
            if s.when_to_use:
                lines.append(f"  When to use: {s.when_to_use}")
        lines.append("")

    if auto_only:
        lines.append("Auto-invocable skills:")
        lines.append(
            "When the user's request matches a skill's When to use, call the `skill` tool with that skill name before continuing. Do not ask the user to invoke it manually."
        )
        for s in auto_only:
            lines.append(f"- **{s.name}**: {s.description}")
            if s.when_to_use:
                lines.append(f"  When to use: {s.when_to_use}")
        lines.append("")

    lines.append("To invoke a skill programmatically, use the `skill` tool with the skill name and optional arguments.")
    lines.append("")
    lines.append("# Skill Evolution")
    lines.append(
        "Noema has an online skill evolution loop after each assistant response. Do not create or evolve skills during normal task execution unless the user explicitly asks for manual skill maintenance."
    )
    lines.append(
        "If manual maintenance is explicitly requested, call `skill_evolve` only for durable reusable feedback on an existing skill, and call `skill_create` only when no suitable existing skill exists."
    )
    lines.append(
        "Never create or evolve skills from one-off task content, private secrets, temporary project facts, or assistant-only guesses."
    )
    return "\n".join(lines)


_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]{1,2}")
_STOP_TOKENS = {
    "请帮",
    "帮我",
    "我做",
    "做一",
    "一次",
    "一下",
    "这个",
    "那个",
    "一个",
    "用户",
    "问题",
    "回答",
    "生成",
    "使用",
    "需要",
}


# Generate deduplicated search terms with simple English plural expansion, adjacent Chinese bigrams, and stop-word filtering.
def _tokens(text: str) -> set[str]:
    raw = str(text or "").lower().replace("_", " ").replace("-", " ")
    found = {m.group(0) for m in _TOKEN_RE.finditer(raw)}
    expanded = set(found)
    for token in found:
        if len(token) > 3 and token.endswith("s"):
            expanded.add(token[:-1])
    found = expanded
    cjk = re.findall(r"[\u4e00-\u9fff]+", raw)
    for chunk in cjk:
        if len(chunk) >= 2:
            found.update(chunk[i : i + 2] for i in range(len(chunk) - 1))
    return {x for x in found if x.strip() and x not in _STOP_TOKENS}


# Keep repeated terms for frequency counts, serving a different retrieval purpose from deduplicated term sets.
def _token_list(text: str) -> list[str]:
    raw = str(text or "").lower().replace("_", " ").replace("-", " ")
    tokens = [m.group(0) for m in _TOKEN_RE.finditer(raw)]
    for chunk in re.findall(r"[\u4e00-\u9fff]+", raw):
        if len(chunk) >= 2:
            tokens.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
    expanded: list[str] = []
    for token in tokens:
        if not token.strip() or token in _STOP_TOKENS:
            continue
        expanded.append(token)
        if len(token) > 3 and token.endswith("s"):
            expanded.append(token[:-1])
    return expanded


# Combine the name, description, triggers, and partial instructions into compact searchable text.
def _skill_search_text(skill: SkillDefinition) -> str:
    return "\n".join(
        [
            skill.name,
            skill.description,
            skill.when_to_use or "",
            skill.prompt_template[:4000],
        ]
    )


# Rank using BM25-style term frequency, inverse document frequency, and length normalization; scores estimate local relevance only.
# Weight repeated metadata to emphasize names and triggers, then return top hits above the threshold.
def retrieve_relevant_skills(
    query: str,
    *,
    limit: int = 3,
    min_score: float = 0.08,
) -> list[dict[str, Any]]:
    query_terms = _token_list(query)
    query_tokens = set(query_terms)
    if not query_tokens:
        return []

    docs: list[tuple[SkillDefinition, list[str]]] = []
    document_frequency: Counter[str] = Counter()
    for skill in discover_skills():
        meta_terms = _token_list("\n".join([skill.name, skill.description, skill.when_to_use or ""]))
        body_terms = _token_list(skill.prompt_template[:2500])
        # Count name, description, and trigger terms three times so catalog identity influences ranking more than long instructions.
        terms = (meta_terms * 3) + body_terms
        if not terms:
            continue
        docs.append((skill, terms))
        # IDF needs the number of documents containing a term; repeated terms within one skill are not separate documents.
        document_frequency.update(set(terms))
    if not docs:
        return []

    avg_doc_len = sum(len(terms) for _, terms in docs) / max(1, len(docs))
    doc_count = len(docs)
    # k1 controls term-frequency saturation and b controls length penalties, reducing the advantage of longer skills.
    k1 = 1.4
    b = 0.75
    hits: list[dict[str, Any]] = []
    for skill, terms in docs:
        term_counts = Counter(terms)
        overlap = query_tokens & set(term_counts)
        if not overlap:
            continue
        raw_score = 0.0
        doc_len = max(1, len(terms))
        for token in overlap:
            tf = term_counts[token]
            idf = math.log(1 + (doc_count - document_frequency[token] + 0.5) / (document_frequency[token] + 0.5))
            denom = tf + k1 * (1 - b + b * doc_len / max(1.0, avg_doc_len))
            raw_score += idf * (tf * (k1 + 1)) / max(denom, 0.0001)
        name_bonus = 0.15 if skill.name.lower() in str(query or "").lower() else 0.0
        # Scale and cap raw relevance scores for local ranking and threshold filtering; they are not calibrated probabilities.
        score = min(1.0, (raw_score / max(3.0, len(query_tokens))) + name_bonus)
        if score < float(min_score):
            continue
        hits.append(
            {
                "score": float(score),
                "name": skill.name,
                "description": skill.description,
                "when_to_use": skill.when_to_use or "",
                "source": skill.source,
                "context": skill.context,
                "user_invocable": bool(skill.user_invocable),
                "skill_dir": skill.skill_dir,
            }
        )

    hits.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
    return hits[: max(1, int(limit or 1))]


# Wrap hit summaries as optional retrieval hints and return the first hit and full list for usage tracking.
def format_retrieved_skill_context(query: str, *, limit: int = 3) -> tuple[str, dict[str, Any] | None]:
    hits = retrieve_relevant_skills(query, limit=limit)
    if not hits:
        return "", None
    lines = [
        "<retrieved_skills>",
        "These skills were retrieved for the current user request. Use a skill only if it directly matches the user's intent; otherwise ignore this block.",
    ]
    for idx, hit in enumerate(hits, start=1):
        lines.append(
            f"{idx}. {hit['name']} (score={float(hit['score']):.3f}, source={hit['source']}): {hit['description']}"
        )
        if hit.get("when_to_use"):
            lines.append(f"   When to use: {hit['when_to_use']}")
    lines.append("</retrieved_skills>")
    top = dict(hits[0])
    # The first hit provides identity for maintenance; all_hits supports relevance and usage evaluation after the response.
    top["all_hits"] = hits
    return "\n".join(lines), top


# Invalidate discovery so creation, evolution, and pruning are reflected by rereading disk.
def reset_skill_cache() -> None:
    # Use for tests or runtime refreshes; normal users can generally restart the program.
    global _cached_skills
    _cached_skills = None


# Prefer the loaded skill's directory when persisting changes; invalidate its old runtime definition after success.
def evolve_skill(
    skill_name: str,
    lesson: str,
    rationale: str = "",
    target: str = "active",
    instructions: str = "",
    description: str = "",
    when_to_use: str = "",
    tags: list[str] | None = None,
) -> dict:
    skill = get_skill_by_name(skill_name)
    result = evolve_skill_file(
        skill_name=skill_name,
        lesson=lesson,
        rationale=rationale,
        target=target,
        active_dir=skill.skill_dir if skill else "",
        instructions=instructions,
        description=description,
        when_to_use=when_to_use,
        tags=tags,
    )
    if result.get("ok"):
        reset_skill_cache()
    return result


# Pass arguments to persistence and make successfully created skills immediately available for later retrieval.
def create_skill(
    name: str,
    description: str,
    instructions: str,
    when_to_use: str = "",
    target: str = "project",
    context: str = "inline",
    user_invocable: bool = False,
    allowed_tools: object = None,
    evidence: str = "",
    actor: str = "agent",
    tags: list[str] | None = None,
) -> dict:
    result = create_skill_file(
        name=name,
        description=description,
        instructions=instructions,
        when_to_use=when_to_use,
        target=target,
        context=context,
        user_invocable=user_invocable,
        allowed_tools=allowed_tools,
        evidence=evidence,
        actor=actor,
        tags=tags,
    )
    if result.get("ok"):
        reset_skill_cache()
    return result


# Pass online-learning input, identity references, maintenance decisions, and errors to the persistence audit layer.
def record_online_provenance(
    *,
    action: str,
    skill_name: str = "",
    result: dict[str, Any] | None = None,
    messages: list[dict[str, Any]] | None = None,
    retrieved_reference: dict[str, Any] | None = None,
    decision: dict[str, Any] | None = None,
    error: str = "",
) -> None:
    record_online_skill_provenance(
        action=action,
        skill_name=skill_name,
        result=result,
        messages=messages,
        retrieved_reference=retrieved_reference,
        decision=decision,
        error=error,
    )


# Record explicit user ratings separately from automatic model judgments of actual usage.
def record_feedback(skill_name: str, rating: str, note: str = "") -> None:
    record_skill_feedback(skill_name=skill_name, rating=rating, note=note)


# Provide combined lifecycle statistics for the REPL.
def skill_stats() -> str:
    return format_skill_stats()


# Update usage statistics; if a skill is archived, clear the cache to remove its unavailable definition.
def record_usage_judgments(judgments: list[dict[str, Any]]) -> dict[str, Any]:
    result = record_skill_usage_judgments(judgments)
    if result.get("pruned"):
        reset_skill_cache()
    return result
