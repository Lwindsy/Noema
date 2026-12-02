"""Experiment-local CI skills with JSON-valued frontmatter and a verbatim Markdown body."""

import json
import re
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path

from agents.frontmatter import format_frontmatter, parse_frontmatter

from ..environment.workspace import invalid_windows_path
from ..fileio import atomic_write
from ..github.github_api import component, repository
from ..locks import directory_lock

_COLLECTIONS = {"variables", "helped_repos", "stats", "provenance", "forbidden"}


def _instant(text: str) -> datetime:
    value = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    if value.utcoffset() is None:
        raise ValueError("Skill timestamps require an explicit time zone")
    return value


@dataclass
class Skill:
    name: str
    description: str
    signature: str
    variables: list[str]
    language: str
    repo: str
    available_from: str
    provenance: list[dict]
    forbidden: list[str]
    verify: str
    body: str
    scope: str = "repo"
    status: str = "candidate"
    helped_repos: list[str] = field(default_factory=list)
    global_from: str | None = None
    stats: dict[str, int] = field(default_factory=lambda: dict(retrieved=0, applied=0, succeeded=0))

    def __post_init__(self):
        _instant(self.available_from)
        if self.status not in {"candidate", "active", "retired"} or self.scope not in {"repo", "global"}:
            raise ValueError("Invalid skill status or scope")
        if (self.scope == "global") != (self.global_from is not None):
            raise ValueError("Only a global skill has a promotion time")
        if self.global_from is not None:
            _instant(self.global_from)
        repos = {}
        for repo in [self.repo, *self.helped_repos]:
            repos.setdefault(repository(repo).casefold(), repo)
        self.helped_repos = list(repos.values())


class SkillStore:
    """Keep one arm's skills in its own directory, with atomic files and serialized writers."""

    def __init__(self, root: Path, layered: bool):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.layered = layered

    def _inside(self, filename):
        path = self.root / filename
        if path.resolve() != path:
            raise ValueError("Unexpected link in the skill store")
        return path

    def _path(self, name):
        component(name)
        if invalid_windows_path(name):
            raise ValueError("Invalid skill filename")
        return self._inside(name + ".md")

    def _save(self, skill):
        fields = asdict(skill)
        body = fields.pop("body")
        meta = {k: json.dumps(v, ensure_ascii=False, allow_nan=False) for k, v in fields.items()}
        atomic_write(self._path(skill.name), format_frontmatter(meta, body).encode("utf-8"))
        return skill

    def add(self, skill: Skill) -> Skill:
        with directory_lock(self._inside(".store.lock")):
            if self._path(skill.name).exists():
                raise FileExistsError(skill.name)
            return self._save(skill)

    def get(self, name: str) -> Skill:
        raw = self._path(name).read_bytes().decode("utf-8")
        # The shared parser strips the body. Remove only the format's separator here.
        header, body = re.split(r"\r?\n---\r?\n(?:\r?\n)?", raw, maxsplit=1)
        meta = parse_frontmatter(header + "\n---").meta
        # Also accept ordinary unquoted text scalars in hand-written frontmatter.
        data = {k: json.loads(v) if k in _COLLECTIONS or v.startswith('"') else v for k, v in meta.items()}
        if data.get("global_from") in ("", "null"):
            data["global_from"] = None
        skill = Skill(**data, body=body)
        if skill.name != name:
            raise ValueError("Skill name does not match its filename")
        return skill

    def list_all(self) -> list[Skill]:
        return [self.get(path.stem) for path in sorted(self._inside("").glob("*.md"))]

    @staticmethod
    def _revision(skill, fields, *, expected=None, status=None, stats=None):
        if expected is not None and skill != expected:
            raise ValueError("Skill changed during maintenance")
        if fields.keys() - {"description", "body", "forbidden", "verify", "provenance"}:
            raise TypeError("Only skill content and provenance can be revised")
        return replace(
            skill, status=skill.status if status is None else status, stats=skill.stats | (stats or {}), **fields
        )

    def update(
        self,
        name: str,
        *,
        status: str | None = None,
        stats: dict[str, int] | None = None,
        expected: Skill | None = None,
        **fields,
    ) -> Skill:
        """Revise content, provenance, status or individual counters."""
        with directory_lock(self._inside(".store.lock")):
            return self._save(self._revision(self.get(name), fields, expected=expected, status=status, stats=stats))

    def visible(self, repo: str, before: str) -> list[Skill]:
        boundary = _instant(before)
        repository(repo)
        return [
            s
            for s in self.list_all()
            if s.status != "retired"
            and _instant(s.available_from) < boundary
            and (
                s.repo.casefold() == repo.casefold()
                or self.layered
                and s.scope == "global"
                and _instant(s.global_from) < boundary
            )
        ]

    def record_helped(
        self,
        name: str,
        repo: str,
        at: str,
        *,
        expected: Skill | None = None,
        status: str | None = None,
        stats: dict[str, int] | None = None,
        **fields,
    ) -> Skill:
        """Publish the revision, independent evidence and first promotion in one replacement."""
        _instant(at)
        with directory_lock(self._inside(".store.lock")):
            skill = self._revision(self.get(name), fields, expected=expected, status=status, stats=stats)
            updated = replace(skill, helped_repos=[*skill.helped_repos, repo])
            if self.layered and updated.scope == "repo" and len(updated.helped_repos) >= 2:
                updated = replace(updated, scope="global", global_from=at)
            return self._save(updated)
