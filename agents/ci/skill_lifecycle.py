"""Attribute one completed repair to its injected skills."""

from dataclasses import replace

from .skill_store import SkillStore


def _advance(skill, applied, succeeded, promote_after, retire_after):
    stats = skill.stats.copy()
    stats["retrieved"] += 1
    stats["applied"] += int(applied)
    stats["succeeded"] += int(succeeded)
    status = skill.status
    if succeeded and status == "candidate" and stats["succeeded"] >= promote_after:
        status = "active"
    elif applied and not succeeded and stats["applied"] - stats["succeeded"] >= retire_after:
        status = "retired"
    return replace(skill, stats=stats, status=status)


def update_lifecycle(store: SkillStore, skills_injected, skills_used, verdict, repo, t_fail, *,
                     usage_judgment=None, promote_after=1, retire_after=3):
    """Apply one observation per injected name. An optional judge(name, declared) overrides attribution.

    The declared argument is True or False for a completed finish and None for a missing finish.
    """
    if min(promote_after, retire_after) < 1:
        raise ValueError("Lifecycle thresholds must be positive")
    declared = None if skills_used is None else set(skills_used)
    changes = []
    for name in dict.fromkeys(skills_injected):
        used = None if declared is None else name in declared
        applied = used is not False
        if verdict == "error":
            applied = False
        elif usage_judgment is not None:
            applied = bool(usage_judgment(name, used))
        succeeded = applied and verdict == "fixed"

        def advance(skill):
            updated = _advance(skill, applied, succeeded, promote_after, retire_after)
            if updated.status != skill.status:
                changes.append(dict(name=skill.name, before=skill.status, after=updated.status))
            return updated

        if succeeded:
            store.record_helped(name, repo, t_fail, transform=advance)
        else:
            store.modify(name, advance)
    return changes
