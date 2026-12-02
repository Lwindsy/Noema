"""Chronological skill selection and recoverable post-repair updates for one replay arm."""

import asyncio
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from agents.agent import Agent
from .dossier_render import primary_error
from .fix_flow import _usage
from .fix_state import _write
from .pilot import _artifact
from .skill_learn import _gate as learning_gate, learn_skill
from .skill_lifecycle import update_lifecycle
from .skill_retrieve import retrieve_skills
from .skill_store import Skill, SkillStore


def save(path, value):
    _write(path, (json.dumps(value, ensure_ascii=True, allow_nan=False) + "\n").encode())


def read(path):
    return json.loads(path.read_bytes())


def skill_repo(task, config):
    """Repository identity for skill evidence. Checkout and outer CI use the original task."""
    return task.repo


def _call(role, clean, operation, *args, **kwargs):
    """Use a separate, lazily opened repair-role transport and meter for each skill step."""
    agent = None

    async def query(system, user):
        nonlocal agent
        if agent is None:
            openai = role["protocol"] == "openai"
            key = os.getenv(role["api_key_env"])
            if not key:
                raise ValueError("Missing configured repair credential")
            agent = Agent(model=role["model"], api_key=key,
                          api_base=role["api_base"] if openai else None,
                          anthropic_base_url=None if openai else role["api_base"],
                          reasoning_effort=role.get("reasoning_effort"), custom_system_prompt=system,
                          is_sub_agent=True, retry_requests=False, enable_mcp=False)
        return clean(await agent._build_side_query(max_tokens=2200)(system, clean(user)))

    def snapshot():
        if agent is None:
            return _usage()
        return dict(input_tokens=agent.total_input_tokens, output_tokens=agent.total_output_tokens,
                    cache_read_tokens=agent.total_cache_read_tokens, cache_write_tokens=agent.total_cache_write_tokens,
                    cost_usd=agent._get_current_cost_usd())

    async def invoke():
        try:
            return await operation(*args, side_query=query, usage_snapshot=snapshot, **kwargs)
        finally:
            if agent is not None:
                await (agent._openai_client if agent.use_openai else agent._anthropic_client).close()
    return asyncio.run(invoke())


def _records(store):
    return {s.name: asdict(s) for s in store.list_all()}


def _store(run, config):
    return SkillStore(_artifact(run, "", "skills", ""), config["arm"] == "layered-skill")


def _materialize(store, records):
    for fields in records.values():
        store._save(Skill(**fields))


def select(task, config, out, dossier, clean):
    run = out.parent.parent
    store = _store(run, config)
    # Equal-time failures see the same pre-cohort bodies, counters and visibility.
    clock = run / ".skill-view.json"
    view = read(clock) if clock.exists() else {}
    with TemporaryDirectory(dir=out) as tmp:
        if view.get("failed_at") == task.failed_at:
            store = SkillStore(tmp, store.layered)
            _materialize(store, view["skills"])
        else:
            save(clock, dict(failed_at=task.failed_at, skills=_records(store)))
        error = primary_error(dossier.get("errors", [])) or {}
        options = {k: config["skills"][k] for k in ("top_k", "max_selected", "max_chars")}
        found = _call(config["repair"], clean, retrieve_skills, store, skill_repo(task, config), task.failed_at,
                      dossier.get("signature") or "", dossier.get("variables", []), error.get("message", ""), **options)
    save(out / "skill_selection.json", dict(skill_candidates=found.candidates, skills_injected=found.skills_injected,
                                           selection_reason=found.reason, selection_usage=found.usage))
    return found


def _charge(result, usage):
    total = result["usage"]
    skills = total.setdefault("skills", _usage())
    for k, v in usage.items():
        skills[k] = skills.get(k, 0) + v
        total[k] = total.get(k, 0) + v


def checkpoint(result, out):
    result.setdefault("shared_from", None)
    result.setdefault("skills_injected", [])
    if result["arm"] != "no-skill":
        selection = out / "skill_selection.json"
        result.update(read(selection) if selection.exists() else {})
        _charge(result, result.get("selection_usage", {}))
        result["skill_updates_complete"] = False
    save(out / "result.json", result)
    return result


def _transitions(before, after):
    events = []
    for name, skill in after.items():
        old = before.get(name, {})
        for field, event in (("status", {"active": "promote", "retired": "retire"}), ("scope", {"global": "global"})):
            if skill[field] != old.get(field) and skill[field] in event:
                events.append(dict(event=event[skill[field]], skill=name, source_repo=skill["repo"]))
    return events


def _prepare_update(task, config, out, result, store, clean):
    task = replace(task, repo=skill_repo(task, config))
    names = result["skills_injected"]
    events = [dict(event="retrieve", candidates=result.get("skill_candidates", []), reason=result.get("selection_reason", "not_run")),
              dict(event="inject", skills=names, skills_used=result.get("skills_used", []),
                   finish_called=result.get("finish_called"), verdict=result["verdict"])]
    before = _records(store)
    with TemporaryDirectory(dir=out) as tmp:
        stage = SkillStore(tmp, store.layered)
        _materialize(stage, before)
        used = before
        if names:
            settings = config["skills"]
            declared = result["skills_used"] if result["finish_called"] else None
            update_lifecycle(stage, names, declared, result["verdict"], task.repo, task.failed_at,
                             promote_after=settings["promote_after"], retire_after=settings["retire_after"])
            used = _records(stage)
            events.extend(_transitions(before, used))
        source = (_artifact(Path(config["skills"]["base_run"]), "tasks", task.id, "")
                  if result["shared_from"] else out)
        minimum = config["learning"]["ci_passes"]
        reason = learning_gate(result, minimum, True)
        if not reason:
            state = read(source / "state.json")
            learned = _call(config["repair"], clean, learn_skill, stage, task, result, state["dossier"],
                            state["hypotheses"], (source / "patch.diff").read_bytes(),
                            min_ci_passes=minimum, baseline_reproduced=True)
        else:
            learned = dict(learned=False, action="none", name=None, reason=reason, usage=_usage())
        after = _records(stage)
    events.append(dict(event=learned["action"] if learned["learned"] else "not_learned", skill=learned["name"],
                       action=learned["action"], reason=learned["reason"]))
    events.extend(_transitions(used, after))
    changed = {k: s for k, s in after.items() if s != before.get(k)}
    return dict(skills=changed, events=[dict(task_id=task.id, repo=task.repo, failed_at=task.failed_at, **e) for e in events],
                usage=learned["usage"])


def complete(task, config, out, clean):
    """Redo durable after-images after a crash. Only a complete task releases the next task."""
    result = read(out / "result.json")
    if result["skill_updates_complete"]:
        return result
    run = out.parent.parent
    store = _store(run, config)
    journal = out / "skill_update.json"
    if not journal.exists():
        save(journal, _prepare_update(task, config, out, result, store, clean))
    update = read(journal)
    _materialize(store, update["skills"])
    log = run / "skill_events.jsonl"
    prior = log.read_bytes() if log.exists() else b""
    if not any(json.loads(line)["task_id"] == task.id for line in prior.splitlines()):
        _write(log, prior + b"".join((json.dumps(e) + "\n").encode() for e in update["events"]))
    _charge(result, update["usage"])
    result["skill_updates_complete"] = True
    save(out / "result.json", result)
    return result
