"""Chronological skill selection and recoverable post-repair updates for one replay arm."""

import asyncio
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from agents.agent import Agent

from ..diagnosis.dossier_render import primary_error
from ..fileio import artifact_path, atomic_write
from ..github.eval_forks import fork_target, validated_plan
from ..github.github_api import DEFAULT_ORG
from ..repair.fix_flow import empty_usage
from .skill_learn import learn_skill, learning_gate
from .skill_lifecycle import update_lifecycle
from .skill_retrieve import Retrieval, retrieve_skills, selected_lookup
from .skill_store import Skill, SkillStore


def save(path, value):
    atomic_write(path, (json.dumps(value, ensure_ascii=True, allow_nan=False) + "\n").encode())


def read(path):
    return json.loads(path.read_bytes())


def skill_repo(task, config):
    """Repository identity for skill evidence. Checkout and outer CI use the original task."""
    if config["skills"]["repo_identity"] == "task":
        return task.repo
    if config["outer"]["kind"] != "github":
        raise ValueError("eval_repo identity requires an outer forks_plan")
    plan = read(Path(config["outer"]["forks_plan"]))
    target = fork_target(task, validated_plan(plan, DEFAULT_ORG))
    if target is None:
        raise ValueError("No evaluation fork configured for this task.")
    return target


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
            agent = Agent(
                model=role["model"],
                api_key=key,
                api_base=role["api_base"] if openai else None,
                anthropic_base_url=None if openai else role["api_base"],
                reasoning_effort=role.get("reasoning_effort"),
                custom_system_prompt=system,
                is_sub_agent=True,
                retry_requests=True,
                enable_mcp=False,
            )
        return clean(await agent._build_side_query(max_tokens=2200)(system, clean(user)))

    def snapshot():
        if agent is None:
            return empty_usage()
        return dict(
            input_tokens=agent.total_input_tokens,
            output_tokens=agent.total_output_tokens,
            cache_read_tokens=agent.total_cache_read_tokens,
            cache_write_tokens=agent.total_cache_write_tokens,
            cost_usd=agent._get_current_cost_usd(),
        )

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
    return SkillStore(artifact_path(run, "", "skills", ""), config["arm"] == "layered-skill")


def _materialize(store, records):
    for fields in records.values():
        store._save(Skill(**fields))


def _cohort(store, run, when):
    # Equal-time failures see the same pre-cohort bodies, counters and visibility.
    clock = run / ".skill-view.json"
    view = read(clock) if clock.exists() else {}
    if view.get("failed_at") == when:
        return view["skills"]
    save(clock, dict(failed_at=when, skills=_records(store)))
    return None


def saved_selection(out):
    path = out / "skill_selection.json"
    saved = read(path) if path.is_file() else {}
    return saved if "skills_selected" in saved else None


def restore_selection(saved):
    names = saved["skills_selected"]
    texts = saved["skill_texts"]
    if set(texts) != set(names):
        raise ValueError("Completed skill selection is missing its injection context")
    return Retrieval(
        [tuple(candidate) for candidate in saved["skill_candidates"]],
        names,
        saved["skills_text"],
        saved["selection_usage"],
        saved["selection_reason"],
        selected_lookup(texts),
    )


def select(task, config, out, dossier, clean):
    start = monotonic()
    selection = out / "skill_selection.json"
    repo = skill_repo(task, config)
    run = out.parent.parent
    store = _store(run, config)
    view = _cohort(store, run, task.failed_at)
    save(selection, dict(selection_started=start))
    with TemporaryDirectory(dir=out) as tmp:
        if view is not None:
            store = SkillStore(tmp, store.layered)
            _materialize(store, view)
        error = primary_error(dossier.get("errors", [])) or {}
        options = {k: config["skills"][k] for k in ("top_k", "max_selected", "max_chars")}
        found = _call(
            config["repair"],
            clean,
            retrieve_skills,
            store,
            repo,
            task.failed_at,
            dossier.get("signature") or "",
            dossier.get("variables", []),
            error.get("message", ""),
            **options,
        )
    save(
        selection,
        dict(
            skill_repo=repo,
            skill_candidates=found.candidates,
            skills_selected=found.skills_injected,
            skills_text=found.skills_text,
            skill_texts={n: found.skill_lookup(n) for n in found.skills_injected},
            selection_seconds=monotonic() - start,
            selection_reason=found.reason,
            selection_usage=found.usage,
        ),
    )
    return found


def _charge(result, usage):
    total = result["usage"]
    skills = total.setdefault("skills", empty_usage())
    for k, v in usage.items():
        skills[k] = skills.get(k, 0) + v
        total[k] = total.get(k, 0) + v


def checkpoint(result, out, config, *, injected=False):
    result.setdefault("shared_from", None)
    result.setdefault("skills_injected", [])
    result.setdefault("skill_seconds", 0.0)
    if result["arm"] != "no-skill":
        path = out / "skill_selection.json"
        selection = read(path) if path.exists() else {}
        selection.pop("skills_text", None)
        selection.pop("skill_texts", None)
        if "selection_started" in selection:
            elapsed = max(0, monotonic() - selection.pop("selection_started"))
            selection["selection_seconds"] = min(elapsed, result["wall_seconds"])
        seconds = selection.get("selection_seconds", 0)
        if not injected:
            reason = (
                result.get("selection_reason")
                or result.get("reason")
                or selection.get("selection_reason")
                or "not_injected"
            )
            failed = result["verdict"] == "error" and result.get("reason") and not result.get("selection_reason")
            if failed or reason.startswith("selection_failed:"):
                reason = "pre_injection_error: " + reason
            source = artifact_path(Path(config["skills"]["base_run"]), "tasks", result["task_id"], "")
            result = read(source / "result.json") | dict(arm=result["arm"], shared_from="no-skill")
            selection["selection_reason"] = reason
            result["wall_seconds"] += seconds
        else:
            result["wall_seconds"] = max(result["wall_seconds"], seconds)
        result.update(
            selection, skills_injected=selection.get("skills_selected", []) if injected else [], skill_seconds=seconds
        )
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
    start = monotonic()
    repo = result.get("skill_repo")
    if repo is None:
        try:
            repo = skill_repo(task, config)
        except Exception as exc:
            identity_error = clean(f"Cannot resolve skill repository: {exc}")[:300]
    names = result["skills_injected"]
    events = [
        dict(
            event="retrieve",
            candidates=result.get("skill_candidates", []),
            reason=result.get("selection_reason", "not_run"),
        ),
        dict(
            event="inject",
            skills=names,
            skills_used=result.get("skills_used", []),
            finish_called=result.get("finish_called"),
            verdict=result["verdict"],
        ),
    ]
    if repo is None:
        events.append(dict(event="not_learned", skill=None, reason=identity_error))
        return dict(
            skills={},
            events=[
                dict(task_id=task.id, repo=None, task_repo=task.repo, failed_at=task.failed_at, **e) for e in events
            ],
            usage=empty_usage(),
            seconds=monotonic() - start,
        )
    task_repo = task.repo
    task = replace(task, repo=repo)
    before = _records(store)
    with TemporaryDirectory(dir=out) as tmp:
        stage = SkillStore(tmp, store.layered)
        _materialize(stage, before)
        used = before
        if names:
            settings = config["skills"]
            declared = result["skills_used"] if result["finish_called"] else None
            update_lifecycle(
                stage,
                names,
                declared,
                result["verdict"],
                task.repo,
                task.failed_at,
                promote_after=settings["promote_after"],
                retire_after=settings["retire_after"],
            )
            used = _records(stage)
            events.extend(_transitions(before, used))
        source = (
            artifact_path(Path(config["skills"]["base_run"]), "tasks", task.id, "") if result["shared_from"] else out
        )
        minimum = config["learning"]["ci_passes"]
        reason = learning_gate(result, minimum, True)
        if not reason:
            state = read(source / "state.json")
            learned = _call(
                config["repair"],
                clean,
                learn_skill,
                stage,
                task,
                result,
                state["dossier"],
                state["hypotheses"],
                (source / "patch.diff").read_bytes(),
                min_ci_passes=minimum,
                baseline_reproduced=True,
            )
        else:
            learned = dict(learned=False, action="none", name=None, reason=reason, usage=empty_usage())
        after = _records(stage)
    events.append(
        dict(
            event=learned["action"] if learned["learned"] else "not_learned",
            skill=learned["name"],
            action=learned["action"],
            reason=learned["reason"],
        )
    )
    events.extend(_transitions(used, after))
    changed = {k: s for k, s in after.items() if s != before.get(k)}
    return dict(
        skills=changed,
        events=[
            dict(task_id=task.id, repo=task.repo, task_repo=task_repo, failed_at=task.failed_at, **e) for e in events
        ],
        usage=learned["usage"],
        seconds=monotonic() - start,
    )


def complete(task, config, out, clean):
    """Redo durable after-images after a crash. Only a complete task releases the next task."""
    result = read(out / "result.json")
    if result["skill_updates_complete"]:
        return result
    run = out.parent.parent
    store = _store(run, config)
    _cohort(store, run, task.failed_at)
    journal = out / "skill_update.json"
    if not journal.exists():
        save(journal, _prepare_update(task, config, out, result, store, clean))
    update = read(journal)
    _materialize(store, update["skills"])
    log = run / "skill_events.jsonl"
    prior = log.read_bytes() if log.exists() else b""
    if not any(json.loads(line)["task_id"] == task.id for line in prior.splitlines()):
        atomic_write(log, prior + b"".join((json.dumps(e) + "\n").encode() for e in update["events"]))
    _charge(result, update["usage"])
    result["skill_repo"] = update["events"][0]["repo"]
    result["skill_seconds"] += update["seconds"]
    result["wall_seconds"] += update["seconds"]
    result["skill_updates_complete"] = True
    save(out / "result.json", result)
    return result
