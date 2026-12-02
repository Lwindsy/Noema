"""Assemble the isolated checkout, repair session and gates for one replay task."""

import json
import os
import shutil
from collections import Counter
from contextlib import closing
from functools import partial
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic
from traceback import extract_tb
from uuid import uuid4

from ..adapters import get_adapter
from ..bench.crb_import import read_log_snapshot
from ..diagnosis.dossier import build_dossier
from ..diagnosis.triage import route, triage
from ..environment.local_env import LocalEnvironment
from ..environment.workspace import checkout_workspace, remove_readonly
from ..experiment.outer_gate import make_outer_gate
from ..experiment.replay_config import credential_names, validate_config
from ..fileio import artifact_path
from ..github.eval_forks import fork_target, validated_plan
from ..github.github_api import DEFAULT_ORG, credential_forms
from ..redact import clean_fields, redact_text
from ..skills import replay_skills
from ..skills.replay_skills import save
from .fix_flow import initial_result, run_fix
from .fix_state import Budget, FixState
from .policy import check_policy
from .repair_session import RepairSession
from .repair_tools import RepairTools
from .review import review


def credential_cleaner(config):
    hidden = sorted(
        {v for name in credential_names(config) for v in credential_forms(os.environ.get(name))}, key=len, reverse=True
    )

    def clean(text):
        for value in hidden:
            text = text.replace(value, "[REDACTED]")
        return redact_text(text)[0]

    return clean


def describe_error(exc, clean):
    frames = extract_tb(exc.__traceback__, limit=-1)
    location = f" at {Path(frames[0].filename).name}:{frames[0].lineno}" if frames else ""
    return clean(f"{type(exc).__name__}{location}: {exc}")[:300]


def _fork_target(task, plan_path):
    plan = json.loads(Path(plan_path).read_bytes())
    return fork_target(task, validated_plan(plan, DEFAULT_ORG))


def _outer(task, config, root, out, clean, target):
    if target is None:
        return lambda *_: dict(status="infra", reason="No outer CI configured.", wait_seconds=0)
    options = {k: v for k, v in config["outer"].items() if k not in ("kind", "forks_plan")}
    workflow = artifact_path(root, "workflows", task.id, ".yml").read_text(encoding="utf-8")
    gate = make_outer_gate(task, target, workflow, arm=config["arm"], **options)
    elapsed = 0.0

    def record(attempt, run):
        with (out / "outer_runs.jsonl").open("a", encoding="utf-8") as records:
            records.write(json.dumps(dict(round=attempt, run=clean_fields(run, clean))) + "\n")

    def observe(work, base, state, attempt):
        nonlocal elapsed
        start = monotonic()
        save(out / "outer_clock.json", [elapsed, start])
        try:
            response = gate(work, base, state, attempt)
            run = response.pop("run")
            if attempt == "confirm" and (not isinstance(run, dict) or not run.get("verdict")):
                raise ValueError("Confirmation returned no CI result.")
            record(attempt, run)
            return response
        except Exception as exc:
            reason = "Outer CI observation failed."
            if attempt == "confirm":
                reason = describe_error(exc, clean)
                record(attempt, dict(verdict="infra", reason=reason))
            return dict(status="infra", reason=reason, wait_seconds=monotonic() - start)
        finally:
            elapsed += monotonic() - start
            save(out / "outer_clock.json", [elapsed, None])

    return observe


def _confirm(result, outer, work, base, state, clean):
    start = monotonic()
    try:
        response = outer(work, base, state, "confirm")
        status = response["status"]
        if status not in ("pass", "fail", "infra"):
            raise ValueError("Unknown CI confirmation status")
        if status != "pass":
            result["confirm_reason"] = clean(response.get("reason") or "CI confirmation did not pass.")
    except Exception as exc:
        status = "infra"
        result["confirm_reason"] = describe_error(exc, clean)
    result.update(ci_passes=2 if status == "pass" else 1, confirm=status, confirm_seconds=monotonic() - start)


def finish_result(result, out, start, cleanup, config=None):
    local_path = out / "local_env.json"
    if not local_path.is_file():
        save(
            local_path,
            dict(status="not_started", image=None, blockers=[], notes=[], setup=[], reproduction=[], used_proxy=False),
        )
    local = json.loads(local_path.read_bytes())
    result["local_env"] = {key: local[key] for key in ("status", "blockers")}
    calls, unknown, gates = 0, set(), Counter()
    injected = False
    trace = out / "trace.jsonl"
    if trace.exists():
        with trace.open("rb") as stream:
            for line in stream:
                if not line.endswith(b"\n"):
                    break
                try:
                    event = json.loads(line)
                except ValueError:
                    cleanup.append("Incomplete trace accounting.")
                    break
                calls += event["event"] == "model_call"
                if event["event"] == "skill_injection":
                    injected = True
                if event["event"] == "tool_call" and event.get("name") == "finish" and event.get("ok"):
                    result["finish_called"] = True
                    if isinstance(event.get("skills_used"), list):
                        result["skills_used"] = event["skills_used"]
                if event["event"] == "flow_round_start":
                    result["rounds"] = max(result["rounds"], event["round"])
                if event.get("price_known") is False and event.get("model"):
                    unknown.add(event["model"])
                if event["event"] == "flow_gate":
                    gates[event["gate"], event["status"]] += 1
    result.setdefault("ci_passes", int(result["verdict"] == "fixed"))
    result.setdefault("confirm", "not_run")
    result.setdefault("confirm_seconds", 0.0)
    result.update(
        wall_seconds=monotonic() - start - result["confirm_seconds"],
        model_calls=calls,
        cleanup_errors=cleanup,
        triage_blocked=result.get("triage_blocked", False),
        unknown_prices=sorted(unknown),
        gate_counts={gate: {s: gates[gate, s] for s in ("fail", "error")} for gate in result["gates"]},
    )
    if result["verdict"] == "error" and (out / "state.json").exists():
        try:
            state = FixState.load(out)
            used = state.budget_used
            result["triage"] = state.triage
            result["usage"]["cost_usd"] = max(result["usage"]["cost_usd"], used["cost_usd"])
            result.update(turns=used["turns"], outer_ci_runs=used["outer_ci_runs"])
        except (ValueError, OSError):
            cleanup.append("Incomplete state accounting.")
    return replay_skills.checkpoint(result, out, config, injected=injected)


def run_task(
    task,
    config,
    out_dir,
    workspace_root,
    *,
    import_dir=Path("."),
    url=None,
    read_tests=None,
    container_tag=None,
    defer_skill_updates=False,
):
    """Run one validated configuration. Snapshot paths are relative to the import directory."""
    out = Path(out_dir).resolve()
    if "skills" in config and out != artifact_path(out.parent.parent, "tasks", task.id, ""):
        raise ValueError("Skill task results must use the run's tasks/<id> directory")
    result = _repair_task(task, config, out_dir, workspace_root, import_dir, url, read_tests, container_tag)
    if "skills" in config and not defer_skill_updates and not result["skill_updates_complete"]:
        return replay_skills.complete(task, config, out, credential_cleaner(config))
    return result


def _checkout_dossier(task, config, root, work, url, clean):
    checkout_workspace(task, work, url=url, branch=f"noema/fix-{uuid4().hex}")
    if task.log_snapshot != f"logs/{task.id}.txt" or task.split != config["split"]:
        raise ValueError("Invalid snapshot or split")
    segments = read_log_snapshot(artifact_path(root, "logs", task.id, ".txt"))
    return clean_fields(build_dossier(task, segments, work), clean)


def _prepare_local(local, task, work, root, container_tag, dossier):
    adapter = get_adapter(task.language, repo=work)
    local.prepare(task, work, root, adapter, container_tag, dossier=dossier)
    return adapter


def check_environment(task, config, root, owned, url=None):
    """Prepare a replay environment in the worker's disposable workspace."""
    clean = lambda text: redact_text(text)[0]
    local = LocalEnvironment(config, clean)
    work = owned / "checkout"
    work.mkdir()
    try:
        with closing(local):
            dossier = _checkout_dossier(task, config, root, work, url, clean)
            _prepare_local(local, task, work, root, owned.name, dossier)
    except Exception as exc:
        local.record.update(status="error", reason=describe_error(exc, clean))
    save(owned / "local_env.json", local.record)


def _repair_task(task, config, out_dir, workspace_root, import_dir, url, read_tests, container_tag):
    out, root = Path(out_dir).resolve(), Path(import_dir).resolve()
    if (out / "result.json").is_file():
        return json.loads((out / "result.json").read_bytes())
    validate_config(config)
    out.mkdir(parents=True, exist_ok=True)
    result = initial_result(task.id, config["arm"], config["repair"]["model"])
    clean = credential_cleaner(config)
    start, cleanup = monotonic(), []
    work = None
    local = LocalEnvironment(config, clean)
    save(out / "local_env.json", local.record)
    try:
        saved = replay_skills.saved_selection(out) if "skills" in config else None
        if saved is not None:
            start -= saved["selection_seconds"]
        target = None
        if config["outer"]["kind"] == "github":
            target = _fork_target(task, config["outer"]["forks_plan"])
            if target is None:
                result["reason"] = "No evaluation fork configured for this task."
                return finish_result(result, out, start, cleanup, config)
        Path(workspace_root).mkdir(parents=True, exist_ok=True)
        work = Path(mkdtemp(dir=workspace_root)).resolve()
        dossier = _checkout_dossier(task, config, root, work, url, clean)
        diagnosis = triage(dossier, read_tests=read_tests if config.get("triage") else None)
        result["triage"] = diagnosis
        blocked = config["triage_gate"] == "enforce" and route(diagnosis["category"], online=False) != "repair"
        found = None
        if "skills" in config:
            if not blocked:
                found = (
                    replay_skills.restore_selection(saved)
                    if saved is not None
                    else replay_skills.select(task, config, out, dossier, clean)
                )
            if found is None or not found.skills_injected:
                result["selection_reason"] = "triage_blocked" if blocked else found.reason or "none_selected"
                return replay_skills.checkpoint(result, out, config)
        if blocked:
            result.update(
                verdict="gave_up", reason=f"{diagnosis['category']}: {diagnosis['reason']}", triage_blocked=True
            )
        else:
            state = (
                FixState.load(out)
                if (out / "state.json").exists()
                else FixState.create(out, task.id, dossier, diagnosis)
            )
            adapter = _prepare_local(local, task, work, root, container_tag, dossier)
            save(out / "local_env.json", local.record)
            trace = out / "trace.jsonl"
            budget = Budget(config["budget"])
            tools = RepairTools(
                work,
                state,
                local.backend,
                local.env,
                test_runner=local.tests if local.env else None,
                clean_output=clean,
                skill_lookup=found.skill_lookup if found else None,
                skills_injected=found.skills_injected if found else (),
            )
            session = RepairSession(
                state=state,
                workspace=work,
                base=task.failed_sha,
                budget=budget,
                tools=tools,
                local_environment=local.prompt(),
                trace_path=trace,
                skills_text=found.skills_text if found else None,
                **config["repair"],
            )
            gates = dict(
                policy=partial(check_policy, adapter=adapter),
                inner=local.gate,
                review=partial(review, trace_path=trace, **config["review"]),
                outer=_outer(task, config, root, out, clean, target),
            )
            result = run_fix(
                task=task.id,
                arm=config["arm"],
                model=config["repair"]["model"],
                state=state,
                session=session,
                workspace=work,
                base=task.failed_sha,
                adapter=adapter,
                gates=gates,
                budget=budget,
                max_rounds=config["max_rounds"],
                out_dir=out,
                publish=False,
                review_gate=config["review_gate"],
            )
            if result["verdict"] == "fixed" and config.get("learning", {}).get("ci_passes") == 2:
                _confirm(result, gates["outer"], work, task.failed_sha, state, clean)
    except Exception as exc:
        result["reason"] = describe_error(exc, clean)
    finally:
        try:
            local.close()
        except Exception:
            cleanup.append("Container cleanup failed.")
        save(out / "local_env.json", local.record)
        if work is not None:
            try:
                shutil.rmtree(work, onerror=remove_readonly)
            except OSError:
                cleanup.append("Workspace cleanup failed.")
    return finish_result(result, out, start, cleanup, config)
