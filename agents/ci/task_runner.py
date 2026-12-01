"""Assemble the isolated checkout, repair session and gates for one replay task."""

from collections import Counter
from dataclasses import replace
from functools import partial
import json
import os
from pathlib import Path
import shutil
from tempfile import mkdtemp
from time import monotonic
from traceback import extract_tb
from uuid import uuid4

from .adapters import get_adapter
from .crb_import import read_log_snapshot
from .dossier import build_dossier
from .eval_forks import _validated
from .fix_flow import initial_result, run_fix
from .fix_state import Budget, FixState, _write
from .github_api import DEFAULT_ORG, credential_forms
from .outer_gate import make_outer_gate
from .pilot import _artifact
from .policy import check_policy
from .redact import redact_text
from .repair_session import RepairSession
from .repair_tools import RepairTools
from .replay_config import credential_names, validate_config
from .repro import DockerBackend
from .review import review
from .triage import route, triage
from .workspace import _remove_readonly, checkout_workspace


def save(path, value):
    _write(path, (json.dumps(value, ensure_ascii=True, allow_nan=False) + "\n").encode())


def credential_cleaner(config):
    hidden = sorted({v for name in credential_names(config) for v in credential_forms(os.environ.get(name))},
                    key=len, reverse=True)

    def clean(text):
        for value in hidden:
            text = text.replace(value, "[REDACTED]")
        return redact_text(text)[0]

    return clean


def describe_error(exc, clean):
    frame, = extract_tb(exc.__traceback__, limit=-1)
    return clean(f"{type(exc).__name__} at {Path(frame.filename).name}:{frame.lineno}: {exc}")[:300]


class NoExecution:
    def run(self, env, cmd, timeout):
        return 1, "No execution environment is available."


def _clean_fields(value, clean):
    if isinstance(value, str):
        return clean(value)
    if isinstance(value, list):
        return [_clean_fields(v, clean) for v in value]
    if isinstance(value, dict):
        return {clean(k): _clean_fields(v, clean) for k, v in value.items()}
    return value


def _outer(task, config, root, out, clean):
    options = config["outer"].copy()
    if options.pop("kind") == "none":
        return lambda *_: dict(status="infra", reason="No outer CI configured.", wait_seconds=0)
    plan = json.loads(Path(options.pop("forks_plan")).read_bytes())
    target, = [f["target"] for f in _validated(plan, DEFAULT_ORG)
               if any(t["task_id"] == task.id and t["repo"] == task.repo for t in f["tasks"])]
    workflow = _artifact(root, "workflows", task.id, ".yml").read_text(encoding="utf-8")
    gate = make_outer_gate(task, target, workflow, arm=config["arm"], **options)
    elapsed = 0.0

    def observe(work, base, state, attempt):
        nonlocal elapsed
        start = monotonic()
        save(out / "outer_clock.json", [elapsed, start])
        try:
            response = gate(work, base, state, attempt)
            run = response.pop("run")
            with (out / "outer_runs.jsonl").open("a", encoding="utf-8") as records:
                records.write(json.dumps(dict(round=attempt, run=_clean_fields(run, clean))) + "\n")
            return response
        except Exception:
            return dict(status="infra", reason="Outer CI observation failed.", wait_seconds=monotonic() - start)
        finally:
            elapsed += monotonic() - start
            save(out / "outer_clock.json", [elapsed, None])

    return observe


def finish_result(result, out, start, cleanup):
    calls, unknown, gates = 0, set(), Counter()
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
                if event["event"] == "flow_round_start":
                    result["rounds"] = max(result["rounds"], event["round"])
                if event.get("price_known") is False and event.get("model"):
                    unknown.add(event["model"])
                if event["event"] == "flow_gate":
                    gates[event["gate"], event["status"]] += 1
    result.update(wall_seconds=monotonic() - start, model_calls=calls, cleanup_errors=cleanup,
                  triage_blocked=result.get("triage_blocked", False), unknown_prices=sorted(unknown),
                  gate_counts={gate: {s: gates[gate, s] for s in ("fail", "error")} for gate in result["gates"]})
    if result["verdict"] == "error" and (out / "state.json").exists():
        try:
            state = FixState.load(out)
            used = state.budget_used
            result["triage"] = state.triage
            result["usage"]["cost_usd"] = max(result["usage"]["cost_usd"], used["cost_usd"])
            result.update(turns=used["turns"], outer_ci_runs=used["outer_ci_runs"])
        except (ValueError, OSError):
            cleanup.append("Incomplete state accounting.")
    save(out / "result.json", result)
    return result


def run_task(task, config, out_dir, workspace_root, *, import_dir=Path("."), url=None, read_tests=None,
             container_tag=None):
    """Run one validated configuration. Snapshot paths are relative to the import directory."""
    out, root = Path(out_dir).resolve(), Path(import_dir).resolve()
    if (out / "result.json").is_file():
        return json.loads((out / "result.json").read_bytes())
    validate_config(config)
    out.mkdir(parents=True, exist_ok=True)
    result = initial_result(task.id, config["arm"], config["repair"]["model"])
    clean = credential_cleaner(config)
    start, cleanup = monotonic(), []
    work = env = None
    backend = NoExecution()
    try:
        Path(workspace_root).mkdir(parents=True, exist_ok=True)
        work = Path(mkdtemp(dir=workspace_root)).resolve()
        checkout_workspace(task, work, url=url, branch=f"noema/fix-{uuid4().hex}")
        if task.log_snapshot != f"logs/{task.id}.txt" or task.split != config["split"]:
            raise ValueError("Invalid snapshot or split")
        segments = read_log_snapshot(_artifact(root, "logs", task.id, ".txt"))
        dossier = _clean_fields(build_dossier(task, segments, work), clean)
        diagnosis = triage(dossier, read_tests=read_tests if config.get("triage") else None)
        result["triage"] = diagnosis
        if config["triage_gate"] == "enforce" and route(diagnosis["category"], online=False) != "repair":
            result.update(verdict="gave_up", reason=f"{diagnosis['category']}: {diagnosis['reason']}",
                          triage_blocked=True)
        else:
            state = (FixState.load(out) if (out / "state.json").exists()
                     else FixState.create(out, task.id, dossier, diagnosis))
            if config["backend"]["kind"] == "docker":
                backend = DockerBackend(work, **{k: v for k, v in config["backend"].items() if k != "kind"})
                env = backend.prepare(replace(task, id=container_tag or task.id))
            trace = out / "trace.jsonl"
            budget = Budget(config["budget"])
            adapter = get_adapter(task.language, repo=work)
            session = RepairSession(state=state, workspace=work, base=task.failed_sha, budget=budget,
                                    tools=RepairTools(work, state, backend, env), trace_path=trace, **config["repair"])
            gates = dict(policy=partial(check_policy, adapter=adapter),
                         inner=lambda *_: dict(status="skipped", reason=config["inner"]["reason"]),
                         review=partial(review, trace_path=trace, **config["review"]),
                         outer=_outer(task, config, root, out, clean))
            result = run_fix(task=task.id, arm=config["arm"], model=config["repair"]["model"], state=state,
                             session=session, workspace=work, base=task.failed_sha, adapter=adapter, gates=gates,
                             budget=budget, max_rounds=config["max_rounds"], out_dir=out, publish=False)
    except Exception as exc:
        result["reason"] = describe_error(exc, clean)
    finally:
        if env is not None:
            try:
                backend.cleanup(env)
            except Exception:
                cleanup.append("Container cleanup failed.")
        if work is not None:
            try:
                shutil.rmtree(work, onerror=_remove_readonly)
            except OSError:
                cleanup.append("Workspace cleanup failed.")
    return finish_result(result, out, start, cleanup)
