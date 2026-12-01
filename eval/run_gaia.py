"""Reproducible GAIA evaluation runner for Noema.

Every task runs in its own subprocess and its own empty workspace, so the
global state inside Noema (cwd, permission cache, MCP connections) never
leaks between tasks, and a hung task can be killed without stopping the run.

Typical usage::

    # Pick 50 text tasks with a fixed seed and run both ablation arms.
    python -m eval.run_gaia run --name pilot --types text --limit 50 --modes fold,nofold

    # Re-running the same command resumes and only runs missing tasks.
    python -m eval.run_gaia run --name pilot --modes fold,nofold

    # Aggregate Pass@1, cost, fold statistics and a paired comparison.
    python -m eval.run_gaia report --name pilot --price-in 0.27 --price-out 1.10

Modes:
    fold    Noema as shipped: `compact_context` tool + automatic structured folding.
    nofold  Same harness with structured folding disabled. The lightweight
            tool-result compression pipeline is kept, so the arm isolates the
            effect of structured session-memory folding only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.gaia_scorer import GAIA_ANSWER_INSTRUCTION, extract_final_answer, question_scorer  # noqa: E402

DEFAULT_DATA = REPO_ROOT / "data" / "GAIA" / "all.json"
DEFAULT_FILES = REPO_ROOT / "data" / "GAIA" / "files"
DEFAULT_MCP = REPO_ROOT / "eval" / "mcp.gaia.json"
RUNS_DIR = REPO_ROOT / "eval" / "runs"
# Workspaces live outside the repo so Noema's prompt builder does not pick up
# this repository's git status, CLAUDE.md files or project skills.
DEFAULT_WORKSPACE_ROOT = Path(tempfile.gettempdir()) / "noema-gaia-eval"
MODES = ("fold", "nofold")

FORCE_ANSWER_PROMPT = (
    "You have reached the tool-use budget for this task. Do not call any more tools. "
    "Based on everything gathered so far, give your best answer now and end with: "
    "FINAL ANSWER: [YOUR FINAL ANSWER]"
)

_print_lock = threading.Lock()


def _log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Task loading and selection
# --------------------------------------------------------------------------- #

def load_tasks(data_path: Path) -> list[dict[str, Any]]:
    tasks = []
    for raw in _read_json(data_path):
        tasks.append({
            "task_id": raw["task_id"],
            "question": raw["Question"],
            "answer": str(raw.get("answer", raw.get("Final answer", ""))),
            "level": int(raw.get("Level", 0) or 0),
            "type": raw.get("problem_type", "text"),
            "file_name": raw.get("file_name") or "",
        })
    return tasks


def select_tasks(
    tasks: list[dict[str, Any]],
    *,
    types: set[str] | None,
    levels: set[int] | None,
    limit: int | None,
    seed: int,
    ids: set[str] | None,
) -> list[dict[str, Any]]:
    pool = [
        t for t in tasks
        if (not types or t["type"] in types)
        and (not levels or t["level"] in levels)
        and (not ids or t["task_id"] in ids)
    ]
    pool.sort(key=lambda t: t["task_id"])
    if limit and limit < len(pool):
        pool = random.Random(seed).sample(pool, limit)
        pool.sort(key=lambda t: t["task_id"])
    return pool


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or None
    except Exception:
        return None


def _resolve_model(cli_model: str | None) -> str:
    return cli_model or os.environ.get("MODEL") or os.environ.get("NOEMA_MODEL") or "deepseek-chat"


# --------------------------------------------------------------------------- #
# Orchestrator
# --------------------------------------------------------------------------- #

def _prepare_mcp_config(src: Path, dst: Path) -> None:
    """Copy the MCP config; on Windows wrap `npx`-style commands with `cmd /c`."""
    config = _read_json(src)
    if os.name == "nt":
        for server in config.get("mcpServers", {}).values():
            cmd = server.get("command", "")
            if cmd and not cmd.lower().endswith((".exe", ".com")) and cmd.lower() != "cmd":
                server["args"] = ["/c", cmd, *server.get("args", [])]
                server["command"] = "cmd"
    _write_json(dst, config)


def _spawn(cmd: list[str], *, cwd: Path, env: dict[str, str], log_path: Path) -> tuple[subprocess.Popen, Any]:
    log_file = open(log_path, "w", encoding="utf-8", errors="replace")
    kwargs: dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=log_file, stderr=subprocess.STDOUT, **kwargs)
    except BaseException:
        log_file.close()
        raise
    return proc, log_file


def _kill_tree(proc: subprocess.Popen, job=None) -> None:
    try:
        if job:
            kernel, handle = job
            kernel.TerminateJobObject(handle, 1)
        elif os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        proc.kill()


def _windows_job(proc):
    """Keep a handle to descendants even if the worker exits before its children."""
    import ctypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    job = ctypes.c_void_p(kernel.CreateJobObjectW(None, None))
    if not job or not kernel.AssignProcessToJobObject(job, ctypes.c_void_p(int(proc._handle))):
        error = ctypes.WinError(ctypes.get_last_error())
        if job:
            kernel.CloseHandle(job)
        raise error
    return kernel, job


def run_worker(cmd, *, cwd, env, log_path, remaining, track_descendants=False):
    """Wait for a worker using its current time allowance. Reap its group on failure."""
    proc, log_file = _spawn(cmd, cwd=cwd, env=env, log_path=log_path)
    job = None
    try:
        if track_descendants and os.name == "nt":
            job = _windows_job(proc)
        while True:
            seconds = remaining()
            if seconds <= 0 and proc.poll() is None:
                _kill_tree(proc, job)
                proc.wait()
                return "timeout"
            try:
                if proc.wait(timeout=max(0, seconds)):
                    _kill_tree(proc, job)
                    return "crash"
                return "ok"
            except subprocess.TimeoutExpired:
                continue
    finally:
        if job:
            kernel, handle = job
            kernel.TerminateJobObject(handle, 1)
            kernel.CloseHandle(handle)
        if proc.poll() is None:
            _kill_tree(proc)
            proc.wait()
        log_file.close()


def existing_result(directory):
    path = directory / "result.json"
    return _read_json(path) if path.is_file() else None


def completed_jobs(jobs, workers, execute, admit):
    """Submit in input order and reconsider admission after each completed batch."""
    pending = {}
    jobs = iter(jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while True:
            while len(pending) < workers and admit(len(pending)):
                job = next(jobs, None)
                if job is None:
                    break
                pending[pool.submit(execute, job)] = job
            if not pending:
                return
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                yield pending.pop(future), future


def run_one(task: dict[str, Any], mode: str, cfg: dict[str, Any], run_dir: Path, workspace_root: Path) -> dict[str, Any]:
    task_dir = run_dir / mode / task["task_id"]
    task_dir.mkdir(parents=True, exist_ok=True)
    workspace = workspace_root / run_dir.name / mode / task["task_id"]
    shutil.rmtree(workspace, ignore_errors=True)
    workspace.mkdir(parents=True, exist_ok=True)

    if task["file_name"]:
        src = Path(cfg["files_dir"]) / task["file_name"]
        if src.exists():
            shutil.copy2(src, workspace / task["file_name"])
    if cfg["mcp_config"]:
        _prepare_mcp_config(Path(cfg["mcp_config"]), workspace / ".mcp.json")

    # The worker never sees the ground-truth answer; scoring happens here.
    worker_input = {
        "task_id": task["task_id"],
        "question": task["question"],
        "file_name": task["file_name"],
        "mode": mode,
        "model": cfg["model"],
        "api_base": cfg["api_base"],
        "max_turns": cfg["max_turns"],
        "context_window": cfg["context_window"],
        "with_skills": cfg["with_skills"],
    }
    input_path = task_dir / "worker_input.json"
    output_path = task_dir / "worker_output.json"
    _write_json(input_path, worker_input)
    output_path.unlink(missing_ok=True)

    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")]))
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["NOEMA_AUTO_SKILL_EVOLUTION"] = "0"

    cmd = [sys.executable, "-m", "eval.run_gaia", "worker", "--input", str(input_path), "--output", str(output_path)]
    started = time.time()
    deadline = time.monotonic() + cfg["timeout"]
    timed_out = run_worker(cmd, cwd=workspace, env=env, log_path=task_dir / "stdout.log",
                           remaining=lambda: deadline - time.monotonic()) == "timeout"
    wall = time.time() - started

    worker: dict[str, Any] = {}
    if output_path.exists():
        try:
            worker = _read_json(output_path)
        except Exception:
            worker = {}

    if timed_out:
        status = "timeout"
    elif not worker:
        status = "crash"
    else:
        status = worker.get("status", "error")

    prediction = worker.get("final_answer")
    correct = bool(prediction) and question_scorer(prediction, task["answer"])

    result = {
        "task_id": task["task_id"],
        "mode": mode,
        "level": task["level"],
        "type": task["type"],
        "question": task["question"],
        "answer": task["answer"],
        "prediction": prediction,
        "correct": correct,
        "status": status,
        "error": worker.get("error"),
        "forced_final": worker.get("forced_final", False),
        "wall_time_s": round(wall, 1),
        "input_tokens": worker.get("input_tokens", 0),
        "output_tokens": worker.get("output_tokens", 0),
        "cache_read_tokens": worker.get("cache_read_tokens", 0),
        "cache_write_tokens": worker.get("cache_write_tokens", 0),
        "peak_input_tokens": worker.get("peak_input_tokens", 0),
        "turns": worker.get("turns", 0),
        "llm_calls": worker.get("llm_calls", 0),
        "tool_calls": worker.get("tool_calls", {}),
        "folds": worker.get("folds", 0),
        "fold_refusals": worker.get("fold_refusals", 0),
        "fold_triggers": worker.get("fold_triggers", {}),
        "workspace": str(workspace),
    }
    _write_json(task_dir / "result.json", result)
    return result


def cmd_run(args: argparse.Namespace) -> None:
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env", override=False)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in MODES:
            sys.exit(f"Unknown mode {m!r}; choose from {MODES}")

    run_dir = RUNS_DIR / args.name
    manifest_path = run_dir / "manifest.json"
    all_tasks = {t["task_id"]: t for t in load_tasks(Path(args.data))}

    cfg = {
        "model": _resolve_model(args.model),
        "api_base": args.api_base,
        "max_turns": args.max_turns,
        "timeout": args.timeout,
        "context_window": args.context_window,
        "with_skills": args.with_skills,
        "mcp_config": None if args.no_mcp else str(Path(args.mcp_config).resolve()),
        "files_dir": str(Path(args.files_dir).resolve()),
    }

    if manifest_path.exists():
        manifest = _read_json(manifest_path)
        task_ids = manifest["task_ids"]
        old_cfg = manifest.get("config", {})
        for key in ("model", "max_turns", "context_window", "with_skills"):
            if old_cfg.get(key) != cfg[key]:
                _log(f"[warn] {key} differs from manifest ({old_cfg.get(key)!r} -> {cfg[key]!r}); "
                     "results in this run will not be directly comparable.")
        _log(f"Resuming run '{args.name}' with {len(task_ids)} tasks from manifest.")
    else:
        types = {s.strip() for s in args.types.split(",")} if args.types else None
        levels = {int(s) for s in args.levels.split(",")} if args.levels else None
        ids = None
        if args.ids_file:
            ids = {line.strip() for line in Path(args.ids_file).read_text(encoding="utf-8").splitlines() if line.strip()}
        selected = select_tasks(list(all_tasks.values()), types=types, levels=levels,
                                limit=args.limit, seed=args.seed, ids=ids)
        task_ids = [t["task_id"] for t in selected]
        manifest = {
            "name": args.name,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_commit": _git_commit(),
            "data": str(Path(args.data).resolve()),
            "selection": {"types": args.types, "levels": args.levels, "limit": args.limit,
                          "seed": args.seed, "ids_file": args.ids_file},
            "config": cfg,
            "task_ids": task_ids,
        }
        if not args.dry_run:
            _write_json(manifest_path, manifest)

    tasks = [all_tasks[i] for i in task_ids if i in all_tasks]
    dist = Counter((t["type"], t["level"]) for t in tasks)
    _log(f"Model: {cfg['model']} | tasks: {len(tasks)} | modes: {', '.join(modes)} | "
         f"max_turns: {cfg['max_turns']} | timeout: {cfg['timeout']}s | context_window: {cfg['context_window']}")
    _log("Distribution: " + ", ".join(f"{ty}/L{lv}={n}" for (ty, lv), n in sorted(dist.items())))
    if args.dry_run:
        for t in tasks:
            _log(f"  {t['task_id']}  L{t['level']}  {t['type']:<5} {t['question'][:80]!r}")
        return

    if args.budget_usd is not None and (args.price_in is None or args.price_out is None):
        sys.exit("--budget-usd needs --price-in and --price-out to price the tokens.")

    def _cost(r: dict[str, Any]) -> float:
        if args.price_in is None or args.price_out is None:
            return 0.0
        return task_cost(r, args.price_in, args.price_out, args.cache_write_mult, args.cache_read_mult)

    # Interleave modes per task (t1/fold, t1/nofold, t2/fold, ...) so that stopping early on a
    # budget still leaves complete pairs for the paired comparison.
    jobs = []
    spent = 0.0
    for t in tasks:
        for mode in modes:
            prev = existing_result(run_dir / mode / t["task_id"])
            if prev is not None:
                spent += _cost(prev)
                if not (args.retry_errors and prev.get("status") not in ("ok", "no_answer")):
                    continue
            jobs.append((t, mode))

    if not jobs:
        _log("Nothing to run; all tasks already have results. Use `report` to aggregate.")
        return

    workspace_root = Path(args.workspace_root)
    _log(f"Running {len(jobs)} job(s) with {args.workers} worker(s). Workspaces: {workspace_root}")
    if args.budget_usd is not None:
        _log(f"Budget: ${args.budget_usd:.2f} (already spent in this run: ${spent:.3f}). "
             f"In-flight jobs may overshoot by up to {args.workers} task(s).")
    done = 0
    def admit(_pending):
        return args.budget_usd is None or spent < args.budget_usd

    def execute(job):
        return run_one(*job, cfg, run_dir, workspace_root)

    for (t, m), fut in completed_jobs(jobs, args.workers, execute, admit):
        done += 1
        try:
            r = fut.result()
            spent += _cost(r)
            mark = "PASS" if r["correct"] else "fail"
            money = f" spent=${spent:.3f}" if args.price_in is not None else ""
            _log(f"[{done}/{len(jobs)}] {m:<6} L{t['level']} {t['type']:<5} {mark} "
                 f"status={r['status']:<10} folds={r['folds']} turns={r['turns']} "
                 f"{r['wall_time_s']:.0f}s{money} pred={str(r['prediction'])[:40]!r} gold={t['answer'][:40]!r}")
        except Exception as e:  # pragma: no cover - orchestrator safety net
            _log(f"[{done}/{len(jobs)}] {m} {t['task_id']} orchestrator error: {e}")
    if not admit(0):
        _log(f"Budget reached (${spent:.3f} >= ${args.budget_usd:.2f}); stopped before {len(jobs) - done} job(s). "
             "Raise --budget-usd and re-run the same command to continue.")

    _log("")
    print(build_report(run_dir, args.price_in, args.price_out, args.cache_write_mult, args.cache_read_mult)["markdown"])


# --------------------------------------------------------------------------- #
# Worker (runs inside the per-task subprocess, cwd = task workspace)
# --------------------------------------------------------------------------- #

class ContextBudgetExceeded(RuntimeError):
    pass


def _build_prompt(question: str, file_name: str) -> str:
    parts = [question.strip()]
    if file_name:
        parts.append(
            f"[Attached file] The file for this task is in the current working directory: ./{file_name}\n"
            "Inspect it with your tools (for example, run a Python script via the shell)."
        )
    parts.append(GAIA_ANSWER_INSTRUCTION)
    return "\n\n".join(parts)


async def _eval_confirm(message: str) -> bool:
    """Auto-answer confirmation prompts: allow new files inside the workspace, deny everything else."""
    prefix = "write new file:"
    if message.startswith(prefix):
        target = Path(message[len(prefix):].strip())
        target = (Path.cwd() / target).resolve() if not target.is_absolute() else target.resolve()
        try:
            target.relative_to(Path.cwd().resolve())
            return True
        except ValueError:
            return False
    # Dangerous shell commands, skill writes, etc.
    return False


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _close_dangling_tool_calls(agent: Any) -> None:
    """When the turn budget stops the loop right after a tool request, the history ends
    with tool calls that have no results. Both APIs reject that, so add stub results."""
    stub = "Skipped: tool-use budget exhausted."
    if agent.use_openai:
        msgs = agent._openai_messages
        for idx in range(len(msgs) - 1, -1, -1):
            if _get(msgs[idx], "role") == "assistant" and _get(msgs[idx], "tool_calls"):
                wanted = [_get(tc, "id") for tc in _get(msgs[idx], "tool_calls")]
                have = {_get(m, "tool_call_id") for m in msgs[idx + 1:] if _get(m, "role") == "tool"}
                for tc_id in wanted:
                    if tc_id not in have:
                        msgs.append({"role": "tool", "tool_call_id": tc_id, "content": stub})
                break
    else:
        msgs = agent._anthropic_messages
        for idx in range(len(msgs) - 1, -1, -1):
            if _get(msgs[idx], "role") != "assistant":
                continue
            content = _get(msgs[idx], "content")
            if not isinstance(content, list):
                break
            wanted = [_get(b, "id") for b in content if _get(b, "type") == "tool_use"]
            have = set()
            for m in msgs[idx + 1:]:
                c = _get(m, "content")
                if isinstance(c, list):
                    have.update(_get(b, "tool_use_id") for b in c if _get(b, "type") == "tool_result")
            missing = [i for i in wanted if i not in have]
            if missing:
                msgs.append({"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": i, "content": stub} for i in missing
                ]})
            break


def _count_tool_calls(agent: Any) -> dict[str, int]:
    counts: Counter[str] = Counter()
    if agent.use_openai:
        for m in agent._openai_messages:
            for tc in _get(m, "tool_calls") or []:
                fn = _get(tc, "function") or {}
                counts[_get(fn, "name", "?")] += 1
    else:
        for m in agent._anthropic_messages:
            content = _get(m, "content")
            if isinstance(content, list):
                for b in content:
                    if _get(b, "type") == "tool_use":
                        counts[_get(b, "name", "?")] += 1
    return dict(counts)


def _classify_error(exc: BaseException) -> str:
    if isinstance(exc, ContextBudgetExceeded):
        return "context_overflow"
    text = str(exc).lower()
    if any(k in text for k in ("context length", "context_length", "maximum context", "too long",
                               "context window", "exceeds the model")):
        return "context_overflow"
    if ("rate" in text and "limit" in text) or "429" in text:
        return "rate_limited"
    return "error"


async def _run_worker(inp: dict[str, Any], out: dict[str, Any]) -> None:
    from agents import agent as agent_mod
    from agents import prompt as prompt_mod
    from agents.main import _resolve_api_config

    mode = inp["mode"]
    if not inp.get("with_skills"):
        # Measure the bare harness: no skill catalogue in the prompt, no retrieval injection.
        prompt_mod.build_skill_descriptions = lambda: ""
    if mode == "nofold":
        original_build = agent_mod.build_system_prompt

        def _prompt_without_fold() -> str:
            return "\n".join(line for line in original_build().splitlines() if "compact_context" not in line)

        agent_mod.build_system_prompt = _prompt_without_fold

    api_base, api_key, use_openai = _resolve_api_config(inp.get("api_base"))
    if not api_key:
        raise RuntimeError("No API key found in environment (.env).")

    agent = agent_mod.Agent(
        permission_mode="acceptEdits",
        model=inp["model"],
        api_base=api_base if use_openai else None,
        anthropic_base_url=api_base if not use_openai else None,
        api_key=api_key,
        max_turns=inp["max_turns"],
        confirm_fn=_eval_confirm,
    )
    # Online skill learning and usage tracking are side effects, not part of the task.
    agent._schedule_background_skill_task = lambda coro: coro.close()
    if not inp.get("with_skills"):
        agent._augment_user_message_with_skill_context = lambda msg: (msg, None)

    if mode == "nofold":
        agent.tools = [t for t in agent.tools if t.get("name") != "compact_context"]
        agent._build_fold_guidance_section = lambda: ""

        async def _no_auto_fold() -> None:
            return None

        async def _fold_disabled(_inp: dict) -> str:
            return "Context folding is disabled in this run."

        agent._check_and_compact = _no_auto_fold
        agent._execute_compact_context_tool = _fold_disabled
        agent._refresh_runtime_system_prompt()

    context_window = inp.get("context_window")
    if context_window:
        # Simulate a smaller model window: fold mode folds at 70% of it,
        # and any arm that goes past it is stopped as a context overflow.
        agent.effective_window = int(context_window)

    input_samples: list[int] = []
    original_pipeline = agent._run_compression_pipeline

    def _sampled_pipeline() -> None:
        # Called at the top of each loop iteration, right after the previous call's usage update.
        if agent.last_input_token_count:
            input_samples.append(agent.last_input_token_count)
            if context_window and agent.last_input_token_count > int(context_window):
                raise ContextBudgetExceeded(
                    f"input tokens {agent.last_input_token_count} exceed context budget {context_window}"
                )
        original_pipeline()

    agent._run_compression_pipeline = _sampled_pipeline

    def _snapshot() -> None:
        if agent.last_input_token_count and (not input_samples or input_samples[-1] != agent.last_input_token_count):
            input_samples.append(agent.last_input_token_count)
        out["input_tokens"] = agent.total_input_tokens
        out["output_tokens"] = agent.total_output_tokens
        out["cache_read_tokens"] = getattr(agent, "total_cache_read_tokens", 0)
        out["cache_write_tokens"] = getattr(agent, "total_cache_write_tokens", 0)
        out["peak_input_tokens"] = max(input_samples) if input_samples else 0
        out["llm_calls"] = len(input_samples)
        out["turns"] = agent.current_turns
        out["folds"] = agent._fold_count
        out["fold_refusals"] = getattr(agent, "fold_refusals", 0)
        out["fold_triggers"] = dict(Counter(r.get("trigger", "?") for r in agent._folded_session_memories))
        # Prefer the agent's cumulative counter: folding replaces the message history.
        out["tool_calls"] = dict(getattr(agent, "tool_call_counts", None) or _count_tool_calls(agent))
        out["trajectory"] = {
            "messages": agent._openai_messages if agent.use_openai else agent._anthropic_messages,
            "folded_session_memories": agent._folded_session_memories,
            "input_token_series": input_samples,
        }

    try:
        result = await agent.run_once(_build_prompt(inp["question"], inp.get("file_name", "")))
        text = result["text"] if isinstance(result, dict) else ""
        out["response"] = text
        answer = extract_final_answer(text)

        if answer is None:
            # Turn budget hit or the model forgot the template: one tool-free turn to answer.
            _close_dangling_tool_calls(agent)
            agent.max_turns = agent.current_turns
            follow = await agent.run_once(FORCE_ANSWER_PROMPT)
            follow_text = follow["text"] if isinstance(follow, dict) else ""
            out["forced_response"] = follow_text
            out["forced_final"] = True
            answer = extract_final_answer(follow_text)

        out["final_answer"] = answer
        out["status"] = "ok" if answer else "no_answer"
    finally:
        _snapshot()
        try:
            await agent._mcp_manager.disconnect_all()
        except Exception:
            pass


def cmd_worker(args: argparse.Namespace) -> None:
    inp = _read_json(Path(args.input))
    out: dict[str, Any] = {"task_id": inp["task_id"], "mode": inp["mode"], "status": "error",
                           "final_answer": None, "forced_final": False}
    started = time.time()
    try:
        asyncio.run(_run_worker(inp, out))
    except BaseException as e:  # noqa: BLE001 - we want the record even on KeyboardInterrupt
        out["status"] = _classify_error(e)
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        out["duration_s"] = round(time.time() - started, 1)
        trajectory = out.pop("trajectory", None)
        output_path = Path(args.output)
        if trajectory is not None:
            _write_json(output_path.parent / "trajectory.json", trajectory)
        _write_json(output_path, out)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def task_cost(r: dict[str, Any], price_in: float, price_out: float,
              write_mult: float = 1.25, read_mult: float = 0.1) -> float:
    """USD cost of one task. input_tokens includes cached tokens; cache writes and reads are
    billed at ``write_mult`` / ``read_mult`` times the input price (Anthropic: 1.25x / 0.1x)."""
    inp = r.get("input_tokens", 0) or 0
    read = r.get("cache_read_tokens", 0) or 0
    write = r.get("cache_write_tokens", 0) or 0
    uncached = max(0, inp - read - write)
    out = r.get("output_tokens", 0) or 0
    return (uncached * price_in + write * price_in * write_mult + read * price_in * read_mult
            + out * price_out) / 1_000_000


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def _pct(k: int, n: int) -> str:
    return f"{100 * k / n:.1f}%" if n else "-"


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    mid = len(s) // 2
    return float(s[mid]) if len(s) % 2 else (s[mid - 1] + s[mid]) / 2


def _mode_stats(results: list[dict[str, Any]], price_in: float | None, price_out: float | None,
                write_mult: float = 1.25, read_mult: float = 0.1) -> dict[str, Any]:
    n = len(results)
    k = sum(r["correct"] for r in results)
    lo, hi = _wilson(k, n)
    by_type: dict[str, list[int]] = {}
    by_level: dict[str, list[int]] = {}
    for r in results:
        by_type.setdefault(r["type"], [0, 0])
        by_type[r["type"]][0] += r["correct"]
        by_type[r["type"]][1] += 1
        by_level.setdefault(f"L{r['level']}", [0, 0])
        by_level[f"L{r['level']}"][0] += r["correct"]
        by_level[f"L{r['level']}"][1] += 1
    inp_tok = [r["input_tokens"] for r in results]
    out_tok = [r["output_tokens"] for r in results]
    stats = {
        "n": n,
        "correct": k,
        "pass_at_1": k / n if n else 0.0,
        "ci95": [lo, hi],
        "by_type": by_type,
        "by_level": by_level,
        "status": dict(Counter(r["status"] for r in results)),
        "forced_final": sum(bool(r.get("forced_final")) for r in results),
        "avg_input_tokens": _mean(inp_tok),
        "avg_output_tokens": _mean(out_tok),
        "avg_peak_input_tokens": _mean([r.get("peak_input_tokens", 0) for r in results]),
        "median_peak_input_tokens": _median([r.get("peak_input_tokens", 0) for r in results]),
        "avg_turns": _mean([r["turns"] for r in results]),
        "avg_wall_time_s": _mean([r["wall_time_s"] for r in results]),
        "tasks_with_fold": sum(r["folds"] > 0 for r in results),
        "total_folds": sum(r["folds"] for r in results),
        "fold_refusals": sum(r.get("fold_refusals", 0) or 0 for r in results),
        "fold_triggers": dict(sum((Counter(r.get("fold_triggers", {})) for r in results), Counter())),
        "cache_hit_rate": (sum(r.get("cache_read_tokens", 0) or 0 for r in results) / sum(inp_tok)) if sum(inp_tok) else 0.0,
    }
    if price_in is not None and price_out is not None:
        stats["total_cost_usd"] = sum(task_cost(r, price_in, price_out, write_mult, read_mult) for r in results)
    return stats


def build_report(run_dir: Path, price_in: float | None = None, price_out: float | None = None,
                 write_mult: float = 1.25, read_mult: float = 0.1) -> dict[str, Any]:
    manifest = _read_json(run_dir / "manifest.json")
    task_ids = manifest["task_ids"]
    per_mode: dict[str, dict[str, dict[str, Any]]] = {}
    for mode in MODES:
        mode_dir = run_dir / mode
        if not mode_dir.exists():
            continue
        rows = {}
        for tid in task_ids:
            p = mode_dir / tid / "result.json"
            if p.exists():
                rows[tid] = _read_json(p)
        if rows:
            per_mode[mode] = rows

    report: dict[str, Any] = {"manifest": manifest, "modes": {}, "paired": None}
    md = [f"# GAIA eval report: {manifest['name']}", ""]
    cfg = manifest.get("config", {})
    md.append(f"- Model: `{cfg.get('model')}` | git: `{manifest.get('git_commit')}` | created: {manifest.get('created_at')}")
    md.append(f"- Selection: {manifest.get('selection')} -> {len(task_ids)} tasks")
    md.append(f"- max_turns={cfg.get('max_turns')} timeout={cfg.get('timeout')}s "
              f"context_window={cfg.get('context_window')} skills={cfg.get('with_skills')} "
              f"mcp={'on' if cfg.get('mcp_config') else 'off'}")
    md.append("")
    md.append("| Mode | Done | Pass@1 | 95% CI | Avg in tok | Avg out tok | Avg peak ctx | Avg turns | Folded tasks | Avg time | Cost |")
    md.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for mode, rows in per_mode.items():
        s = _mode_stats(list(rows.values()), price_in, price_out, write_mult, read_mult)
        report["modes"][mode] = s
        cost = f"${s['total_cost_usd']:.2f}" if "total_cost_usd" in s else "-"
        md.append(
            f"| {mode} | {s['n']}/{len(task_ids)} | **{100 * s['pass_at_1']:.1f}%** ({s['correct']}) | "
            f"{100 * s['ci95'][0]:.1f}-{100 * s['ci95'][1]:.1f}% | {s['avg_input_tokens']:,.0f} | "
            f"{s['avg_output_tokens']:,.0f} | {s['avg_peak_input_tokens']:,.0f} | {s['avg_turns']:.1f} | "
            f"{s['tasks_with_fold']} | {s['avg_wall_time_s']:.0f}s | {cost} |"
        )
    md.append("")
    for mode, s in report["modes"].items():
        types = ", ".join(f"{t} {_pct(c, n)} ({c}/{n})" for t, (c, n) in sorted(s["by_type"].items()))
        levels = ", ".join(f"{lv} {_pct(c, n)} ({c}/{n})" for lv, (c, n) in sorted(s["by_level"].items()))
        md.append(f"- **{mode}** by type: {types}; by level: {levels}")
        md.append(f"  status: {s['status']}; forced final answers: {s['forced_final']}; "
                  f"fold triggers: {s['fold_triggers'] or '-'}; refused folds: {s['fold_refusals']}; "
                  f"prompt cache hit rate: {100 * s['cache_hit_rate']:.0f}%")

    if "fold" in per_mode and "nofold" in per_mode:
        common = sorted(set(per_mode["fold"]) & set(per_mode["nofold"]))
        a = per_mode["fold"]
        b = per_mode["nofold"]
        both = sum(a[t]["correct"] and b[t]["correct"] for t in common)
        fold_only = sum(a[t]["correct"] and not b[t]["correct"] for t in common)
        nofold_only = sum(b[t]["correct"] and not a[t]["correct"] for t in common)
        neither = len(common) - both - fold_only - nofold_only
        folded = [t for t in common if a[t]["folds"] > 0]
        paired = {
            "n": len(common),
            "both": both, "fold_only": fold_only, "nofold_only": nofold_only, "neither": neither,
            "mcnemar_p": _mcnemar_exact(fold_only, nofold_only),
            "folded_subset": {
                "n": len(folded),
                "fold_correct": sum(a[t]["correct"] for t in folded),
                "nofold_correct": sum(b[t]["correct"] for t in folded),
            },
        }
        report["paired"] = paired
        fs = paired["folded_subset"]
        md += [
            "",
            f"## Paired comparison (fold vs nofold, {len(common)} common tasks)",
            "",
            f"- Both correct: {both} | fold only: {fold_only} | nofold only: {nofold_only} | neither: {neither}",
            f"- Exact McNemar p = {paired['mcnemar_p']:.3f}"
            + ("  (not significant at 0.05; increase n before claiming a gain)" if paired["mcnemar_p"] >= 0.05 else ""),
            f"- On the {fs['n']} tasks where fold mode actually folded: "
            f"fold {_pct(fs['fold_correct'], fs['n'])} vs nofold {_pct(fs['nofold_correct'], fs['n'])}",
        ]

    report["markdown"] = "\n".join(md)
    _write_json(run_dir / "report.json", {k: v for k, v in report.items() if k != "markdown"})
    (run_dir / "report.md").write_text(report["markdown"] + "\n", encoding="utf-8")
    return report


def _load_mode_results(spec: str) -> tuple[str, dict[str, dict[str, Any]]]:
    """Load results for ``run`` or ``run:mode`` (mode defaults to fold)."""
    run, _, mode = spec.partition(":")
    mode = mode or "fold"
    rows: dict[str, dict[str, Any]] = {}
    for path in (RUNS_DIR / run / mode).glob("*/result.json"):
        r = _read_json(path)
        rows[r["task_id"]] = r
    if not rows:
        raise SystemExit(f"No results for {spec!r} under {RUNS_DIR}")
    return f"{run}:{mode}", rows


def compare_runs(specs: list[str], ids: set[str] | None = None, price_in: float | None = None,
                 price_out: float | None = None) -> dict[str, Any]:
    """Paired comparison of several run:mode result sets on their common tasks."""
    loaded = [_load_mode_results(s) for s in specs]
    common = set.intersection(*(set(rows) for _, rows in loaded))
    if ids:
        common &= ids
    tasks = sorted(common)
    out: dict[str, Any] = {"n": len(tasks), "arms": {}, "pairs": []}
    md = [f"# Paired comparison on {len(tasks)} common tasks", "",
          "| Arm | Pass@1 | 95% CI | Avg turns | Avg in tok | Avg out tok | Avg peak ctx | Folded tasks | Refused folds | Overflow | Timeout | Forced | Cost |",
          "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, rows in loaded:
        rs = [rows[t] for t in tasks]
        k = sum(r["correct"] for r in rs)
        lo, hi = _wilson(k, len(rs))
        cost = sum(task_cost(r, price_in, price_out) for r in rs) if price_in is not None and price_out is not None else None
        arm = {
            "correct": k, "pass_at_1": k / len(rs) if rs else 0.0, "ci95": [lo, hi],
            "avg_turns": _mean([r["turns"] for r in rs]),
            "avg_input_tokens": _mean([r["input_tokens"] for r in rs]),
            "avg_output_tokens": _mean([r["output_tokens"] for r in rs]),
            "avg_peak_input_tokens": _mean([r.get("peak_input_tokens", 0) for r in rs]),
            "tasks_with_fold": sum(r["folds"] > 0 for r in rs),
            "fold_refusals": sum(r.get("fold_refusals", 0) or 0 for r in rs),
            "overflow": sum(r["status"] == "context_overflow" for r in rs),
            "timeout": sum(r["status"] == "timeout" for r in rs),
            "forced_final": sum(bool(r.get("forced_final")) for r in rs),
            "cost_usd": cost,
        }
        out["arms"][label] = arm
        md.append(f"| {label} | **{100 * arm['pass_at_1']:.1f}%** ({k}) | {100 * lo:.1f}-{100 * hi:.1f}% | "
                  f"{arm['avg_turns']:.1f} | {arm['avg_input_tokens']:,.0f} | {arm['avg_output_tokens']:,.0f} | "
                  f"{arm['avg_peak_input_tokens']:,.0f} | {arm['tasks_with_fold']} | {arm['fold_refusals']} | "
                  f"{arm['overflow']} | {arm['timeout']} | {arm['forced_final']} | "
                  f"{'$%.3f' % cost if cost is not None else '-'} |")
    md += ["", "| A vs B | both | A only | B only | neither | McNemar p |", "|---|---:|---:|---:|---:|---:|"]
    for i in range(len(loaded)):
        for j in range(i + 1, len(loaded)):
            (la, a), (lb, b) = loaded[i], loaded[j]
            both = sum(a[t]["correct"] and b[t]["correct"] for t in tasks)
            a_only = sum(a[t]["correct"] and not b[t]["correct"] for t in tasks)
            b_only = sum(b[t]["correct"] and not a[t]["correct"] for t in tasks)
            p = _mcnemar_exact(a_only, b_only)
            out["pairs"].append({"a": la, "b": lb, "both": both, "a_only": a_only, "b_only": b_only,
                                 "neither": len(tasks) - both - a_only - b_only, "mcnemar_p": p})
            md.append(f"| {la} vs {lb} | {both} | {a_only} | {b_only} | {len(tasks) - both - a_only - b_only} | {p:.3f} |")
    out["markdown"] = "\n".join(md)
    return out


def cmd_compare(args: argparse.Namespace) -> None:
    ids = None
    if args.ids_file:
        ids = {line.strip() for line in Path(args.ids_file).read_text(encoding="utf-8").splitlines() if line.strip()}
    print(compare_runs(args.runs, ids, args.price_in, args.price_out)["markdown"])


def cmd_report(args: argparse.Namespace) -> None:
    run_dir = RUNS_DIR / args.name
    if not (run_dir / "manifest.json").exists():
        sys.exit(f"No run named {args.name!r} under {RUNS_DIR}")
    print(build_report(run_dir, args.price_in, args.price_out, args.cache_write_mult, args.cache_read_mult)["markdown"])


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m eval.run_gaia", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run (or resume) an evaluation")
    run.add_argument("--name", required=True, help="Run name; results go to eval/runs/<name>/")
    run.add_argument("--modes", default="fold", help="Comma list of: fold,nofold")
    run.add_argument("--types", default=None, help="Filter by problem type: text,mm,file")
    run.add_argument("--levels", default=None, help="Filter by GAIA level: 1,2,3")
    run.add_argument("--limit", type=int, default=None, help="Sample this many tasks (seeded)")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--ids-file", default=None, help="File with one task_id per line")
    run.add_argument("--data", default=str(DEFAULT_DATA))
    run.add_argument("--files-dir", default=str(DEFAULT_FILES))
    run.add_argument("--model", default=None, help="Defaults to MODEL / NOEMA_MODEL from .env")
    run.add_argument("--api-base", default=None, help="Override API base URL")
    run.add_argument("--max-turns", type=int, default=30, help="Tool-use turns per task")
    run.add_argument("--timeout", type=int, default=900, help="Wall-clock seconds per task")
    run.add_argument("--context-window", type=int, default=None,
                     help="Simulated context budget in tokens (e.g. 32000) to stress long-horizon behaviour")
    run.add_argument("--workers", type=int, default=1, help="Parallel task subprocesses")
    run.add_argument("--with-skills", action="store_true", help="Keep Skills retrieval/catalogue enabled")
    run.add_argument("--no-mcp", action="store_true", help="Run without MCP servers (no browser)")
    run.add_argument("--mcp-config", default=str(DEFAULT_MCP))
    run.add_argument("--workspace-root", default=str(DEFAULT_WORKSPACE_ROOT))
    run.add_argument("--retry-errors", action="store_true", help="Re-run tasks that errored or timed out")
    run.add_argument("--dry-run", action="store_true", help="Only print the selected tasks")
    run.add_argument("--price-in", type=float, default=None, help="USD per 1M input tokens")
    run.add_argument("--price-out", type=float, default=None, help="USD per 1M output tokens")
    run.add_argument("--cache-write-mult", type=float, default=1.25, help="Cache write price / input price")
    run.add_argument("--cache-read-mult", type=float, default=0.1, help="Cache read price / input price")
    run.add_argument("--budget-usd", type=float, default=None,
                     help="Stop scheduling new tasks once the run has spent this much (needs prices)")
    run.set_defaults(func=cmd_run)

    rep = sub.add_parser("report", help="Aggregate results of a run")
    rep.add_argument("--name", required=True)
    rep.add_argument("--price-in", type=float, default=None)
    rep.add_argument("--price-out", type=float, default=None)
    rep.add_argument("--cache-write-mult", type=float, default=1.25)
    rep.add_argument("--cache-read-mult", type=float, default=0.1)
    rep.set_defaults(func=cmd_report)

    cmp_ = sub.add_parser("compare", help="Paired comparison across runs, e.g. pilot:fold gated96:fold")
    cmp_.add_argument("--runs", nargs="+", required=True, help="run or run:mode (mode defaults to fold)")
    cmp_.add_argument("--ids-file", default=None, help="Restrict to these task ids")
    cmp_.add_argument("--price-in", type=float, default=None)
    cmp_.add_argument("--price-out", type=float, default=None)
    cmp_.set_defaults(func=cmd_compare)

    wk = sub.add_parser("worker", help=argparse.SUPPRESS)
    wk.add_argument("--input", required=True)
    wk.add_argument("--output", required=True)
    wk.set_defaults(func=cmd_worker)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
