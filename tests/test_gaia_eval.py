"""Unit tests for the GAIA evaluation harness (no network, no model calls)."""

import json
from types import SimpleNamespace

import pytest

from eval.gaia_scorer import extract_final_answer, question_scorer
from eval.run_gaia import (
    _close_dangling_tool_calls,
    _mcnemar_exact,
    _wilson,
    build_report,
    select_tasks,
)


# ----------------------------- scorer ------------------------------------- #


@pytest.mark.parametrize(
    "pred, gold, expected",
    [
        ("17", "17", True),
        ("17.0", "17", True),
        ("$1,234", "1234", True),
        ("45%", "45", True),
        ("seventeen", "17", False),
        ("Time-Parking 2: Parallel Universe", "Time-Parking 2: Parallel Universe", True),
        ("time parking 2 parallel universe", "Time-Parking 2: Parallel Universe", True),
        ("Paris", "paris", True),
        ("The Paris", "Paris", False),
        ("a, b, 3", "a,b,3", True),
        ("a; b; 3.0", "a, b, 3", True),
        ("a, b", "a, b, c", False),
        ("b, a, 3", "a, b, 3", False),
        (None, "17", False),
    ],
)
def test_question_scorer(pred, gold, expected):
    assert question_scorer(pred, gold) is expected


def test_extract_final_answer_takes_last_marker_and_strips_wrappers():
    text = "Draft FINAL ANSWER: 3\nreconsidering...\n**FINAL ANSWER: `42`**"
    assert extract_final_answer(text) == "42"
    assert extract_final_answer("FINAL ANSWER: [Paris]") == "Paris"
    assert extract_final_answer("final answer：北京") == "北京"
    assert extract_final_answer("no template here") is None
    assert extract_final_answer("") is None


# ----------------------------- selection ---------------------------------- #


def _tasks(n=30):
    return [
        {
            "task_id": f"t{i:02d}",
            "question": "q",
            "answer": "a",
            "level": 1 + i % 3,
            "type": ["text", "file", "mm"][i % 3],
            "file_name": "",
        }
        for i in range(n)
    ]


def test_select_tasks_is_deterministic_and_filtered():
    a = select_tasks(_tasks(), types={"text"}, levels=None, limit=5, seed=7, ids=None)
    b = select_tasks(list(reversed(_tasks())), types={"text"}, levels=None, limit=5, seed=7, ids=None)
    assert [t["task_id"] for t in a] == [t["task_id"] for t in b]
    assert len(a) == 5 and all(t["type"] == "text" for t in a)
    c = select_tasks(_tasks(), types=None, levels={2}, limit=None, seed=0, ids=None)
    assert all(t["level"] == 2 for t in c)


# ----------------------------- dangling tool calls ------------------------ #


def test_close_dangling_tool_calls_openai():
    agent = SimpleNamespace(
        use_openai=True,
        _openai_messages=[
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "tool_calls": [{"id": "c1"}, {"id": "c2"}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        ],
    )
    _close_dangling_tool_calls(agent)
    tool_ids = [m["tool_call_id"] for m in agent._openai_messages if m["role"] == "tool"]
    assert tool_ids == ["c1", "c2"]


def test_close_dangling_tool_calls_anthropic():
    agent = SimpleNamespace(
        use_openai=False,
        _anthropic_messages=[
            {"role": "user", "content": "u"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "x"},
                    {"type": "tool_use", "id": "a1", "name": "read_file", "input": {}},
                ],
            },
        ],
    )
    _close_dangling_tool_calls(agent)
    last = agent._anthropic_messages[-1]
    assert last["role"] == "user"
    assert last["content"][0]["tool_use_id"] == "a1"


# ----------------------------- statistics --------------------------------- #


def test_wilson_and_mcnemar():
    lo, hi = _wilson(25, 50)
    assert lo < 0.5 < hi and round(hi - lo, 2) == 0.27
    assert _mcnemar_exact(0, 0) == 1.0
    assert _mcnemar_exact(10, 0) < 0.01
    assert _mcnemar_exact(5, 5) == 1.0


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_build_report_paired(tmp_path):
    ids = ["a", "b", "c", "d"]
    _write(tmp_path / "manifest.json", {"name": "unit", "task_ids": ids, "config": {"model": "m"}})
    fold_correct = {"a": True, "b": True, "c": False, "d": False}
    nofold_correct = {"a": True, "b": False, "c": True, "d": False}
    for mode, table in (("fold", fold_correct), ("nofold", nofold_correct)):
        for tid in ids:
            _write(
                tmp_path / mode / tid / "result.json",
                {
                    "task_id": tid,
                    "mode": mode,
                    "level": 1,
                    "type": "text",
                    "correct": table[tid],
                    "status": "ok",
                    "input_tokens": 1000,
                    "output_tokens": 100,
                    "peak_input_tokens": 800,
                    "turns": 3,
                    "wall_time_s": 10.0,
                    "folds": 1 if (mode == "fold" and tid in "ab") else 0,
                    "fold_triggers": {"tool": 1} if (mode == "fold" and tid in "ab") else {},
                },
            )
    report = build_report(tmp_path, price_in=1.0, price_out=2.0)
    assert report["modes"]["fold"]["correct"] == 2
    assert report["modes"]["nofold"]["correct"] == 2
    paired = report["paired"]
    assert (paired["both"], paired["fold_only"], paired["nofold_only"], paired["neither"]) == (1, 1, 1, 1)
    assert paired["folded_subset"] == {"n": 2, "fold_correct": 2, "nofold_correct": 1}
    assert report["modes"]["fold"]["total_cost_usd"] == pytest.approx((4000 * 1 + 400 * 2) / 1e6)
    assert (tmp_path / "report.md").exists()


# ----------------------------- cost & budget ------------------------------ #


def test_task_cost_prices_cache_reads_and_writes():
    from eval.run_gaia import task_cost

    r = {
        "input_tokens": 1_000_000,
        "cache_read_tokens": 800_000,
        "cache_write_tokens": 100_000,
        "output_tokens": 100_000,
    }
    # 100k uncached @0.10 + 100k writes @0.125 + 800k reads @0.01 + 100k output @0.50
    assert task_cost(r, 0.10, 0.50) == pytest.approx(0.0805)
    assert task_cost({"input_tokens": 1_000_000, "output_tokens": 0}, 0.10, 0.50) == pytest.approx(0.10)


def test_budget_stops_scheduling_and_keeps_complete_pairs(tmp_path, monkeypatch):
    import eval.run_gaia as rg

    data = [
        {"task_id": f"t{i}", "Question": "q", "Level": 1, "file_name": "", "answer": "1", "problem_type": "text"}
        for i in range(5)
    ]
    (tmp_path / "all.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(rg, "RUNS_DIR", tmp_path / "runs")
    calls = []

    def fake_run_one(task, mode, cfg, run_dir, workspace_root):
        calls.append((task["task_id"], mode))
        r = {
            "task_id": task["task_id"],
            "mode": mode,
            "level": 1,
            "type": "text",
            "question": "q",
            "answer": "1",
            "prediction": "1",
            "correct": True,
            "status": "ok",
            "error": None,
            "forced_final": False,
            "wall_time_s": 1.0,
            "input_tokens": 1_000_000,
            "output_tokens": 0,
            "cache_read_tokens": 0,
            "cache_write_tokens": 0,
            "peak_input_tokens": 0,
            "turns": 1,
            "llm_calls": 1,
            "tool_calls": {},
            "folds": 0,
            "fold_triggers": {},
            "workspace": "",
        }
        _write(run_dir / mode / task["task_id"] / "result.json", r)
        return r

    monkeypatch.setattr(rg, "run_one", fake_run_one)
    args = [
        "run",
        "--name",
        "b",
        "--data",
        str(tmp_path / "all.json"),
        "--modes",
        "fold,nofold",
        "--price-in",
        "1",
        "--price-out",
        "1",
        "--budget-usd",
        "3.5",
        "--no-mcp",
    ]
    rg.main(args)
    # Each job costs $1: scheduling stops once $3.5 is reached, leaving two complete pairs.
    assert calls == [("t0", "fold"), ("t0", "nofold"), ("t1", "fold"), ("t1", "nofold")]
    # Re-running with a larger budget resumes where it stopped, counting what was already spent.
    calls.clear()
    rg.main(args[:-3] + ["--budget-usd", "5.5", "--no-mcp"])
    assert calls == [("t2", "fold"), ("t2", "nofold")]


def test_compare_runs_pairs_arms_on_common_tasks(tmp_path, monkeypatch):
    import eval.run_gaia as rg

    monkeypatch.setattr(rg, "RUNS_DIR", tmp_path)

    def put(run, mode, tid, correct, turns=5, folds=0):
        _write(
            tmp_path / run / mode / tid / "result.json",
            {
                "task_id": tid,
                "correct": correct,
                "turns": turns,
                "input_tokens": 1000,
                "output_tokens": 10,
                "peak_input_tokens": 500,
                "folds": folds,
                "status": "ok",
                "forced_final": False,
            },
        )

    for tid, a, b in [("t1", True, True), ("t2", True, False), ("t3", False, True), ("t4", False, False)]:
        put("pilot", "fold", tid, a, folds=1)
        put("gated", "fold", tid, b)
    put("pilot", "fold", "only_in_pilot", True)
    out = rg.compare_runs(["pilot:fold", "gated"], price_in=0.1, price_out=0.5)
    assert out["n"] == 4
    assert out["arms"]["pilot:fold"]["correct"] == 2 and out["arms"]["gated:fold"]["correct"] == 2
    assert out["arms"]["pilot:fold"]["tasks_with_fold"] == 4
    (pair,) = out["pairs"]
    assert (pair["both"], pair["a_only"], pair["b_only"], pair["neither"]) == (1, 1, 1, 1)
    restricted = rg.compare_runs(["pilot:fold", "gated"], ids={"t1", "t2"})
    assert restricted["n"] == 2
