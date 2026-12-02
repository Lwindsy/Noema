"""End-to-end tests of the GAIA worker against a local mock OpenAI-compatible server.

They exercise the real Noema Agent loop (tool execution, folding, turn budget)
without any network access or API cost.
"""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


class MockState:
    def __init__(self, scenario: str):
        self.scenario = scenario
        self.stream_calls = 0
        self.requests: list[dict] = []
        self.protocol_errors: list[str] = []


def _validate_tool_pairing(messages: list[dict]) -> str | None:
    """Mimic the real API: every assistant tool_call must be answered by a tool message."""
    for i, m in enumerate(messages):
        if m.get("role") == "assistant" and m.get("tool_calls"):
            wanted = {tc["id"] for tc in m["tool_calls"]}
            have = set()
            for nxt in messages[i + 1 :]:
                if nxt.get("role") != "tool":
                    break
                have.add(nxt.get("tool_call_id"))
            if wanted - have:
                return f"tool_calls without results: {sorted(wanted - have)}"
    return None


def _make_handler(state: MockState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send_json(self, code: int, payload: dict):
            body = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not req.get("stream"):
                # Side queries (memory selection, folding summaries).
                return self._send_json(
                    200,
                    {
                        "id": "side",
                        "object": "chat.completion",
                        "created": 0,
                        "model": "mock",
                        "choices": [
                            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "[]"}}
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
                    },
                )

            state.requests.append(req)
            messages = req["messages"]
            err = _validate_tool_pairing(messages)
            if err:
                state.protocol_errors.append(err)
                return self._send_json(400, {"error": {"message": err, "type": "invalid_request_error"}})

            state.stream_calls += 1
            n = state.stream_calls
            last = messages[-1]
            last_text = last.get("content") if isinstance(last.get("content"), str) else ""
            tool_call = {
                "index": 0,
                "id": f"call_{n}",
                "type": "function",
                "function": {"name": "run_shell", "arguments": json.dumps({"command": "echo 2"})},
            }

            if state.scenario == "solve":
                answer = (
                    "The shell printed 2.\nFINAL ANSWER: 2" if any(m.get("role") == "tool" for m in messages) else None
                )
            elif state.scenario == "loop":
                answer = "Best guess.\nFINAL ANSWER: 7" if "tool-use budget" in (last_text or "") else None
            elif state.scenario == "long":
                answer = "FINAL ANSWER: 2" if n >= 4 else None
            else:
                answer = "FINAL ANSWER: ?"

            prompt_tokens = 8000 * len(messages) if state.scenario == "long" else 500 * len(messages)
            delta = (
                {"role": "assistant", "content": answer} if answer else {"role": "assistant", "tool_calls": [tool_call]}
            )
            chunks = [
                {
                    "id": "c",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "mock",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                },
                {
                    "id": "c",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "mock",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop" if answer else "tool_calls"}],
                },
                {
                    "id": "c",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "mock",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": 20,
                        "total_tokens": prompt_tokens + 20,
                    },
                },
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for c in chunks:
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


@pytest.fixture
def mock_server():
    servers = []

    def start(scenario: str) -> tuple[MockState, str]:
        state = MockState(scenario)
        server = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return state, f"http://127.0.0.1:{server.server_address[1]}/v1"

    yield start
    for s in servers:
        s.shutdown()


def _run_worker(tmp_path: Path, base_url: str, mode: str, **overrides) -> dict:
    ws = tmp_path / f"ws-{mode}"
    ws.mkdir()
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    inp = {
        "task_id": "t1",
        "question": "What does `echo 2` print?",
        "file_name": "",
        "mode": mode,
        "model": "mock-model",
        "api_base": None,
        "max_turns": 10,
        "context_window": None,
        "with_skills": False,
    }
    inp.update(overrides)
    (tmp_path / f"in-{mode}.json").write_text(json.dumps(inp), encoding="utf-8")

    env = {
        k: v
        for k, v in os.environ.items()
        if not k.upper().endswith(("API_KEY", "BASE_URL", "_PROXY")) and k not in ("API", "APIKEY", "MODEL")
    }
    env.update(
        {
            "API": base_url,
            "APIKEY": "test-key",
            "NO_PROXY": "127.0.0.1,localhost",
            "HOME": str(home),
            "USERPROFILE": str(home),
            "PYTHONPATH": str(REPO_ROOT),
            "PYTHONUTF8": "1",
            "NOEMA_AUTO_SKILL_EVOLUTION": "0",
        }
    )
    out_path = tmp_path / f"out-{mode}.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "eval.run_gaia",
            "worker",
            "--input",
            str(tmp_path / f"in-{mode}.json"),
            "--output",
            str(out_path),
        ],
        cwd=ws,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out_path.exists(), proc.stdout + proc.stderr
    out = json.loads(out_path.read_text(encoding="utf-8"))
    out["_trajectory_exists"] = (tmp_path / "trajectory.json").exists()
    return out


def _tool_names(req: dict) -> set[str]:
    return {t["function"]["name"] for t in req.get("tools", [])}


def test_fold_mode_solves_with_tool_call(tmp_path, mock_server):
    state, url = mock_server("solve")
    out = _run_worker(tmp_path, url, "fold")
    assert out["status"] == "ok", out
    assert out["final_answer"] == "2"
    assert out["tool_calls"] == {"run_shell": 1}
    assert out["_trajectory_exists"]
    assert "compact_context" in _tool_names(state.requests[0])


def test_nofold_mode_hides_folding(tmp_path, mock_server):
    state, url = mock_server("solve")
    out = _run_worker(tmp_path, url, "nofold")
    assert out["status"] == "ok", out
    req = state.requests[0]
    assert "compact_context" not in _tool_names(req)
    system = next(m["content"] for m in req["messages"] if m["role"] == "system")
    assert "compact_context" not in system


def test_turn_budget_triggers_forced_answer_with_valid_history(tmp_path, mock_server):
    state, url = mock_server("loop")
    out = _run_worker(tmp_path, url, "fold", max_turns=2)
    assert state.protocol_errors == []
    assert out["forced_final"] is True
    assert out["final_answer"] == "7"
    assert out["status"] == "ok"


def test_context_budget_fold_survives_nofold_overflows(tmp_path, mock_server):
    state, url = mock_server("long")
    fold = _run_worker(tmp_path, url, "fold", context_window=40000)
    assert fold["status"] == "ok", fold
    assert fold["folds"] >= 1
    assert fold["fold_triggers"].get("auto", 0) >= 1
    # Three run_shell calls happened even though folding replaced the history in between.
    assert fold["tool_calls"].get("run_shell") == 3

    state2, url2 = mock_server("long")
    nofold = _run_worker(tmp_path, url2, "nofold", context_window=40000)
    assert nofold["status"] == "context_overflow", nofold
    assert nofold["folds"] == 0
