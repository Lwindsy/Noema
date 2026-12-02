import asyncio
import builtins
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from agents.ci.environment import worktree_diff
from agents.ci.environment.workspace import run_git
from agents.ci.repair.fix_flow import run_fix
from agents.ci.repair.fix_state import BUDGET_KEYS, Budget, FixState
from agents.ci.repair.repair_session import STATE_HEADING, SYSTEM_PROMPT, ContextLimits, RepairSession
from agents.ci.repair.repair_tools import RepairTools
from agents.pricing import estimate_cost
from tests.mock_llm import MockLLM

KEY = "private-session-fixture-key"
H = dict(
    hypothesis="A changed format",
    evidence=["sample output"],
    verification="Run the check",
    expected_scope=["a.txt"],
)


def call(name, **args):
    return {"tool_calls": [(name, args)]}


def finish(outcome="submit", summary="Ready for gates"):
    return call("finish", outcome=outcome, summary=summary)


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def make_session(env, tmp_path, monkeypatch):
    repo = Path.cwd()
    run_git(repo, "init", "--template=")
    run_git(repo, "add", "-A")
    run_git(repo, "-c", "user.name=Fixture", "-c", "user.email=test@example.invalid", "commit", "-m", "base")
    base = run_git(repo, "rev-parse", "HEAD").stdout.strip()
    monkeypatch.setattr(builtins, "input", lambda *_: pytest.fail("unexpected interactive input"))
    monkeypatch.setenv("FIXTURE_REPAIR_KEY", KEY)
    monkeypatch.delenv("NOEMA_PRICE_IN", raising=False)
    monkeypatch.delenv("NOEMA_PRICE_OUT", raising=False)
    servers = []

    def make(protocol, script, *, limits=None, server_cls=MockLLM, skills_injected=(), **options):
        mock = server_cls(script).start()
        servers.append(mock)
        dossier = dict(
            task_id="test",
            failing=dict(job="test", step="check", command="pytest", exit_code=1, located_by="step"),
            errors=[],
            matrix_affected=[],
            changes=None,
            env={},
            log_tail="fixture log",
        )
        state = FixState.create(tmp_path / "state", "test", dossier, {"category": "code"})
        backend = Mock()
        backend.run.return_value = (0, "done")
        tools = RepairTools(repo, state, backend, object(), skills_injected=skills_injected)
        session = RepairSession(
            state=state,
            tools=tools,
            budget=Budget(dict(dict.fromkeys(BUDGET_KEYS), **(limits or {}))),
            workspace=repo,
            base=base,
            model="fixture-model",
            protocol=protocol,
            api_base=mock.openai_base if protocol == "openai" else mock.anthropic_base,
            api_key_env="FIXTURE_REPAIR_KEY",
            trace_path=tmp_path / "trace.jsonl",
            **options,
        )
        return session, mock

    yield make
    for server in servers:
        server.stop()
        server._server.server_close()


@pytest.mark.parametrize("turns,requests,prior_receipt", [(0, 0, False), (3, 2, False), (3, 2, True)])
def test_injection_receipt_marks_first_actual_request(make_session, tmp_path, turns, requests, prior_receipt):
    session, mock = make_session(
        "openai",
        [call("read_file", file_path="a.txt"), finish("give_up")],
        limits={"turns": turns},
        skills_text="Example skill",
        skills_injected=["example"],
    )
    if prior_receipt:
        (tmp_path / "trace.jsonl").write_text('{"event":"skill_injection"}\n', encoding="utf-8")
    session.run()
    events = [r["event"] for r in rows(tmp_path / "trace.jsonl")]
    assert len(mock.requests) == requests
    assert events.count("skill_injection") == int(requests > 0)
    if requests:
        assert events.index("skill_injection") < events.index("model_call")
        assert "Example skill" in json.dumps(mock.requests[0])


def test_finish_declarations_reach_result_json(make_session):
    script = [call("finish", outcome="give_up", summary="Tried a", skills_used=["a", "unknown"])]
    session, _ = make_session("openai", script, skills_injected=["a", "b"])
    out = session.state.directory
    run_fix(
        task=session.state.task_id,
        arm="repo-skill",
        model=session.model,
        state=session.state,
        session=session,
        workspace=session.workspace,
        base=session.base,
        adapter=None,
        gates={},
        budget=session.budget,
        max_rounds=1,
        out_dir=out,
    )
    result = json.loads((out / "result.json").read_bytes())
    assert result["verdict"] == "gave_up" and result["finish_called"] is True and result["skills_used"] == ["a"]


def history(request, protocol):
    messages = request["messages"]
    tail = messages[-1]
    assert tail["role"] == "user" and STATE_HEADING in json.dumps(tail)
    assert all(STATE_HEADING not in json.dumps(m) for m in messages[:-1])
    if protocol == "anthropic":
        # Compare stored content independent of the wire-only moving cache annotation.
        logical = []
        for msg in messages[:-1]:
            content = msg["content"]
            if isinstance(content, list):
                content = [{k: v for k, v in block.items() if k != "cache_control"} for block in content]
                if len(content) == 1 and content[0]["type"] == "text":
                    content = content[0]["text"]
            logical.append(dict(role=msg["role"], content=content))
        return logical
    return messages[:-1]


def marked_history_prefix(request):
    """Flatten actual wire blocks, retaining roles and the position of each breakpoint."""
    assert request["system"] == [dict(type="text", text=SYSTEM_PROMPT, cache_control={"type": "ephemeral"})]
    assert [i for i, t in enumerate(request["tools"]) if "cache_control" in t] == [len(request["tools"]) - 1]
    assert request["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    blocks, marks = [], []
    for msg in request["messages"]:
        content = msg["content"]
        if isinstance(content, str):
            content = [dict(type="text", text=content)]
        for block in content:
            if "cache_control" in block:
                assert block["cache_control"] == {"type": "ephemeral"}
                marks.append(len(blocks))
            blocks.append((msg["role"], {k: v for k, v in block.items() if k != "cache_control"}))
    assert blocks[-1][1]["text"].startswith(STATE_HEADING)
    assert marks == [len(blocks) - 2]
    return blocks[: marks[0] + 1]


@pytest.mark.parametrize("compress", [False, True])
def test_anthropic_previous_breakpoint_matches_next_wire_prefix(make_session, compress):
    script = [
        call("read_file", file_path="a.txt"),
        call("read_file", file_path="b.txt"),
        call("record_hypothesis", **H),
        finish(),
        call("read_file", file_path="b.txt"),
        finish("give_up"),
    ]
    if compress:
        script[1]["input_tokens"] = 90000
    session, mock = make_session("anthropic", script, context_limits=ContextLimits(window_tokens=100000))
    session.workspace.joinpath("a.txt").write_text("long tool evidence " * 100, encoding="utf-8")
    assert session.run()["outcome"] == "submit" and len(mock.requests) == 4
    assert session.continue_with("A gate requested another check.")["outcome"] == "give_up"
    prefixes = [marked_history_prefix(request) for request in mock.requests]
    hits = [old == new[: len(old)] for old, new in zip(prefixes, prefixes[1:])]
    # Pair 1 -> 2 crosses the optional compression; pair 3 -> 4 crosses continue_with.
    assert hits == [True, not compress, True, True, True]


@pytest.mark.parametrize("known", [False, True])
def test_price_provenance_and_state_directory(make_session, tmp_path, monkeypatch, known):
    session, _ = make_session("openai", [finish("give_up")])
    if known:
        monkeypatch.setenv("NOEMA_PRICE_IN", "2")
        monkeypatch.setenv("NOEMA_PRICE_OUT", "8")
    assert session.state.directory == (tmp_path / "state").resolve()
    with pytest.raises(AttributeError):
        session.state.directory = tmp_path
    result = session.run()
    assert result["outcome"] == "give_up" and result["price_known"] is known
    trace = rows(tmp_path / "trace.jsonl")
    assert trace[0]["event"] == "session_start" and trace[0]["price_known"] is known
    assert trace[-1]["price_known"] is known
    assert result["cost_usd"] == estimate_cost("fixture-model", 100, 10)[0]


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_complete_session_and_immutable_prefix(protocol, make_session, tmp_path, monkeypatch):
    monkeypatch.setenv("NOEMA_PROMPT_CACHE", "0")
    monkeypatch.setattr("agents.agent.execute_tool", lambda *_: pytest.fail("unexpected built-in dispatcher"))
    script = [
        call("read_file", file_path="a.txt"),
        call("record_hypothesis", **H),
        call("bash", command="unused"),
        call("edit_file", file_path="a.txt", old_string="alpha", new_string="beta"),
        finish(),
    ]
    for step in script:
        step.update(input_tokens=100, cache_read=30, cache_write=10)
    session, mock = make_session(protocol, script, skills_text="fixture guidance")
    result = session.run()
    assert (result["outcome"], result["model_calls"], result["budget_key"]) == ("submit", 5, None)
    assert session.workspace.joinpath("a.txt").read_text() == "beta\n"
    saved = FixState.load(tmp_path / "state")
    assert saved.hypotheses[0]["status"] == "active" and saved.budget_used["turns"] == 5
    assert saved.budget_used["cost_usd"] == pytest.approx(result["cost_usd"])
    assert len(mock.requests) == 5 and not mock.side_queries and not mock.protocol_errors
    assert not list((tmp_path / "home").iterdir()) and not list((tmp_path / "state").glob("noema-snapshot-*"))
    previous = []
    for req in mock.requests:
        msgs = history(req, protocol)
        assert msgs[: len(previous)] == previous
        previous = msgs
        assert req["tools"] == mock.requests[0]["tools"]
        if protocol == "anthropic":
            assert req["system"] == [dict(type="text", text=SYSTEM_PROMPT, cache_control={"type": "ephemeral"})]
            assert req["tools"][-1]["cache_control"] == {"type": "ephemeral"}
            wire = [{k: v for k, v in t.items() if k != "cache_control"} for t in req["tools"]]
        else:
            assert msgs[0] == dict(role="system", content=SYSTEM_PROMPT)
            wire = [
                dict(
                    name=t["function"]["name"],
                    description=t["function"]["description"],
                    input_schema=t["function"]["parameters"],
                )
                for t in req["tools"]
            ]
        assert wire == session.tools.definitions()
    assert "Retrieved skills" in json.dumps(mock.requests[0]["messages"])
    assert "Error: unknown tool" in json.dumps(previous)
    final_state = json.dumps(mock.requests[-1]["messages"][-1])
    assert "A changed format" in final_state and "a.txt" in final_state and "+1 / -1" in final_state
    assert "diff --git" not in final_state
    trace = rows(tmp_path / "trace.jsonl")
    assert [r["event"] for r in trace] == ["session_start"] + ["model_call", "tool_call"] * 5 + ["session_end"]
    assert trace[5]["tool_calls"][0]["name"] == "bash" and not trace[6]["ok"]
    assert trace[1]["cache_read_tokens"] == 30
    assert trace[1]["input_tokens"] == (140 if protocol == "anthropic" else 100)
    assert trace[1]["cache_write_tokens"] == (10 if protocol == "anthropic" else 0)


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_feedback_and_give_up(protocol, make_session, tmp_path):
    script = [
        call("record_hypothesis", **H),
        finish(),
        call("record_hypothesis", **dict(H, hypothesis="Another cause"), refuted_by="A check disproved it"),
        finish("give_up", "Insufficient evidence"),
    ]
    session, mock = make_session(protocol, script)
    assert session.run()["outcome"] == "submit"
    session.state.record_attempt(session.workspace, session.base, "inner", "fixture failed", "fixture-signature")
    feedback = "Gate feedback\nThe reproduction still fails."
    assert session.continue_with(feedback)["outcome"] == "give_up"
    msgs = history(mock.requests[2], protocol)
    assert msgs[-1] == dict(role="user", content=feedback)
    before = history(mock.requests[1], protocol)
    assert msgs[: len(before)] == before
    last = json.dumps(mock.requests[-1]["messages"][-1])
    assert all(x in last for x in ["refuted", "A check disproved it", "fixture-signature", "fixture failed", "inner"])
    assert session.continue_with("again")["outcome"] == "error" and len(mock.requests) == 4
    assert len(session.tools.calls) == 4 and session.state.budget_used["turns"] == 4


@pytest.mark.parametrize(
    "key,limit,expected",
    [
        ("turns", 0, 0),
        ("turns", 1, 1),
        ("cost_usd", estimate_cost("fixture-model", 100, 10)[0], 1),
        ("hypotheses", 1, 2),
        ("outer_ci_runs", 0, 0),
    ],
)
def test_budget_blocks_the_next_request(make_session, key, limit, expected, tmp_path):
    script = [
        call("record_hypothesis", **H),
        call("record_hypothesis", **H, refuted_by="New evidence"),
        finish(),
    ]
    session, mock = make_session("openai", script, limits={key: limit})
    result = session.run()
    assert (result["outcome"], result["budget_key"], result["model_calls"]) == (
        "budget_exhausted",
        key,
        expected,
    )
    assert len(mock.requests) == expected and FixState.load(tmp_path / "state").budget_used["turns"] == expected


def test_tool_time_counts_before_another_call(make_session, tmp_path):
    now = [0.0]
    session, mock = make_session(
        "anthropic",
        [call("run_command", cmd="fixture"), finish("give_up")],
        clock=lambda: now[0],
        limits={"seconds": 5},
    )

    def run(*_):
        now[0] += 5
        return 0, "done"

    session.tools.backend.run.side_effect = run
    result = session.run()
    assert result["budget_key"] == "seconds" and result["seconds"] == 5
    assert len(mock.requests) == 1 and FixState.load(tmp_path / "state").budget_used["seconds"] == 5


def test_two_text_turns_remind_once_and_charge(make_session):
    session, mock = make_session("openai", [{"text": "I think it is fixed"}, {"text": "done"}])
    result = session.run()
    assert result["outcome"] == "no_finish" and session.state.budget_used["turns"] == len(mock.requests) == 2
    assert "call finish" in mock.requests[1]["messages"][-2]["content"]


def test_text_only_turn_cannot_send_a_reminder_over_budget(make_session):
    session, mock = make_session("anthropic", [{"text": "Investigation ended."}], limits={"turns": 1})
    result = session.run()
    assert (result["outcome"], result["budget_key"], result["model_calls"]) == (
        "budget_exhausted",
        "turns",
        1,
    )
    assert len(mock.requests) == 1


def test_usage_and_hypothesis_are_durable_before_the_next_request(make_session, tmp_path):
    observations = []

    def script(req, index):
        if index == 0:
            return call("record_hypothesis", **H)
        saved = FixState.load(tmp_path / "state")
        observations.append((saved.budget_used, saved.hypotheses))
        return finish()

    session, _ = make_session("openai", script)
    assert session.run()["model_calls"] == 2
    ((used, hypotheses),) = observations
    assert used["turns"] == 1 and used["cost_usd"] == estimate_cost("fixture-model", 100, 10)[0]
    assert hypotheses[0]["status"] == "active"


def test_unexpected_tool_exception_returns_only_safe_diagnostics(make_session, tmp_path, monkeypatch):
    session, mock = make_session("anthropic", [call("read_file", file_path="a.txt")])

    def fail(*args):
        raise RuntimeError(f"untrusted provider error {tmp_path} {KEY}")

    monkeypatch.setattr(session.tools, "execute", fail)
    result = session.run()
    public = json.dumps(result) + (tmp_path / "trace.jsonl").read_text(encoding="utf-8")
    assert result["outcome"] == "error" and result["model_calls"] == len(mock.requests) == 1
    assert KEY not in public and str(tmp_path) not in public
    assert not rows(tmp_path / "trace.jsonl")[-2]["ok"]


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
@pytest.mark.parametrize("pressure,compressed", [(70000, False), (90000, True)])
def test_compresses_only_older_process_and_keeps_state(protocol, make_session, pressure, compressed):
    script = [call("read_file", file_path="a.txt"), call("read_file", file_path="b.txt"), finish("give_up")]
    for turn in script:
        turn["input_tokens"] = pressure
    session, mock = make_session(protocol, script, context_limits=ContextLimits(window_tokens=100000, state_chars=512))
    session.workspace.joinpath("a.txt").write_text("first tool evidence " * 100, encoding="utf-8")
    assert session.run()["outcome"] == "give_up"
    messages = history(mock.requests[-1], protocol)
    assert ("Earlier tool output omitted" in json.dumps(messages)) is compressed
    assert ("first tool evidence" in json.dumps(messages)) is not compressed
    assert "beta" in json.dumps(messages)
    assert not mock.side_queries and not mock.protocol_errors
    tail = mock.requests[-1]["messages"][-1]["content"]
    block = tail if isinstance(tail, str) else tail[0]["text"]
    assert len(block) <= 512 and all(h in block for h in ("Changed files", "Hypotheses", "Attempts", "Budget"))


def test_trace_truncates_and_masks_credential(make_session, tmp_path, capsys, caplog):
    session, _ = make_session(
        "openai",
        [
            dict(text=KEY + "x" * 200, tool_calls=[("read_file", dict(file_path="a.txt"))]),
            finish("give_up", KEY + " end"),
        ],
        context_limits=ContextLimits(trace_chars=64),
    )
    caplog.set_level("DEBUG", logger="openai._base_client")
    result = session.run()
    trace = (tmp_path / "trace.jsonl").read_text(encoding="utf-8")
    assert result["outcome"] == "give_up" and KEY not in trace + json.dumps(result) + capsys.readouterr().out
    assert "[truncated]" in trace and "[REDACTED]" in trace and KEY not in caplog.text
    assert all(len(r.get("text", "")) <= 64 for r in rows(tmp_path / "trace.jsonl"))


@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_model_error_is_bounded_and_sanitized(make_session, tmp_path, capsys, caplog, protocol):
    class Broken(MockLLM):
        def _handler(self):
            parent = super()._handler()
            mock = self

            class Handler(parent):
                def _openai(self, req):
                    mock.requests.append(req)
                    self._json(
                        400,
                        {"error": {"message": "Unsupported tools " + KEY + " sk-" + "x" * 30 + " " + str(tmp_path)}},
                    )

                _anthropic = _openai

            return Handler

    session, mock = make_session(protocol, [], server_cls=Broken)
    caplog.set_level("DEBUG", logger="openai._base_client")
    result = session.run()
    assert result["outcome"] == "error" and result["model_calls"] == len(mock.requests) == 1
    public = json.dumps(result) + (tmp_path / "trace.jsonl").read_text(encoding="utf-8") + capsys.readouterr().out
    assert KEY not in public and KEY not in caplog.text
    assert str(tmp_path) not in public and "Authorization" not in public
    event = rows(tmp_path / "trace.jsonl")[1]
    assert event["stop_reason"] == "error" and event["http_status"] == 400
    assert event["error_type"] in result["summary"] and "HTTP 400" in result["summary"]
    assert "Unsupported tools" in event["message"] in result["summary"] and "sk-" + "x" * 30 not in public


@pytest.mark.parametrize("effort", [None, "none"])
def test_reasoning_effort_on_repair_and_auxiliary_requests(make_session, effort):
    from agents.ci.repair.repair_session import _RepairAgent

    session, mock = make_session("openai", [finish("give_up")], reasoning_effort=effort)
    assert session.run()["outcome"] == "give_up"
    agent = _RepairAgent(session)
    create = AsyncMock(return_value=Mock(usage=None, choices=[]))
    agent._openai_client.chat.completions.create = create
    asyncio.run(agent._build_side_query()("system", "question"))
    asyncio.run(agent.close_client())
    for request in [mock.requests[0], create.call_args.kwargs]:
        assert ("reasoning_effort" in request) == (effort is not None) and request.get("reasoning_effort") == effort


def test_twenty_call_mock_cache_ratio(make_session, tmp_path):
    script = [call("read_file", file_path="a.txt") for _ in range(19)] + [finish("give_up")]
    for i, turn in enumerate(script):
        turn.update(input_tokens=1000, cache_read=900 if i else 0)
    session, _ = make_session("openai", script)
    assert session.run()["model_calls"] == 20
    calls = [r for r in rows(tmp_path / "trace.jsonl") if r["event"] == "model_call"]
    assert sum(r["cache_read_tokens"] for r in calls) / sum(r["input_tokens"] for r in calls) == 0.855


@pytest.mark.parametrize("base", ["HEAD", "absent-revision"])
def test_worktree_patch_uses_and_cleans_scratch_parent(tmp_path, base, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    parent = tmp_path / "state"
    parent.mkdir()
    run_git(repo, "init", "--template=")
    run_git(
        repo,
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=test@example.invalid",
        "commit",
        "--allow-empty",
        "-m",
        "base",
    )
    (repo / "new").write_bytes(b"added\n")
    original = worktree_diff._index
    seen = []

    def inspect(work, revision, scratch):
        assert scratch.parent == parent
        seen.append(scratch)
        return original(work, revision, scratch)

    monkeypatch.setattr(worktree_diff, "_index", inspect)
    if base == "HEAD":
        patch, paths = worktree_diff.worktree_patch(repo, base, scratch_parent=parent)
        assert paths == ["new"] and b"+added" in patch
    else:
        with pytest.raises(RuntimeError):
            worktree_diff.worktree_patch(repo, base, scratch_parent=parent)
    assert len(seen) == 1 and not list(parent.iterdir())
