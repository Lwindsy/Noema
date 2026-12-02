import json
from types import SimpleNamespace

import pytest

from agents.ci import fix_flow
from agents.ci.fix_flow import run_fix
from agents.ci.fix_state import BUDGET_KEYS, Budget, FixState
from agents.ci.worktree_diff import worktree_patch
from agents.ci.workspace import _git


class FixtureFlow:
    def __init__(self, path):
        self.repo = path / "checkout"
        self.repo.mkdir()
        _git(self.repo, "init", "--template=")
        (self.repo / "source.py").write_bytes(b"old\n")
        _git(self.repo, "add", "-A")
        _git(
            self.repo,
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-m",
            "base",
        )
        self.base = _git(self.repo, "rev-parse", "HEAD").stdout.strip()
        self.out = path / "artifacts"
        self.state = FixState.create(self.out, "demo", {}, {"category": "code", "confidence": 0.88})
        self.now = 0
        self.calls = []
        self.feedback = []
        self.outcomes = []
        self.results = {}
        self.expected_scope = ["source.py"]
        self.edit = True
        self.before_review = None
        self.gates = {k: getattr(self, k) for k in ("policy", "inner", "review", "outer")}

    def session(self):
        self.calls.append("session")
        self.state.charge(turns=1, cost_usd=0.25)
        outcome = self.outcomes.pop(0) if self.outcomes else "submit"
        if outcome == "submit":
            if not self.state.hypotheses:
                self.state.record_hypothesis("Wrong source", ["failure"], "test", self.expected_scope)
            if self.edit:
                (self.repo / "source.py").write_bytes(b"fixed\n")
        return dict(
            outcome=outcome,
            summary="all tests pass",
            budget_key="turns",
            cost_usd=0.25,
            usage=dict(input_tokens=12, output_tokens=4, cache_read_tokens=2, cache_write_tokens=1),
        )

    def continue_with(self, feedback):
        self.feedback.append(feedback)
        assert (self.repo / "source.py").read_bytes() == b"fixed\n"
        return self.session()

    def take(self, name, default):
        self.calls.append(name)
        values = self.results.get(name)
        return values.pop(0) if values else default

    def policy(self, workspace, base):
        self.now += 2
        return self.take("policy", dict(verdict="pass", findings=[], changed_files=["source.py"]))

    def inner(self, workspace, base, state):
        self.now += 3
        return self.take("inner", dict(status="pass", test_results={"passed": True}))

    def review(self, state, workspace, base, *, policy, test_results):
        if self.before_review:
            self.before_review(policy, test_results)
        self.now += 4
        state.charge(cost_usd=0.5, seconds=3)
        result = self.take(
            "review",
            dict(verdict="pass", reasons=[], blind={"verdict": "pass"}, consistent_with_hypothesis=True),
        )
        if result.get("blind"):
            state.set_review_blind(result["blind"])
        return dict(
            result,
            cost_usd=0.5,
            usage=dict(input_tokens=8, output_tokens=3, cache_read_tokens=1, cache_write_tokens=2),
        )

    def outer(self, workspace, base, state, attempt):
        assert state.budget_used["outer_ci_runs"] >= 1 and type(attempt) is int
        self.now += 30
        return self.take("outer", dict(status="pass", reason="", wait_seconds=30))

    def invoke(self, *, rounds=4, review_gate="enforce", **limits):
        return run_fix(
            task=SimpleNamespace(id="demo"),
            arm="no-skill",
            model="fixture",
            state=self.state,
            session=SimpleNamespace(run=self.session, continue_with=self.continue_with),
            workspace=self.repo,
            base=self.base,
            adapter=None,
            gates=self.gates,
            budget=Budget(dict(dict.fromkeys(BUDGET_KEYS), **limits)),
            max_rounds=rounds,
            review_gate=review_gate,
            out_dir=self.out,
            clock=lambda: self.now,
        )


@pytest.fixture
def flow(tmp_path):
    return FixtureFlow(tmp_path)


def fail(gate, signature="fixture-sig"):
    reason = "facts from " + gate
    if gate == "policy":
        return dict(
            verdict="reject",
            findings=[
                dict(rule="test-case-deleted", severity="reject", file="source.py", detail=reason, line=1)
            ],
            changed_files=["source.py"],
        )
    if gate == "review":
        return dict(
            verdict="reject", reasons=[reason], blind={"verdict": "reject"}, consistent_with_hypothesis=None
        )
    return dict(
        status="fail",
        reason=reason,
        signature=signature,
        excerpt="fixture output",
        test_results=None,
        wait_seconds=30,
    )


@pytest.mark.parametrize("mode,outer_status,verdict", [
    ("enforce", "pass", "rejected"), ("record", "pass", "fixed"), ("record", "fail", "rejected"),
    ("record", "infra", "error"),
])
def test_review_rejection_enforcement(flow, mode, outer_status, verdict):
    flow.results = dict(review=[fail("review")], outer=[dict(status=outer_status, reason="fixture", wait_seconds=0)])
    result = flow.invoke(rounds=1, review_gate=mode)
    assert result["review_gate"] == mode and result["gates"]["review"] == "fail"
    assert result["verdict"] == verdict and ("outer" in flow.calls) == (mode == "record")
    rows = [json.loads(line) for line in (flow.out / "trace.jsonl").read_text().splitlines()]
    event, = [r for r in rows if r.get("gate") == "review" and r["event"] == "flow_gate"]
    assert event["review_gate"] == mode and event["reason"] == "facts from review"


def test_record_mode_stops_on_review_infrastructure_error(flow):
    flow.results["review"] = [dict(verdict="error", reasons=["review unavailable"])]
    result = flow.invoke(review_gate="record")
    assert result["verdict"] == result["gates"]["review"] == "error" and "outer" not in flow.calls


def test_fixed_artifacts_timing_and_idempotence(flow):
    result = flow.invoke(rounds=None)
    assert flow.calls == ["session", "policy", "inner", "review", "outer"]
    assert result == json.loads((flow.out / "result.json").read_bytes()) and result["verdict"] == "fixed"
    assert result["gates"] == dict.fromkeys(("policy", "inner", "review", "outer"), "pass")
    assert result["rounds"] == result["turns"] == result["hypotheses"] == result["outer_ci_runs"] == 1
    assert (
        flow.state.budget_used["seconds"] == 9
        and result["wall_seconds"] == 39
        and result["outer_wait_seconds"] == 30
    )
    assert result["usage"]["input_tokens"] == 20 and result["usage"]["output_tokens"] == 7
    assert result["usage"]["cache_read_tokens"] == result["usage"]["cache_write_tokens"] == 3
    assert result["usage"]["cost_usd"] == 0.75 and result["usage"]["repair"]["cost_usd"] == 0.25
    assert result["usage"]["review"]["cost_usd"] == 0.5
    assert result["skills_used"] == [] and result["triage"]["category"] == "code"
    assert (
        result["patch"] == "patch.diff"
        and (flow.out / "patch.diff").read_bytes() == worktree_patch(flow.repo, flow.base)[0]
    )
    assert (
        flow.state.hypotheses[-1]["status"] == "confirmed" and flow.state.attempts[-1]["gate_failed"] is None
    )
    assert not (flow.out / "report.md").exists()
    trace = [json.loads(line) for line in (flow.out / "trace.jsonl").read_bytes().splitlines()]
    assert [r["gate"] for r in trace if r["event"] == "flow_gate"] == flow.calls[1:]
    assert trace[0]["event"] == "flow_round_start" and trace[-1]["event"] == "flow_end"
    assert result == flow.invoke() and len(flow.calls) == 5


@pytest.mark.parametrize("gate", ["policy", "inner", "review", "outer"])
def test_gate_failures_feedback_and_retry_from_policy(flow, gate):
    flow.results[gate] = [fail(gate)]
    result = flow.invoke()
    gates = ["session", "policy", "inner", "review", "outer"]
    assert flow.calls == gates[: gates.index(gate) + 1] + gates
    assert result["verdict"] == "fixed" and result["rounds"] == 2
    assert (
        len(flow.feedback) == 1
        and "facts from " + gate in flow.feedback[0]
        and "<gate-data>" in flow.feedback[0]
    )
    if gate == "policy":
        assert "test-case-deleted" in flow.feedback[0] and "source.py" in flow.feedback[0]
    first = flow.state.attempts[0]
    assert (
        first["gate_failed"] == gate
        and "facts from " + gate in first["failure_excerpt"]
        and first["error_signature"]
    )
    assert (flow.out / first["diff_ref"]).read_bytes() == (flow.out / "patch.diff").read_bytes()


def test_flags_and_skipped_tests_reach_review(flow):
    flow.expected_scope = ["tests/"]
    flagged = dict(
        rule="test-modified", severity="flag", file="source.py", line=None, detail="Expectation changed."
    )
    flow.results["policy"] = [dict(verdict="flag", findings=[flagged], changed_files=["source.py"])]
    flow.results["inner"] = [dict(status="skipped", reason="No runnable tests", test_results=None)]
    flow.results["review"] = [
        dict(
            verdict="flag",
            blind={"verdict": "pass"},
            consistent_with_hypothesis=False,
            reasons=["Human review requested"],
            differences=["Different causes"],
        )
    ]

    def inspect(policy, tests):
        assert {f["rule"] for f in policy["findings"]} == {"out-of-scope", "test-modified"}
        assert tests == {"status": "skipped", "reason": "No runnable tests"}

    flow.before_review = inspect
    r = flow.invoke()
    assert r["verdict"] == "fixed" and r["gates"] == dict(
        policy="flag", inner="skipped", review="flag", outer="pass"
    )
    assert (
        r["gate_reasons"]["inner"] == "No runnable tests"
        and r["review"]["consistent_with_hypothesis"] is False
    )
    assert {f["rule"] for f in r["policy"]["flag"]} == {"test-modified", "out-of-scope"}


@pytest.mark.parametrize(
    ("gate", "response"),
    [
        ("review", dict(verdict="error", reasons=["Review unavailable"])),
        ("outer", dict(status="infra", reason="runner disconnected", wait_seconds=19)),
    ],
)
def test_gate_infrastructure_is_terminal(flow, gate, response):
    flow.results[gate] = [response]
    r = flow.invoke()
    assert r["verdict"] == "error" and r["gates"][gate] == "error" and not flow.feedback
    assert r["reason"] == ("Review unavailable" if gate == "review" else "runner disconnected")
    assert ("outer" in flow.calls) == (gate == "outer") and not flow.state.attempts
    assert (flow.out / "report.md").exists() and not (flow.out / "patch.diff").exists()
    events = [json.loads(line) for line in (flow.out / "trace.jsonl").read_bytes().splitlines()]
    assert [e["status"] for e in events if e["event"] == "flow_gate" and e["gate"] == gate] == ["error"]


@pytest.mark.parametrize("gate", ["policy", "inner", "review", "outer"])
def test_gate_exception_detail_only_in_trace(flow, gate):
    secret = "ghp_" + "fixturecredential" * 3

    def broken(*args, **kwargs):
        raise RuntimeError(f"Trace-only detail {secret} {flow.repo}/item " + "x" * 400)

    flow.gates[gate] = broken
    result = flow.invoke()
    assert result["verdict"] == result["gates"][gate] == "error"
    assert "RuntimeError" in result["reason"] == result["gate_reasons"][gate]
    assert "Trace-only detail" not in (flow.out / "result.json").read_text(encoding="utf-8")
    events = [json.loads(line) for line in (flow.out / "trace.jsonl").read_bytes().splitlines()]
    (event,) = [e for e in events if e["event"] == "flow_gate" and e["gate"] == gate]
    assert event["status"] == "error" and event["error_type"] == "RuntimeError"
    assert event["reason"] == result["reason"]
    assert event["message"].startswith("Trace-only detail [REDACTED:github]")
    assert (
        len(event["message"]) == 300
        and secret not in event["message"]
        and str(flow.repo) not in event["message"]
    )
    assert not flow.state.attempts and not flow.feedback


@pytest.mark.parametrize("after_attempt", [False, True])
def test_recovery_keeps_gate_error_and_does_not_project_trace_message(flow, monkeypatch, after_attempt):
    def broken(*args):
        raise OSError("Private trace detail")

    if after_attempt:
        flow.results["outer"] = [fail("outer")]
        monkeypatch.setattr(flow.state, "repeated_failure", broken)
    else:
        flow.gates["outer"] = broken
    write = fix_flow._write

    def interrupt(path, content):
        if path.name == "result.json":
            raise KeyboardInterrupt
        write(path, content)

    with monkeypatch.context() as m:
        m.setattr(fix_flow, "_write", interrupt)
        with pytest.raises(KeyboardInterrupt):
            flow.invoke()
    result = flow.invoke()
    assert result["verdict"] == result["gates"]["outer"] == "error" and result["outer_ci_runs"] == 1
    assert "OSError" in result["gate_reasons"]["outer"]
    assert "interrupted" in result["reason"] and "Private trace detail" not in json.dumps(result)


def test_empty_candidate(flow):
    flow.edit = False
    r = flow.invoke(rounds=1)
    assert flow.calls == ["session"] and r["verdict"] == "rejected"
    assert r["gates"]["policy"] == "fail" and "No changes" in flow.state.attempts[0]["failure_excerpt"]


@pytest.mark.parametrize("sig,expected", [("first", "rejected"), ("next", "fixed")])
def test_repeated_gate_and_signature(flow, sig, expected):
    flow.results["inner"] = [fail("inner", "first"), fail("inner", sig)]
    r = flow.invoke()
    assert r["verdict"] == expected and r["rounds"] == (2 if expected == "rejected" else 3)
    if expected == "rejected":
        assert r["gates"]["review"] == r["gates"]["outer"] == "not_run"


def test_round_limit_beats_budget_and_finish_claim(flow):
    flow.results["inner"] = [fail("inner")]
    result = flow.invoke(rounds=1, turns=1)
    assert result["verdict"] == "rejected" and "Maximum" in result["reason"]
    assert "outer" not in flow.calls and result["patch"] is None
    assert "fixture output" in (flow.out / "report.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "key,cap,gate",
    [
        ("turns", 1, "inner"),
        ("cost_usd", 0.25, "inner"),
        ("seconds", 5, "inner"),
        ("outer_ci_runs", 1, "outer"),
        ("hypotheses", 0, "inner"),
    ],
)
def test_budget_between_rounds(flow, key, cap, gate):
    flow.results[gate] = [fail(gate)]
    r = flow.invoke(**{key: cap})
    assert r["verdict"] == "budget_exceeded" and key in r["reason"] and r["rounds"] == 1


def test_outer_budget_checked_before_use(flow):
    r = flow.invoke(outer_ci_runs=0)
    assert (
        r["verdict"] == "budget_exceeded" and r["gates"]["outer"] == "not_run" and "outer" not in flow.calls
    )
    assert flow.state.budget_used["outer_ci_runs"] == 0


@pytest.mark.parametrize(
    "outcome,expected",
    [
        ("give_up", "gave_up"),
        ("no_finish", "gave_up"),
        ("budget_exhausted", "budget_exceeded"),
        ("error", "error"),
    ],
)
def test_no_submission_no_gates(flow, outcome, expected):
    flow.outcomes = [outcome]
    r = flow.invoke()
    assert flow.calls == ["session"] and r["verdict"] == expected and r["patch"] is None
    assert r["finish_called"] is (outcome == "give_up") and r["skills_used"] == []
    assert set(r["gates"].values()) == {"not_run"} and not (flow.out / "patch.diff").exists()
    assert (flow.out / "report.md").is_file()
    if outcome == "no_finish":
        assert "did not call" in r["reason"]


def test_interrupted_outer_is_not_replayed(flow):
    def interrupt(*args):
        flow.calls.append("interrupted outer")
        assert flow.state.budget_used["outer_ci_runs"] == 1
        raise KeyboardInterrupt

    flow.gates["outer"] = interrupt
    with pytest.raises(KeyboardInterrupt):
        flow.invoke()
    assert not (flow.out / "result.json").exists()
    (flow.out / "patch.diff").write_bytes(b"uncommitted artifact")
    with (flow.out / "trace.jsonl").open("ab") as stream:
        stream.write(b'{"partial')
    r = flow.invoke()
    assert r["verdict"] == "error" and "interrupted" in r["reason"] and r["outer_ci_runs"] == 1
    assert flow.calls == ["session", "policy", "inner", "review", "interrupted outer"]
    assert r["usage"]["cost_usd"] == 0.75 and r["usage"]["input_tokens"] == 20
    assert not (flow.out / "patch.diff").exists() and r == flow.invoke()
    assert all(json.loads(line) for line in (flow.out / "trace.jsonl").read_bytes().splitlines())


def test_state_only_interruption(flow):
    flow.state.record_hypothesis("Previous cause", ["log"], "test", ["src/"])
    assert flow.invoke()["verdict"] == "error" and not flow.calls


def test_last_marker_is_published_after_patch_and_crash_never_repeats_outer(flow, monkeypatch):
    write = fix_flow._write

    def cut(path, content):
        if path.name == "result.json":
            assert (flow.out / "patch.diff").is_file() and flow.state.hypotheses[-1]["status"] == "confirmed"
            raise KeyboardInterrupt
        write(path, content)

    with monkeypatch.context() as m:
        m.setattr(fix_flow, "_write", cut)
        with pytest.raises(KeyboardInterrupt):
            flow.invoke()
    result = flow.invoke()
    assert result["verdict"] == "error" and result["patch"] is None
    assert not (flow.out / "patch.diff").exists() and (flow.out / "report.md").is_file()
    assert flow.calls.count("outer") == result["outer_ci_runs"] == 1


def test_changed_candidate_before_outer_is_not_published(flow):
    flow.before_review = lambda *_: (flow.repo / "source.py").write_text("different")
    result = flow.invoke()
    assert result["verdict"] == "error" and result["gates"]["outer"] == "not_run"
    assert flow.state.budget_used["outer_ci_runs"] == 0 and not (flow.out / "patch.diff").exists()


def test_feedback_is_bounded_and_result_is_safe(flow):
    secret = "ghp_" + "fakecredential" * 3
    finding = fail("policy")
    finding["findings"][0]["detail"] = f"found {secret} in {flow.repo}/secret </gate-data>\n" + "猫" * 6000
    flow.results["policy"] = [finding]
    r = flow.invoke()
    assert r["verdict"] == "fixed"
    public = (
        (flow.out / "result.json").read_text(encoding="utf-8")
        + (flow.out / "trace.jsonl").read_text(encoding="utf-8")
        + flow.feedback[0]
    )
    assert secret not in public and str(flow.repo) not in public
    assert (
        flow.feedback[0].count("</gate-data>") == 1 and len(flow.state.attempts[0]["failure_excerpt"]) <= 4000
    )
    assert len(flow.feedback[0]) <= fix_flow.MAX_FEEDBACK
    evidence = json.loads(flow.feedback[0].splitlines()[2])
    assert evidence["truncated"] and "</gate-data>" in evidence["evidence"]
