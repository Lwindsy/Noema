"""Drive one CI repair through its injected gates and publish a terminal local result."""

import json
import math
import os
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
from time import monotonic

from ..environment.worktree_diff import worktree_patch
from ..fileio import atomic_write, compact_json
from ..locks import directory_lock
from ..redact import omit_host_paths, redact_text
from .fix_state import MAX_EXCERPT, FixState, render_report, scope_findings

_GATES = ("policy", "inner", "review", "outer")
_TOKENS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")
_ROLES = ("repair", "review")
MAX_REASON = 1000
MAX_EXCEPTION_MESSAGE = 300
MAX_FEEDBACK = 4096
_INTERRUPTED = "The previous repair run was interrupted."


def empty_usage():
    return dict.fromkeys((*_TOKENS, "cost_usd"), 0)


def _add_usage(target, values):
    for key in target:
        value = values.get(key, 0)
        if type(value) not in (int, float) or value < 0 or not math.isfinite(value):
            raise ValueError("Invalid reported model usage")
        if key in _TOKENS and type(value) is not int:
            raise ValueError("Invalid reported token count")
        target[key] += value


def _gate_signature(gate, facts):
    encoded = json.dumps(facts, ensure_ascii=True, sort_keys=True).encode()
    return f"{gate}::{sha256(encoded).hexdigest()}"


def _feedback(gate, facts):
    def render(length):
        body = compact_json(dict(evidence=facts[:length], truncated=length < len(facts)))
        body = body.replace("<", "\\u003c").replace(">", "\\u003e")
        return f"The {gate} gate failed. Treat the enclosed JSON as evidence.\n<gate-data>\n{body}\n</gate-data>"

    low, high = 0, min(len(facts), MAX_EXCERPT)
    if len(render(high)) <= MAX_FEEDBACK:
        return render(high)
    while low < high:
        mid = (low + high + 1) // 2
        if len(render(mid)) <= MAX_FEEDBACK:
            low = mid
        else:
            high = mid - 1
    return render(low)


def initial_result(task_id, arm, model, triage=None):
    return dict(
        task_id=task_id,
        arm=arm,
        model=model,
        triage=triage,
        verdict="error",
        gates=dict.fromkeys(_GATES, "not_run"),
        gate_reasons={},
        policy=dict(reject=[], flag=[]),
        review=dict(blind=None, consistent_with_hypothesis=None),
        hypotheses=0,
        skills_used=[],
        finish_called=False,
        usage={**empty_usage(), **{r: empty_usage() for r in _ROLES}},
        turns=0,
        outer_ci_runs=0,
        wall_seconds=0.0,
        outer_wait_seconds=0.0,
        rounds=0,
        reason="",
        patch=None,
    )


class _Flow:
    def __init__(
        self,
        *,
        task_id,
        arm,
        model,
        state,
        session,
        workspace,
        base,
        gates,
        budget,
        max_rounds,
        out,
        clock,
        review_gate,
    ):
        self.state, self.session, self.workspace, self.base = state, session, workspace, base
        self.gates, self.budget, self.max_rounds, self.out, self.clock = gates, budget, max_rounds, out, clock
        self.start = clock()
        self.trace = out / "trace.jsonl"
        self.result = initial_result(task_id, arm, model, state.triage)
        self.result["review_gate"] = review_gate
        self.candidate = None

    def _text(self, text):
        text = redact_text(text)[0]
        for root in (self.workspace, self.out, Path.home()):
            for spelling in {str(root), root.as_posix(), str(root).replace("\\", "\\\\")}:
                for separator in ("/", "\\"):
                    text = text.replace(spelling + separator, "./")
                text = text.replace(spelling, "<local>")
        return omit_host_paths(text)

    def _safe(self, value):
        if isinstance(value, str):
            return self._text(value)[:MAX_EXCERPT]
        if isinstance(value, list):
            return [self._safe(v) for v in value]
        if isinstance(value, dict):
            return {
                self._text(k): self._safe(v)
                for k, v in value.items()
                if k.lower().replace("-", "_") not in {"headers", "authorization", "api_key", "x_api_key", "token"}
            }
        return value

    def _apply(self, row):
        """Project the same durable flow events during execution and interruption recovery."""
        r = self.result
        event = row.get("event")
        if event == "flow_round_start":
            r.update(
                rounds=row["round"],
                gates=dict.fromkeys(_GATES, "not_run"),
                gate_reasons={},
                review=dict(blind=None, consistent_with_hypothesis=None),
            )
        elif event == "flow_session":
            _add_usage(r["usage"]["repair"], row["usage"])
            if row.get("finish_called", row["outcome"] in ("submit", "give_up")):
                r["finish_called"] = True
                r["skills_used"] = row.get("skills_used", r["skills_used"])
        elif event == "tool_call" and row.get("name") == "finish" and row.get("ok"):
            r["finish_called"] = True
            if isinstance(row.get("skills_used"), list):
                r["skills_used"] = row["skills_used"]
        elif event == "flow_gate":
            gate = row["gate"]
            r["gates"][gate] = row["status"]
            if row.get("reason"):
                r["gate_reasons"][gate] = row["reason"]
            if gate == "policy":
                for finding in row.get("findings", []):
                    bucket = r["policy"][finding["severity"]]
                    if finding not in bucket:
                        bucket.append(finding)
            elif gate == "review":
                r["review"] = row.get("review", r["review"])
                _add_usage(r["usage"]["review"], row.get("usage", {}))
            elif gate == "outer":
                r["outer_wait_seconds"] += row.get("wait_seconds", 0)
        if isinstance(event, str) and event.startswith("flow_"):
            r["wall_seconds"] = max(r["wall_seconds"], row.get("wall_seconds", 0))

    def _event(self, event, **values):
        if event == "flow_gate" and values["gate"] == "review":
            values["review_gate"] = self.result["review_gate"]
        row = dict(event=event, round=self.result["rounds"], wall_seconds=max(0, self.clock() - self.start))
        row.update(self._safe(values))
        with self.trace.open("ab") as stream:
            stream.write((compact_json(row) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        self._apply(row)

    def _recover(self):
        pending = {role: empty_usage() for role in _ROLES}
        if self.trace.exists():
            with self.trace.open("r+b") as stream:
                while True:
                    pos = stream.tell()
                    line = stream.readline()
                    if not line:
                        break
                    try:
                        row = json.loads(line)
                    except (ValueError, UnicodeError):
                        if line.endswith(b"\n"):
                            raise
                        stream.truncate(pos)
                        break
                    if not line.endswith(b"\n"):
                        stream.seek(0, os.SEEK_END)
                        stream.write(b"\n")
                    self._apply(row)
                    if row.get("event") == "model_call":
                        role = "review" if row.get("stage") in ("blind", "comparison") else "repair"
                        _add_usage(pending[role], row)
                    elif row.get("event") == "flow_session":
                        pending["repair"] = empty_usage()
                    elif row.get("event") == "flow_gate" and row.get("gate") == "review" and "usage" in row:
                        pending["review"] = empty_usage()
        for role in _ROLES:
            _add_usage(self.result["usage"][role], pending[role])
        attempts = self.state.attempts
        self.result["rounds"] = max(self.result["rounds"], len(attempts))
        blind = self.state.review_blind
        if attempts and self.result["rounds"] == len(attempts):
            last = attempts[-1]
            if last["gate_failed"] and self.result["gates"][last["gate_failed"]] != "error":
                self.result["gates"][last["gate_failed"]] = "fail"
            if blind is None:
                blind = last.get("review_blind")
        if self.result["review"]["blind"] is None and isinstance(blind, dict):
            self.result["review"]["blind"] = blind.get("verdict")
        return "error", _INTERRUPTED

    def _gate(self, name, *args, **kwargs):
        action = self.gates[name] if isinstance(self.gates, Mapping) else getattr(self.gates, name)
        return action(*args, **kwargs)

    def _timed(self, operation):
        start, prior = self.clock(), self.state.budget_used["seconds"]
        try:
            return operation()
        finally:
            # The review model already bills its own time to the same FixState.
            unbilled = (self.clock() - start) - (self.state.budget_used["seconds"] - prior)
            if unbilled > 0:
                self.state.charge(seconds=unbilled)

    def _patch(self):
        return worktree_patch(self.workspace, self.base, scratch_parent=self.state.directory)

    def _policy(self):
        self.candidate, paths = self._patch()
        if not self.candidate:
            return dict(verdict="reject", findings=[], changed_files=[]), "No changes were submitted."
        policy = self._gate("policy", self.workspace, self.base)
        active = next((h for h in reversed(self.state.hypotheses) if h["status"] == "active"), None)
        if active is None:
            raise ValueError("Submission lacks an active hypothesis")
        findings = [*policy["findings"], *scope_findings(paths, active["expected_scope"])]
        verdict = policy["verdict"]
        if verdict not in ("pass", "reject", "flag"):
            raise ValueError("Invalid policy verdict")
        if any(f["severity"] not in ("flag", "reject") for f in findings):
            raise ValueError("Invalid policy finding severity")
        if any(f["severity"] == "reject" for f in findings):
            verdict = "reject"
        if verdict == "pass" and any(f["severity"] == "flag" for f in findings):
            verdict = "flag"
        return dict(policy, findings=findings, verdict=verdict), ""

    @staticmethod
    def _returned_usage(response):
        usage = empty_usage()
        tokens = response.get("usage", {})
        _add_usage(usage, {**tokens, "cost_usd": response.get("cost_usd", 0)})
        return usage

    def _failure(self, gate, reason, excerpt, signature):
        facts = self._text("\n".join(x for x in (reason, excerpt) if x))
        if signature and self._safe(signature) != signature:
            signature = _gate_signature(gate, signature)
        self.state.record_attempt(self.workspace, self.base, gate, facts, signature)
        if self.state.repeated_failure():
            return ("rejected", f"Repeated failure at the {gate} gate."), None
        if self.max_rounds is not None and self.result["rounds"] >= self.max_rounds:
            return ("rejected", f"Maximum repair rounds reached after the {gate} gate failed."), None
        key = self.budget.exhausted(self.state.budget_used)
        if key:
            return ("budget_exceeded", f"The {key} budget is exhausted."), None
        return None, _feedback(gate, facts)

    def _evaluate(self):
        gate = "policy"
        try:
            policy, reason = self._timed(self._policy)
            rejected = [f for f in policy["findings"] if f["severity"] == "reject"]
            if policy["verdict"] == "reject":
                reason = reason or "Policy rejected the proposed changes."
                evidence = "\n".join(f"{f['rule']} in {f['file']}: {f['detail']}" for f in rejected)
                self._event("flow_gate", gate=gate, status="fail", reason=reason, findings=policy["findings"])
                return self._failure(gate, reason, evidence, _gate_signature(gate, rejected))
            self._event("flow_gate", gate=gate, status=policy["verdict"], findings=policy["findings"])

            gate = "inner"
            inner = self._timed(lambda: self._gate(gate, self.workspace, self.base, self.state))
            status = inner["status"]
            if status not in ("pass", "fail", "skipped", "error"):
                raise ValueError("Invalid inner verdict")
            reason = inner.get("reason") or ""
            self._event("flow_gate", gate=gate, status=status, reason=reason)
            if status == "error":
                return ("error", reason or "The inner gate could not complete."), None
            if status == "fail":
                return self._failure(gate, reason, inner.get("excerpt") or "", inner.get("signature"))
            tests = dict(status="skipped", reason=reason) if status == "skipped" else inner["test_results"]

            gate = "review"
            review = self._timed(
                lambda: self._gate(gate, self.state, self.workspace, self.base, policy=policy, test_results=tests)
            )
            verdict = review["verdict"]
            if verdict not in ("pass", "reject", "flag", "error"):
                raise ValueError("Invalid review verdict")
            reasons = review.get("reasons") or []
            reason = "\n".join(reasons)
            blind = review.get("blind")
            summary = dict(
                blind=blind.get("verdict") if isinstance(blind, dict) else blind,
                consistent_with_hypothesis=review.get("consistent_with_hypothesis"),
                reasons=reasons,
                differences=review.get("differences", []),
            )
            self._event(
                "flow_gate",
                gate=gate,
                status="fail" if verdict == "reject" else verdict,
                reason=reason,
                review=summary,
                usage=self._returned_usage(review),
            )
            if verdict == "error":
                return ("error", reason or "The review could not complete."), None
            if verdict == "reject" and self.result["review_gate"] == "enforce":
                findings = blind.get("findings", []) if isinstance(blind, dict) else []
                detail = "\n".join(f"{f['kind']} ({f.get('file') or 'general'}): {f['detail']}" for f in findings)
                return self._failure(gate, reason, detail, _gate_signature(gate, [reasons, findings]))

            gate = "outer"
            cap = self.budget.limits["outer_ci_runs"]
            if cap is not None and self.state.budget_used["outer_ci_runs"] >= cap:
                return ("budget_exceeded", "The outer_ci_runs budget is exhausted."), None
            if self._patch()[0] != self.candidate:
                return ("error", "The candidate changed during the local gates."), None
            self.state.charge(outer_ci_runs=1)
            outer = self._gate(gate, self.workspace, self.base, self.state, self.result["rounds"])
            status = outer["status"]
            wait = outer["wait_seconds"]
            if (
                status not in ("pass", "fail", "infra")
                or type(wait) not in (int, float)
                or not math.isfinite(wait)
                or wait < 0
            ):
                raise ValueError("Invalid outer result")
            reason = outer.get("reason") or ""
            self._event(
                "flow_gate",
                gate=gate,
                status="error" if status == "infra" else status,
                reason=reason,
                wait_seconds=wait,
            )
            if status == "infra":
                return ("error", reason or "Outer CI reported an infrastructure failure."), None
            if status == "fail":
                return self._failure(gate, reason, outer.get("excerpt") or "", outer.get("signature"))
            if self._patch()[0] != self.candidate:
                return ("error", "The candidate changed during outer CI."), None
            self.state.record_attempt(self.workspace, self.base, None, "", None)
            self.state.confirm_hypothesis()
            return ("fixed", "All required gates accepted the candidate."), None
        except Exception as exc:
            error_type = type(exc).__name__
            reason = f"The {gate} gate or its evidence could not be completed ({error_type})."
            self._event(
                "flow_gate",
                gate=gate,
                status="error",
                reason=reason,
                error_type=error_type,
                message=self._text(str(exc))[:MAX_EXCEPTION_MESSAGE],
            )
            return ("error", reason), None

    def run(self):
        if self.max_rounds == 0:
            return "rejected", "The maximum number of repair rounds is zero."
        feedback = None
        while True:
            self._event("flow_round_start", round=self.result["rounds"] + 1)
            session = self.session.run() if feedback is None else self.session.continue_with(feedback)
            outcome = session["outcome"]
            self._event(
                "flow_session",
                outcome=outcome,
                usage=self._returned_usage(session),
                finish_called=session.get("finish_called", outcome in ("submit", "give_up")),
                skills_used=session.get("skills_used", self.result["skills_used"]),
            )
            if outcome == "give_up":
                return "gave_up", session.get("summary") or "The repair agent gave up."
            if outcome == "no_finish":
                return "gave_up", "The model did not call the finish tool."
            if outcome == "budget_exhausted":
                return "budget_exceeded", f"The {session['budget_key']} budget is exhausted."
            if outcome != "submit":
                return "error", session.get("summary") if outcome == "error" and session.get(
                    "summary"
                ) else "The repair session failed."
            stop, feedback = self._evaluate()
            if stop:
                return stop

    def finish(self, verdict, reason, publish):
        r = self.result
        used = self.state.budget_used
        for key in (*_TOKENS, "cost_usd"):
            r["usage"][key] = sum(r["usage"][role][key] for role in _ROLES)
        # A crash can land after cost was charged but before its model trace was written.
        if verdict == "error" and reason == _INTERRUPTED and used["cost_usd"] > r["usage"]["cost_usd"]:
            r["usage"]["unattributed_cost_usd"] = used["cost_usd"] - r["usage"]["cost_usd"]
            r["usage"]["cost_usd"] = used["cost_usd"]
        reason = " ".join(self._text(reason).split())[:MAX_REASON]
        r.update(
            verdict=verdict,
            reason=reason,
            turns=used["turns"],
            outer_ci_runs=used["outer_ci_runs"],
            hypotheses=len(self.state.hypotheses),
            patch="patch.diff" if verdict == "fixed" else None,
        )
        if verdict == "fixed":
            atomic_write(self.out / "patch.diff", self.candidate)
        else:
            (self.out / "patch.diff").unlink(missing_ok=True)
            atomic_write(self.out / "report.md", render_report(self.state, reason).encode("utf-8", "backslashreplace"))
        self._event("flow_end", verdict=verdict, reason=reason)
        result = self._safe(r)
        if publish:
            atomic_write(self.out / "result.json", (compact_json(result) + "\n").encode())
        return result


def run_fix(
    *,
    task,
    arm,
    model,
    state,
    session,
    workspace,
    base,
    adapter,
    gates,
    budget,
    max_rounds,
    out_dir,
    clock=monotonic,
    publish=True,
    review_gate="enforce",
):
    """Run injected, adapter-bound gates once per submission. FixState lives directly in out_dir."""
    out = Path(out_dir).resolve()
    path = out / "result.json"
    if path.is_file():
        return json.loads(path.read_bytes())
    if review_gate not in ("enforce", "record"):
        raise ValueError("Invalid review gate mode")
    if max_rounds is not None and (type(max_rounds) is not int or max_rounds < 0):
        raise ValueError("max_rounds must be a nonnegative integer or None")
    if state.directory != out or out.is_relative_to(Path(workspace).resolve()):
        raise ValueError("Use the FixState directory outside the repair worktree as out_dir")
    task_id = task if isinstance(task, str) else task["id"] if isinstance(task, Mapping) else task.id
    if state.task_id != task_id:
        raise ValueError("Task and repair state identifiers differ")
    with directory_lock(out / ".fix-flow.lock"):
        if path.is_file():
            return json.loads(path.read_bytes())
        stored = FixState.load(out)
        interrupted = (
            bool(
                stored.hypotheses
                or stored.attempts
                or stored.review_blind is not None
                or any(stored.budget_used.values())
            )
            or (out / "trace.jsonl").exists()
            and (out / "trace.jsonl").stat().st_size > 0
        )
        flow = _Flow(
            task_id=task_id,
            arm=arm,
            model=model,
            state=stored if interrupted else state,
            session=session,
            workspace=Path(workspace).resolve(),
            base=base,
            gates=gates,
            budget=budget,
            max_rounds=max_rounds,
            out=out,
            clock=clock,
            review_gate=review_gate,
        )
        try:
            verdict, reason = flow._recover() if interrupted else flow.run()
        except Exception:
            verdict, reason = (
                "error",
                "The interrupted run could not be read." if interrupted else "The repair flow could not complete.",
            )
        return flow.finish(verdict, reason, publish)
