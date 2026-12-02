import hashlib
import json

import pytest

from agents.ci.environment.workspace import run_git
from agents.ci.repair import fix_state as fs


@pytest.fixture
def state(tmp_path):
    return fs.FixState.create(tmp_path / "state", "demo", {"errors": ["original"]}, {"type": "test"})


@pytest.fixture
def checkout(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    run_git(repo, "init", "--template=")
    run_git(repo, "config", "core.autocrlf", "false")
    for name in ("staged", "unstaged", "old-name"):
        (repo / name).write_bytes((name + " content\n").encode())
    (repo / ".gitignore").write_bytes(b"ignored\n")
    run_git(repo, "add", "-A")
    run_git(repo, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-m", "base")
    return repo, run_git(repo, "rev-parse", "HEAD").stdout.strip()


def hypothesis(state, **kwargs):
    values = dict(
        hypothesis="A changed interface caused the failure",
        evidence=["log"],
        verification="Run a test",
        expected_scope=["tests/"],
    )
    return state.record_hypothesis(**dict(values, **kwargs))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("hypothesis", None),
        ("hypothesis", " "),
        ("verification", 1),
        ("verification", "x" * (fs.MAX_TEXT + 1)),
        ("evidence", "log"),
        ("evidence", []),
        ("evidence", [" "]),
        ("evidence", ["log"] * (fs.MAX_EVIDENCE + 1)),
        ("expected_scope", "tests"),
        ("expected_scope", []),
        ("expected_scope", ["x"] * (fs.MAX_SCOPE + 1)),
        *(
            ("expected_scope", [value])
            for value in ("", " ", "/a", "C:src", "C:/src", "a/../b", "src\\x", "//srv/file")
        ),
        ("refuted_by", "no predecessor"),
    ],
)
def test_invalid_hypothesis_is_atomic(state, field, value):
    with pytest.raises(ValueError, match=field):
        hypothesis(state, **{field: value})
    assert state.hypotheses == []


def test_hypothesis_history_and_copies(state, tmp_path):
    evidence = ["original"]
    first = hypothesis(state, evidence=evidence)
    first["status"] = "confirmed"
    evidence.clear()
    state.hypotheses[0]["evidence"].clear()
    assert state.hypotheses[0]["evidence"] == ["original"]
    for reason in (None, "", " ", 3):
        with pytest.raises(ValueError, match="refuted_by"):
            hypothesis(state, refuted_by=reason)
    second = hypothesis(state, refuted_by="The original interface is present")
    assert second["id"] == 2 and second["supersedes"] == 1
    old, active = state.hypotheses
    assert old["status"] == "refuted" and old["refuted_by"] == "The original interface is present"
    assert active["status"] == "active" and state.budget_used["hypotheses"] == 1
    state.confirm_hypothesis()
    with pytest.raises(ValueError, match="active"):
        state.confirm_hypothesis()
    third = hypothesis(state)
    assert third["supersedes"] is None and state.budget_used["hypotheses"] == 1
    state.save()
    assert fs.FixState.load(tmp_path / "state") == state


def tree_digest(repo):
    status = run_git(repo, "--no-optional-locks", "status", "--porcelain=v2", "-z", binary=True).stdout
    files = {p.relative_to(repo): hashlib.sha256(p.read_bytes()).digest() for p in repo.rglob("*") if p.is_file()}
    return status, files


def test_attempt_captures_applicable_patch_without_mutating_checkout(state, checkout, tmp_path):
    repo, base = checkout
    with pytest.raises(ValueError, match="active"):
        state.record_attempt(repo, base, "policy", "", None)
    hypothesis(state)
    (repo / "staged").write_bytes(b"staged change\n")
    run_git(repo, "add", "staged")
    (repo / "unstaged").write_bytes(b"latest bytes\n")
    (repo / "new binary").write_bytes(b"\x00\xff\x04\x00")
    (repo / "old-name").rename(repo / "new-name")
    (repo / "ignored").write_bytes(b"private\n")
    before = tree_digest(repo)
    record = state.record_attempt(repo, base, "inner", "x" * (fs.MAX_EXCERPT + 300), "mismatch")
    assert tree_digest(repo) == before
    assert record["diff_ref"] == "attempts/1.diff" and record["changed_files"] == [
        "new binary",
        "new-name",
        "old-name",
        "staged",
        "unstaged",
    ]
    assert record["hypothesis_id"] == record["round"] == 1 and len(record["failure_excerpt"]) == fs.MAX_EXCERPT
    diff = (tmp_path / "state" / record["diff_ref"]).read_bytes()
    assert b"GIT binary patch" in diff and b"private" not in diff
    clean = tmp_path / "clean"
    run_git(tmp_path, "clone", "--no-local", str(repo), str(clean))
    run_git(clean, "apply", "--index", "--binary", "-", binary=True, input_data=diff)
    assert run_git(clean, "rev-parse", "HEAD").stdout.strip() == base
    for path in record["changed_files"]:
        if (repo / path).exists():
            assert (clean / path).read_bytes() == (repo / path).read_bytes()
        else:
            assert not (clean / path).exists()
    assert not (clean / "ignored").exists()
    saved = fs.FixState.load(tmp_path / "state")
    (repo / "staged").unlink()
    record2 = saved.record_attempt(repo, base, None, "", None)
    assert record2["round"] == 2 and saved.attempts[0] == record
    assert (tmp_path / "state/attempts/1.diff").read_bytes() == diff
    record["changed_files"].clear()
    assert saved.attempts[0]["changed_files"]
    with pytest.raises(ValueError, match="reload"):
        state.save()


def test_validation_and_retry_after_failed_capture(state, checkout, tmp_path, monkeypatch):
    repo, base = checkout
    hypothesis(state)
    for gate, excerpt, signature in [("invalid", "", "x"), ("inner", 4, "x"), ("inner", "", 34)]:
        with pytest.raises(ValueError):
            state.record_attempt(repo, base, gate, excerpt, signature)
    original = fs.atomic_write

    def interrupt(path, content):
        if path.name == "state.json":
            raise OSError("interrupted")
        original(path, content)

    with monkeypatch.context() as m:
        m.setattr(fs, "atomic_write", interrupt)
        with pytest.raises(OSError):
            state.record_attempt(repo, base, "review", "fixtures", None)
    assert not state.attempts
    (repo / "new").write_bytes(b"change")
    with pytest.raises(ValueError, match="different diff"):
        state.record_attempt(repo, base, "review", "fixtures", None)
    (repo / "new").unlink()
    assert state.record_attempt(repo, base, "review", "fixtures", None)["round"] == 1


def test_blind_review_and_budget_survive_reload(state, tmp_path):
    review = {"decision": "revise", "evidence": ["line"]}
    state.set_review_blind(review)
    review.clear()
    state.review_blind.clear()
    state.charge(turns=3, cost_usd=0.1, seconds=2.5, outer_ci_runs=1)
    state.charge(cost_usd=0.7)
    assert state.budget_used == dict(turns=3, cost_usd=0.8, seconds=2.5, outer_ci_runs=1, hypotheses=0)
    reopened = fs.FixState.load(tmp_path / "state")
    with pytest.raises(ValueError, match="already"):
        reopened.set_review_blind("approved")
    assert reopened.review_blind == {"decision": "revise", "evidence": ["line"]}
    for key in ("turns", "cost_usd", "seconds", "outer_ci_runs"):
        with pytest.raises(ValueError, match=key):
            reopened.charge(**{key: -1})
    with pytest.raises(TypeError):
        reopened.charge(hypotheses=1)
    assert reopened == state


def test_budget_limits_and_order(state):
    keys = ("turns", "cost_usd", "seconds", "outer_ci_runs", "hypotheses")
    unlimited = dict.fromkeys(keys)
    usage = dict.fromkeys(keys, 3)
    assert fs.Budget(unlimited).exhausted(usage) is None
    for i, key in enumerate(keys):
        limits = dict(unlimited, **dict.fromkeys(keys[i:], 3))
        assert fs.Budget(limits).exhausted(usage) == key
        limits[key] = 2
        assert fs.Budget(limits).exhausted(usage) == key
    for limits in (
        {},
        dict(unlimited, tokens=4),
        dict(unlimited, seconds=float("inf")),
        dict(unlimited, turns=True),
    ):
        with pytest.raises(ValueError):
            fs.Budget(limits)
    budget = fs.Budget(dict(unlimited, hypotheses=1))
    hypothesis(state)
    assert budget.exhausted(state.budget_used) is None
    hypothesis(state, refuted_by="first observation")
    hypothesis(state, refuted_by="second observation")
    assert state.budget_used["hypotheses"] == 2 and budget.exhausted(state.budget_used) == "hypotheses"


def test_repeated_failure_only_compares_neighbours(state, checkout):
    hypothesis(state)
    assert not state.repeated_failure()
    for gate, sig, expected in [
        ("inner", "a", False),
        ("inner", "a", True),
        ("review", "a", False),
        ("review", "b", False),
        ("inner", "a", False),
        (None, "a", False),
        ("inner", "a", False),
        ("inner", None, False),
        ("inner", "", False),
    ]:
        state.record_attempt(*checkout, gate, "", sig)
        assert state.repeated_failure() is expected


@pytest.mark.parametrize(
    "change", ["bad_json", "missing", "bad_id", "bad_status", "bad_budget", "diff_ref", "missing_diff"]
)
def test_load_rejects_damaged_state(state, checkout, tmp_path, change):
    hypothesis(state)
    state.record_attempt(*checkout, "outer", "failed", "sig")
    path = tmp_path / "state/state.json"
    data = json.loads(path.read_bytes())
    if change == "missing":
        del data["triage"]
    if change == "bad_id":
        data["hypotheses"][0]["id"] = True
    if change == "bad_status":
        data["hypotheses"][0]["status"] = "closed"
    if change == "bad_budget":
        data["budget_used"]["hypotheses"] = 5
    if change == "diff_ref":
        data["attempts"][0]["diff_ref"] = "../outside.diff"
    if change == "missing_diff":
        (path.parent / "attempts/1.diff").unlink()
    path.write_text("{" if change == "bad_json" else json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        fs.FixState.load(path.parent)


@pytest.mark.parametrize("pattern", [".", "./", "*", "**", "**/*", "*/*", "*.*", "?", "[?]", "./**/[]"])
def test_scope_requires_a_concrete_name_at_all_entry_points(state, tmp_path, pattern):
    allowed = ["src/*.py", "requirements*.txt", "pkg/"]
    hypothesis(state, expected_scope=allowed)
    mixed = [*allowed, pattern]
    with pytest.raises(ValueError, match=r"expected_scope.*src/\*\.py"):
        hypothesis(state, expected_scope=mixed, refuted_by="new evidence")
    assert state.hypotheses[0]["status"] == "active" and state.budget_used["hypotheses"] == 0
    with pytest.raises(ValueError, match="specific file"):
        fs.scope_findings([".github/workflows/ci.yml"], mixed)

    directory = tmp_path / "state"
    data = state.to_dict()
    data["hypotheses"][0]["expected_scope"] = mixed
    (directory / "state.json").write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="specific file"):
        fs.FixState.load(directory)


def test_named_patterns_and_directories_only_cover_matching_changes(state, tmp_path):
    allowed = ["src/*.py", "requirements*.txt", "pkg/"]
    assert hypothesis(state, expected_scope=allowed)["expected_scope"] == allowed
    assert fs.FixState.load(tmp_path / "state").hypotheses == state.hypotheses
    paths = ["src/sub/check.py", "requirements-dev.txt", "pkg/data", ".github/workflows/ci.yml"]
    assert [f["file"] for f in fs.scope_findings(paths, allowed)] == [".github/workflows/ci.yml"]


def test_scope_is_case_sensitive_with_whole_path_globs():
    changed = ["pkg/x", "pkg2/x", "nested/a/t.py", "doc/x", "item.7", "config.ini", "DOC/x", "src/ab", "lost"]
    findings = fs.scope_findings(changed, ["pkg", "doc/", "config.ini", "nested/*.py", "item.[0-9]", "src/a?"])
    assert [f["file"] for f in findings] == ["DOC/x", "lost", "pkg2/x"]
    assert all(f["rule"] == "out-of-scope" and f["severity"] == "flag" and f["line"] is None for f in findings)


def test_report_preserves_structure_redacts_and_is_deterministic(state, checkout):
    assert "No active or confirmed hypothesis" in fs.render_report(state, "gave_up")
    secret = "ghp_" + "fakecredential" * 3
    hypothesis(state, hypothesis="original\n````\n## Forged heading " + secret)
    state.record_attempt(*checkout, "inner", "failure " + secret, "sig")
    hypothesis(state, hypothesis="current root cause", refuted_by="counterexample " + secret)
    state.confirm_hypothesis()
    state.charge(turns=2, seconds=5)
    report = fs.render_report(state, "repeated_failure")
    assert report == fs.render_report(state, "repeated_failure") and secret not in report
    assert "`````\noriginal\n````\n## Forged heading [REDACTED:github]\n`````" in report
    for part in (
        "repeated_failure",
        "### Hypothesis 1",
        "### Hypothesis 2",
        "log",
        "Run a test",
        "refuted",
        "counterexample",
        "confirmed",
        "### Round 1",
        "inner",
        "failure [REDACTED:github]",
        "turns used 2",
    ):
        assert part in report
    assert "current root cause" in report.split("## Most likely cause")[1]
