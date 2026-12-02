from contextlib import contextmanager
import errno
from hashlib import sha256
from io import BytesIO
import json
import os
import subprocess
from unittest.mock import Mock

import pytest

from agents.ci.fix_state import FixState
from agents.ci.repair_tools import RepairTools, ToolLimits
from agents.ci.repro.base import Env, ReproBackend
from agents.ci.workspace import _git


CORE = {
    "read_file",
    "write_file",
    "edit_file",
    "list_files",
    "search",
    "run_command",
    "record_hypothesis",
    "finish",
}
HYPOTHESIS = dict(
    hypothesis="An interface changed",
    evidence=["log"],
    verification="Run a focused test",
    expected_scope=["src/"],
)


@pytest.fixture
def setup(tmp_path):
    repo = tmp_path / "work"
    repo.mkdir()
    _git(repo, "init", "--template=")
    state = FixState.create(tmp_path / "state", "id", {}, {})
    backend = Mock(spec=ReproBackend)
    backend.run.return_value = (0, "done")
    return repo, state, backend, Env("id", "fixture", repo, "fixture")


@pytest.mark.parametrize("runner,lookup", [(False, False), (True, False), (False, True), (True, True)])
def test_allowlist_and_definitions(setup, runner, lookup):
    tools = RepairTools(
        *setup, test_runner=Mock() if runner else None, skill_lookup=Mock() if lookup else None
    )
    expected = CORE | ({"run_tests"} if runner else set()) | ({"query_skill"} if lookup else set())
    defs = tools.definitions()
    assert {d["name"] for d in defs} == expected and len(defs) == len(expected)
    for d in defs:
        assert set(d) == {"name", "description", "input_schema"} and d["description"]
        schema = d["input_schema"]
        assert schema["type"] == "object" and set(schema["required"]) <= schema["properties"].keys()
        assert all(v["description"] for v in schema["properties"].values())
    defs.clear()
    assert len(tools.definitions()) == len(expected)
    forbidden = {
        "run_shell",
        "git_commit",
        "git_push",
        "open_pr",
        "web_fetch",
        "github_api",
        "agent",
        "skill",
        "skill_evolve",
        "skill_create",
        "enter_plan_mode",
        "exit_plan_mode",
        "tool_search",
        "mcp",
        "mcp__test__tool",
        "_store",
    } | ({"run_tests", "query_skill"} - expected)
    for name in forbidden:
        assert tools.execute(name, {"arbitrary": "argument"}) == "Error: unknown tool"
    assert len(tools.calls) == len(forbidden) and not any(r["ok"] for r in tools.calls)
    assert not setup[2].mock_calls


def test_finish_attribution_preserves_no_skill_tool_definitions(setup):
    tools = RepairTools(*setup, skills_injected=["a", "b"])
    schema = next(d["input_schema"] for d in tools.definitions() if d["name"] == "finish")
    assert schema["properties"]["skills_used"]["type"] == "array" and "skills_used" not in schema["required"]
    args = dict(outcome="give_up", summary="No fix", skills_used=["b", "other", "a", "b"])
    assert json.loads(tools.execute("finish", args))["skills_used"] == ["b", "a", "b"]
    for plain in (RepairTools(*setup), RepairTools(*setup, skills_injected=[])):
        # Compact JSON of the no-skill tool definitions at baseline 9ab9fe7.
        encoded = json.dumps(plain.definitions(), separators=(",", ":")).encode()
        assert sha256(encoded).hexdigest() == "325ce5b95c58db4c3687a1bf3e662e15df4e823eecf37f331fc7ba2e52284a44"
        assert plain.execute("finish", args).startswith("Error:") and plain.declared_skills is None


def test_workspace_io_and_instance_freshness(setup, tmp_path, monkeypatch):
    setup[1].record_hypothesis(**HYPOTHESIS)
    repo = setup[0]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    (repo / "a.txt").write_bytes(b"first\nsecond\n")
    tools, other = RepairTools(*setup), RepairTools(*setup)
    inp = dict(file_path="a.txt", content="changed\n")
    assert tools.execute("write_file", inp).startswith("Error:")
    assert tools.execute("read_file", dict(file_path="a.txt", start_line=2, num_lines=1)) == "second\n"
    assert other.execute("write_file", inp).startswith("Error:")
    assert json.loads(tools.execute("write_file", inp))["bytes"] == 8
    edit = dict(file_path="a.txt", old_string="changed", new_string="updated")
    assert "@@" in tools.execute("edit_file", edit) and (repo / "a.txt").read_bytes() == b"updated\n"
    old = (repo / "a.txt").stat()
    os.utime(repo / "a.txt", ns=(old.st_atime_ns, old.st_mtime_ns + 2_000_000_000))
    for name, args in [("write_file", inp), ("edit_file", edit)]:
        assert "modified externally" in tools.execute(name, args)
    assert not tools.execute("write_file", dict(file_path="new/child.txt", content="new")).startswith(
        "Error:"
    )
    assert (repo / "new/child.txt").read_bytes() == b"new" and not list(elsewhere.iterdir())
    assert tools.execute("read_file", dict(file_path="new/../a.txt")) == "updated\n"


def test_unique_edit_unicode_quotes_and_write_limit(setup):
    setup[1].record_hypothesis(**HYPOTHESIS)
    tools = RepairTools(*setup, limits=ToolLimits(max_write_bytes=25))
    path = setup[0] / "a"
    path.write_text("a a and \u201chello\u201d", encoding="utf-8")
    tools.execute("read_file", {"file_path": "a"})

    def edit(old, new):
        return tools.execute("edit_file", dict(file_path="a", old_string=old, new_string=new))

    assert edit("a", "z").startswith("Error:")
    assert edit("not there", "z").startswith("Error:")
    assert not edit('"hello"', "ok").startswith("Error:")
    assert edit("ok", "x" * 30).startswith("Error:")
    assert tools.execute("write_file", dict(file_path="new", content="甲" * 9)).startswith("Error:")
    assert not (setup[0] / "new").exists() and path.read_text() == "a a and ok"
    assert tools.execute("write_file", dict(file_path=".", content="x")).startswith("Error:")


@pytest.mark.parametrize(
    "raw",
    [
        "/outside",
        "C:relative",
        "D:/example",
        "\\\\server\\share",
        "~",
        "~/file",
        "a\0b",
        "../outside",
        ".git/config",
        ".git/hooks/x",
        "nested/.GiT/config",
    ],
)
def test_forbidden_paths_across_file_tools(setup, raw):
    setup[1].record_hypothesis(**HYPOTHESIS)
    tools = RepairTools(*setup)
    for name, args in [
        ("read_file", dict(file_path=raw)),
        ("write_file", dict(file_path=raw, content="x")),
        ("edit_file", dict(file_path=raw, old_string="a", new_string="b")),
        ("list_files", dict(path=raw)),
        ("search", dict(path=raw, text="x")),
    ]:
        assert tools.execute(name, args).startswith("Error:")


def test_workflow_readable_and_protected_with_case_variants(setup):
    setup[1].record_hypothesis(**HYPOTHESIS)
    root = setup[0]
    tools = RepairTools(*setup)
    for path in (".github/workflows/ci.yml", ".GitHub/WorkFlows/new.yml"):
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"marker")
        assert tools.execute("read_file", dict(file_path=path)) == "marker"
        for name, args in (
            ("write_file", dict(content="another")),
            ("edit_file", dict(old_string="marker", new_string="new")),
        ):
            message = tools.execute(name, dict(file_path=path, **args))
            assert message.startswith("Error:") and "finish summary" in message
        assert target.read_bytes() == b"marker"


def symlink(src, dest, directory=False):
    try:
        src.symlink_to(dest, target_is_directory=directory)
    except (OSError, NotImplementedError):
        pytest.skip("Filesystem cannot create symbolic links")


def test_symlink_confinement_and_retarget_after_read(setup, tmp_path):
    setup[1].record_hypothesis(**HYPOTHESIS)
    repo = setup[0]
    outside = tmp_path / "private"
    outside.mkdir()
    (outside / "secret").write_bytes(b"private-sentinel")
    (repo / "ordinary").write_bytes(b"public")
    alias = repo / "alias"
    symlink(alias, repo / "ordinary")
    tools = RepairTools(*setup)
    assert tools.execute("read_file", {"file_path": "alias"}) == "public"
    alias.unlink()
    symlink(alias, outside / "secret")
    symlink(repo / "linked-dir", outside, True)
    workflow = repo / ".github/workflows/ci.yml"
    workflow.parent.mkdir(parents=True)
    workflow.write_bytes(b"workflow")
    symlink(repo / "flow", workflow)
    symlink(repo / "metadata", repo / ".git", True)
    for path in ("alias", "linked-dir/secret", "linked-dir/new", "metadata/config"):
        assert tools.execute("read_file", {"file_path": path}).startswith("Error:")
        assert tools.execute("write_file", dict(file_path=path, content="replacement")).startswith("Error:")
    assert tools.execute("read_file", {"file_path": "flow"}) == "workflow"
    assert "finish summary" in tools.execute("write_file", dict(file_path="flow", content="replacement"))
    assert "finish summary" in tools.execute(
        "edit_file", dict(file_path="flow", old_string="workflow", new_string="x")
    )
    assert tools.execute("list_files", dict(path="linked-dir")).startswith("Error:")
    assert tools.execute("search", dict(path="linked-dir", text="sentinel")).startswith("Error:")
    listing = json.loads(tools.execute("list_files", dict(pattern="**/*")))["entries"]
    assert not {"linked-dir/secret", "alias", "metadata/config"}.intersection(listing)
    assert json.loads(tools.execute("search", dict(text="private-sentinel")))["matches"] == []
    assert (outside / "secret").read_bytes() == b"private-sentinel" and not (outside / "new").exists()
    assert workflow.read_bytes() == b"workflow"


def test_symlink_workspace_root(setup, tmp_path):
    setup[1].record_hypothesis(**HYPOTHESIS)
    root = tmp_path / "alias-root"
    symlink(root, setup[0], True)
    tools = RepairTools(root, *setup[1:])
    assert not tools.execute("write_file", dict(file_path="inner", content="data")).startswith("Error:")
    assert tools.execute("read_file", dict(file_path="inner")) == "data"
    assert (setup[0] / "inner").read_text() == "data"


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO")
def test_special_file_is_never_opened_as_text(setup):
    setup[1].record_hypothesis(**HYPOTHESIS)
    root = setup[0]
    os.mkfifo(root / "pipe")
    tools = RepairTools(*setup)
    for name, args in [
        ("read_file", {}),
        ("write_file", {"content": "data"}),
        ("edit_file", {"old_string": "x", "new_string": "y"}),
    ]:
        assert tools.execute(name, dict(file_path="pipe", **args)).startswith("Error:")
    assert json.loads(tools.execute("list_files", {}))["entries"] == []
    assert json.loads(tools.execute("search", {"text": "."}))["matches"] == []


def test_text_payloads_preserve_bytes_and_audit_success(setup):
    tools = RepairTools(*setup, limits=ToolLimits(max_read_bytes=14, max_output_bytes=12))
    path = setup[0] / "text"
    text = "Error: αβ\r\n"
    path.write_bytes(text.encode())
    assert tools.execute("read_file", dict(file_path="text")) == text
    assert tools.calls[-1]["ok"] and tools.calls[-1]["output_bytes"] == len(text.encode())
    path.write_bytes(("A" * 13 + "猫").encode())
    assert tools.execute("read_file", dict(file_path="text")).startswith("A" * 13 + "\n[... 3 bytes omitted")
    sample = "ghp_" + "fakecredential" * 2
    setup[2].run.return_value = (0, sample)
    unrestricted = RepairTools(*setup)
    assert json.loads(unrestricted.execute("run_command", {"cmd": "sample"}))["output"] == sample
    path.write_bytes(sample.encode())
    assert unrestricted.execute("read_file", {"file_path": "text"}) == sample


def test_multiline_edit_accepts_runtime_newlines_and_preserves_surrounding_bytes(setup):
    setup[1].record_hypothesis(**HYPOTHESIS)
    dest = setup[0] / "source.txt"
    dest.write_bytes(b"before\r\nold\r\nvalue\r\nafter\r\n")
    tools = RepairTools(*setup)
    tools.execute("read_file", dict(file_path="source.txt"))
    result = tools.execute(
        "edit_file", dict(file_path="source.txt", old_string="old\nvalue", new_string="new\nvalue")
    )
    assert "@@" in result and dest.read_bytes() == b"before\r\nnew\r\nvalue\r\nafter\r\n"


def test_read_search_and_list_bounds(setup):
    root = setup[0]
    (root / "src").mkdir()
    for file in ("one.py", "two.py", "other.txt"):
        (root / "src" / file).write_bytes(b"alpha-0123456789\nbeta\nmore alpha\n")
    (root / "root.py").write_bytes(b"only\n")
    tools = RepairTools(
        *setup,
        limits=ToolLimits(
            max_read_lines=1,
            max_read_bytes=5,
            max_list_entries=2,
            max_search_results=1,
            max_search_line_bytes=7,
        ),
    )
    text = tools.execute("read_file", dict(file_path="src/one.py", num_lines=20))
    assert text.startswith("alpha\n[...") and "28 bytes omitted" in text
    assert tools.execute("read_file", dict(file_path="src/one.py", start_line=99)) == ""
    assert tools.execute("read_file", dict(file_path="src/one.py", start_line=2)).startswith("beta\n")
    entries = json.loads(tools.execute("list_files", dict(pattern="**/*.py")))
    assert entries == dict(entries=["root.py", "src/one.py"], truncated=True)
    assert json.loads(tools.execute("list_files", {})) == dict(entries=["root.py", "src/"], truncated=False)
    found = json.loads(tools.execute("search", dict(path="src", text="alpha", include="*.py")))
    assert found == dict(
        matches=[dict(file="src/one.py", line=1, text="alpha-0", truncated=True)], truncated=True
    )
    assert tools.execute("search", {"pattern": "["}).startswith("Error:")


def test_search_uses_literal_text_and_optional_case_folding(setup):
    tools = RepairTools(*setup)
    (setup[0] / "names").write_text("ITEM[1].py\nItem1.py\nStraße\n", encoding="utf-8")

    def lines(text, **kw):
        return [r["line"] for r in json.loads(tools.execute("search", dict(text=text, **kw)))["matches"]]

    assert lines("item[1].py") == []
    assert lines("item[1].py", ignore_case=True) == [1]
    assert lines("STRASSE", ignore_case=True) == [3]
    assert lines("[1].") == [1]
    assert tools.execute("search", dict(text="item", ignore_case="yes")).startswith("Error:")


def test_long_search_lines_are_drained_in_bounded_reads(setup, monkeypatch):
    tools = RepairTools(*setup, limits=ToolLimits(max_search_line_bytes=6))
    (setup[0] / "file").touch()
    data = (
        b"needle"
        + b"x" * 180000
        + b"needle\nxxxxxxneedle\nneedle\r\n"
        + b"abcde"
        + bytes.fromhex("c3a9")
        + b"x" * 180000
        + b"needle"
    )

    class CheckedStream(BytesIO):
        def readline(self, size=-1):
            assert 0 < size <= 65536
            return super().readline(size)

        def __iter__(self):
            pytest.fail("search must bound every line read")

    @contextmanager
    def stream(_path):
        with CheckedStream(data) as f:
            yield f

    monkeypatch.setattr(tools, "_open", stream)
    result = json.loads(tools.execute("search", dict(text="needle")))
    assert [(r["line"], r["text"], r["truncated"]) for r in result["matches"]] == [
        (1, "needle", True),
        (3, "needle", False),
    ]
    last = json.loads(tools.execute("search", dict(text="abcde")))["matches"]
    assert len(last) == 1 and last[0]["text"] == "abcde" and last[0]["truncated"]


@pytest.mark.parametrize(
    "name,key,args", [("search", "matches", {"text": "hit"}), ("list_files", "entries", {})]
)
def test_scan_deadline_returns_partial_results(setup, monkeypatch, name, key, args):
    for path in ("a", "b", "c"):
        (setup[0] / path).write_text("hit\n")
    now = [0.0]
    tools = RepairTools(
        *setup, clock=lambda: now[0], limits=ToolLimits(max_search_seconds=2, max_list_seconds=2)
    )
    original = tools._checked

    def checked(path, **kw):
        if path.name == "b":
            now[0] = 2.0
        return original(path, **kw)

    monkeypatch.setattr(tools, "_checked", checked)
    result = json.loads(tools.execute(name, args))
    assert result["truncated"] and result["reason"] == "time_limit" and tools.calls[-1]["ok"]
    assert (result[key] if name == "list_files" else [row["file"] for row in result[key]]) == ["a"]


def test_search_deadline_applies_while_skipping_a_long_line(setup, monkeypatch):
    (setup[0] / "file").touch()
    now = [0]
    tools = RepairTools(
        *setup, clock=lambda: now[0], limits=ToolLimits(max_search_seconds=2, max_search_line_bytes=4)
    )

    class TimedStream(BytesIO):
        def readline(self, size=-1):
            if self.tell() > 6:
                now[0] = 2
            return super().readline(size)

    @contextmanager
    def stream(_path):
        with TimedStream(b"hit\n" + b"x" * 150000 + b"\nhit\n") as f:
            yield f

    monkeypatch.setattr(tools, "_open", stream)
    result = json.loads(tools.execute("search", dict(text="hit")))
    assert result["reason"] == "time_limit" and [row["line"] for row in result["matches"]] == [1]


def test_writes_require_current_active_hypothesis(setup):
    root, state, backend, _ = setup
    (root / "existing").write_bytes(b"first")
    tools = RepairTools(*setup)
    assert tools.execute("read_file", dict(file_path="existing")) == "first"
    assert json.loads(tools.execute("search", dict(text="first")))["matches"]
    assert (
        json.loads(tools.execute("run_command", dict(cmd="diagnose")))["exit_code"] == 0
        and backend.run.called
    )
    write = dict(file_path="sub/new", content="new")
    edit = dict(file_path="existing", old_string="first", new_string="second")
    for name, args in [("write_file", write), ("edit_file", edit)]:
        assert "record_hypothesis" in tools.execute(name, args)
        assert not tools.calls[-1]["ok"]
    assert not (root / "sub").exists() and (root / "existing").read_bytes() == b"first"
    assert json.loads(tools.execute("record_hypothesis", HYPOTHESIS))["status"] == "active"
    assert not tools.execute("write_file", write).startswith("Error:")
    assert not tools.execute("edit_file", edit).startswith("Error:")
    state.confirm_hypothesis()
    assert "record_hypothesis" in tools.execute("write_file", write)


def test_errors_keep_relative_context_without_host_paths(setup, tmp_path, monkeypatch):
    root, state, *_ = setup
    state.record_hypothesis(**HYPOTHESIS)
    lookup = Mock()
    tools = RepairTools(*setup, skill_lookup=lookup)
    missing = "no/such.txt"
    message = tools.execute("read_file", dict(file_path=missing))
    assert message.startswith("Error:") and missing in message and str(tmp_path) not in message
    for exc in (
        FileNotFoundError(errno.ENOENT, str(root), str(root / "secret")),
        PermissionError(errno.EACCES, str(tmp_path / "private"), str(tmp_path / "private")),
    ):
        monkeypatch.setattr(tools, "_store", Mock(side_effect=exc))
        message = tools.execute("write_file", dict(file_path="relative.txt", content=""))
        assert message.startswith("Error:") and "relative.txt" in message and str(tmp_path) not in message
    lookup.side_effect = ValueError(f"Bad input at {root}")
    assert tools.execute("query_skill", dict(query="test")) == "Error: Bad input at <workspace>"
    for location in (str(tmp_path / "private"), "/private/files", r"C:\Users\fixture\private"):
        lookup.side_effect = RuntimeError(f"Cannot open '{location}'")
        message = tools.execute("query_skill", dict(query="test"))
        assert message.startswith("Error:") and location not in message


def test_commands_are_backend_only_and_bounded(setup, monkeypatch):
    tools = RepairTools(*setup, limits=ToolLimits(default_timeout=3, max_timeout=7, max_output_bytes=12))
    for name in ("Popen", "run", "call", "check_call", "check_output"):
        monkeypatch.setattr(subprocess, name, lambda *a, **kw: pytest.fail("unexpected host process"))
    monkeypatch.setattr(os, "system", lambda *a: pytest.fail("unexpected host command"))
    setup[2].run.return_value = (17, "prefix" + "x" * 100 + "suffix")
    result = json.loads(tools.execute("run_command", dict(cmd="fixture command", timeout=123)))
    assert (
        result["exit_code"] == 17
        and result["output"].startswith("prefix")
        and result["output"].endswith("suffix")
    )
    assert "100 bytes omitted" in result["output"]
    setup[2].run.assert_called_once_with(setup[3], "fixture command", 7)
    setup[2].run.return_value = (0, "raw token")
    assert json.loads(tools.execute("run_command", dict(cmd="second")))["output"] == "raw token"
    setup[2].run.assert_called_with(setup[3], "second", 3)


def test_injected_callbacks_and_audit(setup):
    runner = Mock(return_value={"tests": [{"name": "test_one", "passed": True}]})
    lookup = Mock(return_value="local guidance")
    tools = RepairTools(*setup, test_runner=runner, skill_lookup=lookup)
    args = {"selection": ["tests/test_one.py"]}
    out = tools.execute("run_tests", args)
    runner.assert_called_once_with(args["selection"])
    assert json.loads(out) == runner.return_value and tools.test_results == [runner.return_value]
    runner.return_value.clear()
    assert tools.test_results == [json.loads(out)]
    assert tools.execute("query_skill", dict(query="missing symbol")) == "local guidance"
    lookup.assert_called_once_with("missing symbol")
    lookup.side_effect = ValueError("lookup failed")
    assert tools.execute("query_skill", dict(query="a")) == "Error: lookup failed"
    log = tools.calls[0]
    assert (
        set(log) == {"name", "ok", "seconds", "input_bytes", "output_bytes"}
        and log["seconds"] >= 0
        and log["ok"]
    )
    assert log["input_bytes"] == len(json.dumps(args, separators=(",", ":")).encode())
    assert log["output_bytes"] == len(out.encode()) and len(tools.calls) == 3 and not tools.calls[-1]["ok"]


@pytest.mark.parametrize("outcome", ["submit", "give_up"])
def test_hypothesis_and_finish(setup, tmp_path, outcome):
    tools = RepairTools(*setup)
    summary = {"outcome": "submit", "summary": "ready"}
    assert tools.execute("finish", summary).startswith("Error:") and tools.finished is None
    if outcome == "submit":
        bad = dict(HYPOTHESIS, expected_scope=["*"])
        with pytest.raises(ValueError) as exc:
            setup[1].record_hypothesis(**bad)
        assert tools.execute("record_hypothesis", bad) == "Error: " + str(exc.value)
        record = json.loads(tools.execute("record_hypothesis", HYPOTHESIS))
        assert FixState.load(tmp_path / "state").hypotheses == [record]
    summary["outcome"] = outcome
    assert json.loads(tools.execute("finish", summary)) == tools.finished == summary
    assert tools.execute("run_command", dict(cmd="later")).startswith("Error:")
    assert tools.execute("finish", summary).startswith("Error:") and not setup[2].mock_calls


@pytest.mark.parametrize(
    "name,args",
    [
        ("read_file", {}),
        ("read_file", {"file_path": "a", "start_line": True}),
        ("list_files", {"path": None}),
        ("search", {"text": "a", "key": "extra"}),
        ("write_file", {"file_path": "a", "content": 123}),
        ("edit_file", []),
        ("run_command", {"cmd": "sample", "timeout": False}),
        ("run_command", {"cmd": "s", "timeout": -1}),
        ("run_tests", {"selection": "suite"}),
        ("query_skill", {"query": 7}),
        ("finish", {"outcome": "bad", "summary": "x"}),
        ("record_hypothesis", dict(HYPOTHESIS, evidence=[False])),
        ("record_hypothesis", dict(HYPOTHESIS, extra=1)),
    ],
)
def test_bad_calls_return_errors(setup, name, args):
    tools = RepairTools(*setup, test_runner=Mock(), skill_lookup=Mock())
    assert tools.execute(name, args).startswith("Error:")
    assert len(tools.calls) == 1 and not tools.calls[0]["ok"]
