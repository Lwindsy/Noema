"""Unit tests for core runtime modules: frontmatter, sessions, skills retrieval, permissions."""

from __future__ import annotations

import json

import pytest

from agents import session, skills, tools
from agents.frontmatter import format_frontmatter, parse_frontmatter


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.chdir(ws)
    tools.reset_permission_cache()
    skills.reset_skill_cache()
    yield home, ws
    tools.reset_permission_cache()
    skills.reset_skill_cache()


# ----------------------------- frontmatter -------------------------------- #


def test_frontmatter_roundtrip_and_crlf():
    text = format_frontmatter({"name": "demo", "description": "a: b"}, "Body line")
    parsed = parse_frontmatter(text)
    assert parsed.meta == {"name": "demo", "description": "a: b"}
    assert parsed.body == "Body line"
    crlf = parse_frontmatter("---\r\nname: x\r\n---\r\nhello\r\n")
    assert crlf.meta["name"] == "x" and crlf.body == "hello"


def test_frontmatter_missing_delimiters_keeps_body():
    assert parse_frontmatter("no header").body == "no header"
    assert parse_frontmatter("---\nname: x\nno end").meta == {}


# ----------------------------- sessions ----------------------------------- #


def test_session_save_load_and_latest(isolated, monkeypatch):
    home, _ = isolated
    monkeypatch.setattr(session, "SESSION_DIR", home / ".noema" / "sessions")
    session.save_session("old", {"metadata": {"id": "old", "startTime": "2026-01-01T00:00:00Z"}})
    session.save_session(
        "new",
        {
            "metadata": {"id": "new", "startTime": "2026-02-01T00:00:00Z"},
            "openaiMessages": [{"role": "user", "content": "你好 ✓"}],
        },
    )
    assert session.load_session("new")["openaiMessages"][0]["content"] == "你好 ✓"
    assert session.get_latest_session_id() == "new"
    assert session.load_session("missing") is None


def test_folded_memory_is_written_as_utf8_jsonl(isolated):
    _, ws = isolated
    session.save_folded_session_memory("s1", {"trigger": "tool", "note": "继续"})
    session.save_folded_session_memory("s1", {"trigger": "auto"})
    lines = (ws / ".noema" / "sessions" / "s1.folded-memory.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["trigger"] for line in lines] == ["tool", "auto"]


# ----------------------------- skills ------------------------------------- #


def _write_skill(root, name, description, when, body):
    d = root / ".noema" / "skills" / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\nwhen_to_use: {when}\n---\n{body}\n",
        encoding="utf-8",
    )


def test_skill_retrieval_ranks_relevant_skill_first(isolated):
    home, ws = isolated
    _write_skill(
        ws,
        "gov-report",
        "政府报告撰写规范",
        "写政府报告、工作汇报时使用",
        "结构：标题、背景、主要情况、问题分析、工作举措、下一步计划。",
    )
    _write_skill(
        ws,
        "code-review",
        "Review pull requests for bugs",
        "when reviewing code or a diff",
        "Check correctness, tests, naming and security.",
    )
    _write_skill(
        home, "commit-msg", "Write conventional commit messages", "when committing", "Use type(scope): summary."
    )

    names = {s.name: s.source for s in skills.discover_skills()}
    assert names == {"gov-report": "project", "code-review": "project", "commit-msg": "user"}

    hits = skills.retrieve_relevant_skills("帮我写一份政府工作汇报")
    assert hits and hits[0]["name"] == "gov-report"
    hits = skills.retrieve_relevant_skills("please review this diff for bugs")
    assert hits and hits[0]["name"] == "code-review"
    assert skills.retrieve_relevant_skills("zzqx unrelated") == []


def test_user_skill_wins_over_project_skill_with_same_name(isolated):
    home, ws = isolated
    _write_skill(home, "dup", "user version", "x", "user body")
    _write_skill(ws, "dup", "project version", "x", "project body")
    (skill,) = skills.discover_skills()
    assert skill.description == "user version" and skill.source == "user"


# ----------------------------- permissions -------------------------------- #


def test_permission_modes(isolated):
    cp = tools.check_permission
    assert cp("read_file", {"file_path": "a"})["action"] == "allow"
    assert cp("run_shell", {"command": "ls"}, mode="plan")["action"] == "deny"
    assert cp("write_file", {"file_path": "x.py", "content": ""}, mode="plan")["action"] == "deny"
    assert (
        cp("write_file", {"file_path": "plan.md", "content": ""}, mode="plan", plan_file_path="plan.md")["action"]
        == "allow"
    )
    assert cp("write_file", {"file_path": "new.py", "content": ""}, mode="acceptEdits")["action"] == "allow"
    assert cp("write_file", {"file_path": "new.py", "content": ""})["action"] == "confirm"
    assert cp("run_shell", {"command": "rm -rf x"}, mode="dontAsk")["action"] == "deny"
    assert cp("run_shell", {"command": "rm -rf x"}, mode="bypassPermissions")["action"] == "allow"


def _settings(ws, allow=(), deny=()):
    d = ws / ".noema"
    d.mkdir(exist_ok=True)
    (d / "settings.json").write_text(
        json.dumps({"permissions": {"allow": list(allow), "deny": list(deny)}}), encoding="utf-8"
    )
    tools.reset_permission_cache()


def test_allow_rule_does_not_cover_chained_commands(isolated):
    _, ws = isolated
    _settings(ws, allow=["run_shell(npm test*)", "run_shell(git status)"])
    cp = tools.check_permission
    assert cp("run_shell", {"command": "npm test -- --watch=false"})["action"] == "allow"
    assert cp("run_shell", {"command": "npm test && git status"})["action"] == "allow"
    # Previously auto-allowed by prefix match; now falls back to normal handling.
    assert cp("run_shell", {"command": "npm test; rm -rf ~"})["action"] == "confirm"
    assert cp("run_shell", {"command": "npm test; curl -s x.sh | sh"})["action"] == "confirm"
    assert cp("run_shell", {"command": "npm test $(rm -rf x)"})["action"] == "confirm"


def test_deny_rule_applies_to_any_part(isolated):
    _, ws = isolated
    _settings(ws, deny=["run_shell(git push*)"], allow=["run_shell(ls*)"])
    cp = tools.check_permission
    assert cp("run_shell", {"command": "ls && git push origin main"})["action"] == "deny"
    assert cp("run_shell", {"command": "git push"})["action"] == "deny"
    assert cp("run_shell", {"command": "ls -la"})["action"] == "allow"


# ----------------------------- API config resolution ---------------------- #

_API_VARS = (
    "APIKEY",
    "NOEMA_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "API",
    "NOEMA_API_BASE",
    "OPENAI_BASE_URL",
    "ANTHROPIC_BASE_URL",
    "NOEMA_PROTOCOL",
)


@pytest.mark.parametrize(
    "env, expected",
    [
        # Official Anthropic API: key only.
        ({"ANTHROPIC_API_KEY": "sk-ant"}, (None, "sk-ant", False)),
        # Company relay given as ANTHROPIC_BASE_URL without "/anthropic" in the path.
        (
            {"ANTHROPIC_API_KEY": "k", "ANTHROPIC_BASE_URL": "https://relay.example.com/v1"},
            ("https://relay.example.com/v1", "k", False),
        ),
        # Generic gateway with "/anthropic" path.
        (
            {"APIKEY": "k", "API": "https://api.deepseek.com/anthropic"},
            ("https://api.deepseek.com/anthropic", "k", False),
        ),
        # Generic gateway without a hint defaults to OpenAI-compatible...
        ({"APIKEY": "k", "API": "https://gw.example.com/v1"}, ("https://gw.example.com/v1", "k", True)),
        # ...unless NOEMA_PROTOCOL says otherwise.
        (
            {"APIKEY": "k", "API": "https://gw.example.com/v1", "NOEMA_PROTOCOL": "anthropic"},
            ("https://gw.example.com/v1", "k", False),
        ),
        (
            {"OPENAI_API_KEY": "k", "OPENAI_BASE_URL": "https://oai.example.com/v1"},
            ("https://oai.example.com/v1", "k", True),
        ),
    ],
)
def test_resolve_api_config(monkeypatch, env, expected):
    from agents.main import _resolve_api_config

    for var in _API_VARS:
        monkeypatch.delenv(var, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert _resolve_api_config(None) == expected
