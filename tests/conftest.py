"""Shared pytest fixtures."""

from __future__ import annotations

import pytest

from agents.agent import Agent
from tests.mock_llm import MockLLM


@pytest.fixture
def env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("NOEMA_AUTO_SKILL_EVOLUTION", "0")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.chdir(ws)
    (ws / "a.txt").write_text("alpha\n", encoding="utf-8")
    (ws / "b.txt").write_text("beta\n", encoding="utf-8")
    mocks: list[MockLLM] = []

    def make(protocol: str, script, **agent_kwargs) -> tuple[Agent, MockLLM]:
        mock = MockLLM(script).start()
        mocks.append(mock)
        base = {"api_base": mock.openai_base} if protocol == "openai" else {"anthropic_base_url": mock.anthropic_base}
        agent = Agent(model="mock-model", api_key="test-key", **base, **agent_kwargs)
        return agent, mock

    yield make
    for m in mocks:
        m.stop()
