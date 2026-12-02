"""Model-aware cost estimates and clean MCP subprocess shutdown."""

from __future__ import annotations

import asyncio
import sys

import pytest

from agents.mcp_client import McpConnection
from agents.pricing import Price, estimate_cost, price_for


@pytest.fixture(autouse=True)
def _no_price_override(monkeypatch):
    monkeypatch.delenv("NOEMA_PRICE_IN", raising=False)
    monkeypatch.delenv("NOEMA_PRICE_OUT", raising=False)


def test_haiku_one_liner_costs_fractions_of_a_cent():
    # The smoke prompt from the CLI: 14,882 input / 56 output tokens.
    cost, known = estimate_cost("claude-haiku-5-5", 14882, 56)
    assert known and cost == pytest.approx(0.0015162)


@pytest.mark.parametrize(
    "model, expected",
    [
        ("claude-sonnet-4-20250514", (3, 15)),
        ("claude-opus-4-20250514", (15, 75)),
        ("claude-opus-4-1-20250805", (15, 75)),
        ("claude-opus-4-6", (5, 25)),
        ("claude-sonnet-5-5", (2, 10)),
        ("claude-sonnet-5", (2, 10)),
        ("claude-haiku-5-5", (0.10, 0.50)),
    ],
)
def test_price_lookup_uses_longest_prefix(model, expected):
    price, known = price_for(model)
    assert known and (price.input, price.output) == expected


@pytest.mark.parametrize(
    "model, snapshot, expected",
    [
        ("gpt-5-nano", "2025-08-07", Price(0.05, 0.40, 0.1, 1.0)),
        ("gpt-4o-mini", "2024-07-18", Price(0.15, 0.60, 0.5, 1.0)),
        ("gpt-5.4-nano", "2026-03-17", Price(0.20, 1.25, 0.1, 1.0)),
    ],
)
def test_candidate_prices_match_alias_and_snapshot(model, snapshot, expected):
    assert price_for(model) == (expected, True)
    assert price_for(f"{model}-{snapshot}") == (expected, True)


def test_unknown_model_falls_back_and_env_override(monkeypatch):
    price, known = price_for("deepseek-v4-pro")
    assert not known and (price.input, price.output) == (3, 15)
    monkeypatch.setenv("NOEMA_PRICE_IN", "0.5")
    monkeypatch.setenv("NOEMA_PRICE_OUT", "2")
    price, known = price_for("deepseek-v4-pro")
    assert known and (price.input, price.output) == (0.5, 2)


def test_cached_tokens_are_discounted():
    assert price_for("gpt-6-luna") == (Price(0.10, 0.50, 0.1, 1.25), True)
    full, _ = estimate_cost("claude-haiku-5-5", 1_000_000, 0)
    cached, _ = estimate_cost("claude-haiku-5-5", 1_000_000, 0, cache_read_tokens=900_000)
    assert full == pytest.approx(0.10) and cached == pytest.approx(0.019)


def test_mcp_aclose_reaps_process_and_closes_transport(tmp_path):
    server = tmp_path / "idle_server.py"
    server.write_text("import sys\nfor _ in sys.stdin:\n    pass\n", encoding="utf-8")

    async def scenario():
        conn = McpConnection("idle", sys.executable, [str(server)])
        await conn.connect()
        proc = conn._process
        await conn.aclose()
        return proc

    proc = asyncio.run(scenario())
    assert proc.returncode is not None
    transport = getattr(proc, "_transport", None)
    assert transport is None or transport.is_closing()
