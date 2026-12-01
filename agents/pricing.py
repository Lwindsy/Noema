"""Model price table for cost estimates shown in the CLI and used by --max-cost.

Prices are USD per million tokens, from https://platform.claude.com/docs/en/about-claude/pricing
(checked 2026-11). Prompt-cache reads and 5-minute writes are priced relative to the input price.
Unknown models can be priced with NOEMA_PRICE_IN / NOEMA_PRICE_OUT; otherwise a conservative
$3 / $15 default is used and the estimate is labelled as such.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float  # multiplier on the input price
    cache_write: float = 1.25


# Longest matching prefix wins, so dated IDs (e.g. claude-sonnet-4-20250514) resolve too.
MODEL_PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(8, 40, 0.025),
    "claude-mythos-5-2": Price(8, 40, 0.025),
    "claude-opus-5-5": Price(4, 20, 0.05),
    "claude-sonnet-5-5": Price(2, 10, 0.05),
    # Haiku 5.5 base tier (prompts up to 100K tokens); longer prompts cost 5x.
    "claude-haiku-5-5": Price(0.10, 0.50, 0.1),
    # Base rates checked 2026-12-01: https://developers.openai.com/api/docs/pricing
    # Above 272K input tokens, input/cache rates double and output is 1.5x.
    # Cache writes cost 1.25x the uncached input rate: https://developers.openai.com/api/docs/models/gpt-6-luna
    "gpt-6-luna": Price(0.10, 0.50, 0.1),
    # Standard rates checked 2026-12-01: https://developers.openai.com/api/docs/pricing
    # Cache writes use the standard input rate for these models: https://developers.openai.com/api/docs/guides/prompt-caching
    # https://developers.openai.com/api/docs/models/gpt-5-nano
    "gpt-5-nano": Price(0.05, 0.40, 0.1, 1.0),
    # https://developers.openai.com/api/docs/models/gpt-4o-mini
    # CI uses only text models, and this prefix also matches separately priced variants such as gpt-4o-mini-tts.
    "gpt-4o-mini": Price(0.15, 0.60, 0.5, 1.0),
    # https://developers.openai.com/api/docs/models/gpt-5.4-nano
    "gpt-5.4-nano": Price(0.20, 1.25, 0.1, 1.0),
    "claude-opus-5": Price(5, 25, 0.1),
    "claude-sonnet-5": Price(2, 10, 0.1),
    "claude-opus-4-8": Price(5, 25, 0.1),
    "claude-opus-4-7": Price(5, 25, 0.1),
    "claude-opus-4-6": Price(5, 25, 0.1),
    "claude-opus-4-5": Price(5, 25, 0.1),
    "claude-opus-4-1": Price(15, 75, 0.1),
    "claude-opus-4": Price(15, 75, 0.1),
    "claude-sonnet-4": Price(3, 15, 0.1),
    "claude-haiku-4-5": Price(1, 5, 0.1),
}
DEFAULT_PRICE = Price(3, 15, 0.1)


def price_for(model: str) -> tuple[Price, bool]:
    """Return (price, known). ``known`` is False when falling back to the default."""
    env_in, env_out = os.environ.get("NOEMA_PRICE_IN"), os.environ.get("NOEMA_PRICE_OUT")
    if env_in and env_out:
        try:
            return Price(float(env_in), float(env_out), 0.1), True
        except ValueError:
            pass
    name = (model or "").lower()
    matches = [key for key in MODEL_PRICES if name.startswith(key)]
    if matches:
        return MODEL_PRICES[max(matches, key=len)], True
    return DEFAULT_PRICE, False


def estimate_cost(model: str, input_tokens: int, output_tokens: int,
                  cache_read_tokens: int = 0, cache_write_tokens: int = 0) -> tuple[float, bool]:
    """USD estimate. ``input_tokens`` is the total prompt size, including cached tokens."""
    price, known = price_for(model)
    uncached = max(0, input_tokens - cache_read_tokens - cache_write_tokens)
    cost = (uncached * price.input
            + cache_write_tokens * price.input * price.cache_write
            + cache_read_tokens * price.input * price.cache_read
            + output_tokens * price.output) / 1_000_000
    return cost, known
