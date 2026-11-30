"""Per-model token pricing (USD per 1M tokens) used for token-level cost monitoring."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    input: float
    output: float
    cache_write: float  # 5-minute cache writes are billed at 1.25x input
    cache_read: float


def _price(inp: float, out: float, cache_read: float | None = None) -> ModelPrice:
    return ModelPrice(
        input=inp,
        output=out,
        cache_write=inp * 1.25,
        cache_read=cache_read if cache_read is not None else inp * 0.1,
    )


PRICES: dict[str, ModelPrice] = {
    "claude-opus-5-5": _price(4.00, 20.00, 0.20),
    "claude-sonnet-5-5": _price(2.00, 10.00, 0.10),
    "claude-haiku-5-5": _price(0.10, 0.50),
    "claude-opus-5": _price(5.00, 25.00),
    "claude-sonnet-5": _price(2.00, 10.00),
    "claude-opus-4-8": _price(5.00, 25.00),
    # OpenAI: no cache-write premium; cached input billed at the cached rate.
    "gpt-5": ModelPrice(1.25, 10.00, 1.25, 0.125),
    "gpt-5-mini": ModelPrice(0.25, 2.00, 0.25, 0.025),
    "gpt-5-nano": ModelPrice(0.05, 0.40, 0.05, 0.005),
}

_UNKNOWN = _price(5.00, 25.00)  # conservative default for unlisted models


_OVERRIDES: dict[str, ModelPrice] = {}


def set_price_overrides(overrides: dict[str, list[float]]) -> None:
    """Install configured prices: {"model": [input, output, cached_input]} (USD / 1M tokens)."""
    _OVERRIDES.clear()
    for model, values in overrides.items():
        inp, out, cached = (list(values) + [0.0, 0.0, 0.0])[:3]
        _OVERRIDES[model] = ModelPrice(inp, out, inp, cached or inp * 0.1)


def price_for(model: str) -> ModelPrice:
    """Exact match, else the longest known prefix (handles dated snapshots like gpt-5-2025-08-07)."""
    if model in _OVERRIDES:
        return _OVERRIDES[model]
    if model in PRICES:
        return PRICES[model]
    matches = [k for k in PRICES if model.startswith(k + "-")]
    return PRICES[max(matches, key=len)] if matches else _UNKNOWN


def cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cache_creation_tokens: int = 0,
    cache_read_tokens: int = 0,
) -> float:
    p = price_for(model)
    return (
        input_tokens * p.input
        + output_tokens * p.output
        + cache_creation_tokens * p.cache_write
        + cache_read_tokens * p.cache_read
    ) / 1_000_000
