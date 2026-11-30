"""Token-level cost ledger.

Every LLM call records a ``UsageEntry`` into the ledger bound to the current request
(via a context variable). The API layer persists the ledger to the ``usage_records``
table and returns a cost summary with each answer.
"""

from __future__ import annotations

import contextvars
from dataclasses import asdict, dataclass, field

from eip.llm.pricing import cost_usd


@dataclass
class UsageEntry:
    purpose: str
    model: str
    input_tokens: int
    output_tokens: int
    cache_creation_tokens: int = 0
    cache_read_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0


@dataclass
class CostLedger:
    entries: list[UsageEntry] = field(default_factory=list)
    cache_hit: bool = False

    def record(
        self,
        *,
        purpose: str,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cache_creation_tokens: int = 0,
        cache_read_tokens: int = 0,
        latency_ms: float = 0.0,
    ) -> UsageEntry:
        entry = UsageEntry(
            purpose=purpose,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_creation_tokens=cache_creation_tokens,
            cache_read_tokens=cache_read_tokens,
            cost_usd=cost_usd(
                model, input_tokens, output_tokens, cache_creation_tokens, cache_read_tokens
            ),
            latency_ms=latency_ms,
        )
        self.entries.append(entry)
        return entry

    def record_fee(self, *, purpose: str, label: str, cost: float) -> UsageEntry:
        """A flat, non-token charge (e.g. per-call web search fees)."""
        entry = UsageEntry(
            purpose=purpose, model=label, input_tokens=0, output_tokens=0, cost_usd=cost
        )
        self.entries.append(entry)
        return entry

    @property
    def total_cost_usd(self) -> float:
        return round(sum(e.cost_usd for e in self.entries), 6)

    def summary(self) -> dict:
        by_model: dict[str, dict] = {}
        for e in self.entries:
            m = by_model.setdefault(
                e.model, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
            )
            m["calls"] += 1
            m["input_tokens"] += e.input_tokens + e.cache_creation_tokens + e.cache_read_tokens
            m["output_tokens"] += e.output_tokens
            m["cost_usd"] = round(m["cost_usd"] + e.cost_usd, 6)
        return {
            "total_cost_usd": self.total_cost_usd,
            "semantic_cache_hit": self.cache_hit,
            "by_model": by_model,
            "calls": [asdict(e) for e in self.entries],
        }


_current_ledger: contextvars.ContextVar[CostLedger | None] = contextvars.ContextVar(
    "eip_cost_ledger", default=None
)


def current_ledger() -> CostLedger:
    ledger = _current_ledger.get()
    if ledger is None:
        ledger = CostLedger()
        _current_ledger.set(ledger)
    return ledger


def bind_ledger(ledger: CostLedger) -> contextvars.Token:
    return _current_ledger.set(ledger)


def reset_ledger(token: contextvars.Token) -> None:
    _current_ledger.reset(token)
