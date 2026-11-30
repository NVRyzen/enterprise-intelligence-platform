"""Intelligent model routing.

Cheap, deterministic signals pick the smallest tier that can handle a request, so the
expensive primary model is reserved for complex, multi-source synthesis. Auxiliary
tasks (query rewriting, planning) always run on the fast tier.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from eip.llm.client import Effort, Tier

_COMPLEX_MARKERS = re.compile(
    r"\b(compare|contrast|trade-?offs?|why|analy[sz]e|implications?|recommend|strategy|"
    r"root cause|forecast|evaluate|explain how|step[- ]by[- ]step|pros and cons)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RouteDecision:
    tier: Tier
    effort: Effort
    reason: str


def route_synthesis(
    query: str, n_sources: int, n_agents: int, retry: bool = False
) -> RouteDecision:
    """Choose the model tier for final answer synthesis."""
    words = len(query.split())
    complex_markers = len(_COMPLEX_MARKERS.findall(query))
    score = 0
    score += 2 if n_agents > 1 else 0
    score += 1 if n_sources > 6 else 0
    score += 1 if words > 30 else 0
    score += min(complex_markers, 2)
    score += 2 if retry else 0  # a failed verification escalates to a stronger model

    if score >= 3:
        return RouteDecision("primary", "high", f"complex (score={score})")
    if score >= 1:
        return RouteDecision("balanced", "medium", f"moderate (score={score})")
    return RouteDecision("balanced", "low", f"simple (score={score})")
