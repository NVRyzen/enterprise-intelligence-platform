"""Retrieval and answer-quality metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class RelevantSpan:
    doc: str  # document source filename
    evidence: str  # substring that a relevant chunk must contain


def is_relevant(chunk_source: str, chunk_text: str, rel: RelevantSpan) -> bool:
    return chunk_source == rel.doc and rel.evidence.lower() in " ".join(chunk_text.lower().split())


def first_relevant_rank(results: list[tuple[str, str]], relevant: list[RelevantSpan]) -> int | None:
    """1-based rank of the first chunk that contains any relevant evidence span."""
    for rank, (source, text) in enumerate(results, start=1):
        if any(is_relevant(source, text, r) for r in relevant):
            return rank
    return None


def recall_at_k(ranks: list[int | None], k: int) -> float:
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks) if ranks else 0.0


def mrr(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0


def ndcg_at_k(ranks: list[int | None], k: int) -> float:
    """Binary relevance, single relevant item per query."""
    return sum(1 / math.log2(r + 1) for r in ranks if r and r <= k) / len(ranks) if ranks else 0.0
