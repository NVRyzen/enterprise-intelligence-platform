"""Cross-encoder reranking of fused candidates."""

from __future__ import annotations

import asyncio
from typing import Protocol

from eip.config import Settings


class Reranker(Protocol):
    async def score(self, query: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name)

    async def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return await asyncio.to_thread(
            lambda: [float(s) for s in self._model.rerank(query, passages)]
        )


class NoopReranker:
    """Keeps the fused order (descending scores)."""

    async def score(self, query: str, passages: list[str]) -> list[float]:
        n = len(passages)
        return [float(n - i) for i in range(n)]


def build_reranker(settings: Settings) -> Reranker:
    if settings.reranker_provider == "none":
        return NoopReranker()
    return CrossEncoderReranker(settings.reranker_model)
