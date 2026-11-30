"""Dense embedding providers.

* ``FastEmbedEmbedder`` – local ONNX models (default ``BAAI/bge-small-en-v1.5``); no GPU or
  external API required. Uses asymmetric query/passage encoding.
* ``HashEmbedder`` – deterministic feature-hashing embedder for tests and offline CI.
"""

from __future__ import annotations

import asyncio
import hashlib
from typing import Protocol

import numpy as np

from eip.config import Settings
from eip.retrieval.text import tokenize


class Embedder(Protocol):
    dim: int

    async def embed_passages(self, texts: list[str]) -> np.ndarray: ...

    async def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class FastEmbedEmbedder:
    def __init__(self, model_name: str, batch_size: int = 32, threads: int | None = None) -> None:
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model_name, threads=threads)
        self._batch_size = batch_size
        self.dim = int(self._model.embedding_size)

    async def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        vecs = await asyncio.to_thread(
            lambda: list(self._model.passage_embed(texts, batch_size=self._batch_size))
        )
        return _normalize(np.vstack(vecs))

    async def embed_query(self, text: str) -> np.ndarray:
        vecs = await asyncio.to_thread(lambda: list(self._model.query_embed(text)))
        return _normalize(np.asarray(vecs[0]))


class HashEmbedder:
    """Signed feature hashing over unigrams + bigrams. Lexical, but stable and dependency-free."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = tokenize(text)
        feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return v

    async def embed_passages(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalize(np.vstack([self._vec(t) for t in texts]))

    async def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vec(text))


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "hash":
        return HashEmbedder()
    return FastEmbedEmbedder(
        settings.embedding_model,
        batch_size=settings.embedding_batch_size,
        threads=settings.embedding_threads,
    )
