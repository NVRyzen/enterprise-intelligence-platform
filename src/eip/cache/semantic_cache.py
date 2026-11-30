"""Permission-aware semantic cache for final answers.

A cached answer is reused only when **all** of these match:

* same tenant (separate buckets),
* same *access fingerprint* (roles, clearance, department) — a user must never receive
  an answer synthesised from documents they cannot read,
* same tenant *corpus version* — any ingest / archive / delete bumps the version and
  implicitly invalidates every cached answer for that tenant,
* query embedding cosine similarity >= threshold, and the entry is within its TTL.

Cache hits skip retrieval, all agents and all LLM calls, which is where the
repeated-query inference savings come from. Hit/miss counts are exposed via ``stats``.
"""

from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np

from eip.retrieval.embeddings import Embedder
from eip.security.principal import Principal


def access_fingerprint(p: Principal) -> str:
    raw = f"{sorted(p.roles)}|{int(p.clearance)}|{p.department or ''}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


@dataclass
class _Entry:
    vector: np.ndarray
    query: str
    payload: dict[str, Any]
    corpus_version: int
    created: float


class SemanticCache:
    def __init__(
        self,
        embedder: Embedder,
        *,
        threshold: float = 0.95,
        ttl_seconds: int = 3600,
        max_entries_per_bucket: int = 2000,
    ) -> None:
        self.embedder = embedder
        self.threshold = threshold
        self.ttl = ttl_seconds
        self.max_entries = max_entries_per_bucket
        self._buckets: dict[tuple[str, str], list[_Entry]] = defaultdict(list)
        self._corpus_version: dict[str, int] = defaultdict(int)
        self.hits = 0
        self.misses = 0

    def invalidate_tenant(self, tenant_id: str) -> None:
        self._corpus_version[tenant_id] += 1

    async def lookup(self, principal: Principal, query: str) -> dict[str, Any] | None:
        bucket = self._buckets.get((principal.tenant_id, access_fingerprint(principal)))
        if not bucket:
            self.misses += 1
            return None
        now, version = time.time(), self._corpus_version[principal.tenant_id]
        bucket[:] = [
            e for e in bucket if now - e.created < self.ttl and e.corpus_version == version
        ]
        if not bucket:
            self.misses += 1
            return None
        qvec = await self.embedder.embed_query(query)
        sims = np.array([float(e.vector @ qvec) for e in bucket])
        best = int(np.argmax(sims))
        if sims[best] >= self.threshold:
            self.hits += 1
            return {**bucket[best].payload, "cache_similarity": round(float(sims[best]), 4)}
        self.misses += 1
        return None

    async def store(self, principal: Principal, query: str, payload: dict[str, Any]) -> None:
        key = (principal.tenant_id, access_fingerprint(principal))
        bucket = self._buckets[key]
        bucket.append(
            _Entry(
                vector=await self.embedder.embed_query(query),
                query=query,
                payload=payload,
                corpus_version=self._corpus_version[principal.tenant_id],
                created=time.time(),
            )
        )
        if len(bucket) > self.max_entries:
            del bucket[: len(bucket) - self.max_entries]

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
            "entries": sum(len(b) for b in self._buckets.values()),
        }
