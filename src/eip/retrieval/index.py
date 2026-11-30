"""Per-tenant hybrid search index (dense + BM25) with permission-aware pre-filtering.

Each tenant has a physically separate index object, so a query can never touch another
tenant's vectors. Inside a tenant, the ABAC predicate and metadata filters build a
boolean mask *before* scoring; masked-out chunks are never ranked.

The index is an in-process cache rebuilt from the database at startup (chunk text is
encrypted at rest in the DB). For very large corpora, replace ``TenantIndex`` with a
pgvector / OpenSearch-backed implementation of the same ``search`` signature.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from eip.retrieval.bm25 import BM25Index
from eip.security.abac import DocumentACL, can_read
from eip.security.principal import Principal


@dataclass
class IndexedChunk:
    chunk_id: str
    document_id: str
    tenant_id: str
    title: str
    text: str
    ordinal: int
    acl: DocumentACL
    section: str | None = None
    tags: tuple[str, ...] = ()
    source: str = ""
    injection_score: float = 0.0


@dataclass
class MetadataFilter:
    document_ids: list[str] | None = None
    tags_any: list[str] | None = None
    departments: list[str] | None = None
    title_contains: str | None = None

    def matches(self, c: IndexedChunk) -> bool:
        if self.document_ids and c.document_id not in self.document_ids:
            return False
        if self.tags_any and not set(self.tags_any) & set(c.tags):
            return False
        if self.departments and c.acl.department not in self.departments:
            return False
        return not (self.title_contains and self.title_contains.lower() not in c.title.lower())


@dataclass
class Candidate:
    chunk: IndexedChunk
    dense_rank: int | None = None
    sparse_rank: int | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None


@dataclass
class TenantIndex:
    dim: int
    chunks: list[IndexedChunk] = field(default_factory=list)
    vectors: np.ndarray = field(default=None)  # type: ignore[assignment]
    bm25: BM25Index = field(default_factory=BM25Index)

    def __post_init__(self) -> None:
        if self.vectors is None:
            self.vectors = np.zeros((0, self.dim), dtype=np.float32)

    def add(self, chunks: list[IndexedChunk], vectors: np.ndarray) -> None:
        self.chunks.extend(chunks)
        self.vectors = np.vstack([self.vectors, vectors.astype(np.float32)])
        for c in chunks:
            self.bm25.add(c.text)

    def remove_document(self, document_id: str) -> int:
        keep = [i for i, c in enumerate(self.chunks) if c.document_id != document_id]
        removed = len(self.chunks) - len(keep)
        if removed:
            self.chunks = [self.chunks[i] for i in keep]
            self.vectors = self.vectors[keep] if keep else np.zeros((0, self.dim), np.float32)
            self.bm25.rebuild([c.text for c in self.chunks])
        return removed

    def set_status(self, document_id: str, status: str) -> None:
        for c in self.chunks:
            if c.document_id == document_id:
                c.acl = DocumentACL(
                    tenant_id=c.acl.tenant_id,
                    classification=c.acl.classification,
                    department=c.acl.department,
                    allowed_roles=c.acl.allowed_roles,
                    status=status,
                )

    def _mask(self, principal: Principal, filters: MetadataFilter | None) -> np.ndarray:
        decisions: dict[str, bool] = {}
        mask = np.zeros(len(self.chunks), dtype=bool)
        for i, c in enumerate(self.chunks):
            allowed = decisions.get(c.document_id)
            if allowed is None:
                allowed = decisions[c.document_id] = can_read(principal, c.acl)
            mask[i] = allowed and (filters is None or filters.matches(c))
        return mask

    def search(
        self,
        principal: Principal,
        query_vec: np.ndarray,
        query_text: str,
        *,
        candidate_k: int,
        filters: MetadataFilter | None = None,
    ) -> tuple[list[int], list[int]]:
        """Return (dense_ranking, sparse_ranking) as lists of chunk positions."""
        if not self.chunks:
            return [], []
        mask = self._mask(principal, filters)
        if not mask.any():
            return [], []
        dense = self.vectors @ query_vec
        dense[~mask] = -np.inf
        dense_order = [int(i) for i in np.argsort(-dense)[:candidate_k] if mask[i]]

        sparse = self.bm25.scores(query_text, mask)
        sparse_order = [int(i) for i in np.argsort(-sparse)[:candidate_k] if sparse[i] > 0]
        return dense_order, sparse_order


class SearchIndex:
    """Registry of per-tenant indexes."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._tenants: dict[str, TenantIndex] = {}
        self._lock = asyncio.Lock()

    def tenant(self, tenant_id: str) -> TenantIndex:
        if tenant_id not in self._tenants:
            self._tenants[tenant_id] = TenantIndex(dim=self.dim)
        return self._tenants[tenant_id]

    async def add(self, tenant_id: str, chunks: list[IndexedChunk], vectors: np.ndarray) -> None:
        async with self._lock:
            self.tenant(tenant_id).add(chunks, vectors)

    async def remove_document(self, tenant_id: str, document_id: str) -> int:
        async with self._lock:
            return self.tenant(tenant_id).remove_document(document_id)

    async def set_status(self, tenant_id: str, document_id: str, status: str) -> None:
        async with self._lock:
            self.tenant(tenant_id).set_status(document_id, status)

    def stats(self) -> dict[str, int]:
        return {tid: len(ix.chunks) for tid, ix in self._tenants.items()}


def reciprocal_rank_fusion(rankings: Iterable[list[int]], k: int = 60) -> dict[int, float]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return scores
