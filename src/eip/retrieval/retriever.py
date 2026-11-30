"""Retrieval pipeline.

query -> (optional) LLM rewrite into several queries
      -> per query: permission-filtered dense + BM25 search
      -> reciprocal rank fusion across all rankings
      -> cross-encoder rerank of the fused top candidates
      -> indirect prompt-injection screening
      -> top-k ``RetrievedChunk``s
"""

from __future__ import annotations

from dataclasses import dataclass, field

from eip.config import Settings
from eip.llm.client import LLM
from eip.observability.tracing import span
from eip.retrieval.embeddings import Embedder
from eip.retrieval.index import MetadataFilter, SearchIndex, reciprocal_rank_fusion
from eip.retrieval.rerank import Reranker
from eip.retrieval.rewrite import rewrite_query
from eip.security.injection import BLOCK_THRESHOLD, FLAG_THRESHOLD
from eip.security.principal import Principal


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    title: str
    text: str
    section: str | None
    source: str
    fused_score: float
    rerank_score: float
    injection_flagged: bool = False

    def as_dict(self) -> dict:
        return self.__dict__.copy()


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    queries: list[str]
    dropped_for_injection: int = 0
    candidates_considered: int = 0
    stats: dict = field(default_factory=dict)


class Retriever:
    def __init__(
        self,
        settings: Settings,
        index: SearchIndex,
        embedder: Embedder,
        reranker: Reranker,
        llm: LLM | None = None,
    ) -> None:
        self.settings = settings
        self.index = index
        self.embedder = embedder
        self.reranker = reranker
        self.llm = llm

    async def retrieve(
        self,
        principal: Principal,
        query: str,
        *,
        top_k: int | None = None,
        filters: MetadataFilter | None = None,
        rewrite: bool | None = None,
    ) -> RetrievalResult:
        top_k = top_k or self.settings.retrieval_top_k
        rewrite = self.settings.query_rewriting_enabled if rewrite is None else rewrite

        with span("retrieval", tenant=principal.tenant_id, top_k=top_k, rewrite=rewrite):
            queries = [query]
            if rewrite and self.llm is not None:
                rw = await rewrite_query(self.llm, query)
                extra = [rw.rewritten, *rw.sub_queries]
                if rw.keywords:
                    extra.append(" ".join(rw.keywords))
                queries += [q for q in extra if q and q.strip().lower() != query.strip().lower()]

            tenant_index = self.index.tenant(principal.tenant_id)
            rankings: list[list[int]] = []
            for q in queries:
                qvec = await self.embedder.embed_query(q)
                dense, sparse = tenant_index.search(
                    principal,
                    qvec,
                    q,
                    candidate_k=self.settings.retrieval_candidate_k,
                    filters=filters,
                )
                rankings += [dense, sparse]

            fused = reciprocal_rank_fusion(rankings, k=self.settings.rrf_k)
            if not fused:
                return RetrievalResult(chunks=[], queries=queries)

            # Rerank a bounded pool (cross-encoders are the most expensive step).
            pool_size = max(top_k * 4, 20)
            pool = sorted(fused.items(), key=lambda kv: -kv[1])[:pool_size]
            pool_chunks = [tenant_index.chunks[i] for i, _ in pool]
            with span("rerank", candidates=len(pool_chunks)):
                rerank_scores = await self.reranker.score(query, [c.text for c in pool_chunks])

            ranked = sorted(
                zip(pool_chunks, (s for _, s in pool), rerank_scores, strict=True),
                key=lambda t: -t[2],
            )

            results: list[RetrievedChunk] = []
            dropped = 0
            for chunk, fused_score, rr in ranked:
                if chunk.injection_score >= BLOCK_THRESHOLD:
                    dropped += 1
                    continue
                results.append(
                    RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        title=chunk.title,
                        text=chunk.text,
                        section=chunk.section,
                        source=chunk.source,
                        fused_score=round(fused_score, 6),
                        rerank_score=round(rr, 6),
                        injection_flagged=chunk.injection_score >= FLAG_THRESHOLD,
                    )
                )
                if len(results) >= top_k:
                    break

            return RetrievalResult(
                chunks=results,
                queries=queries,
                dropped_for_injection=dropped,
                candidates_considered=len(fused),
            )
