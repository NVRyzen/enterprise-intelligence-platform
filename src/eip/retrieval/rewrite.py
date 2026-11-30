"""LLM query rewriting: disambiguate the question and expand it into focused sub-queries."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from eip.llm.client import LLM
from eip.observability.tracing import log

REWRITE_SYSTEM = """You rewrite user questions for an enterprise search engine that combines \
keyword (BM25) and semantic retrieval.

Produce:
- rewritten: the question restated as a precise, self-contained search query. Expand acronyms \
when you are confident, keep product names, IDs and numbers verbatim.
- sub_queries: 0-3 additional focused queries, only when the question has several distinct \
parts or would benefit from a synonym/terminology variant. Leave empty for simple questions.
- keywords: up to 6 exact terms that must appear in relevant passages.

Never answer the question."""


class QueryRewrite(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rewritten: str
    sub_queries: list[str]
    keywords: list[str]


async def rewrite_query(llm: LLM, query: str) -> QueryRewrite:
    try:
        rw = await llm.structured(
            tier="fast",
            system=REWRITE_SYSTEM,
            prompt=f"Question: {query}",
            schema=QueryRewrite,
            purpose="query_rewrite",
            effort="low",
            max_tokens=1024,
        )
        # Bound fan-out regardless of what the model returned.
        return QueryRewrite(
            rewritten=rw.rewritten, sub_queries=rw.sub_queries[:3], keywords=rw.keywords[:6]
        )
    except Exception as exc:  # rewriting is an optimisation; never fail retrieval on it
        log.warning("query_rewrite_failed", error=str(exc))
        return QueryRewrite(rewritten=query, sub_queries=[], keywords=[])
