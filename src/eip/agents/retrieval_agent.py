"""Retrieval agent: hybrid search over the tenant's permitted documents."""

from __future__ import annotations

from eip.agents.state import AgentOutput, Evidence
from eip.retrieval.index import MetadataFilter
from eip.retrieval.retriever import Retriever
from eip.security.principal import Principal


async def run_retrieval_agent(
    retriever: Retriever, principal: Principal, query: str, filters: dict | None
) -> AgentOutput:
    try:
        result = await retriever.retrieve(
            principal, query, filters=MetadataFilter(**filters) if filters else None
        )
    except Exception as exc:
        return AgentOutput(agent="retrieval", summary="", evidence=[], data={}, error=str(exc))

    evidence = [
        Evidence(
            source_id=f"D{i}",
            kind="document",
            title=c.title + (f" › {c.section}" if c.section else ""),
            text=c.text,
            ref={
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "source": c.source,
                "rerank_score": c.rerank_score,
                "injection_flagged": c.injection_flagged,
            },
        )
        for i, c in enumerate(result.chunks, start=1)
    ]
    return AgentOutput(
        agent="retrieval",
        summary=f"Retrieved {len(evidence)} passages from {len({e['ref']['document_id'] for e in evidence})} documents.",
        evidence=evidence,
        data={
            "queries": result.queries,
            "candidates_considered": result.candidates_considered,
            "dropped_for_injection": result.dropped_for_injection,
        },
        error=None,
        pending_action=None,
    )
