"""Application wiring: build all services, and the query orchestration service."""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.types import Command
from sqlalchemy import select

from eip.agents.deps import Services
from eip.agents.graph import build_graph
from eip.cache.semantic_cache import SemanticCache
from eip.config import Settings
from eip.governance import audit
from eip.ingestion.pipeline import IngestionService, rehydrate_index
from eip.llm.client import LLM, build_llm
from eip.llm.pricing import set_price_overrides
from eip.mcp_integration.builtin_tools import register_builtin_tools
from eip.mcp_integration.registry import ToolRegistry, register_external_mcp_servers
from eip.observability.costs import CostLedger, bind_ledger, reset_ledger
from eip.observability.tracing import log, span
from eip.retrieval.embeddings import Embedder, build_embedder
from eip.retrieval.index import SearchIndex
from eip.retrieval.rerank import Reranker, build_reranker
from eip.retrieval.retriever import Retriever
from eip.security.crypto import FieldCipher
from eip.security.principal import Principal
from eip.storage.db import Database
from eip.storage.models import Approval, UsageRecord


async def build_services(
    settings: Settings,
    *,
    llm: LLM | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    start_workers: bool = True,
) -> Services:
    set_price_overrides(settings.model_prices)
    db = Database(settings.database_url)
    await db.create_all()
    embedder = embedder or build_embedder(settings)
    reranker = reranker or build_reranker(settings)
    llm = llm or build_llm(settings)
    cipher = FieldCipher(settings)
    index = SearchIndex(dim=embedder.dim)
    retriever = Retriever(settings, index, embedder, reranker, llm)
    ingestion = IngestionService(settings, db, index, embedder, cipher)
    cache = SemanticCache(
        embedder,
        threshold=settings.semantic_cache_threshold,
        ttl_seconds=settings.semantic_cache_ttl_seconds,
    )
    svc = Services(
        settings=settings,
        db=db,
        llm=llm,
        embedder=embedder,
        index=index,
        retriever=retriever,
        cipher=cipher,
        ingestion=ingestion,
        cache=cache,
        tools=ToolRegistry(),
    )
    ingestion.on_change.append(cache.invalidate_tenant)
    register_builtin_tools(svc, svc.tools)
    if settings.mcp_servers_config and settings.mcp_servers_config.exists():
        await register_external_mcp_servers(svc.tools, settings.mcp_servers_config)

    restored = await rehydrate_index(db, index, cipher)
    log.info("index_rehydrated", chunks=restored)
    if start_workers:
        await ingestion.start()
    return svc


class QueryService:
    """Runs the agent graph for a request, with caching, HITL bookkeeping, cost tracking and audit."""

    def __init__(self, svc: Services, checkpointer: Any | None = None) -> None:
        self.svc = svc
        self.graph = build_graph(svc, checkpointer)

    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    async def ask(
        self, principal: Principal, query: str, filters: dict | None = None, use_cache: bool = True
    ) -> dict[str, Any]:
        request_id = uuid.uuid4().hex
        ledger = CostLedger()
        token = bind_ledger(ledger)
        try:
            with span("query", tenant=principal.tenant_id, request_id=request_id):
                settings = self.svc.settings
                if use_cache and settings.semantic_cache_enabled and not filters:
                    cached = await self.svc.cache.lookup(principal, query)
                    if cached is not None:
                        ledger.cache_hit = True
                        result = {**cached, "request_id": request_id, "cached": True}
                        await self._persist(principal, request_id, query, result, ledger)
                        return {**result, "cost": ledger.summary()}

                state = {
                    "request_id": request_id,
                    "query": query,
                    "principal": principal.model_dump(mode="json"),
                    "filters": filters,
                }
                out = await self.graph.ainvoke(state, self._config(request_id))
                result = await self._handle_output(principal, request_id, query, out)
                if (
                    use_cache
                    and settings.semantic_cache_enabled
                    and not filters
                    and result.get("status") == "answered"
                ):
                    await self.svc.cache.store(
                        principal,
                        query,
                        {k: v for k, v in result.items() if k not in ("request_id", "cost")},
                    )
                await self._persist(principal, request_id, query, result, ledger)
                return {**result, "cost": ledger.summary()}
        finally:
            reset_ledger(token)

    async def _handle_output(
        self, principal: Principal, request_id: str, query: str, out: dict
    ) -> dict:
        interrupts = out.get("__interrupt__")
        if interrupts:
            payload = interrupts[0].value
            async with self.svc.db.session() as s:
                approval = Approval(
                    tenant_id=principal.tenant_id,
                    thread_id=request_id,
                    requested_by=principal.user_id,
                    reason=payload.get("type", "approval"),
                    payload=payload,
                )
                s.add(approval)
                await s.flush()
                await audit.record(
                    s,
                    tenant_id=principal.tenant_id,
                    actor=principal.user_id,
                    action="approval.requested",
                    resource=approval.id,
                    details={"type": payload.get("type"), "request_id": request_id},
                )
                approval_id = approval.id
            return {
                "request_id": request_id,
                "status": "pending_approval",
                "approval_id": approval_id,
                "approval_type": payload.get("type"),
                "answer": None,
            }
        return {"request_id": request_id, "cached": False, **out["final"]}

    async def resume(
        self,
        reviewer: Principal,
        approval_id: str,
        approved: bool,
        comment: str | None = None,
        edited_answer: str | None = None,
    ) -> dict[str, Any]:
        from datetime import UTC, datetime

        async with self.svc.db.session() as s:
            approval = await s.get(Approval, approval_id)
            if approval is None or approval.tenant_id != reviewer.tenant_id:
                raise LookupError("approval not found")
            if approval.status != "pending":
                raise ValueError(f"approval already {approval.status}")
            if approval.requested_by == reviewer.user_id:
                raise PermissionError(
                    "requesters cannot approve their own requests (separation of duties)"
                )
            approval.status = "approved" if approved else "rejected"
            approval.reviewer = reviewer.user_id
            approval.comment = comment
            approval.decided_at = datetime.now(UTC)
            thread_id, requester = approval.thread_id, approval.requested_by
            await audit.record(
                s,
                tenant_id=reviewer.tenant_id,
                actor=reviewer.user_id,
                action=f"approval.{approval.status}",
                resource=approval.id,
                details={"comment": comment, "request_id": thread_id},
            )

        ledger = CostLedger()
        token = bind_ledger(ledger)
        try:
            decision = {"approved": approved, "reviewer": reviewer.user_id, "comment": comment}
            if edited_answer:
                decision["edited_answer"] = edited_answer
            out = await self.graph.ainvoke(Command(resume=decision), self._config(thread_id))
            requester_principal = Principal.model_validate(
                (await self.graph.aget_state(self._config(thread_id))).values["principal"]
            )
            result = await self._handle_output(requester_principal, thread_id, "", out)
            await self._persist(requester_principal, thread_id, "(resumed)", result, ledger)
            return {**result, "cost": ledger.summary(), "requested_by": requester}
        finally:
            reset_ledger(token)

    async def get_result(self, principal: Principal, request_id: str) -> dict[str, Any] | None:
        snapshot = await self.graph.aget_state(self._config(request_id))
        values = snapshot.values if snapshot else None
        if not values or values.get("principal", {}).get("tenant_id") != principal.tenant_id:
            return None
        if (
            values["principal"].get("user_id") != principal.user_id
            and "admin" not in principal.roles
        ):
            return None
        if snapshot.next:
            return {"request_id": request_id, "status": "pending_approval", "answer": None}
        return {"request_id": request_id, **values.get("final", {})}

    async def _persist(
        self, principal: Principal, request_id: str, query: str, result: dict, ledger: CostLedger
    ) -> None:
        async with self.svc.db.session() as s:
            for e in ledger.entries:
                s.add(
                    UsageRecord(
                        tenant_id=principal.tenant_id,
                        user_id=principal.user_id,
                        request_id=request_id,
                        purpose=e.purpose,
                        model=e.model,
                        input_tokens=e.input_tokens,
                        output_tokens=e.output_tokens,
                        cache_creation_tokens=e.cache_creation_tokens,
                        cache_read_tokens=e.cache_read_tokens,
                        cost_usd=e.cost_usd,
                        semantic_cache_hit=ledger.cache_hit,
                    )
                )
            if ledger.cache_hit:
                s.add(
                    UsageRecord(
                        tenant_id=principal.tenant_id,
                        user_id=principal.user_id,
                        request_id=request_id,
                        purpose="semantic_cache_hit",
                        model="cache",
                        input_tokens=0,
                        output_tokens=0,
                        cost_usd=0.0,
                        semantic_cache_hit=True,
                    )
                )
            await audit.record(
                s,
                tenant_id=principal.tenant_id,
                actor=principal.user_id,
                action="query",
                resource=request_id,
                details={
                    "status": result.get("status"),
                    "query_chars": len(query),
                    "cached": ledger.cache_hit,
                    "sources": [x.get("source_id") for x in result.get("sources", []) or []],
                    "cost_usd": ledger.total_cost_usd,
                },
            )

    async def pending_approvals(self, principal: Principal) -> list[Approval]:
        async with self.svc.db.session() as s:
            return list(
                (
                    await s.execute(
                        select(Approval)
                        .where(
                            Approval.tenant_id == principal.tenant_id, Approval.status == "pending"
                        )
                        .order_by(Approval.created_at)
                    )
                ).scalars()
            )
