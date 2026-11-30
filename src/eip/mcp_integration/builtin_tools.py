"""Built-in enterprise tools. Registered in the ``ToolRegistry`` (for the research agent)
and exposed to external AI clients by the MCP server. Every handler receives the caller's
``Principal`` and enforces tenant isolation and ABAC itself."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy import select

from eip.agents.deps import Services
from eip.agents.sql_agent import format_schema
from eip.agents.sql_guard import AnalyticsDB, UnsafeSQLError, validate_sql
from eip.mcp_integration.registry import Tool, ToolRegistry
from eip.security.abac import DocumentACL, can_read
from eip.security.principal import Clearance, Principal
from eip.security.rbac import Permission
from eip.storage.models import Document


def _obj(properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
        "additionalProperties": False,
    }


def make_builtin_tools(svc: Services) -> list[Tool]:
    settings = svc.settings

    async def search_knowledge_base(p: Principal, args: dict[str, Any]) -> str:
        top_k = max(1, min(int(args.get("top_k") or 5), 10))
        res = await svc.retriever.retrieve(p, args["query"], top_k=top_k, rewrite=False)
        if not res.chunks:
            return "No matching documents you have access to."
        return "\n\n".join(
            f"[{i}] {c.title}{' › ' + c.section if c.section else ''} (document_id={c.document_id})\n{c.text}"
            for i, c in enumerate(res.chunks, start=1)
        )

    async def describe_analytics_schema(p: Principal, args: dict[str, Any]) -> str:
        db = AnalyticsDB(settings.analytics_db_dir, p.tenant_id)
        sensitive = set(settings.hitl_sensitive_tables)
        visible = {t: c for t, c in (await db.schema()).items() if t not in sensitive}
        samples = await db.sample_values(skip=sensitive)
        return format_schema(visible, samples) or "No analytics database configured."

    async def run_analytics_sql(p: Principal, args: dict[str, Any]) -> str:
        db = AnalyticsDB(settings.analytics_db_dir, p.tenant_id)
        schema = await db.schema()
        try:
            validated = validate_sql(
                args["sql"],
                known_tables=set(schema),
                sensitive_tables=set(settings.hitl_sensitive_tables),
                row_limit=settings.sql_row_limit,
            )
        except UnsafeSQLError as exc:
            return f"Query rejected: {exc}"
        if validated.sensitive_tables:
            # Tools have no approval path; sensitive tables are only reachable through the
            # SQL agent's human-in-the-loop flow.
            return f"Query rejected: tables {sorted(validated.sensitive_tables)} require human approval."
        result = await db.execute(validated)
        return f"SQL: {validated.sql}\n{result.to_markdown()}"

    async def list_documents(p: Principal, args: dict[str, Any]) -> str:
        async with svc.db.session() as s:
            docs = (
                (
                    await s.execute(
                        select(Document).where(
                            Document.tenant_id == p.tenant_id, Document.status == "active"
                        )
                    )
                )
                .scalars()
                .all()
            )
        rows = []
        for d in docs:
            acl = DocumentACL(
                tenant_id=d.tenant_id,
                classification=Clearance(d.classification),
                department=d.department,
                allowed_roles=frozenset(d.allowed_roles or []),
                status=d.status,
            )
            if can_read(p, acl):
                rows.append(
                    {"id": d.id, "title": d.title, "tags": d.tags, "department": d.department}
                )
        return json.dumps(rows[:200], indent=2)

    return [
        Tool(
            name="search_knowledge_base",
            description="Hybrid semantic + keyword search over internal documents the caller is allowed to read. Returns the most relevant passages with document ids.",
            input_schema=_obj(
                {
                    "query": {"type": "string", "description": "Search query"},
                    "top_k": {"type": "integer", "description": "Number of passages (1-10)"},
                },
                ["query", "top_k"],
            ),
            handler=search_knowledge_base,
            permission=Permission.QUERY,
        ),
        Tool(
            name="describe_analytics_schema",
            description="List the tables and columns of the caller's analytics database.",
            input_schema=_obj({}, []),
            handler=describe_analytics_schema,
            permission=Permission.SQL_QUERY,
        ),
        Tool(
            name="run_analytics_sql",
            description="Run one read-only SQLite SELECT query against the analytics database. Results are limited in size.",
            input_schema=_obj(
                {"sql": {"type": "string", "description": "A single SELECT statement"}}, ["sql"]
            ),
            handler=run_analytics_sql,
            permission=Permission.SQL_QUERY,
        ),
        Tool(
            name="list_documents",
            description="List active documents in the knowledge base that the caller can access.",
            input_schema=_obj({}, []),
            handler=list_documents,
            permission=Permission.DOCUMENTS_READ,
        ),
    ]


def register_builtin_tools(svc: Services, registry: ToolRegistry) -> None:
    for tool in make_builtin_tools(svc):
        registry.register(tool)
