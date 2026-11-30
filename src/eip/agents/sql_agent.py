"""SQL agent: natural language -> validated, read-only SQL over the tenant's analytics DB."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from eip.agents.sql_guard import AnalyticsDB, UnsafeSQLError, ValidatedSQL, validate_sql
from eip.agents.state import AgentOutput, Evidence
from eip.config import Settings
from eip.llm.client import LLM
from eip.security.principal import Principal
from eip.security.rbac import Permission, has_permission

SQL_SYSTEM = """You translate business questions into a single read-only SQLite SELECT query.

Rules:
- Use only the tables and columns in the provided schema.
- One statement, SELECT only (CTEs allowed). Never modify data.
- Prefer explicit column names, readable aliases, and ORDER BY for rankings.
- Aggregate in SQL rather than returning raw rows when the question asks for totals.
- If the question cannot be answered from the schema, set answerable=false and sql to ""."""


class SQLDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answerable: bool
    sql: str
    explanation: str


def format_schema(
    schema: dict[str, list[str]], samples: dict[str, dict[str, list[str]]] | None = None
) -> str:
    lines = []
    for table, cols in schema.items():
        lines.append(f"{table}({', '.join(cols)})")
        for col, values in (samples or {}).get(table, {}).items():
            lines.append(f"  -- {table}.{col} values: {', '.join(repr(v) for v in values)}")
    return "\n".join(lines)


async def _draft(llm: LLM, question: str, schema_text: str, error: str | None) -> SQLDraft:
    prompt = f"Schema:\n{schema_text}\n\nQuestion: {question}"
    if error:
        prompt += f"\n\nYour previous query was rejected: {error}\nFix it."
    return await llm.structured(
        tier="balanced",
        system=SQL_SYSTEM,
        prompt=prompt,
        schema=SQLDraft,
        purpose="sql_generation",
        effort="medium",
        max_tokens=3000,
    )


def sql_evidence(
    validated_sql: str, explanation: str, markdown_table: str, n_rows: int
) -> Evidence:
    return Evidence(
        source_id="Q1",
        kind="sql",
        title="Analytics database query",
        text=f"Query: {validated_sql}\nResult ({n_rows} rows):\n{markdown_table}",
        ref={"sql": validated_sql, "explanation": explanation, "rows": n_rows},
    )


async def execute_validated(
    db: AnalyticsDB, validated: ValidatedSQL, explanation: str
) -> AgentOutput:
    result = await db.execute(validated)
    return AgentOutput(
        agent="sql",
        summary=f"Query returned {len(result.rows)} rows.",
        evidence=[sql_evidence(validated.sql, explanation, result.to_markdown(), len(result.rows))],
        data={
            "sql": validated.sql,
            "columns": result.columns,
            "row_count": len(result.rows),
            # e.g. SUM() over zero matching rows yields a single all-NULL row
            "empty": all(v is None for row in result.rows for v in row),
        },
        error=None,
        pending_action=None,
    )


async def run_sql_agent(
    llm: LLM, settings: Settings, principal: Principal, question: str
) -> AgentOutput:
    db = AnalyticsDB(settings.analytics_db_dir, principal.tenant_id)
    schema = await db.schema()
    if not schema:
        return AgentOutput(
            agent="sql", summary="", evidence=[], data={}, error="No analytics database for tenant"
        )

    sensitive = set(settings.hitl_sensitive_tables)
    # Sample values are never taken from sensitive tables.
    schema_text = format_schema(schema, await db.sample_values(skip=sensitive))
    error: str | None = None
    for attempt in range(2):
        draft = await _draft(llm, question, schema_text, error)
        if not draft.answerable or not draft.sql.strip():
            return AgentOutput(
                agent="sql",
                summary="Question not answerable from analytics data.",
                evidence=[],
                data={"explanation": draft.explanation},
                error=None,
                pending_action=None,
            )
        try:
            validated = validate_sql(
                draft.sql,
                known_tables=set(schema),
                sensitive_tables=sensitive,
                row_limit=settings.sql_row_limit,
            )
        except UnsafeSQLError as exc:
            error = str(exc)
            continue

        if validated.sensitive_tables:
            if not has_permission(principal, Permission.SQL_SENSITIVE):
                return AgentOutput(
                    agent="sql",
                    summary="",
                    evidence=[],
                    data={"sql": validated.sql},
                    error=f"Access to sensitive tables {sorted(validated.sensitive_tables)} denied",
                    pending_action=None,
                )
            # Permitted, but sensitive: pause for human approval before executing.
            return AgentOutput(
                agent="sql",
                summary="Sensitive query awaiting approval.",
                evidence=[],
                data={"sql": validated.sql},
                error=None,
                pending_action={
                    "kind": "sql",
                    "sql": validated.sql,
                    "tables": sorted(validated.tables),
                    "sensitive_tables": sorted(validated.sensitive_tables),
                    "explanation": draft.explanation,
                },
            )
        output = await execute_validated(db, validated, draft.explanation)
        if output["data"]["empty"] and attempt == 0:
            # Usually a filter value that doesn't match the data's format: retry once.
            error = (
                f"The query `{validated.sql}` returned no data. Check WHERE values against the "
                "listed column values (exact format and case) and try again."
            )
            continue
        return output

    return AgentOutput(
        agent="sql", summary="", evidence=[], data={}, error=f"Could not produce safe SQL: {error}"
    )
