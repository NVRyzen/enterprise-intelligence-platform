"""Supervisor planning: decide which specialist agents a question needs."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from eip.llm.client import LLM
from eip.observability.tracing import log

PLANNER_SYSTEM = """You are the supervisor of an enterprise knowledge assistant. Route the \
user's question to the specialist agents that are needed — and only those.

Agents:
- retrieval: searches the company's internal documents (policies, handbooks, runbooks, \
reports, contracts, product docs). Use for "what does our X say / how do we / what is our \
policy" questions. Default choice when unsure.
- sql: queries the company's analytics database (structured business metrics). Use for \
numbers, totals, trends, rankings, comparisons over business data.
- research: uses external tools and (when enabled) web search. Use only when the question \
needs information that is clearly outside internal documents and databases (e.g. public \
market news, external standards).

Several agents may run in parallel. For each selected agent write a focused sub-question."""


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    use_retrieval: bool
    use_sql: bool
    use_research: bool
    retrieval_query: str
    sql_question: str
    research_question: str
    reasoning: str


def heuristic_plan(query: str) -> Plan:
    q = query.lower()
    numeric = any(
        w in q
        for w in (
            "how many",
            "total",
            "revenue",
            "sum of",
            "average",
            "top ",
            "trend",
            "per quarter",
            "by region",
        )
    )
    return Plan(
        use_retrieval=True,
        use_sql=numeric,
        use_research=False,
        retrieval_query=query,
        sql_question=query if numeric else "",
        research_question="",
        reasoning="heuristic fallback",
    )


async def make_plan(llm: LLM, query: str, available: dict[str, bool], schema_hint: str) -> Plan:
    avail = ", ".join(k for k, v in available.items() if v) or "retrieval"
    prompt = (
        f"Agents available to this user: {avail}\n"
        f"Analytics tables: {schema_hint or '(none)'}\n\n"
        f"Question: {query}"
    )
    try:
        plan = await llm.structured(
            tier="fast",
            system=PLANNER_SYSTEM,
            prompt=prompt,
            schema=Plan,
            purpose="plan",
            effort="low",
            max_tokens=1500,
        )
    except Exception as exc:
        log.warning("planner_failed", error=str(exc))
        plan = heuristic_plan(query)

    plan.use_sql = plan.use_sql and available.get("sql", False)
    plan.use_research = plan.use_research and available.get("research", False)
    if not (plan.use_retrieval or plan.use_sql or plan.use_research):
        plan.use_retrieval = True
    if plan.use_retrieval and not plan.retrieval_query.strip():
        plan.retrieval_query = query
    if plan.use_sql and not plan.sql_question.strip():
        plan.sql_question = query
    if plan.use_research and not plan.research_question.strip():
        plan.research_question = query
    return plan
