"""Supervisor-based multi-agent orchestration (LangGraph).

    START
      │
    input_guard ──(blocked)──────────────────────────────► END
      │
    supervisor (plan + permission filter)
      │  conditional fan-out via Send (parallel)
      ├──► retrieval_agent ─┐
      ├──► sql_agent ───────┼──► action_gate ──(HITL interrupt for sensitive actions)
      └──► research_agent ──┘         │
                                  synthesize ◄──────────┐
                                      │                 │ (retry with reviewer feedback,
                                   verify ──────────────┘  escalated model tier)
                                      │
                         (still failing) answer_review ──(HITL interrupt)
                                      │
                                   finalize ──► END

State is checkpointed per request (``thread_id``) so human-in-the-loop interrupts can be
resumed later, from a different HTTP request, via ``Command(resume=...)``.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send, interrupt

from eip.agents.deps import Services
from eip.agents.planner import make_plan
from eip.agents.research_agent import run_research_agent
from eip.agents.retrieval_agent import run_retrieval_agent
from eip.agents.sql_agent import execute_validated, format_schema, run_sql_agent
from eip.agents.sql_guard import AnalyticsDB, validate_sql
from eip.agents.state import AgentOutput, Evidence, GraphState
from eip.agents.synthesis import synthesize, verify
from eip.guardrails.output import apply_output_guardrails
from eip.llm.router import route_synthesis
from eip.observability.tracing import span
from eip.security import injection
from eip.security.principal import Principal
from eip.security.rbac import Permission, has_permission

MAX_QUERY_CHARS = 4000


def _principal(state: GraphState) -> Principal:
    return Principal.model_validate(state["principal"])


def _evidence(state: GraphState) -> list[Evidence]:
    out: list[Evidence] = []
    for o in state.get("agent_outputs", []):
        if not o.get("pending_action"):
            out.extend(o.get("evidence", []))
    return out


def build_graph(svc: Services, checkpointer: Any | None = None):
    settings = svc.settings

    # ------------------------------------------------------------------ nodes
    async def input_guard(state: GraphState) -> dict:
        query = state["query"]
        if len(query) > MAX_QUERY_CHARS:
            return {"blocked": {"reason": "query_too_long", "limit": MAX_QUERY_CHARS}}
        scan = injection.scan(query)
        if scan.blocked and settings.block_prompt_injection:
            return {
                "blocked": {"reason": "prompt_injection", "rules": scan.rules, "score": scan.score}
            }
        return {"blocked": None, "attempts": 0, "feedback": None, "agent_outputs": []}

    async def supervisor(state: GraphState) -> dict:
        p = _principal(state)
        db = AnalyticsDB(settings.analytics_db_dir, p.tenant_id)
        schema = await db.schema() if has_permission(p, Permission.SQL_QUERY) else {}
        research_tools = svc.tools.for_principal(p)
        available = {
            "retrieval": has_permission(p, Permission.QUERY),
            "sql": bool(schema) and has_permission(p, Permission.SQL_QUERY),
            "research": has_permission(p, Permission.RESEARCH_WEB)
            and (settings.research_web_search_enabled or bool(research_tools)),
        }
        with span("supervisor.plan", tenant=p.tenant_id):
            plan = await make_plan(svc.llm, state["query"], available, format_schema(schema))
        return {"plan": plan.model_dump()}

    def dispatch(state: GraphState) -> list[Send] | str:
        if state.get("blocked"):
            return "finalize"
        plan = state["plan"]
        sends = []
        if plan["use_retrieval"]:
            sends.append(Send("retrieval_agent", state))
        if plan["use_sql"]:
            sends.append(Send("sql_agent", state))
        if plan["use_research"]:
            sends.append(Send("research_agent", state))
        return sends

    async def retrieval_agent(state: GraphState) -> dict:
        out = await run_retrieval_agent(
            svc.retriever, _principal(state), state["plan"]["retrieval_query"], state.get("filters")
        )
        return {"agent_outputs": [out]}

    async def sql_agent(state: GraphState) -> dict:
        out = await run_sql_agent(
            svc.llm, settings, _principal(state), state["plan"]["sql_question"]
        )
        return {"agent_outputs": [out]}

    async def research_agent(state: GraphState) -> dict:
        out = await run_research_agent(
            svc.llm, settings, svc.tools, _principal(state), state["plan"]["research_question"]
        )
        return {"agent_outputs": [out]}

    async def action_gate(state: GraphState) -> dict:
        """Human-in-the-loop approval for sensitive actions proposed by agents."""
        pending = [o for o in state.get("agent_outputs", []) if o.get("pending_action")]
        if not pending:
            return {}
        p = _principal(state)
        decision = interrupt(
            {
                "type": "action_approval",
                "reason": "Sensitive data access requires approval",
                "requested_by": p.user_id,
                "query": state["query"],
                "actions": [o["pending_action"] for o in pending],
            }
        )
        # --- resumed: ``decision`` = {"approved": bool, "reviewer": str, "comment": str}
        new_outputs: list[AgentOutput] = []
        for o in pending:
            action = o["pending_action"]
            if decision.get("approved") and action["kind"] == "sql":
                db = AnalyticsDB(settings.analytics_db_dir, p.tenant_id)
                validated = validate_sql(
                    action["sql"],
                    known_tables=set(await db.schema()),
                    sensitive_tables=set(settings.hitl_sensitive_tables),
                    row_limit=settings.sql_row_limit,
                )
                new_outputs.append(await execute_validated(db, validated, action["explanation"]))
            else:
                new_outputs.append(
                    AgentOutput(
                        agent=o["agent"],
                        summary="",
                        evidence=[],
                        data={},
                        error=f"Action rejected by reviewer: {decision.get('comment') or 'no comment'}",
                        pending_action=None,
                    )
                )
        return {
            "agent_outputs": new_outputs,
            "action_decisions": [{**decision, "actions": [o["pending_action"] for o in pending]}],
        }

    async def synthesize_node(state: GraphState) -> dict:
        evidence = _evidence(state)
        outputs = state.get("agent_outputs", [])
        notes = [
            o.get("summary") or o.get("error") or "" for o in outputs if not o.get("pending_action")
        ]
        attempts = state.get("attempts", 0)
        route = route_synthesis(
            state["query"],
            n_sources=len(evidence),
            n_agents=len({o["agent"] for o in outputs}),
            retry=attempts > 0,
        )
        with span("synthesize", tier=route.tier, attempt=attempts):
            draft = await synthesize(
                svc.llm, state["query"], evidence, notes, route, state.get("feedback")
            )
        return {
            "draft": {**draft.model_dump(), "route": route.__dict__},
            "attempts": attempts + 1,
        }

    async def verify_node(state: GraphState) -> dict:
        with span("verify"):
            result = await verify(
                svc.llm, state["draft"], _evidence(state), settings.hitl_faithfulness_threshold
            )
        return {"verification": result, "feedback": result["feedback"]}

    def after_verify(state: GraphState) -> str:
        if state["verification"]["passed"]:
            return "finalize"
        if state.get("attempts", 0) < settings.max_synthesis_attempts:
            return "synthesize"
        return "answer_review"

    async def answer_review(state: GraphState) -> dict:
        """Human-in-the-loop release decision for answers that failed verification."""
        decision = interrupt(
            {
                "type": "answer_review",
                "reason": "Answer failed automated verification",
                "requested_by": _principal(state).user_id,
                "query": state["query"],
                "draft": state["draft"],
                "verification": state["verification"],
            }
        )
        return {"answer_review": decision}

    async def finalize(state: GraphState) -> dict:
        p = _principal(state)
        if state.get("blocked"):
            return {
                "final": {
                    "status": "blocked",
                    "answer": "This request was blocked by the platform's security policy.",
                    "blocked": state["blocked"],
                    "citations": [],
                    "sources": [],
                }
            }
        draft, verification = state["draft"], state["verification"]
        review = state.get("answer_review")
        status = "answered" if verification["passed"] else "answered_unverified"
        answer = draft["answer"]
        if review is not None:
            if review.get("approved"):
                status = "answered_human_approved"
                answer = review.get("edited_answer") or answer
            else:
                status = "withheld"
                answer = "A reviewer withheld this answer because it could not be verified against the sources."

        answer, guard_report = apply_output_guardrails(p, answer)
        evidence = {e["source_id"]: e for e in _evidence(state)}
        cited = {c["source_id"] for c in draft.get("citations", [])}
        sources = [
            {
                "source_id": sid,
                "kind": e["kind"],
                "title": e["title"],
                **{
                    k: v
                    for k, v in e["ref"].items()
                    if k in ("document_id", "chunk_id", "source", "url", "sql", "excerpt")
                },
            }
            for sid, e in evidence.items()
            if sid in cited
        ]
        return {
            "final": {
                "status": status,
                "answer": answer,
                "citations": draft.get("citations", []) if status != "withheld" else [],
                "sources": sources if status != "withheld" else [],
                "insufficient_evidence": draft.get("insufficient_evidence", False),
                "verification": verification,
                "plan": state.get("plan"),
                "route": draft.get("route"),
                "agents": [
                    {
                        "agent": o["agent"],
                        "summary": o.get("summary"),
                        "error": o.get("error"),
                        "data": o.get("data"),
                    }
                    for o in state.get("agent_outputs", [])
                ],
                "action_decisions": state.get("action_decisions", []),
                "output_guardrails": guard_report,
            }
        }

    # ------------------------------------------------------------------ graph
    g = StateGraph(GraphState)
    g.add_node("input_guard", input_guard)
    g.add_node("supervisor", supervisor)
    g.add_node("retrieval_agent", retrieval_agent)
    g.add_node("sql_agent", sql_agent)
    g.add_node("research_agent", research_agent)
    g.add_node("action_gate", action_gate)
    g.add_node("synthesize", synthesize_node)
    g.add_node("verify", verify_node)
    g.add_node("answer_review", answer_review)
    g.add_node("finalize", finalize)

    g.add_edge(START, "input_guard")
    g.add_conditional_edges(
        "input_guard",
        lambda s: "finalize" if s.get("blocked") else "supervisor",
        ["finalize", "supervisor"],
    )
    g.add_conditional_edges(
        "supervisor", dispatch, ["retrieval_agent", "sql_agent", "research_agent", "finalize"]
    )
    for agent in ("retrieval_agent", "sql_agent", "research_agent"):
        g.add_edge(agent, "action_gate")
    g.add_edge("action_gate", "synthesize")
    g.add_edge("synthesize", "verify")
    g.add_conditional_edges("verify", after_verify, ["finalize", "synthesize", "answer_review"])
    g.add_edge("answer_review", "finalize")
    g.add_edge("finalize", END)

    return g.compile(checkpointer=checkpointer or InMemorySaver())
