"""Research agent: a provider-neutral tool-calling loop over the caller's permitted tools.

Tools are chosen dynamically per request from the permission-aware registry (built-in
tools plus any discovered external MCP tools) and, when enabled and supported by the
provider, server-side web search. Every tool call is re-authorised by the registry, and
tool results are injection-screened and wrapped as untrusted content.
"""

from __future__ import annotations

from typing import Any

from eip.agents.state import AgentOutput, Evidence
from eip.config import Settings
from eip.llm.client import LLM, ToolSpec
from eip.mcp_integration.registry import ToolRegistry
from eip.observability.tracing import log
from eip.security.injection import UNTRUSTED_CONTENT_POLICY
from eip.security.principal import Principal

MAX_TURNS = 6

RESEARCH_SYSTEM = f"""You are the research agent of an enterprise assistant. Use the available \
tools to gather the facts needed to answer the research question, then write a concise \
research brief: the key findings, each tied to the tool or source it came from. Do not \
speculate beyond what the tools returned. If the tools return nothing useful, say so.

{UNTRUSTED_CONTENT_POLICY}"""


async def run_research_agent(
    llm: LLM, settings: Settings, registry: ToolRegistry, principal: Principal, question: str
) -> AgentOutput:
    specs = [
        ToolSpec(
            name=t.name,
            description=t.description,
            input_schema=t.input_schema,
            strict=t.source == "builtin",  # our own schemas are strict-compatible
        )
        for t in registry.for_principal(principal)
    ]
    if not specs and not settings.research_web_search_enabled:
        return AgentOutput(
            agent="research", summary="", evidence=[], data={}, error="No research tools available"
        )

    tool_evidence: list[Evidence] = []
    calls: list[dict[str, Any]] = []

    async def execute(name: str, args: dict[str, Any]) -> tuple[str, bool]:
        try:
            output, record = await registry.call(principal, name, args)
        except Exception as exc:
            calls.append({"name": name, "arguments": args, "ok": False, "error": str(exc)})
            return f"Error: {exc}", True
        calls.append(record.__dict__)
        tool_evidence.append(
            Evidence(
                source_id=f"R{len(tool_evidence) + 1}",
                kind="tool",
                title=f"Tool {name}",
                text=output,
                ref={"tool": name, "arguments": args},
            )
        )
        return output, False

    try:
        result = await llm.tool_loop(
            tier="balanced",
            system=RESEARCH_SYSTEM,
            prompt=f"Research question: {question}",
            tools=specs,
            execute=execute,
            purpose="research",
            effort="medium",
            max_turns=MAX_TURNS,
            web_search=settings.research_web_search_enabled,
        )
    except Exception as exc:
        log.warning("research_agent_failed", error=str(exc))
        return AgentOutput(
            agent="research",
            summary="",
            evidence=tool_evidence,
            data={"tool_calls": calls},
            error=str(exc),
        )

    evidence = list(tool_evidence)
    for w in result.web_sources:
        evidence.append(
            Evidence(
                source_id=f"R{len(evidence) + 1}",
                kind="research",
                title=("Web: " if w.get("excerpt") == "model_summary" else "") + w["title"],
                text=w["cited_text"],
                ref={"url": w["url"], "excerpt": w.get("excerpt", "source_quote")},
            )
        )
    return AgentOutput(
        agent="research",
        summary=result.final_text.strip(),
        evidence=evidence,
        data={"tool_calls": calls, "web_sources": len(result.web_sources), "turns": result.turns},
        error=None,
        pending_action=None,
    )
