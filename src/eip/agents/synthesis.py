"""Answer synthesis (with mandatory citations) and the verification agent."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from eip.agents.state import Evidence
from eip.guardrails.citations import validate_citations
from eip.guardrails.hallucination import judge_faithfulness
from eip.llm.client import LLM
from eip.llm.router import RouteDecision
from eip.security.injection import UNTRUSTED_CONTENT_POLICY, wrap_untrusted

SYNTH_SYSTEM = f"""You are the synthesis agent of an enterprise knowledge assistant. Answer \
the user's question using ONLY the evidence provided.

Citations are mandatory:
- Put a marker like [1], [2] after every sentence that states a fact from the evidence.
- For every marker add a citation entry with that marker number, the evidence source_id \
(e.g. "D2", "Q1"), and a short quote copied verbatim from that evidence (5-30 words).
- Never cite a source_id that is not in the evidence. Never invent numbers.

If the evidence does not contain the answer, say what is missing, set \
insufficient_evidence=true and do not guess. Be concise and well-structured; use bullet \
points for lists and keep numbers exactly as they appear in the evidence.

{UNTRUSTED_CONTENT_POLICY}"""


class Citation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    marker: int
    source_id: str
    quote: str


class Draft(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answer: str
    citations: list[Citation]
    insufficient_evidence: bool


def render_evidence(evidence: list[Evidence]) -> str:
    blocks = []
    for e in evidence:
        blocks.append(
            f"[source_id={e['source_id']}] {e['title']}\n"
            + wrap_untrusted(e["text"], e["source_id"])
        )
    return "\n\n".join(blocks)


async def synthesize(
    llm: LLM,
    query: str,
    evidence: list[Evidence],
    agent_notes: list[str],
    route: RouteDecision,
    feedback: str | None,
) -> Draft:
    if not evidence:
        notes = "; ".join(n for n in agent_notes if n) or "no sources returned results"
        return Draft(
            answer=(
                "I couldn't find information you have access to that answers this question "
                f"({notes})."
            ),
            citations=[],
            insufficient_evidence=True,
        )
    prompt = f"EVIDENCE:\n{render_evidence(evidence)}\n\n"
    if agent_notes:
        prompt += (
            "AGENT NOTES (not citable):\n" + "\n".join(f"- {n}" for n in agent_notes if n) + "\n\n"
        )
    if feedback:
        prompt += f"A reviewer rejected your previous draft. Fix these problems:\n{feedback}\n\n"
    prompt += f"QUESTION: {query}"
    return await llm.structured(
        tier=route.tier,
        system=SYNTH_SYSTEM,
        prompt=prompt,
        schema=Draft,
        purpose="synthesis",
        effort=route.effort,
        max_tokens=12000,
    )


async def verify(
    llm: LLM, draft: dict, evidence: list[Evidence], faithfulness_threshold: float
) -> dict:
    sources = {e["source_id"]: e["text"] for e in evidence}
    if draft.get("insufficient_evidence") and not draft.get("citations"):
        return {
            "passed": True,
            "citations": validate_citations(draft["answer"], [], sources).as_dict(),
            "faithfulness": {
                "score": 1.0,
                "total_claims": 0,
                "unsupported": [],
                "method": "abstained",
            },
            "feedback": None,
        }
    report = validate_citations(draft["answer"], draft.get("citations", []), sources)
    cited_ids = {c["source_id"] for c in draft.get("citations", [])}
    judged_sources = {k: v for k, v in sources.items() if k in cited_ids} or sources
    faith = await judge_faithfulness(llm, draft["answer"], judged_sources)

    problems = [f"- citation [{i.marker}]: {i.problem}" for i in report.issues]
    problems += [f"- marker [{m}] has no citation entry" for m in report.dangling_markers]
    problems += [f"- unsupported claim: {c}" for c in faith.unsupported]
    passed = report.ok and faith.score >= faithfulness_threshold
    return {
        "passed": passed,
        "citations": report.as_dict(),
        "faithfulness": faith.as_dict(),
        "feedback": "\n".join(problems) if problems else None,
    }
