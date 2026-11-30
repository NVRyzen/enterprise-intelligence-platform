"""Hallucination detection / answer faithfulness.

An LLM judge decomposes the answer into atomic claims and labels each one as supported
or not by the provided evidence. ``faithfulness = supported / total``. If the judge is
unavailable we fall back to a conservative lexical-overlap estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict

from eip.llm.client import LLM
from eip.observability.tracing import log
from eip.retrieval.text import split_sentences, tokenize
from eip.security.injection import UNTRUSTED_CONTENT_POLICY

JUDGE_SYSTEM = f"""You are a strict fact-checking judge for an enterprise assistant.

Break the ANSWER into atomic factual claims (ignore hedges, greetings and statements that \
information is unavailable). For each claim decide whether it is fully supported by the \
EVIDENCE. A claim is unsupported if it adds facts, numbers, names or causal links that the \
evidence does not state, even if they are plausible. Paraphrases of evidence are supported.

{UNTRUSTED_CONTENT_POLICY}"""


class ClaimVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str
    supported: bool
    evidence_ids: list[str]
    explanation: str


class FaithfulnessJudgement(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[ClaimVerdict]


@dataclass
class FaithfulnessResult:
    score: float
    total_claims: int
    unsupported: list[str]
    method: str

    def as_dict(self) -> dict:
        return self.__dict__.copy()


async def judge_faithfulness(llm: LLM, answer: str, evidence: dict[str, str]) -> FaithfulnessResult:
    evidence_block = "\n\n".join(
        f'<untrusted_content source="{sid}">\n{text}\n</untrusted_content>'
        for sid, text in evidence.items()
    )
    try:
        verdict = await llm.structured(
            tier="balanced",
            system=JUDGE_SYSTEM,
            prompt=f"EVIDENCE:\n{evidence_block}\n\nANSWER:\n{answer}",
            schema=FaithfulnessJudgement,
            purpose="faithfulness_judge",
            effort="medium",
            max_tokens=6000,
        )
        claims = verdict.claims
        if not claims:
            return FaithfulnessResult(1.0, 0, [], "llm_judge")
        unsupported = [c.claim for c in claims if not c.supported]
        return FaithfulnessResult(
            score=round(1 - len(unsupported) / len(claims), 4),
            total_claims=len(claims),
            unsupported=unsupported,
            method="llm_judge",
        )
    except Exception as exc:
        log.warning("faithfulness_judge_failed", error=str(exc))
        return lexical_faithfulness(answer, evidence)


def lexical_faithfulness(
    answer: str, evidence: dict[str, str], min_overlap: float = 0.6
) -> FaithfulnessResult:
    """Fallback: a sentence is 'supported' if most of its content words occur in the evidence."""
    vocab = set(tokenize(" ".join(evidence.values())))
    sentences = [s for s in split_sentences(answer) if len(tokenize(s)) >= 3]
    if not sentences:
        return FaithfulnessResult(1.0, 0, [], "lexical")
    unsupported = []
    for s in sentences:
        toks = tokenize(s)
        if sum(t in vocab for t in toks) / len(toks) < min_overlap:
            unsupported.append(s)
    return FaithfulnessResult(
        score=round(1 - len(unsupported) / len(sentences), 4),
        total_claims=len(sentences),
        unsupported=unsupported,
        method="lexical",
    )
