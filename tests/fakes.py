"""Deterministic stand-in for Claude so the full platform can be tested offline."""

from __future__ import annotations

import re
from typing import Any

from eip.agents.planner import Plan, heuristic_plan
from eip.agents.sql_agent import SQLDraft
from eip.agents.synthesis import Citation, Draft
from eip.guardrails.hallucination import ClaimVerdict, FaithfulnessJudgement
from eip.observability.costs import current_ledger
from eip.retrieval.rewrite import QueryRewrite

_EVIDENCE = re.compile(
    r"\[source_id=(\w+)\][^\n]*\n<untrusted_content[^>]*>\n(.*?)\n</untrusted_content>", re.S
)


class FakeLLM:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.sql = "SELECT region, SUM(revenue_usd) AS revenue FROM sales GROUP BY region ORDER BY revenue DESC"
        self.plan: Plan | None = None
        self.faithful = True
        self.hallucinate = False
        self.tool_calls: list[tuple[str, dict]] = []

    def _record(self, purpose: str, model: str = "claude-sonnet-5-5") -> None:
        self.calls.append(purpose)
        current_ledger().record(purpose=purpose, model=model, input_tokens=1000, output_tokens=200)

    async def structured(
        self, *, tier, system, prompt, schema, purpose, effort=None, max_tokens=8000
    ):
        self._record(purpose)
        if schema is QueryRewrite:
            q = prompt.removeprefix("Question: ")
            return QueryRewrite(rewritten=q, sub_queries=[], keywords=[])
        if schema is Plan:
            return self.plan or heuristic_plan(prompt.split("Question: ", 1)[-1])
        if schema is SQLDraft:
            return SQLDraft(answerable=True, sql=self.sql, explanation="fake")
        if schema is Draft:
            ev = _EVIDENCE.findall(prompt)
            if not ev:
                return Draft(
                    answer="Not enough information.", citations=[], insufficient_evidence=True
                )
            sid, text = ev[0]
            lines = [ln for ln in text.splitlines() if ln.strip()]
            body = lines[1] if len(lines) > 1 else lines[0]
            quote = " ".join(body.split()[:12])
            answer = f"{quote} [1]"
            if self.hallucinate:
                answer += " The moon is made of cheese [2]."
                return Draft(
                    answer=answer,
                    citations=[
                        Citation(marker=1, source_id=sid, quote=quote),
                        Citation(marker=2, source_id=sid, quote="the moon is made of cheese"),
                    ],
                    insufficient_evidence=False,
                )
            return Draft(
                answer=answer,
                citations=[Citation(marker=1, source_id=sid, quote=quote)],
                insufficient_evidence=False,
            )
        if schema is FaithfulnessJudgement:
            answer = prompt.split("ANSWER:\n", 1)[-1]
            return FaithfulnessJudgement(
                claims=[
                    ClaimVerdict(
                        claim=answer[:80],
                        supported=self.faithful and not self.hallucinate,
                        evidence_ids=[],
                        explanation="fake",
                    )
                ]
            )
        raise AssertionError(f"unexpected schema {schema}")

    async def text(self, **kwargs: Any) -> str:
        self._record(kwargs["purpose"])
        return "ok"

    async def tool_loop(self, *, tier, system, prompt, tools, execute, purpose, **kwargs):
        from eip.llm.client import ToolLoopResult

        self._record(purpose)
        if self.tool_calls:
            for name, args in self.tool_calls:
                await execute(name, args)
        return ToolLoopResult(final_text="No external findings.", turns=1)
