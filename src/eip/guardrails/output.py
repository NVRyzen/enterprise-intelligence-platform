"""Output guardrails applied to every final answer before it leaves the platform."""

from __future__ import annotations

import re

from eip.security import pii
from eip.security.principal import Principal
from eip.security.rbac import Permission, has_permission

# Fragments that indicate the model echoed its own instructions.
_LEAK_MARKERS = re.compile(
    r"(untrusted_content|UNTRUSTED_CONTENT_POLICY|You are the synthesis agent)", re.I
)


def apply_output_guardrails(principal: Principal, answer: str) -> tuple[str, dict]:
    report: dict = {}
    if not has_permission(principal, Permission.PII_VIEW):
        matches = pii.detect(answer)
        if matches:
            answer = pii.redact(answer, matches)
            report["pii_redacted"] = pii.summarize(matches)
    if _LEAK_MARKERS.search(answer):
        answer = _LEAK_MARKERS.sub("[removed]", answer)
        report["instruction_leak_scrubbed"] = True
    return answer, report
