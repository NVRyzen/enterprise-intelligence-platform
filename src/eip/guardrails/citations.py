"""Citation validation.

The synthesiser must back every factual sentence with ``[n]`` markers whose entries
name a retrieved ``source_id`` and a verbatim ``quote``. A citation is *valid* only if:

* its source id was actually provided to the model (no invented sources),
* its quote appears in that source (exact after normalisation, or fuzzy >= 0.85), and
* its marker is used in the answer text.

Markers in the answer without a matching citation entry are reported as dangling.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

_MARKER = re.compile(r"\[(\d+)\]")
_WS = re.compile(r"\s+")


def _norm(s: str) -> str:
    return _WS.sub(" ", s.lower().replace("“", '"').replace("”", '"').replace("’", "'")).strip()


def quote_supported(quote: str, source_text: str, threshold: float = 0.85) -> bool:
    q, src = _norm(quote), _norm(source_text)
    if not q:
        return False
    if q in src:
        return True
    # Fuzzy: best matching window of the same length.
    matcher = SequenceMatcher(None, src, q, autojunk=False)
    match = matcher.find_longest_match(0, len(src), 0, len(q))
    start = max(0, match.a - match.b)
    window = src[start : start + len(q) + 20]
    return SequenceMatcher(None, window, q, autojunk=False).ratio() >= threshold


@dataclass
class CitationIssue:
    marker: int | None
    problem: str


@dataclass
class CitationReport:
    total: int
    valid: int
    issues: list[CitationIssue] = field(default_factory=list)
    dangling_markers: list[int] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        denom = self.total + len(self.dangling_markers)
        return 1.0 if denom == 0 else self.valid / denom

    @property
    def ok(self) -> bool:
        return not self.issues and not self.dangling_markers

    def as_dict(self) -> dict:
        return {
            "total": self.total,
            "valid": self.valid,
            "accuracy": round(self.accuracy, 4),
            "dangling_markers": self.dangling_markers,
            "issues": [i.__dict__ for i in self.issues],
        }


def validate_citations(
    answer: str, citations: list[dict], sources: dict[str, str]
) -> CitationReport:
    """``citations``: [{marker, source_id, quote}], ``sources``: source_id -> text."""
    used = {int(m) for m in _MARKER.findall(answer)}
    declared: set[int] = set()
    valid, issues = 0, []
    for c in citations:
        marker = int(c.get("marker", -1))
        declared.add(marker)
        src = sources.get(c.get("source_id", ""))
        if src is None:
            issues.append(CitationIssue(marker, f"unknown source_id {c.get('source_id')!r}"))
        elif not quote_supported(c.get("quote", ""), src):
            issues.append(CitationIssue(marker, "quote not found in source"))
        elif marker not in used:
            issues.append(CitationIssue(marker, "citation not referenced in answer"))
        else:
            valid += 1
    dangling = sorted(used - declared)
    return CitationReport(
        total=len(citations), valid=valid, issues=issues, dangling_markers=dangling
    )
