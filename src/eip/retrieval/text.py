"""Shared text utilities: tokenisation for BM25 and sentence splitting for chunking."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n{2,}")

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
        "do",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "about",
        "than",
        "so",
        "not",
        "no",
    ]
)


def _stem(tok: str) -> str:
    for suffix in ("ingly", "edly", "ation", "ions", "ing", "ies", "ied", "ed", "es", "ly", "s"):
        if tok.endswith(suffix) and len(tok) - len(suffix) >= 3:
            if suffix in ("ies", "ied"):
                return tok[: -len(suffix)] + "y"
            return tok[: -len(suffix)]
    return tok


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    toks = _TOKEN.findall(text.lower())
    if remove_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return [_stem(t) for t in toks]


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENTENCE.split(text)]
    return [p for p in parts if p]


def word_count(text: str) -> int:
    return len(text.split())
