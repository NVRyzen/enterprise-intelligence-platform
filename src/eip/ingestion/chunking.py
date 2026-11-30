"""Structure-aware semantic chunking.

1. Split the document into sections on markdown headings (section titles are kept as
   metadata and prepended for contextual embeddings).
2. Within a section, embed each sentence and compute the cosine distance between
   neighbours. Topic shifts show up as distance spikes; we break where the distance
   exceeds the section's ``breakpoint_percentile``.
3. Enforce word budgets: never exceed ``max_words``, avoid breaking below ``min_words``,
   and merge a tiny trailing chunk into its predecessor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from eip.retrieval.embeddings import Embedder
from eip.retrieval.text import split_sentences, word_count

_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.M)


@dataclass
class TextChunk:
    text: str
    section: str | None
    ordinal: int


def split_sections(text: str) -> list[tuple[str | None, str]]:
    sections: list[tuple[str | None, str]] = []
    matches = list(_HEADING.finditer(text))
    if not matches:
        return [(None, text)]
    if matches[0].start() > 0 and text[: matches[0].start()].strip():
        sections.append((None, text[: matches[0].start()]))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : end].strip()
        if body:
            sections.append((m.group(2).strip(), body))
    return sections


def _hard_split(sentence: str, max_words: int) -> list[str]:
    words = sentence.split()
    return [" ".join(words[i : i + max_words]) for i in range(0, len(words), max_words)]


class SemanticChunker:
    def __init__(
        self,
        embedder: Embedder,
        *,
        max_words: int = 220,
        min_words: int = 40,
        breakpoint_percentile: float = 90.0,
    ) -> None:
        self.embedder = embedder
        self.max_words = max_words
        self.min_words = min_words
        self.breakpoint_percentile = breakpoint_percentile

    async def chunk(self, text: str) -> list[TextChunk]:
        out: list[TextChunk] = []
        for section, body in split_sections(text):
            for piece in await self._chunk_section(body):
                out.append(TextChunk(text=piece, section=section, ordinal=len(out)))
        return out

    async def _chunk_section(self, body: str) -> list[str]:
        sentences: list[str] = []
        for s in split_sentences(body):
            sentences.extend(
                _hard_split(s, self.max_words) if word_count(s) > self.max_words else [s]
            )
        if not sentences:
            return []
        if word_count(body) <= self.max_words:
            return [" ".join(sentences)]

        vecs = await self.embedder.embed_passages(sentences)
        distances = (
            1.0 - np.sum(vecs[:-1] * vecs[1:], axis=1) if len(sentences) > 1 else np.array([])
        )
        threshold = (
            float(np.percentile(distances, self.breakpoint_percentile)) if distances.size else 1.0
        )

        chunks: list[list[str]] = [[sentences[0]]]
        words = word_count(sentences[0])
        for i, sent in enumerate(sentences[1:], start=0):
            w = word_count(sent)
            topic_shift = distances[i] > threshold and words >= self.min_words
            if topic_shift or words + w > self.max_words:
                chunks.append([sent])
                words = w
            else:
                chunks[-1].append(sent)
                words += w

        merged = [" ".join(c) for c in chunks]
        if len(merged) > 1 and word_count(merged[-1]) < self.min_words // 2:
            merged[-2] = f"{merged[-2]} {merged.pop()}"
        return merged


def contextualize(title: str, section: str | None, text: str) -> str:
    """Text actually embedded / BM25-indexed: carries document and section context."""
    header = f"{title} — {section}" if section else title
    return f"{header}\n{text}"
