"""Okapi BM25 sparse retrieval with incremental add and lazy rebuild on removal."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from eip.retrieval.text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self._tfs: list[Counter[str]] = []
        self._lens: list[int] = []
        self._df: Counter[str] = Counter()

    def __len__(self) -> int:
        return len(self._tfs)

    def add(self, text: str) -> None:
        toks = tokenize(text)
        tf = Counter(toks)
        self._tfs.append(tf)
        self._lens.append(len(toks))
        self._df.update(tf.keys())

    def rebuild(self, texts: list[str]) -> None:
        self._tfs, self._lens, self._df = [], [], Counter()
        for t in texts:
            self.add(t)

    def scores(self, query: str, mask: np.ndarray | None = None) -> np.ndarray:
        n = len(self._tfs)
        out = np.zeros(n, dtype=np.float32)
        if n == 0:
            return out
        q_terms = set(tokenize(query))
        if not q_terms:
            return out
        avgdl = (sum(self._lens) / n) or 1.0
        idf = {
            t: math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
            for t in q_terms
            if self._df[t]
        }
        if not idf:
            return out
        for i, tf in enumerate(self._tfs):
            if mask is not None and not mask[i]:
                continue
            dl = self._lens[i]
            s = 0.0
            for t, w in idf.items():
                f = tf.get(t)
                if f:
                    s += w * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / avgdl))
            out[i] = s
        return out
