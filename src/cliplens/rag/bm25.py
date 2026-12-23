"""Okapi BM25 keyword scoring and reciprocal rank fusion."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

K1 = 1.5
B = 0.75


def tokenize(text: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", text.lower()).split()


class Bm25Index:
    def __init__(self, documents: dict[str, str]):
        self._postings: dict[str, dict[str, int]] = defaultdict(dict)
        self._lengths: dict[str, int] = {}
        for id, text in documents.items():
            tokens = tokenize(text)
            self._lengths[id] = len(tokens)
            for term, count in Counter(tokens).items():
                self._postings[term][id] = count
        self._average = sum(self._lengths.values()) / max(1, len(self._lengths))

    def search(self, query: str) -> list[tuple[str, float]]:
        """Matching documents, best first."""
        scores: dict[str, float] = defaultdict(float)
        total = len(self._lengths)
        for term in tokenize(query):
            postings = self._postings.get(term, {})
            idf = math.log((total - len(postings) + 0.5) / (len(postings) + 0.5) + 1)
            for id, count in postings.items():
                norm = K1 * (1 - B + B * self._lengths[id] / self._average)
                scores[id] += idf * count * (K1 + 1) / (count + norm)
        return sorted(scores.items(), key=lambda item: -item[1])


def reciprocal_rank_fusion(rankings: list[tuple[list[str], float]], k: int) -> list[tuple[str, float]]:
    """Fuse (ranked ids, weight) lists into one, best first."""
    scores: dict[str, float] = defaultdict(float)
    for ids, weight in rankings:
        for rank, id in enumerate(ids):
            scores[id] += weight / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])
