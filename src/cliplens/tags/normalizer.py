"""Map free-form model tags onto the taxonomy."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from ..llm import Embedder
from ..vector_store import FaissStore
from .taxonomy import TagTaxonomy


@dataclass
class NormalizedTags:
    people: list[str] = field(default_factory=list)
    canonical: list[str] = field(default_factory=list)
    off_vocabulary: list[str] = field(default_factory=list)

    def merged(self) -> list[str]:
        """People first, so truncation never drops a name in favor of a generic tag."""
        return self.people + self.canonical + self.off_vocabulary


def normalize_tags(tags: Iterable[str], people: Iterable[str], taxonomy: TagTaxonomy) -> NormalizedTags:
    names = {p.strip().lower() for p in people}
    result = NormalizedTags()
    seen: set[str] = set()
    for tag in (t.strip().lower() for t in tags):
        if tag in names:
            value, bucket = tag, result.people
        elif canonical := taxonomy.canonical(tag):
            value, bucket = canonical, result.canonical
        else:
            value, bucket = tag, result.off_vocabulary
        if value and value not in seen:
            seen.add(value)
            bucket.append(value)
    return result


class TagSnapper:
    """Snap off-vocabulary tags to the nearest canonical tag by embedding similarity."""

    def __init__(self, taxonomy: TagTaxonomy, embedder: Embedder, threshold: float):
        self._taxonomy = taxonomy
        self._embedder = embedder
        self._threshold = threshold
        self._store: FaissStore | None = None

    def snap(self, tags: list[str]) -> dict[str, str | None]:
        """Tag to canonical tag, or None when nothing is close enough."""
        if not tags:
            return {}
        if self._store is None:
            vocabulary = self._taxonomy.tags
            vectors = self._embedder.embed(vocabulary, kind="label")
            self._store = FaissStore(vectors.shape[1])
            self._store.upsert(vocabulary, vectors)
        result = {}
        for tag, vector in zip(tags, self._embedder.embed(tags, kind="label")):
            best = self._store.search(vector, 1)[0]
            result[tag] = best.id if best.score >= self._threshold else None
        return result
