"""Fixed tag vocabulary, so similar clips end up with identical tags."""

from __future__ import annotations

import hashlib
import json
from functools import cache
from importlib import resources


class TagTaxonomy:
    def __init__(self, text: str):
        self.content_hash = hashlib.sha256(text.encode()).hexdigest()
        self.categories: dict[str, list[str]] = {}
        self.category_of: dict[str, str] = {}
        self._canonical: dict[str, str] = {}
        aliases: list[tuple[str, str]] = []
        for category in json.loads(text)["categories"]:
            tags = self.categories.setdefault(category["id"], [])
            for tag in category["tags"]:
                name = tag["id"].strip().lower()
                tags.append(name)
                self.category_of[name] = category["id"]
                self._canonical[name] = name
                aliases += [(a.strip().lower(), name) for a in tag.get("aliases", [])]
        for alias, name in aliases:
            self._canonical.setdefault(alias, name)

    @property
    def tags(self) -> list[str]:
        return list(self.category_of)

    def canonical(self, tag: str) -> str | None:
        """Vocabulary tag for ``tag``, trying aliases and singular/plural forms."""
        candidates = [tag, tag + "s"]
        if len(tag) > 3 and tag.endswith("s"):
            candidates.insert(1, tag[:-1])
        return next((self._canonical[c] for c in candidates if c in self._canonical), None)

    def prompt_vocabulary(self) -> str:
        return "\n".join(f"{category}: {', '.join(tags)}" for category, tags in self.categories.items())


@cache
def default_taxonomy() -> TagTaxonomy:
    return TagTaxonomy(
        resources.files(__package__).joinpath("tag_taxonomy.json").read_text(encoding="utf-8-sig")
    )
