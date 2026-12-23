"""Clip index: FAISS vectors plus the normalized clip records they were built from."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from ..fileio import read_json, write_json
from ..llm import Embedder
from ..models import Clip
from ..tags.normalizer import TagSnapper, normalize_tags
from ..tags.taxonomy import default_taxonomy
from ..vector_store import FaissStore

log = logging.getLogger(__name__)

FORMAT_VERSION = 1
EMBED_BATCH = 32


@dataclass
class IndexUpdate:
    embedded: int
    removed: int
    total: int
    rebuilt: bool


class ClipIndex:
    def __init__(self, directory: Path, embedder: Embedder, snap_threshold: float):
        self._vectors_path = directory / "clips"
        self._records_path = directory / "records.json"
        self._embedder = embedder
        self._snap_threshold = snap_threshold
        self.clips: dict[str, Clip] = {}
        self.vectors: FaissStore | None = None
        self._fingerprints: dict[str, str] = {}
        self._load()

    def _manifest(self) -> dict:
        """Anything that changes stored vectors. A mismatch forces a rebuild."""
        return {
            "format": FORMAT_VERSION,
            "embedding_model": self._embedder.embedding_model,
            "taxonomy": default_taxonomy().content_hash,
            "snap_threshold": self._snap_threshold,
        }

    def _load(self) -> None:
        saved = read_json(self._records_path, None)
        if saved is None:
            return
        if saved["manifest"] != self._manifest():
            log.warning("Index was built with different settings and needs a rebuild")
            return
        try:
            vectors = FaissStore.load(self._vectors_path)
        except (ValueError, RuntimeError) as e:
            log.warning("Ignoring unreadable index: %s", e)
            return
        if set(vectors.ids) != saved["clips"].keys():
            log.warning("Index vectors and records disagree; it needs a rebuild")
            return
        self.vectors = vectors
        self.clips = {id: Clip.from_dict(c) for id, c in saved["clips"].items()}
        self._fingerprints = saved["fingerprints"]

    def is_stale(self, source: list[Clip]) -> bool:
        return {c.clip_id: _fingerprint(c) for c in source} != self._fingerprints

    def update(self, source: list[Clip], *, rebuild: bool = False) -> IndexUpdate:
        """Make the index match ``source``, embedding only new and changed clips."""
        ids = [c.clip_id for c in source]
        if len(set(ids)) != len(ids) or not all(ids):
            raise ValueError("Every clip needs a unique, non-empty clip_id")
        if rebuild:
            self.clips, self.vectors, self._fingerprints = {}, None, {}
        fresh = self.vectors is None
        fingerprints = {c.clip_id: _fingerprint(c) for c in source}
        changed = [c for c in source if self._fingerprints.get(c.clip_id) != fingerprints[c.clip_id]]
        removed = self.clips.keys() - fingerprints.keys()

        prepared = self._normalize_tags([enrich(c) for c in changed], source)
        for start in range(0, len(prepared), EMBED_BATCH):
            batch = prepared[start : start + EMBED_BATCH]
            embeddings = self._embedder.embed([composite_text(c) for c in batch])
            if self.vectors is None:
                self.vectors = FaissStore(embeddings.shape[1])
            self.vectors.upsert([c.clip_id for c in batch], embeddings)
        if self.vectors is not None:
            self.vectors.remove(removed)
        for id in removed:
            del self.clips[id]
        self.clips.update({c.clip_id: c for c in prepared})
        self._fingerprints = fingerprints
        if self.vectors is not None and (changed or removed):
            self._save()
        return IndexUpdate(len(changed), len(removed), len(self.clips), fresh)

    def _save(self) -> None:
        assert self.vectors is not None
        self.vectors.save(self._vectors_path)
        write_json(
            self._records_path,
            {
                "manifest": self._manifest(),
                "fingerprints": self._fingerprints,
                "clips": {id: c.to_dict() for id, c in self.clips.items()},
            },
        )

    def _normalize_tags(self, clips: list[Clip], source: list[Clip]) -> list[Clip]:
        taxonomy = default_taxonomy()
        people = {name for c in source for name in c.known_persons}
        normalized = [normalize_tags(c.tags, people, taxonomy) for c in clips]
        unknown_tags = sorted({t for n in normalized for t in n.off_vocabulary})
        snapped = TagSnapper(taxonomy, self._embedder, self._snap_threshold).snap(unknown_tags)
        for tag, target in snapped.items():
            log.info("Tag %r %s", tag, f"snapped to {target!r}" if target else "kept as a raw tag")
        result = []
        for clip, n in zip(clips, normalized):
            tags = n.people + n.canonical + [s for t in n.off_vocabulary if (s := snapped[t])]
            result.append(
                replace(
                    clip,
                    tags=list(dict.fromkeys(tags)),
                    raw_tags=list(dict.fromkeys([*clip.raw_tags, *clip.tags])),
                )
            )
        return result


def enrich(clip: Clip) -> Clip:
    """Fill in camera, date and room tags where they can be derived."""
    camera = clip.camera_id.strip().lower()
    if not camera and (match := re.search(r"(?<![a-z0-9])cam\d+(?!\d)", clip.clip_id.lower())):
        camera = match.group()
    start = parse_time(clip.timestamp_start)
    room = clip.room_id.strip().lower()
    return replace(
        clip,
        camera_id=camera,
        date=clip.date or (start.date().isoformat() if start else ""),
        room_id=room,
        room_tags=clip.room_tags or ([re.sub(r"[_-]+", " ", room)] if room else []),
    )


def parse_time(value: str) -> datetime | None:
    """ISO time to an aware datetime; values without an offset are local time."""
    try:
        return datetime.fromisoformat(value.strip()).astimezone()
    except ValueError:
        return None


def composite_text(clip: Clip) -> str:
    """Everything searchable about a clip, for both the embedding and BM25."""
    taxonomy = default_taxonomy()
    categories = dict.fromkeys(taxonomy.category_of[t] for t in clip.tags if t in taxonomy.category_of)
    parts = {
        "Clip": clip.clip_id,
        "Camera ID": clip.camera_id,
        "Date": clip.date,
        "Room ID": clip.room_id,
        "Time": f"{clip.timestamp_start} to {clip.timestamp_end}" if clip.timestamp_start else "",
        "Rooms": ", ".join(clip.room_tags),
        "Title": clip.title,
        "Summary": clip.summary,
        "Tags": ", ".join(clip.tags),
        # Lets "vehicle" find a clip tagged only "delivery truck".
        "Categories": ", ".join(categories),
        "Extra tags": ", ".join(t for t in clip.raw_tags if t not in clip.tags),
        "People": _people_text(clip),
    }
    return " | ".join(f"{label}: {value}" for label, value in parts.items() if value)


def _people_text(clip: Clip) -> str:
    """Role words, so "person walking" finds a clip whose summary only says "Alice walks in"."""
    parts = []
    if clip.known_persons:
        parts.append(f"{', '.join(clip.known_persons)} (named person, known individual)")
    if n := clip.unknown_person_count:
        parts.append(f"{n} unidentified {'person' if n == 1 else 'persons'} (stranger, unrecognized)")
    return "; ".join(parts)


def _fingerprint(clip: Clip) -> str:
    return hashlib.sha256(json.dumps(clip.to_dict(), sort_keys=True).encode()).hexdigest()
