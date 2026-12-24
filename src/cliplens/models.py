"""Data passed between pipeline stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

UNKNOWN = "Unknown"
UNKNOWN_PREFIX = "Unknown_"


@dataclass
class DetectedFace:
    name: str
    similarity: float = 0.0
    bbox: tuple[float, float, float, float] | None = None
    center_x: float = 0.0
    center_y: float = 0.0
    position_tag: str = ""

    @property
    def is_known(self) -> bool:
        return self.name != UNKNOWN and not self.name.startswith(UNKNOWN_PREFIX)


@dataclass
class Frame:
    index: int
    timestamp: float
    image_path: Path  # downscaled, for the vision model
    full_image_path: Path  # original resolution, for face detection
    scene_type: str = "static"  # or "transition"
    caption: str = ""
    faces: list[DetectedFace] = field(default_factory=list)


@dataclass
class UnknownFace:
    """Best view of one unrecognized person in a clip, kept so it can be named later."""

    label: str
    embedding: np.ndarray
    crop: np.ndarray
    timestamp: float


@dataclass
class VideoSummary:
    title: str = ""
    summary: str = ""
    timeline: str = ""
    duration: float = 0.0
    known_persons: list[str] = field(default_factory=list)
    unknown_person_count: int = 0
    tags: list[str] = field(default_factory=list)
    raw_tags: list[str] = field(default_factory=list)
    frames: list[Frame] = field(default_factory=list)
    people_seen: list[str] = field(default_factory=list)  # names and stranger labels
    unknown_faces: list[UnknownFace] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class Clip:
    """One searchable clip. Field names are also the import format."""

    clip_id: str
    summary: str = ""
    title: str = ""
    camera_id: str = ""
    room_id: str = ""
    room_tags: list[str] = field(default_factory=list)
    timestamp_start: str = ""
    timestamp_end: str = ""
    date: str = ""
    known_persons: list[str] = field(default_factory=list)
    unknown_person_count: int = 0
    tags: list[str] = field(default_factory=list)
    raw_tags: list[str] = field(default_factory=list)
    video_path: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Clip:
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known and v is not None})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchHit:
    clip: Clip
    score: float
    vector_rank: int | None = None
    vector_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None


@dataclass
class SearchResult:
    query: str
    expanded_query: str = ""
    filters: dict[str, str] = field(default_factory=dict)
    hits: list[SearchHit] = field(default_factory=list)
    answer: str = ""
    cited_clip_ids: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
