"""One entry point over summarization, personalization and search."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from datetime import datetime, timedelta
from functools import cached_property
from pathlib import Path

from .config import Settings
from .faces.people import FaceService, PendingFace
from .fileio import read_json, write_json
from .llm import OllamaClient
from .models import Clip, SearchResult, VideoSummary
from .rag.indexer import ClipIndex, IndexUpdate
from .rag.searcher import ClipSearcher
from .summarizer import VideoSummarizer


class ClipLens:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.llm = OllamaClient(self.settings.models)

    # Loaded on first use, so searching never needs the face models.
    @cached_property
    def faces(self) -> FaceService:
        paths = self.settings.paths
        return FaceService(self.settings.faces, paths.people_dir, paths.pending_dir)

    @cached_property
    def index(self) -> ClipIndex:
        return ClipIndex(self.settings.paths.index_dir, self.llm, self.settings.search.tag_snap_threshold)

    def clips(self) -> list[Clip]:
        return [Clip.from_dict(c) for c in read_json(self.settings.paths.clips_json, [])]

    def process_video(
        self,
        video: Path,
        *,
        camera: str = "",
        room: str = "",
        start: datetime | None = None,
        clip_id: str = "",
        recognize_faces: bool = True,
    ) -> tuple[Clip, VideoSummary, list[PendingFace]]:
        """Summarize a video, then store and index it. An existing clip with the same id is replaced."""
        video = video.expanduser().resolve()
        faces = self.faces if recognize_faces else None
        summary = VideoSummarizer(self.llm, faces, self.settings.summarize).summarize(video)
        start = (start or datetime.fromtimestamp(video.stat().st_mtime)).astimezone()
        end = start + timedelta(seconds=summary.duration)
        clip = Clip(
            clip_id=_slug(clip_id) or f"{_slug(camera or video.stem)}_{start:%Y_%m_%d_%H_%M_%S}",
            title=summary.title,
            summary=summary.summary,
            camera_id=camera,
            room_id=room,
            timestamp_start=start.isoformat(timespec="seconds"),
            timestamp_end=end.isoformat(timespec="seconds"),
            known_persons=summary.known_persons,
            unknown_person_count=summary.unknown_person_count,
            tags=summary.tags,
            raw_tags=summary.raw_tags,
            video_path=str(video),
        )
        pending: list[PendingFace] = []
        if faces:
            faces.pending.remove_clip(clip.clip_id)
            pending = faces.pending.add(clip.clip_id, summary.unknown_faces)
        self._store([clip])
        return clip, summary, pending

    def import_clips(self, path: Path) -> IndexUpdate:
        """Add clips from a summaries JSON file."""
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, list):
            raise ValueError(f"{path} must contain a JSON list of clips")
        return self._store([Clip.from_dict(c) for c in data])

    def update_index(self, *, rebuild: bool = False) -> IndexUpdate:
        return self.index.update(self.clips(), rebuild=rebuild)

    def name_face(self, pending_id: str, name: str) -> tuple[str, list[str]]:
        """Name a pending face. Returns the stored name and the earlier clips it was added to."""
        name, resolved = self.faces.name_pending(pending_id, name)
        faces_per_clip: dict[str, int] = {}
        for record in resolved:
            faces_per_clip[record.clip_id] = faces_per_clip.get(record.clip_id, 0) + 1
        updated = [
            replace(
                clip,
                known_persons=list(dict.fromkeys([*clip.known_persons, name])),
                unknown_person_count=max(0, clip.unknown_person_count - faces_per_clip[clip.clip_id]),
                tags=list(dict.fromkeys([name.lower(), *clip.tags])),
            )
            for clip in self.clips()
            if clip.clip_id in faces_per_clip
        ]
        if updated:
            self._store(updated)
        return name, [c.clip_id for c in updated]

    def search(self, query: str) -> SearchResult:
        clips = self.clips()
        if self.index.is_stale(clips):
            self.index.update(clips)
        return ClipSearcher(self.index, self.llm, self.llm, self.settings.search).search(query)

    def _store(self, new: list[Clip]) -> IndexUpdate:
        merged = {c.clip_id: c for c in self.clips()} | {c.clip_id: c for c in new}
        write_json(self.settings.paths.clips_json, [c.to_dict() for c in merged.values()])
        return self.index.update(list(merged.values()))


def _slug(text: str) -> str:
    return re.sub(r"[^\w-]+", "_", text.strip().lower()).strip("_")
