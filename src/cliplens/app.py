"""One entry point over summarization, personalization and search."""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timedelta
from functools import cached_property
from pathlib import Path

from .config import Settings
from .faces.people import FaceService, PendingFace, PendingFaces
from .fileio import read_json, write_json
from .llm import OllamaClient
from .media import MediaCache
from .models import Clip, SearchResult, VideoSummary
from .rag.indexer import ClipIndex, IndexUpdate
from .rag.searcher import ClipSearcher
from .summarizer import VideoSummarizer

log = logging.getLogger(__name__)


class ClipLens:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings()
        self.llm = OllamaClient(self.settings.models)
        self.media = MediaCache(self.settings.paths.media_cache_dir)
        # Guards stored clips, the index and the face databases. Never held while a video is
        # being summarized, so the rest stays usable meanwhile.
        self._lock = threading.RLock()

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
        two_stage: bool | None = None,
        on_stage: Callable[[str], None] | None = None,
    ) -> tuple[Clip, VideoSummary, list[PendingFace]]:
        """Summarize a video, then store and index it. An existing clip with the same id is replaced."""
        video = video.expanduser().resolve()
        faces = self.faces if recognize_faces else None
        options = self.settings.summarize
        if two_stage is not None:
            options = replace(options, single_pass=not two_stage)
        summary = VideoSummarizer(self.llm, faces, options, on_stage).summarize(video)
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
        if on_stage:
            on_stage("indexing")
        with self._lock:
            for old in self.clips():
                if old.clip_id == clip.clip_id and old.video_path != clip.video_path:
                    self._delete_files(old)
            if faces:
                faces.pending.remove_clip(clip.clip_id)
                pending = faces.pending.add(clip.clip_id, summary.unknown_faces)
            self._store([clip])
        log.info(
            "Stored %s: %r, people: %s, unidentified: %d, tags: %s",
            clip.clip_id, clip.title, ", ".join(clip.known_persons) or "none",
            clip.unknown_person_count, ", ".join(clip.tags) or "none",
        )  # fmt: skip
        log.debug("Summary: %s", clip.summary)
        return clip, summary, pending

    def delete_clip(self, clip_id: str) -> None:
        """Forget a clip and its unnamed faces. Only uploaded copies of videos are deleted."""
        with self._lock:
            clips = {c.clip_id: c for c in self.clips()}
            if clip_id not in clips:
                raise KeyError(f"No clip with id {clip_id}")
            clip = clips.pop(clip_id)
            self._write(list(clips.values()))
            paths = self.settings.paths
            if PendingFaces.exists(paths.pending_dir):
                self.faces.pending.remove_clip(clip_id)
            self._delete_files(clip)
        log.info("Deleted clip %s", clip_id)

    def import_clips(self, path: Path) -> IndexUpdate:
        """Add clips from a summaries JSON file."""
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, list):
            raise ValueError(f"{path} must contain a JSON list of clips")
        return self._store([Clip.from_dict(c) for c in data])

    def update_index(self, *, rebuild: bool = False) -> IndexUpdate:
        with self._lock:
            return self.index.update(self.clips(), rebuild=rebuild)

    def name_face(self, pending_id: str, name: str) -> tuple[str, list[str]]:
        """Name a pending face. Returns the stored name and the earlier clips it was added to."""
        with self._lock:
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

    def enroll_person(self, name: str, photos: list[Path]) -> tuple[str, int, list[Path]]:
        """Returns the stored name, faces added, and photos without a face."""
        with self._lock:
            name, added, skipped = self.faces.enroll_images(name, photos)
        log.info("Enrolled %s with %d photos, %d without a face", name, added, len(skipped))
        return name, added, skipped

    def remove_person(self, name: str) -> int:
        with self._lock:
            removed = self.faces.people.remove(name)
        log.info("Removed %s (%d faces)", name, removed)
        return removed

    def delete_faces(self, pending_ids: list[str]) -> int:
        with self._lock:
            return self.faces.pending.remove(pending_ids)

    def search(self, query: str) -> SearchResult:
        with self._lock:
            clips = self.clips()
            if self.index.is_stale(clips):
                self.index.update(clips)
            return ClipSearcher(self.index, self.llm, self.llm, self.settings.search).search(query)

    def _store(self, new: list[Clip]) -> IndexUpdate:
        with self._lock:
            merged = {c.clip_id: c for c in self.clips()} | {c.clip_id: c for c in new}
            return self._write(list(merged.values()))

    def _write(self, clips: list[Clip]) -> IndexUpdate:
        write_json(self.settings.paths.clips_json, [c.to_dict() for c in clips])
        return self.index.update(clips)

    def _delete_files(self, clip: Clip) -> None:
        self.media.forget(clip)
        folder = Path(clip.video_path).parent
        # Each upload has its own folder directly inside uploads_dir.
        if clip.video_path and folder.parent == self.settings.paths.uploads_dir.resolve():
            shutil.rmtree(folder, ignore_errors=True)


def _slug(text: str) -> str:
    return re.sub(r"[^\w-]+", "_", text.strip().lower()).strip("_")
