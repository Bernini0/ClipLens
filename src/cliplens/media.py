"""Thumbnails and browser-playable copies of clips, made on demand and cached."""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import cv2

from .fileio import write_atomic
from .frames import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, probe_duration, run_tool
from .models import Clip

BROWSER_VIDEO = {".mp4", ".m4v", ".mov", ".webm"}
THUMBNAIL_WIDTH = 640


class MediaCache:
    def __init__(self, directory: Path):
        self._dir = directory
        self._lock = threading.Lock()  # so two requests do not convert the same file

    @staticmethod
    def kind(clip: Clip) -> str:
        """ "video", "image", or "" when the source is gone or is not playable media."""
        path = Path(clip.video_path)
        if not clip.video_path or not path.is_file():
            return ""
        suffix = path.suffix.lower()
        return "video" if suffix in VIDEO_EXTENSIONS else "image" if suffix in IMAGE_EXTENSIONS else ""

    def thumbnail(self, clip: Clip) -> Path | None:
        kind, source = self.kind(clip), Path(clip.video_path)
        if not kind:
            return None
        target = self._target(clip, ".jpg")
        with self._lock:
            if not target.exists():
                write_atomic(target, lambda tmp: _write_thumbnail(source, kind, tmp))
        return target

    def playable(self, clip: Clip) -> Path | None:
        """The original when browsers can play its format, otherwise an MP4 copy."""
        kind, source = self.kind(clip), Path(clip.video_path)
        if not kind:
            return None
        if kind == "image" or source.suffix.lower() in BROWSER_VIDEO:
            return source
        target = self._target(clip, ".mp4")
        with self._lock:
            if not target.exists():
                write_atomic(target, lambda tmp: _write_mp4(source, tmp))
        return target

    def forget(self, clip: Clip) -> None:
        for path in self._dir.glob(f"{_digest(clip.clip_id)}-*"):
            path.unlink(missing_ok=True)

    def _target(self, clip: Clip, suffix: str) -> Path:
        # Hashed, because imported clip ids may hold characters that are unsafe in file names.
        version = _digest(f"{clip.video_path}:{Path(clip.video_path).stat().st_mtime_ns}")
        return self._dir / f"{_digest(clip.clip_id)}-{version}{suffix}"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def _write_thumbnail(source: Path, kind: str, target: Path) -> None:
    if kind == "image":
        image = cv2.imread(str(source))
        if image is None:
            raise ValueError(f"Cannot read image {source.name}")
        height, width = image.shape[:2]
        scale = min(1.0, THUMBNAIL_WIDTH / width)
        small = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))))
        target.write_bytes(cv2.imencode(".jpg", small)[1].tobytes())
        return
    # The middle of a clip shows the action more often than its first frame.
    run_tool(
        "ffmpeg", "-v", "error", "-y", "-ss", f"{probe_duration(source) / 2:.2f}", "-i", str(source),
        "-frames:v", "1", "-vf", f"scale='min({THUMBNAIL_WIDTH},iw)':-2", "-f", "mjpeg", str(target),
    )  # fmt: skip


def _write_mp4(source: Path, target: Path) -> None:
    run_tool(
        "ffmpeg", "-v", "error", "-y", "-i", str(source), "-c:v", "libx264", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:a", "aac",
        "-movflags", "+faststart", "-f", "mp4", str(target),
    )  # fmt: skip
