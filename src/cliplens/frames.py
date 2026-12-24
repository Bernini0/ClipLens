"""Frame sampling with ffmpeg."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
from pathlib import Path

import cv2

from .config import SummarizeOptions
from .models import Frame

log = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".wmv", ".webm", ".m4v"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SCENE_THRESHOLD = 0.30
SCENE_PROXIMITY_SECONDS = 0.1
MIN_DYNAMIC_FPS = 0.5


class FrameError(RuntimeError):
    pass


class ToolFailed(FrameError):
    """ffmpeg or ffprobe ran but reported an error."""


def extract_frames(source: Path, work_dir: Path, options: SummarizeOptions) -> tuple[list[Frame], float]:
    """Sample ``source`` (video, image, or image folder). Returns frames and duration in seconds.

    Extracted images go to ``work_dir``, which the caller owns.
    """
    if source.is_dir():
        images = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        chosen = pick_uniform(images, options.max_frames)
        frames = [_make_frame(i, float(i), p, [], options, work_dir) for i, p in enumerate(chosen)]
        duration = float(len(frames))
    elif not source.is_file():
        raise FrameError(f"No such file or folder: {source}")
    elif source.suffix.lower() in IMAGE_EXTENSIONS:
        frames, duration = [_make_frame(0, 0.0, source, [], options, work_dir)], 0.0
    elif source.suffix.lower() in VIDEO_EXTENSIONS:
        frames, duration = _extract_video(source, work_dir, options)
    else:
        raise FrameError(f"Unsupported file type: {source.suffix or source.name}")
    if not frames:
        raise FrameError(f"No frames found in {source}")
    return frames, duration


def _extract_video(
    video: Path, work_dir: Path, options: SummarizeOptions
) -> tuple[list[Frame], float]:
    duration = probe_duration(video)
    scene_changes = detect_scene_changes(video)
    if options.fixed_fps > 0:
        fps, cap = options.fixed_fps, None
    else:
        fps = sampling_fps(duration, len(scene_changes), options)
        cap = options.max_frames
    # round=up makes frame i the picture at i / fps. The default can show one half a step later.
    command = ["-v", "error", "-y", "-i", str(video), "-vf", f"fps={fps:.6f}:round=up", "-q:v", "3"]
    if cap:
        command += ["-frames:v", str(cap)]
    run_tool("ffmpeg", *command, str(work_dir / "frame_%06d.jpg"))
    frames = []
    for i, path in enumerate(sorted(work_dir.glob("frame_*.jpg"))):
        timestamp = min(i / fps, duration) if duration else i / fps
        frames.append(_make_frame(i, timestamp, path, scene_changes, options, work_dir))
    return frames, duration or (frames[-1].timestamp if frames else 0.0)


def frame_budget(duration: float, scene_changes: int, options: SummarizeOptions) -> int:
    """More frames for longer and busier clips, clamped to [min_frames, max_frames]."""
    if duration <= 0:
        return options.min_frames
    base = duration / 60 * options.frames_per_minute
    multiplier = min(2.0, max(0.5, scene_changes / duration * 30))
    return min(options.max_frames, max(options.min_frames, int(base * multiplier)))


def sampling_fps(duration: float, scene_changes: int, options: SummarizeOptions) -> float:
    if duration <= 0:
        return 1.0
    fps = max(MIN_DYNAMIC_FPS, frame_budget(duration, scene_changes, options) / duration)
    # The floor alone would overshoot max_frames on long videos.
    return min(fps, options.max_frames / duration)


def probe_duration(video: Path) -> float:
    try:
        out = run_tool(
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=nokey=1:noprint_wrappers=1", str(video),
        ).stdout.strip()  # fmt: skip
    except ToolFailed as e:
        log.info("%s", e)
        raise FrameError(f"{video.name} is damaged or is not a video.") from e
    try:
        return max(0.0, float(out))
    except ValueError:  # "N/A" for some streams
        return 0.0


def detect_scene_changes(video: Path) -> list[float]:
    log = run_tool(
        "ffmpeg", "-hide_banner", "-i", str(video),
        "-vf", f"select='gt(scene,{SCENE_THRESHOLD})',showinfo", "-an", "-f", "null", "-",
    ).stderr  # fmt: skip
    return [float(t) for t in re.findall(r"pts_time:(\d+(?:\.\d+)?)", log)]


def pick_uniform(items: list[Path], count: int) -> list[Path]:
    if len(items) <= count:
        return items
    if count == 1:
        return items[:1]
    step = (len(items) - 1) / (count - 1)
    return [items[round(i * step)] for i in range(count)]


def _make_frame(
    index: int,
    timestamp: float,
    path: Path,
    scene_changes: list[float],
    options: SummarizeOptions,
    work_dir: Path,
) -> Frame:
    near_cut = any(abs(t - timestamp) < SCENE_PROXIMITY_SECONDS for t in scene_changes)
    return Frame(
        index=index,
        timestamp=timestamp,
        image_path=_downscale(path, options.frame_max_side, work_dir / f"small_{index:06d}.jpg"),
        full_image_path=path,
        scene_type="transition" if near_cut else "static",
    )


def _downscale(source: Path, max_side: int, target: Path) -> Path:
    image = cv2.imread(str(source))
    if image is None:
        raise FrameError(f"Cannot read image {source}")
    height, width = image.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1:
        return source
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(target), small, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return target


def run_tool(tool: str, *args: str) -> subprocess.CompletedProcess[str]:
    if not shutil.which(tool):
        raise FrameError(f"{tool} not found on PATH. Install ffmpeg.")
    result = subprocess.run([tool, *args], capture_output=True, text=True, errors="replace")
    if result.returncode:
        raise ToolFailed(f"{tool} failed: {result.stderr.strip()[-400:]}")
    return result
