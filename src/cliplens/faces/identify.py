"""Who is in a video: detect, follow, recognize."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from ..config import SummarizeOptions
from ..models import UNKNOWN, UNKNOWN_PREFIX, DetectedFace, Frame, UnknownFace
from .engine import FaceBox, crop_face
from .people import FaceService
from .resolver import Observation, resolve_identities
from .tracker import Track, View, build_tracks

log = logging.getLogger(__name__)


def identify_people(
    service: FaceService, source: Path, frames: list[Frame], options: SummarizeOptions
) -> tuple[list[str], list[UnknownFace]]:
    """Fill ``frame.faces``. Returns every name and stranger label seen, and a view of each stranger."""
    images: list[tuple[float, list[View]]] = []
    shape = None
    for frame in frames:
        image = cv2.imread(str(frame.full_image_path))
        shape = image.shape
        images.append((frame.timestamp, _views(service, image, frame.timestamp, frame)))
    scanned = 0
    if source.is_file():
        for time, image in scan_video(source, frames, options):
            if shape and image.shape != shape:  # non-square pixels: ffmpeg and OpenCV may differ
                image = cv2.resize(image, (shape[1], shape[0]))
            images.append((time, _views(service, image, time)))
            scanned += 1
    images.sort(key=lambda item: item[0])
    tracks = build_tracks([views for _, views in images])
    log.info(
        "Faces: %d views in %d images, %d appearances", sum(len(v) for _, v in images), len(images), len(tracks)
    )

    observations = []
    for i, track in enumerate(tracks):
        embedding = track.embedding
        name, similarity = service.people.match(embedding, service.options.similarity_threshold)
        observations.append(Observation(embedding, i, name, similarity))
    # A few profile or blurred views cannot tell strangers apart, so they never become a "new" person.
    # A face seen in only one image of a scanned video is usually not a face at all.
    usable = [
        o
        for track, o in zip(tracks, observations)
        if o.db_name != UNKNOWN or (track.clear and (len(track.views) > 1 or not scanned))
    ]
    resolve_identities(usable, options)

    seen: dict[str, None] = {}
    best: dict[str, View] = {}
    for track, o in zip(tracks, observations):
        _log_track(track, o, service.options.similarity_threshold)
        for view in track.views:
            if view.frame:
                view.frame.faces.append(_to_detected_face(o.resolved_name, o.db_similarity, view))
        if o.resolved_name == UNKNOWN:
            continue
        seen[o.resolved_name] = None
        if o.resolved_name.startswith(UNKNOWN_PREFIX):
            view = max(track.clear, key=lambda v: v.width * (1 - 0.5 * v.turn))
            if o.resolved_name not in best or view.width > best[o.resolved_name].width:
                best[o.resolved_name] = view
    strangers = [
        # The view's own embedding would do, but the average matches later videos better.
        UnknownFace(name, _embedding_of(view, tracks), crop_face(view.image, view.box.bbox), view.time)
        for name, view in best.items()
    ]
    return list(seen), strangers


def scan_video(
    video: Path, frames: list[Frame], options: SummarizeOptions
) -> Iterator[tuple[float, np.ndarray]]:
    """Extra images around each sampled frame, close enough in time to follow a face.

    Short videos are covered completely. In long ones the time looked at per frame shrinks, so the
    cost stays the same.
    """
    if options.face_scan_fps <= 0 or not frames:
        return
    reach = options.face_scan_images / options.face_scan_fps / len(frames) / 2
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            log.warning("Cannot scan %s for more faces; using the sampled frames only", video.name)
            return
        next_time = 0.0
        for start, end in _windows([f.timestamp for f in frames], reach):
            if start - next_time > 2:  # decoding everything in between would take longer
                capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
            next_time = max(next_time, start)
            while capture.grab():
                time = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if time > end:
                    break
                if time >= next_time:
                    ok, image = capture.retrieve()
                    if ok:
                        yield time, image
                    next_time = time + 1 / options.face_scan_fps - 1e-3
            next_time = max(next_time, end)
    finally:
        capture.release()


def _windows(times: list[float], reach: float) -> list[tuple[float, float]]:
    """Time spans within ``reach`` of ``times``, with overlapping ones joined."""
    spans: list[tuple[float, float]] = []
    for time in sorted(times):
        start, end = max(0.0, time - reach), time + reach
        if spans and start <= spans[-1][1]:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    return spans


def _views(service: FaceService, image: np.ndarray, time: float, frame: Frame | None = None) -> list[View]:
    return [
        View(time, box, service.engine.embed(image, box), image, frame) for box in service.engine.detect(image)
    ]


def _embedding_of(view: View, tracks: list[Track]) -> np.ndarray:
    return next(t.embedding for t in tracks if any(v is view for v in t.views))


def _log_track(track: Track, o: Observation, threshold: float) -> None:
    first, last = track.views[0], track.views[-1]
    if o.db_name != UNKNOWN:
        why = f"matches {o.db_name}"
    elif o.resolved_name == UNKNOWN:
        why = "no clear view, so not identified" if not track.clear else "seen only once, ignored as a person"
    elif o.resolved_name.startswith(UNKNOWN_PREFIX):
        why = "matches nobody enrolled"
    else:
        why = f"looks like {o.resolved_name} elsewhere in this video"
    log.info(
        "Face %.1f-%.1fs: %s (best similarity %.2f, needs %.2f; %d of %d views clear, widest %.0f px): %s",
        first.time, last.time, o.resolved_name, o.db_similarity, threshold,
        len(track.clear), len(track.views), max(v.width for v in track.views), why,
    )  # fmt: skip
    for v in track.views:
        log.debug(
            "  %.2fs width %.0f, turn %.2f, detection %.2f%s",
            v.time, v.width, v.turn, v.box.score, "" if v.is_clear else ", not clear",
        )  # fmt: skip


def _to_detected_face(name: str, similarity: float, view: View) -> DetectedFace:
    height, width = view.image.shape[:2]
    box: FaceBox = view.box
    x1, y1, x2, y2 = (float(v) for v in box.bbox)
    x = min(1.0, max(0.0, (x1 + x2) / 2 / width))
    y = min(1.0, max(0.0, (y1 + y2) / 2 / height))
    # Lower in the picture usually means closer to a wall-mounted camera.
    horizontal = "left" if x < 1 / 3 else "center" if x < 2 / 3 else "right"
    vertical = "background" if y < 1 / 3 else "midground" if y < 2 / 3 else "foreground"
    return DetectedFace(name, similarity, (x1, y1, x2, y2), x, y, f"{horizontal}-{vertical}")
