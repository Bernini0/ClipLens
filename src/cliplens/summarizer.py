"""Video to title, summary, people and tags."""

from __future__ import annotations

import logging
import re
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from .config import SummarizeOptions
from .faces.identify import identify_people
from .faces.people import FaceService
from .frames import extract_frames
from .llm import ChatModel, LlmError
from .models import UNKNOWN, UNKNOWN_PREFIX, DetectedFace, Frame, VideoSummary
from .prompts import (
    captions_prompt,
    parse_captions,
    parse_tags,
    parse_title_and_summary,
    people_guidance,
    single_pass_prompt,
    tags_prompt,
    timeline_summary_prompt,
)
from .tags.normalizer import normalize_tags
from .tags.taxonomy import default_taxonomy

log = logging.getLogger(__name__)

# More labels than this almost always means one or two people were split up. Listing them
# would make the model invent a crowd.
MAX_UNKNOWN_IN_PROMPT = 4

_NOBODY = re.compile(r"\bno (?:people|person|one|moving)\b|\bnobody\b|\bnothing\b", re.IGNORECASE)


class VideoSummarizer:
    def __init__(
        self,
        llm: ChatModel,
        faces: FaceService | None,
        options: SummarizeOptions,
        on_stage: Callable[[str], None] | None = None,
    ):
        """``faces=None`` turns personalization off. ``on_stage`` hears each stage as it starts."""
        self._llm = llm
        self._faces = faces
        self._options = options
        self._on_stage = on_stage or (lambda stage: None)

    def summarize(self, source: Path) -> VideoSummary:
        result = VideoSummary()
        with tempfile.TemporaryDirectory(prefix="cliplens_") as tmp:
            with self._stage(result, "frames"):
                result.frames, result.duration = extract_frames(source, Path(tmp), self._options)
            log.info("%s: sampled %d frames from %.1fs", source.name, len(result.frames), result.duration)
            if self._faces:
                with self._stage(result, "faces"):
                    result.people_seen, result.unknown_faces = identify_people(
                        self._faces, source, result.frames, self._options
                    )

            if self._options.single_pass:
                self._collect_people(result)
                prompt = single_pass_prompt(
                    len(result.frames),
                    result.duration,
                    result.known_persons,
                    self._unknown_for_prompt(result.frames),
                    self._guidance(result.frames),
                )
                images = [f.image_path for f in result.frames]
            else:
                with self._stage(result, "captions"):
                    self._caption(result.frames)
                smooth_identities(result.frames, self._options.identity_carry_forward_seconds)
                self._collect_people(result)
                result.timeline = build_timeline(result.frames)
                prompt = timeline_summary_prompt(
                    result.duration,
                    result.timeline,
                    result.known_persons,
                    self._unknown_for_prompt(result.frames),
                )
                images = []
            with self._stage(result, "summary"):
                answer = self._chat(prompt, images, self._options.summary_max_tokens)
        result.title, result.summary = parse_title_and_summary(answer)
        if not result.summary:
            raise LlmError(
                "The model returned no summary. With thinking enabled, raise summary_max_tokens."
            )
        if self._options.generate_tags:
            with self._stage(result, "tags"):
                self._tag(result)
        return result

    @contextmanager
    def _stage(self, result: VideoSummary, name: str) -> Iterator[None]:
        self._on_stage(name)
        log.debug("Stage %s started", name)
        start = time.perf_counter()
        yield
        result.timings_ms[name] = round((time.perf_counter() - start) * 1000, 1)
        log.info("Stage %s done in %.1fs", name, result.timings_ms[name] / 1000)

    def _caption(self, frames: list[Frame]) -> None:
        size = max(1, self._options.frames_per_prompt)
        for start in range(0, len(frames), size):
            batch = frames[start : start + size]
            answer = self._chat(
                captions_prompt(len(batch), self._guidance(batch)),
                [f.image_path for f in batch],
                self._options.caption_max_tokens * len(batch),
            )
            for frame, caption in zip(batch, parse_captions(answer, len(batch))):
                frame.caption = caption
                log.info("%.1fs: %s", frame.timestamp, caption or "(no caption)")

    def _tag(self, result: VideoSummary) -> None:
        taxonomy = default_taxonomy()
        prompt = tags_prompt(
            result.title, result.summary, self._options.max_tags, taxonomy, result.known_persons
        )
        try:
            answer = self._chat(prompt, [], self._options.tags_max_tokens)
        except LlmError as e:
            log.warning("Tagging failed, keeping the summary without tags: %s", e)
            return
        result.raw_tags = parse_tags(answer, self._options.max_tags)
        result.tags = normalize_tags(result.raw_tags, result.known_persons, taxonomy).merged()

    def _chat(self, prompt: str, images: list[Path], max_tokens: int) -> str:
        return self._llm.chat(
            prompt, images=images, max_tokens=max_tokens, temperature=self._options.temperature
        )

    def _guidance(self, frames: list[Frame]) -> list[str]:
        return [people_guidance(f.faces, self._options.person_prompt_format) for f in frames]

    @staticmethod
    def _collect_people(result: VideoSummary) -> None:
        # People can also be seen between the sampled frames.
        elsewhere = [name for name in result.people_seen if not name.startswith(UNKNOWN_PREFIX)]
        result.known_persons = list(dict.fromkeys(known_names(result.frames) + elsewhere))
        strangers = {*unknown_labels(result.frames), *result.people_seen} - set(result.known_persons)
        # Faces without any clear view have no label of their own. They count as people only when
        # nobody else accounts for them.
        unclear = max((sum(f.name == UNKNOWN for f in frame.faces) for frame in result.frames), default=0)
        result.unknown_person_count = len(strangers) or (0 if result.known_persons else unclear)

    @staticmethod
    def _unknown_for_prompt(frames: list[Frame]) -> list[str]:
        labels = unknown_labels(frames)
        return labels if len(labels) <= MAX_UNKNOWN_IN_PROMPT else []


def known_names(frames: list[Frame]) -> list[str]:
    return list(dict.fromkeys(face.name for f in frames for face in f.faces if face.is_known))


def unknown_labels(frames: list[Frame]) -> list[str]:
    labels = {face.name for f in frames for face in f.faces if face.name.startswith(UNKNOWN_PREFIX)}
    return sorted(labels, key=lambda name: int(name.removeprefix(UNKNOWN_PREFIX)))


def smooth_identities(frames: list[Frame], max_gap: float) -> None:
    """Name people whose face was missed for a moment (turned away, cut off).

    A frame qualifies when its caption shows a person, no face was detected, and exactly one
    known person appears within ``max_gap`` seconds. Needs captions, so two-stage mode only.
    """
    if max_gap <= 0:
        return
    known = [{face.name for face in f.faces if face.is_known} for f in frames]
    for frame in frames:
        if frame.faces or not frame.caption or _NOBODY.search(frame.caption):
            continue
        nearby = [names for f, names in zip(frames, known) if abs(f.timestamp - frame.timestamp) <= max_gap]
        candidates = set().union(*nearby)
        if len(candidates) == 1:
            frame.faces.append(DetectedFace(candidates.pop()))


def build_timeline(frames: list[Frame]) -> str:
    collapse = len(unknown_labels(frames)) > MAX_UNKNOWN_IN_PROMPT
    lines = []
    for frame in frames:
        names = dict.fromkeys(
            "an unidentified person"
            if face.name == UNKNOWN or (collapse and not face.is_known)
            else face.name for face in frame.faces
        )
        who = f" [{', '.join(names)}]" if names else ""
        lines.append(f"Time {frame.timestamp:.2f}s ({frame.scene_type}){who}: {frame.caption}")
    return "\n".join(lines)
