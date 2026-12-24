"""Follows faces from one image to the next.

A face cannot be recognized in profile or while blurred. But if the same person was in clear view a
moment earlier or later, following the face tells who it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..models import Frame
from .engine import FaceBox
from .pose import turn

MAX_GAP_SECONDS = 0.5
# Largest move between two images, in face widths.
MAX_MOVE = 1.0
MAX_SIZE_RATIO = 1.8
# Two frontal views less alike than this are different people, even in the same place.
DIFFERENT_PERSON_BELOW = 0.15
FRONTAL_TURN = 0.3
# Beyond this turn, or below this size, an embedding says little about who it is.
MAX_CLEAR_TURN = 0.9
MIN_CLEAR_WIDTH = 32


@dataclass(eq=False)
class View:
    """One detected face in one image."""

    time: float
    box: FaceBox
    embedding: np.ndarray
    image: np.ndarray = field(repr=False)
    frame: Frame | None = None  # set when the image is one the summary uses

    @property
    def width(self) -> float:
        return float(self.box.bbox[2] - self.box.bbox[0])

    @property
    def center(self) -> np.ndarray:
        return (self.box.bbox[:2] + self.box.bbox[2:]) / 2

    @property
    def turn(self) -> float:
        return abs(turn(self.box))

    @property
    def is_clear(self) -> bool:
        return self.turn <= MAX_CLEAR_TURN and self.width >= MIN_CLEAR_WIDTH


@dataclass(eq=False)
class Track:
    """Views of one person without interruption."""

    views: list[View]

    @property
    def clear(self) -> list[View]:
        return [v for v in self.views if v.is_clear]

    @property
    def embedding(self) -> np.ndarray:
        """Average of the clear views, the most frontal counting most. Falls back to all views."""
        views = self.clear or self.views
        total = sum(v.embedding * max(0.1, 1 - v.turn) for v in views)
        return (total / max(float(np.linalg.norm(total)), 1e-10)).astype(np.float32)


def build_tracks(images: list[list[View]]) -> list[Track]:
    """``images`` holds the views of each image, in time order."""
    tracks: list[Track] = []
    for views in images:
        recent = [t for t in tracks if views and views[0].time - t.views[-1].time <= MAX_GAP_SECONDS]
        fits = [[_could_be_same(track.views[-1], view) for view in views] for track in recent]
        for j, view in enumerate(views):
            matches = [i for i in range(len(recent)) if fits[i][j]]
            # When people pass each other it is unclear who is who, so start over instead of guessing.
            if len(matches) == 1 and sum(fits[matches[0]]) == 1:
                recent[matches[0]].views.append(view)
            else:
                tracks.append(Track([view]))
    return tracks


def _could_be_same(a: View, b: View) -> bool:
    small, large = sorted((max(a.width, 1.0), max(b.width, 1.0)))
    # Heads get narrower in profile, so compare heights for size but widths for distance.
    heights = sorted(max(1.0, float(v.box.bbox[3] - v.box.bbox[1])) for v in (a, b))
    if heights[1] / heights[0] > MAX_SIZE_RATIO:
        return False
    if np.linalg.norm(a.center - b.center) > MAX_MOVE * large:
        return False
    frontal = a.turn < FRONTAL_TURN and b.turn < FRONTAL_TURN and small >= MIN_CLEAR_WIDTH
    return not (frontal and float(a.embedding @ b.embedding) < DIFFERENT_PERSON_BELOW)
