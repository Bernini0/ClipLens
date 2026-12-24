import numpy as np
import pytest

from cliplens.config import SummarizeOptions
from cliplens.faces.engine import FaceBox
from cliplens.faces.identify import _windows, identify_people
from cliplens.faces.tracker import View, build_tracks
from cliplens.models import Frame

PROFILE = 3.0


def view(time, x, embedding, turn=0.0, width=60, frame=None):
    points = np.array([[x + 20, 30], [x + 40, 30], [x + 30 + turn * 20, 40], [x + 20, 60], [x + 40, 60]], float)
    box = FaceBox(np.array([x, 0, x + width, 80], float), 0.9, points)
    return View(time, box, embedding, np.zeros((100, 800, 3), np.uint8), frame)


def test_a_moving_face_is_followed_and_identified_by_its_clear_views(unit):
    images = [[view(i / 10, 100 + 30 * i, unit(5, seed=i), PROFILE)] for i in range(4)]
    images += [[view(0.4, 220, unit(0))], []]
    (track,) = build_tracks(images)
    assert len(track.views) == 5 and len(track.clear) == 1
    assert track.embedding @ unit(0) == pytest.approx(1)


def test_gaps_jumps_and_other_people_start_a_new_track(unit):
    start = view(0, 100, unit(0))
    assert len(build_tracks([[start], [view(2.0, 100, unit(0))]])) == 2
    assert len(build_tracks([[start], [view(0.1, 400, unit(0))]])) == 2
    assert len(build_tracks([[start], [view(0.1, 100, unit(1))]])) == 2


def test_people_passing_each_other_are_not_mixed_up(unit):
    apart = [view(0, 100, unit(0), PROFILE), view(0, 300, unit(1), PROFILE)]
    close = [view(0.1, 180, unit(0), PROFILE), view(0.1, 210, unit(1), PROFILE)]
    after = [view(0.2, 200, unit(1), PROFILE), view(0.2, 190, unit(0), PROFILE)]
    tracks = build_tracks([apart, close, after])
    # Nothing is linked through the moment where both faces are close.
    assert max(len(t.views) for t in tracks) <= 2
    assert not any(t.views[0].time == 0 and t.views[-1].time == 0.2 for t in tracks)


class FakeEngine:
    """Returns the scripted views of image k, where k is stored in its first pixel."""

    def __init__(self, views):
        self.views = views

    def detect(self, image):
        return [v.box for v in self.views[int(image[0, 0, 0])]]

    def embed(self, image, box):
        return next(v.embedding for v in self.views[int(image[0, 0, 0])] if v.box is box)


def test_profiles_do_not_become_strangers(app, tmp_path, unit, monkeypatch):
    """One known person walks past: profile, facing the camera, profile, and a last isolated profile."""
    import cliplens.faces.identify as module

    app.faces.people.add("Ann", unit(0))
    script = [
        [view(0, 100, unit(7), PROFILE)],
        [view(0, 130, unit(0))],
        [view(0, 160, unit(8), PROFILE)],
        [view(0, 600, unit(9), PROFILE)],
        [view(0, 300, unit(3)), view(0, 700, unit(4), PROFILE)],
        [view(0, 310, unit(3))],
    ]
    app.faces.engine = FakeEngine(script)
    pictures = [np.full((100, 800, 3), k, np.uint8) for k in range(len(script))]
    monkeypatch.setattr(module.cv2, "imread", lambda path: pictures[int(path)])
    scan = [(0.1, pictures[1]), (5.1, pictures[5])]
    monkeypatch.setattr(module, "scan_video", lambda *a: iter(scan))
    video = tmp_path / "v.mp4"
    video.touch()
    frames = [Frame(i, t, "", str(k)) for i, (t, k) in enumerate([(0, 0), (0.2, 2), (1.5, 3), (5.0, 4)])]
    seen, strangers = identify_people(app.faces, video, frames, SummarizeOptions())
    assert [[f.name for f in frame.faces] for frame in frames] == [
        ["Ann"], ["Ann"], ["Unknown"], ["Unknown_1", "Unknown"],
    ]  # fmt: skip
    assert seen == ["Ann", "Unknown_1"] and [s.label for s in strangers] == ["Unknown_1"]


def test_scan_windows():
    assert _windows([1, 2, 10], 0.6) == [(0.4, 2.6), (9.4, 10.6)]
    assert _windows([0, 1], 0.2) == [(0, 0.2), (0.8, 1.2)]
