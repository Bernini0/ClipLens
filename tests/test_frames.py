import subprocess

import pytest

from cliplens.config import SummarizeOptions
from cliplens.frames import FrameError, extract_frames, frame_budget, sampling_fps


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    """6 s, 1280x720, hard cut from red to blue at 3 s."""
    path = tmp_path_factory.mktemp("v") / "cut.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=1280x720:d=3:r=10",
         "-f", "lavfi", "-i", "color=blue:s=1280x720:d=3:r=10",
         "-filter_complex", "concat=n=2", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )  # fmt: skip
    return path


def test_budget_scales_with_length_and_scene_density():
    o = SummarizeOptions(min_frames=4, max_frames=64)
    assert frame_budget(10, 0, o) == 4
    assert frame_budget(600, 0, o) == 20
    assert frame_budget(600, 40, o) == 64
    assert frame_budget(0, 0, o) == 4


@pytest.mark.parametrize("duration", [5, 60, 600, 7200])
def test_long_videos_respect_max_frames(duration):
    o = SummarizeOptions()
    assert sampling_fps(duration, 0, o) * duration <= o.max_frames + 1e-6


def test_video_extraction(video, tmp_path):
    frames, duration = extract_frames(video, tmp_path, SummarizeOptions(fixed_fps=1))
    assert duration == pytest.approx(6, abs=0.2)
    assert [f.timestamp for f in frames] == [0, 1, 2, 3, 4, 5]
    assert [f.index for f in frames if f.scene_type == "transition"] == [3]
    assert frames[0].image_path != frames[0].full_image_path


def test_dynamic_extraction_stays_within_budget(video, tmp_path):
    frames, _ = extract_frames(video, tmp_path, SummarizeOptions(min_frames=5, max_frames=5))
    assert len(frames) == 5


def test_bad_inputs(tmp_path):
    with pytest.raises(FrameError, match="No such"):
        extract_frames(tmp_path / "x.mp4", tmp_path, SummarizeOptions())
    with pytest.raises(FrameError, match="No frames"):
        extract_frames(tmp_path, tmp_path, SummarizeOptions())
    broken = tmp_path / "b.mp4"
    broken.write_bytes(b"nope")
    with pytest.raises(FrameError, match="is damaged or is not a video"):
        extract_frames(broken, tmp_path, SummarizeOptions())
