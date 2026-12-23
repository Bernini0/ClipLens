import subprocess

import cv2
import numpy as np
import pytest

from cliplens.media import MediaCache
from cliplens.models import Clip


@pytest.fixture
def avi(tmp_path):
    path = tmp_path / "a.avi"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=801x601:d=1:r=5", "-c:v", "mjpeg", str(path)],
        check=True,
    )
    return Clip("../odd id", video_path=str(path))


def test_avi_gets_a_thumbnail_and_an_mp4_copy(avi, tmp_path):
    cache = MediaCache(tmp_path / "cache")
    assert cv2.imread(str(cache.thumbnail(avi))).shape[1] == 640
    copy = cache.playable(avi)
    assert copy.suffix == ".mp4" and copy.parent == tmp_path / "cache"
    written = copy.stat().st_mtime_ns
    assert cache.playable(avi).stat().st_mtime_ns == written
    cache.forget(avi)
    assert list((tmp_path / "cache").iterdir()) == []


def test_images_and_missing_or_foreign_files(tmp_path):
    cache = MediaCache(tmp_path / "cache")
    image = tmp_path / "i.png"
    cv2.imwrite(str(image), np.zeros((10, 20, 3), np.uint8))
    clip = Clip("i", video_path=str(image))
    assert (cache.kind(clip), cache.playable(clip)) == ("image", image)
    assert cache.thumbnail(clip).exists()
    secret = tmp_path / "secret.txt"
    secret.write_text("x")
    for path in ("", str(tmp_path / "gone.mp4"), str(secret)):
        assert cache.playable(Clip("x", video_path=path)) is None
        assert cache.thumbnail(Clip("x", video_path=path)) is None
