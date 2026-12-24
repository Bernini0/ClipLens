import numpy as np
import pytest

from cliplens.faces.engine import FaceBox
from cliplens.faces.pose import problem


def face(nose=0.0, size=200, x=0):
    points = np.array([[70, 80], [130, 80], [100 + nose * 60, 110], [80, 150], [120, 150]], dtype=float)
    return FaceBox(np.array([x, 0, x + size, size], dtype=float), 0.9, points)


@pytest.mark.parametrize(
    ("nose", "pose", "message"),
    [
        (0.05, "straight", ""),
        (0.4, "straight", "Look straight"),
        (0.4, "left", ""),
        (-0.4, "right", ""),
        (0.1, "left", "a little more to your left"),
        (0.4, "right", "other side"),
        (-1.5, "right", "Turn back"),
    ],
)
def test_direction(nose, pose, message):
    found = problem([face(nose)], pose)
    assert message in found and bool(found) == bool(message)


def test_who_is_in_the_picture():
    assert "No face" in problem([], "straight")
    assert "More than one" in problem([face(), face(x=300)], "straight")
    assert problem([face(), face(size=50)], "straight") == ""
    assert "closer" in problem([face(size=60)], "straight")
    with pytest.raises(ValueError):
        problem([face()], "up")
