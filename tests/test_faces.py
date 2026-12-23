import numpy as np
import pytest

from cliplens.config import SummarizeOptions
from cliplens.faces.engine import ALIGN_TEMPLATE, align, crop_face, non_max_suppression
from cliplens.faces.people import PendingFaces, PeopleDatabase
from cliplens.faces.resolver import Observation, resolve_identities
from cliplens.models import UnknownFace

OPTIONS = SummarizeOptions()


def names(observations):
    resolve_identities(observations, OPTIONS)
    return [o.resolved_name for o in observations]


def test_late_recognition_names_earlier_frames(unit):
    obs = [Observation(unit(0, 0.3, i), i) for i in range(3)]
    obs[2].db_name, obs[2].db_similarity = "Hasan", 0.6
    assert names(obs) == ["Hasan"] * 3


def test_strangers_are_numbered_by_first_appearance(unit):
    obs = [Observation(unit(5), 3), Observation(unit(9), 0), Observation(unit(5, 0.2), 4)]
    assert names(obs) == ["Unknown_2", "Unknown_1", "Unknown_2"]


def test_split_clusters_with_one_db_name_are_joined(unit):
    obs = [Observation(unit(0), 0, "Ann", 0.7), Observation(unit(1), 1, "Ann", 0.5)]
    assert names(obs) == ["Ann", "Ann"]


def ann_and_bob(unit):
    return [Observation(unit(0), 0, "Ann", 0.9), Observation(unit(1), 0, "Bob", 0.9)]


def test_weak_match_joins_a_clearly_closest_person(unit):
    near_ann = Observation(unit(0) * 0.45 + unit(2) * 0.89, 1)
    assert names([*ann_and_bob(unit), near_ann]) == ["Ann", "Bob", "Ann"]


def test_face_between_two_people_stays_unknown(unit):
    between = Observation(unit(0) * 0.45 + unit(1) * 0.45 + unit(3) * 0.77, 1)
    assert names([*ann_and_bob(unit), between]) == ["Ann", "Bob", "Unknown_1"]


def test_resolver_accepts_no_faces():
    resolve_identities([], OPTIONS)


def test_people_persist_and_match(unit, tmp_path):
    db = PeopleDatabase(tmp_path, 512)
    assert db.match(unit(0), 0.4) == ("Unknown", 0.0)
    db.add("Mary Ann", np.stack([unit(0), unit(1)]))
    assert db.add("mary  ann", unit(2)) == "Mary Ann"
    db = PeopleDatabase(tmp_path, 512)
    assert db.names() == {"Mary Ann": 3}
    assert db.match(unit(1, 0.2), 0.4)[0] == "Mary Ann"
    assert db.match(unit(7), 0.4)[0] == "Unknown"
    assert db.remove("MARY ANN") == 3
    assert PeopleDatabase(tmp_path, 512).names() == {}


@pytest.mark.parametrize("bad", ["", "  ", "../x", "Unknown", "unknown_1"])
def test_bad_names_are_rejected(bad, unit, tmp_path):
    with pytest.raises(ValueError):
        PeopleDatabase(tmp_path, 512).add(bad, unit(0))


def test_pending_faces_lifecycle(unit, tmp_path):
    crop = np.zeros((8, 8, 3), np.uint8)
    pending = PendingFaces(tmp_path, 512)
    first, twin, other = pending.add(
        "clip1",
        [UnknownFace("Unknown_1", e, crop, 1.0) for e in (unit(0), unit(0, 0.3), unit(4))],
    )
    pending = PendingFaces(tmp_path, 512)
    assert {r.id for r in pending.similar(unit(0), 0.55)} == {first.id, twin.id}
    assert pending.remove([first.id]) == 1
    assert not (tmp_path / "crops" / f"{first.id}.jpg").exists()
    with pytest.raises(KeyError):
        pending.get(first.id)
    assert pending.remove_clip("clip1") == 2
    assert PendingFaces(tmp_path, 512).list() == []


def test_nms_keeps_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float)
    assert non_max_suppression(boxes, np.array([0.6, 0.9, 0.7])) == [1, 2]


def test_align_undoes_scale_and_shift():
    image = np.zeros((400, 400, 3), np.uint8)
    landmarks = ALIGN_TEMPLATE * 2 + 50
    x, y = landmarks[2].astype(int)
    image[y - 3 : y + 4, x - 3 : x + 4] = 255
    out = align(image, landmarks)
    nx, ny = ALIGN_TEMPLATE[2].astype(int)
    assert out.shape == (112, 112, 3) and out[ny, nx].min() > 200


def test_crop_is_clamped_to_the_image():
    assert crop_face(np.zeros((20, 20, 3), np.uint8), np.array([-5, -5, 30, 30])).shape == (20, 20, 3)
