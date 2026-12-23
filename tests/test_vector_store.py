import numpy as np
import pytest

from cliplens.vector_store import FaissStore


@pytest.fixture
def store():
    s = FaissStore(3)
    s.upsert(["x", "y", "xy"], np.array([[2, 0, 0], [0, 5, 0], [1, 1, 0]], dtype=np.float32))
    return s


def test_search_is_cosine_ordered(store):
    hits = store.search(np.array([10, 0, 0]), 3)
    assert [h.id for h in hits] == ["x", "xy", "y"]
    assert hits[0].score == pytest.approx(1.0)
    assert hits[1].score == pytest.approx(0.7071, abs=1e-3)


def test_filter_reaches_past_better_hits_outside_it(store):
    assert [h.id for h in store.search(np.array([1, 0, 0]), 1, allowed={"y"})] == ["y"]
    assert store.search(np.array([1, 0, 0]), 1, allowed=set()) == []
    assert store.search(np.array([1, 0, 0]), 1, allowed={"missing"}) == []


def test_upsert_replaces(store):
    store.upsert(["x"], np.array([[0, 0, 1]]))
    assert len(store) == 3
    assert store.search(np.array([0, 0, 1]), 1)[0].id == "x"


def test_remove(store):
    assert store.remove(["x", "missing"]) == 1
    assert "x" not in store
    assert "x" not in [h.id for h in store.search(np.array([1, 0, 0]), 5)]


def test_round_trip_keeps_ids_unique_after_removal(store, tmp_path):
    store.remove(["xy"])
    store.save(tmp_path / "v")
    loaded = FaissStore.load(tmp_path / "v")
    loaded.upsert(["new"], np.array([[0, 0, 1]]))
    assert sorted(loaded.ids) == ["new", "x", "y"]
    assert loaded.search(np.array([0, 1, 0]), 1)[0].id == "y"


def test_load_rejects_mismatched_files(store, tmp_path):
    store.save(tmp_path / "v")
    (tmp_path / "v.ids.json").write_text('{"next_id": 1, "ids": {"x": 0}}')
    with pytest.raises(ValueError, match="disagree"):
        FaissStore.load(tmp_path / "v")


def test_input_is_not_mutated_and_dims_are_checked(store):
    v = np.array([[3, 0, 0]], dtype=np.float32)
    store.search(v, 1)
    assert v[0, 0] == 3
    with pytest.raises(ValueError, match="3-d"):
        store.search(np.ones(4), 1)
