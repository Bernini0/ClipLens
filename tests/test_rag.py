import json
import zlib
from datetime import datetime

import numpy as np
import pytest

from cliplens.config import SearchOptions
from cliplens.models import Clip
from cliplens.rag.answer import NO_RESULTS, cited_clips, compose_answer
from cliplens.rag.bm25 import Bm25Index, reciprocal_rank_fusion, tokenize
from cliplens.rag.filters import Filters, extract_filters, has_time_signal, ids_in_query
from cliplens.rag.indexer import ClipIndex, composite_text, enrich
from cliplens.rag.searcher import ClipSearcher


class FakeModel:
    """Bag-of-words embeddings, scripted chat."""

    embedding_model = "fake"

    def __init__(self, *answers):
        self.answers, self.prompts, self.embedded = list(answers), [], 0

    def problems(self):
        return []

    def embed(self, texts, *, kind="document"):
        self.embedded += len(texts)
        out = np.full((len(texts), 256), 1e-3, np.float32)
        for row, text in zip(out, texts):
            for token in tokenize(text):
                row[zlib.crc32(token.encode()) % 256] += 1
        return out

    def chat(self, prompt, **_):
        self.prompts.append(prompt)
        return self.answers.pop(0)


def clip(id, summary, day="05", **kw):
    return Clip(id, summary, timestamp_start=f"2026-03-{day}T10:00:00", timestamp_end=f"2026-03-{day}T10:01:00", **kw)


CLIPS = [
    clip("cam1_a", "A courier leaves a parcel", room_id="Front_Door", tags=["courier"]),
    clip("cam2_b", "Alice walks a dog", day="06", room_id="garage", known_persons=["Alice"], tags=["alice", "dog"]),
    clip("cam1_c", "A van parks", day="07", room_id="driveway", tags=["van"]),
]


@pytest.fixture
def index(tmp_path):
    i = ClipIndex(tmp_path, FakeModel(), 0.6)
    i.update(CLIPS)
    return i


def test_bm25_ranks_rare_terms_and_skips_misses():
    index = Bm25Index({"a": "dog dog park", "b": "dog cat", "c": "cat"})
    assert [id for id, _ in index.search("dog")] == ["a", "b"]
    assert index.search("zebra") == []
    assert Bm25Index({}).search("dog") == []


def test_fusion_rewards_agreement():
    fused = reciprocal_rank_fusion([(["a", "b"], 1), (["b", "c"], 1)], 60)
    assert fused[0][0] == "b"
    assert reciprocal_rank_fusion([(["a"], 1), (["b"], 0.1)], 60)[0][0] == "a"


def test_enrich_and_composite():
    c = enrich(CLIPS[0])
    assert (c.camera_id, c.room_id, c.room_tags, c.date) == ("cam1", "front_door", ["front door"], "2026-03-05")
    text = composite_text(enrich(CLIPS[1]))
    assert "Categories: animal" in text and "named person" in text


def test_update_is_incremental_and_persistent(index, tmp_path):
    model = FakeModel()
    reopened = ClipIndex(tmp_path, model, 0.6)
    assert not reopened.is_stale(CLIPS)
    assert reopened.clips["cam1_a"].tags == ["delivery person"]
    changed = [CLIPS[0], clip("cam2_b", "Bob walks a cat"), clip("cam3_d", "Rain")]
    assert reopened.is_stale(changed)
    update = reopened.update(changed)
    assert (update.embedded, update.removed, update.total) == (2, 1, 3)
    assert model.embedded == 2
    assert set(ClipIndex(tmp_path, FakeModel(), 0.6).vectors.ids) == {"cam1_a", "cam2_b", "cam3_d"}


def test_index_from_another_embedding_model_is_rebuilt(index, tmp_path):
    other = FakeModel()
    other.embedding_model = "other"
    reopened = ClipIndex(tmp_path, other, 0.6)
    assert reopened.vectors is None and reopened.is_stale(CLIPS)
    assert reopened.update(CLIPS).embedded == 3


def test_removing_every_clip(index, tmp_path):
    index.update([])
    assert ClipIndex(tmp_path, FakeModel(), 0.6).clips == {}


def test_duplicate_ids_are_rejected(index):
    with pytest.raises(ValueError, match="unique"):
        index.update([CLIPS[0], CLIPS[0]])


def test_ids_in_query():
    known = {"cam1", "cam12", "front_door", "hall", ""}
    assert ids_in_query("Who came to the front door on Cam 1?", known) == ["cam1", "front_door"]
    assert ids_in_query("a challenge near camera", known) == []


@pytest.mark.parametrize(
    "query, expected",
    [
        ("who came yesterday", True), ("cars after 5pm", True), ("last 3 days", True),
        ("on 2026-03-06", True), ("two days ago", True), ("last night", True), ("events in march", True),
        ("person at the door", False), ("man sat on sofa", False), ("people from the van", False),
        ("who may enter", False), ("person walking at night", False),
    ],
)  # fmt: skip
def test_time_signal(query, expected):
    assert has_time_signal(query) is expected


def test_time_filter_is_only_asked_for_when_needed():
    model = FakeModel(json.dumps({"time_after": "2026-03-06", "time_before": "2026-03-06"}))
    clips = [enrich(c) for c in CLIPS]
    assert extract_filters("dogs at the garage", clips, model, 100).rooms == ["garage"]
    assert model.prompts == []
    now = datetime(2026, 3, 7, 9).astimezone()
    filters = extract_filters("what happened yesterday", clips, model, 100, now)
    assert "Friday 2026-03-06 (yesterday)" in model.prompts[0]
    assert [c.clip_id for c in clips if filters.matches(c)] == ["cam2_b"]


@pytest.mark.parametrize("raw", ["oops", "[]", '{"time_after": 5}', '{"time_after": "2026-03-09", "time_before": "2026-03-01"}'])
def test_bad_time_answers_are_ignored(raw):
    assert not extract_filters("yesterday", [], FakeModel(raw), 100)


def test_clip_without_time_fails_time_filter():
    assert not Filters(after=datetime(2026, 1, 1).astimezone()).matches(Clip("x"))


def test_search_end_to_end(index):
    model = FakeModel("puppy hound", "Alice walks a dog [cam2_b]. Fake [cam9_z].")
    result = ClipSearcher(index, model, model, SearchOptions(top_k=2)).search("dog")
    assert result.expanded_query == "dog puppy hound"
    assert result.hits[0].clip.clip_id == "cam2_b"
    assert (result.hits[0].vector_rank, result.hits[0].bm25_rank) == (0, 0)
    assert result.cited_clip_ids == ["cam2_b"]


def test_room_filter_limits_hits_and_skips_rewrite(index):
    model = FakeModel("answer")
    result = ClipSearcher(index, model, model, SearchOptions()).search("dog in the driveway")
    assert [h.clip.clip_id for h in result.hits] == ["cam1_c"]
    assert len(model.prompts) == 1


def test_time_range_without_clips_finds_nothing(index):
    model = FakeModel('{"time_after": "2020-01-01", "time_before": "2020-01-02"}')
    result = ClipSearcher(index, model, model, SearchOptions()).search("dogs on 2020-01-01")
    assert (result.hits, result.answer) == ([], NO_RESULTS)


def test_empty_index_and_query(tmp_path, index):
    model = FakeModel()
    empty = ClipSearcher(ClipIndex(tmp_path / "none", model, 0.6), model, model, SearchOptions())
    assert empty.search("dog").answer == NO_RESULTS
    assert ClipSearcher(index, model, model, SearchOptions()).search("  ").hits == []


def test_dated_overview_must_cover_every_clip():
    model = FakeModel("x", "x")
    compose_answer("what happened yesterday?", CLIPS, model, 100, 0)
    compose_answer("did a dog bark?", CLIPS, model, 100, 0)
    assert "EVERY clip; do not omit" in model.prompts[0] and NO_RESULTS not in model.prompts[0]
    assert NO_RESULTS in model.prompts[1]


def test_citations_accept_grouped_ids():
    assert cited_clips("x [cam1_a, cam1_c] y [cam1_a]", CLIPS) == ["cam1_a", "cam1_c"]
