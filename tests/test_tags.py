import numpy as np

from cliplens.tags.normalizer import TagSnapper, normalize_tags
from cliplens.tags.taxonomy import default_taxonomy

T = default_taxonomy()


def test_canonical_handles_aliases_and_plurals():
    assert T.canonical("courier") == "delivery person"
    assert T.canonical("trucks") == "truck"
    assert T.canonical("spaceship") is None


def test_canonical_names_win_over_aliases():
    assert all(T.canonical(tag) == tag for tag in T.tags)


def test_people_survive_and_duplicates_collapse():
    out = normalize_tags(["Courier", "Alice", "delivery man", "hoverboard"], ["Alice"], T)
    assert out.people == ["alice"]
    assert out.canonical == ["delivery person"]
    assert out.off_vocabulary == ["hoverboard"]
    assert out.merged()[0] == "alice"


def test_snapper_respects_threshold():
    class Fake:
        embedding_model = "fake"

        def embed(self, texts, *, kind="document"):
            dim = len(T.tags) + 1
            rows = []
            for t in texts:
                v = np.zeros(dim, np.float32)
                v[T.tags.index("dog") if t in ("dog", "hound") else T.tags.index(t) if t in T.tags else -1] = 1
                rows.append(v)
            return np.stack(rows)

    assert TagSnapper(T, Fake(), 0.6).snap(["hound", "quasar"]) == {"hound": "dog", "quasar": None}
