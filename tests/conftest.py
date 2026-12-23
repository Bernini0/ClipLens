import numpy as np
import pytest

from cliplens.app import ClipLens
from cliplens.config import FaceOptions, Paths, Settings
from cliplens.faces.people import FaceService, PendingFaces, PeopleDatabase

from test_rag import FakeModel


@pytest.fixture
def unit():
    """unit(i, noise, seed): a 512-d unit vector near basis axis i."""

    def make(axis, noise=0.0, seed=0, dim=512):
        v = np.zeros(dim, dtype=np.float32)
        v[axis] = 1
        n = np.random.default_rng(seed).normal(size=dim)
        v += noise * n / np.linalg.norm(n)
        return (v / np.linalg.norm(v)).astype(np.float32)

    return make


@pytest.fixture
def app(tmp_path):
    app = ClipLens(Settings(paths=Paths(tmp_path)))
    app.llm = FakeModel()
    faces = FaceService.__new__(FaceService)  # no ONNX weights needed
    faces.options = FaceOptions()
    faces.people = PeopleDatabase(tmp_path / "people", 512)
    faces.pending = PendingFaces(tmp_path / "pending_faces", 512)
    app.faces = faces
    return app
