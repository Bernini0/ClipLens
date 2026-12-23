import numpy as np
import pytest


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
