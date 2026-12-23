"""FAISS cosine index keyed by string ids."""

from __future__ import annotations

import threading
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from .fileio import read_json, write_atomic, write_json


@dataclass(frozen=True)
class VectorHit:
    id: str
    score: float  # cosine similarity


class FaissStore:
    """Exact inner-product search over L2-normalized vectors, i.e. cosine similarity.

    FAISS only knows int64 ids, so a string id map is kept beside it. Saved as
    ``<path>.faiss`` plus ``<path>.ids.json``. Safe to use from several threads.
    """

    def __init__(self, dim: int):
        self.dim = dim
        self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
        self._to_int: dict[str, int] = {}
        self._to_str: dict[int, str] = {}
        self._next_id = 0
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return len(self._to_int)

    def __contains__(self, id: str) -> bool:
        return id in self._to_int

    @property
    def ids(self) -> list[str]:
        with self._lock:
            return list(self._to_int)

    def upsert(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        vectors = self._normalized(vectors)
        if len(ids) != len(vectors):
            raise ValueError(f"{len(ids)} ids for {len(vectors)} vectors")
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate ids in one upsert")
        if not ids:
            return
        with self._lock:
            self.remove(ids)
            int_ids = np.arange(self._next_id, self._next_id + len(ids), dtype=np.int64)
            self._index.add_with_ids(vectors, int_ids)
            self._next_id += len(ids)
            for id, int_id in zip(ids, int_ids.tolist()):
                self._to_int[id] = int_id
                self._to_str[int_id] = id

    def remove(self, ids: Collection[str]) -> int:
        with self._lock:
            present = [self._to_int.pop(id) for id in set(ids) if id in self._to_int]
            for int_id in present:
                del self._to_str[int_id]
            if present:
                self._index.remove_ids(np.asarray(present, dtype=np.int64))
            return len(present)

    def get(self, id: str) -> np.ndarray:
        with self._lock:
            return self._index.reconstruct(self._to_int[id])

    def search(
        self, vector: np.ndarray, top: int, allowed: Collection[str] | None = None
    ) -> list[VectorHit]:
        """Best matches, best first. ``allowed`` is applied inside FAISS, so filtering
        never costs results the way discarding hits afterwards would."""
        with self._lock:
            params = None
            limit = len(self)
            if allowed is not None:
                int_ids = [self._to_int[id] for id in set(allowed) if id in self._to_int]
                limit = len(int_ids)
                if limit:
                    selector = faiss.IDSelectorBatch(np.asarray(int_ids, dtype=np.int64))
                    params = faiss.SearchParameters(sel=selector)
            k = min(top, limit)
            if k <= 0:
                return []
            scores, found = self._index.search(self._normalized(vector), k, params=params)
            return [
                VectorHit(self._to_str[i], float(s)) for s, i in zip(scores[0], found[0].tolist()) if i != -1
            ]

    def save(self, path: Path) -> None:
        with self._lock:
            write_atomic(_index_file(path), lambda tmp: faiss.write_index(self._index, str(tmp)))
            write_json(_ids_file(path), {"next_id": self._next_id, "ids": self._to_int})

    @classmethod
    def load(cls, path: Path) -> FaissStore:
        index = faiss.read_index(str(_index_file(path)))
        meta = read_json(_ids_file(path), None)
        stored = set(faiss.vector_to_array(index.id_map).tolist())
        if meta is None or stored != set(meta["ids"].values()):
            raise ValueError(f"FAISS index and id map disagree at {path}; rebuild the index")
        store = cls(index.d)
        store._index = index
        store._to_int = meta["ids"]
        store._to_str = {v: k for k, v in meta["ids"].items()}
        store._next_id = meta["next_id"]
        return store

    @staticmethod
    def exists(path: Path) -> bool:
        return _index_file(path).exists()

    def _normalized(self, vectors: np.ndarray) -> np.ndarray:
        out = np.array(vectors, dtype=np.float32, ndmin=2, order="C")  # copy: normalize is in place
        if out.size == 0:
            return out.reshape(0, self.dim)
        if out.shape[1] != self.dim:
            raise ValueError(f"expected {self.dim}-d vectors, got {out.shape[1]}-d")
        faiss.normalize_L2(out)
        return out


def _index_file(path: Path) -> Path:
    return path.with_name(path.name + ".faiss")


def _ids_file(path: Path) -> Path:
    return path.with_name(path.name + ".ids.json")
