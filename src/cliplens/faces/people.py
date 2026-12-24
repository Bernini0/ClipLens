"""Known people, and unknown faces waiting for a name. Both are backed by FAISS."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ..config import FaceOptions
from ..fileio import read_json, write_json
from ..models import UNKNOWN, UNKNOWN_PREFIX, UnknownFace
from ..vector_store import FaissStore
from . import pose as poses
from .engine import FaceEngine, crop_face


class PeopleDatabase:
    """Several face vectors per person. Vector ids are ``<name>/<uuid>``."""

    def __init__(self, directory: Path, dim: int):
        self._path = directory / "faces"
        self._thumbs = directory / "thumbnails"
        self._store = FaissStore.load(self._path) if FaissStore.exists(self._path) else FaissStore(dim)

    def names(self) -> dict[str, int]:
        """Person name to number of enrolled faces."""
        counts: dict[str, int] = {}
        for id in self._store.ids:
            counts[_person(id)] = counts.get(_person(id), 0) + 1
        return dict(sorted(counts.items()))

    def add(self, name: str, embeddings: np.ndarray, thumbnail: np.ndarray | None = None) -> str:
        """Enroll faces. Returns the stored name, reusing the existing spelling if there is one."""
        name = self._canonical(name)
        vectors = np.atleast_2d(embeddings)
        self._store.upsert([f"{name}/{uuid.uuid4().hex}" for _ in vectors], vectors)
        self._store.save(self._path)
        target = self._thumbs / f"{name}.jpg"
        if thumbnail is not None and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(target), thumbnail)
        return name

    def thumbnail(self, name: str) -> Path | None:
        path = self._thumbs / f"{name}.jpg"
        return path if name in self.names() and path.is_file() else None

    def remove(self, name: str) -> int:
        wanted = name.strip().casefold()
        ids = [id for id in self._store.ids if _person(id).casefold() == wanted]
        if not ids:
            return 0
        stored = _person(ids[0])
        self._store.remove(ids)
        self._store.save(self._path)
        (self._thumbs / f"{stored}.jpg").unlink(missing_ok=True)
        return len(ids)

    def match(self, embedding: np.ndarray, threshold: float) -> tuple[str, float]:
        hits = self._store.search(embedding, 1)
        if not hits:
            return UNKNOWN, 0.0
        best = hits[0]
        return (_person(best.id) if best.score > threshold else UNKNOWN), best.score

    def _canonical(self, name: str) -> str:
        name = " ".join(name.split())
        if not name or name.startswith(".") or any(c in name for c in "/\\"):
            raise ValueError(f"Invalid person name: {name!r}")
        if name.casefold() == UNKNOWN.casefold() or name.casefold().startswith(UNKNOWN_PREFIX.casefold()):
            raise ValueError(f"{name!r} is reserved for unrecognized faces")
        return next((n for n in self.names() if n.casefold() == name.casefold()), name)


def _person(vector_id: str) -> str:
    return vector_id.rsplit("/", 1)[0]


@dataclass
class PendingFace:
    id: str
    label: str
    clip_id: str
    crop_path: str
    timestamp: float
    detected_at: str


class PendingFaces:
    """Unknown faces captured from clips, kept until someone names or deletes them."""

    def __init__(self, directory: Path, dim: int):
        self._dir = directory
        self._path = directory / "pending"
        self._records_path = directory / "pending.json"
        self._store = FaissStore.load(self._path) if FaissStore.exists(self._path) else FaissStore(dim)
        self._records = {
            r["id"]: PendingFace(**r) for r in read_json(self._records_path, []) if r["id"] in self._store
        }

    def add(self, clip_id: str, faces: list[UnknownFace]) -> list[PendingFace]:
        added = []
        for face in faces:
            id = uuid.uuid4().hex[:12]
            crop_path = self._dir / "crops" / f"{id}.jpg"
            crop_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(crop_path), face.crop)
            record = PendingFace(
                id, face.label, clip_id, str(crop_path), face.timestamp,
                datetime.now().astimezone().isoformat(timespec="seconds"),
            )  # fmt: skip
            self._store.upsert([id], face.embedding)
            self._records[id] = record
            added.append(record)
        if added:
            self._save()
        return added

    @staticmethod
    def exists(directory: Path) -> bool:
        return FaissStore.exists(directory / "pending")

    def list(self) -> list[PendingFace]:
        return sorted(self._records.values(), key=lambda r: r.detected_at, reverse=True)

    def get(self, id: str) -> tuple[PendingFace, np.ndarray]:
        if id not in self._records:
            raise KeyError(f"No pending face with id {id}")
        return self._records[id], self._store.get(id)

    def similar(self, embedding: np.ndarray, threshold: float) -> list[PendingFace]:
        hits = self._store.search(embedding, len(self._store))
        return [self._records[h.id] for h in hits if h.score >= threshold and h.id in self._records]

    def remove(self, ids: list[str]) -> int:
        removed = [self._records.pop(id) for id in ids if id in self._records]
        self._store.remove([r.id for r in removed])
        if removed:
            self._save()
        for record in removed:
            Path(record.crop_path).unlink(missing_ok=True)
        return len(removed)

    def remove_clip(self, clip_id: str) -> int:
        return self.remove([r.id for r in self._records.values() if r.clip_id == clip_id])

    def _save(self) -> None:
        self._store.save(self._path)
        write_json(self._records_path, [asdict(r) for r in self._records.values()])


class FaceService:
    """Recognition, enrollment and naming on top of the engine and both databases."""

    def __init__(self, options: FaceOptions, people_dir: Path, pending_dir: Path):
        self.options = options
        self.engine = FaceEngine(options)
        self.people = PeopleDatabase(people_dir, self.engine.embedding_size)
        self.pending = PendingFaces(pending_dir, self.engine.embedding_size)

    def photo_problem(self, photo: bytes, pose: str) -> str:
        """Why a photo is not usable for enrollment in this pose, or an empty string."""
        image = cv2.imdecode(np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR) if photo else None
        return poses.problem(self.engine.detect(image) if image is not None else [], pose)

    def enroll_images(self, name: str, paths: list[Path]) -> tuple[str, int, list[Path]]:
        """Enroll the largest face of each image. Returns name, faces added, images without a face."""
        embeddings, skipped, thumbnail = [], [], None
        for path in paths:
            image = cv2.imread(str(path))
            faces = self.engine.detect(image) if image is not None else []
            if not faces:
                skipped.append(path)
                continue
            face = max(faces, key=lambda f: f.area)
            embeddings.append(self.engine.embed(image, face))
            if thumbnail is None:
                thumbnail = crop_face(image, face.bbox, padding=0.5)
        if not embeddings:
            raise ValueError("No face found in the given images")
        return self.people.add(name, np.stack(embeddings), thumbnail), len(embeddings), skipped

    def name_pending(self, id: str, name: str) -> tuple[str, list[PendingFace]]:
        """Enroll a pending face, and resolve pending look-alikes along with it."""
        record, embedding = self.pending.get(id)
        name = self.people.add(name, embedding, cv2.imread(record.crop_path))
        resolved = self.pending.similar(embedding, self.options.pending_match_threshold)
        self.pending.remove([r.id for r in resolved])
        return name, resolved
