"""Whole-video identity resolution.

Every face in the clip is seen before any name is assigned, so someone the database only
recognizes late still gets named in earlier frames, and pose changes do not split one
stranger into many.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..config import SummarizeOptions
from ..models import UNKNOWN, UNKNOWN_PREFIX


@dataclass
class Observation:
    embedding: np.ndarray
    frame_index: int
    db_name: str = UNKNOWN
    db_similarity: float = 0.0
    resolved_name: str = UNKNOWN


@dataclass
class _Cluster:
    centroid: np.ndarray
    members: list[Observation]
    name: str | None = None

    def absorb(self, other: _Cluster) -> None:
        mine, theirs = len(self.members), len(other.members)
        self.centroid = (self.centroid * mine + other.centroid * theirs) / (mine + theirs)
        self.members += other.members
        self.name = self.name or other.name


def resolve_identities(observations: list[Observation], options: SummarizeOptions) -> None:
    """Set ``resolved_name`` on every observation."""
    clusters = [_Cluster(o.embedding.astype(np.float64), [o]) for o in observations]
    _merge_similar(clusters, options.unknown_cluster_threshold)
    for cluster in clusters:
        cluster.name = _strongest_db_name(cluster.members)
    clusters = _merge_same_name(clusters)
    # A database match is strong evidence, so strangers may join a named cluster at a looser
    # threshold than the one that fuses two strangers.
    _attract_unknowns(clusters, options.known_recovery_threshold, options.known_recovery_margin)

    clusters.sort(key=lambda c: min(m.frame_index for m in c.members))
    unknown_count = 0
    for cluster in clusters:
        if cluster.name is None:
            unknown_count += 1
            cluster.name = f"{UNKNOWN_PREFIX}{unknown_count}"
        for member in cluster.members:
            member.resolved_name = cluster.name


def _merge_similar(clusters: list[_Cluster], threshold: float) -> None:
    """Repeatedly fuse the closest pair until none is above ``threshold``."""
    while len(clusters) > 1:
        similarity = _cosine_matrix(clusters)
        similarity[np.tril_indices(len(clusters))] = -np.inf
        a, b = np.unravel_index(np.argmax(similarity), similarity.shape)
        if similarity[a, b] <= threshold:
            return
        clusters[a].absorb(clusters.pop(b))


def _merge_same_name(clusters: list[_Cluster]) -> list[_Cluster]:
    named: dict[str, _Cluster] = {}
    result = []
    for cluster in clusters:
        if cluster.name in named:
            named[cluster.name].absorb(cluster)
            continue
        if cluster.name:
            named[cluster.name] = cluster
        result.append(cluster)
    return result


def _attract_unknowns(clusters: list[_Cluster], threshold: float, margin: float) -> None:
    """Pull strangers into a clearly closest named cluster, repeating as centroids move."""
    changed = True
    while changed:
        changed = False
        for unknown in [c for c in clusters if c.name is None]:
            known = [c for c in clusters if c.name]
            if not known:
                return
            scores = [_cosine(unknown.centroid, k.centroid) for k in known]
            order = np.argsort(scores)[::-1]
            best = scores[order[0]]
            runner_up = scores[order[1]] if len(order) > 1 else -np.inf
            # The margin keeps a face that sits between two enrolled people out of both.
            if best >= threshold and best - runner_up >= margin:
                known[order[0]].absorb(unknown)
                clusters[:] = [c for c in clusters if c is not unknown]
                changed = True


def _strongest_db_name(members: list[Observation]) -> str | None:
    """Sum similarity per name so one strong match beats several weak ones."""
    totals: dict[str, float] = defaultdict(float)
    for m in members:
        if m.db_name != UNKNOWN:
            totals[m.db_name] += m.db_similarity
    return max(totals, key=totals.__getitem__) if totals else None


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def _cosine_matrix(clusters: list[_Cluster]) -> np.ndarray:
    m = np.stack([c.centroid for c in clusters])
    m = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)
    return m @ m.T
