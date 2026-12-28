"""Exact brute-force nearest-neighbour search with configurable Top-K retrieval."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from vectorforge.base import BaseIndex, MetadataFilter, SearchResult
from vectorforge.metrics import compute_distances
from vectorforge.store import VectorID


class BruteForceIndex(BaseIndex):
    """Exact linear-scan index used as the ground-truth baseline for Recall@K.

    Scores every eligible active vector against the query using vectorized NumPy
    operations and selects the top K matches via ``np.argpartition``.
    """

    def __init__(self, dim: int, metric: str = "cosine") -> None:
        super().__init__(dim=dim, metric=metric)
        self._norms: np.ndarray = np.empty(0, dtype=np.float32)
        self._norms_size: int = 0

    def add(
        self,
        vector_id: VectorID,
        vector: Sequence[float] | np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert a single vector into the store."""
        self._store.add(vector_id, vector, metadata=metadata)

    def add_batch(
        self,
        vector_ids: Sequence[VectorID],
        vectors: Sequence[Sequence[float]] | np.ndarray,
        metadata: Sequence[dict[str, Any] | None] | None = None,
    ) -> None:
        """Insert multiple vectors atomically into the store."""
        self._store.add_batch(vector_ids, vectors, metadata=metadata)

    def delete(self, vector_id: VectorID) -> None:
        """Soft-delete a vector by ID so it is excluded from future searches."""
        self._store.delete(vector_id)

    def _sync_norms(self) -> None:
        """Lazily compute and cache L2 row norms for newly added slots."""
        total = self._store.total_slots
        if self._norms_size == total:
            return

        if total > self._norms.shape[0]:
            new_capacity = max(self._norms.shape[0] * 2, total, 1024)
            resized = np.empty(new_capacity, dtype=np.float32)
            if self._norms_size > 0:
                resized[: self._norms_size] = self._norms[: self._norms_size]
            self._norms = resized

        new_vecs = self._store.vectors[self._norms_size : total]
        self._norms[self._norms_size : total] = np.sqrt(
            np.sum(new_vecs * new_vecs, axis=1), dtype=np.float32
        )
        self._norms_size = total

    def _select_candidates(
        self,
        filter_fn: MetadataFilter | None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Return candidate vectors, optional global slot indices, and optional norms.

        When no deletions or metadata filters are active, returns a zero-copy view
        directly over ``self._store.vectors`` to avoid duplicating the matrix per query.
        """
        total = self._store.total_slots
        use_fast_path = filter_fn is None and self._store.deleted_count == 0

        if use_fast_path:
            norms = self._norms[:total] if self._metric == "cosine" else None
            return self._store.vectors, None, norms

        active = self._store.active_indices()
        if filter_fn is not None:
            matched = [int(i) for i in active if self._matches_filter(int(i), filter_fn)]
            slot_indices = np.asarray(matched, dtype=np.int64)
        else:
            slot_indices = active

        if slot_indices.size == 0:
            empty = np.empty((0, self.dim), dtype=np.float32)
            return empty, slot_indices, None

        vectors = self._store.vectors[slot_indices]
        norms = self._norms[slot_indices] if self._metric == "cosine" else None
        return vectors, slot_indices, norms

    def search(
        self,
        query: Sequence[float] | np.ndarray,
        k: int = 10,
        filter_fn: MetadataFilter | None = None,
    ) -> list[SearchResult]:
        """Return up to k exact closest active vectors ordered best-first."""
        query_vec = self._validate_query(query)
        validated_k = self._validate_k(k)

        if len(self._store) == 0:
            return []

        if self._metric == "cosine":
            self._sync_norms()

        candidate_vecs, slot_indices, norms = self._select_candidates(filter_fn)
        num_candidates = candidate_vecs.shape[0]
        if num_candidates == 0:
            return []

        dists = compute_distances(
            candidate_vecs,
            query_vec,
            self._metric,
            matrix_norms=norms,
        )

        actual_k = min(validated_k, num_candidates)
        if actual_k == num_candidates:
            local_top = np.argsort(dists, kind="stable")
        else:
            partitioned = np.argpartition(dists, actual_k - 1)[:actual_k]
            order = np.argsort(dists[partitioned], kind="stable")
            local_top = partitioned[order]

        if slot_indices is None:
            top_slots = local_top
        else:
            top_slots = slot_indices[local_top]

        return self._format_results(query_vec, top_slots)
