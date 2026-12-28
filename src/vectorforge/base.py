"""Shared search result container and abstract index interface for VectorForge."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from vectorforge.metrics import Metric, compute_scores, validate_metric
from vectorforge.store import VectorID, VectorStore

MetadataFilter = Callable[[dict[str, Any]], bool]


@dataclass(frozen=True, slots=True)
class SearchResult:
    """Single nearest-neighbour match returned by any index.

    `score` is the raw metric value: higher is better for `cosine` and `dot`,
    while lower is better for `euclidean`.
    """

    id: VectorID
    score: float
    metadata: dict[str, Any] | None = None


class BaseIndex(ABC):
    """Common contract shared by Brute Force, IVF, and HNSW indexes.

    Owns the underlying VectorStore and shared validation/formatting helpers so
    every search algorithm exposes the exact same public API.
    """

    def __init__(self, dim: int, metric: str = "cosine") -> None:
        self._metric: Metric = validate_metric(metric)
        self._store: VectorStore = VectorStore(dim=dim)

    @property
    def dim(self) -> int:
        """Return the fixed vector dimensionality of this index."""
        return self._store.dim

    @property
    def metric(self) -> Metric:
        """Return the active similarity or distance metric name."""
        return self._metric

    @property
    def store(self) -> VectorStore:
        """Return the underlying VectorStore instance."""
        return self._store

    def __len__(self) -> int:
        """Return the number of active (non-deleted) vectors in the index."""
        return len(self._store)

    def __contains__(self, vector_id: object) -> bool:
        """Return True if an active vector exists with the given ID."""
        return vector_id in self._store

    def get_vector(self, vector_id: VectorID) -> np.ndarray:
        """Return a copy of the stored vector for an active ID."""
        return self._store.get_vector(vector_id)

    def get_metadata(self, vector_id: VectorID) -> dict[str, Any] | None:
        """Return a copy of the metadata for an active ID, or None if unset."""
        return self._store.get_metadata(vector_id)

    def build(self) -> None:
        """Optional hook to train or finalize index structures before querying."""

    def _validate_query(self, query: Sequence[float] | np.ndarray) -> np.ndarray:
        """Convert query to a validated 1D float32 array matching index dim."""
        vec = np.asarray(query, dtype=np.float32)
        if vec.shape != (self._store.dim,):
            raise ValueError(
                f"Expected query of shape ({self._store.dim},), got {vec.shape}."
            )
        if not np.all(np.isfinite(vec)):
            raise ValueError("Query vector contains NaN or infinite values.")
        return vec

    def _validate_k(self, k: int) -> int:
        """Ensure the requested Top-K count is a positive integer."""
        if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
            raise ValueError(f"k must be a positive integer, got {k!r}.")
        return k

    def _matches_filter(self, slot_idx: int, filter_fn: MetadataFilter | None) -> bool:
        """Return True if a slot satisfies the optional metadata filter."""
        if filter_fn is None:
            return True
        meta = self._store.get_metadata_by_index(slot_idx)
        return meta is not None and bool(filter_fn(meta))

    def _format_results(
        self,
        query: np.ndarray,
        slot_indices: Sequence[int] | np.ndarray,
    ) -> list[SearchResult]:
        """Wrap ordered slot indices into SearchResult objects with raw scores."""
        if len(slot_indices) == 0:
            return []

        idx_arr = np.asarray(slot_indices, dtype=np.int64)
        candidate_vectors = self._store.vectors[idx_arr]
        raw_scores = compute_scores(candidate_vectors, query, self._metric)

        return [
            SearchResult(
                id=self._store.get_id(idx),
                score=float(score),
                metadata=self._store.get_metadata_by_index(idx),
            )
            for idx, score in zip(idx_arr.tolist(), raw_scores.tolist(), strict=True)
        ]

    @abstractmethod
    def add(
        self,
        vector_id: VectorID,
        vector: Sequence[float] | np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Insert a single vector into the store and index structure."""

    @abstractmethod
    def add_batch(
        self,
        vector_ids: Sequence[VectorID],
        vectors: Sequence[Sequence[float]] | np.ndarray,
        metadata: Sequence[dict[str, Any] | None] | None = None,
    ) -> None:
        """Insert multiple vectors into the store and index structure."""

    @abstractmethod
    def delete(self, vector_id: VectorID) -> None:
        """Remove a vector by ID from active search results."""

    @abstractmethod
    def search(
        self,
        query: Sequence[float] | np.ndarray,
        k: int = 10,
        filter_fn: MetadataFilter | None = None,
    ) -> list[SearchResult]:
        """Return up to k closest matching vectors ordered best-first."""
