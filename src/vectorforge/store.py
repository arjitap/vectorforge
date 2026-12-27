"""Contiguous float32 vector storage with unique IDs, metadata, and soft deletion."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

VectorID = str | int


class VectorStore:
    """Stores high-dimensional vectors in a contiguous float32 array.

    Deleted entries are marked with a tombstone flag rather than shifted out of the
    array, keeping internal slot indices stable for downstream indexes (IVF, HNSW).
    """

    def __init__(self, dim: int, initial_capacity: int = 1024) -> None:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"dim must be a positive integer, got {dim!r}.")
        if (
            isinstance(initial_capacity, bool)
            or not isinstance(initial_capacity, int)
            or initial_capacity <= 0
        ):
            raise ValueError(
                f"initial_capacity must be a positive integer, got {initial_capacity!r}."
            )

        self._dim: int = dim
        self._capacity: int = initial_capacity
        self._size: int = 0
        self._active_count: int = 0

        self._vectors: np.ndarray = np.empty((self._capacity, self._dim), dtype=np.float32)
        self._alive: np.ndarray = np.zeros(self._capacity, dtype=bool)
        self._ids: list[VectorID] = []
        self._metadata: list[dict[str, Any] | None] = []
        self._id_to_idx: dict[VectorID, int] = {}

    @property
    def dim(self) -> int:
        """Return the fixed dimensionality of vectors in this store."""
        return self._dim

    @property
    def capacity(self) -> int:
        """Return the currently allocated number of vector slots."""
        return self._capacity

    @property
    def total_slots(self) -> int:
        """Return total used slots, including soft-deleted tombstones."""
        return self._size

    @property
    def deleted_count(self) -> int:
        """Return the number of soft-deleted vectors awaiting compaction."""
        return self._size - self._active_count

    @property
    def vectors(self) -> np.ndarray:
        """Return a read-only view of stored vectors (shape: total_slots, dim)."""
        view = self._vectors[: self._size]
        view.setflags(write=False)
        return view

    @property
    def alive_mask(self) -> np.ndarray:
        """Return a read-only boolean mask marking active (non-deleted) slots."""
        view = self._alive[: self._size]
        view.setflags(write=False)
        return view

    def __len__(self) -> int:
        """Return the number of active (non-deleted) vectors."""
        return self._active_count

    def __contains__(self, vector_id: object) -> bool:
        """Return True if an active vector exists with the given ID."""
        if isinstance(vector_id, bool) or not isinstance(vector_id, str | int):
            return False
        return vector_id in self._id_to_idx

    def _validate_id(self, vector_id: VectorID) -> None:
        if isinstance(vector_id, bool) or not isinstance(vector_id, str | int):
            raise TypeError(f"vector_id must be str or int, got {type(vector_id).__name__}.")

    def _ensure_capacity(self, required_size: int) -> None:
        if required_size <= self._capacity:
            return

        new_capacity = self._capacity
        while new_capacity < required_size:
            new_capacity *= 2

        new_vectors = np.empty((new_capacity, self._dim), dtype=np.float32)
        new_vectors[: self._size] = self._vectors[: self._size]
        self._vectors = new_vectors

        new_alive = np.zeros(new_capacity, dtype=bool)
        new_alive[: self._size] = self._alive[: self._size]
        self._alive = new_alive

        self._capacity = new_capacity

    def _get_active_index(self, vector_id: VectorID) -> int:
        if isinstance(vector_id, bool) or vector_id not in self._id_to_idx:
            raise KeyError(f"Vector ID {vector_id!r} not found.")
        return self._id_to_idx[vector_id]

    def add(
        self,
        vector_id: VectorID,
        vector: Sequence[float] | np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Insert a single vector and return its internal slot index."""
        self._validate_id(vector_id)
        if vector_id in self._id_to_idx:
            raise ValueError(f"Duplicate vector ID: {vector_id!r}.")

        arr = np.asarray(vector, dtype=np.float32)
        if arr.shape != (self._dim,):
            raise ValueError(f"Expected vector of shape ({self._dim},), got {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Vector contains NaN or infinite values.")

        self._ensure_capacity(self._size + 1)

        idx = self._size
        self._vectors[idx] = arr
        self._alive[idx] = True
        self._ids.append(vector_id)
        self._metadata.append(dict(metadata) if metadata is not None else None)
        self._id_to_idx[vector_id] = idx
        self._size += 1
        self._active_count += 1
        return idx

    def add_batch(
        self,
        vector_ids: Sequence[VectorID],
        vectors: Sequence[Sequence[float]] | np.ndarray,
        metadata: Sequence[dict[str, Any] | None] | None = None,
    ) -> list[int]:
        """Insert multiple vectors atomically and return their internal slot indices."""
        count = len(vector_ids)
        if count == 0:
            return []

        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim != 2 or arr.shape != (count, self._dim):
            raise ValueError(
                f"Expected vectors of shape ({count}, {self._dim}), got {arr.shape}."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Batch contains NaN or infinite values.")
        if metadata is not None and len(metadata) != count:
            raise ValueError(
                f"metadata length ({len(metadata)}) must match vector_ids length ({count})."
            )

        seen: set[VectorID] = set()
        for vector_id in vector_ids:
            self._validate_id(vector_id)
            if vector_id in self._id_to_idx or vector_id in seen:
                raise ValueError(f"Duplicate vector ID: {vector_id!r}.")
            seen.add(vector_id)

        start = self._size
        end = start + count
        self._ensure_capacity(end)

        self._vectors[start:end] = arr
        self._alive[start:end] = True
        self._ids.extend(vector_ids)

        if metadata is None:
            self._metadata.extend([None] * count)
        else:
            self._metadata.extend(dict(item) if item is not None else None for item in metadata)

        assigned_indices = list(range(start, end))
        for offset, vector_id in enumerate(vector_ids):
            self._id_to_idx[vector_id] = start + offset

        self._size = end
        self._active_count += count
        return assigned_indices

    def delete(self, vector_id: VectorID) -> int:
        """Soft-delete a vector by ID and return its tombstoned slot index."""
        idx = self._get_active_index(vector_id)
        self._alive[idx] = False
        self._metadata[idx] = None
        del self._id_to_idx[vector_id]
        self._active_count -= 1
        return idx

    def get_index(self, vector_id: VectorID) -> int:
        """Return the internal slot index for an active vector ID."""
        return self._get_active_index(vector_id)

    def get_id(self, idx: int) -> VectorID:
        """Return the external vector ID stored at an internal slot index."""
        if idx < 0 or idx >= self._size:
            raise IndexError(f"Slot index {idx} out of range for size {self._size}.")
        return self._ids[idx]

    def is_alive(self, idx: int) -> bool:
        """Return True if the given slot index holds an active vector."""
        if idx < 0 or idx >= self._size:
            raise IndexError(f"Slot index {idx} out of range for size {self._size}.")
        return bool(self._alive[idx])

    def get_vector(self, vector_id: VectorID) -> np.ndarray:
        """Return a copy of the vector for an active ID."""
        idx = self._get_active_index(vector_id)
        return self._vectors[idx].copy()

    def get_vector_by_index(self, idx: int) -> np.ndarray:
        """Return a copy of the vector stored at an internal slot index."""
        if idx < 0 or idx >= self._size:
            raise IndexError(f"Slot index {idx} out of range for size {self._size}.")
        return self._vectors[idx].copy()

    def get_metadata(self, vector_id: VectorID) -> dict[str, Any] | None:
        """Return a copy of the metadata for an active ID, or None if unset."""
        idx = self._get_active_index(vector_id)
        meta = self._metadata[idx]
        return dict(meta) if meta is not None else None

    def get_metadata_by_index(self, idx: int) -> dict[str, Any] | None:
        """Return a copy of the metadata stored at an internal slot index."""
        if idx < 0 or idx >= self._size:
            raise IndexError(f"Slot index {idx} out of range for size {self._size}.")
        meta = self._metadata[idx]
        return dict(meta) if meta is not None else None

    def active_indices(self) -> np.ndarray:
        """Return a 1D array of internal slot indices for all active vectors."""
        return np.flatnonzero(self._alive[: self._size])
