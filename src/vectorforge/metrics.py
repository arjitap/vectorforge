"""Distance and similarity metrics implemented from scratch using NumPy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

Metric = Literal["cosine", "euclidean", "dot"]
VALID_METRICS: tuple[Metric, ...] = ("cosine", "euclidean", "dot")


def validate_metric(metric: str) -> Metric:
    """Validate and normalize a metric name."""
    normalized = metric.lower()
    if normalized == "cosine":
        return "cosine"
    if normalized == "euclidean":
        return "euclidean"
    if normalized == "dot":
        return "dot"
    valid = ", ".join(VALID_METRICS)
    raise ValueError(f"Unsupported metric {metric!r}. Choose one of: {valid}.")


def is_higher_better(metric: str) -> bool:
    """Return True if larger raw scores mean stronger similarity."""
    validated = validate_metric(metric)
    return validated in ("cosine", "dot")


def _as_1d_pair(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    vec_a = np.asarray(a, dtype=np.float32)
    vec_b = np.asarray(b, dtype=np.float32)
    if vec_a.ndim != 1 or vec_b.ndim != 1:
        raise ValueError(f"Expected 1D vectors, got shapes {vec_a.shape} and {vec_b.shape}.")
    if vec_a.shape != vec_b.shape:
        raise ValueError(
            f"Vector dimensions must match, got {vec_a.shape[0]} and {vec_b.shape[0]}."
        )
    return vec_a, vec_b


def _as_matrix_and_query(
    matrix: np.ndarray,
    query: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mat = np.asarray(matrix, dtype=np.float32)
    vec = np.asarray(query, dtype=np.float32)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {mat.shape}.")
    if vec.ndim != 1:
        raise ValueError(f"Expected 1D query vector, got shape {vec.shape}.")
    if mat.shape[1] != vec.shape[0]:
        raise ValueError(
            f"Dimension mismatch: matrix dim is {mat.shape[1]}, query dim is {vec.shape[0]}."
        )
    return mat, vec


def dot_product(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
) -> float:
    """Compute the dot product between two 1D vectors."""
    vec_a, vec_b = _as_1d_pair(a, b)
    return float(np.dot(vec_a, vec_b))


def euclidean_distance(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
) -> float:
    """Compute the Euclidean (L2) distance between two 1D vectors."""
    vec_a, vec_b = _as_1d_pair(a, b)
    diff = vec_a - vec_b
    return float(np.sqrt(np.dot(diff, diff)))


def cosine_similarity(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
) -> float:
    """Compute cosine similarity in [-1, 1] between two 1D vectors.

    Returns 0.0 if either vector has zero magnitude to avoid division by zero.
    """
    vec_a, vec_b = _as_1d_pair(a, b)
    norm_a = float(np.sqrt(np.dot(vec_a, vec_a)))
    norm_b = float(np.sqrt(np.dot(vec_b, vec_b)))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    score = (float(np.dot(vec_a, vec_b)) / norm_a) / norm_b
    return float(np.clip(score, -1.0, 1.0))


def normalize_vector(vector: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return a float32 unit vector; zero vectors remain all zeros."""
    vec = np.asarray(vector, dtype=np.float32)
    if vec.ndim != 1:
        raise ValueError(f"Expected 1D vector, got shape {vec.shape}.")
    norm = float(np.sqrt(np.dot(vec, vec)))
    if norm == 0.0:
        return np.zeros_like(vec)
    return vec / np.float32(norm)


def normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    """Return a float32 copy where each non-zero row has unit L2 length."""
    mat = np.asarray(matrix, dtype=np.float32)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {mat.shape}.")
    if mat.shape[0] == 0:
        return mat.copy()
    norms = np.sqrt(np.sum(mat * mat, axis=1, keepdims=True), dtype=np.float32)
    safe_norms = np.where(norms == 0.0, np.float32(1.0), norms)
    return np.where(norms == 0.0, np.float32(0.0), mat / safe_norms)


def dot_product_batch(
    matrix: np.ndarray,
    query: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Compute dot product between every row of matrix and query."""
    mat, vec = _as_matrix_and_query(matrix, query)
    if mat.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    return (mat @ vec).astype(np.float32, copy=False)


def euclidean_distance_batch(
    matrix: np.ndarray,
    query: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Compute Euclidean (L2) distance between every row of matrix and query."""
    mat, vec = _as_matrix_and_query(matrix, query)
    if mat.shape[0] == 0:
        return np.empty(0, dtype=np.float32)
    diff = mat - vec
    return np.sqrt(np.sum(diff * diff, axis=1), dtype=np.float32)


def cosine_similarity_batch(
    matrix: np.ndarray,
    query: Sequence[float] | np.ndarray,
    matrix_norms: np.ndarray | None = None,
) -> np.ndarray:
    """Compute cosine similarity between every row of matrix and query.

    Rows or queries with zero magnitude receive a similarity score of 0.0.
    """
    mat, vec = _as_matrix_and_query(matrix, query)
    if mat.shape[0] == 0:
        return np.empty(0, dtype=np.float32)

    query_norm = float(np.sqrt(np.dot(vec, vec)))
    if query_norm == 0.0:
        return np.zeros(mat.shape[0], dtype=np.float32)

    if matrix_norms is None:
        norms = np.sqrt(np.sum(mat * mat, axis=1), dtype=np.float32)
    else:
        norms = np.asarray(matrix_norms, dtype=np.float32)
        if norms.shape != (mat.shape[0],):
            raise ValueError(
                f"Expected matrix_norms of shape ({mat.shape[0]},), got {norms.shape}."
            )

    dots = (mat @ vec).astype(np.float32, copy=False)
    scores = np.zeros(mat.shape[0], dtype=np.float32)
    nonzero = norms > 0.0
    raw = (dots[nonzero] / norms[nonzero]) / np.float32(query_norm)
    scores[nonzero] = np.clip(raw, np.float32(-1.0), np.float32(1.0))
    return scores


def compute_scores(
    matrix: np.ndarray,
    query: Sequence[float] | np.ndarray,
    metric: str,
    matrix_norms: np.ndarray | None = None,
) -> np.ndarray:
    """Compute raw metric scores (similarity for cosine/dot, distance for euclidean)."""
    validated = validate_metric(metric)
    if validated == "cosine":
        return cosine_similarity_batch(matrix, query, matrix_norms=matrix_norms)
    if validated == "euclidean":
        return euclidean_distance_batch(matrix, query)
    return dot_product_batch(matrix, query)


def compute_distance(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    metric: str,
) -> float:
    """Compute a unified distance where smaller values always mean closer vectors."""
    validated = validate_metric(metric)
    if validated == "euclidean":
        return euclidean_distance(a, b)
    if validated == "cosine":
        return 1.0 - cosine_similarity(a, b)
    return -dot_product(a, b)


def compute_distances(
    matrix: np.ndarray,
    query: Sequence[float] | np.ndarray,
    metric: str,
    matrix_norms: np.ndarray | None = None,
) -> np.ndarray:
    """Compute unified distances for a matrix where smaller always means closer."""
    validated = validate_metric(metric)
    if validated == "euclidean":
        return euclidean_distance_batch(matrix, query)
    if validated == "cosine":
        return np.float32(1.0) - cosine_similarity_batch(matrix, query, matrix_norms=matrix_norms)
    return -dot_product_batch(matrix, query)
