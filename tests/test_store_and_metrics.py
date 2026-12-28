"""Unit tests for VectorStore (FR1/FR6) and distance/similarity metrics (FR2)."""

import numpy as np
import pytest

from vectorforge.metrics import (
    compute_distance,
    compute_distances,
    compute_scores,
    cosine_similarity,
    cosine_similarity_batch,
    dot_product,
    dot_product_batch,
    euclidean_distance,
    euclidean_distance_batch,
    is_higher_better,
    normalize_matrix,
    normalize_vector,
    validate_metric,
)
from vectorforge.store import VectorStore

# ---------------------------------------------------------------------------
# VectorStore tests (FR1 & bulk insert for FR6)
# ---------------------------------------------------------------------------


def test_store_init_validation() -> None:
    """Reject non-positive or non-integer dimensions and capacities."""
    for bad_val in (0, -4, 3.5, True, False):
        with pytest.raises(ValueError):
            VectorStore(dim=bad_val)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            VectorStore(dim=4, initial_capacity=bad_val)  # type: ignore[arg-type]


def test_store_add_and_retrieve_with_metadata_copy() -> None:
    """Store single vectors as float32 and keep metadata isolated from caller edits."""
    store = VectorStore(dim=3)
    meta = {"topic": "physics"}

    idx = store.add("doc_1", [1, 2, 3], metadata=meta)
    meta["topic"] = "mutated"

    assert idx == 0
    assert len(store) == 1
    assert "doc_1" in store
    assert "missing" not in store
    assert store.get_index("doc_1") == 0
    assert store.get_id(0) == "doc_1"
    assert store.vectors.dtype == np.float32
    np.testing.assert_allclose(store.get_vector("doc_1"), [1.0, 2.0, 3.0])
    assert store.get_metadata("doc_1") == {"topic": "physics"}

    # Editing a returned vector or metadata copy must not alter internal state.
    fetched_vec = store.get_vector("doc_1")
    fetched_vec[0] = 999.0
    np.testing.assert_allclose(store.get_vector_by_index(0), [1.0, 2.0, 3.0])


def test_store_capacity_doubling_and_read_only_views() -> None:
    """Grow storage automatically without breaking read-only safety on exposed views."""
    store = VectorStore(dim=2, initial_capacity=2)
    ids = ["v0", "v1", "v2", "v3", "v4"]
    vecs = np.arange(10, dtype=np.float32).reshape(5, 2)

    assigned = store.add_batch(ids, vecs)

    assert assigned == [0, 1, 2, 3, 4]
    assert store.capacity >= 5
    assert store.vectors.shape == (5, 2)
    np.testing.assert_allclose(store.vectors, vecs)

    with pytest.raises(ValueError):
        store.vectors[0, 0] = 123.0
    with pytest.raises(ValueError):
        store.alive_mask[0] = False


def test_store_rejects_bad_ids_duplicates_dims_and_non_finite() -> None:
    """Reject invalid single inserts cleanly without mutating the store."""
    store = VectorStore(dim=3)
    store.add(1, [1.0, 2.0, 3.0])

    with pytest.raises(TypeError):
        store.add(True, [0.0, 0.0, 0.0])  # bool collides with int 1 in dicts
    assert True not in store

    with pytest.raises(ValueError, match="Duplicate vector ID"):
        store.add(1, [4.0, 5.0, 6.0])

    with pytest.raises(ValueError, match="Expected vector of shape"):
        store.add("bad_dim", [1.0, 2.0])

    with pytest.raises(ValueError, match="NaN or infinite"):
        store.add("nan_vec", [1.0, float("nan"), 3.0])

    assert len(store) == 1
    assert store.total_slots == 1


def test_store_add_batch_atomic_on_error() -> None:
    """A failing batch insert must leave existing store contents untouched."""
    store = VectorStore(dim=2)
    store.add("existing", [1.0, 0.0])

    assert store.add_batch([], np.empty((0, 2), dtype=np.float32)) == []

    # Duplicate of existing ID
    with pytest.raises(ValueError, match="Duplicate vector ID"):
        store.add_batch(["new_1", "existing"], [[0.0, 1.0], [1.0, 1.0]])

    # Duplicate inside the same batch
    with pytest.raises(ValueError, match="Duplicate vector ID"):
        store.add_batch(["dup", "dup"], [[0.0, 1.0], [1.0, 1.0]])

    # Non-finite value in batch
    with pytest.raises(ValueError, match="NaN or infinite"):
        store.add_batch(["ok", "inf"], [[0.0, 1.0], [float("inf"), 0.0]])

    # Metadata count mismatch
    with pytest.raises(ValueError, match="metadata length"):
        store.add_batch(["a", "b"], [[0.0, 1.0], [1.0, 0.0]], metadata=[{"k": 1}])

    assert len(store) == 1
    assert store.total_slots == 1
    assert "new_1" not in store


def test_store_soft_delete_tombstones_preserve_slot_indices() -> None:
    """Deleting marks a tombstone without shifting later internal slot indices."""
    store = VectorStore(dim=2)
    store.add_batch(["a", "b", "c"], [[1, 0], [0, 1], [1, 1]], metadata=[{"i": 0}, {"i": 1}, None])

    deleted_idx = store.delete("b")

    assert deleted_idx == 1
    assert len(store) == 2
    assert store.total_slots == 3
    assert store.deleted_count == 1
    assert "b" not in store
    assert not store.is_alive(1)
    assert store.get_metadata_by_index(1) is None
    assert store.get_index("c") == 2
    np.testing.assert_array_equal(store.active_indices(), [0, 2])

    with pytest.raises(KeyError):
        store.delete("b")
    with pytest.raises(KeyError):
        store.get_vector("b")

    # Re-adding a previously deleted ID allocates a fresh slot.
    new_idx = store.add("b", [2, 2])
    assert new_idx == 3
    assert store.is_alive(3)
    assert not store.is_alive(1)


def test_store_index_out_of_range_errors() -> None:
    """Out-of-bounds slot lookups raise IndexError."""
    store = VectorStore(dim=2)
    store.add("only", [1.0, 2.0])

    for bad_idx in (-1, 1):
        with pytest.raises(IndexError):
            store.get_id(bad_idx)
        with pytest.raises(IndexError):
            store.is_alive(bad_idx)
        with pytest.raises(IndexError):
            store.get_vector_by_index(bad_idx)
        with pytest.raises(IndexError):
            store.get_metadata_by_index(bad_idx)


# ---------------------------------------------------------------------------
# Distance & similarity metric tests (FR2)
# ---------------------------------------------------------------------------


def test_metric_validation_and_direction() -> None:
    """Metric names validate case-insensitively and report score direction accurately."""
    assert validate_metric("COSINE") == "cosine"
    assert validate_metric("Euclidean") == "euclidean"
    assert validate_metric("dot") == "dot"
    assert is_higher_better("cosine") is True
    assert is_higher_better("dot") is True
    assert is_higher_better("euclidean") is False

    with pytest.raises(ValueError, match="Unsupported metric"):
        validate_metric("manhattan")


def test_single_pair_metrics_hand_calculated() -> None:
    """Verify exact math on simple hand-calculated vector pairs."""
    assert dot_product([1, 2, 3], [4, 5, 6]) == pytest.approx(32.0, abs=1e-6)
    assert euclidean_distance([0, 0], [3, 4]) == pytest.approx(5.0, abs=1e-6)
    assert euclidean_distance([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0, abs=1e-6)

    assert cosine_similarity([1, 0], [2, 0]) == pytest.approx(1.0, abs=1e-6)
    assert cosine_similarity([1, 0], [-3, 0]) == pytest.approx(-1.0, abs=1e-6)
    assert cosine_similarity([1, 0], [0, 5]) == pytest.approx(0.0, abs=1e-6)
    assert cosine_similarity([0, 0], [1, 2]) == pytest.approx(0.0, abs=1e-6)
    assert cosine_similarity([0, 0], [0, 0]) == pytest.approx(0.0, abs=1e-6)


def test_normalize_vector_and_matrix() -> None:
    """Normalization yields float32 unit lengths while preserving zero vectors."""
    unit = normalize_vector([3.0, 4.0])
    assert unit.dtype == np.float32
    np.testing.assert_allclose(unit, [0.6, 0.8], atol=1e-6)
    np.testing.assert_allclose(normalize_vector([0.0, 0.0]), [0.0, 0.0])

    mat = np.array([[3.0, 4.0], [0.0, 0.0], [0.0, -2.0]], dtype=np.float32)
    normed = normalize_matrix(mat)
    assert normed.dtype == np.float32
    np.testing.assert_allclose(
        normed,
        [[0.6, 0.8], [0.0, 0.0], [0.0, -1.0]],
        atol=1e-6,
    )

    empty = np.empty((0, 3), dtype=np.float32)
    assert normalize_matrix(empty).shape == (0, 3)


def test_batch_metrics_match_single_pair_and_handle_empty_and_zero() -> None:
    """Batch operations match pairwise loops and stay safe on empty/zero inputs."""
    rng = np.random.default_rng(42)
    mat = rng.normal(size=(25, 16)).astype(np.float32)
    mat[5] = 0.0  # ensure a zero-vector row is exercised
    query = rng.normal(size=(16,)).astype(np.float32)

    expected_dot = np.array([dot_product(row, query) for row in mat], dtype=np.float32)
    expected_l2 = np.array([euclidean_distance(row, query) for row in mat], dtype=np.float32)
    expected_cos = np.array([cosine_similarity(row, query) for row in mat], dtype=np.float32)

    np.testing.assert_allclose(dot_product_batch(mat, query), expected_dot, atol=1e-5)
    np.testing.assert_allclose(euclidean_distance_batch(mat, query), expected_l2, atol=1e-5)
    np.testing.assert_allclose(cosine_similarity_batch(mat, query), expected_cos, atol=1e-5)

    # Zero query yields all zeros for cosine similarity.
    np.testing.assert_allclose(
        cosine_similarity_batch(mat, np.zeros(16, dtype=np.float32)),
        np.zeros(25, dtype=np.float32),
    )

    # Empty matrices return empty float32 arrays.
    empty = np.empty((0, 16), dtype=np.float32)
    for fn in (dot_product_batch, euclidean_distance_batch, cosine_similarity_batch):
        result = fn(empty, query)
        assert result.shape == (0,)
        assert result.dtype == np.float32


def test_cosine_batch_with_precomputed_norms_and_errors() -> None:
    """Precomputed norms match fresh norm calculation and reject wrong shapes."""
    mat = np.array([[3.0, 4.0], [0.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
    query = np.array([3.0, 4.0], dtype=np.float32)
    norms = np.array([5.0, 0.0, 1.0], dtype=np.float32)

    scores = cosine_similarity_batch(mat, query, matrix_norms=norms)
    np.testing.assert_allclose(scores, [1.0, 0.0, -0.6], atol=1e-6)

    with pytest.raises(ValueError, match="matrix_norms"):
        cosine_similarity_batch(mat, query, matrix_norms=np.array([1.0, 2.0], dtype=np.float32))


def test_unified_distance_ordering_across_all_metrics() -> None:
    """compute_distances always ranks the closest match with the smallest value."""
    mat = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float32)
    query = np.array([1.0, 0.0], dtype=np.float32)

    for metric in ("cosine", "euclidean", "dot"):
        dists = compute_distances(mat, query, metric)
        assert dists.dtype == np.float32
        assert int(np.argmin(dists)) == 0
        assert dists[0] == pytest.approx(compute_distance(mat[0], query, metric), abs=1e-6)

    # Raw scores keep original sign/direction (higher is better for cosine & dot).
    assert int(np.argmax(compute_scores(mat, query, "cosine"))) == 0
    assert int(np.argmax(compute_scores(mat, query, "dot"))) == 0
    assert int(np.argmin(compute_scores(mat, query, "euclidean"))) == 0


def test_metric_dimension_and_shape_errors() -> None:
    """Mismatched or wrong-rank inputs raise ValueError."""
    with pytest.raises(ValueError, match="dimensions must match"):
        cosine_similarity([1.0, 2.0], [1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="Expected 1D vectors"):
        dot_product([[1.0, 2.0]], [[1.0, 2.0]])  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="Dimension mismatch"):
        euclidean_distance_batch(np.zeros((4, 3), dtype=np.float32), [1.0, 2.0])
