# VectorForge — Design & Architecture

## 1. Layered Architecture

The codebase is split into four layers so storage, distance math, indexing algorithms, and interfaces stay independent.

| Layer | File(s) | Single Job | Requirement(s) | Status |
|---|---|---|---|---|
| Data & Math | `store.py`, `metrics.py` | Hold vectors, IDs, metadata, and tombstones; compute similarity/distance | FR1, FR2, FR6 | Done |
| Search Indexes | `base.py`, `brute_force.py`, `kmeans.py`, `ivf.py`, `hnsw.py` | Choose candidate rows and return Top-K results | FR3, FR4, FR5 | Next (Day 3+) |
| Disk & Interface | `persistence.py`, `cli.py`, `__init__.py` | Save/load indexes (`.npz` + JSON) and expose Python API / CLI | FR7, FR8 | Planned |
| Evaluation & Demo | `tests/`, `benchmarks/`, `app/` | Unit tests, 1K/10K/100K benchmark plots, semantic search demo | FR9, FR10 | Tests started (15 passing) |

## 2. How Data Flows

### Insert Path
1. Caller passes `(vector_id, vector, metadata)` to an index.
2. `VectorStore` checks dimensions, rejects `NaN`/`Inf` and duplicate IDs, appends the vector to a contiguous `float32` array, and returns its internal row number (`0, 1, 2, ...`).
3. The index records that row number inside its own structure (Brute Force stores nothing extra; IVF appends to a cluster list; HNSW links it into the graph).

### Query Path
1. Caller passes `(query_vector, k)` to an index.
2. The index chooses candidate row numbers (all active rows for Brute Force, closest clusters for IVF, graph neighbours for HNSW).
3. `metrics.py` scores those candidates against the query vector.
4. The index returns the Top-K non-deleted matches mapped back to their external `vector_id`.

## 3. Design Decisions Log

*(Rows are added as each module is implemented.)*

| # | Module | Decision | Why we chose it | Trade-off |
|---|---|---|---|---|
| 1 | Repo setup | Core engine uses only Python stdlib + NumPy | Satisfies the constraint against using existing ANN/clustering libraries | Pure Python loops need vectorisation for speed at scale |
| 2 | `store.py` | Contiguous `np.float32` array | Uses half the RAM of `float64` (100K × 128-D = ~51.2 MB) and enables fast vectorized math | Minor precision drop vs. `float64`, negligible for embeddings |
| 3 | `store.py` | Capacity doubling (`1024 → 2048 → ...`) | Avoids copying the full matrix on every insert, giving O(1) amortized append | Briefly allocates up to 2× needed slots right after resizing |
| 4 | `store.py` | Soft-delete tombstones (`_alive` mask) | Shifting rows on delete would break row numbers stored inside IVF lists and HNSW links | Deleted slots stay in RAM until rebuilt/compacted |
| 5 | `store.py` | Reject `bool` as vector ID | In Python, `True == 1` and `False == 0` collide inside dictionaries | Tiny extra type check on insert/lookup |
| 6 | `store.py` | Atomic validation in `add_batch` | Rejects bad dims, duplicates, or `NaN`/`Inf` before mutating arrays so state stays clean | One extra validation pass before copying the batch |
| 7 | `store.py` | Read-only views + defensive copies | `vectors`/`alive_mask` avoid copies safely; single-item getters isolate caller mutations | Single-item getters allocate a small copy per call |
| 8 | `metrics.py` | Vectorized batch ops (`mat @ vec`, direct `mat - vec`) | Scores all candidates in one NumPy call and avoids rounding drift from expanded L2 formula | Temporary `diff` array allocated during Euclidean batch scoring |
| 9 | `metrics.py` | Zero-vector safe Cosine + `[-1, 1]` clipping | Returns `0.0` instead of `NaN` on zero norms and prevents `float32` drift above `1.0` | Slight branch overhead for zero-norm masking |
| 10 | `metrics.py` | Unified `compute_distances` (lower = closer) | Converts Cosine (`1 - sim`) and Dot (`-dot`) so all indexes share one ranking/heap direction | Callers wanting raw similarity scores use `compute_scores` |
| 11 | `metrics.py` | Optional `matrix_norms` & `normalize_matrix` | Lets indexes cache row norms or pre-normalize vectors once instead of recomputing per query | Slightly more state/memory when norms are cached |

## 4. Algorithms & Complexity

| Algorithm | Build / Insert Time | Query Time | Extra Memory | Status |
|---|---|---|---|---|
| Brute Force | O(1) amortized | O(N · D) | None | Planned (FR3) |
| IVF (K-Means++) | To be filled | To be filled | To be filled | Planned (FR4) |
| HNSW | To be filled | To be filled | To be filled | Planned (FR4) |

## 5. Known Limitations

- **Tombstone memory growth (`store.py`):** Deleted vectors remain allocated in `_vectors` until an index rebuild or compaction removes them.
