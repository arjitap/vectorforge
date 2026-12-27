# VectorForge — Design & Architecture


## 1. Layered Architecture

The codebase is split into four layers so storage, distance math, indexing algorithms, and interfaces stay independent.

| Layer | File(s) | Single Job | Requirement(s) |
|---|---|---|---|
| Data & Math | `store.py`, `metrics.py` | Hold vectors, IDs, metadata, and tombstones; compute similarity/distance | FR1, FR2, FR6 |
| Search Indexes | `base.py`, `brute_force.py`, `kmeans.py`, `ivf.py`, `hnsw.py` | Choose candidate rows and return Top-K results | FR3, FR4, FR5 |
| Disk & Interface | `persistence.py`, `cli.py`, `__init__.py` | Save/load indexes (`.npz` + JSON) and expose Python API / CLI | FR7, FR8 |
| Evaluation & Demo | `tests/`, `benchmarks/`, `app/` | Unit tests, 1K/10K/100K benchmark plots, semantic search demo | FR9, FR10 |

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

## 4. Algorithms & Complexity

| Algorithm | Build / Insert Time | Query Time | Extra Memory | Status |
|---|---|---|---|---|
| Brute Force | O(1) amortized | O(N · D) | None | Planned (FR3) |
| IVF (K-Means++) | To be filled | To be filled | To be filled | Planned (FR4) |
| HNSW | To be filled | To be filled | To be filled | Planned (FR4) |