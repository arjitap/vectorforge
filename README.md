# VectorForge

## Overview

VectorForge stores high-dimensional vectors and supports exact and approximate nearest-neighbour (ANN) retrieval without using any existing vector search or clustering libraries (`faiss`, `annoy`, `hnswlib`, `chromadb`, `milvus`, `pinecone`, `scikit-learn`, etc.).

### Planned Core Components

- **Storage & Metrics:** Contiguous `float32` vector store with unique IDs, Cosine Similarity, Euclidean Distance, and Dot Product.
- **Exact Baseline:** Brute-force Top-K nearest-neighbour search.
- **ANN Indexes:**
  - **IVF** (Inverted File Index) with from-scratch K-Means++ clustering.
  - **HNSW** (Hierarchical Navigable Small World) multilayer graph.
- **Dynamic Operations & Extras:** Dynamic insert and tombstone soft deletion, metadata filtering, and parallel batch queries.
- **Persistence & Interface:** Binary `.npz` + JSON index serialization, Python API, CLI, and a Streamlit semantic search demo.
- **Benchmarks:** Reproducible evaluation on 1K, 10K, and 100K vectors (at least 128 dimensions) tracking Recall@K, query latency, index build time, memory consumption, and speedup.

## Project Structure

```text
vectorforge/
├── .github/workflows/   # Automated CI (pytest + ruff)
├── src/vectorforge/     # Core engine (NumPy + stdlib only)
├── tests/               # Unit and edge-case tests
├── benchmarks/          # Reproducible benchmark scripts, results, and plots
├── app/                 # Real-world semantic search demo
├── scripts/             # Dataset generation and download helpers
├── pyproject.toml       # Packaging, dependencies, and tool config
└── README.md
```

## Setup (Current)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## Roadmap & Deliverables

- [ ] Core vector store, distance metrics, and brute-force baseline (FR1–FR3, FR5, FR6)
- [ ] IVF (with custom K-Means++) and HNSW from scratch (FR4)
- [ ] Disk persistence (`.npz` + JSON) and dynamic updates (FR7)
- [ ] CLI interface and clean public Python library (FR8)
- [ ] Benchmarks on 1K, 10K, and 100K vectors (128+ dims) with plots (FR9)
- [ ] Real-world semantic search demo app (FR10)
- [ ] `DESIGN.md`, test suite, and demo video (up to 10 minutes)

