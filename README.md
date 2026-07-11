# Vector Search Engine

A C++ implementation of a vector search engine built from scratch for learning systems programming, algorithms, and modern C++.

The project is being developed incrementally, starting with a brute-force vector store and evolving into a high-performance Approximate Nearest Neighbor (ANN) engine using HNSW.

## Implemented Features

- In-memory vector store for dense embeddings
- CRUD operations
  - Insert vectors
  - Delete vectors
  - Find vector by ID
  - Retrieve all stored vectors
- Exact k-Nearest Neighbor (k-NN) search
- Distance metrics
  - Euclidean (L2)
  - Cosine Similarity
- Binary persistence
  - Save vector database to disk
  - Load vector database from disk
  - Magic number and version validation
  - Corrupted/truncated file detection
- Unit tests using GoogleTest

## Baseline Brute Force Benchmark

| Dataset Size | Search Time |
|--------------|-------------|
| 1,000        | 7 ms        |
| 10,000       | 82 ms       |
| 100,000      | 835 ms      |

Observation:
Search latency grows approximately linearly with dataset size because every query performs an exhaustive scan over all stored vectors.