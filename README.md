# High-Performance Vector Search Engine (C++)

A vector search engine built from scratch in modern C++ to understand how vector databases work internally. The project started with an exact brute-force search engine and has now evolved into a graph-based Approximate Nearest Neighbor (ANN) search engine using the Navigable Small World (NSW) algorithm.

---

## What I've Built

- Store high-dimensional vectors in memory
- Add, delete and retrieve vectors by ID
- Find the nearest vectors using both exact and approximate search
- Support Euclidean (L2) distance and Cosine Similarity
- Save the entire database to a binary file and load it back
- Build an NSW graph index for fast similarity search
- Automatically connect and maintain graph neighbors during insertion
- Unit tests and benchmarks using GoogleTest

---

## Benchmark Results

### Exact (Brute Force) Search

| Dataset | Search Time |
|---------:|------------:|
| 1,000 | 7 ms |
| 10,000 | 82 ms |
| 100,000 | 835 ms |

Since every query compares against every stored vector, search time grows almost linearly with the dataset size.

### NSW Approximate Search

| Dataset | Graph Build | Average Search |
|---------:|------------:|---------------:|
| 1,000 | 2.8 s | 0.70 ms |
| 10,000 | 29.4 s | 0.73 ms |
| 100,000 | 333.6 s | 0.74 ms |

The NSW index takes longer to build, but once constructed it keeps search latency nearly constant even as the dataset grows, making it suitable for read-heavy workloads.

---

## Built With

- C++17
- STL
- CMake
- GoogleTest

---

## What's Next

- Implement Hierarchical Navigable Small World (HNSW)
- Improve indexing speed
- Optimize memory usage
- Add SIMD-based distance computation

---

## Why This Project?

Most vector databases hide the implementation details behind libraries. The goal of this project is to build those components from scratch to better understand the algorithms and systems behind modern semantic search and Retrieval-Augmented Generation (RAG) systems.