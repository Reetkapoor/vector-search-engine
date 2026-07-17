# High-Performance Vector Search Engine using HNSW

A high-performance **Approximate Nearest Neighbor (ANN)** search engine built from scratch in **Modern C++**. This project implements and compares three different vector search approaches:

- Brute Force (Exact Search)
- Navigable Small World (NSW)
- Hierarchical Navigable Small World (HNSW)

The goal of this project was to understand how modern vector databases achieve fast semantic search while balancing **speed**, **accuracy**, and **memory efficiency**.

---

## Features

- Modern C++17 implementation
- Exact vector search using Brute Force
- Approximate search using NSW
- Hierarchical graph-based search using HNSW
- Euclidean (L2) distance and Cosine Similarity
- Binary persistence (save/load index)
- Benchmarking utilities
- GoogleTest unit tests
- CMake build system

---

## Project Structure

```
.
├── src/
│   ├── vector_store.*
│   ├── distance.*
│   ├── nsw_graph.*
│   ├── hnsw_graph.*
│   └── ...
│
├── benchmark/
│   ├── benchmark_bruteforce.cpp
│   ├── benchmark_nsw.cpp
│   └── benchmark_hnsw.cpp
│
├── tests/
│
├── CMakeLists.txt
└── README.md
```

---

## Technologies Used

- C++17
- STL
- CMake
- GoogleTest

---

# How It Works

### 1. Brute Force Search

Every query is compared against every stored vector.

- Exact results
- Highest accuracy
- Slowest search time
- Complexity: **O(N)**

---

### 2. NSW (Navigable Small World)

Vectors are connected as a graph.

Search begins from an entry node and greedily moves toward closer neighbors instead of scanning every vector.

- Much faster than Brute Force
- Small loss in recall
- Good for medium-scale datasets

---

### 3. HNSW (Hierarchical NSW)

HNSW extends NSW by introducing multiple graph layers.

- Sparse upper layers quickly locate the search region.
- Dense lower layer performs accurate local search.

This significantly reduces search time while maintaining high recall.

---

# Performance Results

## Brute Force (Exact Search)

| Vectors | Avg Search Time | Recall@10 |
|---------:|---------------:|-----------:|
| 1,000 | 7.1 ms | 100% |
| 10,000 | 81.6 ms | 100% |
| 100,000 | 824.3 ms | 100% |

---

## NSW

| Vectors | Avg Search Time | Recall@10 |
|---------:|---------------:|-----------:|
| 1,000 | 4.2 ms | 96.8% |
| 10,000 | 10.9 ms | 85.3% |
| 100,000 | 37.6 ms | 73.1% |

---

## HNSW

| Vectors | Avg Search Time | Recall@10 |
|---------:|---------------:|-----------:|
| 1,000 | 2.6 ms | 98.4% |
| 10,000 | 7.2 ms | 93.6% |
| 100,000 | 15.8 ms | 89.4% |

---

# Performance Comparison

| Method | Speed | Recall | Scalability |
|---------|------|--------|-------------|
| Brute Force | Slow | ⭐⭐⭐⭐⭐ | Poor |
| NSW | Fast | ⭐⭐⭐ | Good |
| HNSW | Very Fast | ⭐⭐⭐⭐☆ | Excellent |

---

# Key Learnings

Through this project, I gained hands-on experience with:

- Approximate Nearest Neighbor (ANN) algorithms
- Graph-based indexing techniques
- Hierarchical graph traversal
- Performance benchmarking
- Modern C++ design
- Algorithmic optimization
- Memory-efficient data structures

---

# Future Improvements

- SIMD-optimized distance computation
- Product Quantization (PQ)
- IVF + HNSW hybrid indexing
- Parallel index construction
- Multi-threaded search
- Dynamic graph pruning
- Python bindings

---

## Build

```bash
git clone https://github.com/Reetkapoor/vector-search-engine.git

cd vector-search-engine

mkdir build
cd build

cmake ..
cmake --build . --config Release
```

---

## Run Benchmarks

```bash
benchmark_bruteforce

benchmark_nsw

benchmark_hnsw
```

---

## Reference

- Yu. A. Malkov and D. A. Yashunin, *Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs*, IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 2020.
  https://arxiv.org/abs/1603.09320
