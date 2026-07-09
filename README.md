# Vector Search Engine

A C++ implementation of a vector search engine built from scratch for learning systems programming, algorithms, and modern C++.

## Baseline Brute Force Benchmark

| Dataset Size | Search Time |
|--------------|-------------|
| 1,000        | 7 ms        |
| 10,000       | 82 ms       |
| 100,000      | 835 ms      |

Observation:
Search latency grows approximately linearly with dataset size because every query performs an exhaustive scan over all stored vectors.