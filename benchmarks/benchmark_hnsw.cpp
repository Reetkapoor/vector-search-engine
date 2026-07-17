#include <chrono>
#include <iostream>
#include <random>
#include <unordered_set>
#include <vector>

#include "../src/vector_store.h"
#include "../include/graph/hnsw_graph.h"

std::vector<float> generateRandomVector(size_t dimension)
{
    static std::random_device rd;
    static std::mt19937 gen(rd());
    static std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> vec(dimension);

    for(size_t i = 0; i < dimension; i++)
    {
        vec[i] = dist(gen);
    }

    return vec;
}

double computeRecall(
    const std::vector<int>& approx,
    const std::vector<SearchResult>& exact)
{
    std::unordered_set<int> groundTruth;

    for(const auto& r : exact)
    {
        groundTruth.insert(r.id);
    }

    int correct = 0;

    for(int id : approx)
    {
        if(groundTruth.count(id))
        {
            correct++;
        }
    }

    return static_cast<double>(correct) / exact.size();
}

int main()
{
    constexpr size_t dimension = 128;
    constexpr size_t numVectors = 100000;
    constexpr size_t numQueries = 100;
    constexpr size_t k = 10;

    VectorStore store(dimension, Metric::L2);
    HNSWGraph graph(store);

    //--------------------------------------------------
    // Build VectorStore
    //--------------------------------------------------

    auto startStoreInsert =
        std::chrono::high_resolution_clock::now();

    for(int i = 0; i < static_cast<int>(numVectors); i++)
    {
        store.insert(i, generateRandomVector(dimension));
    }

    auto endStoreInsert =
        std::chrono::high_resolution_clock::now();

    //--------------------------------------------------
    // Build HNSW Graph
    //--------------------------------------------------

    auto startGraphBuild =
        std::chrono::high_resolution_clock::now();

    for(int i = 0; i < static_cast<int>(numVectors); i++)
    {
        graph.insert(i);
    }

    auto endGraphBuild =
        std::chrono::high_resolution_clock::now();

    //--------------------------------------------------
    // Generate queries + ground truth
    //--------------------------------------------------

    std::vector<std::vector<float>> queries;
    std::vector<std::vector<SearchResult>> groundTruth;

    queries.reserve(numQueries);
    groundTruth.reserve(numQueries);

    for(size_t i = 0; i < numQueries; i++)
    {
        auto query = generateRandomVector(dimension);

        queries.push_back(query);

        groundTruth.push_back(store.search(query, k));
    }

    //--------------------------------------------------
    // HNSW Benchmark
    //--------------------------------------------------

    long long totalSearchTime = 0;
    double totalRecall = 0.0;

    std::vector<int> lastResult;

    for(size_t i = 0; i < numQueries; i++)
    {
        auto start =
            std::chrono::high_resolution_clock::now();

        lastResult = graph.search(queries[i], k);

        auto end =
            std::chrono::high_resolution_clock::now();

        totalSearchTime +=
            std::chrono::duration_cast<
                std::chrono::microseconds>(
                    end - start).count();

        totalRecall +=
            computeRecall(lastResult, groundTruth[i]);
    }

    //--------------------------------------------------
    // Statistics
    //--------------------------------------------------

    auto storeInsertTime =
        std::chrono::duration_cast<
            std::chrono::milliseconds>(
                endStoreInsert - startStoreInsert);

    auto graphBuildTime =
        std::chrono::duration_cast<
            std::chrono::milliseconds>(
                endGraphBuild - startGraphBuild);

    double averageSearchTime =
        static_cast<double>(totalSearchTime) /
        numQueries;

    double qps =
        static_cast<double>(numQueries) /
        (totalSearchTime / 1e6);

    double averageRecall =
        totalRecall / numQueries;

    //--------------------------------------------------
    // Average Graph Degree
    //--------------------------------------------------

    double totalDegree = 0;
    size_t totalNodes = 0;

    for(int level = 0; level <= graph.getMaxLevel(); level++)
    {
        const auto& layer = graph.getLayer(level);

        for(const auto& node : layer)
        {
            totalDegree += node.second.size();
            totalNodes++;
        }
    }

    double averageDegree =
        totalDegree / totalNodes;

    //--------------------------------------------------
    // Approximate Graph Memory
    //--------------------------------------------------

    double graphMemoryBytes = 0;

    for(int level = 0; level <= graph.getMaxLevel(); level++)
    {
        const auto& layer = graph.getLayer(level);

        for(const auto& node : layer)
        {
            graphMemoryBytes += sizeof(int);
            graphMemoryBytes += sizeof(std::vector<int>);
            graphMemoryBytes +=
                node.second.size() * sizeof(int);
        }
    }

    double graphMemoryMB =
        graphMemoryBytes / (1024.0 * 1024.0);

    //--------------------------------------------------
    // Output
    //--------------------------------------------------

    std::cout << "========== HNSW Benchmark ==========\n";

    std::cout << "Dimension            : "
              << dimension << '\n';

    std::cout << "Vectors              : "
              << numVectors << '\n';

    std::cout << "Queries              : "
              << numQueries << "\n\n";

    std::cout << "VectorStore Build    : "
              << storeInsertTime.count()
              << " ms\n";

    std::cout << "HNSW Graph Build     : "
              << graphBuildTime.count()
              << " ms\n";

    std::cout << "Average Search Time  : "
              << averageSearchTime
              << " us\n";

    std::cout << "Queries Per Second   : "
              << qps << '\n';

    std::cout << "Recall@" << k << "           : "
              << averageRecall * 100
              << " %\n";

    std::cout << "Average Degree       : "
              << averageDegree << '\n';

    std::cout << "Approx Graph Memory  : "
              << graphMemoryMB
              << " MB\n";

    if(!lastResult.empty())
    {
        std::cout << "Top Result ID        : "
                  << lastResult.front()
                  << '\n';
    }

    return 0;
}