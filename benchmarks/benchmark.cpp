#include <chrono>
#include <iostream>
#include <random>
#include <vector>

#include "../src/vector_store.h"
#include "../include/graph/nsw_graph.h"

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

int main()
{
    constexpr size_t dimension = 768;
    constexpr size_t numVectors = 10000;
    constexpr size_t k = 10;
    constexpr size_t numQueries = 100;

    VectorStore store(dimension, Metric::L2);
    NSWGraph graph(store);

    //--------------------------------------------------
    // Insert vectors into VectorStore
    //--------------------------------------------------

    auto startStoreInsert = std::chrono::high_resolution_clock::now();

    for(int i = 0; i < static_cast<int>(numVectors); i++)
    {
        store.insert(i, generateRandomVector(dimension));
    }

    auto endStoreInsert = std::chrono::high_resolution_clock::now();

    //--------------------------------------------------
    // Build NSW graph
    //--------------------------------------------------

    auto startGraphBuild = std::chrono::high_resolution_clock::now();

    for(int i = 0; i < static_cast<int>(numVectors); i++)
    {
        graph.insert(i);
    }

    auto endGraphBuild = std::chrono::high_resolution_clock::now();

    //--------------------------------------------------
    // Search benchmark
    //--------------------------------------------------

    auto startSearch = std::chrono::high_resolution_clock::now();

    std::vector<int> lastResult;

    for(size_t i = 0; i < numQueries; i++)
    {
        auto query = generateRandomVector(dimension);
        lastResult = graph.search(query, k);
    }

    auto endSearch = std::chrono::high_resolution_clock::now();

    //--------------------------------------------------
    // Timings
    //--------------------------------------------------

    auto storeInsertTime =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            endStoreInsert - startStoreInsert);

    auto graphBuildTime =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            endGraphBuild - startGraphBuild);

    auto totalSearchTime =
        std::chrono::duration_cast<std::chrono::microseconds>(
            endSearch - startSearch);

    double averageSearchTime =
        static_cast<double>(totalSearchTime.count()) / numQueries;

    //--------------------------------------------------
    // Output
    //--------------------------------------------------

    std::cout << "========== NSW Benchmark ==========\n";
    std::cout << "Dimension            : " << dimension << '\n';
    std::cout << "Vectors              : " << numVectors << '\n';
    std::cout << "Queries              : " << numQueries << '\n';
    std::cout << '\n';

    std::cout << "VectorStore Build    : "
              << storeInsertTime.count()
              << " ms\n";

    std::cout << "NSW Graph Build      : "
              << graphBuildTime.count()
              << " ms\n";

    std::cout << "Average Search Time  : "
              << averageSearchTime
              << " us\n";

    if(!lastResult.empty())
    {
        std::cout << "Top Result ID        : "
                  << lastResult.front()
                  << '\n';
    }

    return 0;
}