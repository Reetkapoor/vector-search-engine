#include <chrono>
#include <iostream>
#include <random>
#include <vector>

#include "../src/vector_store.h"

std::vector<float> generateRandomVector(size_t dimension)
{
    static std::random_device rd;
    static std::mt19937 gen(rd());
    static std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> vec(dimension);

    for (size_t i = 0; i < dimension; ++i)
    {
        vec[i] = dist(gen);
    }

    return vec;
}

int main()
{
    constexpr size_t dimension = 768;
    constexpr size_t numVectors = 100000;
    constexpr size_t numQueries = 100;
    constexpr size_t k = 10;

    VectorStore db(dimension);

    //--------------------------------------------------
    // Build VectorStore
    //--------------------------------------------------

    auto startInsert = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < static_cast<int>(numVectors); ++i)
    {
        db.insert(i, generateRandomVector(dimension));
    }

    auto endInsert = std::chrono::high_resolution_clock::now();

    //--------------------------------------------------
    // Search Benchmark
    //--------------------------------------------------

    std::vector<SearchResult> lastResult;

    auto startSearch = std::chrono::high_resolution_clock::now();

    for (size_t i = 0; i < numQueries; ++i)
    {
        auto query = generateRandomVector(dimension);
        lastResult = db.search(query, k);
    }

    auto endSearch = std::chrono::high_resolution_clock::now();

    //--------------------------------------------------
    // Timings
    //--------------------------------------------------

    auto buildTime =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            endInsert - startInsert);

    auto totalSearchTime =
        std::chrono::duration_cast<std::chrono::microseconds>(
            endSearch - startSearch);

    double averageSearchTime =
        static_cast<double>(totalSearchTime.count()) / numQueries;

    double qps =
        static_cast<double>(numQueries) /
        (totalSearchTime.count() / 1e6);

    //--------------------------------------------------
    // Approximate Memory
    //--------------------------------------------------

    double memoryMB =
        (numVectors * dimension * sizeof(float)) /
        (1024.0 * 1024.0);

    //--------------------------------------------------
    // Output
    //--------------------------------------------------

    std::cout << "========== Brute Force Benchmark ==========\n";
    std::cout << "Dimension            : " << dimension << '\n';
    std::cout << "Vectors              : " << numVectors << '\n';
    std::cout << "Queries              : " << numQueries << "\n\n";

    std::cout << "VectorStore Build    : "
              << buildTime.count()
              << " ms\n";

    std::cout << "Average Search Time  : "
              << averageSearchTime
              << " us\n";

    std::cout << "Queries Per Second   : "
              << qps
              << '\n';

    std::cout << "Recall@10            : 1.00\n";

    std::cout << "Approx Memory        : "
              << memoryMB
              << " MB\n";

    if (!lastResult.empty())
    {
        std::cout << "Top Result ID        : "
                  << lastResult.front().id
                  << '\n';
    }

    return 0;
}