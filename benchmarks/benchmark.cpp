#include <chrono>
#include <iostream>
#include <random>
#include <vector>

#include "../src/vector_store.h"

std::vector<float> generateRandomVector(size_t dimension) {
    static std::random_device rd;
    static std::mt19937 gen(rd());
    static std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> vec(dimension);

    for (size_t i = 0; i < dimension; ++i) {
        vec[i] = dist(gen);
    }
    return vec;
}

int main(){
    constexpr size_t dimension = 768;
    constexpr size_t numVectors = 1000000; // 1 million records
    constexpr size_t k = 10; // 10 queries

    VectorStore db(dimension);

    auto startInsert = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < numVectors; ++i) {
        db.insert(static_cast<int>(i), generateRandomVector(dimension));
    }
    auto endInsert = std::chrono::high_resolution_clock::now();

    auto query = generateRandomVector(dimension);

    auto startSearch = std::chrono::high_resolution_clock::now();

    auto results = db.search(query, k, Metric::L2);

    auto endSearch = std::chrono::high_resolution_clock::now(); 

    auto insertTime = std::chrono::duration_cast<std::chrono::milliseconds>(endInsert - startInsert);
    
    auto searchTime = std::chrono::duration_cast<std::chrono::milliseconds>(endSearch - startSearch);

    std::cout << "Vectors inserted : " << numVectors << '\n';
    std::cout << "Insert time      : " << insertTime.count() << " ms\n";
    std::cout << "Search time      : " << searchTime.count() << " ms\n";
    std::cout << "Top Result ID    : " << results.front().id << '\n';

    return 0;
}