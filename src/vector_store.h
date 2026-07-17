//vector_store.h
#pragma once
#include <vector>
#include <cstddef>
#include <string>
#include <unordered_map>
#include "record.h"
#include "search_result.h"
#include "metric.h"


class VectorStore {
    private:
        size_t dimension_;
        std::vector<Record> records_;
        std::unordered_map<int, size_t> idToIndex_;
        Metric metric_;

public:
    VectorStore();
    explicit VectorStore(size_t dimension, Metric metric = Metric::L2);
    bool insert(int id, const std::vector<float>& embedding);
    bool erase(int id);
    const Record* findById(int id) const;
    const std::vector<Record> getAll() const;
    float computeDistance(const std::vector<float>& a, const std::vector<float>& b) const;

    std::vector<SearchResult> search(
        const std::vector<float>& query,
        size_t k
    ) const;

    bool save(const std::string& filename) const;
    bool load(const std::string& filename);
};