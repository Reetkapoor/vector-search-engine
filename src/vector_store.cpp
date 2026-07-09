#include <vector>
#include <algorithm>
#include <stdexcept>
#include "vector_store.h"
#include "distance.h"

VectorStore::VectorStore(size_t dimension) : dimension_(dimension) {}

bool VectorStore::insert(int id, const std::vector<float>& embedding) {
    if (embedding.size() != dimension_) 
        return false; // Dimension mismatch
    
    if (findById(id) != nullptr) 
        return false; // ID already exists
    
    records_.push_back({id, embedding});
    return true;
}

bool VectorStore::erase(int id) {
    for(auto it = records_.begin(); it != records_.end(); ++it) {
        if (it->id == id) {
            records_.erase(it);
            return true;
        }
    }
    return false;
}

const Record* VectorStore::findById(int id) const {
    for(const auto& record : records_) {
        if (record.id == id) {
            return &record;
        }
    }
    return nullptr;
}

const std::vector<Record> VectorStore::getAll() const {
    return records_;
}

std::vector<SearchResult> VectorStore::search(
    const std::vector<float>& query,
    size_t k,
    Metric metric) const
{
    if (query.size() != dimension_)
    {
        throw std::invalid_argument(
            "Query vector has incorrect dimension."
        );
    }

    std::vector<SearchResult> results;

    for (const auto& record : records_)
    {
        float score = 0.0f;

        switch (metric)
        {
            case Metric::L2:
                score = Distance::l2(query, record.embedding);
                break;

            case Metric::Cosine:
                score = Distance::cosine(query, record.embedding);
                break;
        }

        results.push_back({record.id, score});
    }

    if (metric == Metric::L2)
    {
        std::sort(
            results.begin(),
            results.end(),
            [](const SearchResult& a, const SearchResult& b)
            {
                return a.score < b.score;
            });
    }
    else
    {
        std::sort(
            results.begin(),
            results.end(),
            [](const SearchResult& a, const SearchResult& b)
            {
                return a.score > b.score;
            });
    }

    if (k < results.size())
    {
        results.resize(k);
    }

    return results;
}