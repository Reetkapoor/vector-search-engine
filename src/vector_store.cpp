#include <vector>
#include <algorithm>
#include <stdexcept>
#include <cstdint>
#include <fstream>
#include <cstring>
#include "vector_store.h"
#include "distance.h"

VectorStore::VectorStore() : dimension_(0) {}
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

constexpr char MAGIC[4] = {'V', 'E', 'C', 'S'};
constexpr uint32_t VERSION = 1;

bool VectorStore::save(const std::string& filename) const{
    
    std::ofstream out(filename, std::ios::binary);
    if (!out) return false;

    out.write(MAGIC, sizeof(MAGIC));
    out.write(reinterpret_cast<const char*>(&VERSION), sizeof(VERSION));

    uint32_t dim = static_cast<uint32_t>(dimension_);
    out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));

    uint32_t count = static_cast<uint32_t>(records_.size());
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));

    for (const auto& record : records_)
    {
        out.write(reinterpret_cast<const char*>(&record.id), sizeof(record.id));
        uint32_t embeddingSize = static_cast<uint32_t>(record.embedding.size());
        out.write(reinterpret_cast<const char*>(&embeddingSize), sizeof(embeddingSize));
        out.write(reinterpret_cast<const char*>(record.embedding.data()), embeddingSize * sizeof(float));
    }

    return out.good();;

}

bool VectorStore::load(const std::string& filename){
    
    std::ifstream in(filename, std::ios::binary);
    if (!in) return false;

    char magic[4];
    in.read(magic, sizeof(magic));
    if(!in) return false;
    if (std::memcmp(magic, MAGIC, sizeof(MAGIC)) != 0) return false;

    uint32_t version;
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    if(!in) return false;
    if (version != VERSION) return false;

    uint32_t dim;
    in.read(reinterpret_cast<char*>(&dim), sizeof(dim));
    if(!in) return false;

    uint32_t count;
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    if(!in) return false;

    if(dim == 0 || count > 100000000) return false;

    records_.clear();
    dimension_ = dim;

    for (uint32_t i = 0; i < count; ++i)
    {
        Record record;
        record.embedding.resize(dimension_);
        in.read(reinterpret_cast<char*>(&record.id), sizeof(record.id));

        uint32_t embeddingSize;
        in.read(reinterpret_cast<char*>(&embeddingSize), sizeof(embeddingSize));
        record.embedding.resize(embeddingSize);
        in.read(reinterpret_cast<char*>(record.embedding.data()), embeddingSize * sizeof(float));

        if(!in) return false;

        records_.push_back(std::move(record));
    }

    return in.good();
}

