#include <vector>
#include <cstddef>
#include <string>
#include "record.h"
#include "search_result.h"
#include "metric.h"


class VectorStore {
    private:
        size_t dimension_;
        std::vector<Record> records_;

public:
    VectorStore();
    explicit VectorStore(size_t dimension);
    bool insert(int id, const std::vector<float>& embedding);
    bool erase(int id);
    const Record* findById(int id) const;
    const std::vector<Record> getAll() const;

    std::vector<SearchResult> search(
        const std::vector<float>& query,
        size_t k,
        Metric metric
    ) const;

    bool save(const std::string& filename) const;
    bool load(const std::string& filename);
};