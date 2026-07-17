#pragma once
#include <unordered_map>
#include <vector>
#include "../../src/vector_store.h"
#include "nsw_node.h"

class NSWGraph{
    private:
        VectorStore& store;
        std::unordered_map<int , GraphNode> graph;
        float distanceToQuery(int id, const std::vector<float>& query) const;
        int entryPoint = -1;
        int M;
        int efConstruction; 
        void trimNeighbors(int id);
        std::vector<int> selectNeighbors(
            int centerNode,
            const std::vector<float>& query
        ) const;
        int greedySearch(const std::vector<float>& query) const;
        std::vector<int> searchLayer(const std::vector<float>& query, int entryPoint, int ef) const;
        
        public:
        NSWGraph(VectorStore& store,
         int maxNeighbors = 16,
         int efConstruction = 200);
        size_t neighborCount(int id) const;
        const std::vector<int>& getNeighbors(int id) const;
        void insert(int id);
        std::vector<int> search(const std::vector<float>& query, int k, int efSearch = 100);
};
