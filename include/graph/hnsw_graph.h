#pragma once

#include <unordered_map>
#include <vector>
#include <random>
#include <cmath>
#include <queue>
#include <unordered_set>

#include "../../src/vector_store.h"
#include "hnsw_node.h"

class HNSWGraph
{
private:

    VectorStore& store;

    int M;               // max neighbors per node per layer — controls memory/degree
    int efConstruction;  // candidate list width used DURING insertion — controls build-time recall

    float mL;

    std::mt19937 rng;

    std::uniform_real_distribution<float> dist;

    int randomLevel();

    // one adjacency graph for each layer
    std::vector<std::unordered_map<int, std::vector<int>>> layers;

    // highest layer for each node
    std::unordered_map<int, int> nodeLevels;

    void ensureLayerExists(int Level);

    // Current entry point of the graph
    int entryPoint = -1;

    // Highest level currently present
    int maxLevel = -1;

    void updateEntryPoint(int nodeId, int level);

    float distanceToQuery(int nodeId, const std::vector<float>& query) const;

    // ef here is the search-time candidate list width, passed in by the caller —
    // NOT tied to M. Construction passes efConstruction; search() passes efSearch.
    std::vector<int> searchLayer(const std::vector<float>& query, int entryPoint, int layer, int ef);

    int greedySearch(const std::vector<float>& query, int entryNode, int layer);

    void trimNeighbors(int nodeId, int layer);

    std::vector<int> selectNeighborsHeuristic(
    int nodeId,
    const std::vector<int>& candidates);

public:

    // M: max connections per node per layer (memory/degree knob)
    // efConstruction: candidate pool width while building the graph (recall-at-build-time knob)
    HNSWGraph(VectorStore& store, int M = 16, int efConstruction = 200);

    void traverseFromTop(const std::vector<float>& query);

    void insert(int nodeId);

    // efSearch: candidate pool width at query time — independent of M and efConstruction.
    // Callers can raise this for higher recall without rebuilding the graph.
    std::vector<int> search(const std::vector<float>& query, int k, int efSearch = 100);

    int getEntryPoint() const;
    int getMaxLevel() const;
    int getNodeLevel(int nodeId) const;
    const std::vector<int>& getNeighbors(int layer, int nodeId) const;
    bool containsNode(int layer, int nodeId) const;
    const std::unordered_map<int, std::vector<int>>& getLayer(int layer) const;
};