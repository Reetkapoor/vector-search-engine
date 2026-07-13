#include <stdexcept>
#include <algorithm>
#include "../../include/graph/nsw_graph.h"
#include "../../src/vector_store.h"

NSWGraph::NSWGraph(VectorStore& store , int maxNeighbors) : store(store), M(maxNeighbors) {}

float NSWGraph::distanceToQuery(int id, const std::vector<float>& query) const {
    const Record* record = store.findById(id);
    if(!record) throw std::runtime_error("Record not found in VectorStore");
    return store.computeDistance(record->embedding, query);

}

void NSWGraph::trimNeighbors(int nodeId)
{
    auto& neighbors = graph[nodeId].neighbors;

    if(neighbors.size() <= M)
        return;

    const Record* nodeRecord = store.findById(nodeId);

    std::sort(
        neighbors.begin(),
        neighbors.end(),
        [&](int a, int b)
        {
            return store.computeDistance(
                nodeRecord->embedding,
                store.findById(a)->embedding
            )
            <
            store.computeDistance(
                nodeRecord->embedding,
                store.findById(b)->embedding
            );
        });

    neighbors.resize(M);
}

std::vector<int> NSWGraph::selectNeighbors(
    int centerNode,
    const std::vector<float>& query
) const
{
    std::vector<int> candidates;

    candidates.push_back(centerNode);

    for(int neighbor : graph.at(centerNode).neighbors)
        candidates.push_back(neighbor);

    std::sort(
        candidates.begin(),
        candidates.end(),
        [&](int a, int b)
        {
            return distanceToQuery(a, query)
                < distanceToQuery(b, query);
        });

    if(candidates.size() > M)
        candidates.resize(M);

    return candidates;
}

int NSWGraph::greedySearch(const std::vector<float>& query) const{
    int current = entryPoint;
    float currentDistance = distanceToQuery(current, query);

    bool improved = true;
    while(improved){
        improved = false;
        for(int neighborId : graph.at(current).neighbors){
            float neighborDistance = distanceToQuery(neighborId, query);

            if(neighborDistance < currentDistance){
                current = neighborId;
                currentDistance = neighborDistance;
                improved = true;
            }
        }
    }
    return current;
}

void NSWGraph::insert(int id){
    if(graph.empty()){
        graph[id] = {id, {}};
        entryPoint = id;
        return;
    }
    const Record* newRecord = store.findById(id);
    if(!newRecord) throw std::runtime_error("Record not found in VectorStore");

    graph[id] = GraphNode{id, {}};
    int current = greedySearch(newRecord->embedding);
    
    auto selected =
    selectNeighbors(current, newRecord->embedding);

    for(int neighbor : selected)
    {
        graph[id].neighbors.push_back(neighbor);
        graph[neighbor].neighbors.push_back(id);

        trimNeighbors(neighbor);
    }

    trimNeighbors(id);
}

std::vector<int> NSWGraph::search(const std::vector<float>& query, int k){
    if(graph.empty()) return {};

    int closest = greedySearch(query);
    auto neighbors = selectNeighbors(closest, query);
    
    if(neighbors.size()>k) neighbors.resize(k);
    return neighbors;
}

size_t NSWGraph::neighborCount(int id) const
{
    auto it = graph.find(id);

    if(it == graph.end())
        return 0;

    return it->second.neighbors.size();
}

const std::vector<int>& NSWGraph::getNeighbors(int id) const
{
    return graph.at(id).neighbors;
}


