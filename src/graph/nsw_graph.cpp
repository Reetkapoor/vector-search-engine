#include <stdexcept>
#include <algorithm>
#include <queue>
#include <unordered_set>
#include "../../include/graph/nsw_graph.h"
#include "../../src/vector_store.h"

NSWGraph::NSWGraph(VectorStore& store, int maxNeighbors, int efConstruction)
    : store(store), M(maxNeighbors), efConstruction(efConstruction) {}

float NSWGraph::distanceToQuery(int id, const std::vector<float>& query) const {
    const Record* record = store.findById(id);
    if (!record) throw std::runtime_error("Record not found in VectorStore");
    return store.computeDistance(record->embedding, query);
}

void NSWGraph::trimNeighbors(int nodeId)
{
    auto& neighbors = graph[nodeId].neighbors;

    if (neighbors.size() <= M)
        return;

    const Record* nodeRecord = store.findById(nodeId);

    std::sort(
        neighbors.begin(),
        neighbors.end(),
        [&](int a, int b)
        {
            return store.computeDistance(nodeRecord->embedding, store.findById(a)->embedding)
                 < store.computeDistance(nodeRecord->embedding, store.findById(b)->embedding);
        });

    neighbors.resize(M);
}

// Real beam search over the flat graph — equivalent to HNSWGraph::searchLayer,
// minus the layer indexing. This replaces both the old greedySearch and the
// old selectNeighbors shortcut.
std::vector<int> NSWGraph::searchLayer(const std::vector<float>& query, int entryPoint, int efSearch) const
{
    std::priority_queue<std::pair<float, int>, std::vector<std::pair<float, int>>, std::greater<>> candidates;
    std::priority_queue<std::pair<float, int>> result; // max-heap, worst on top

    std::unordered_set<int> visited;

    float d0 = distanceToQuery(entryPoint, query);
    candidates.push({d0, entryPoint});
    result.push({d0, entryPoint});
    visited.insert(entryPoint);

    while (!candidates.empty())
    {
        auto [currentDist, currentNode] = candidates.top();
        candidates.pop();

        if (result.size() >= (size_t)efSearch && currentDist > result.top().first)
            break;

        for (int neighbor : graph.at(currentNode).neighbors)
        {
            if (visited.count(neighbor))
                continue;
            visited.insert(neighbor);

            float d = distanceToQuery(neighbor, query);

            if (result.size() < (size_t)efSearch || d < result.top().first)
            {
                candidates.push({d, neighbor});
                result.push({d, neighbor});

                if (result.size() > (size_t)efSearch)
                    result.pop();
            }
        }
    }

    std::vector<int> nearest;
    nearest.reserve(result.size());
    while (!result.empty())
    {
        nearest.push_back(result.top().second);
        result.pop();
    }
    std::reverse(nearest.begin(), nearest.end()); // closest first

    return nearest;
}

void NSWGraph::insert(int id)
{
    if (graph.empty())
    {
        graph[id] = {id, {}};
        entryPoint = id;
        return;
    }

    const Record* newRecord = store.findById(id);
    if (!newRecord) throw std::runtime_error("Record not found in VectorStore");

    graph[id] = GraphNode{id, {}};

    // Real candidate search: beam search from the entry point using ef,
    // not a single greedy hop-chain.
    std::vector<int> candidates = searchLayer(newRecord->embedding, entryPoint, efConstruction);

    // Take the closest M of the candidates found as neighbors to connect.
    std::vector<int> selected = candidates;
    if (selected.size() > (size_t)M)
        selected.resize(M);

    for (int neighbor : selected)
    {
        graph[id].neighbors.push_back(neighbor);
        graph[neighbor].neighbors.push_back(id);
        trimNeighbors(neighbor);
    }

    trimNeighbors(id);
}

std::vector<int> NSWGraph::search(const std::vector<float>& query, int k, int efSearch)
{
    if (graph.empty()) return {};

    // Use the same beam search, with ef sized to at least k (or larger for recall).
    std::vector<int> result = searchLayer(query, entryPoint, efSearch);

    if ((int)result.size() > k)
        result.resize(k);

    return result;
}

size_t NSWGraph::neighborCount(int id) const
{
    auto it = graph.find(id);
    if (it == graph.end()) return 0;
    return it->second.neighbors.size();
}

const std::vector<int>& NSWGraph::getNeighbors(int id) const
{
    return graph.at(id).neighbors;
}


// #include <stdexcept>
// #include <algorithm>
// #include "../../include/graph/nsw_graph.h"
// #include "../../src/vector_store.h"

// NSWGraph::NSWGraph(VectorStore& store , int maxNeighbors) : store(store), M(maxNeighbors) {}

// float NSWGraph::distanceToQuery(int id, const std::vector<float>& query) const {
//     const Record* record = store.findById(id);
//     if(!record) throw std::runtime_error("Record not found in VectorStore");
//     return store.computeDistance(record->embedding, query);

// }

// void NSWGraph::trimNeighbors(int nodeId)
// {
//     auto& neighbors = graph[nodeId].neighbors;

//     if(neighbors.size() <= M)
//         return;

//     const Record* nodeRecord = store.findById(nodeId);

//     std::sort(
//         neighbors.begin(),
//         neighbors.end(),
//         [&](int a, int b)
//         {
//             return store.computeDistance(
//                 nodeRecord->embedding,
//                 store.findById(a)->embedding
//             )
//             <
//             store.computeDistance(
//                 nodeRecord->embedding,
//                 store.findById(b)->embedding
//             );
//         });

//     neighbors.resize(M);
// }

// std::vector<int> NSWGraph::selectNeighbors(
//     int centerNode,
//     const std::vector<float>& query
// ) const
// {
//     std::vector<int> candidates;

//     candidates.push_back(centerNode);

//     for(int neighbor : graph.at(centerNode).neighbors)
//         candidates.push_back(neighbor);

//     std::sort(
//         candidates.begin(),
//         candidates.end(),
//         [&](int a, int b)
//         {
//             return distanceToQuery(a, query)
//                 < distanceToQuery(b, query);
//         });

//     if(candidates.size() > M)
//         candidates.resize(M);

//     return candidates;
// }

// int NSWGraph::greedySearch(const std::vector<float>& query) const{
//     int current = entryPoint;
//     float currentDistance = distanceToQuery(current, query);

//     bool improved = true;
//     while(improved){
//         improved = false;
//         for(int neighborId : graph.at(current).neighbors){
//             float neighborDistance = distanceToQuery(neighborId, query);

//             if(neighborDistance < currentDistance){
//                 current = neighborId;
//                 currentDistance = neighborDistance;
//                 improved = true;
//             }
//         }
//     }
//     return current;
// }

// void NSWGraph::insert(int id){
//     if(graph.empty()){
//         graph[id] = {id, {}};
//         entryPoint = id;
//         return;
//     }
//     const Record* newRecord = store.findById(id);
//     if(!newRecord) throw std::runtime_error("Record not found in VectorStore");

//     graph[id] = GraphNode{id, {}};
//     int current = greedySearch(newRecord->embedding);
    
//     auto selected =
//     selectNeighbors(current, newRecord->embedding);

//     for(int neighbor : selected)
//     {
//         graph[id].neighbors.push_back(neighbor);
//         graph[neighbor].neighbors.push_back(id);

//         trimNeighbors(neighbor);
//     }

//     trimNeighbors(id);
// }

// std::vector<int> NSWGraph::search(const std::vector<float>& query, int k){
//     if(graph.empty()) return {};

//     int closest = greedySearch(query);
//     auto neighbors = selectNeighbors(closest, query);
    
//     if(neighbors.size()>k) neighbors.resize(k);
//     return neighbors;
// }

// size_t NSWGraph::neighborCount(int id) const
// {
//     auto it = graph.find(id);

//     if(it == graph.end())
//         return 0;

//     return it->second.neighbors.size();
// }

// const std::vector<int>& NSWGraph::getNeighbors(int id) const
// {
//     return graph.at(id).neighbors;
// }


