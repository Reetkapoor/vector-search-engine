#include <algorithm>
#include "../../include/graph/hnsw_graph.h"

HNSWGraph::HNSWGraph(VectorStore &store, int M)
    : store(store),
      M(M),
      rng(std::random_device{}()),
      dist(0.0f, 1.0f)
{
    mL = 1.0f / std::log(M);
}

int HNSWGraph::randomLevel()
{
    float u = dist(rng);

    return static_cast<int>(-std::log(u) * mL);
}

void HNSWGraph::ensureLayerExists(int level)
{
    while (layers.size() <= level)
    {
        layers.emplace_back(); // Add a new layer
    }
}

void HNSWGraph::updateEntryPoint(int nodeId, int level)
{
    if (entryPoint == -1 || level > maxLevel)
    {
        entryPoint = nodeId;
        maxLevel = level;
    }
}

void HNSWGraph::traverseFromTop(const std::vector<float> &query)
{
    if (entryPoint == -1)
    {
        throw std::invalid_argument("No Entry Point.");
    }

    int current = entryPoint;

    for (int level = maxLevel; level > 0; level--)
    {
        current = greedySearch(query, current, level);
    }
}

float HNSWGraph::distanceToQuery(int id, const std::vector<float> &query) const
{
    const Record *record = store.findById(id);
    if (!record)
        throw std::runtime_error("Record not found in VectorStore");
    return store.computeDistance(record->embedding, query);
}

std::vector<int> HNSWGraph::searchLayer(const std::vector<float> &query, int entryPoint, int layer, int ef)
{
    std::priority_queue<std::pair<float, int>, std::vector<std::pair<float, int>>, std::greater<>> candidates;
    std::priority_queue<std::pair<float, int>> result;
    std::unordered_set<int> visited;

    float dist = distanceToQuery(entryPoint, query);

    candidates.push({dist, entryPoint});
    result.push({dist, entryPoint});

    visited.insert(entryPoint);

    while (!candidates.empty())
    {
        auto [currentDist, currentNode] = candidates.top();
        candidates.pop();

        if (result.size()>= ef && currentDist > result.top().first)
            break;

        for (int neighbor : layers[layer][currentNode])
        {
            if (visited.count(neighbor))
                continue;

            visited.insert(neighbor);

            float dist = distanceToQuery(neighbor, query);

            if (result.size() < ef || dist < result.top().first)
            {
                candidates.push({dist, neighbor});
                result.push({dist, neighbor});

                if (result.size() > ef)
                {
                    result.pop();
                }
            }
        }
    }
    std::vector<int> nearest;

    while (!result.empty())
    {
        nearest.push_back(result.top().second);
        result.pop();
    }

    std::reverse(nearest.begin(), nearest.end());

    return nearest;
}

int HNSWGraph::greedySearch(
    const std::vector<float> &query,
    int entryNode,
    int layer)
{
    int current = entryNode;
    float currentDist = distanceToQuery(current, query);

    while (true)
    {
        int best = current;
        float bestDist = currentDist;

        for (int neighbor : layers[layer][current])
        {
            float dist = distanceToQuery(neighbor, query);

            if (dist < bestDist)
            {
                best = neighbor;
                bestDist = dist;
            }
        }

        if (best == current)
            break;

        current = best;
        currentDist = bestDist;
    }

    return current;
}

void HNSWGraph::insert(int nodeId)
{
    int level = randomLevel();
    nodeLevels[nodeId] = level;
    ensureLayerExists(level);

    const Record *record = store.findById(nodeId);

    if (!record)
        throw std::runtime_error("Record not found.");

    const std::vector<float> &query = record->embedding;

    if (entryPoint == -1)
    {
        updateEntryPoint(nodeId, level);

        for (int l = 0; l <= level; l++)
        {
            layers[l][nodeId] = {};
        }

        return;
    }

    int current = entryPoint;

    for (int l = maxLevel; l > level; l--)
    {
        current = greedySearch(query, current, l);
    }
    for (int l = std::min(level, maxLevel); l >= 0; l--)
    {
        layers[l][nodeId] = {};
        std::vector<int> candidates =
            searchLayer(query, current, l, M);

        std::vector<int> neighbors =
            selectNeighborsHeuristic(nodeId, candidates);

        layers[l][nodeId] = neighbors;
        for (int neighbor : neighbors)
        {
            auto& nbrs = layers[l][neighbor];

            if (std::find(nbrs.begin(), nbrs.end(), nodeId) == nbrs.end())
            {
                nbrs.push_back(nodeId);
                nbrs = selectNeighborsHeuristic(neighbor, nbrs);
            }
        }
        if (!neighbors.empty())
            current = neighbors.front();
    }

    updateEntryPoint(nodeId, level);
}

void HNSWGraph::trimNeighbors(int nodeId, int layer)
{
    auto& neighbors = layers[layer][nodeId];

    if (neighbors.size() <= M)
        return;

    const Record* center = store.findById(nodeId);
    if (!center)
    throw std::runtime_error("Center node not found.");

    std::sort(
        neighbors.begin(),
        neighbors.end(),
        [&](int a, int b)
        {
            float da = store.computeDistance(
                center->embedding,
                store.findById(a)->embedding);

            float db = store.computeDistance(
                center->embedding,
                store.findById(b)->embedding);

            return da < db;
        });

    neighbors.resize(M);
}

std::vector<int> HNSWGraph::selectNeighborsHeuristic(
    int nodeId,
    const std::vector<int>& candidates)
{
    const Record* center = store.findById(nodeId);

    if (!center)
        throw std::runtime_error("Center node not found.");

    // Make a copy so we can sort it
    std::vector<int> sorted = candidates;

    // Sort by distance to the center node
    std::sort(
        sorted.begin(),
        sorted.end(),
        [&](int a, int b)
        {
            float da = store.computeDistance(
                center->embedding,
                store.findById(a)->embedding);

            float db = store.computeDistance(
                center->embedding,
                store.findById(b)->embedding);

            return da < db;
        });

    std::vector<int> selected;

    for (int candidate : sorted)
    {
        bool good = true;

        float distToCenter =
            store.computeDistance(
                center->embedding,
                store.findById(candidate)->embedding);

        for (int chosen : selected)
        {
            float distToChosen =
                store.computeDistance(
                    store.findById(candidate)->embedding,
                    store.findById(chosen)->embedding);

            if (distToChosen < distToCenter)
            {
                good = false;
                break;
            }
        }

        if (good)
        {
            selected.push_back(candidate);

            if (selected.size() >= M)
                break;
        }
    }

    return selected;
}

std::vector<int> HNSWGraph::search(
    const std::vector<float>& query,
    int k)
{
    if (entryPoint == -1)
        return {};

    int current = entryPoint;

    // Greedy descent
    for (int level = maxLevel; level > 0; level--)
    {
        current = greedySearch(query, current, level);
    }

    // Explore bottom layer
    std::vector<int> result =
        searchLayer(query, current, 0, std::max(k, M));

    if (result.size() > k)
    {
        result.resize(k);
    }

    return result;
}

int HNSWGraph::getEntryPoint() const
{
    return entryPoint;
}

int HNSWGraph::getMaxLevel() const
{
    return maxLevel;
}

int HNSWGraph::getNodeLevel(int nodeId) const
{
    return nodeLevels.at(nodeId);
}

bool HNSWGraph::containsNode(int layer, int nodeId) const
{
    return layers[layer].count(nodeId);
}

const std::vector<int>&
HNSWGraph::getNeighbors(int layer, int nodeId) const
{
    return layers[layer].at(nodeId);
}

const std::unordered_map<int, std::vector<int>>&
HNSWGraph::getLayer(int layer) const
{
    return layers.at(layer);
}