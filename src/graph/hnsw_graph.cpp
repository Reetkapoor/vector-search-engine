//hnsw_graph.cpp
#include <algorithm>
#include "../../include/graph/hnsw_graph.h"

HNSWGraph::HNSWGraph(VectorStore &store, int M, int efConstruction)
    : store(store),
      M(M),
      efConstruction(efConstruction),
      rng(std::random_device{}()),
      dist(0.0f, 1.0f)
{
    mL = 1.0f / std::log(M);
}

int HNSWGraph::randomLevel()
{
    float u = dist(rng);

    // Guard against the (rare) case where the RNG returns exactly 0.0,
    // which would make -log(u) infinite and the cast to int UB.
    while (u <= 0.0f)
        u = dist(rng);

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

        if (result.size()>= (size_t)ef && currentDist > result.top().first)
            break;

        // .at() instead of operator[] — a missing (layer, node) entry now throws
        // loudly instead of silently creating an empty adjacency list. This is
        // exactly the class of bug that caused the earlier upper-layer breakage,
        // so keeping this defensive is worth the tiny lookup cost.
        for (int neighbor : layers[layer].at(currentNode))
        {
            if (visited.count(neighbor))
                continue;

            visited.insert(neighbor);

            float dist = distanceToQuery(neighbor, query);

            if (result.size() < (size_t)ef || dist < result.top().first)
            {
                candidates.push({dist, neighbor});
                result.push({dist, neighbor});

                if (result.size() > (size_t)ef)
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

        for (int neighbor : layers[layer].at(current))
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

    // If this node's level exceeds the old maxLevel, the layers between
// `level` and (old) `maxLevel` are brand new — this node is the only
// occupant there (maxLevel tracks the highest level reached so far,
// so nothing else can exist above it yet). No search possible/needed;
// just register empty adjacency lists.
for (int l = level; l > maxLevel; l--)
{
    layers[l][nodeId] = {};
}
// From here down, `current` is guaranteed to be a node that actually
// participates in layer min(level, maxLevel) and below, so searchLayer
// has a valid entry point to start from.
    for (int l = std::min(level, maxLevel); l >= 0; l--)
    {
        layers[l][nodeId] = {};

        // FIX: was `searchLayer(query, current, l, M)` — construction-time
        // candidate width must be efConstruction, not the neighbor-count cap M.
        std::vector<int> candidates =
            searchLayer(query, current, l, efConstruction);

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

    if (neighbors.size() <= (size_t)M)
        return;

    const Record* center = store.findById(nodeId);
    if (!center)
        throw std::runtime_error("Center node not found.");

    // FIX: precompute each candidate's distance-to-center ONCE instead of
    // recomputing it inside the sort comparator on every comparison
    // (O(n log n) recomputations -> O(n)). At dim=768 this was the dominant
    // cost during construction.
    std::unordered_map<int, float> distCache;
    distCache.reserve(neighbors.size());
    for (int n : neighbors)
        distCache[n] = store.computeDistance(center->embedding, store.findById(n)->embedding);

    std::sort(
        neighbors.begin(),
        neighbors.end(),
        [&](int a, int b)
        {
            return distCache[a] < distCache[b];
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

    // FIX: cache distance-to-center for every candidate once, up front,
    // instead of recomputing it twice per comparator call during sort.
    std::unordered_map<int, float> distToCenterCache;
    distToCenterCache.reserve(sorted.size());
    for (int c : sorted)
        distToCenterCache[c] = store.computeDistance(center->embedding, store.findById(c)->embedding);

    std::sort(
        sorted.begin(),
        sorted.end(),
        [&](int a, int b)
        {
            return distToCenterCache[a] < distToCenterCache[b];
        });

    std::vector<int> selected;

    for (int candidate : sorted)
    {
        bool good = true;

        float distToCenter = distToCenterCache[candidate];
        const std::vector<float>& candidateEmbedding = store.findById(candidate)->embedding;

        for (int chosen : selected)
        {
            // This distance (candidate <-> chosen) is inherently pairwise and
            // can't be precomputed the same way — it's genuinely O(selected)
            // new pairs per candidate, which is correct/expected for the
            // diversity heuristic. Left as-is.
            float distToChosen =
                store.computeDistance(
                    candidateEmbedding,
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

            if (selected.size() >= (size_t)M)
                break;
        }
    }

    return selected;
}

std::vector<int> HNSWGraph::search(
    const std::vector<float>& query,
    int k,
    int efSearch)
{
    if (entryPoint == -1)
        return {};

    int current = entryPoint;

    // Greedy descent
    for (int level = maxLevel; level > 0; level--)
    {
        current = greedySearch(query, current, level);
    }

    std::vector<int> result =
        searchLayer(query, current, 0, std::max(k, efSearch));

    if ((int)result.size() > k)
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