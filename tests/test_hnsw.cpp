#include <gtest/gtest.h>
#include "../include/graph/hnsw_graph.h"

TEST(HNSWGraph, EmptyGraphSearch)
{
    VectorStore store(4);

    HNSWGraph graph(store);

    auto result = graph.search({1,2,3,4},5);

    EXPECT_TRUE(result.empty());
}

TEST(HNSWGraph, SingleInsertion)
{
    VectorStore store(4);

    store.insert(1,{1,2,3,4});

    HNSWGraph graph(store);

    graph.insert(1);

    EXPECT_EQ(graph.getEntryPoint(),1);

    EXPECT_GE(graph.getMaxLevel(),0);

    EXPECT_TRUE(
        graph.containsNode(
            0,
            1));
}

TEST(HNSWGraph, NodeExistsInEveryLayer)
{
    VectorStore store(4);

    store.insert(1,{1,2,3,4});

    HNSWGraph graph(store);

    graph.insert(1);

    int level =
        graph.getNodeLevel(1);

    for(int l=0;l<=level;l++)
    {
        EXPECT_TRUE(
            graph.containsNode(
                l,
                1));
    }
}

TEST(HNSWGraph, NeighborLimit)
{
    constexpr int DIM = 4;
    constexpr int M = 8;

    VectorStore store(DIM);
    HNSWGraph graph(store, M);

    for (int i = 0; i < 100; i++)
    {
        store.insert(i, {
            static_cast<float>(i),
            static_cast<float>(i + 1),
            static_cast<float>(i + 2),
            static_cast<float>(i + 3)
        });

        graph.insert(i);
    }

    for (int layer = 0; layer <= graph.getMaxLevel(); layer++)
    {
        const auto& currentLayer = graph.getLayer(layer);

        for (const auto& [nodeId, neighbors] : currentLayer)
        {
            EXPECT_LE(neighbors.size(), M)
                << "Node " << nodeId
                << " exceeded max neighbors in layer "
                << layer;
        }
    }
}

TEST(HNSWGraph, BasicSearch)
{
    constexpr int DIM = 2;

    VectorStore store(DIM);
    HNSWGraph graph(store);

    for (int i = 0; i < 10; i++)
    {
        store.insert(i, {
            static_cast<float>(i),
            static_cast<float>(i)
        });

        graph.insert(i);
    }

    std::vector<float> query = {5.0f, 5.0f};

    auto result = graph.search(query, 3);

    EXPECT_FALSE(result.empty());

    EXPECT_LE(result.size(), 3);

    for (int id : result)
    {
        EXPECT_NE(store.findById(id), nullptr);
    }
}

TEST(HNSWGraph, ExactMatchSearch)
{
    constexpr int DIM = 2;

    VectorStore store(DIM);
    HNSWGraph graph(store);

    store.insert(1, {0.f, 0.f});
    store.insert(2, {10.f, 10.f});
    store.insert(3, {20.f, 20.f});

    graph.insert(1);
    graph.insert(2);
    graph.insert(3);

    auto result = graph.search({10.f, 10.f}, 1);

    ASSERT_FALSE(result.empty());

    EXPECT_EQ(result.front(), 2);
}

TEST(HNSWGraph, InsertHundredVectors)
{
    constexpr int DIM = 16;

    VectorStore store(DIM);
    HNSWGraph graph(store);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    for (int id = 0; id < 100; id++)
    {
        std::vector<float> vec(DIM);

        for (float &x : vec)
            x = dist(rng);

        store.insert(id, vec);
        graph.insert(id);
    }

    std::vector<float> query(DIM);

    for (float &x : query)
        x = dist(rng);

    auto result = graph.search(query, 5);

    EXPECT_FALSE(result.empty());

    EXPECT_LE(result.size(), 5);

    for (int id : result)
    {
        EXPECT_NE(store.findById(id), nullptr);
    }
}