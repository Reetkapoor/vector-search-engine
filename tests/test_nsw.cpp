#include <algorithm>
#include <gtest/gtest.h>
#include "../include/graph/nsw_graph.h"

// Empty graph
TEST(NSWGraphTest, EmptyGraphSearch)
{
    VectorStore store(2);
    NSWGraph graph(store);

    auto result = graph.search({1.0f, 2.0f}, 1);

    EXPECT_TRUE(result.empty());
}

// Single node
TEST(NSWGraphTest, SingleNodeSearch)
{
    VectorStore store(2);

    store.insert(1, {1.0f, 2.0f});

    NSWGraph graph(store);

    graph.insert(1);

    auto result = graph.search({1.1f, 2.1f}, 1);

    ASSERT_EQ(result.size(), 1);
    EXPECT_EQ(result[0], 1);
}

//Bidirectional edge test
TEST(NSWGraphTest, BidirectionalEdges)
{
    VectorStore store(2);

    for(int i = 0; i < 10; i++)
    {
        store.insert(i, {float(i), float(i)});
    }

    NSWGraph graph(store);

    for(int i = 0; i < 10; i++)
    {
        graph.insert(i);
    }

    for(int i = 0; i < 10; i++)
    {
        for(int neighbor : graph.getNeighbors(i))
        {
            const auto& reverse = graph.getNeighbors(neighbor);

            EXPECT_TRUE(
                std::find(
                    reverse.begin(),
                    reverse.end(),
                    i
                ) != reverse.end()
            );
        }
    }
}

//Neighbor limit test
TEST(NSWGraphTest, NeighborLimit)
{
    VectorStore store(2);
    NSWGraph graph(store, 3);

    for(int i = 0; i < 20; i++)
    {
        store.insert(i, {float(i), float(i)});
        graph.insert(i);
    }

    for(int i = 0; i < 20; i++)
    {
        EXPECT_LE(graph.neighborCount(i), 3);
    }
}