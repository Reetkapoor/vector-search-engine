#include <gtest/gtest.h>
#include "../src/distance.h"

TEST(DistanceTest, L2Distance)
{
    std::vector<float> a = {1.0f, 2.0f, 3.0f};
    std::vector<float> b = {1.0f, 2.0f, 3.0f};

    EXPECT_FLOAT_EQ(Distance::l2(a, b), 0.0f);
}

TEST(DistanceTest, L2DistanceDifferentVectors)
{
    std::vector<float> a = {0.0f, 0.0f};
    std::vector<float> b = {3.0f, 4.0f};

    EXPECT_FLOAT_EQ(Distance::l2(a, b), 5.0f);
}

TEST(DistanceTest, CosineSimilaritySameVector)
{
    std::vector<float> a = {1.0f, 2.0f, 3.0f};

    EXPECT_FLOAT_EQ(Distance::cosine(a, a), 1.0f);
}

TEST(DistanceTest, CosineSimilarityOrthogonalVectors)
{
    std::vector<float> a = {1.0f, 0.0f};
    std::vector<float> b = {0.0f, 1.0f};

    EXPECT_FLOAT_EQ(Distance::cosine(a, b), 0.0f);
}

TEST(DistanceTest, DimensionMismatchThrows)
{
    std::vector<float> a = {1.0f, 2.0f};
    std::vector<float> b = {1.0f};

    EXPECT_THROW(Distance::l2(a, b), std::invalid_argument);
    EXPECT_THROW(Distance::cosine(a, b), std::invalid_argument);
}