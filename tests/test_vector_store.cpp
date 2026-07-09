#include <gtest/gtest.h>
#include "../src/vector_store.h"

TEST(VectorStoreTest, InsertRecord)
{
    VectorStore db(3);

    EXPECT_TRUE(db.insert(1, {1.0f, 2.0f, 3.0f}));
}

TEST(VectorStoreTest, RejectDuplicateID)
{
    VectorStore db(3);

    db.insert(1, {1.0f, 2.0f, 3.0f});

    EXPECT_FALSE(db.insert(1, {4.0f, 5.0f, 6.0f}));
}

TEST(VectorStoreTest, RejectWrongDimension)
{
    VectorStore db(3);

    EXPECT_FALSE(db.insert(1, {1.0f, 2.0f}));
}

TEST(VectorStoreTest, FindByID)
{
    VectorStore db(3);

    db.insert(42, {1.0f, 2.0f, 3.0f});

    const Record* record = db.findById(42);

    ASSERT_NE(record, nullptr);
    EXPECT_EQ(record->id, 42);
}

TEST(VectorStoreTest, EraseExistingRecord)
{
    VectorStore db(3);

    db.insert(1, {1.0f, 2.0f, 3.0f});

    EXPECT_TRUE(db.erase(1));
    EXPECT_EQ(db.findById(1), nullptr);
}

TEST(VectorStoreTest, EraseNonExistingRecord)
{
    VectorStore db(3);

    EXPECT_FALSE(db.erase(100));
}

TEST(VectorStoreTest, GetAllRecords)
{
    VectorStore db(3);

    db.insert(1, {1,2,3});
    db.insert(2, {4,5,6});

    auto records = db.getAll();

    EXPECT_EQ(records.size(), 2);
}

TEST(VectorStoreTest, SearchL2)
{
    VectorStore db(2);

    db.insert(1, {0,0});
    db.insert(2, {1,1});
    db.insert(3, {5,5});

    auto results = db.search({0,0}, 2, Metric::L2);

    ASSERT_EQ(results.size(), 2);

    EXPECT_EQ(results[0].id, 1);
    EXPECT_EQ(results[1].id, 2);
}

TEST(VectorStoreTest, SearchCosine)
{
    VectorStore db(2);

    db.insert(1, {1,0});
    db.insert(2, {1,1});
    db.insert(3, {0,1});

    auto results = db.search({1,0}, 2, Metric::Cosine);

    ASSERT_EQ(results.size(), 2);

    EXPECT_EQ(results[0].id, 1);
}

TEST(VectorStoreTest, SearchWrongDimensionThrows)
{
    VectorStore db(3);

    db.insert(1, {1,2,3});

    EXPECT_THROW(
        db.search({1,2}, 1, Metric::L2),
        std::invalid_argument
    );
}