#include <gtest/gtest.h>
#include <cstdio>          // std::remove
#include <fstream>        // std::ofstream, std::ifstream
#include <cstdint>         // uint32_t
#include "../src/vector_store.h"

TEST(PersistenceTest, SaveLoadEquality)
{
    VectorStore store(3);

    EXPECT_TRUE(store.insert(1, {1.0f, 2.0f, 3.0f}));
    EXPECT_TRUE(store.insert(2, {4.0f, 5.0f, 6.0f}));

    EXPECT_TRUE(store.save("test_vectors.bin"));

    VectorStore loaded;

    EXPECT_TRUE(loaded.load("test_vectors.bin"));

    auto original = store.getAll();
    auto restored = loaded.getAll();

    ASSERT_EQ(original.size(), restored.size());

    for (size_t i = 0; i < original.size(); ++i)
    {
        EXPECT_EQ(original[i].id, restored[i].id);
        EXPECT_EQ(original[i].embedding, restored[i].embedding);
    }

    std::remove("test_vectors.bin");
}

//invalid magic number
TEST(PersistenceTest, InvalidMagicNumber)
{
    std::ofstream out("bad.bin", std::ios::binary);

    char magic[4] = {'B','A','D','!'};
    out.write(magic, 4);

    out.close();

    VectorStore store;

    EXPECT_FALSE(store.load("bad.bin"));

    std::remove("bad.bin");
}

//wrong version
TEST(PersistenceTest, WrongVersion)
{
    std::ofstream out("wrong_version.bin", std::ios::binary);

    char magic[4] = {'V','E','C','S'};
    out.write(magic, 4);

    uint32_t version = 999;
    out.write(reinterpret_cast<char*>(&version), sizeof(version));

    out.close();

    VectorStore store;

    EXPECT_FALSE(store.load("wrong_version.bin"));

    std::remove("wrong_version.bin");
}

//truncated file 
TEST(PersistenceTest, TruncatedFile)
{
    std::ofstream out("truncated.bin", std::ios::binary);

    char magic[4] = {'V','E','C','S'};
    out.write(magic, 4);

    uint32_t version = 1;
    uint32_t dim = 3;
    uint32_t count = 1;

    out.write(reinterpret_cast<char*>(&version), sizeof(version));
    out.write(reinterpret_cast<char*>(&dim), sizeof(dim));
    out.write(reinterpret_cast<char*>(&count), sizeof(count));

    int id = 42;
    out.write(reinterpret_cast<char*>(&id), sizeof(id));

    float value = 1.5f;      // only one float instead of three
    out.write(reinterpret_cast<char*>(&value), sizeof(value));

    out.close();

    VectorStore store;

    EXPECT_FALSE(store.load("truncated.bin"));

    std::remove("truncated.bin");
}