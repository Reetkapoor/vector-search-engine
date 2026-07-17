add_executable(unit_tests
    test_distance.cpp
    test_vector_store.cpp
    test_persistence.cpp
    test_nsw.cpp
    test_hnsw.cpp
)

target_link_libraries(unit_tests
    PRIVATE
    GTest::gtest_main
    vector_search
)

include(GoogleTest)
gtest_discover_tests(unit_tests)