add_executable(unit_tests
    test_dummy.cpp
)

target_link_libraries(unit_tests
    PRIVATE
    GTest::gtest_main
    vector_search
)

include(GoogleTest)
gtest_discover_tests(unit_tests)