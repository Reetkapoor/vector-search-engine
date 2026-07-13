add_library(vector_search 
    vector_store.cpp
    distance.cpp
    graph/nsw_graph.cpp
)

target_include_directories(vector_search
    PUBLIC
    ${PROJECT_SOURCE_DIR}/include
)

add_executable(vector_db
    main.cpp
)

target_link_libraries(vector_db
    PRIVATE
    vector_search
)

add_executable(benchmark
    ../benchmarks/benchmark.cpp
)

target_link_libraries(benchmark
    PRIVATE
    vector_search
)