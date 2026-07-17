add_library(vector_search 
    vector_store.cpp
    distance.cpp
    graph/nsw_graph.cpp
    graph/hnsw_graph.cpp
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

add_executable(benchmark_brute
    ../benchmarks/benchmark_brute.cpp
)
add_executable(benchmark_nsw
    ../benchmarks/benchmark_nsw.cpp
)
add_executable(benchmark_hnsw
    ../benchmarks/benchmark_hnsw.cpp
)


target_link_libraries(benchmark_brute
    PRIVATE
    vector_search
)
target_link_libraries(benchmark_nsw
    PRIVATE
    vector_search
)
target_link_libraries(benchmark_hnsw
    PRIVATE
    vector_search
)