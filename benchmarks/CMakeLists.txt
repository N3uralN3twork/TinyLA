# Benchmarks CMakeLists.txt
find_package(benchmark CONFIG REQUIRED)

# Matrix multiplication benchmarks
add_executable(bench_matmul bench_matmul.cpp)
target_link_libraries(bench_matmul PRIVATE
    TinyLA::tinyla
    benchmark::benchmark
    benchmark::benchmark_main
    fmt::fmt
)

# Statistics benchmarks (for later phases)
# add_executable(bench_statistics bench_statistics.cpp)
# target_link_libraries(bench_statistics PRIVATE
#     TinyLA::tinyla
#     benchmark::benchmark
#     benchmark::benchmark_main
#     fmt::fmt
# )

# Custom target for running all benchmarks
add_custom_target(run_benchmarks
    COMMAND bench_matmul --benchmark_format=console --benchmark_counters_tabular=true
    DEPENDS bench_matmul
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running TinyLA benchmarks..."
)

# Target for JSON output (useful for comparison scripts)
add_custom_target(run_benchmarks_json
    COMMAND bench_matmul --benchmark_format=json --benchmark_out=matmul_results.json
    DEPENDS bench_matmul
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running TinyLA benchmarks (JSON output)..."
)
