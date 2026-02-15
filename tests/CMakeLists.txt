# Tests CMakeLists.txt
find_package(GTest CONFIG REQUIRED)

# Collect all test files
set(TEST_SOURCES
    test_matrix.cpp
)

# Create test executable
add_executable(tinyla_tests ${TEST_SOURCES})

target_link_libraries(tinyla_tests PRIVATE
    TinyLA::tinyla
    GTest::gtest
    GTest::gtest_main
    fmt::fmt
)

# Enable CTest integration
include(GoogleTest)
gtest_discover_tests(tinyla_tests)

# Custom target for running tests with verbose output
add_custom_target(run_tests
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure --verbose
    DEPENDS tinyla_tests
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    COMMENT "Running TinyLA tests..."
)
