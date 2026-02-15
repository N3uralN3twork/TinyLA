cmake_minimum_required(VERSION 3.25)
project(TinyLA VERSION 0.1.0 LANGUAGES CXX)

# ============================================================================
# Compiler Configuration
# ============================================================================
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_C_COMPILER "C:/msys64/mingw64/bin/gcc.exe")
set(CMAKE_CXX_COMPILER "C:/msys64/mingw64/bin/g++.exe")

# vcpkg triplet (set before find_package calls if not using toolchain)
set(VCPKG_TARGET_TRIPLET "x64-mingw-dynamic" CACHE STRING "vcpkg triplet")

# ============================================================================
# Build Options
# ============================================================================
option(TINYLA_BUILD_TESTS "Build unit tests" ON)
option(TINYLA_BUILD_BENCHMARKS "Build benchmarks" ON)
option(TINYLA_ENABLE_OPENMP "Enable OpenMP for parallelization" ON)
option(TINYLA_ENABLE_AVX2 "Enable AVX2 SIMD instructions" ON)

# ============================================================================
# Compiler Flags
# ============================================================================
# Base flags for all builds
add_compile_options(
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -Wsign-conversion
)

# Release optimizations
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O2 -g -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g")

# SIMD flags (Intel Ultra 7 supports AVX2 and AVX-512, but AVX2 is more portable)
if(TINYLA_ENABLE_AVX2)
    add_compile_options(-mavx2 -mfma)
    add_compile_definitions(TINYLA_AVX2_ENABLED)
endif()

# OpenMP
if(TINYLA_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        add_compile_definitions(TINYLA_OPENMP_ENABLED)
    else()
        message(WARNING "OpenMP requested but not found")
    endif()
endif()

# ============================================================================
# Dependencies
# ============================================================================
find_package(fmt CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)

# ============================================================================
# TinyLA Library (header-only for now)
# ============================================================================
add_library(tinyla INTERFACE)
target_include_directories(tinyla INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(tinyla INTERFACE fmt::fmt)

if(OpenMP_CXX_FOUND AND TINYLA_ENABLE_OPENMP)
    target_link_libraries(tinyla INTERFACE OpenMP::OpenMP_CXX)
endif()

# Alias for consistent naming
add_library(TinyLA::tinyla ALIAS tinyla)

# ============================================================================
# Tests
# ============================================================================
if(TINYLA_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ============================================================================
# Benchmarks
# ============================================================================
if(TINYLA_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# ============================================================================
# Summary
# ============================================================================
message(STATUS "")
message(STATUS "TinyLA Configuration:")
message(STATUS "  Version:        ${PROJECT_VERSION}")
message(STATUS "  Build type:     ${CMAKE_BUILD_TYPE}")
message(STATUS "  Compiler:       ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "  C++ Standard:   ${CMAKE_CXX_STANDARD}")
message(STATUS "  AVX2 enabled:   ${TINYLA_ENABLE_AVX2}")
message(STATUS "  OpenMP found:   ${OpenMP_CXX_FOUND}")
message(STATUS "  Build tests:    ${TINYLA_BUILD_TESTS}")
message(STATUS "  Build benchmarks: ${TINYLA_BUILD_BENCHMARKS}")
message(STATUS "")
