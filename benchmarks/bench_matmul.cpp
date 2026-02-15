#include <benchmark/benchmark.h>
#include <tinyla/matrix.hpp>
#include <random>
#include <string>
#include <cmath>

#ifdef TINYLA_OPENMP_ENABLED
#include <omp.h>
#endif

using namespace tinyla;

// ============================================================================
// System Information (printed once at startup)
// ============================================================================

namespace {

struct SystemInfo {
    SystemInfo() {
        fmt::print("\n");
        fmt::print("╔══════════════════════════════════════════════════════════════╗\n");
        fmt::print("║                    TinyLA Benchmark Suite                    ║\n");
        fmt::print("╠══════════════════════════════════════════════════════════════╣\n");

        // Compiler info
        fmt::print("║  Compiler: GCC {}.{}.{}",
                   __GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__);
        fmt::print("{:>40}║\n", "");

        // C++ standard
        fmt::print("║  C++ Standard: C++{:<43}║\n",
                   (__cplusplus / 100) % 100);

        // SIMD support
        #if defined(TINYLA_AVX2_ENABLED)
        fmt::print("║  SIMD: AVX2 + FMA enabled{:>36}║\n", "");
        #else
        fmt::print("║  SIMD: Disabled{:>47}║\n", "");
        #endif

        // OpenMP support
        #if defined(TINYLA_OPENMP_ENABLED)
        fmt::print("║  OpenMP: Enabled ({} threads available){:>22}║\n",
                   omp_get_max_threads(), "");
        #else
        fmt::print("║  OpenMP: Disabled{:>45}║\n", "");
        #endif

        // Cache size hints (typical values, could be detected at runtime)
        fmt::print("║  Assumed L1d: 32 KB, L2: 256 KB, L3: ~12 MB{:>18}║\n", "");

        fmt::print("╠══════════════════════════════════════════════════════════════╣\n");
        fmt::print("║  Metrics reported:                                           ║\n");
        fmt::print("║    FLOPS    - Floating point ops/sec (2*n³ per multiply)     ║\n");
        fmt::print("║    Bytes    - Memory bytes touched per iteration             ║\n");
        fmt::print("║    GB/s     - Memory bandwidth achieved                      ║\n");
        fmt::print("║    n        - Matrix dimension                               ║\n");
        fmt::print("║    L1_fit   - 1 if working set fits in L1, 0 otherwise       ║\n");
        fmt::print("╚══════════════════════════════════════════════════════════════╝\n");
        fmt::print("\n");
    }
};

// Static instance to print info once at startup
[[maybe_unused]] static SystemInfo system_info;

}  // anonymous namespace

// ============================================================================
// Random Matrix Generation
// ============================================================================

/// Fill a matrix with random values in [0, 1)
void fill_random(Matrix& m, unsigned int seed = 42) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(0.0, 1.0);

    for (std::size_t i = 0; i < m.rows(); ++i) {
        for (std::size_t j = 0; j < m.cols(); ++j) {
            m(i, j) = dist(gen);
        }
    }
}

// ============================================================================
// Benchmark Helper Macro
// ============================================================================

/// Cache sizes in bytes (typical desktop values)
constexpr std::size_t L1_CACHE_SIZE = 32 * 1024;       // 32 KB
constexpr std::size_t L2_CACHE_SIZE = 256 * 1024;      // 256 KB
constexpr std::size_t L3_CACHE_SIZE = 12 * 1024 * 1024; // 12 MB

/// Calculate working set size for matmul: 3 matrices of n x n doubles
constexpr std::size_t working_set_bytes(std::size_t n) {
    return 3 * n * n * sizeof(double);
}

/// Check if working set fits in a given cache level
constexpr bool fits_in_cache(std::size_t n, std::size_t cache_size) {
    return working_set_bytes(n) <= cache_size;
}

/*
 * MATMUL_BENCHMARK - Macro to generate benchmark functions with standard metrics
 *
 * @param bench_name  The benchmark function name (e.g., BM_MatMul_Naive_IJK)
 * @param matmul_func The matrix multiplication function to benchmark
 * @param description A short description printed in verbose mode
*/
#define MATMUL_BENCHMARK(bench_name, matmul_func, description)                    \
static void bench_name(benchmark::State& state) {                                 \
    const auto n = static_cast<std::size_t>(state.range(0));                      \
                                                                                  \
    /* Setup: create and fill matrices */                                         \
    Matrix A(n, n);                                                               \
    Matrix B(n, n);                                                               \
    fill_random(A, 42);                                                           \
    fill_random(B, 123);                                                          \
                                                                                  \
    /* Pre-allocate result to measure steady-state performance */                 \
    Matrix C(n, n);                                                               \
                                                                                  \
    /* Warm-up run (important for cache effects) */                               \
    C = matmul_func(A, B);                                                        \
    benchmark::DoNotOptimize(C.data());                                           \
                                                                                  \
    /* Timed runs */                                                              \
    for (auto _ : state) {                                                        \
        C = matmul_func(A, B);                                                    \
        benchmark::DoNotOptimize(C.data());                                       \
        benchmark::ClobberMemory();                                               \
    }                                                                             \
                                                                                  \
    /* === Metrics === */                                                         \
                                                                                  \
    /* FLOPs: matrix multiply is 2*n³ (n³ multiplies + n³ adds) */                \
    const double flops = 2.0 * std::pow(static_cast<double>(n), 3);               \
    state.counters["FLOPS"] = benchmark::Counter(                                 \
        flops, benchmark::Counter::kIsIterationInvariantRate);                    \
                                                                                  \
    /* Memory bytes: we read A and B, write C (minimum, ignoring cache) */        \
    /* In practice, naive algorithms read B multiple times */                     \
    const double bytes_min = 3.0 * static_cast<double>(n * n * sizeof(double));   \
    state.counters["Bytes"] = benchmark::Counter(                                 \
        bytes_min, benchmark::Counter::kDefaults);                                \
                                                                                  \
    /* Memory bandwidth (theoretical minimum) */                                  \
    state.counters["GB/s"] = benchmark::Counter(                                  \
        bytes_min, benchmark::Counter::kIsIterationInvariantRate,                 \
        benchmark::Counter::kIs1000);                                             \
                                                                                  \
    /* Matrix dimension for easy filtering */                                     \
    state.counters["n"] = static_cast<double>(n);                                 \
                                                                                  \
    /* Cache fit indicators */                                                    \
    state.counters["L1_fit"] = fits_in_cache(n, L1_CACHE_SIZE) ? 1.0 : 0.0;       \
    state.counters["L2_fit"] = fits_in_cache(n, L2_CACHE_SIZE) ? 1.0 : 0.0;       \
    state.counters["L3_fit"] = fits_in_cache(n, L3_CACHE_SIZE) ? 1.0 : 0.0;       \
                                                                                  \
    /* Items processed (for throughput calculations) */                           \
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations()));            \
    state.SetBytesProcessed(                                                      \
        static_cast<int64_t>(state.iterations() * bytes_min));                    \
                                                                                  \
    /* Label for the benchmark */                                                 \
    state.SetLabel(description);                                                  \
}

/**
 * REGISTER_MATMUL_BENCHMARK - Register a matmul benchmark with standard sizes
 *
 * Sizes are chosen to span cache boundaries:
 *   - 32x32:   24 KB working set (fits in L1)
 *   - 64x64:   96 KB working set (fits in L2)
 *   - 128x128: 384 KB working set (exceeds L2, fits in L3)
 *   - 256x256: 1.5 MB working set (fits in L3)
 *   - 512x512: 6 MB working set (fits in L3)
 *   - 1024x1024: 24 MB working set (exceeds L3)
 */
#define REGISTER_MATMUL_BENCHMARK(bench_name)     \
    BENCHMARK(bench_name)                         \
        ->Arg(32)                                 \
        ->Arg(64)                                 \
        ->Arg(128)                                \
        ->Arg(256)                                \
        ->Arg(512)                                \
        ->Arg(1024)                               \
        ->Unit(benchmark::kMillisecond)           \

// ============================================================================
// Matrix Multiplication Implementations
// ============================================================================

// ----------------------------------------------------------------------------
// Naive implementations with different loop orderings
// These exist to demonstrate how loop order affects cache performance
// ----------------------------------------------------------------------------

/// Naive ijk: worst for row-major storage (bad access pattern for B)
Matrix matmul_naive_ijk(const Matrix& A, const Matrix& B) {
    if (A.cols() != B.rows()) {
        throw std::invalid_argument("Matrix dimensions incompatible");
    }

    const auto m = A.rows();
    const auto K = A.cols();
    const auto n = B.cols();

    Matrix C(m, n, 0.0);

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                sum += A(i, k) * B(k, j);
            }
            C(i, j) = sum;
        }
    }

    return C;
}

/// Naive jik: similar to ijk, still has strided B access in inner loop
Matrix matmul_naive_jik(const Matrix& A, const Matrix& B) {
    if (A.cols() != B.rows()) {
        throw std::invalid_argument("Matrix dimensions incompatible");
    }

    const auto m = A.rows();
    const auto K = A.cols();
    const auto n = B.cols();

    Matrix C(m, n, 0.0);

    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < m; ++i) {
            double sum = 0.0;
            for (std::size_t k = 0; k < K; ++k) {
                sum += A(i, k) * B(k, j);
            }
            C(i, j) = sum;
        }
    }

    return C;
}

/// Naive ikj: better - inner loop accesses B and C sequentially
Matrix matmul_naive_ikj(const Matrix& A, const Matrix& B) {
    if (A.cols() != B.rows()) {
        throw std::invalid_argument("Matrix dimensions incompatible");
    }

    const auto m = A.rows();
    const auto K = A.cols();
    const auto n = B.cols();

    Matrix C(m, n, 0.0);

    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t k = 0; k < K; ++k) {
            double a_ik = A(i, k);
            for (std::size_t j = 0; j < n; ++j) {
                C(i, j) += a_ik * B(k, j);
            }
        }
    }

    return C;
}

/// Naive jki: inner loop accesses A and C with stride
Matrix matmul_naive_jki(const Matrix& A, const Matrix& B) {
    if (A.cols() != B.rows()) {
        throw std::invalid_argument("Matrix dimensions incompatible");
    }

    const auto m = A.rows();
    const auto K = A.cols();
    const auto n = B.cols();

    Matrix C(m, n, 0.0);

    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t k = 0; k < K; ++k) {
            double b_kj = B(k, j);
            for (std::size_t i = 0; i < m; ++i) {
                C(i, j) += A(i, k) * b_kj;
            }
        }
    }

    return C;
}

/// Naive kij: inner loop accesses B and C sequentially (similar to ikj)
Matrix matmul_naive_kij(const Matrix& A, const Matrix& B) {
    if (A.cols() != B.rows()) {
        throw std::invalid_argument("Matrix dimensions incompatible");
    }

    const auto m = A.rows();
    const auto K = A.cols();
    const auto n = B.cols();

    Matrix C(m, n, 0.0);

    for (std::size_t k = 0; k < K; ++k) {
        for (std::size_t i = 0; i < m; ++i) {
            double a_ik = A(i, k);
            for (std::size_t j = 0; j < n; ++j) {
                C(i, j) += a_ik * B(k, j);
            }
        }
    }

    return C;
}

/// Naive kji: inner loop accesses A and C with stride (similar to jki)
Matrix matmul_naive_kji(const Matrix& A, const Matrix& B) {
    if (A.cols() != B.rows()) {
        throw std::invalid_argument("Matrix dimensions incompatible");
    }

    const auto m = A.rows();
    const auto K = A.cols();
    const auto n = B.cols();

    Matrix C(m, n, 0.0);

    for (std::size_t k = 0; k < K; ++k) {
        for (std::size_t j = 0; j < n; ++j) {
            double b_kj = B(k, j);
            for (std::size_t i = 0; i < m; ++i) {
                C(i, j) += A(i, k) * b_kj;
            }
        }
    }

    return C;
}

// ============================================================================
// Register Benchmarks
// ============================================================================

// Define benchmarks using the macro
MATMUL_BENCHMARK(BM_MatMul_Naive_IJK, matmul_naive_ijk, "ijk: worst cache pattern")
MATMUL_BENCHMARK(BM_MatMul_Naive_JIK, matmul_naive_jik, "jik: bad cache pattern")
MATMUL_BENCHMARK(BM_MatMul_Naive_IKJ, matmul_naive_ikj, "ikj: good cache pattern")
MATMUL_BENCHMARK(BM_MatMul_Naive_JKI, matmul_naive_jki, "jki: strided access")
MATMUL_BENCHMARK(BM_MatMul_Naive_KIJ, matmul_naive_kij, "kij: good cache pattern")
MATMUL_BENCHMARK(BM_MatMul_Naive_KJI, matmul_naive_kji, "kji: strided access")

// Register with standard sizes
REGISTER_MATMUL_BENCHMARK(BM_MatMul_Naive_IJK);
REGISTER_MATMUL_BENCHMARK(BM_MatMul_Naive_JIK);
REGISTER_MATMUL_BENCHMARK(BM_MatMul_Naive_IKJ);
REGISTER_MATMUL_BENCHMARK(BM_MatMul_Naive_JKI);
REGISTER_MATMUL_BENCHMARK(BM_MatMul_Naive_KIJ);
REGISTER_MATMUL_BENCHMARK(BM_MatMul_Naive_KJI);

// ============================================================================
// Placeholder for future optimized implementations
// ============================================================================

// TODO (Phase 3): Blocked/tiled implementations
// MATMUL_BENCHMARK(BM_MatMul_Blocked_16, matmul_blocked<16>, "16x16 blocks")
// MATMUL_BENCHMARK(BM_MatMul_Blocked_32, matmul_blocked<32>, "32x32 blocks")
// MATMUL_BENCHMARK(BM_MatMul_Blocked_64, matmul_blocked<64>, "64x64 blocks")

// TODO (Phase 4): SIMD implementations
// MATMUL_BENCHMARK(BM_MatMul_SIMD, matmul_simd, "AVX2 vectorized")

// TODO (Phase 5): Parallel implementations
// MATMUL_BENCHMARK(BM_MatMul_Parallel, matmul_parallel, "OpenMP parallel")
// MATMUL_BENCHMARK(BM_MatMul_Parallel_SIMD, matmul_parallel_simd, "OpenMP + AVX2")

// ============================================================================
// Correctness Check (runs once)
// ============================================================================

static void BM_MatMul_CorrectnessCheck(benchmark::State& state) {
    // Verify all implementations produce the same result
    Matrix A = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}};
    Matrix B = {{9.0, 8.0, 7.0}, {6.0, 5.0, 4.0}, {3.0, 2.0, 1.0}};

    // Expected result (computed by hand or verified against NumPy)
    // A @ B = [[30, 24, 18], [84, 69, 54], [138, 114, 90]]
    Matrix expected = {
        {30.0, 24.0, 18.0},
        {84.0, 69.0, 54.0},
        {138.0, 114.0, 90.0}
    };

    for (auto _ : state) {
        // Test all implementations
        auto c_ijk = matmul_naive_ijk(A, B);
        auto c_jik = matmul_naive_jik(A, B);
        auto c_ikj = matmul_naive_ikj(A, B);
        auto c_jki = matmul_naive_jki(A, B);
        auto c_kij = matmul_naive_kij(A, B);
        auto c_kji = matmul_naive_kji(A, B);

        benchmark::DoNotOptimize(c_ijk.data());

        if (c_ijk != expected) state.SkipWithError("ijk failed!");
        if (c_jik != expected) state.SkipWithError("jik failed!");
        if (c_ikj != expected) state.SkipWithError("ikj failed!");
        if (c_jki != expected) state.SkipWithError("jki failed!");
        if (c_kij != expected) state.SkipWithError("kij failed!");
        if (c_kji != expected) state.SkipWithError("kji failed!");
    }

    state.SetLabel("All implementations verified");
}

// Un-comment if needed I suppose:
BENCHMARK(BM_MatMul_CorrectnessCheck)->Iterations(1);

// ============================================================================
// Main (provided by benchmark_main, but we could customize if needed)
// ============================================================================