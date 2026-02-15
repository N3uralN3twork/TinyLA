"""
NumPy benchmark implementations.
These use NumPy's optimized BLAS backend for comparison.
"""

import numpy as np
import timeit
import json
from pathlib import Path


def benchmark_matmul(sizes: list[int], num_runs: int = 10) -> dict:
    """
    Benchmark matrix multiplication for various sizes.
    
    Returns a dict with timing results in the same format as Google Benchmark JSON.
    """
    results = {"benchmarks": []}
    
    for n in sizes:
        print(f"Benchmarking {n}x{n} matrix multiplication...")
        
        # Create random matrices (same seed pattern as C++ for reproducibility)
        np.random.seed(42)
        A = np.random.rand(n, n)
        np.random.seed(123)
        B = np.random.rand(n, n)
        
        # Warm up
        _ = A @ B
        
        # Time multiple runs
        times = []
        for _ in range(num_runs):
            start = timeit.default_timer()
            C = A @ B
            # Force computation (NumPy is lazy in some cases)
            _ = C[0, 0]
            end = timeit.default_timer()
            times.append(end - start)
        
        mean_time = np.mean(times)
        std_time = np.std(times)
        
        # Calculate FLOPS (2 * n^3 for matrix multiply)
        flops = 2 * n ** 3
        gflops = flops / mean_time / 1e9
        
        results["benchmarks"].append({
            "name": f"BM_NumPy_MatMul/n={n}",
            "n": n,
            "mean_time_seconds": mean_time,
            "std_time_seconds": std_time,
            "mean_time_ms": mean_time * 1000,
            "iterations": num_runs,
            "gflops": gflops,
        })
        
        print(f"  {n}x{n}: {mean_time*1000:.3f} ms (± {std_time*1000:.3f} ms), {gflops:.2f} GFLOPS")
    
    return results


def benchmark_naive_python(sizes: list[int], num_runs: int = 3) -> dict:
    """
    Benchmark naive Python matrix multiplication.
    Only runs smaller sizes because it's very slow.
    """
    from naive_implementations import matmul_naive, random_matrix
    
    results = {"benchmarks": []}
    
    for n in sizes:
        if n > 1024:
            print(f"Skipping {n}x{n} for naive Python (too slow)")
            continue
            
        print(f"Benchmarking naive Python {n}x{n}...")
        
        A = random_matrix(n, n, seed=42)
        B = random_matrix(n, n, seed=123)
        
        times = []
        for _ in range(num_runs):
            start = timeit.default_timer()
            C = matmul_naive(A, B)
            end = timeit.default_timer()
            times.append(end - start)
        
        mean_time = np.mean(times)
        std_time = np.std(times)
        flops = 2 * n ** 3
        gflops = flops / mean_time / 1e9
        
        results["benchmarks"].append({
            "name": f"BM_NaivePython_MatMul/n={n}",
            "n": n,
            "mean_time_seconds": mean_time,
            "std_time_seconds": std_time,
            "mean_time_ms": mean_time * 1000,
            "iterations": num_runs,
            "gflops": gflops,
        })
        
        print(f"  {n}x{n}: {mean_time*1000:.3f} ms, {gflops:.4f} GFLOPS")
    
    return results


def main():
    sizes = [32, 64, 128, 256, 512]
    
    print("=" * 60)
    print("NumPy Matrix Multiplication Benchmarks")
    print("=" * 60)
    numpy_results = benchmark_matmul(sizes)
    
    print()
    print("=" * 60)
    print("Naive Python Matrix Multiplication Benchmarks")
    print("=" * 60)
    naive_results = benchmark_naive_python(sizes)
    
    # Save results
    output_dir = Path(__file__).parent
    
    with open(output_dir / "numpy_benchmark_results.json", "w") as f:
        json.dump(numpy_results, f, indent=2)
    
    with open(output_dir / "naive_python_benchmark_results.json", "w") as f:
        json.dump(naive_results, f, indent=2)
    
    print()
    print("Results saved to:")
    print(f"  {output_dir / 'numpy_benchmark_results.json'}")
    print(f"  {output_dir / 'naive_python_benchmark_results.json'}")


if __name__ == "__main__":
    main()
