"""
Compare benchmark results from C++ and Python implementations.
Generates comparison plots and summary tables.

Usage:
    python compare_results.py                        # Auto-detect JSON files
    python compare_results.py path/to/results.json   # Specify C++ results file
"""

import json
import sys
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Use a clean style for plots
plt.style.use('seaborn-v0_8-whitegrid')


def find_cpp_results(script_dir: Path) -> Optional[Path]:
    """Search for C++ benchmark JSON results in common locations."""
    search_paths = [
        # CMake preset builds
        script_dir.parent / "build" / "release" / "matmul_results.json",
        script_dir.parent / "build" / "Release" / "matmul_results.json",
        script_dir.parent / "build" / "relwithdebinfo" / "matmul_results.json",
        # CLion default build directories
        script_dir.parent / "cmake-build-release" / "matmul_results.json",
        script_dir.parent / "cmake-build-relwithdebinfo" / "matmul_results.json",
        # Project root
        script_dir.parent / "matmul_results.json",
        # Current directory
        Path("matmul_results.json"),
        ]

    for path in search_paths:
        if path.exists():
            return path
    return None


def load_google_benchmark_json(filepath: Path) -> pd.DataFrame:
    """Load Google Benchmark JSON output into a DataFrame."""
    with open(filepath) as f:
        data = json.load(f)

    records = []
    for bench in data.get("benchmarks", []):
        name = bench["name"]

        # Skip aggregate entries (mean, median, stddev)
        if any(agg in name for agg in ["_mean", "_median", "_stddev", "_cv"]):
            continue

        # Extract matrix size from name (e.g., "BM_MatMul_Naive_IJK/512")
        if "/" in name:
            base_name = name.split("/")[0]
            size_str = name.split("/")[-1]
            try:
                n = int(size_str)
            except ValueError:
                n = None
        else:
            base_name = name
            n = None

        # Skip entries without a valid matrix size
        if n is None:
            continue

        # Extract implementation name (e.g., "Naive_IJK" from "BM_MatMul_Naive_IJK")
        impl_name = base_name.replace("BM_MatMul_", "").replace("BM_", "")

        # Skip correctness checks
        if "Correctness" in impl_name:
            continue

        # Get counters safely
        counters = bench.get("counters", {})

        records.append({
            "impl": impl_name,
            "n": n,
            "time_ms": bench.get("real_time", 0),
            "cpu_time_ms": bench.get("cpu_time", 0),
            "iterations": bench.get("iterations", 1),
            "flops": counters.get("FLOPS", 0),
            "gflops": counters.get("FLOPS", 0) / 1e9,
            "gb_per_s": counters.get("GB/s", 0),
            "source": "C++",
        })

    return pd.DataFrame(records)


def load_python_results(filepath: Path, source_name: str) -> pd.DataFrame:
    """Load Python benchmark results."""
    with open(filepath) as f:
        data = json.load(f)

    records = []
    for bench in data.get("benchmarks", []):
        records.append({
            "impl": source_name,
            "n": bench["n"],
            "time_ms": bench["mean_time_ms"],
            "cpu_time_ms": bench["mean_time_ms"],
            "iterations": bench["iterations"],
            "flops": bench.get("gflops", 0) * 1e9,
            "gflops": bench.get("gflops", 0),
            "gb_per_s": 0,
            "source": "Python",
        })

    return pd.DataFrame(records)


def create_time_comparison_plot(df: pd.DataFrame, output_path: Path):
    """Create a clean log-log time comparison plot."""
    fig, ax = plt.subplots(figsize=(10, 7))

    # Define colors and markers for different implementation types
    cpp_impls = df[df["source"] == "C++"]["impl"].unique()
    py_impls = df[df["source"] == "Python"]["impl"].unique()

    # Color palette
    colors = plt.cm.tab10.colors

    # Plot C++ implementations
    for i, impl in enumerate(sorted(cpp_impls)):
        data = df[(df["impl"] == impl) & (df["source"] == "C++")].sort_values("n")
        ax.loglog(data["n"], data["time_ms"], 'o-',
                  color=colors[i % len(colors)],
                  label=f"C++ {impl}",
                  markersize=7, linewidth=2)

    # Plot Python implementations with dashed lines
    for i, impl in enumerate(sorted(py_impls)):
        data = df[(df["impl"] == impl) & (df["source"] == "Python")].sort_values("n")
        ax.loglog(data["n"], data["time_ms"], 's--',
                  color=colors[(len(cpp_impls) + i) % len(colors)],
                  label=f"Python {impl}",
                  markersize=7, linewidth=2)

    ax.set_xlabel("Matrix Size (n)", fontsize=12)
    ax.set_ylabel("Time (ms)", fontsize=12)
    ax.set_title("Matrix Multiplication: Execution Time", fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9)
    ax.grid(True, alpha=0.3, which="both")

    # Set nice tick labels
    ax.set_xticks([32, 64, 128, 256, 512, 1024])
    ax.set_xticklabels(['32', '64', '128', '256', '512', '1024'])

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def create_cpp_detailed_plot(df: pd.DataFrame, output_path: Path):
    """Create a detailed 2x2 plot for C++ implementations only."""
    cpp_df = df[df["source"] == "C++"].copy()

    if cpp_df.empty:
        print("  No C++ results to plot")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    colors = plt.cm.tab10.colors

    impls = sorted(cpp_df["impl"].unique())

    # Top-left: Execution time (log-log)
    ax = axes[0, 0]
    for i, impl in enumerate(impls):
        data = cpp_df[cpp_df["impl"] == impl].sort_values("n")
        ax.loglog(data["n"], data["time_ms"], 'o-',
                  color=colors[i], label=impl, markersize=6, linewidth=2)
    ax.set_xlabel("Matrix Size (n)")
    ax.set_ylabel("Time (ms)")
    ax.set_title("Execution Time", fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which="both")

    # Top-right: GFLOPS (semi-log x)
    ax = axes[0, 1]
    for i, impl in enumerate(impls):
        data = cpp_df[cpp_df["impl"] == impl].sort_values("n")
        ax.semilogx(data["n"], data["gflops"], 'o-',
                    color=colors[i], label=impl, markersize=6, linewidth=2)
    ax.set_xlabel("Matrix Size (n)")
    ax.set_ylabel("GFLOPS")
    ax.set_title("Throughput (GFLOPS)", fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which="both")

    # Bottom-left: Speedup vs IJK baseline
    ax = axes[1, 0]
    baseline = "Naive_IJK" if "Naive_IJK" in impls else impls[0]
    pivot = cpp_df.pivot_table(index="n", columns="impl", values="time_ms", aggfunc="mean")

    if baseline in pivot.columns:
        for i, impl in enumerate(impls):
            if impl in pivot.columns:
                speedup = pivot[baseline] / pivot[impl]
                ax.semilogx(speedup.index, speedup.values, 'o-',
                            color=colors[i], label=impl, markersize=6, linewidth=2)
    ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
    ax.set_xlabel("Matrix Size (n)")
    ax.set_ylabel(f"Speedup vs {baseline}")
    ax.set_title(f"Relative Speedup (baseline: {baseline})", fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which="both")

    # Bottom-right: Bar chart for largest size
    ax = axes[1, 1]
    largest_n = cpp_df["n"].max()
    large_data = cpp_df[cpp_df["n"] == largest_n].sort_values("time_ms")

    bars = ax.barh(range(len(large_data)), large_data["time_ms"], color=colors[:len(large_data)])
    ax.set_yticks(range(len(large_data)))
    ax.set_yticklabels(large_data["impl"])
    ax.set_xlabel("Time (ms)")
    ax.set_title(f"Comparison at n={int(largest_n)}", fontweight='bold')

    # Add time labels on bars
    for bar, time_val in zip(bars, large_data["time_ms"]):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f'{time_val:.1f}ms', va='center', fontsize=9)

    ax.grid(True, alpha=0.3, axis='x')

    plt.suptitle("C++ Loop Order Comparison", fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def print_time_table(df: pd.DataFrame):
    """Print a clean execution time table."""
    pivot = df.pivot_table(
        index="n",
        columns="impl",
        values="time_ms",
        aggfunc="mean"
    ).round(3)

    # Sort columns: C++ first (alphabetically), then Python
    cpp_cols = [c for c in pivot.columns if not c.startswith("NumPy") and not c.startswith("NaivePython")]
    py_cols = [c for c in pivot.columns if c.startswith("NumPy") or c.startswith("NaivePython")]
    pivot = pivot[sorted(cpp_cols) + sorted(py_cols)]

    print("\n" + "=" * 90)
    print(" EXECUTION TIME (ms)")
    print("=" * 90)

    # Create a formatted table
    header = f"{'n':>6} |"
    for col in pivot.columns:
        header += f" {col:>12} |"
    print(header)
    print("-" * len(header))

    for n in pivot.index:
        row = f"{int(n):>6} |"
        for col in pivot.columns:
            val = pivot.loc[n, col]
            if pd.isna(val):
                row += f" {'N/A':>12} |"
            else:
                row += f" {val:>12.3f} |"
        print(row)

    print("=" * 90)


def print_speedup_table(df: pd.DataFrame):
    """Print speedup relative to the slowest implementation."""
    cpp_df = df[df["source"] == "C++"]

    if cpp_df.empty:
        return

    pivot = cpp_df.pivot_table(
        index="n",
        columns="impl",
        values="time_ms",
        aggfunc="mean"
    )

    # Use IJK as baseline (typically slowest)
    baseline = "Naive_IJK" if "Naive_IJK" in pivot.columns else pivot.columns[0]

    speedups = pivot.apply(lambda col: pivot[baseline] / col).round(2)

    print("\n" + "=" * 90)
    print(f" SPEEDUP vs {baseline}")
    print("=" * 90)

    header = f"{'n':>6} |"
    for col in sorted(speedups.columns):
        header += f" {col:>12} |"
    print(header)
    print("-" * len(header))

    for n in speedups.index:
        row = f"{int(n):>6} |"
        for col in sorted(speedups.columns):
            val = speedups.loc[n, col]
            if pd.isna(val):
                row += f" {'N/A':>12} |"
            else:
                row += f" {val:>11.2f}x |"
        print(row)

    print("=" * 90)


def print_gflops_table(df: pd.DataFrame):
    """Print GFLOPS throughput table."""
    cpp_df = df[df["source"] == "C++"]

    if cpp_df.empty or "gflops" not in cpp_df.columns:
        return

    pivot = cpp_df.pivot_table(
        index="n",
        columns="impl",
        values="gflops",
        aggfunc="mean"
    ).round(2)

    print("\n" + "=" * 90)
    print(" THROUGHPUT (GFLOPS)")
    print("=" * 90)

    header = f"{'n':>6} |"
    for col in sorted(pivot.columns):
        header += f" {col:>12} |"
    print(header)
    print("-" * len(header))

    for n in pivot.index:
        row = f"{int(n):>6} |"
        for col in sorted(pivot.columns):
            val = pivot.loc[n, col]
            if pd.isna(val):
                row += f" {'N/A':>12} |"
            else:
                row += f" {val:>12.2f} |"
        print(row)

    print("=" * 90)


def print_winners(df: pd.DataFrame):
    """Print the fastest implementation for each matrix size."""
    pivot = df.pivot_table(
        index="n",
        columns="impl",
        values="time_ms",
        aggfunc="mean"
    )

    print("\n" + "=" * 60)
    print(" FASTEST IMPLEMENTATION BY SIZE")
    print("=" * 60)

    for n in sorted(pivot.index):
        row = pivot.loc[n].dropna()
        if row.empty:
            continue
        fastest = row.idxmin()
        time = row.min()
        slowest = row.idxmax()
        slowest_time = row.max()
        speedup = slowest_time / time

        print(f"  n={int(n):>4}: {fastest:<15} ({time:>8.3f} ms)  "
              f"[{speedup:>5.1f}x faster than {slowest}]")

    print("=" * 60)


def main():
    script_dir = Path(__file__).parent

    print("\n" + "=" * 60)
    print(" TinyLA Benchmark Comparison")
    print("=" * 60)

    # Check for command line argument
    if len(sys.argv) > 1:
        cpp_results_path = Path(sys.argv[1])
        if not cpp_results_path.exists():
            print(f"Error: File not found: {cpp_results_path}")
            sys.exit(1)
    else:
        cpp_results_path = find_cpp_results(script_dir)

    all_results = []

    # Load C++ results
    if cpp_results_path:
        print(f"\nLoading C++ results: {cpp_results_path}")
        cpp_df = load_google_benchmark_json(cpp_results_path)
        if not cpp_df.empty:
            all_results.append(cpp_df)
            impls = sorted(cpp_df["impl"].unique())
            print(f"  Found {len(impls)} implementations: {', '.join(impls)}")
        else:
            print("  Warning: No valid benchmark entries found in JSON")
    else:
        print("\nC++ results not found. Run benchmarks with JSON output:")
        print("  .\\build\\release\\benchmarks\\bench_matmul.exe --benchmark_format=json --benchmark_out=matmul_results.json")

    # Load Python results
    numpy_path = script_dir / "numpy_benchmark_results.json"
    naive_path = script_dir / "naive_python_benchmark_results.json"

    if numpy_path.exists():
        print(f"\nLoading NumPy results: {numpy_path}")
        all_results.append(load_python_results(numpy_path, "NumPy"))

    if naive_path.exists():
        print(f"Loading naive Python results: {naive_path}")
        all_results.append(load_python_results(naive_path, "NaivePython"))

    if not all_results:
        print("\nNo benchmark results found!")
        return

    # Combine results
    combined = pd.concat(all_results, ignore_index=True)

    # Print tables
    print_time_table(combined)
    print_speedup_table(combined)
    print_gflops_table(combined)
    print_winners(combined)

    # Generate plots
    print("\nGenerating plots...")
    create_time_comparison_plot(combined, script_dir / "matmul_comparison.png")
    create_cpp_detailed_plot(combined, script_dir / "cpp_loop_order_comparison.png")

    # Save CSV
    csv_path = script_dir / "all_benchmark_results.csv"
    combined.to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path}")

    print("\nDone!")


if __name__ == "__main__":
    main()