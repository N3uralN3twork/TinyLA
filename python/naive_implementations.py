"""
Naive Python implementations for benchmark comparison.
These are intentionally unoptimized to show the baseline performance.
"""

from typing import List

Matrix = List[List[float]]


def matmul_naive(A: Matrix, B: Matrix) -> Matrix:
    """
    Naive triple-loop matrix multiplication in pure Python.
    
    This is the slowest possible implementation - it's here to show
    how much faster C++ (and NumPy) can be.
    """
    m = len(A)
    K = len(A[0])
    n = len(B[0])
    
    # Verify dimensions
    if len(B) != K:
        raise ValueError(f"Incompatible dimensions: A is {m}x{K}, B is {len(B)}x{n}")
    
    # Initialize result matrix with zeros
    C = [[0.0] * n for _ in range(m)]
    
    # Triple loop (ijk order)
    for i in range(m):
        for j in range(n):
            total = 0.0
            for k in range(K):
                total += A[i][k] * B[k][j]
            C[i][j] = total
    
    return C


def zeros(rows: int, cols: int) -> Matrix:
    """Create a matrix of zeros."""
    return [[0.0] * cols for _ in range(rows)]


def ones(rows: int, cols: int) -> Matrix:
    """Create a matrix of ones."""
    return [[1.0] * cols for _ in range(rows)]


def eye(n: int) -> Matrix:
    """Create an identity matrix."""
    result = zeros(n, n)
    for i in range(n):
        result[i][i] = 1.0
    return result


def random_matrix(rows: int, cols: int, seed: int = 42) -> Matrix:
    """Create a matrix filled with pseudo-random values."""
    import random
    random.seed(seed)
    return [[random.random() for _ in range(cols)] for _ in range(rows)]


def mean(A: Matrix) -> float:
    """Compute the mean of all elements."""
    total = 0.0
    count = 0
    for row in A:
        for val in row:
            total += val
            count += 1
    return total / count if count > 0 else 0.0


def transpose(A: Matrix) -> Matrix:
    """Transpose a matrix."""
    if not A:
        return []
    rows = len(A)
    cols = len(A[0])
    return [[A[i][j] for i in range(rows)] for j in range(cols)]


if __name__ == "__main__":
    # Quick sanity check
    A = [[1, 2], [3, 4]]
    I = eye(2)
    
    result = matmul_naive(A, I)
    print("A * I =", result)
    assert result == A, "Identity multiplication failed!"
    print("Sanity check passed!")
