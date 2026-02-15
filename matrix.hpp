#ifndef TINYLA_MATRIX_HPP
#define TINYLA_MATRIX_HPP

#include <vector>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <initializer_list>
#include <fmt/core.h>
#include <fmt/ranges.h>

namespace tinyla {

/**
 * @brief Dense matrix class with row-major storage.
 * 
 * This is the core data structure for TinyLA. It stores elements in a
 * contiguous std::vector<double> using row-major ordering:
 *   index = row * cols + col
 * 
 * Row-major was chosen to match C/C++ array conventions and because
 * it works well with typical matrix algorithms when properly optimized.
 */
class Matrix {
public:
    // ========================================================================
    // Type aliases
    // ========================================================================
    using value_type = double;
    using size_type = std::size_t;
    using reference = double&;
    using const_reference = const double&;
    using pointer = double*;
    using const_pointer = const double*;

    // ========================================================================
    // Constructors
    // ========================================================================
    
    /// Default constructor: creates an empty 0x0 matrix
    Matrix() : rows_(0), cols_(0), data_() {}
    
    /// Create a matrix with given dimensions, zero-initialized
    Matrix(size_type rows, size_type cols)
        : rows_(rows), cols_(cols), data_(rows * cols, 0.0) {}
    
    /// Create a matrix with given dimensions, filled with a value
    Matrix(size_type rows, size_type cols, value_type fill_value)
        : rows_(rows), cols_(cols), data_(rows * cols, fill_value) {}
    
    /// Create a matrix from an initializer list (row-major)
    /// Example: Matrix m = {{1, 2, 3}, {4, 5, 6}};  // 2x3 matrix
    Matrix(std::initializer_list<std::initializer_list<value_type>> init) {
        rows_ = init.size();
        cols_ = (rows_ > 0) ? init.begin()->size() : 0;
        data_.reserve(rows_ * cols_);
        
        for (const auto& row : init) {
            if (row.size() != cols_) {
                throw std::invalid_argument("All rows must have the same number of columns");
            }
            data_.insert(data_.end(), row.begin(), row.end());
        }
    }
    
    // Rule of Five: use defaults since std::vector handles everything
    Matrix(const Matrix&) = default;
    Matrix(Matrix&&) noexcept = default;
    Matrix& operator=(const Matrix&) = default;
    Matrix& operator=(Matrix&&) noexcept = default;
    ~Matrix() = default;

    // ========================================================================
    // Element Access
    // ========================================================================
    
    /// Access element at (row, col) - no bounds checking
    [[nodiscard]] reference operator()(size_type row, size_type col) {
        return data_[row * cols_ + col];
    }
    
    /// Access element at (row, col) - no bounds checking (const version)
    [[nodiscard]] const_reference operator()(size_type row, size_type col) const {
        return data_[row * cols_ + col];
    }
    
    /// Access element at (row, col) with bounds checking
    [[nodiscard]] reference at(size_type row, size_type col) {
        if (row >= rows_ || col >= cols_) {
            throw std::out_of_range(
                fmt::format("Matrix index ({}, {}) out of range for {}x{} matrix",
                           row, col, rows_, cols_));
        }
        return data_[row * cols_ + col];
    }
    
    /// Access element at (row, col) with bounds checking (const version)
    [[nodiscard]] const_reference at(size_type row, size_type col) const {
        if (row >= rows_ || col >= cols_) {
            throw std::out_of_range(
                fmt::format("Matrix index ({}, {}) out of range for {}x{} matrix",
                           row, col, rows_, cols_));
        }
        return data_[row * cols_ + col];
    }
    
    /// Raw pointer to underlying data
    [[nodiscard]] pointer data() noexcept { return data_.data(); }
    [[nodiscard]] const_pointer data() const noexcept { return data_.data(); }

    // ========================================================================
    // Properties
    // ========================================================================
    
    [[nodiscard]] size_type rows() const noexcept { return rows_; }
    [[nodiscard]] size_type cols() const noexcept { return cols_; }
    [[nodiscard]] size_type size() const noexcept { return data_.size(); }
    [[nodiscard]] bool empty() const noexcept { return data_.empty(); }
    
    [[nodiscard]] std::pair<size_type, size_type> shape() const noexcept {
        return {rows_, cols_};
    }

    // ========================================================================
    // Modifiers
    // ========================================================================
    
    /// Fill all elements with a value
    void fill(value_type value) {
        std::fill(data_.begin(), data_.end(), value);
    }
    
    /// Resize the matrix (data is not preserved)
    void resize(size_type rows, size_type cols) {
        rows_ = rows;
        cols_ = cols;
        data_.resize(rows * cols);
    }
    
    /// Resize and fill with a value
    void resize(size_type rows, size_type cols, value_type fill_value) {
        rows_ = rows;
        cols_ = cols;
        data_.assign(rows * cols, fill_value);
    }

    // ========================================================================
    // Comparison
    // ========================================================================
    
    [[nodiscard]] bool operator==(const Matrix& other) const {
        return rows_ == other.rows_ && cols_ == other.cols_ && data_ == other.data_;
    }
    
    [[nodiscard]] bool operator!=(const Matrix& other) const {
        return !(*this == other);
    }

    // ========================================================================
    // Utility
    // ========================================================================
    
    /// Print matrix to stdout (for debugging)
    void print() const {
        fmt::print("Matrix({}x{}):\n", rows_, cols_);
        for (size_type i = 0; i < rows_; ++i) {
            fmt::print("  [");
            for (size_type j = 0; j < cols_; ++j) {
                fmt::print("{:8.4f}", (*this)(i, j));
                if (j < cols_ - 1) fmt::print(", ");
            }
            fmt::print("]\n");
        }
    }

private:
    size_type rows_;
    size_type cols_;
    std::vector<value_type> data_;
};

// ============================================================================
// Factory Functions
// ============================================================================

/// Create an identity matrix of size n x n
[[nodiscard]] inline Matrix eye(std::size_t n) {
    Matrix m(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        m(i, i) = 1.0;
    }
    return m;
}

/// Create a matrix of zeros
[[nodiscard]] inline Matrix zeros(std::size_t rows, std::size_t cols) {
    return Matrix(rows, cols, 0.0);
}

/// Create a matrix of ones
[[nodiscard]] inline Matrix ones(std::size_t rows, std::size_t cols) {
    return Matrix(rows, cols, 1.0);
}

} // namespace tinyla

#endif // TINYLA_MATRIX_HPP
