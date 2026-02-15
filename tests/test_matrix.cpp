#include <gtest/gtest.h>
#include <tinyla/matrix.hpp>

using namespace tinyla;

// ============================================================================
// Construction Tests
// ============================================================================

TEST(MatrixConstruction, DefaultConstructor) {
    Matrix m;
    EXPECT_EQ(m.rows(), 0);
    EXPECT_EQ(m.cols(), 0);
    EXPECT_TRUE(m.empty());
    EXPECT_EQ(m.size(), 0);
}

TEST(MatrixConstruction, DimensionsConstructor) {
    Matrix m(3, 4);
    EXPECT_EQ(m.rows(), 3);
    EXPECT_EQ(m.cols(), 4);
    EXPECT_EQ(m.size(), 12);
    EXPECT_FALSE(m.empty());
    
    // Should be zero-initialized
    for (std::size_t i = 0; i < m.rows(); ++i) {
        for (std::size_t j = 0; j < m.cols(); ++j) {
            EXPECT_DOUBLE_EQ(m(i, j), 0.0);
        }
    }
}

TEST(MatrixConstruction, FillValueConstructor) {
    Matrix m(2, 3, 5.0);
    EXPECT_EQ(m.rows(), 2);
    EXPECT_EQ(m.cols(), 3);
    
    for (std::size_t i = 0; i < m.rows(); ++i) {
        for (std::size_t j = 0; j < m.cols(); ++j) {
            EXPECT_DOUBLE_EQ(m(i, j), 5.0);
        }
    }
}

TEST(MatrixConstruction, InitializerListConstructor) {
    Matrix m = {
        {1.0, 2.0, 3.0},
        {4.0, 5.0, 6.0}
    };
    
    EXPECT_EQ(m.rows(), 2);
    EXPECT_EQ(m.cols(), 3);
    
    EXPECT_DOUBLE_EQ(m(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(m(0, 1), 2.0);
    EXPECT_DOUBLE_EQ(m(0, 2), 3.0);
    EXPECT_DOUBLE_EQ(m(1, 0), 4.0);
    EXPECT_DOUBLE_EQ(m(1, 1), 5.0);
    EXPECT_DOUBLE_EQ(m(1, 2), 6.0);
}

TEST(MatrixConstruction, InitializerListJaggedThrows) {
    EXPECT_THROW(
        (Matrix{{1.0, 2.0}, {3.0, 4.0, 5.0}}),
        std::invalid_argument
    );
}

// ============================================================================
// Copy and Move Tests
// ============================================================================

TEST(MatrixCopyMove, CopyConstructor) {
    Matrix original = {{1.0, 2.0}, {3.0, 4.0}};
    Matrix copy(original);
    
    EXPECT_EQ(copy, original);
    
    // Verify deep copy: modifying copy doesn't affect original
    copy(0, 0) = 99.0;
    EXPECT_DOUBLE_EQ(original(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(copy(0, 0), 99.0);
}

TEST(MatrixCopyMove, CopyAssignment) {
    Matrix original = {{1.0, 2.0}, {3.0, 4.0}};
    Matrix copy;
    copy = original;
    
    EXPECT_EQ(copy, original);
    
    copy(0, 0) = 99.0;
    EXPECT_DOUBLE_EQ(original(0, 0), 1.0);
}

TEST(MatrixCopyMove, MoveConstructor) {
    Matrix original = {{1.0, 2.0}, {3.0, 4.0}};
    Matrix moved(std::move(original));
    
    EXPECT_EQ(moved.rows(), 2);
    EXPECT_EQ(moved.cols(), 2);
    EXPECT_DOUBLE_EQ(moved(0, 0), 1.0);
    
    // Original should be in valid but unspecified state
    // (for std::vector, it's typically empty)
}

TEST(MatrixCopyMove, MoveAssignment) {
    Matrix original = {{1.0, 2.0}, {3.0, 4.0}};
    Matrix moved;
    moved = std::move(original);
    
    EXPECT_EQ(moved.rows(), 2);
    EXPECT_EQ(moved.cols(), 2);
    EXPECT_DOUBLE_EQ(moved(0, 0), 1.0);
}

// ============================================================================
// Element Access Tests
// ============================================================================

TEST(MatrixAccess, ParenthesesOperator) {
    Matrix m(3, 3);
    m(0, 0) = 1.0;
    m(1, 2) = 5.0;
    m(2, 1) = 7.0;
    
    EXPECT_DOUBLE_EQ(m(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(m(1, 2), 5.0);
    EXPECT_DOUBLE_EQ(m(2, 1), 7.0);
    EXPECT_DOUBLE_EQ(m(0, 1), 0.0);  // untouched
}

TEST(MatrixAccess, AtWithBoundsChecking) {
    Matrix m(2, 3);
    m.at(0, 0) = 1.0;
    EXPECT_DOUBLE_EQ(m.at(0, 0), 1.0);
    
    EXPECT_THROW(m.at(2, 0), std::out_of_range);
    EXPECT_THROW(m.at(0, 3), std::out_of_range);
    EXPECT_THROW(m.at(5, 5), std::out_of_range);
}

TEST(MatrixAccess, DataPointer) {
    Matrix m = {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
    
    double* ptr = m.data();
    EXPECT_NE(ptr, nullptr);
    
    // Row-major layout verification
    EXPECT_DOUBLE_EQ(ptr[0], 1.0);  // m(0,0)
    EXPECT_DOUBLE_EQ(ptr[1], 2.0);  // m(0,1)
    EXPECT_DOUBLE_EQ(ptr[2], 3.0);  // m(0,2)
    EXPECT_DOUBLE_EQ(ptr[3], 4.0);  // m(1,0)
    EXPECT_DOUBLE_EQ(ptr[4], 5.0);  // m(1,1)
    EXPECT_DOUBLE_EQ(ptr[5], 6.0);  // m(1,2)
}

// ============================================================================
// Properties Tests
// ============================================================================

TEST(MatrixProperties, Shape) {
    Matrix m(4, 5);
    auto [rows, cols] = m.shape();
    EXPECT_EQ(rows, 4);
    EXPECT_EQ(cols, 5);
}

// ============================================================================
// Modifier Tests
// ============================================================================

TEST(MatrixModifiers, Fill) {
    Matrix m(3, 3);
    m.fill(7.0);
    
    for (std::size_t i = 0; i < m.rows(); ++i) {
        for (std::size_t j = 0; j < m.cols(); ++j) {
            EXPECT_DOUBLE_EQ(m(i, j), 7.0);
        }
    }
}

TEST(MatrixModifiers, Resize) {
    Matrix m(2, 2, 1.0);
    m.resize(3, 4, 0.0);
    
    EXPECT_EQ(m.rows(), 3);
    EXPECT_EQ(m.cols(), 4);
    EXPECT_EQ(m.size(), 12);
}

// ============================================================================
// Factory Function Tests
// ============================================================================

TEST(MatrixFactory, Eye) {
    auto I = eye(3);
    
    EXPECT_EQ(I.rows(), 3);
    EXPECT_EQ(I.cols(), 3);
    
    for (std::size_t i = 0; i < 3; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            if (i == j) {
                EXPECT_DOUBLE_EQ(I(i, j), 1.0);
            } else {
                EXPECT_DOUBLE_EQ(I(i, j), 0.0);
            }
        }
    }
}

TEST(MatrixFactory, Zeros) {
    auto Z = zeros(2, 4);
    
    EXPECT_EQ(Z.rows(), 2);
    EXPECT_EQ(Z.cols(), 4);
    
    for (std::size_t i = 0; i < Z.rows(); ++i) {
        for (std::size_t j = 0; j < Z.cols(); ++j) {
            EXPECT_DOUBLE_EQ(Z(i, j), 0.0);
        }
    }
}

TEST(MatrixFactory, Ones) {
    auto O = ones(3, 2);
    
    EXPECT_EQ(O.rows(), 3);
    EXPECT_EQ(O.cols(), 2);
    
    for (std::size_t i = 0; i < O.rows(); ++i) {
        for (std::size_t j = 0; j < O.cols(); ++j) {
            EXPECT_DOUBLE_EQ(O(i, j), 1.0);
        }
    }
}

// ============================================================================
// Equality Tests
// ============================================================================

TEST(MatrixEquality, Equal) {
    Matrix a = {{1.0, 2.0}, {3.0, 4.0}};
    Matrix b = {{1.0, 2.0}, {3.0, 4.0}};
    
    EXPECT_TRUE(a == b);
    EXPECT_FALSE(a != b);
}

TEST(MatrixEquality, NotEqualValues) {
    Matrix a = {{1.0, 2.0}, {3.0, 4.0}};
    Matrix b = {{1.0, 2.0}, {3.0, 5.0}};
    
    EXPECT_FALSE(a == b);
    EXPECT_TRUE(a != b);
}

TEST(MatrixEquality, NotEqualDimensions) {
    Matrix a = {{1.0, 2.0}, {3.0, 4.0}};
    Matrix b = {{1.0, 2.0, 3.0}};
    
    EXPECT_FALSE(a == b);
    EXPECT_TRUE(a != b);
}
