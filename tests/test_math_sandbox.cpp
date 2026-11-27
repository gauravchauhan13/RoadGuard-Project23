#include "roadguard/fundamentals/tensor.hpp"
#include "roadguard/fundamentals/svd.hpp"
#include "roadguard/fundamentals/gradient_check.hpp"

#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
#include <stdexcept>

using namespace roadguard::fundamentals;

static int g_tests_passed = 0;
static int g_tests_total = 0;

#define TEST_ASSERT(cond, msg) \
    do { \
        g_tests_total++; \
        if (!(cond)) { \
            std::cerr << "FAIL: " << msg << " at line " << __LINE__ << "\n"; \
            return false; \
        } else { \
            g_tests_passed++; \
        } \
    } while (0)

bool test_tensor_construction_and_indexing() {
    // 1. Vector
    Tensor v({4}, {1.0, 2.0, 3.0, 4.0});
    TEST_ASSERT(v.rank() == 1, "Vector rank must be 1");
    TEST_ASSERT(v.size() == 4, "Vector size must be 4");
    TEST_ASSERT(v[0] == 1.0 && v[3] == 4.0, "Vector element indexing");
    TEST_ASSERT(v.at(2) == 3.0, "Vector bounds-checked at()");

    bool threw_out_of_range = false;
    try {
        (void)v.at(10);
    } catch (const std::out_of_range&) {
        threw_out_of_range = true;
    }
    TEST_ASSERT(threw_out_of_range, "Vector out of range must throw std::out_of_range");

    // 2. Matrix
    Tensor m = Tensor::zeros({2, 3});
    TEST_ASSERT(m.rank() == 2, "Matrix rank must be 2");
    TEST_ASSERT(m.size() == 6, "Matrix size must be 6");
    TEST_ASSERT(m.shape()[0] == 2 && m.shape()[1] == 3, "Matrix shape");
    TEST_ASSERT(m.strides()[0] == 3 && m.strides()[1] == 1, "Matrix row-major strides");

    m(1, 2) = 42.0;
    TEST_ASSERT(m(1, 2) == 42.0, "Matrix element assignment");
    TEST_ASSERT(m[5] == 42.0, "Linear index correspondence to row-major layout");

    bool threw_coord_oob = false;
    try {
        (void)m(2, 0); // row 2 out of bounds for rows=2 (0, 1)
    } catch (const std::out_of_range&) {
        threw_coord_oob = true;
    }
    TEST_ASSERT(threw_coord_oob, "Matrix coord out of bounds must throw std::out_of_range");

    return true;
}

bool test_reshape_and_flatten() {
    Tensor v = Tensor::arange(0.0, 12.0, 1.0); // 12 elements
    TEST_ASSERT(v.size() == 12, "Arange element count");

    Tensor m_3x4 = v.reshape({3, 4});
    TEST_ASSERT(m_3x4.rank() == 2, "Reshape rank");
    TEST_ASSERT(m_3x4.shape()[0] == 3 && m_3x4.shape()[1] == 4, "Reshape dimensions");
    TEST_ASSERT(m_3x4(0, 0) == 0.0 && m_3x4(2, 3) == 11.0, "Reshape values");

    Tensor m_2x6 = m_3x4.reshape({2, 6});
    TEST_ASSERT(m_2x6.shape()[0] == 2 && m_2x6.shape()[1] == 6, "Reshape 2x6");

    Tensor flat = m_2x6.flatten();
    TEST_ASSERT(flat.rank() == 1 && flat.size() == 12, "Flatten produces 1D");
    TEST_ASSERT(flat.is_approx(v), "Flatten matches original 1D tensor");

    bool threw_invalid_reshape = false;
    try {
        (void)v.reshape({5, 5}); // 25 != 12
    } catch (const std::invalid_argument&) {
        threw_invalid_reshape = true;
    }
    TEST_ASSERT(threw_invalid_reshape, "Invalid reshape element count must throw std::invalid_argument");

    return true;
}

bool test_elementwise_and_scalar_arithmetic() {
    Tensor a({2, 2}, {1.0, 2.0, 3.0, 4.0});
    Tensor b({2, 2}, {10.0, 20.0, 30.0, 40.0});

    Tensor add = a + b;
    TEST_ASSERT(add(0, 0) == 11.0 && add(1, 1) == 44.0, "Element-wise addition");

    Tensor sub = b - a;
    TEST_ASSERT(sub(0, 0) == 9.0 && sub(1, 1) == 36.0, "Element-wise subtraction");

    Tensor mul = a * b;
    TEST_ASSERT(mul(0, 0) == 10.0 && mul(1, 1) == 160.0, "Element-wise multiplication");

    Tensor div = b / a;
    TEST_ASSERT(div(0, 0) == 10.0 && div(1, 1) == 10.0, "Element-wise division");

    // Scalar
    Tensor s_add = a + 5.0;
    TEST_ASSERT(s_add(0, 0) == 6.0 && s_add(1, 1) == 9.0, "Scalar addition");

    Tensor s_mul = a * 2.5;
    TEST_ASSERT(s_mul(0, 0) == 2.5 && s_mul(1, 1) == 10.0, "Scalar multiplication");

    Tensor s_div = 10.0 / a;
    TEST_ASSERT(s_div(0, 0) == 10.0 && s_div(0, 1) == 5.0, "Scalar division by tensor");

    return true;
}

bool test_broadcasting() {
    Tensor A = Tensor::from_2d({
        {1.0, 2.0, 3.0},
        {4.0, 5.0, 6.0}
    }); // 2x3

    Tensor row({1, 3}, {10.0, 20.0, 30.0}); // 1x3
    Tensor res_row = A + row; // Broadcast row to (2x3)

    TEST_ASSERT(res_row.shape()[0] == 2 && res_row.shape()[1] == 3, "Broadcast output shape");
    TEST_ASSERT(res_row(0, 0) == 11.0 && res_row(0, 1) == 22.0 && res_row(0, 2) == 33.0, "Row 0 broadcast add");
    TEST_ASSERT(res_row(1, 0) == 14.0 && res_row(1, 1) == 25.0 && res_row(1, 2) == 36.0, "Row 1 broadcast add");

    Tensor col({2, 1}, {100.0, 200.0}); // 2x1
    Tensor res_col = A + col; // Broadcast col to (2x3)

    TEST_ASSERT(res_col(0, 0) == 101.0 && res_col(0, 2) == 103.0, "Col broadcast add row 0");
    TEST_ASSERT(res_col(1, 0) == 204.0 && res_col(1, 2) == 206.0, "Col broadcast add row 1");

    // Incompatible broadcast
    Tensor bad({2, 2}, {1.0, 2.0, 3.0, 4.0});
    bool threw_incompatible = false;
    try {
        Tensor fail = A + bad; // (2x3) + (2x2) is illegal
        (void)fail;
    } catch (const std::invalid_argument&) {
        threw_incompatible = true;
    }
    TEST_ASSERT(threw_incompatible, "Incompatible broadcast must throw std::invalid_argument");

    return true;
}

bool test_inner_products() {
    // 1. Vector Dot Product
    Tensor u({3}, {1.0, 2.0, 3.0});
    Tensor v({3}, {4.0, 5.0, 6.0});
    double dot_val = Tensor::dot(u, v);
    TEST_ASSERT(dot_val == 32.0, "Vector dot product 1*4 + 2*5 + 3*6 = 32");

    Tensor bad_v({2}, {1.0, 2.0});
    bool threw_dot_mismatch = false;
    try {
        (void)Tensor::dot(u, bad_v);
    } catch (const std::invalid_argument&) {
        threw_dot_mismatch = true;
    }
    TEST_ASSERT(threw_dot_mismatch, "Dot product dimension mismatch must throw std::invalid_argument");

    // 2. Matrix Multiplication (GEMM)
    Tensor A = Tensor::from_2d({
        {1.0, 2.0, 3.0},
        {4.0, 5.0, 6.0}
    }); // 2x3
    Tensor B = Tensor::from_2d({
        {7.0, 8.0},
        {9.0, 1.0},
        {2.0, 3.0}
    }); // 3x2

    Tensor C = Tensor::matmul(A, B); // 2x2
    TEST_ASSERT(C.shape()[0] == 2 && C.shape()[1] == 2, "Matmul output shape 2x2");
    // C(0, 0) = 1*7 + 2*9 + 3*2 = 7 + 18 + 6 = 31
    // C(0, 1) = 1*8 + 2*1 + 3*3 = 8 + 2 + 9 = 19
    // C(1, 0) = 4*7 + 5*9 + 6*2 = 28 + 45 + 12 = 85
    // C(1, 1) = 4*8 + 5*1 + 6*3 = 32 + 5 + 18 = 55
    TEST_ASSERT(C(0, 0) == 31.0, "Matmul C(0,0)");
    TEST_ASSERT(C(0, 1) == 19.0, "Matmul C(0,1)");
    TEST_ASSERT(C(1, 0) == 85.0, "Matmul C(1,0)");
    TEST_ASSERT(C(1, 1) == 55.0, "Matmul C(1,1)");

    // 3. Matrix x Vector
    Tensor x({3}, {1.0, 2.0, 3.0});
    Tensor y = Tensor::matmul(A, x); // (2x3) * (3) -> (2)
    TEST_ASSERT(y.rank() == 1 && y.size() == 2, "Matrix-vector product shape");
    TEST_ASSERT(y[0] == 14.0 && y[1] == 32.0, "Matrix-vector product values");

    return true;
}

bool test_svd_decomposition() {
    // 1. Square Matrix
    Tensor A = Tensor::from_2d({
        {3.0, 2.0, 2.0},
        {2.0, 3.0, -2.0}
    }); // 2x3 (Wide rectangular)

    SvdResult svd_wide = SvdDecomposition::decompose(A);
    (void)svd_wide.reconstruction();
    double err_wide = svd_wide.reconstruction_error(A);
    TEST_ASSERT(err_wide < 1e-10, "Wide matrix SVD reconstruction error < 1e-10");
    TEST_ASSERT(svd_wide.S[0] >= svd_wide.S[1], "Singular values descending order");

    // 2. Tall Rectangular Matrix
    Tensor B = Tensor::from_2d({
        {1.0, 2.0},
        {3.0, 4.0},
        {5.0, 6.0}
    }); // 3x2

    SvdResult svd_tall = SvdDecomposition::decompose(B);
    double err_tall = svd_tall.reconstruction_error(B);
    TEST_ASSERT(err_tall < 1e-10, "Tall matrix SVD reconstruction error < 1e-10");

    // Check orthogonality of U columns: U^T * U ~ I_k
    Tensor Ut = svd_tall.U.transpose_2d();
    Tensor UtU = Tensor::matmul(Ut, svd_tall.U);
    TEST_ASSERT(std::abs(UtU(0, 0) - 1.0) < 1e-10, "U column 0 unit norm");
    TEST_ASSERT(std::abs(UtU(1, 1) - 1.0) < 1e-10, "U column 1 unit norm");
    TEST_ASSERT(std::abs(UtU(0, 1)) < 1e-10, "U columns mutually orthogonal");

    // 3. Low-Rank Approximation
    Tensor A_sq = Tensor::from_2d({
        {10.0,  2.0,  1.0},
        { 2.0,  8.0,  0.5},
        { 1.0,  0.5,  1.0}
    });
    SvdResult svd_sq = SvdDecomposition::decompose(A_sq);
    Tensor r1 = svd_sq.low_rank_approximation(1);
    Tensor r2 = svd_sq.low_rank_approximation(2);

    double err_r1 = (A_sq - r1).norm_frobenius();
    double err_r2 = (A_sq - r2).norm_frobenius();
    double err_r3 = svd_sq.reconstruction_error(A_sq);

    TEST_ASSERT(err_r1 >= err_r2, "Low-rank approximation monotonicity: err(rank 1) >= err(rank 2)");
    TEST_ASSERT(err_r2 >= err_r3, "Low-rank approximation monotonicity: err(rank 2) >= err(rank 3)");
    TEST_ASSERT(err_r3 < 1e-10, "Full rank reconstruction exact");

    return true;
}

bool test_gradient_checker() {
    // 1. Scalar Function f(x) = 3*x^2 - 4*x + 1, f'(x) = 6*x - 4
    auto f_scalar = [](double x) { return 3.0 * x * x - 4.0 * x + 1.0; };
    double x_test = 2.5;
    double ana_scalar = 6.0 * x_test - 4.0; // 11.0

    GradientCheckResult res_scalar = GradientChecker::check_scalar(f_scalar, x_test, ana_scalar, 1e-6, 1e-5);
    TEST_ASSERT(res_scalar.passed, "Scalar gradient check passed");
    TEST_ASSERT(res_scalar.relative_error < 1e-8, "Scalar gradient check relative error < 1e-8");

    // 2. Multivariable Quadratic: f(w) = 0.5 * w1^2 + 2*w2^2 + w1*w2
    // grad = [w1 + w2, 4*w2 + w1]
    auto f_vec = [](const Tensor& w) {
        return 0.5 * w[0] * w[0] + 2.0 * w[1] * w[1] + w[0] * w[1];
    };
    auto grad_vec = [](const Tensor& w) {
        return Tensor({2}, {w[0] + w[1], 4.0 * w[1] + w[0]});
    };

    Tensor w0({2}, {3.0, -1.5});
    GradientCheckResult res_vec = GradientChecker::check_vector(f_vec, grad_vec, w0, 1e-6, 1e-5);
    TEST_ASSERT(res_vec.passed, "Vector gradient check passed");
    TEST_ASSERT(res_vec.relative_error < 1e-7, "Vector gradient relative error < 1e-7");

    return true;
}

int main() {
    std::cout << "=== Running RoadGuard Mathematical & Tensor Sandbox Unit Tests ===\n\n";

    bool all_passed = true;
    all_passed &= test_tensor_construction_and_indexing();
    all_passed &= test_reshape_and_flatten();
    all_passed &= test_elementwise_and_scalar_arithmetic();
    all_passed &= test_broadcasting();
    all_passed &= test_inner_products();
    all_passed &= test_svd_decomposition();
    all_passed &= test_gradient_checker();

    std::cout << "\nTest Results: " << g_tests_passed << " / " << g_tests_total << " checks passed.\n";

    if (all_passed && g_tests_passed == g_tests_total) {
        std::cout << "ALL MATHEMATICAL SANDBOX TESTS PASSED SUCCESSFULLY!\n";
        return 0;
    } else {
        std::cerr << "SOME TESTS FAILED!\n";
        return 1;
    }
}
