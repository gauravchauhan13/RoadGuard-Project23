#pragma once

#include "roadguard/fundamentals/tensor.hpp"
#include "roadguard/fundamentals/svd.hpp"
#include "roadguard/fundamentals/gradient_check.hpp"
#include <string>
#include <vector>

namespace roadguard::fundamentals {

/**
 * @brief Direct C++ vector graphics generator producing standalone SVG visual outputs
 * explaining mathematical and tensor computations.
 */
class MathVisualizer {
public:
    /**
     * @brief Generate SVG diagram illustrating contiguous row-major memory and reshaping.
     */
    static void generate_reshape_svg(
        const std::string& filepath,
        const Tensor& original_1d,
        const Tensor& reshaped_2x3,
        const Tensor& reshaped_3x2
    );

    /**
     * @brief Generate SVG diagram illustrating trailing-axis broadcasting: Matrix (3x3) + Row (1x3).
     */
    static void generate_broadcasting_svg(
        const std::string& filepath,
        const Tensor& matrix_3x3,
        const Tensor& row_1x3,
        const Tensor& result_3x3
    );

    /**
     * @brief Generate SVG diagram illustrating matrix multiplication (GEMM): A (2x3) * B (3x2) = C (2x2).
     */
    static void generate_matmul_svg(
        const std::string& filepath,
        const Tensor& A,
        const Tensor& B,
        const Tensor& C
    );

    /**
     * @brief Generate SVG diagram illustrating SVD spectrum, energy retention, and low-rank approximation.
     */
    static void generate_svd_svg(
        const std::string& filepath,
        const Tensor& original,
        const SvdResult& svd,
        const Tensor& rank1_approx
    );

    /**
     * @brief Generate SVG diagram comparing analytical gradient vs. finite difference estimates.
     */
    static void generate_gradient_svg(
        const std::string& filepath,
        const std::vector<double>& x_vals,
        const std::vector<double>& analytical_grads,
        const std::vector<double>& numerical_grads,
        const std::vector<double>& errors
    );
};

} // namespace roadguard::fundamentals
