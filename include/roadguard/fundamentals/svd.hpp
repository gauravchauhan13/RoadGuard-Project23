#pragma once

#include "roadguard/fundamentals/tensor.hpp"
#include <vector>

namespace roadguard::fundamentals {

/**
 * @brief Container for Singular Value Decomposition (SVD) output: A = U * S * Vt.
 */
struct SvdResult {
    Tensor U;   ///< Left singular vectors (m x k, orthogonal columns)
    Tensor S;   ///< 1D tensor of singular values in descending order (length k)
    Tensor Vt;  ///< Right singular vectors transposed (k x n, orthogonal rows)

    /// Compute full reconstruction: A_recon = U * diag(S) * Vt
    [[nodiscard]] Tensor reconstruction() const;

    /// Compute rank-r truncated low-rank approximation
    [[nodiscard]] Tensor low_rank_approximation(size_t rank) const;

    /// Compute Frobenius norm reconstruction error ||A - A_recon||_F
    [[nodiscard]] double reconstruction_error(const Tensor& original) const;

    /// Compute cumulative energy fraction for each singular value: sum_1^r sigma_i^2 / sum_1^k sigma_i^2
    [[nodiscard]] std::vector<double> cumulative_energy() const;
};

/**
 * @brief High-precision, educational Singular Value Decomposition implementation.
 * 
 * Uses One-Sided Jacobi orthogonalization with column-sorting.
 * Numerically stable and exact for general rectangular matrices (m >= n and m < n).
 */
class SvdDecomposition {
public:
    /**
     * @brief Perform Singular Value Decomposition on a rank-2 matrix.
     * @param matrix Rank-2 input Tensor (m x n)
     * @param max_iterations Maximum Jacobi rotation sweeps (default: 100)
     * @param tolerance Convergence threshold for off-diagonal orthogonalization (default: 1e-12)
     * @return SvdResult containing U, S, Vt
     */
    [[nodiscard]] static SvdResult decompose(
        const Tensor& matrix,
        size_t max_iterations = 100,
        double tolerance = 1e-12
    );
};

} // namespace roadguard::fundamentals
