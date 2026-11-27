#pragma once

#include "roadguard/fundamentals/tensor.hpp"
#include <functional>
#include <string>

namespace roadguard::fundamentals {

/**
 * @brief Diagnostic outcome of a finite-difference numerical gradient check.
 */
struct GradientCheckResult {
    Tensor analytical_grad;  ///< Exact analytical derivative tensor
    Tensor numerical_grad;   ///< Finite-difference numerical approximation
    double max_abs_error{0.0}; ///< Maximum absolute difference ||grad_num - grad_ana||_inf
    double relative_error{0.0};///< Relative norm error ||diff||_2 / max(||grad_num||_2 + ||grad_ana||_2, eps)
    double tolerance{1e-5};   ///< Prescribed acceptance threshold
    bool passed{false};       ///< True if relative_error <= tolerance
    std::string report;       ///< Human-readable diagnostic summary
};

/**
 * @brief Finite-difference numerical gradient verification engine.
 * 
 * Implements two-sided central difference approximation:
 *   df/d_theta_i \approx [f(theta + eps*e_i) - f(theta - eps*e_i)] / (2*eps)
 */
class GradientChecker {
public:
    using ScalarFunc = std::function<double(double)>;
    using VectorFunc = std::function<double(const Tensor&)>;
    using AnalyticalGradFunc = std::function<Tensor(const Tensor&)>;

    /**
     * @brief Check gradient of a scalar-to-scalar function: f(x).
     * @param f Differentiable scalar function
     * @param x Evaluation point
     * @param analytical_grad Exact derivative f'(x)
     * @param epsilon Step size for finite difference (default: 1e-6)
     * @param tolerance Relative error threshold (default: 1e-5)
     * @return GradientCheckResult
     */
    [[nodiscard]] static GradientCheckResult check_scalar(
        const ScalarFunc& f,
        double x,
        double analytical_grad,
        double epsilon = 1e-6,
        double tolerance = 1e-5
    );

    /**
     * @brief Check gradient of a multi-variable scalar function: f(w).
     * @param f Objective function mapping Tensor w -> double scalar
     * @param grad_f Analytical gradient function mapping Tensor w -> grad Tensor (same shape as w)
     * @param params Parameter tensor at which gradient is evaluated
     * @param epsilon Step size for finite difference (default: 1e-6)
     * @param tolerance Relative error threshold (default: 1e-5)
     * @return GradientCheckResult
     */
    [[nodiscard]] static GradientCheckResult check_vector(
        const VectorFunc& f,
        const AnalyticalGradFunc& grad_f,
        const Tensor& params,
        double epsilon = 1e-6,
        double tolerance = 1e-5
    );
};

} // namespace roadguard::fundamentals
