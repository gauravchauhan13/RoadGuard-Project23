#include "roadguard/fundamentals/gradient_check.hpp"
#include <cmath>
#include <sstream>
#include <iomanip>
#include <algorithm>

namespace roadguard::fundamentals {

GradientCheckResult GradientChecker::check_scalar(
    const ScalarFunc& f,
    double x,
    double analytical_grad,
    double epsilon,
    double tolerance
) {
    if (epsilon <= 0.0) {
        throw std::invalid_argument("GradientChecker::check_scalar: epsilon must be positive.");
    }

    double f_plus = f(x + epsilon);
    double f_minus = f(x - epsilon);
    double num_grad = (f_plus - f_minus) / (2.0 * epsilon);

    double abs_err = std::abs(num_grad - analytical_grad);
    double denom = std::max(std::abs(num_grad) + std::abs(analytical_grad), 1e-12);
    double rel_err = abs_err / denom;

    bool passed = (rel_err <= tolerance) || (abs_err <= tolerance);

    std::ostringstream oss;
    oss << "Scalar Gradient Check at x = " << std::fixed << std::setprecision(6) << x << "\n"
        << "  Analytical grad: " << analytical_grad << "\n"
        << "  Numerical grad:  " << num_grad << "\n"
        << "  Absolute error:  " << std::scientific << abs_err << "\n"
        << "  Relative error:  " << rel_err << "\n"
        << "  Tolerance:       " << tolerance << "\n"
        << "  Status:          " << (passed ? "PASSED" : "FAILED");

    return GradientCheckResult{
        Tensor::scalar(analytical_grad),
        Tensor::scalar(num_grad),
        abs_err,
        rel_err,
        tolerance,
        passed,
        oss.str()
    };
}

GradientCheckResult GradientChecker::check_vector(
    const VectorFunc& f,
    const AnalyticalGradFunc& grad_f,
    const Tensor& params,
    double epsilon,
    double tolerance
) {
    if (epsilon <= 0.0) {
        throw std::invalid_argument("GradientChecker::check_vector: epsilon must be positive.");
    }

    Tensor analytical_grad = grad_f(params);
    if (analytical_grad.shape() != params.shape()) {
        throw std::invalid_argument("GradientChecker::check_vector: analytical gradient shape mismatch.");
    }

    Tensor numerical_grad(params.shape(), 0.0);
    size_t num_params = params.size();

    // Mutable copy for perturbation
    Tensor perturbed_params = params;

    double max_abs_err = 0.0;
    double diff_sq_sum = 0.0;
    double norm_ana_sq = 0.0;
    double norm_num_sq = 0.0;

    for (size_t i = 0; i < num_params; ++i) {
        double orig_val = params[i];

        // f(theta + eps * e_i)
        perturbed_params[i] = orig_val + epsilon;
        double f_plus = f(perturbed_params);

        // f(theta - eps * e_i)
        perturbed_params[i] = orig_val - epsilon;
        double f_minus = f(perturbed_params);

        // Restore
        perturbed_params[i] = orig_val;

        double d_num = (f_plus - f_minus) / (2.0 * epsilon);
        numerical_grad[i] = d_num;

        double d_ana = analytical_grad[i];
        double abs_diff = std::abs(d_num - d_ana);
        if (abs_diff > max_abs_err) {
            max_abs_err = abs_diff;
        }

        diff_sq_sum += abs_diff * abs_diff;
        norm_ana_sq += d_ana * d_ana;
        norm_num_sq += d_num * d_num;
    }

    double diff_norm = std::sqrt(diff_sq_sum);
    double ana_norm = std::sqrt(norm_ana_sq);
    double num_norm = std::sqrt(norm_num_sq);
    double denom = std::max(ana_norm + num_norm, 1e-12);
    double rel_err = diff_norm / denom;

    bool passed = (rel_err <= tolerance) || (max_abs_err <= tolerance);

    std::ostringstream oss;
    oss << "Vector Gradient Check (" << num_params << " parameters)\n"
        << "  Gradient L2 norm (Analytical): " << std::scientific << std::setprecision(6) << ana_norm << "\n"
        << "  Gradient L2 norm (Numerical):  " << num_norm << "\n"
        << "  Difference L2 norm:            " << diff_norm << "\n"
        << "  Max absolute coordinate error: " << max_abs_err << "\n"
        << "  Relative error:                " << rel_err << "\n"
        << "  Tolerance:                     " << tolerance << "\n"
        << "  Status:                        " << (passed ? "PASSED" : "FAILED");

    return GradientCheckResult{
        analytical_grad,
        numerical_grad,
        max_abs_err,
        rel_err,
        tolerance,
        passed,
        oss.str()
    };
}

} // namespace roadguard::fundamentals
