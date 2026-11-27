#pragma once

#include <vector>
#include <string>

namespace roadguard::fundamentals {

/**
 * @brief Evaluation record comparing activation and gradient values at input coordinate z.
 */
struct ActivationDataPoint {
    double z;
    double step_val;
    double step_grad;
    double sigmoid_val;
    double sigmoid_grad;
    double tanh_val;
    double tanh_grad;
    std::string regime;
};

/**
 * @brief Deterministic comparison utility evaluating Step, Sigmoid, and Tanh primitives.
 * 
 * Records analytical activation responses, gradient values, saturation regions,
 * and zero-gradient limits over a fixed range [-8.0, +8.0].
 */
class ActivationComparison {
public:
    /// Generate comparative dataset over [min_z, max_z] with fixed step
    [[nodiscard]] static std::vector<ActivationDataPoint> generate_comparison(
        double min_z = -8.0,
        double max_z = 8.0,
        double step_size = 0.1
    );

    /// Export comparison dataset to RFC 4180 CSV
    static bool export_csv(
        const std::string& csv_filepath,
        const std::vector<ActivationDataPoint>& points
    );

    /// Export high-clarity SVG visualization showing functions and analytical gradients
    static bool export_svg(
        const std::string& svg_filepath,
        const std::vector<ActivationDataPoint>& points
    );

    /// Execute comparison and save CSV and SVG into designated directory
    static bool run_full_comparison(
        const std::string& output_dir = "outputs/phase9/activation_comparison"
    );
};

} // namespace roadguard::fundamentals
