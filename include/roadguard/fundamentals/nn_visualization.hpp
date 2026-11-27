#pragma once

#include "roadguard/fundamentals/tensor.hpp"
#include <string>
#include <vector>

namespace roadguard::fundamentals {

/**
 * @brief Native C++ SVG vector graphics generator for neural network fundamentals.
 */
class NNVisualizer {
public:
    /// Generate SVG visualization of Sigmoid activation sigma(z) and its derivative sigma'(z)
    static void generate_sigmoid_svg(
        const std::string& filepath,
        const std::vector<double>& z_vals,
        const std::vector<double>& sig_vals,
        const std::vector<double>& dsig_vals
    );

    /// Generate SVG schematic diagram of a multi-layer neural network architecture (e.g. 2 -> 4 -> 1)
    static void generate_architecture_svg(
        const std::string& filepath,
        const std::vector<size_t>& layer_sizes,
        size_t total_params
    );

    /// Generate SVG training loss convergence trajectory for the XOR task
    static void generate_xor_loss_svg(
        const std::string& filepath,
        const std::vector<double>& epochs,
        const std::vector<double>& losses,
        double initial_loss,
        double final_loss
    );

    /// Generate SVG gradient comparison chart comparing analytical backpropagation vs numerical finite difference
    static void generate_gradient_comparison_svg(
        const std::string& filepath,
        const std::vector<std::string>& param_names,
        const std::vector<double>& analytical_grads,
        const std::vector<double>& numerical_grads,
        const std::vector<double>& errors
    );
};

} // namespace roadguard::fundamentals
