#pragma once

#include "roadguard/fundamentals/mlp.hpp"
#include <stdexcept>
#include <string>

namespace roadguard::fundamentals {

/**
 * @brief L2 weight regularization (Ridge / Weight Decay).
 * 
 * Loss contribution:
 *   L_{reg} = (lambda / 2) * sum_l ||W_l||_F^2
 * 
 * Gradient contribution:
 *   grad_{W_l} = grad_{W_l} + lambda * W_l
 * 
 * Biases are intentionally not regularized, following standard deep learning theory.
 */
class L2Regularization {
public:
    explicit L2Regularization(double lambda = 0.0);

    [[nodiscard]] double lambda() const noexcept { return lambda_; }
    void set_lambda(double lambda);

    /// Compute L2 regularization loss contribution across all layer weights
    [[nodiscard]] double compute_loss(const MultilayerPerceptron& mlp) const;

    /// Add L2 regularization gradient (lambda * W) to each layer's mutable weight gradient
    void apply_gradient(MultilayerPerceptron& mlp) const;

private:
    double lambda_{0.0};
};

} // namespace roadguard::fundamentals
