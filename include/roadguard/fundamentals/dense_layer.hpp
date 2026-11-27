#pragma once

#include "roadguard/fundamentals/tensor.hpp"
#include "roadguard/fundamentals/activation.hpp"
#include <string>

namespace roadguard::fundamentals {

/**
 * @brief Fully-connected dense neural network layer with analytical backpropagation.
 * 
 * Computes:
 *   Z = X * W + b
 *   A = sigma(Z)
 * 
 * Backpropagates:
 *   dL/dZ = dL/dA (*) sigma'(Z)
 *   dL/dW = X^T * dL/dZ
 *   dL/db = sum_batch(dL/dZ)
 *   dL/dX = dL/dZ * W^T
 */
class DenseLayer {
public:
    DenseLayer(size_t in_features, size_t out_features, const std::string& name = "");

    /// Forward pass through the dense layer
    [[nodiscard]] Tensor forward(const Tensor& X);

    /// Analytical backward pass computing parameter gradients and returning dL/dX
    [[nodiscard]] Tensor backward(const Tensor& dL_dA);

    /// Apply gradient descent parameter update: theta <- theta - lr * grad
    void update_parameters(double learning_rate);

    // --- Accessors ---
    [[nodiscard]] size_t in_features() const noexcept { return in_features_; }
    [[nodiscard]] size_t out_features() const noexcept { return out_features_; }
    [[nodiscard]] const std::string& name() const noexcept { return name_; }

    [[nodiscard]] const Tensor& weights() const noexcept { return W_; }
    [[nodiscard]] Tensor& mutable_weights() noexcept { return W_; }
    [[nodiscard]] const Tensor& bias() const noexcept { return b_; }
    [[nodiscard]] Tensor& mutable_bias() noexcept { return b_; }

    [[nodiscard]] const Tensor& grad_weights() const noexcept { return grad_W_; }
    [[nodiscard]] Tensor& mutable_grad_weights() noexcept { return grad_W_; }
    [[nodiscard]] const Tensor& grad_bias() const noexcept { return grad_b_; }
    [[nodiscard]] Tensor& mutable_grad_bias() noexcept { return grad_b_; }

    [[nodiscard]] const Tensor& cached_input() const noexcept { return cached_X_; }
    [[nodiscard]] const Tensor& cached_linear() const noexcept { return cached_Z_; }
    [[nodiscard]] const Tensor& cached_output() const noexcept { return cached_A_; }

    // --- Parameter Setting ---
    void set_weights(const Tensor& W);
    void set_bias(const Tensor& b);
    void initialize_parameters(unsigned int seed = 42, double scale = 0.5);

private:
    size_t in_features_;
    size_t out_features_;
    std::string name_;

    Tensor W_;      ///< Weights: in_features x out_features
    Tensor b_;      ///< Bias: 1 x out_features
    Tensor grad_W_; ///< Gradient dL/dW: in_features x out_features
    Tensor grad_b_; ///< Gradient dL/db: 1 x out_features

    // Cached intermediate state for reverse-mode backpropagation
    Tensor cached_X_; ///< Cached input: batch x in_features
    Tensor cached_Z_; ///< Cached pre-activation: batch x out_features
    Tensor cached_A_; ///< Cached post-activation: batch x out_features
};

} // namespace roadguard::fundamentals
