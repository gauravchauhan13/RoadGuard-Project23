#pragma once

#include "roadguard/fundamentals/tensor.hpp"
#include "roadguard/fundamentals/dense_layer.hpp"
#include "roadguard/fundamentals/loss.hpp"
#include <vector>
#include <memory>
#include <string>

namespace roadguard::fundamentals {

/**
 * @brief Configurable Sequential Multilayer Perceptron (MLP) baseline.
 * 
 * Supports arbitrary hidden layer counts, manual reverse-mode backpropagation,
 * deterministic parameter initialization, and flat parameter vector export for
 * finite-difference gradient verification.
 */
class MultilayerPerceptron {
public:
    /// Construct MLP from layer dimensions: e.g., {2, 4, 1}
    explicit MultilayerPerceptron(const std::vector<size_t>& layer_sizes);

    /// Forward propagation through all dense layers
    [[nodiscard]] Tensor forward(const Tensor& X);

    /// Manual reverse-mode backpropagation
    void backward(const Tensor& dL_dY);

    /// Gradient descent parameter update
    void update_parameters(double learning_rate);

    /// Combined forward + loss + backward + update step, returns MSE loss
    double train_step(const Tensor& X, const Tensor& Y, double learning_rate);

    // --- Parameter & Gradient Vectorization ---
    [[nodiscard]] size_t total_parameters() const noexcept;
    [[nodiscard]] Tensor get_parameter_vector() const;
    void set_parameter_vector(const Tensor& flat_params);
    [[nodiscard]] Tensor get_gradient_vector() const;

    // --- Accessors ---
    [[nodiscard]] const std::vector<size_t>& layer_sizes() const noexcept { return layer_sizes_; }
    [[nodiscard]] size_t num_layers() const noexcept { return layers_.size(); }
    [[nodiscard]] const std::vector<DenseLayer>& layers() const noexcept { return layers_; }
    [[nodiscard]] std::vector<DenseLayer>& mutable_layers() noexcept { return layers_; }

    void initialize_parameters(unsigned int seed = 42, double scale = 0.5);

private:
    std::vector<size_t> layer_sizes_;
    std::vector<DenseLayer> layers_;
};

} // namespace roadguard::fundamentals
