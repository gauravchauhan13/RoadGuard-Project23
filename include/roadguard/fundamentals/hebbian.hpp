#pragma once

#include "roadguard/fundamentals/tensor.hpp"
#include <vector>
#include <string>

namespace roadguard::fundamentals {

/**
 * @brief Step record for Hebbian learning inspection.
 */
struct HebbianStepRecord {
    size_t step{0};
    double activity{0.0};
    double weight_norm{0.0};
    std::vector<double> weights;
    std::vector<double> weight_update;
};

/**
 * @brief Classical Hebbian Learning Neuron.
 * 
 * Implements the biological principle: "Neurons that fire together wire together."
 * Forward activity:
 *   y = w^T * x
 * 
 * Unconstrained Hebbian update:
 *   Delta w = eta * y * x
 *   w_{t+1} = w_t + eta * y * x
 * 
 * Without constraints, weight magnitude grows unboundedly: ||w|| -> infinity.
 */
class HebbianNeuron {
public:
    explicit HebbianNeuron(size_t input_dim, double learning_rate = 0.05);

    /// Forward pass computing linear activity: y = w^T * x
    [[nodiscard]] double forward(const Tensor& x) const;

    /// Single sample update: Delta w = eta * y * x
    HebbianStepRecord train_step(const Tensor& x, size_t step_idx = 0);

    /// Train across a sequence of input vectors
    std::vector<HebbianStepRecord> train_sequence(const std::vector<Tensor>& inputs, size_t epochs = 10);

    // --- Accessors ---
    [[nodiscard]] const Tensor& weights() const noexcept { return w_; }
    void set_weights(const Tensor& w);
    [[nodiscard]] double learning_rate() const noexcept { return lr_; }
    void set_learning_rate(double lr);
    [[nodiscard]] size_t input_dim() const noexcept { return input_dim_; }

private:
    size_t input_dim_;
    double lr_{0.05};
    Tensor w_;
};

/**
 * @brief Modified Hebbian Learning Neuron using Oja's Rule.
 * 
 * PROJECT IMPLEMENTATION NOTE:
 * Oja's rule is the project's selected implementation of the required
 * "modified Hebbian learning" concept (not an official requirement name).
 * 
 * Forward activity:
 *   y = w^T * x
 * 
 * Oja's stabilized update equation:
 *   Delta w = eta * y * (x - y * w)
 *   w_{t+1} = w_t + eta * (y * x - y^2 * w)
 * 
 * Properties:
 * - Constrains weight magnitude to unit norm: ||w||_2 -> 1 as t -> infinity.
 * - Extracts the first principal component (eigenvector with largest eigenvalue)
 *   of the input data correlation matrix without matrix inversion.
 */
class ModifiedHebbianNeuron {
public:
    explicit ModifiedHebbianNeuron(size_t input_dim, double learning_rate = 0.05);

    /// Forward pass computing linear activity: y = w^T * x
    [[nodiscard]] double forward(const Tensor& x) const;

    /// Single sample update: Delta w = eta * y * (x - y * w)
    HebbianStepRecord train_step(const Tensor& x, size_t step_idx = 0);

    /// Train across a sequence of input vectors
    std::vector<HebbianStepRecord> train_sequence(const std::vector<Tensor>& inputs, size_t epochs = 10);

    // --- Accessors ---
    [[nodiscard]] const Tensor& weights() const noexcept { return w_; }
    void set_weights(const Tensor& w);
    [[nodiscard]] double learning_rate() const noexcept { return lr_; }
    void set_learning_rate(double lr);
    [[nodiscard]] size_t input_dim() const noexcept { return input_dim_; }

private:
    size_t input_dim_;
    double lr_{0.05};
    Tensor w_;
};

} // namespace roadguard::fundamentals
