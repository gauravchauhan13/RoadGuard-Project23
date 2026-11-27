#pragma once

#include "roadguard/fundamentals/tensor.hpp"
#include "roadguard/fundamentals/activation.hpp"
#include <vector>
#include <stdexcept>

namespace roadguard::fundamentals {

/**
 * @brief McCulloch-Pitts artificial neuron (threshold logic unit).
 * 
 * Computes weighted sum: z = sum_i w_i * x_i.
 * Firing rule: y = 1 if z >= threshold, else 0.
 */
class McCullochPittsNeuron {
public:
    McCullochPittsNeuron(const std::vector<double>& weights, double threshold);

    [[nodiscard]] double predict(const std::vector<double>& inputs) const;
    [[nodiscard]] double predict(const Tensor& inputs) const;

    [[nodiscard]] double compute_weighted_sum(const std::vector<double>& inputs) const;
    [[nodiscard]] const std::vector<double>& weights() const noexcept { return weights_; }
    [[nodiscard]] double threshold() const noexcept { return threshold_; }

    // Pre-configured Boolean logic gates
    [[nodiscard]] static McCullochPittsNeuron create_and();
    [[nodiscard]] static McCullochPittsNeuron create_or();
    [[nodiscard]] static McCullochPittsNeuron create_not();
    [[nodiscard]] static McCullochPittsNeuron create_nand();

private:
    std::vector<double> weights_;
    double threshold_;
};

/**
 * @brief Continuous sigmoid neuron.
 * 
 * Computes pre-activation: z = w . x + b.
 * Post-activation output: a = sigma(z).
 */
class SigmoidNeuron {
public:
    SigmoidNeuron(const std::vector<double>& weights, double bias);

    [[nodiscard]] double predict(const std::vector<double>& inputs) const;
    [[nodiscard]] double predict(const Tensor& inputs) const;

    [[nodiscard]] double compute_preactivation(const std::vector<double>& inputs) const;
    [[nodiscard]] const std::vector<double>& weights() const noexcept { return weights_; }
    [[nodiscard]] double bias() const noexcept { return bias_; }

    void set_weights(const std::vector<double>& weights);
    void set_bias(double bias) noexcept { bias_ = bias; }

private:
    std::vector<double> weights_;
    double bias_;
};

} // namespace roadguard::fundamentals
