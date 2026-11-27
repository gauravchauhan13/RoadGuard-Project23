#pragma once

#include "roadguard/fundamentals/mlp.hpp"
#include <string>
#include <vector>
#include <iostream>

namespace roadguard::fundamentals {

/**
 * @brief Descriptor for a single learnable model parameter tensor (weights or biases).
 */
struct ParameterEntry {
    std::string name;
    std::vector<size_t> shape;
    size_t element_count{0};
    double mean_value{0.0};
    double l2_norm{0.0};
    double grad_l2_norm{0.0};
};

/**
 * @brief Static operational hyperparameters governing model architecture and optimization.
 */
struct HyperparameterConfig {
    double learning_rate{0.1};
    std::vector<size_t> layer_sizes{2, 4, 1};
    std::string activation_type{"Sigmoid"};
    std::string loss_type{"MeanSquaredError"};
    size_t batch_size{4};
    size_t num_epochs{5000};
    unsigned int random_seed{42};

    [[nodiscard]] std::string to_json() const;
    void to_json_file(const std::string& filepath) const;
};

/**
 * @brief Explicit registry tracking trainable parameters vs operational hyperparameters.
 */
class ParameterRegistry {
public:
    ParameterRegistry() = default;

    /// Extract and register all parameters from an active MLP
    void inspect_network(const MultilayerPerceptron& mlp);

    [[nodiscard]] const std::vector<ParameterEntry>& entries() const noexcept { return entries_; }
    [[nodiscard]] size_t total_trainable_parameters() const noexcept { return total_count_; }

    [[nodiscard]] std::string to_json() const;
    void to_json_file(const std::string& filepath) const;

    void print_summary(std::ostream& os) const;

private:
    std::vector<ParameterEntry> entries_;
    size_t total_count_{0};
};

} // namespace roadguard::fundamentals
