#pragma once

#include "roadguard/fundamentals/dense_layer.hpp"
#include "roadguard/fundamentals/mlp.hpp"
#include <string>

namespace roadguard::fundamentals {

/**
 * @brief Weight initialization strategies for neural network layers.
 */
enum class InitStrategy {
    Zero,          ///< Constant zero initialization (demonstrates symmetry breaking failure)
    SmallRandom,   ///< Uniform or normal random with small standard deviation
    XavierGlorot,  ///< Xavier/Glorot initialization: Var = 2 / (fan_in + fan_out)
    HeNormal       ///< He/Kaiming initialization: Var = 2 / fan_in
};

[[nodiscard]] std::string to_string(InitStrategy strategy);

/**
 * @brief Initialize a single dense layer according to the chosen strategy.
 */
void initialize_layer(DenseLayer& layer, InitStrategy strategy, unsigned int seed, double scale = 0.05);

/**
 * @brief Initialize all layers of a MultilayerPerceptron according to the chosen strategy.
 */
void initialize_mlp(MultilayerPerceptron& mlp, InitStrategy strategy, unsigned int seed, double scale = 0.05);

} // namespace roadguard::fundamentals
