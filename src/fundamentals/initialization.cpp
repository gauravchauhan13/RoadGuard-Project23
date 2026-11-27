#include "roadguard/fundamentals/initialization.hpp"
#include <random>
#include <cmath>
#include <stdexcept>

namespace roadguard::fundamentals {

std::string to_string(InitStrategy strategy) {
    switch (strategy) {
        case InitStrategy::Zero: return "Zero";
        case InitStrategy::SmallRandom: return "SmallRandom";
        case InitStrategy::XavierGlorot: return "XavierGlorot";
        case InitStrategy::HeNormal: return "HeNormal";
        default: return "Unknown";
    }
}

void initialize_layer(DenseLayer& layer, InitStrategy strategy, unsigned int seed, double scale) {
    std::mt19937 gen(seed);
    size_t fan_in = layer.in_features();
    size_t fan_out = layer.out_features();

    Tensor W(layer.weights().shape(), 0.0);
    Tensor b(layer.bias().shape(), 0.0); // Biases initialized to zero

    switch (strategy) {
        case InitStrategy::Zero: {
            // All weights and biases remain exactly 0.0
            // Demonstrates symmetry breaking failure in feedforward networks
            for (size_t i = 0; i < W.size(); ++i) {
                W[i] = 0.0;
            }
            break;
        }
        case InitStrategy::SmallRandom: {
            std::normal_distribution<double> dist(0.0, scale);
            for (size_t i = 0; i < W.size(); ++i) {
                W[i] = dist(gen);
            }
            break;
        }
        case InitStrategy::XavierGlorot: {
            // Standard Xavier/Glorot normal: std = sqrt(2 / (fan_in + fan_out))
            double std_dev = std::sqrt(2.0 / static_cast<double>(fan_in + fan_out));
            std::normal_distribution<double> dist(0.0, std_dev);
            for (size_t i = 0; i < W.size(); ++i) {
                W[i] = dist(gen);
            }
            break;
        }
        case InitStrategy::HeNormal: {
            // He/Kaiming normal: std = sqrt(2 / fan_in)
            double std_dev = std::sqrt(2.0 / static_cast<double>(fan_in));
            std::normal_distribution<double> dist(0.0, std_dev);
            for (size_t i = 0; i < W.size(); ++i) {
                W[i] = dist(gen);
            }
            break;
        }
    }

    layer.set_weights(W);
    layer.set_bias(b);
}

void initialize_mlp(MultilayerPerceptron& mlp, InitStrategy strategy, unsigned int seed, double scale) {
    auto& layers = mlp.mutable_layers();
    for (size_t i = 0; i < layers.size(); ++i) {
        initialize_layer(layers[i], strategy, seed + static_cast<unsigned int>(i * 100), scale);
    }
}

} // namespace roadguard::fundamentals
