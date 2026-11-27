#include "roadguard/fundamentals/mlp.hpp"
#include <stdexcept>

namespace roadguard::fundamentals {

MultilayerPerceptron::MultilayerPerceptron(const std::vector<size_t>& layer_sizes)
    : layer_sizes_(layer_sizes) {
    if (layer_sizes_.size() < 2) {
        throw std::invalid_argument("MultilayerPerceptron: at least input and output dimensions required (size >= 2).");
    }

    for (size_t i = 0; i < layer_sizes_.size() - 1; ++i) {
        size_t in_dim = layer_sizes_[i];
        size_t out_dim = layer_sizes_[i + 1];
        std::string name = "dense_" + std::to_string(i + 1) + "_(" +
                           std::to_string(in_dim) + "x" + std::to_string(out_dim) + ")";
        layers_.emplace_back(in_dim, out_dim, name);
    }
}

Tensor MultilayerPerceptron::forward(const Tensor& X) {
    Tensor current = X;
    for (auto& layer : layers_) {
        current = layer.forward(current);
    }
    return current;
}

void MultilayerPerceptron::backward(const Tensor& dL_dY) {
    Tensor current_grad = dL_dY;
    // Reverse-mode automatic gradient propagation through dense layers
    for (int i = static_cast<int>(layers_.size()) - 1; i >= 0; --i) {
        current_grad = layers_[static_cast<size_t>(i)].backward(current_grad);
    }
}

void MultilayerPerceptron::update_parameters(double learning_rate) {
    for (auto& layer : layers_) {
        layer.update_parameters(learning_rate);
    }
}

double MultilayerPerceptron::train_step(const Tensor& X, const Tensor& Y, double learning_rate) {
    Tensor Y_hat = forward(X);
    double loss = MeanSquaredError::forward(Y_hat, Y);
    Tensor dL_dY = MeanSquaredError::gradient(Y_hat, Y);
    backward(dL_dY);
    update_parameters(learning_rate);
    return loss;
}

size_t MultilayerPerceptron::total_parameters() const noexcept {
    size_t count = 0;
    for (const auto& layer : layers_) {
        count += layer.weights().size() + layer.bias().size();
    }
    return count;
}

Tensor MultilayerPerceptron::get_parameter_vector() const {
    size_t total = total_parameters();
    Tensor flat({total}, 0.0);
    size_t offset = 0;

    for (const auto& layer : layers_) {
        const auto& w_data = layer.weights().data();
        for (double val : w_data) {
            flat[offset++] = val;
        }
        const auto& b_data = layer.bias().data();
        for (double val : b_data) {
            flat[offset++] = val;
        }
    }
    return flat;
}

void MultilayerPerceptron::set_parameter_vector(const Tensor& flat_params) {
    if (flat_params.size() != total_parameters()) {
        throw std::invalid_argument("MultilayerPerceptron::set_parameter_vector: size mismatch.");
    }
    size_t offset = 0;

    for (auto& layer : layers_) {
        Tensor W(layer.weights().shape());
        for (size_t i = 0; i < W.size(); ++i) {
            W[i] = flat_params[offset++];
        }
        layer.set_weights(W);

        Tensor b(layer.bias().shape());
        for (size_t i = 0; i < b.size(); ++i) {
            b[i] = flat_params[offset++];
        }
        layer.set_bias(b);
    }
}

Tensor MultilayerPerceptron::get_gradient_vector() const {
    size_t total = total_parameters();
    Tensor flat_grad({total}, 0.0);
    size_t offset = 0;

    for (const auto& layer : layers_) {
        const auto& gw_data = layer.grad_weights().data();
        for (double val : gw_data) {
            flat_grad[offset++] = val;
        }
        const auto& gb_data = layer.grad_bias().data();
        for (double val : gb_data) {
            flat_grad[offset++] = val;
        }
    }
    return flat_grad;
}

void MultilayerPerceptron::initialize_parameters(unsigned int seed, double scale) {
    for (size_t i = 0; i < layers_.size(); ++i) {
        layers_[i].initialize_parameters(seed + static_cast<unsigned int>(i * 100), scale);
    }
}

} // namespace roadguard::fundamentals
