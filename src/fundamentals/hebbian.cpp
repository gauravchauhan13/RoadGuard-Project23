#include "roadguard/fundamentals/hebbian.hpp"
#include <stdexcept>
#include <cmath>

namespace roadguard::fundamentals {

// ============================================================================
// Classical Hebbian Learning
// ============================================================================

HebbianNeuron::HebbianNeuron(size_t input_dim, double learning_rate)
    : input_dim_(input_dim), lr_(learning_rate), w_({input_dim}, 0.1) {
    if (input_dim == 0) {
        throw std::invalid_argument("HebbianNeuron: input_dim must be positive.");
    }
    if (learning_rate <= 0.0) {
        throw std::invalid_argument("HebbianNeuron: learning_rate must be positive.");
    }
}

void HebbianNeuron::set_weights(const Tensor& w) {
    if (w.shape() != w_.shape()) {
        throw std::invalid_argument("HebbianNeuron::set_weights: shape mismatch.");
    }
    w_ = w;
}

void HebbianNeuron::set_learning_rate(double lr) {
    if (lr <= 0.0) {
        throw std::invalid_argument("HebbianNeuron: learning_rate must be positive.");
    }
    lr_ = lr;
}

double HebbianNeuron::forward(const Tensor& x) const {
    if (x.size() != input_dim_) {
        throw std::invalid_argument("HebbianNeuron::forward: input dimension mismatch.");
    }
    double y = 0.0;
    for (size_t i = 0; i < input_dim_; ++i) {
        y += w_[i] * x[i];
    }
    return y;
}

HebbianStepRecord HebbianNeuron::train_step(const Tensor& x, size_t step_idx) {
    double y = forward(x);

    std::vector<double> update(input_dim_);
    for (size_t i = 0; i < input_dim_; ++i) {
        // Delta w_i = eta * y * x_i
        double delta = lr_ * y * x[i];
        update[i] = delta;
        w_[i] += delta;
    }

    double norm = w_.norm_frobenius();
    std::vector<double> w_vals(w_.data().begin(), w_.data().end());

    return HebbianStepRecord{step_idx, y, norm, w_vals, update};
}

std::vector<HebbianStepRecord> HebbianNeuron::train_sequence(const std::vector<Tensor>& inputs, size_t epochs) {
    std::vector<HebbianStepRecord> records;
    records.reserve(epochs * inputs.size());
    size_t step = 0;

    for (size_t ep = 0; ep < epochs; ++ep) {
        for (const auto& x : inputs) {
            records.push_back(train_step(x, ++step));
        }
    }
    return records;
}

// ============================================================================
// Modified Hebbian Learning (Oja's Rule)
// ============================================================================

ModifiedHebbianNeuron::ModifiedHebbianNeuron(size_t input_dim, double learning_rate)
    : input_dim_(input_dim), lr_(learning_rate), w_({input_dim}, 0.1) {
    if (input_dim == 0) {
        throw std::invalid_argument("ModifiedHebbianNeuron: input_dim must be positive.");
    }
    if (learning_rate <= 0.0) {
        throw std::invalid_argument("ModifiedHebbianNeuron: learning_rate must be positive.");
    }
}

void ModifiedHebbianNeuron::set_weights(const Tensor& w) {
    if (w.shape() != w_.shape()) {
        throw std::invalid_argument("ModifiedHebbianNeuron::set_weights: shape mismatch.");
    }
    w_ = w;
}

void ModifiedHebbianNeuron::set_learning_rate(double lr) {
    if (lr <= 0.0) {
        throw std::invalid_argument("ModifiedHebbianNeuron: learning_rate must be positive.");
    }
    lr_ = lr;
}

double ModifiedHebbianNeuron::forward(const Tensor& x) const {
    if (x.size() != input_dim_) {
        throw std::invalid_argument("ModifiedHebbianNeuron::forward: input dimension mismatch.");
    }
    double y = 0.0;
    for (size_t i = 0; i < input_dim_; ++i) {
        y += w_[i] * x[i];
    }
    return y;
}

HebbianStepRecord ModifiedHebbianNeuron::train_step(const Tensor& x, size_t step_idx) {
    double y = forward(x);

    std::vector<double> update(input_dim_);
    for (size_t i = 0; i < input_dim_; ++i) {
        // Oja's rule: Delta w_i = eta * y * (x_i - y * w_i)
        double delta = lr_ * y * (x[i] - y * w_[i]);
        update[i] = delta;
        w_[i] += delta;
    }

    double norm = w_.norm_frobenius();
    std::vector<double> w_vals(w_.data().begin(), w_.data().end());

    return HebbianStepRecord{step_idx, y, norm, w_vals, update};
}

std::vector<HebbianStepRecord> ModifiedHebbianNeuron::train_sequence(const std::vector<Tensor>& inputs, size_t epochs) {
    std::vector<HebbianStepRecord> records;
    records.reserve(epochs * inputs.size());
    size_t step = 0;

    for (size_t ep = 0; ep < epochs; ++ep) {
        for (const auto& x : inputs) {
            records.push_back(train_step(x, ++step));
        }
    }
    return records;
}

} // namespace roadguard::fundamentals
