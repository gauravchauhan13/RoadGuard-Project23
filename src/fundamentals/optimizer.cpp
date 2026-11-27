#include "roadguard/fundamentals/optimizer.hpp"
#include <stdexcept>
#include <cmath>

namespace roadguard::fundamentals {

// ============================================================================
// Batch Gradient Descent
// ============================================================================

BatchGD::BatchGD(double learning_rate)
    : Optimizer(learning_rate) {}

void BatchGD::step_param(Tensor& param, const Tensor& grad, size_t /*param_idx*/) {
    if (param.shape() != grad.shape()) {
        throw std::invalid_argument("BatchGD: parameter and gradient shapes must match.");
    }
    for (size_t i = 0; i < param.size(); ++i) {
        param[i] -= lr_ * grad[i];
    }
}

void BatchGD::step(MultilayerPerceptron& mlp) {
    size_t param_idx = 0;
    for (auto& layer : mlp.mutable_layers()) {
        step_param(layer.mutable_weights(), layer.grad_weights(), param_idx++);
        step_param(layer.mutable_bias(), layer.grad_bias(), param_idx++);
    }
}

// ============================================================================
// Stochastic Gradient Descent
// ============================================================================

SGD::SGD(double learning_rate)
    : Optimizer(learning_rate) {}

void SGD::step_param(Tensor& param, const Tensor& grad, size_t /*param_idx*/) {
    if (param.shape() != grad.shape()) {
        throw std::invalid_argument("SGD: parameter and gradient shapes must match.");
    }
    for (size_t i = 0; i < param.size(); ++i) {
        param[i] -= lr_ * grad[i];
    }
}

void SGD::step(MultilayerPerceptron& mlp) {
    size_t param_idx = 0;
    for (auto& layer : mlp.mutable_layers()) {
        step_param(layer.mutable_weights(), layer.grad_weights(), param_idx++);
        step_param(layer.mutable_bias(), layer.grad_bias(), param_idx++);
    }
}

// ============================================================================
// Momentum Optimizer
// ============================================================================

MomentumOptimizer::MomentumOptimizer(double learning_rate, double momentum)
    : Optimizer(learning_rate), momentum_(momentum) {
    if (momentum < 0.0 || momentum >= 1.0) {
        throw std::invalid_argument("Momentum: momentum coefficient must be in [0, 1) (got " + std::to_string(momentum) + ").");
    }
}

void MomentumOptimizer::set_momentum(double mu) {
    if (mu < 0.0 || mu >= 1.0) {
        throw std::invalid_argument("Momentum: momentum coefficient must be in [0, 1) (got " + std::to_string(mu) + ").");
    }
    momentum_ = mu;
}

void MomentumOptimizer::reset() {
    velocities_.clear();
}

void MomentumOptimizer::step_param(Tensor& param, const Tensor& grad, size_t param_idx) {
    if (param.shape() != grad.shape()) {
        throw std::invalid_argument("Momentum: parameter and gradient shapes must match.");
    }
    if (param_idx >= velocities_.size()) {
        velocities_.resize(param_idx + 1);
    }
    if (velocities_[param_idx].shape() != param.shape()) {
        velocities_[param_idx] = Tensor(param.shape(), 0.0);
    }

    auto& v = velocities_[param_idx];
    for (size_t i = 0; i < param.size(); ++i) {
        // v_t = mu * v_{t-1} + grad_t
        v[i] = momentum_ * v[i] + grad[i];
        // theta_{t+1} = theta_t - eta * v_t
        param[i] -= lr_ * v[i];
    }
}

void MomentumOptimizer::step(MultilayerPerceptron& mlp) {
    size_t param_idx = 0;
    for (auto& layer : mlp.mutable_layers()) {
        step_param(layer.mutable_weights(), layer.grad_weights(), param_idx++);
        step_param(layer.mutable_bias(), layer.grad_bias(), param_idx++);
    }
}

// ============================================================================
// Nesterov Accelerated Gradient Optimizer
// ============================================================================

NesterovOptimizer::NesterovOptimizer(double learning_rate, double momentum)
    : Optimizer(learning_rate), momentum_(momentum) {
    if (momentum < 0.0 || momentum >= 1.0) {
        throw std::invalid_argument("Nesterov: momentum coefficient must be in [0, 1) (got " + std::to_string(momentum) + ").");
    }
}

void NesterovOptimizer::set_momentum(double mu) {
    if (mu < 0.0 || mu >= 1.0) {
        throw std::invalid_argument("Nesterov: momentum coefficient must be in [0, 1) (got " + std::to_string(mu) + ").");
    }
    momentum_ = mu;
}

void NesterovOptimizer::reset() {
    velocities_.clear();
}

void NesterovOptimizer::step_param(Tensor& param, const Tensor& grad, size_t param_idx) {
    if (param.shape() != grad.shape()) {
        throw std::invalid_argument("Nesterov: parameter and gradient shapes must match.");
    }
    if (param_idx >= velocities_.size()) {
        velocities_.resize(param_idx + 1);
    }
    if (velocities_[param_idx].shape() != param.shape()) {
        velocities_[param_idx] = Tensor(param.shape(), 0.0);
    }

    auto& v = velocities_[param_idx];
    for (size_t i = 0; i < param.size(); ++i) {
        // v_t = mu * v_{t-1} + grad_t
        v[i] = momentum_ * v[i] + grad[i];
        // theta_{t+1} = theta_t - eta * (grad_t + mu * v_t)
        param[i] -= lr_ * (grad[i] + momentum_ * v[i]);
    }
}

void NesterovOptimizer::step(MultilayerPerceptron& mlp) {
    size_t param_idx = 0;
    for (auto& layer : mlp.mutable_layers()) {
        step_param(layer.mutable_weights(), layer.grad_weights(), param_idx++);
        step_param(layer.mutable_bias(), layer.grad_bias(), param_idx++);
    }
}

} // namespace roadguard::fundamentals
