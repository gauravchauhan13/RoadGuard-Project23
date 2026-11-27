#include "roadguard/fundamentals/regularization.hpp"

namespace roadguard::fundamentals {

L2Regularization::L2Regularization(double lambda)
    : lambda_(lambda) {
    if (lambda < 0.0) {
        throw std::invalid_argument("L2Regularization: lambda coefficient must be non-negative (got " + std::to_string(lambda) + ").");
    }
}

void L2Regularization::set_lambda(double lambda) {
    if (lambda < 0.0) {
        throw std::invalid_argument("L2Regularization: lambda coefficient must be non-negative (got " + std::to_string(lambda) + ").");
    }
    lambda_ = lambda;
}

double L2Regularization::compute_loss(const MultilayerPerceptron& mlp) const {
    if (lambda_ <= 0.0) {
        return 0.0;
    }

    double sum_sq = 0.0;
    for (const auto& layer : mlp.layers()) {
        const auto& W = layer.weights();
        for (size_t i = 0; i < W.size(); ++i) {
            sum_sq += W[i] * W[i];
        }
    }

    return 0.5 * lambda_ * sum_sq;
}

void L2Regularization::apply_gradient(MultilayerPerceptron& mlp) const {
    if (lambda_ <= 0.0) {
        return;
    }

    for (auto& layer : mlp.mutable_layers()) {
        const auto& W = layer.weights();
        auto& grad_W = layer.mutable_grad_weights();
        for (size_t i = 0; i < W.size(); ++i) {
            grad_W[i] += lambda_ * W[i];
        }
    }
}

} // namespace roadguard::fundamentals
