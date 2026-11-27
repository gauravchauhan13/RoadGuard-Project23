#include "roadguard/fundamentals/loss.hpp"
#include <stdexcept>

namespace roadguard::fundamentals {

double MeanSquaredError::forward(const Tensor& y_pred, const Tensor& y_true) {
    if (y_pred.shape() != y_true.shape()) {
        throw std::invalid_argument("MeanSquaredError::forward: shape mismatch between y_pred and y_true.");
    }
    if (y_pred.empty()) {
        throw std::invalid_argument("MeanSquaredError::forward: empty tensor.");
    }

    double sum_sq = 0.0;
    for (size_t i = 0; i < y_pred.size(); ++i) {
        double diff = y_pred[i] - y_true[i];
        sum_sq += diff * diff;
    }
    return sum_sq / static_cast<double>(y_pred.size());
}

Tensor MeanSquaredError::gradient(const Tensor& y_pred, const Tensor& y_true) {
    if (y_pred.shape() != y_true.shape()) {
        throw std::invalid_argument("MeanSquaredError::gradient: shape mismatch between y_pred and y_true.");
    }
    if (y_pred.empty()) {
        throw std::invalid_argument("MeanSquaredError::gradient: empty tensor.");
    }

    Tensor grad(y_pred.shape());
    double scale = 2.0 / static_cast<double>(y_pred.size());
    for (size_t i = 0; i < y_pred.size(); ++i) {
        grad[i] = scale * (y_pred[i] - y_true[i]);
    }
    return grad;
}

} // namespace roadguard::fundamentals
