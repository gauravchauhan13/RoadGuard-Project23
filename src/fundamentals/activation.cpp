#include "roadguard/fundamentals/activation.hpp"
#include <cmath>

namespace roadguard::fundamentals {

double Activation::step(double z) noexcept {
    return (z >= 0.0) ? 1.0 : 0.0;
}

double Activation::step_derivative(double /*z*/) noexcept {
    // Step function derivative is 0.0 almost everywhere.
    // At z = 0, the analytical derivative is undefined (Dirac delta distribution in generalized functions).
    // In gradient-based neural networks, this yields zero gradients everywhere, preventing weight updates.
    return 0.0;
}

double Activation::sigmoid(double z) noexcept {
    // Numerically stable sigmoid to prevent overflow
    if (z >= 0.0) {
        double ez = std::exp(-z);
        return 1.0 / (1.0 + ez);
    } else {
        double ez = std::exp(z);
        return ez / (1.0 + ez);
    }
}

double Activation::sigmoid_derivative(double z) noexcept {
    double s = sigmoid(z);
    return s * (1.0 - s);
}

double Activation::sigmoid_derivative_from_output(double a) noexcept {
    return a * (1.0 - a);
}

double Activation::tanh(double z) noexcept {
    // std::tanh is IEEE-754 compliant, continuous, odd-symmetric, and bounded in [-1.0, 1.0]
    return std::tanh(z);
}

double Activation::tanh_derivative(double z) noexcept {
    double th = std::tanh(z);
    return 1.0 - th * th;
}

double Activation::tanh_derivative_from_output(double a) noexcept {
    return 1.0 - a * a;
}

Tensor Activation::apply_step(const Tensor& z) {
    Tensor out(z.shape());
    for (size_t i = 0; i < z.size(); ++i) {
        out[i] = step(z[i]);
    }
    return out;
}

Tensor Activation::apply_step_derivative(const Tensor& z) {
    Tensor out(z.shape());
    for (size_t i = 0; i < z.size(); ++i) {
        out[i] = step_derivative(z[i]);
    }
    return out;
}

Tensor Activation::apply_sigmoid(const Tensor& z) {
    Tensor out(z.shape());
    for (size_t i = 0; i < z.size(); ++i) {
        out[i] = sigmoid(z[i]);
    }
    return out;
}

Tensor Activation::apply_sigmoid_derivative(const Tensor& z) {
    Tensor out(z.shape());
    for (size_t i = 0; i < z.size(); ++i) {
        out[i] = sigmoid_derivative(z[i]);
    }
    return out;
}

Tensor Activation::apply_sigmoid_derivative_from_output(const Tensor& a) {
    Tensor out(a.shape());
    for (size_t i = 0; i < a.size(); ++i) {
        out[i] = sigmoid_derivative_from_output(a[i]);
    }
    return out;
}

Tensor Activation::apply_tanh(const Tensor& z) {
    Tensor out(z.shape());
    for (size_t i = 0; i < z.size(); ++i) {
        out[i] = tanh(z[i]);
    }
    return out;
}

Tensor Activation::apply_tanh_derivative(const Tensor& z) {
    Tensor out(z.shape());
    for (size_t i = 0; i < z.size(); ++i) {
        out[i] = tanh_derivative(z[i]);
    }
    return out;
}

Tensor Activation::apply_tanh_derivative_from_output(const Tensor& a) {
    Tensor out(a.shape());
    for (size_t i = 0; i < a.size(); ++i) {
        out[i] = tanh_derivative_from_output(a[i]);
    }
    return out;
}

} // namespace roadguard::fundamentals
