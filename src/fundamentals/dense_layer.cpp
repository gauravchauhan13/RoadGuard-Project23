#include "roadguard/fundamentals/dense_layer.hpp"
#include <random>
#include <stdexcept>

namespace roadguard::fundamentals {

DenseLayer::DenseLayer(size_t in_features, size_t out_features, const std::string& name)
    : in_features_(in_features),
      out_features_(out_features),
      name_(name.empty() ? ("dense_" + std::to_string(in_features) + "x" + std::to_string(out_features)) : name),
      W_({in_features, out_features}, 0.0),
      b_({1, out_features}, 0.0),
      grad_W_({in_features, out_features}, 0.0),
      grad_b_({1, out_features}, 0.0) {
    if (in_features == 0 || out_features == 0) {
        throw std::invalid_argument("DenseLayer: dimensions must be non-zero.");
    }
}

Tensor DenseLayer::forward(const Tensor& X) {
    Tensor X_2d;
    if (X.rank() == 1) {
        if (X.size() != in_features_) {
            throw std::invalid_argument("DenseLayer::forward: vector input size (" +
                                        std::to_string(X.size()) + ") != in_features (" +
                                        std::to_string(in_features_) + ")");
        }
        X_2d = X.reshape({1, in_features_});
    } else if (X.rank() == 2) {
        if (X.shape()[1] != in_features_) {
            throw std::invalid_argument("DenseLayer::forward: matrix input feature dim (" +
                                        std::to_string(X.shape()[1]) + ") != in_features (" +
                                        std::to_string(in_features_) + ")");
        }
        X_2d = X;
    } else {
        throw std::invalid_argument("DenseLayer::forward: input must be a 1D vector or 2D matrix.");
    }

    cached_X_ = X_2d;

    // Linear pre-activation: Z = X * W + b
    Tensor linear = Tensor::matmul(cached_X_, W_);
    cached_Z_ = linear + b_; // Broadcasts (1, out_features) across batch

    // Post-activation: A = sigmoid(Z)
    cached_A_ = Activation::apply_sigmoid(cached_Z_);
    return cached_A_;
}

Tensor DenseLayer::backward(const Tensor& dL_dA) {
    if (dL_dA.shape() != cached_A_.shape()) {
        throw std::invalid_argument("DenseLayer::backward: dL_dA shape mismatch.");
    }

    size_t batch_size = cached_A_.shape()[0];
    Tensor dL_dZ({batch_size, out_features_}, 0.0);

    // dL/dZ = dL/dA (*) sigma'(Z)
    for (size_t i = 0; i < cached_A_.size(); ++i) {
        double d_act = Activation::sigmoid_derivative_from_output(cached_A_[i]);
        dL_dZ[i] = dL_dA[i] * d_act;
    }

    // Weight gradient: dL/dW = X^T * dL/dZ
    grad_W_ = Tensor::matmul(cached_X_.transpose_2d(), dL_dZ);

    // Bias gradient: dL/db = sum_batch(dL/dZ)
    grad_b_ = Tensor({1, out_features_}, 0.0);
    for (size_t r = 0; r < batch_size; ++r) {
        for (size_t c = 0; c < out_features_; ++c) {
            grad_b_(0, c) += dL_dZ(r, c);
        }
    }

    // Input gradient: dL/dX = dL/dZ * W^T
    Tensor dL_dX = Tensor::matmul(dL_dZ, W_.transpose_2d());
    return dL_dX;
}

void DenseLayer::update_parameters(double learning_rate) {
    for (size_t i = 0; i < W_.size(); ++i) {
        W_[i] -= learning_rate * grad_W_[i];
    }
    for (size_t i = 0; i < b_.size(); ++i) {
        b_[i] -= learning_rate * grad_b_[i];
    }
}

void DenseLayer::set_weights(const Tensor& W) {
    if (W.shape() != W_.shape()) {
        throw std::invalid_argument("DenseLayer::set_weights: shape mismatch.");
    }
    W_ = W;
}

void DenseLayer::set_bias(const Tensor& b) {
    if (b.shape() != b_.shape()) {
        throw std::invalid_argument("DenseLayer::set_bias: shape mismatch.");
    }
    b_ = b;
}

void DenseLayer::initialize_parameters(unsigned int seed, double scale) {
    std::mt19937 gen(seed);
    std::normal_distribution<double> dist(0.0, scale);

    for (size_t i = 0; i < W_.size(); ++i) {
        W_[i] = dist(gen);
    }
    for (size_t i = 0; i < b_.size(); ++i) {
        b_[i] = 0.0;
    }
}

} // namespace roadguard::fundamentals
