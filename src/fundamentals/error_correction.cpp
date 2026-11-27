#include "roadguard/fundamentals/error_correction.hpp"
#include <stdexcept>

namespace roadguard::fundamentals {

ErrorCorrectionNeuron::ErrorCorrectionNeuron(size_t input_dim, double learning_rate)
    : input_dim_(input_dim), lr_(learning_rate), w_({input_dim}, 0.0) {
    if (input_dim == 0) {
        throw std::invalid_argument("ErrorCorrectionNeuron: input_dim must be positive.");
    }
    if (learning_rate <= 0.0) {
        throw std::invalid_argument("ErrorCorrectionNeuron: learning_rate must be positive.");
    }
}

void ErrorCorrectionNeuron::set_learning_rate(double lr) {
    if (lr <= 0.0) {
        throw std::invalid_argument("ErrorCorrectionNeuron: learning_rate must be positive.");
    }
    lr_ = lr;
}

void ErrorCorrectionNeuron::set_weights(const Tensor& w) {
    if (w.shape() != w_.shape()) {
        throw std::invalid_argument("ErrorCorrectionNeuron::set_weights: shape mismatch.");
    }
    w_ = w;
}

double ErrorCorrectionNeuron::forward(const Tensor& x) const {
    if (x.size() != input_dim_) {
        throw std::invalid_argument("ErrorCorrectionNeuron::forward: input dimension mismatch.");
    }
    double z = b_;
    for (size_t i = 0; i < input_dim_; ++i) {
        z += w_[i] * x[i];
    }
    return z;
}

int ErrorCorrectionNeuron::predict(const Tensor& x) const {
    return (forward(x) >= 0.0) ? 1 : 0;
}

bool ErrorCorrectionNeuron::train_sample(const Tensor& x, int y_target) {
    int y_pred = predict(x);
    int error = y_target - y_pred; // in {-1, 0, 1}

    if (error == 0) {
        return false; // Correct prediction: no update
    }

    // Error-correction update rule:
    // w <- w + eta * error * x
    // b <- b + eta * error
    for (size_t i = 0; i < input_dim_; ++i) {
        w_[i] += lr_ * static_cast<double>(error) * x[i];
    }
    b_ += lr_ * static_cast<double>(error);

    return true;
}

std::vector<ErrorCorrectionEpochRecord> ErrorCorrectionNeuron::train(
    const Tensor& X, const Tensor& Y, size_t max_epochs
) {
    if (X.shape().size() != 2 || X.shape()[1] != input_dim_) {
        throw std::invalid_argument("ErrorCorrectionNeuron::train: X shape mismatch.");
    }
    if (Y.shape().size() != 2 || Y.shape()[0] != X.shape()[0]) {
        throw std::invalid_argument("ErrorCorrectionNeuron::train: Y shape mismatch.");
    }

    size_t n_samples = X.shape()[0];
    std::vector<ErrorCorrectionEpochRecord> records;
    records.reserve(max_epochs);

    for (size_t ep = 1; ep <= max_epochs; ++ep) {
        size_t errors = 0;

        for (size_t i = 0; i < n_samples; ++i) {
            Tensor x_sample({input_dim_}, 0.0);
            for (size_t j = 0; j < input_dim_; ++j) {
                x_sample[j] = X.at({i, j});
            }
            int y_targ = static_cast<int>(Y.at({i, 0}));

            if (train_sample(x_sample, y_targ)) {
                errors++;
            }
        }

        double err_rate = static_cast<double>(errors) / static_cast<double>(n_samples);
        double acc = 1.0 - err_rate;
        std::vector<double> w_vals(w_.data().begin(), w_.data().end());

        records.push_back(ErrorCorrectionEpochRecord{
            ep, n_samples, errors, err_rate, acc, w_vals, b_
        });

        // Convergence check: zero errors means linear separation achieved
        if (errors == 0) {
            break;
        }
    }

    return records;
}

} // namespace roadguard::fundamentals
