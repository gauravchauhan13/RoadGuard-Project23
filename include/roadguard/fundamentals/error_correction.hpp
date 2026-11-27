#pragma once

#include "roadguard/fundamentals/tensor.hpp"
#include <vector>
#include <string>

namespace roadguard::fundamentals {

/**
 * @brief Record of error correction performance per epoch.
 */
struct ErrorCorrectionEpochRecord {
    size_t epoch{0};
    size_t total_samples{0};
    size_t error_count{0};
    double error_rate{0.0};
    double accuracy{0.0};
    std::vector<double> weights;
    double bias{0.0};
};

/**
 * @brief Error-Correction Learning Model (Perceptron / Delta-Rule Classifier).
 * 
 * Distinct from general backpropagation: directly applies error-driven updates
 * to adjust linear decision boundaries:
 * 
 * Prediction:
 *   z = w^T * x + b
 *   y_pred = (z >= 0) ? 1 : 0
 * 
 * Error:
 *   e = y_target - y_pred   in {-1, 0, 1}
 * 
 * Weight & Bias Correction:
 *   w <- w + eta * e * x
 *   b <- b + eta * e
 * 
 * If e == 0, no update is performed.
 * If data is linearly separable, guaranteed to converge in a finite number of steps.
 */
class ErrorCorrectionNeuron {
public:
    explicit ErrorCorrectionNeuron(size_t input_dim, double learning_rate = 0.1);

    /// Predict binary class: 0 or 1
    [[nodiscard]] int predict(const Tensor& x) const;

    /// Continuous linear projection: z = w^T * x + b
    [[nodiscard]] double forward(const Tensor& x) const;

    /// Single sample error-correction step. Returns true if error occurred and weights were corrected.
    bool train_sample(const Tensor& x, int y_target);

    /// Train over full dataset for multiple epochs until convergence or max_epochs
    std::vector<ErrorCorrectionEpochRecord> train(const Tensor& X, const Tensor& Y, size_t max_epochs = 100);

    // --- Accessors ---
    [[nodiscard]] const Tensor& weights() const noexcept { return w_; }
    void set_weights(const Tensor& w);
    [[nodiscard]] double bias() const noexcept { return b_; }
    void set_bias(double b) noexcept { b_ = b; }
    [[nodiscard]] double learning_rate() const noexcept { return lr_; }
    void set_learning_rate(double lr);
    [[nodiscard]] size_t input_dim() const noexcept { return input_dim_; }

private:
    size_t input_dim_;
    double lr_{0.1};
    Tensor w_;
    double b_{0.0};
};

} // namespace roadguard::fundamentals
