#pragma once

#include "roadguard/fundamentals/tensor.hpp"

namespace roadguard::fundamentals {

/**
 * @brief Mean Squared Error (MSE) loss and analytical gradient computation.
 * 
 * Forward:
 *   L = (1 / N) * sum_i (y_pred_i - y_true_i)^2
 * 
 * Gradient w.r.t y_pred:
 *   dL/dy_pred_i = (2 / N) * (y_pred_i - y_true_i)
 */
class MeanSquaredError {
public:
    /// Compute forward MSE loss scalar
    [[nodiscard]] static double forward(const Tensor& y_pred, const Tensor& y_true);

    /// Compute analytical gradient tensor: dL/dy_pred
    [[nodiscard]] static Tensor gradient(const Tensor& y_pred, const Tensor& y_true);
};

} // namespace roadguard::fundamentals
