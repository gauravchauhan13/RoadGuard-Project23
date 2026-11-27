#pragma once

#include "roadguard/fundamentals/tensor.hpp"
#include <vector>
#include <cmath>

namespace roadguard::sequence {

/**
 * @brief State cache for a single time step of an LSTM cell during forward execution.
 */
struct LSTMStepCache {
    std::vector<double> x;          // Input vector at time t (size D)
    std::vector<double> h_prev;     // Previous hidden state h_{t-1} (size H)
    std::vector<double> c_prev;     // Previous cell state c_{t-1} (size H)
    std::vector<double> f;          // Forget gate activations (size H)
    std::vector<double> i;          // Input gate activations (size H)
    std::vector<double> c_cand;     // Candidate cell activations \tilde{c}_t (size H)
    std::vector<double> c;          // New cell state c_t (size H)
    std::vector<double> o;          // Output gate activations (size H)
    std::vector<double> tanh_c;     // tanh(c_t) (size H)
    std::vector<double> h;          // New hidden state h_t (size H)
};

/**
 * @brief First-principles canonical LSTM cell implementing standard 4-gate formulation.
 * 
 * Equations:
 *   f_t = sigmoid(W_f x_t + U_f h_{t-1} + b_f)
 *   i_t = sigmoid(W_i x_t + U_i h_{t-1} + b_i)
 *   \tilde{c}_t = tanh(W_c x_t + U_c h_{t-1} + b_c)
 *   c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t
 *   o_t = sigmoid(W_o x_t + U_o h_{t-1} + b_o)
 *   h_t = o_t \odot tanh(c_t)
 */
class LSTMCell {
public:
    LSTMCell(size_t input_dim, size_t hidden_dim, unsigned int seed = 42);

    [[nodiscard]] size_t input_dim() const noexcept { return input_dim_; }
    [[nodiscard]] size_t hidden_dim() const noexcept { return hidden_dim_; }

    /// Forward pass for a single time step
    void forward_step(
        const std::vector<double>& x_t,
        const std::vector<double>& h_prev,
        const std::vector<double>& c_prev,
        std::vector<double>& h_out,
        std::vector<double>& c_out,
        LSTMStepCache& cache
    ) const;

    /// Backward pass through a single time step, accumulating parameter gradients
    void backward_step(
        const LSTMStepCache& cache,
        const std::vector<double>& dh_t,
        const std::vector<double>& dc_t,
        std::vector<double>& dh_prev,
        std::vector<double>& dc_prev
    );

    /// Zero accumulated gradients
    void zero_gradients();

    /// Update parameters using simple SGD / Adam step with gradient clipping
    void apply_gradients(double lr, double clip_norm = 5.0, double weight_decay = 0.0001);

    /// Total parameter count of this cell: 4 * (H * D + H * H + H)
    [[nodiscard]] size_t parameter_count() const noexcept;

    // Direct access to weights for verification & inspection
    std::vector<double> W_f, W_i, W_c, W_o;  // Input weights (H x D each)
    std::vector<double> U_f, U_i, U_c, U_o;  // Recurrent weights (H x H each)
    std::vector<double> b_f, b_i, b_c, b_o;  // Biases (H each)

    // Gradients
    std::vector<double> dW_f, dW_i, dW_c, dW_o;
    std::vector<double> dU_f, dU_i, dU_c, dU_o;
    std::vector<double> db_f, db_i, db_c, db_o;

private:
    size_t input_dim_;
    size_t hidden_dim_;

    void init_weights(unsigned int seed);
};

} // namespace roadguard::sequence

