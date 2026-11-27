#include "roadguard/sequence/lstm_cell.hpp"
#include "roadguard/fundamentals/activation.hpp"
#include <random>
#include <algorithm>
#include <cmath>

namespace roadguard::sequence {

LSTMCell::LSTMCell(size_t input_dim, size_t hidden_dim, unsigned int seed)
    : input_dim_(input_dim), hidden_dim_(hidden_dim) {
    size_t weight_in_sz = hidden_dim * input_dim;
    size_t weight_rec_sz = hidden_dim * hidden_dim;
    size_t bias_sz = hidden_dim;

    W_f.resize(weight_in_sz); W_i.resize(weight_in_sz); W_c.resize(weight_in_sz); W_o.resize(weight_in_sz);
    U_f.resize(weight_rec_sz); U_i.resize(weight_rec_sz); U_c.resize(weight_rec_sz); U_o.resize(weight_rec_sz);
    b_f.resize(bias_sz); b_i.resize(bias_sz); b_c.resize(bias_sz); b_o.resize(bias_sz);

    dW_f.resize(weight_in_sz, 0.0); dW_i.resize(weight_in_sz, 0.0); dW_c.resize(weight_in_sz, 0.0); dW_o.resize(weight_in_sz, 0.0);
    dU_f.resize(weight_rec_sz, 0.0); dU_i.resize(weight_rec_sz, 0.0); dU_c.resize(weight_rec_sz, 0.0); dU_o.resize(weight_rec_sz, 0.0);
    db_f.resize(bias_sz, 0.0); db_i.resize(bias_sz, 0.0); db_c.resize(bias_sz, 0.0); db_o.resize(bias_sz, 0.0);

    init_weights(seed);
}

void LSTMCell::init_weights(unsigned int seed) {
    std::mt19937 gen(seed);
    // Xavier / Glorot uniform initialization: limit = sqrt(6 / (fan_in + fan_out))
    double limit_in = std::sqrt(6.0 / static_cast<double>(input_dim_ + hidden_dim_));
    double limit_rec = std::sqrt(6.0 / static_cast<double>(hidden_dim_ + hidden_dim_));

    std::uniform_real_distribution<double> dist_in(-limit_in, limit_in);
    std::uniform_real_distribution<double> dist_rec(-limit_rec, limit_rec);

    for (size_t i = 0; i < W_f.size(); ++i) {
        W_f[i] = dist_in(gen);
        W_i[i] = dist_in(gen);
        W_c[i] = dist_in(gen);
        W_o[i] = dist_in(gen);
    }

    for (size_t i = 0; i < U_f.size(); ++i) {
        U_f[i] = dist_rec(gen);
        U_i[i] = dist_rec(gen);
        U_c[i] = dist_rec(gen);
        U_o[i] = dist_rec(gen);
    }

    // Initialize forget gate bias to 1.0 (standard deep learning practice to enable long-term memory at start)
    // and others to 0.0
    for (size_t i = 0; i < b_f.size(); ++i) {
        b_f[i] = 1.0;
        b_i[i] = 0.0;
        b_c[i] = 0.0;
        b_o[i] = 0.0;
    }
}

size_t LSTMCell::parameter_count() const noexcept {
    return 4 * (hidden_dim_ * input_dim_ + hidden_dim_ * hidden_dim_ + hidden_dim_);
}

void LSTMCell::forward_step(
    const std::vector<double>& x_t,
    const std::vector<double>& h_prev,
    const std::vector<double>& c_prev,
    std::vector<double>& h_out,
    std::vector<double>& c_out,
    LSTMStepCache& cache
) const {
    h_out.resize(hidden_dim_);
    c_out.resize(hidden_dim_);

    cache.x = x_t;
    cache.h_prev = h_prev;
    cache.c_prev = c_prev;
    cache.f.resize(hidden_dim_);
    cache.i.resize(hidden_dim_);
    cache.c_cand.resize(hidden_dim_);
    cache.c.resize(hidden_dim_);
    cache.o.resize(hidden_dim_);
    cache.tanh_c.resize(hidden_dim_);
    cache.h.resize(hidden_dim_);

    using fundamentals::Activation;

    for (size_t j = 0; j < hidden_dim_; ++j) {
        double z_f = b_f[j];
        double z_i = b_i[j];
        double z_c = b_c[j];
        double z_o = b_o[j];

        // Input projection: W * x
        for (size_t k = 0; k < input_dim_; ++k) {
            double x_val = x_t[k];
            size_t w_idx = j * input_dim_ + k;
            z_f += W_f[w_idx] * x_val;
            z_i += W_i[w_idx] * x_val;
            z_c += W_c[w_idx] * x_val;
            z_o += W_o[w_idx] * x_val;
        }

        // Recurrent projection: U * h_prev
        for (size_t k = 0; k < hidden_dim_; ++k) {
            double h_val = h_prev[k];
            size_t u_idx = j * hidden_dim_ + k;
            z_f += U_f[u_idx] * h_val;
            z_i += U_i[u_idx] * h_val;
            z_c += U_c[u_idx] * h_val;
            z_o += U_o[u_idx] * h_val;
        }

        // Gate activations
        double f_j = Activation::sigmoid(z_f);
        double i_j = Activation::sigmoid(z_i);
        double c_cand_j = Activation::tanh(z_c);
        double o_j = Activation::sigmoid(z_o);

        // Cell state update
        double c_j = f_j * c_prev[j] + i_j * c_cand_j;
        double tanh_c_j = Activation::tanh(c_j);

        // Hidden state update
        double h_j = o_j * tanh_c_j;

        cache.f[j] = f_j;
        cache.i[j] = i_j;
        cache.c_cand[j] = c_cand_j;
        cache.c[j] = c_j;
        cache.o[j] = o_j;
        cache.tanh_c[j] = tanh_c_j;
        cache.h[j] = h_j;

        c_out[j] = c_j;
        h_out[j] = h_j;
    }
}

void LSTMCell::backward_step(
    const LSTMStepCache& cache,
    const std::vector<double>& dh_t,
    const std::vector<double>& dc_t,
    std::vector<double>& dh_prev,
    std::vector<double>& dc_prev
) {
    dh_prev.assign(hidden_dim_, 0.0);
    dc_prev.assign(hidden_dim_, 0.0);

    for (size_t j = 0; j < hidden_dim_; ++j) {
        double dh_j = dh_t[j];
        double f_j = cache.f[j];
        double i_j = cache.i[j];
        double c_cand_j = cache.c_cand[j];
        double o_j = cache.o[j];
        double tanh_c_j = cache.tanh_c[j];
        double c_prev_j = cache.c_prev[j];

        // Gradient w.r.t. output gate: o_t = h_t / tanh(c_t)
        double do_j = dh_j * tanh_c_j;
        double dz_o = do_j * o_j * (1.0 - o_j);

        // Total gradient w.r.t. cell state c_t
        double dc_total = dc_t[j] + (dh_j * o_j * (1.0 - tanh_c_j * tanh_c_j));

        // Gradient w.r.t. previous cell state c_{t-1}: c_t = f_t * c_{t-1} + ...
        dc_prev[j] = dc_total * f_j;

        // Gradient w.r.t. forget gate
        double df_j = dc_total * c_prev_j;
        double dz_f = df_j * f_j * (1.0 - f_j);

        // Gradient w.r.t. input gate
        double di_j = dc_total * c_cand_j;
        double dz_i = di_j * i_j * (1.0 - i_j);

        // Gradient w.r.t. candidate cell
        double dc_cand_j = dc_total * i_j;
        double dz_c = dc_cand_j * (1.0 - c_cand_j * c_cand_j);

        // Accumulate bias gradients
        db_f[j] += dz_f;
        db_i[j] += dz_i;
        db_c[j] += dz_c;
        db_o[j] += dz_o;

        // Accumulate input weight gradients: dW += dz * x^T
        for (size_t k = 0; k < input_dim_; ++k) {
            double x_k = cache.x[k];
            size_t w_idx = j * input_dim_ + k;
            dW_f[w_idx] += dz_f * x_k;
            dW_i[w_idx] += dz_i * x_k;
            dW_c[w_idx] += dz_c * x_k;
            dW_o[w_idx] += dz_o * x_k;
        }

        // Accumulate recurrent weight gradients: dU += dz * h_prev^T
        for (size_t k = 0; k < hidden_dim_; ++k) {
            double h_prev_k = cache.h_prev[k];
            size_t u_idx = j * hidden_dim_ + k;
            dU_f[u_idx] += dz_f * h_prev_k;
            dU_i[u_idx] += dz_i * h_prev_k;
            dU_c[u_idx] += dz_c * h_prev_k;
            dU_o[u_idx] += dz_o * h_prev_k;
        }

        // Backpropagate to h_prev: dh_prev += U^T * dz
        for (size_t k = 0; k < hidden_dim_; ++k) {
            size_t u_idx = j * hidden_dim_ + k;
            dh_prev[k] += U_f[u_idx] * dz_f
                        + U_i[u_idx] * dz_i
                        + U_c[u_idx] * dz_c
                        + U_o[u_idx] * dz_o;
        }
    }
}

void LSTMCell::zero_gradients() {
    std::fill(dW_f.begin(), dW_f.end(), 0.0);
    std::fill(dW_i.begin(), dW_i.end(), 0.0);
    std::fill(dW_c.begin(), dW_c.end(), 0.0);
    std::fill(dW_o.begin(), dW_o.end(), 0.0);

    std::fill(dU_f.begin(), dU_f.end(), 0.0);
    std::fill(dU_i.begin(), dU_i.end(), 0.0);
    std::fill(dU_c.begin(), dU_c.end(), 0.0);
    std::fill(dU_o.begin(), dU_o.end(), 0.0);

    std::fill(db_f.begin(), db_f.end(), 0.0);
    std::fill(db_i.begin(), db_i.end(), 0.0);
    std::fill(db_c.begin(), db_c.end(), 0.0);
    std::fill(db_o.begin(), db_o.end(), 0.0);
}

void LSTMCell::apply_gradients(double lr, double clip_norm, double weight_decay) {
    // 1. Compute global L2 norm of gradients
    double norm_sq = 0.0;
    auto add_norm = [&norm_sq](const std::vector<double>& g) {
        for (double val : g) norm_sq += val * val;
    };

    add_norm(dW_f); add_norm(dW_i); add_norm(dW_c); add_norm(dW_o);
    add_norm(dU_f); add_norm(dU_i); add_norm(dU_c); add_norm(dU_o);
    add_norm(db_f); add_norm(db_i); add_norm(db_c); add_norm(db_o);

    double total_norm = std::sqrt(norm_sq);
    double scale = (total_norm > clip_norm && total_norm > 1e-12) ? (clip_norm / total_norm) : 1.0;

    // 2. Parameter update with weight decay
    auto update_param = [lr, scale, weight_decay](std::vector<double>& p, const std::vector<double>& g) {
        for (size_t i = 0; i < p.size(); ++i) {
            p[i] -= lr * (g[i] * scale + weight_decay * p[i]);
        }
    };

    update_param(W_f, dW_f); update_param(W_i, dW_i); update_param(W_c, dW_c); update_param(W_o, dW_o);
    update_param(U_f, dU_f); update_param(U_i, dU_i); update_param(U_c, dU_c); update_param(U_o, dU_o);
    update_param(b_f, db_f); update_param(b_i, db_i); update_param(b_c, db_c); update_param(b_o, db_o);
}

} // namespace roadguard::sequence

