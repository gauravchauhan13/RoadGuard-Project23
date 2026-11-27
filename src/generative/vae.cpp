#include "roadguard/generative/vae.hpp"
#include "roadguard/fundamentals/activation.hpp"

#include <cmath>
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <stdexcept>

namespace roadguard::generative {

static inline double sigmoid(double x) {
    if (x >= 0.0) {
        return 1.0 / (1.0 + std::exp(-x));
    } else {
        double z = std::exp(x);
        return z / (1.0 + z);
    }
}

static inline double tanh_act(double x) {
    return std::tanh(x);
}

VariationalAutoencoder::VariationalAutoencoder(
    size_t input_dim,
    size_t hidden_dim1,
    size_t hidden_dim2,
    size_t latent_dim,
    unsigned int seed
) : input_dim_(input_dim),
    hidden_dim1_(hidden_dim1),
    hidden_dim2_(hidden_dim2),
    latent_dim_(latent_dim),
    rng_(seed)
{
    // 1. Allocate encoder parameters
    W_e1_.resize(hidden_dim1_ * input_dim_);
    b_e1_.resize(hidden_dim1_, 0.0);
    W_e2_.resize(hidden_dim2_ * hidden_dim1_);
    b_e2_.resize(hidden_dim2_, 0.0);
    W_mu_.resize(latent_dim_ * hidden_dim2_);
    b_mu_.resize(latent_dim_, 0.0);
    W_logvar_.resize(latent_dim_ * hidden_dim2_);
    b_logvar_.resize(latent_dim_, 0.0);

    // 2. Allocate decoder parameters
    W_d1_.resize(hidden_dim2_ * latent_dim_);
    b_d1_.resize(hidden_dim2_, 0.0);
    W_d2_.resize(hidden_dim1_ * hidden_dim2_);
    b_d2_.resize(hidden_dim1_, 0.0);
    W_d3_.resize(input_dim_ * hidden_dim1_);
    b_d3_.resize(input_dim_, 0.0);

    // 3. Allocate gradient buffers
    dW_e1_.resize(W_e1_.size(), 0.0); db_e1_.resize(b_e1_.size(), 0.0);
    dW_e2_.resize(W_e2_.size(), 0.0); db_e2_.resize(b_e2_.size(), 0.0);
    dW_mu_.resize(W_mu_.size(), 0.0); db_mu_.resize(b_mu_.size(), 0.0);
    dW_logvar_.resize(W_logvar_.size(), 0.0); db_logvar_.resize(b_logvar_.size(), 0.0);

    dW_d1_.resize(W_d1_.size(), 0.0); db_d1_.resize(b_d1_.size(), 0.0);
    dW_d2_.resize(W_d2_.size(), 0.0); db_d2_.resize(b_d2_.size(), 0.0);
    dW_d3_.resize(W_d3_.size(), 0.0); db_d3_.resize(b_d3_.size(), 0.0);

    // 4. Allocate Adam moments
    mW_e1_.assign(W_e1_.size(), 0.0); vW_e1_.assign(W_e1_.size(), 0.0);
    mb_e1_.assign(b_e1_.size(), 0.0); vb_e1_.assign(b_e1_.size(), 0.0);
    mW_e2_.assign(W_e2_.size(), 0.0); vW_e2_.assign(W_e2_.size(), 0.0);
    mb_e2_.assign(b_e2_.size(), 0.0); vb_e2_.assign(b_e2_.size(), 0.0);
    mW_mu_.assign(W_mu_.size(), 0.0); vW_mu_.assign(W_mu_.size(), 0.0);
    mb_mu_.assign(b_mu_.size(), 0.0); vb_mu_.assign(b_mu_.size(), 0.0);
    mW_logvar_.assign(W_logvar_.size(), 0.0); vW_logvar_.assign(W_logvar_.size(), 0.0);
    mb_logvar_.assign(b_logvar_.size(), 0.0); vb_logvar_.assign(b_logvar_.size(), 0.0);

    mW_d1_.assign(W_d1_.size(), 0.0); vW_d1_.assign(W_d1_.size(), 0.0);
    mb_d1_.assign(b_d1_.size(), 0.0); vb_d1_.assign(b_d1_.size(), 0.0);
    mW_d2_.assign(W_d2_.size(), 0.0); vW_d2_.assign(W_d2_.size(), 0.0);
    mb_d2_.assign(b_d2_.size(), 0.0); vb_d2_.assign(b_d2_.size(), 0.0);
    mW_d3_.assign(W_d3_.size(), 0.0); vW_d3_.assign(W_d3_.size(), 0.0);
    mb_d3_.assign(b_d3_.size(), 0.0); vb_d3_.assign(b_d3_.size(), 0.0);

    init_weights(seed);
}

void VariationalAutoencoder::init_weights(unsigned int seed) {
    std::mt19937 gen(seed);

    auto xavier_init = [&gen](std::vector<double>& W, size_t fan_in, size_t fan_out, double scale = 1.0) {
        double limit = scale * std::sqrt(6.0 / static_cast<double>(fan_in + fan_out));
        std::uniform_real_distribution<double> dist(-limit, limit);
        for (double& w : W) w = dist(gen);
    };

    xavier_init(W_e1_, input_dim_, hidden_dim1_);
    std::fill(b_e1_.begin(), b_e1_.end(), 0.0);

    xavier_init(W_e2_, hidden_dim1_, hidden_dim2_);
    std::fill(b_e2_.begin(), b_e2_.end(), 0.0);

    xavier_init(W_mu_, hidden_dim2_, latent_dim_);
    std::fill(b_mu_.begin(), b_mu_.end(), 0.0);

    // Initialize logvar weights slightly smaller to start near prior N(0, I)
    xavier_init(W_logvar_, hidden_dim2_, latent_dim_, 0.1);
    std::fill(b_logvar_.begin(), b_logvar_.end(), 0.0);

    xavier_init(W_d1_, latent_dim_, hidden_dim2_);
    std::fill(b_d1_.begin(), b_d1_.end(), 0.0);

    xavier_init(W_d2_, hidden_dim2_, hidden_dim1_);
    std::fill(b_d2_.begin(), b_d2_.end(), 0.0);

    xavier_init(W_d3_, hidden_dim1_, input_dim_);
    std::fill(b_d3_.begin(), b_d3_.end(), 0.0);
}

size_t VariationalAutoencoder::total_parameter_count() const noexcept {
    return (W_e1_.size() + b_e1_.size())
         + (W_e2_.size() + b_e2_.size())
         + (W_mu_.size() + b_mu_.size())
         + (W_logvar_.size() + b_logvar_.size())
         + (W_d1_.size() + b_d1_.size())
         + (W_d2_.size() + b_d2_.size())
         + (W_d3_.size() + b_d3_.size());
}

std::vector<double> VariationalAutoencoder::forward(
    const std::vector<double>& x,
    std::vector<double>& mu_out,
    std::vector<double>& logvar_out,
    std::vector<double>& z_out,
    bool deterministic
) {
    // 1. Encoder Layer 1: 1024 -> 128 (Tanh)
    std::vector<double> a_e1(hidden_dim1_);
    for (size_t i = 0; i < hidden_dim1_; ++i) {
        double sum = b_e1_[i];
        for (size_t j = 0; j < input_dim_; ++j) {
            sum += W_e1_[i * input_dim_ + j] * x[j];
        }
        a_e1[i] = tanh_act(sum);
    }

    // 2. Encoder Layer 2: 128 -> 32 (Tanh)
    std::vector<double> a_e2(hidden_dim2_);
    for (size_t i = 0; i < hidden_dim2_; ++i) {
        double sum = b_e2_[i];
        for (size_t j = 0; j < hidden_dim1_; ++j) {
            sum += W_e2_[i * hidden_dim1_ + j] * a_e1[j];
        }
        a_e2[i] = tanh_act(sum);
    }

    // 3. Latent heads: 32 -> 2 (Linear)
    mu_out.resize(latent_dim_);
    logvar_out.resize(latent_dim_);
    for (size_t i = 0; i < latent_dim_; ++i) {
        double sum_mu = b_mu_[i];
        double sum_logvar = b_logvar_[i];
        for (size_t j = 0; j < hidden_dim2_; ++j) {
            sum_mu += W_mu_[i * hidden_dim2_ + j] * a_e2[j];
            sum_logvar += W_logvar_[i * hidden_dim2_ + j] * a_e2[j];
        }
        mu_out[i] = sum_mu;
        // Clamp logvar to [-10, 10] for numerical stability
        logvar_out[i] = std::clamp(sum_logvar, -10.0, 10.0);
    }

    // 4. Reparameterization Trick: z = mu + exp(0.5 * logvar) * epsilon
    z_out.resize(latent_dim_);
    std::normal_distribution<double> std_norm(0.0, 1.0);
    for (size_t i = 0; i < latent_dim_; ++i) {
        if (deterministic) {
            z_out[i] = mu_out[i];
        } else {
            double eps = std_norm(rng_);
            double std_dev = std::exp(0.5 * logvar_out[i]);
            z_out[i] = mu_out[i] + std_dev * eps;
        }
    }

    // 5. Decode z -> 1024
    return decode(z_out);
}

std::vector<double> VariationalAutoencoder::encode_mean(const std::vector<double>& x) const {
    // Layer 1: 1024 -> 128 (Tanh)
    std::vector<double> a_e1(hidden_dim1_);
    for (size_t i = 0; i < hidden_dim1_; ++i) {
        double sum = b_e1_[i];
        for (size_t j = 0; j < input_dim_; ++j) {
            sum += W_e1_[i * input_dim_ + j] * x[j];
        }
        a_e1[i] = tanh_act(sum);
    }

    // Layer 2: 128 -> 32 (Tanh)
    std::vector<double> a_e2(hidden_dim2_);
    for (size_t i = 0; i < hidden_dim2_; ++i) {
        double sum = b_e2_[i];
        for (size_t j = 0; j < hidden_dim1_; ++j) {
            sum += W_e2_[i * hidden_dim1_ + j] * a_e1[j];
        }
        a_e2[i] = tanh_act(sum);
    }

    // Mean Head: 32 -> 2 (Linear)
    std::vector<double> mu(latent_dim_);
    for (size_t i = 0; i < latent_dim_; ++i) {
        double sum = b_mu_[i];
        for (size_t j = 0; j < hidden_dim2_; ++j) {
            sum += W_mu_[i * hidden_dim2_ + j] * a_e2[j];
        }
        mu[i] = sum;
    }
    return mu;
}

std::vector<double> VariationalAutoencoder::decode(const std::vector<double>& z) const {
    // 1. Decoder Layer 1: 2 -> 32 (Tanh)
    std::vector<double> a_d1(hidden_dim2_);
    for (size_t i = 0; i < hidden_dim2_; ++i) {
        double sum = b_d1_[i];
        for (size_t j = 0; j < latent_dim_; ++j) {
            sum += W_d1_[i * latent_dim_ + j] * z[j];
        }
        a_d1[i] = tanh_act(sum);
    }

    // 2. Decoder Layer 2: 32 -> 128 (Tanh)
    std::vector<double> a_d2(hidden_dim1_);
    for (size_t i = 0; i < hidden_dim1_; ++i) {
        double sum = b_d2_[i];
        for (size_t j = 0; j < hidden_dim2_; ++j) {
            sum += W_d2_[i * hidden_dim2_ + j] * a_d1[j];
        }
        a_d2[i] = tanh_act(sum);
    }

    // 3. Decoder Layer 3: 128 -> 1024 (Sigmoid)
    std::vector<double> x_recon(input_dim_);
    for (size_t i = 0; i < input_dim_; ++i) {
        double sum = b_d3_[i];
        for (size_t j = 0; j < hidden_dim1_; ++j) {
            sum += W_d3_[i * hidden_dim1_ + j] * a_d2[j];
        }
        x_recon[i] = sigmoid(sum);
    }

    return x_recon;
}

std::vector<std::vector<double>> VariationalAutoencoder::generate_samples(
    size_t n,
    unsigned int gen_seed
) const {
    std::mt19937 gen(gen_seed);
    std::normal_distribution<double> dist(0.0, 1.0);

    std::vector<std::vector<double>> samples(n);
    std::vector<double> z(latent_dim_);

    for (size_t s = 0; s < n; ++s) {
        for (size_t i = 0; i < latent_dim_; ++i) {
            z[i] = dist(gen);
        }
        samples[s] = decode(z);
    }
    return samples;
}

void VariationalAutoencoder::zero_gradients() {
    std::fill(dW_e1_.begin(), dW_e1_.end(), 0.0); std::fill(db_e1_.begin(), db_e1_.end(), 0.0);
    std::fill(dW_e2_.begin(), dW_e2_.end(), 0.0); std::fill(db_e2_.begin(), db_e2_.end(), 0.0);
    std::fill(dW_mu_.begin(), dW_mu_.end(), 0.0); std::fill(db_mu_.begin(), db_mu_.end(), 0.0);
    std::fill(dW_logvar_.begin(), dW_logvar_.end(), 0.0); std::fill(db_logvar_.begin(), db_logvar_.end(), 0.0);

    std::fill(dW_d1_.begin(), dW_d1_.end(), 0.0); std::fill(db_d1_.begin(), db_d1_.end(), 0.0);
    std::fill(dW_d2_.begin(), dW_d2_.end(), 0.0); std::fill(db_d2_.begin(), db_d2_.end(), 0.0);
    std::fill(dW_d3_.begin(), dW_d3_.end(), 0.0); std::fill(db_d3_.begin(), db_d3_.end(), 0.0);
}

void VariationalAutoencoder::apply_adam_step(double lr, double clip_norm, double weight_decay) {
    adam_step_++;

    // 1. Global gradient L2 norm
    double norm_sq = 0.0;
    auto add_norm = [&norm_sq](const std::vector<double>& g) {
        for (double val : g) norm_sq += val * val;
    };

    add_norm(dW_e1_); add_norm(db_e1_);
    add_norm(dW_e2_); add_norm(db_e2_);
    add_norm(dW_mu_); add_norm(db_mu_);
    add_norm(dW_logvar_); add_norm(db_logvar_);
    add_norm(dW_d1_); add_norm(db_d1_);
    add_norm(dW_d2_); add_norm(db_d2_);
    add_norm(dW_d3_); add_norm(db_d3_);

    double total_norm = std::sqrt(norm_sq);
    double scale = (total_norm > clip_norm && total_norm > 1e-12) ? (clip_norm / total_norm) : 1.0;

    double beta1 = 0.9;
    double beta2 = 0.999;
    double eps = 1e-8;
    double bc1 = 1.0 - std::pow(beta1, static_cast<double>(adam_step_));
    double bc2 = 1.0 - std::pow(beta2, static_cast<double>(adam_step_));

    auto update_adam = [lr, beta1, beta2, eps, scale, weight_decay, bc1, bc2](
        std::vector<double>& p, const std::vector<double>& g, std::vector<double>& m, std::vector<double>& v, bool apply_wd
    ) {
        for (size_t i = 0; i < p.size(); ++i) {
            double grad = g[i] * scale;
            m[i] = beta1 * m[i] + (1.0 - beta1) * grad;
            v[i] = beta2 * v[i] + (1.0 - beta2) * grad * grad;
            double m_hat = m[i] / bc1;
            double v_hat = v[i] / bc2;
            double wd_term = apply_wd ? (weight_decay * p[i]) : 0.0;
            p[i] -= lr * (m_hat / (std::sqrt(v_hat) + eps) + wd_term);
        }
    };

    update_adam(W_e1_, dW_e1_, mW_e1_, vW_e1_, true);
    update_adam(b_e1_, db_e1_, mb_e1_, vb_e1_, false);
    update_adam(W_e2_, dW_e2_, mW_e2_, vW_e2_, true);
    update_adam(b_e2_, db_e2_, mb_e2_, vb_e2_, false);
    update_adam(W_mu_, dW_mu_, mW_mu_, vW_mu_, true);
    update_adam(b_mu_, db_mu_, mb_mu_, vb_mu_, false);
    update_adam(W_logvar_, dW_logvar_, mW_logvar_, vW_logvar_, true);
    update_adam(b_logvar_, db_logvar_, mb_logvar_, vb_logvar_, false);

    update_adam(W_d1_, dW_d1_, mW_d1_, vW_d1_, true);
    update_adam(b_d1_, db_d1_, mb_d1_, vb_d1_, false);
    update_adam(W_d2_, dW_d2_, mW_d2_, vW_d2_, true);
    update_adam(b_d2_, db_d2_, mb_d2_, vb_d2_, false);
    update_adam(W_d3_, dW_d3_, mW_d3_, vW_d3_, true);
    update_adam(b_d3_, db_d3_, mb_d3_, vb_d3_, false);
}

void VariationalAutoencoder::compute_sample_gradients(
    const std::vector<double>& x,
    const std::vector<double>& eps,
    double beta
) {
    zero_gradients();

    // 1. Forward Pass caching intermediate activations
    // Layer e1:
    std::vector<double> a_e1(hidden_dim1_);
    for (size_t i = 0; i < hidden_dim1_; ++i) {
        double sum = b_e1_[i];
        for (size_t j = 0; j < input_dim_; ++j) sum += W_e1_[i * input_dim_ + j] * x[j];
        a_e1[i] = tanh_act(sum);
    }

    // Layer e2:
    std::vector<double> a_e2(hidden_dim2_);
    for (size_t i = 0; i < hidden_dim2_; ++i) {
        double sum = b_e2_[i];
        for (size_t j = 0; j < hidden_dim1_; ++j) sum += W_e2_[i * hidden_dim1_ + j] * a_e1[j];
        a_e2[i] = tanh_act(sum);
    }

    // Latent heads:
    std::vector<double> mu(latent_dim_);
    std::vector<double> logvar(latent_dim_);
    for (size_t i = 0; i < latent_dim_; ++i) {
        double sum_mu = b_mu_[i];
        double sum_logvar = b_logvar_[i];
        for (size_t j = 0; j < hidden_dim2_; ++j) {
            sum_mu += W_mu_[i * hidden_dim2_ + j] * a_e2[j];
            sum_logvar += W_logvar_[i * hidden_dim2_ + j] * a_e2[j];
        }
        mu[i] = sum_mu;
        logvar[i] = std::clamp(sum_logvar, -10.0, 10.0);
    }

    // Reparameterization with provided epsilon
    std::vector<double> z(latent_dim_);
    for (size_t i = 0; i < latent_dim_; ++i) {
        z[i] = mu[i] + std::exp(0.5 * logvar[i]) * eps[i];
    }

    // Decoder Layer d1:
    std::vector<double> a_d1(hidden_dim2_);
    for (size_t i = 0; i < hidden_dim2_; ++i) {
        double sum = b_d1_[i];
        for (size_t j = 0; j < latent_dim_; ++j) sum += W_d1_[i * latent_dim_ + j] * z[j];
        a_d1[i] = tanh_act(sum);
    }

    // Decoder Layer d2:
    std::vector<double> a_d2(hidden_dim1_);
    for (size_t i = 0; i < hidden_dim1_; ++i) {
        double sum = b_d2_[i];
        for (size_t j = 0; j < hidden_dim2_; ++j) sum += W_d2_[i * hidden_dim2_ + j] * a_d1[j];
        a_d2[i] = tanh_act(sum);
    }

    // Decoder Layer d3 (Output):
    std::vector<double> x_recon(input_dim_);
    for (size_t i = 0; i < input_dim_; ++i) {
        double sum = b_d3_[i];
        for (size_t j = 0; j < hidden_dim1_; ++j) sum += W_d3_[i * hidden_dim1_ + j] * a_d2[j];
        x_recon[i] = sigmoid(sum);
    }

    // 2. Analytical Backpropagation
    // dL_recon/d(x_recon) = (2 / D) * (x_recon - x)
    // d(x_recon)/d(z_d3) = x_recon * (1 - x_recon)
    std::vector<double> dz_d3(input_dim_);
    for (size_t i = 0; i < input_dim_; ++i) {
        double dx = (2.0 / static_cast<double>(input_dim_)) * (x_recon[i] - x[i]);
        dz_d3[i] = dx * x_recon[i] * (1.0 - x_recon[i]);
    }

    // Gradients for Decoder Layer 3:
    std::vector<double> da_d2(hidden_dim1_, 0.0);
    for (size_t i = 0; i < input_dim_; ++i) {
        double g = dz_d3[i];
        db_d3_[i] += g;
        for (size_t j = 0; j < hidden_dim1_; ++j) {
            dW_d3_[i * hidden_dim1_ + j] += g * a_d2[j];
            da_d2[j] += W_d3_[i * hidden_dim1_ + j] * g;
        }
    }

    // Decoder Layer 2:
    std::vector<double> dz_d2(hidden_dim1_);
    for (size_t j = 0; j < hidden_dim1_; ++j) {
        dz_d2[j] = da_d2[j] * (1.0 - a_d2[j] * a_d2[j]);
    }

    std::vector<double> da_d1(hidden_dim2_, 0.0);
    for (size_t j = 0; j < hidden_dim1_; ++j) {
        double g = dz_d2[j];
        db_d2_[j] += g;
        for (size_t k = 0; k < hidden_dim2_; ++k) {
            dW_d2_[j * hidden_dim2_ + k] += g * a_d1[k];
            da_d1[k] += W_d2_[j * hidden_dim2_ + k] * g;
        }
    }

    // Decoder Layer 1:
    std::vector<double> dz_d1(hidden_dim2_);
    for (size_t k = 0; k < hidden_dim2_; ++k) {
        dz_d1[k] = da_d1[k] * (1.0 - a_d1[k] * a_d1[k]);
    }

    std::vector<double> dz(latent_dim_, 0.0);
    for (size_t k = 0; k < hidden_dim2_; ++k) {
        double g = dz_d1[k];
        db_d1_[k] += g;
        for (size_t l = 0; l < latent_dim_; ++l) {
            dW_d1_[k * latent_dim_ + l] += g * z[l];
            dz[l] += W_d1_[k * latent_dim_ + l] * g;
        }
    }

    // Reparameterization and KL divergence gradients
    // KL = -0.5 * sum (1 + logvar - mu^2 - exp(logvar))
    // dKL/dmu = mu
    // dKL/dlogvar = 0.5 * (exp(logvar) - 1)
    std::vector<double> dmu(latent_dim_);
    std::vector<double> dlogvar(latent_dim_);
    for (size_t l = 0; l < latent_dim_; ++l) {
        dmu[l] = dz[l] + beta * mu[l];
        double exp_lv = std::exp(logvar[l]);
        dlogvar[l] = dz[l] * (0.5 * exp_lv * eps[l]) + beta * 0.5 * (exp_lv - 1.0);
    }

    // Gradients for Latent Heads:
    std::vector<double> da_e2(hidden_dim2_, 0.0);
    for (size_t l = 0; l < latent_dim_; ++l) {
        double g_mu = dmu[l];
        double g_lv = dlogvar[l];

        db_mu_[l] += g_mu;
        db_logvar_[l] += g_lv;

        for (size_t m = 0; m < hidden_dim2_; ++m) {
            dW_mu_[l * hidden_dim2_ + m] += g_mu * a_e2[m];
            dW_logvar_[l * hidden_dim2_ + m] += g_lv * a_e2[m];
            da_e2[m] += W_mu_[l * hidden_dim2_ + m] * g_mu + W_logvar_[l * hidden_dim2_ + m] * g_lv;
        }
    }

    // Encoder Layer 2:
    std::vector<double> dz_e2(hidden_dim2_);
    for (size_t m = 0; m < hidden_dim2_; ++m) {
        dz_e2[m] = da_e2[m] * (1.0 - a_e2[m] * a_e2[m]);
    }

    std::vector<double> da_e1(hidden_dim1_, 0.0);
    for (size_t m = 0; m < hidden_dim2_; ++m) {
        double g = dz_e2[m];
        db_e2_[m] += g;
        for (size_t p = 0; p < hidden_dim1_; ++p) {
            dW_e2_[m * hidden_dim1_ + p] += g * a_e1[p];
            da_e1[p] += W_e2_[m * hidden_dim1_ + p] * g;
        }
    }

    // Encoder Layer 1:
    std::vector<double> dz_e1(hidden_dim1_);
    for (size_t p = 0; p < hidden_dim1_; ++p) {
        dz_e1[p] = da_e1[p] * (1.0 - a_e1[p] * a_e1[p]);
    }

    for (size_t p = 0; p < hidden_dim1_; ++p) {
        double g = dz_e1[p];
        db_e1_[p] += g;
        for (size_t q = 0; q < input_dim_; ++q) {
            dW_e1_[p * input_dim_ + q] += g * x[q];
        }
    }
}

double VariationalAutoencoder::train_epoch(
    const std::vector<VAEPatchSample>& dataset,
    double lr,
    double beta,
    size_t batch_size
) {
    if (dataset.empty()) return 0.0;

    size_t num_samples = dataset.size();
    double total_epoch_loss = 0.0;
    size_t accumulated = 0;

    zero_gradients();

    // Standard normal distribution for reparameterization epsilon
    std::normal_distribution<double> std_norm(0.0, 1.0);
    std::vector<double> eps(latent_dim_);

    for (size_t idx = 0; idx < num_samples; ++idx) {
        const auto& sample = dataset[idx];
        for (size_t l = 0; l < latent_dim_; ++l) {
            eps[l] = std_norm(rng_);
        }

        // Accumulate sample gradients
        // Temporarily store into accumulator arrays
        // 1. Forward Pass
        std::vector<double> a_e1(hidden_dim1_);
        for (size_t i = 0; i < hidden_dim1_; ++i) {
            double sum = b_e1_[i];
            for (size_t j = 0; j < input_dim_; ++j) sum += W_e1_[i * input_dim_ + j] * sample.pixels[j];
            a_e1[i] = tanh_act(sum);
        }

        std::vector<double> a_e2(hidden_dim2_);
        for (size_t i = 0; i < hidden_dim2_; ++i) {
            double sum = b_e2_[i];
            for (size_t j = 0; j < hidden_dim1_; ++j) sum += W_e2_[i * hidden_dim1_ + j] * a_e1[j];
            a_e2[i] = tanh_act(sum);
        }

        std::vector<double> mu(latent_dim_);
        std::vector<double> logvar(latent_dim_);
        for (size_t i = 0; i < latent_dim_; ++i) {
            double sum_mu = b_mu_[i];
            double sum_logvar = b_logvar_[i];
            for (size_t j = 0; j < hidden_dim2_; ++j) {
                sum_mu += W_mu_[i * hidden_dim2_ + j] * a_e2[j];
                sum_logvar += W_logvar_[i * hidden_dim2_ + j] * a_e2[j];
            }
            mu[i] = sum_mu;
            logvar[i] = std::clamp(sum_logvar, -10.0, 10.0);
        }

        std::vector<double> z(latent_dim_);
        for (size_t i = 0; i < latent_dim_; ++i) {
            z[i] = mu[i] + std::exp(0.5 * logvar[i]) * eps[i];
        }

        std::vector<double> a_d1(hidden_dim2_);
        for (size_t i = 0; i < hidden_dim2_; ++i) {
            double sum = b_d1_[i];
            for (size_t j = 0; j < latent_dim_; ++j) sum += W_d1_[i * latent_dim_ + j] * z[j];
            a_d1[i] = tanh_act(sum);
        }

        std::vector<double> a_d2(hidden_dim1_);
        for (size_t i = 0; i < hidden_dim1_; ++i) {
            double sum = b_d2_[i];
            for (size_t j = 0; j < hidden_dim2_; ++j) sum += W_d2_[i * hidden_dim2_ + j] * a_d1[j];
            a_d2[i] = tanh_act(sum);
        }

        std::vector<double> x_recon(input_dim_);
        double sample_mse = 0.0;
        for (size_t i = 0; i < input_dim_; ++i) {
            double sum = b_d3_[i];
            for (size_t j = 0; j < hidden_dim1_; ++j) sum += W_d3_[i * hidden_dim1_ + j] * a_d2[j];
            double r = sigmoid(sum);
            x_recon[i] = r;
            double diff = r - sample.pixels[i];
            sample_mse += diff * diff;
        }
        sample_mse /= static_cast<double>(input_dim_);

        double sample_kl = 0.0;
        for (size_t l = 0; l < latent_dim_; ++l) {
            sample_kl += -0.5 * (1.0 + logvar[l] - mu[l] * mu[l] - std::exp(logvar[l]));
        }

        total_epoch_loss += (sample_mse + beta * sample_kl);

        // Backward pass for this sample
        std::vector<double> dz_d3(input_dim_);
        for (size_t i = 0; i < input_dim_; ++i) {
            double dx = (2.0 / static_cast<double>(input_dim_)) * (x_recon[i] - sample.pixels[i]);
            dz_d3[i] = dx * x_recon[i] * (1.0 - x_recon[i]);
        }

        std::vector<double> da_d2(hidden_dim1_, 0.0);
        for (size_t i = 0; i < input_dim_; ++i) {
            double g = dz_d3[i];
            db_d3_[i] += g;
            for (size_t j = 0; j < hidden_dim1_; ++j) {
                dW_d3_[i * hidden_dim1_ + j] += g * a_d2[j];
                da_d2[j] += W_d3_[i * hidden_dim1_ + j] * g;
            }
        }

        std::vector<double> dz_d2(hidden_dim1_);
        for (size_t j = 0; j < hidden_dim1_; ++j) {
            dz_d2[j] = da_d2[j] * (1.0 - a_d2[j] * a_d2[j]);
        }

        std::vector<double> da_d1(hidden_dim2_, 0.0);
        for (size_t j = 0; j < hidden_dim1_; ++j) {
            double g = dz_d2[j];
            db_d2_[j] += g;
            for (size_t k = 0; k < hidden_dim2_; ++k) {
                dW_d2_[j * hidden_dim2_ + k] += g * a_d1[k];
                da_d1[k] += W_d2_[j * hidden_dim2_ + k] * g;
            }
        }

        std::vector<double> dz_d1(hidden_dim2_);
        for (size_t k = 0; k < hidden_dim2_; ++k) {
            dz_d1[k] = da_d1[k] * (1.0 - a_d1[k] * a_d1[k]);
        }

        std::vector<double> dz(latent_dim_, 0.0);
        for (size_t k = 0; k < hidden_dim2_; ++k) {
            double g = dz_d1[k];
            db_d1_[k] += g;
            for (size_t l = 0; l < latent_dim_; ++l) {
                dW_d1_[k * latent_dim_ + l] += g * z[l];
                dz[l] += W_d1_[k * latent_dim_ + l] * g;
            }
        }

        std::vector<double> dmu(latent_dim_);
        std::vector<double> dlogvar(latent_dim_);
        for (size_t l = 0; l < latent_dim_; ++l) {
            dmu[l] = dz[l] + beta * mu[l];
            double exp_lv = std::exp(logvar[l]);
            dlogvar[l] = dz[l] * (0.5 * exp_lv * eps[l]) + beta * 0.5 * (exp_lv - 1.0);
        }

        std::vector<double> da_e2(hidden_dim2_, 0.0);
        for (size_t l = 0; l < latent_dim_; ++l) {
            double g_mu = dmu[l];
            double g_lv = dlogvar[l];
            db_mu_[l] += g_mu;
            db_logvar_[l] += g_lv;
            for (size_t m = 0; m < hidden_dim2_; ++m) {
                dW_mu_[l * hidden_dim2_ + m] += g_mu * a_e2[m];
                dW_logvar_[l * hidden_dim2_ + m] += g_lv * a_e2[m];
                da_e2[m] += W_mu_[l * hidden_dim2_ + m] * g_mu + W_logvar_[l * hidden_dim2_ + m] * g_lv;
            }
        }

        std::vector<double> dz_e2(hidden_dim2_);
        for (size_t m = 0; m < hidden_dim2_; ++m) {
            dz_e2[m] = da_e2[m] * (1.0 - a_e2[m] * a_e2[m]);
        }

        std::vector<double> da_e1(hidden_dim1_, 0.0);
        for (size_t m = 0; m < hidden_dim2_; ++m) {
            double g = dz_e2[m];
            db_e2_[m] += g;
            for (size_t p = 0; p < hidden_dim1_; ++p) {
                dW_e2_[m * hidden_dim1_ + p] += g * a_e1[p];
                da_e1[p] += W_e2_[m * hidden_dim1_ + p] * g;
            }
        }

        std::vector<double> dz_e1(hidden_dim1_);
        for (size_t p = 0; p < hidden_dim1_; ++p) {
            dz_e1[p] = da_e1[p] * (1.0 - a_e1[p] * a_e1[p]);
        }

        for (size_t p = 0; p < hidden_dim1_; ++p) {
            double g = dz_e1[p];
            db_e1_[p] += g;
            for (size_t q = 0; q < input_dim_; ++q) {
                dW_e1_[p * input_dim_ + q] += g * sample.pixels[q];
            }
        }

        accumulated++;

        if (accumulated >= batch_size || idx == num_samples - 1) {
            double batch_scale = 1.0 / static_cast<double>(accumulated);
            for (double& g : dW_e1_) g *= batch_scale; for (double& g : db_e1_) g *= batch_scale;
            for (double& g : dW_e2_) g *= batch_scale; for (double& g : db_e2_) g *= batch_scale;
            for (double& g : dW_mu_) g *= batch_scale; for (double& g : db_mu_) g *= batch_scale;
            for (double& g : dW_logvar_) g *= batch_scale; for (double& g : db_logvar_) g *= batch_scale;
            for (double& g : dW_d1_) g *= batch_scale; for (double& g : db_d1_) g *= batch_scale;
            for (double& g : dW_d2_) g *= batch_scale; for (double& g : db_d2_) g *= batch_scale;
            for (double& g : dW_d3_) g *= batch_scale; for (double& g : db_d3_) g *= batch_scale;

            apply_adam_step(lr, 5.0, 0.00001);
            zero_gradients();
            accumulated = 0;
        }
    }

    return total_epoch_loss / static_cast<double>(num_samples);
}

VAEEvalMetrics VariationalAutoencoder::evaluate(
    const std::vector<VAEPatchSample>& dataset,
    double beta
) const {
    VAEEvalMetrics metrics;
    if (dataset.empty()) return metrics;

    double total_mse = 0.0;
    double total_kl = 0.0;
    double sum_mu1 = 0.0, sum_mu2 = 0.0;
    double sum_sig1 = 0.0, sum_sig2 = 0.0;

    for (const auto& sample : dataset) {
        // Deterministic forward for evaluation
        std::vector<double> mu = encode_mean(sample.pixels);
        std::vector<double> recon = decode(mu);

        double sample_mse = 0.0;
        for (size_t i = 0; i < input_dim_; ++i) {
            double diff = recon[i] - sample.pixels[i];
            sample_mse += diff * diff;
        }
        total_mse += (sample_mse / static_cast<double>(input_dim_));

        // Evaluate logvar
        // Re-run layer 1 and 2 to get logvar
        std::vector<double> a_e1(hidden_dim1_);
        for (size_t i = 0; i < hidden_dim1_; ++i) {
            double sum = b_e1_[i];
            for (size_t j = 0; j < input_dim_; ++j) sum += W_e1_[i * input_dim_ + j] * sample.pixels[j];
            a_e1[i] = tanh_act(sum);
        }
        std::vector<double> a_e2(hidden_dim2_);
        for (size_t i = 0; i < hidden_dim2_; ++i) {
            double sum = b_e2_[i];
            for (size_t j = 0; j < hidden_dim1_; ++j) sum += W_e2_[i * hidden_dim1_ + j] * a_e1[j];
            a_e2[i] = tanh_act(sum);
        }
        std::vector<double> logvar(latent_dim_);
        for (size_t i = 0; i < latent_dim_; ++i) {
            double sum_logvar = b_logvar_[i];
            for (size_t j = 0; j < hidden_dim2_; ++j) sum_logvar += W_logvar_[i * hidden_dim2_ + j] * a_e2[j];
            logvar[i] = std::clamp(sum_logvar, -10.0, 10.0);
        }

        double sample_kl = 0.0;
        for (size_t l = 0; l < latent_dim_; ++l) {
            sample_kl += -0.5 * (1.0 + logvar[l] - mu[l] * mu[l] - std::exp(logvar[l]));
        }
        total_kl += sample_kl;

        sum_mu1 += mu[0];
        sum_mu2 += mu[1];
        sum_sig1 += std::exp(0.5 * logvar[0]);
        sum_sig2 += std::exp(0.5 * logvar[1]);
    }

    double n = static_cast<double>(dataset.size());
    metrics.reconstruction_loss = total_mse / n;
    metrics.kl_divergence = total_kl / n;
    metrics.total_loss = metrics.reconstruction_loss + beta * metrics.kl_divergence;
    metrics.latent_mu1_mean = sum_mu1 / n;
    metrics.latent_mu2_mean = sum_mu2 / n;
    metrics.latent_sigma1_mean = sum_sig1 / n;
    metrics.latent_sigma2_mean = sum_sig2 / n;

    return metrics;
}

std::vector<LatentPoint> VariationalAutoencoder::project_dataset(
    const std::vector<VAEPatchSample>& dataset
) const {
    std::vector<LatentPoint> points;
    points.reserve(dataset.size());

    for (const auto& sample : dataset) {
        LatentPoint pt;
        pt.sample_id = sample.sample_id;
        pt.class_id = sample.class_id;
        pt.class_name = sample.class_name;

        // Run forward
        std::vector<double> a_e1(hidden_dim1_);
        for (size_t i = 0; i < hidden_dim1_; ++i) {
            double sum = b_e1_[i];
            for (size_t j = 0; j < input_dim_; ++j) sum += W_e1_[i * input_dim_ + j] * sample.pixels[j];
            a_e1[i] = tanh_act(sum);
        }
        std::vector<double> a_e2(hidden_dim2_);
        for (size_t i = 0; i < hidden_dim2_; ++i) {
            double sum = b_e2_[i];
            for (size_t j = 0; j < hidden_dim1_; ++j) sum += W_e2_[i * hidden_dim1_ + j] * a_e1[j];
            a_e2[i] = tanh_act(sum);
        }

        double sum_mu1 = b_mu_[0], sum_mu2 = b_mu_[1];
        double sum_lv1 = b_logvar_[0], sum_lv2 = b_logvar_[1];
        for (size_t j = 0; j < hidden_dim2_; ++j) {
            sum_mu1 += W_mu_[0 * hidden_dim2_ + j] * a_e2[j];
            sum_mu2 += W_mu_[1 * hidden_dim2_ + j] * a_e2[j];
            sum_lv1 += W_logvar_[0 * hidden_dim2_ + j] * a_e2[j];
            sum_lv2 += W_logvar_[1 * hidden_dim2_ + j] * a_e2[j];
        }

        pt.z1 = sum_mu1;
        pt.z2 = sum_mu2;
        pt.logvar1 = std::clamp(sum_lv1, -10.0, 10.0);
        pt.logvar2 = std::clamp(sum_lv2, -10.0, 10.0);
        points.push_back(pt);
    }

    return points;
}

std::string VariationalAutoencoder::compute_model_checksum() const {
    uint64_t hash = 14695981039346656037ULL;
    auto hash_vec = [&hash](const std::vector<double>& vec) {
        for (double v : vec) {
            const uint8_t* byte_ptr = reinterpret_cast<const uint8_t*>(&v);
            for (size_t b = 0; b < sizeof(double); ++b) {
                hash ^= byte_ptr[b];
                hash *= 1099511628211ULL;
            }
        }
    };

    hash_vec(W_e1_); hash_vec(b_e1_);
    hash_vec(W_e2_); hash_vec(b_e2_);
    hash_vec(W_mu_); hash_vec(b_mu_);
    hash_vec(W_logvar_); hash_vec(b_logvar_);
    hash_vec(W_d1_); hash_vec(b_d1_);
    hash_vec(W_d2_); hash_vec(b_d2_);
    hash_vec(W_d3_); hash_vec(b_d3_);

    std::stringstream ss;
    ss << std::hex << std::setfill('0') << std::setw(16) << hash;
    return ss.str();
}

bool VariationalAutoencoder::save_checkpoint(const std::string& filepath) const {
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return false;

    ofs << "{\n"
        << "  \"experiment_id\": \"P23-VAE-01\",\n"
        << "  \"architecture\": \"1024-128-32-2-32-128-1024\",\n"
        << "  \"checksum\": \"" << compute_model_checksum() << "\",\n";

    auto write_vec = [&ofs](const std::string& name, const std::vector<double>& v, bool last = false) {
        ofs << "  \"" << name << "\": [";
        for (size_t i = 0; i < v.size(); ++i) {
            ofs << std::setprecision(8) << v[i] << (i + 1 < v.size() ? "," : "");
        }
        ofs << "]" << (last ? "\n" : ",\n");
    };

    write_vec("W_e1", W_e1_); write_vec("b_e1", b_e1_);
    write_vec("W_e2", W_e2_); write_vec("b_e2", b_e2_);
    write_vec("W_mu", W_mu_); write_vec("b_mu", b_mu_);
    write_vec("W_logvar", W_logvar_); write_vec("b_logvar", b_logvar_);
    write_vec("W_d1", W_d1_); write_vec("b_d1", b_d1_);
    write_vec("W_d2", W_d2_); write_vec("b_d2", b_d2_);
    write_vec("W_d3", W_d3_); write_vec("b_d3", b_d3_, true);

    ofs << "}\n";
    return true;
}

bool VariationalAutoencoder::load_checkpoint(const std::string& filepath) {
    std::ifstream ifs(filepath);
    if (!ifs.is_open()) return false;

    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    auto read_vec = [&content](const std::string& key, std::vector<double>& target) {
        size_t pos = content.find("\"" + key + "\":");
        if (pos == std::string::npos) return false;
        size_t open_bracket = content.find("[", pos);
        size_t close_bracket = content.find("]", open_bracket);
        if (open_bracket == std::string::npos || close_bracket == std::string::npos) return false;

        std::string arr_str = content.substr(open_bracket + 1, close_bracket - open_bracket - 1);
        std::stringstream ss(arr_str);
        std::string item;
        size_t idx = 0;
        while (std::getline(ss, item, ',') && idx < target.size()) {
            target[idx++] = std::stod(item);
        }
        return (idx == target.size());
    };

    bool ok = true;
    ok &= read_vec("W_e1", W_e1_); ok &= read_vec("b_e1", b_e1_);
    ok &= read_vec("W_e2", W_e2_); ok &= read_vec("b_e2", b_e2_);
    ok &= read_vec("W_mu", W_mu_); ok &= read_vec("b_mu", b_mu_);
    ok &= read_vec("W_logvar", W_logvar_); ok &= read_vec("b_logvar", b_logvar_);
    ok &= read_vec("W_d1", W_d1_); ok &= read_vec("b_d1", b_d1_);
    ok &= read_vec("W_d2", W_d2_); ok &= read_vec("b_d2", b_d2_);
    ok &= read_vec("W_d3", W_d3_); ok &= read_vec("b_d3", b_d3_);
    return ok;
}

std::vector<VAEPatchSample> VariationalAutoencoder::load_binary_dataset(
    const std::string& bin_path,
    const std::string& split_name
) {
    std::ifstream ifs(bin_path, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Cannot open VAE binary dataset: " + bin_path);
    }

    char magic[4];
    ifs.read(magic, 4);
    if (magic[0] != 'P' || magic[1] != '2' || magic[2] != '3' || magic[3] != 'V') {
        throw std::runtime_error("Invalid VAE binary magic: " + bin_path);
    }

    uint32_t num_samples = 0;
    uint32_t num_pixels = 0;
    ifs.read(reinterpret_cast<char*>(&num_samples), sizeof(uint32_t));
    ifs.read(reinterpret_cast<char*>(&num_pixels), sizeof(uint32_t));

    if (num_pixels != 1024) {
        throw std::runtime_error("Unsupported patch dimension in VAE dataset (expected 1024): " + std::to_string(num_pixels));
    }

    std::vector<VAEPatchSample> samples(num_samples);
    std::vector<float> float_buf(num_pixels);

    static const char* class_names[] = {"D00", "D10", "D20", "D40"};

    for (uint32_t i = 0; i < num_samples; ++i) {
        uint32_t class_id = 0;
        ifs.read(reinterpret_cast<char*>(&class_id), sizeof(uint32_t));
        ifs.read(reinterpret_cast<char*>(float_buf.data()), sizeof(float) * num_pixels);

        auto& sample = samples[i];
        sample.sample_id = split_name + "_" + std::to_string(i);
        sample.class_id = class_id;
        sample.class_name = (class_id < 4) ? class_names[class_id] : "UNKNOWN";
        sample.pixels.resize(num_pixels);
        for (size_t p = 0; p < num_pixels; ++p) {
            sample.pixels[p] = static_cast<double>(float_buf[p]);
        }
    }

    return samples;
}

} // namespace roadguard::generative
