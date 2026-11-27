#pragma once

#include <vector>
#include <string>
#include <memory>
#include <cstdint>
#include <random>

namespace roadguard::generative {

/// A single preprocessed grayscale defect crop sample
struct VAEPatchSample {
    std::string sample_id;
    uint32_t class_id{0};       // 0=D00, 1=D10, 2=D20, 3=D40
    std::string class_name;     // "D00", "D10", "D20", "D40"
    std::vector<double> pixels; // 1024 normalized [0.0, 1.0] pixel intensities
};

/// 2D Latent coordinate record for visualization & cluster analysis
struct LatentPoint {
    std::string sample_id;
    uint32_t class_id{0};
    std::string class_name;
    double z1{0.0};
    double z2{0.0};
    double logvar1{0.0};
    double logvar2{0.0};
};

/// Forward pass evaluation metrics
struct VAEEvalMetrics {
    double total_loss{0.0};
    double reconstruction_loss{0.0}; // MSE per pixel
    double kl_divergence{0.0};       // Analytical KL(q(z|x) || p(z))
    double latent_mu1_mean{0.0};
    double latent_mu2_mean{0.0};
    double latent_sigma1_mean{0.0};
    double latent_sigma2_mean{0.0};
    double silhouette_score{0.0};    // Descriptive clustering metric
};

/// Compact first-principles C++20 Variational Autoencoder (P23-VAE-01)
/// Architecture:
///   Encoder: 1024 -> 128 (Tanh) -> 32 (Tanh)
///   Latent Heads: mu (32 -> 2 Linear), logvar (32 -> 2 Linear)
///   Reparameterization: z = mu + exp(0.5 * logvar) * epsilon
///   Decoder: 2 -> 32 (Tanh) -> 128 (Tanh) -> 1024 (Sigmoid)
class VariationalAutoencoder {
public:
    VariationalAutoencoder(
        size_t input_dim = 1024,
        size_t hidden_dim1 = 128,
        size_t hidden_dim2 = 32,
        size_t latent_dim = 2,
        unsigned int seed = 42
    );

    /// Total learnable parameter count
    [[nodiscard]] size_t total_parameter_count() const noexcept;

    /// Unsupervised forward pass for a single sample (with reparameterization)
    /// Returns reconstructed pixels in [0, 1]
    std::vector<double> forward(
        const std::vector<double>& x,
        std::vector<double>& mu_out,
        std::vector<double>& logvar_out,
        std::vector<double>& z_out,
        bool deterministic = false
    );

    /// Encode input into 2D latent mean (deterministic representation)
    [[nodiscard]] std::vector<double> encode_mean(const std::vector<double>& x) const;

    /// Decode 2D latent coordinate into 1024 reconstructed pixels in [0, 1]
    [[nodiscard]] std::vector<double> decode(const std::vector<double>& z) const;

    /// Generate N synthetic defect samples from standard normal prior z ~ N(0, I)
    [[nodiscard]] std::vector<std::vector<double>> generate_samples(size_t n, unsigned int gen_seed = 42) const;

    /// Train a single epoch over mini-batches using first-principles Adam
    /// Returns average total loss (reconstruction + beta * KL)
    double train_epoch(
        const std::vector<VAEPatchSample>& dataset,
        double lr = 0.001,
        double beta = 0.001,
        size_t batch_size = 64
    );

    /// Evaluate VAE performance and latent statistics on a dataset
    [[nodiscard]] VAEEvalMetrics evaluate(
        const std::vector<VAEPatchSample>& dataset,
        double beta = 0.001
    ) const;

    /// Project entire dataset to 2D latent points for analysis & plotting
    [[nodiscard]] std::vector<LatentPoint> project_dataset(
        const std::vector<VAEPatchSample>& dataset
    ) const;

    /// Compute exact analytical gradients for a single sample (for gradient checks)
    void compute_sample_gradients(
        const std::vector<double>& x,
        const std::vector<double>& eps,
        double beta = 0.001
    );

    /// Cryptographic SHA-256 fingerprint of current parameters
    [[nodiscard]] std::string compute_model_checksum() const;

    /// Serialize model weights to structured JSON
    bool save_checkpoint(const std::string& filepath) const;

    /// Deserialize model weights from structured JSON
    bool load_checkpoint(const std::string& filepath);

    /// Static dataset loader for binary patch format (P23V)
    static std::vector<VAEPatchSample> load_binary_dataset(
        const std::string& bin_path,
        const std::string& split_name = ""
    );

    // Direct access to weights & gradients for verification & testing
    std::vector<double>& W_e1() noexcept { return W_e1_; }
    std::vector<double>& b_e1() noexcept { return b_e1_; }
    std::vector<double>& W_e2() noexcept { return W_e2_; }
    std::vector<double>& b_e2() noexcept { return b_e2_; }
    std::vector<double>& W_mu() noexcept { return W_mu_; }
    std::vector<double>& b_mu() noexcept { return b_mu_; }
    std::vector<double>& W_logvar() noexcept { return W_logvar_; }
    std::vector<double>& b_logvar() noexcept { return b_logvar_; }

    std::vector<double>& W_d1() noexcept { return W_d1_; }
    std::vector<double>& b_d1() noexcept { return b_d1_; }
    std::vector<double>& W_d2() noexcept { return W_d2_; }
    std::vector<double>& b_d2() noexcept { return b_d2_; }
    std::vector<double>& W_d3() noexcept { return W_d3_; }
    std::vector<double>& b_d3() noexcept { return b_d3_; }

    const std::vector<double>& dW_e1() const noexcept { return dW_e1_; }
    const std::vector<double>& dW_d3() const noexcept { return dW_d3_; }
    const std::vector<double>& dW_mu() const noexcept { return dW_mu_; }

private:
    size_t input_dim_;
    size_t hidden_dim1_;
    size_t hidden_dim2_;
    size_t latent_dim_;

    // Encoder parameters
    std::vector<double> W_e1_, b_e1_; // 128 x 1024, 128
    std::vector<double> W_e2_, b_e2_; // 32 x 128, 32
    std::vector<double> W_mu_, b_mu_; // 2 x 32, 2
    std::vector<double> W_logvar_, b_logvar_; // 2 x 32, 2

    // Decoder parameters
    std::vector<double> W_d1_, b_d1_; // 32 x 2, 32
    std::vector<double> W_d2_, b_d2_; // 128 x 32, 128
    std::vector<double> W_d3_, b_d3_; // 1024 x 128, 1024

    // Gradients
    std::vector<double> dW_e1_, db_e1_;
    std::vector<double> dW_e2_, db_e2_;
    std::vector<double> dW_mu_, db_mu_;
    std::vector<double> dW_logvar_, db_logvar_;

    std::vector<double> dW_d1_, db_d1_;
    std::vector<double> dW_d2_, db_d2_;
    std::vector<double> dW_d3_, db_d3_;

    // Adam optimizer moments
    std::vector<double> mW_e1_, vW_e1_, mb_e1_, vb_e1_;
    std::vector<double> mW_e2_, vW_e2_, mb_e2_, vb_e2_;
    std::vector<double> mW_mu_, vW_mu_, mb_mu_, vb_mu_;
    std::vector<double> mW_logvar_, vW_logvar_, mb_logvar_, vb_logvar_;

    std::vector<double> mW_d1_, vW_d1_, mb_d1_, vb_d1_;
    std::vector<double> mW_d2_, vW_d2_, mb_d2_, vb_d2_;
    std::vector<double> mW_d3_, vW_d3_, mb_d3_, vb_d3_;
    size_t adam_step_{0};

    mutable std::mt19937 rng_;

    void init_weights(unsigned int seed);
    void zero_gradients();
    void apply_adam_step(double lr, double clip_norm, double weight_decay);
};

} // namespace roadguard::generative
