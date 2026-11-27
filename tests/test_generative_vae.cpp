#include "roadguard/generative/vae.hpp"
#include "roadguard/generative/latent_visualizer.hpp"

#include <iostream>
#include <vector>
#include <cmath>
#include <string>
#include <cassert>
#include <filesystem>

using namespace roadguard::generative;

static size_t g_passed = 0;
static size_t g_total = 0;

#define VAE_ASSERT(cond, msg) \
    do { \
        g_total++; \
        if (!(cond)) { \
            std::cerr << "FAIL: " << msg << " at line " << __LINE__ << std::endl; \
            return false; \
        } else { \
            g_passed++; \
        } \
    } while (0)

bool test_vae_architecture_and_parameters() {
    VariationalAutoencoder vae(1024, 128, 32, 2, 42);

    // 1. Encoder dimensions
    VAE_ASSERT(vae.W_e1().size() == 128 * 1024, "Encoder W_e1 dimension 128x1024");
    VAE_ASSERT(vae.b_e1().size() == 128, "Encoder b_e1 dimension 128");
    VAE_ASSERT(vae.W_e2().size() == 32 * 128, "Encoder W_e2 dimension 32x128");
    VAE_ASSERT(vae.b_e2().size() == 32, "Encoder b_e2 dimension 32");

    // 2. Latent head dimensions
    VAE_ASSERT(vae.W_mu().size() == 2 * 32, "Head W_mu dimension 2x32");
    VAE_ASSERT(vae.b_mu().size() == 2, "Head b_mu dimension 2");
    VAE_ASSERT(vae.W_logvar().size() == 2 * 32, "Head W_logvar dimension 2x32");
    VAE_ASSERT(vae.b_logvar().size() == 2, "Head b_logvar dimension 2");

    // 3. Decoder dimensions
    VAE_ASSERT(vae.W_d1().size() == 32 * 2, "Decoder W_d1 dimension 32x2");
    VAE_ASSERT(vae.b_d1().size() == 32, "Decoder b_d1 dimension 32");
    VAE_ASSERT(vae.W_d2().size() == 128 * 32, "Decoder W_d2 dimension 128x32");
    VAE_ASSERT(vae.b_d2().size() == 128, "Decoder b_d2 dimension 128");
    VAE_ASSERT(vae.W_d3().size() == 1024 * 128, "Decoder W_d3 dimension 1024x128");
    VAE_ASSERT(vae.b_d3().size() == 1024, "Decoder b_d3 dimension 1024");

    // 4. Exact total parameter count:
    // (131072 + 128) + (4096 + 32) + (64 + 2) + (64 + 2) + (64 + 32) + (4096 + 128) + (131072 + 1024)
    // = 131200 + 4128 + 66 + 66 + 96 + 4224 + 132096 = 271,876
    size_t expected_params = 271876;
    VAE_ASSERT(vae.total_parameter_count() == expected_params, "Exact parameter count equals 271,876");

    return true;
}

bool test_vae_forward_range_and_finiteness() {
    VariationalAutoencoder vae(1024, 128, 32, 2, 42);

    std::vector<double> dummy_x(1024, 0.5);
    std::vector<double> mu, logvar, z;

    auto x_recon = vae.forward(dummy_x, mu, logvar, z, false);

    VAE_ASSERT(x_recon.size() == 1024, "Reconstructed output size 1024");
    VAE_ASSERT(mu.size() == 2, "Latent mu size 2");
    VAE_ASSERT(logvar.size() == 2, "Latent logvar size 2");
    VAE_ASSERT(z.size() == 2, "Reparameterized z size 2");

    for (size_t i = 0; i < x_recon.size(); ++i) {
        VAE_ASSERT(std::isfinite(x_recon[i]), "Reconstructed pixels are finite");
        VAE_ASSERT(x_recon[i] >= 0.0 && x_recon[i] <= 1.0, "Reconstructed pixels strictly in [0.0, 1.0]");
    }

    for (size_t l = 0; l < 2; ++l) {
        VAE_ASSERT(std::isfinite(mu[l]), "Latent mu is finite");
        VAE_ASSERT(std::isfinite(logvar[l]), "Latent logvar is finite");
        VAE_ASSERT(std::isfinite(z[l]), "Latent z is finite");
    }

    return true;
}

bool test_vae_analytical_gradients_vs_finite_difference() {
    VariationalAutoencoder vae(1024, 128, 32, 2, 42);

    // Fixed test input and fixed epsilon
    std::vector<double> x(1024, 0.45);
    for (size_t i = 0; i < 1024; i += 7) x[i] = 0.85;

    std::vector<double> eps = {0.35, -0.65};
    double beta = 0.005;

    // 1. Analytical gradients
    vae.compute_sample_gradients(x, eps, beta);

    double d_ana_Wd3 = vae.dW_d3()[0];
    double d_ana_We1 = vae.dW_e1()[0];
    double d_ana_Wmu = vae.dW_mu()[0];

    // Numerical loss function:
    // Forward pass with fixed eps:
    auto compute_loss = [eps, beta](VariationalAutoencoder& m, const std::vector<double>& input) {
        // Encode e1
        std::vector<double> a_e1(128);
        for (size_t i = 0; i < 128; ++i) {
            double s = m.b_e1()[i];
            for (size_t j = 0; j < 1024; ++j) s += m.W_e1()[i * 1024 + j] * input[j];
            a_e1[i] = std::tanh(s);
        }
        // Encode e2
        std::vector<double> a_e2(32);
        for (size_t i = 0; i < 32; ++i) {
            double s = m.b_e2()[i];
            for (size_t j = 0; j < 128; ++j) s += m.W_e2()[i * 128 + j] * a_e1[j];
            a_e2[i] = std::tanh(s);
        }
        // Heads
        std::vector<double> mu(2), logvar(2);
        for (size_t i = 0; i < 2; ++i) {
            double s_mu = m.b_mu()[i];
            double s_lv = m.b_logvar()[i];
            for (size_t j = 0; j < 32; ++j) {
                s_mu += m.W_mu()[i * 32 + j] * a_e2[j];
                s_lv += m.W_logvar()[i * 32 + j] * a_e2[j];
            }
            mu[i] = s_mu;
            logvar[i] = std::clamp(s_lv, -10.0, 10.0);
        }
        // Reparameterize
        std::vector<double> z(2);
        for (size_t i = 0; i < 2; ++i) {
            z[i] = mu[i] + std::exp(0.5 * logvar[i]) * eps[i];
        }
        // Decode
        std::vector<double> a_d1(32);
        for (size_t i = 0; i < 32; ++i) {
            double s = m.b_d1()[i];
            for (size_t j = 0; j < 2; ++j) s += m.W_d1()[i * 2 + j] * z[j];
            a_d1[i] = std::tanh(s);
        }
        std::vector<double> a_d2(128);
        for (size_t i = 0; i < 128; ++i) {
            double s = m.b_d2()[i];
            for (size_t j = 0; j < 32; ++j) s += m.W_d2()[i * 32 + j] * a_d1[j];
            a_d2[i] = std::tanh(s);
        }
        double mse = 0.0;
        for (size_t i = 0; i < 1024; ++i) {
            double s = m.b_d3()[i];
            for (size_t j = 0; j < 128; ++j) s += m.W_d3()[i * 128 + j] * a_d2[j];
            double r = 1.0 / (1.0 + std::exp(-s));
            double diff = r - input[i];
            mse += diff * diff;
        }
        mse /= 1024.0;

        double kl = 0.0;
        for (size_t l = 0; l < 2; ++l) {
            kl += -0.5 * (1.0 + logvar[l] - mu[l] * mu[l] - std::exp(logvar[l]));
        }

        return mse + beta * kl;
    };

    const double delta = 1e-5;

    // Check W_d3[0]
    VariationalAutoencoder m_plus = vae;
    m_plus.W_d3()[0] += delta;
    double l_plus = compute_loss(m_plus, x);

    VariationalAutoencoder m_minus = vae;
    m_minus.W_d3()[0] -= delta;
    double l_minus = compute_loss(m_minus, x);

    double d_num_Wd3 = (l_plus - l_minus) / (2.0 * delta);
    double rel_err_Wd3 = std::abs(d_ana_Wd3 - d_num_Wd3) / (std::abs(d_ana_Wd3) + std::abs(d_num_Wd3) + 1e-8);
    VAE_ASSERT(rel_err_Wd3 < 1e-4, "Finite difference gradient match on decoder W_d3[0]");

    // Check W_e1[0]
    m_plus = vae;
    m_plus.W_e1()[0] += delta;
    l_plus = compute_loss(m_plus, x);

    m_minus = vae;
    m_minus.W_e1()[0] -= delta;
    l_minus = compute_loss(m_minus, x);

    double d_num_We1 = (l_plus - l_minus) / (2.0 * delta);
    double rel_err_We1 = std::abs(d_ana_We1 - d_num_We1) / (std::abs(d_ana_We1) + std::abs(d_num_We1) + 1e-8);
    VAE_ASSERT(rel_err_We1 < 1e-4, "Finite difference gradient match on encoder W_e1[0]");

    // Check W_mu[0]
    m_plus = vae;
    m_plus.W_mu()[0] += delta;
    l_plus = compute_loss(m_plus, x);

    m_minus = vae;
    m_minus.W_mu()[0] -= delta;
    l_minus = compute_loss(m_minus, x);

    double d_num_Wmu = (l_plus - l_minus) / (2.0 * delta);
    double rel_err_Wmu = std::abs(d_ana_Wmu - d_num_Wmu) / (std::abs(d_ana_Wmu) + std::abs(d_num_Wmu) + 1e-8);
    VAE_ASSERT(rel_err_Wmu < 1e-4, "Finite difference gradient match on latent head W_mu[0]");

    return true;
}

bool test_vae_determinism_and_updates() {
    VariationalAutoencoder vae1(1024, 128, 32, 2, 42);
    VariationalAutoencoder vae2(1024, 128, 32, 2, 42);

    VAE_ASSERT(vae1.compute_model_checksum() == vae2.compute_model_checksum(),
               "Deterministic initialization produces byte-identical model checksums");

    std::vector<double> dummy_x(1024, 0.6);
    auto m1 = vae1.encode_mean(dummy_x);
    auto m2 = vae2.encode_mean(dummy_x);

    for (size_t l = 0; l < 2; ++l) {
        VAE_ASSERT(std::abs(m1[l] - m2[l]) < 1e-12, "Deterministic latent projection parity");
    }

    // Verify parameter update actually alters weights
    VAEPatchSample sample;
    sample.pixels = dummy_x;
    sample.class_id = 3;
    sample.class_name = "D40";

    std::string init_chk = vae1.compute_model_checksum();
    vae1.train_epoch({sample}, 0.01, 0.001, 1);
    std::string post_chk = vae1.compute_model_checksum();

    VAE_ASSERT(init_chk != post_chk, "Weights successfully updated during training step");

    return true;
}

bool test_vae_synthetic_generation_variance() {
    VariationalAutoencoder vae(1024, 128, 32, 2, 42);

    auto synthetic = vae.generate_samples(16, 42);
    VAE_ASSERT(synthetic.size() == 16, "Generated 16 synthetic patches");

    double sum = 0.0, sum_sq = 0.0;
    size_t total_px = 16 * 1024;
    for (const auto& patch : synthetic) {
        VAE_ASSERT(patch.size() == 1024, "Synthetic patch dimension 1024");
        for (double p : patch) {
            VAE_ASSERT(p >= 0.0 && p <= 1.0, "Synthetic pixel in [0.0, 1.0]");
            sum += p;
            sum_sq += p * p;
        }
    }

    double mean = sum / static_cast<double>(total_px);
    double variance = (sum_sq / static_cast<double>(total_px)) - (mean * mean);

    VAE_ASSERT(variance > 1e-5, "Synthetic generation has non-zero pixel variance (non-constant generation)");

    return true;
}

bool test_vae_binary_dataset_ingestion_and_learning() {
    std::string train_bin = "data/vae/vae_train_patches.bin";
    std::string val_bin = "data/vae/vae_val_patches.bin";

    if (!std::filesystem::exists(train_bin)) {
        if (std::filesystem::exists("../../data/vae/vae_train_patches.bin")) {
            train_bin = "../../data/vae/vae_train_patches.bin";
            val_bin = "../../data/vae/vae_val_patches.bin";
        } else if (std::filesystem::exists("../../../data/vae/vae_train_patches.bin")) {
            train_bin = "../../../data/vae/vae_train_patches.bin";
            val_bin = "../../../data/vae/vae_val_patches.bin";
        }
    }

    auto train_data = VariationalAutoencoder::load_binary_dataset(train_bin, "train");
    auto val_data = VariationalAutoencoder::load_binary_dataset(val_bin, "val");

    VAE_ASSERT(train_data.size() == 4327, "4327 train patches successfully ingested");
    VAE_ASSERT(val_data.size() == 722, "722 val patches successfully ingested");

    VariationalAutoencoder vae(1024, 128, 32, 2, 42);

    // Fast training test (4 epochs on small batch for fast Debug execution)
    std::vector<VAEPatchSample> mini_train(train_data.begin(), train_data.begin() + 32);
    std::vector<VAEPatchSample> mini_val(val_data.begin(), val_data.begin() + 32);
    auto init_metrics = vae.evaluate(mini_val);

    for (size_t ep = 1; ep <= 4; ++ep) {
        vae.train_epoch(mini_train, 0.01, 0.001, 16);
    }

    auto post_metrics = vae.evaluate(mini_val);
    std::cout << "\n  [VAE Learning Check] Init Recon MSE: " << init_metrics.reconstruction_loss
              << " | Post Recon MSE: " << post_metrics.reconstruction_loss << "\n";

    VAE_ASSERT(post_metrics.reconstruction_loss < init_metrics.reconstruction_loss,
               "Reconstruction MSE decreased during VAE parameter learning");

    return true;
}

int main() {
    std::cout << "=== Running RoadGuard Generative VAE Unit & Acceptance Tests ===\n\n";

    bool all_passed = true;
    all_passed &= test_vae_architecture_and_parameters();
    all_passed &= test_vae_forward_range_and_finiteness();
    all_passed &= test_vae_analytical_gradients_vs_finite_difference();
    all_passed &= test_vae_determinism_and_updates();
    all_passed &= test_vae_synthetic_generation_variance();
    all_passed &= test_vae_binary_dataset_ingestion_and_learning();

    std::cout << "\nTest Results: " << g_passed << " / " << g_total << " assertions passed.\n";

    if (all_passed && g_passed == g_total) {
        std::cout << "ALL GENERATIVE VAE TESTS PASSED SUCCESSFULLY!\n";
        return 0;
    } else {
        std::cerr << "SOME GENERATIVE VAE TESTS FAILED!\n";
        return 1;
    }
}
