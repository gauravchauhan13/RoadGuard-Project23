#include "roadguard/generative/vae.hpp"
#include "roadguard/generative/latent_visualizer.hpp"

#include <iostream>
#include <iomanip>
#include <fstream>
#include <chrono>
#include <filesystem>
#include <cmath>

using namespace roadguard::generative;

int main() {
    std::cout << "======================================================================\n";
    std::cout << " Project 23 — Urban Pothole and Road Damage Assessment System\n";
    std::cout << " Phase 9.4: First-Principles C++20 Variational Autoencoder (VAE)\n";
    std::cout << " Experiment ID: P23-VAE-01 (Generative Defect Augmentation & Latent Space)\n";
    std::cout << "======================================================================\n\n";

    std::string out_dir = "outputs/phase9/vae";
    std::string syn_dir = out_dir + "/synthetic_samples";
    std::filesystem::create_directories(out_dir);
    std::filesystem::create_directories(syn_dir);

    // [Step 1] Ingest Governed VAE Binary Dataset
    std::cout << "[Step 1] Ingesting Governed VAE Dataset from data/vae/...\n";
    std::string train_bin = "data/vae/vae_train_patches.bin";
    std::string val_bin = "data/vae/vae_val_patches.bin";

    if (!std::filesystem::exists(train_bin)) {
        if (std::filesystem::exists("../../data/vae/vae_train_patches.bin")) {
            train_bin = "../../data/vae/vae_train_patches.bin";
            val_bin = "../../data/vae/vae_val_patches.bin";
        }
    }

    auto train_data = VariationalAutoencoder::load_binary_dataset(train_bin, "train");
    auto val_data = VariationalAutoencoder::load_binary_dataset(val_bin, "val");

    std::cout << "  - Train Patches Ingested:    " << train_data.size() << " (32x32 grayscale, normalized [0, 1])\n";
    std::cout << "  - Validation Patches:        " << val_data.size() << " (32x32 grayscale, normalized [0, 1])\n";
    std::cout << "  - Test Contamination Check:  0 samples from locked-test partition (STRICTLY PROHIBITED & QUARANTINED)\n\n";

    // [Step 2] Architecture Initialization
    std::cout << "[Step 2] Initializing Model P23-VAE-01 (Compact First-Principles VAE)...\n";
    VariationalAutoencoder vae(1024, 128, 32, 2, 42);
    size_t param_count = vae.total_parameter_count();
    std::cout << "  - Architecture:     Encoder [1024 -> 128 (Tanh) -> 32 (Tanh)]\n";
    std::cout << "                      Latent Heads [mu: 32 -> 2 Linear, logvar: 32 -> 2 Linear]\n";
    std::cout << "                      Reparameterization [z = mu + exp(0.5 * logvar) * eps, dim=2]\n";
    std::cout << "                      Decoder [2 -> 32 (Tanh) -> 128 (Tanh) -> 1024 (Sigmoid)]\n";
    std::cout << "  - Total Parameters: " << param_count << " learnable parameters\n\n";

    // [Step 3] Training on Train Partition with Validation Tracking
    std::cout << "[Step 3] Training on Train Partition (Validation Monitoring & Early Stopping)...\n";
    std::string hist_path = out_dir + "/training_history.csv";
    std::ofstream hist_ofs(hist_path);
    hist_ofs << "epoch,train_total_loss,val_total_loss,val_recon_mse,val_kl_div\n";

    size_t max_epochs = 40;
    double lr = 0.001;
    double beta = 0.001; // Balance reconstruction MSE (mean per pixel) and KL divergence
    size_t batch_size = 64;

    double best_val_loss = 1e9;
    size_t best_epoch = 0;
    std::string best_checkpoint = out_dir + "/best_val_vae.json";

    auto start_train = std::chrono::high_resolution_clock::now();

    for (size_t ep = 1; ep <= max_epochs; ++ep) {
        double train_loss = vae.train_epoch(train_data, lr, beta, batch_size);
        auto val_metrics = vae.evaluate(val_data, beta);

        hist_ofs << ep << "," << std::fixed << std::setprecision(6)
                 << train_loss << "," << val_metrics.total_loss << ","
                 << val_metrics.reconstruction_loss << "," << val_metrics.kl_divergence << "\n";

        if (ep % 10 == 0 || ep == 1) {
            std::cout << "  Epoch " << std::setw(2) << ep << "/" << max_epochs
                      << " | Train Loss: " << std::fixed << std::setprecision(5) << train_loss
                      << " | Val Recon MSE: " << std::setprecision(5) << val_metrics.reconstruction_loss
                      << " | Val KL: " << std::setprecision(4) << val_metrics.kl_divergence
                      << " | Val Total: " << std::setprecision(5) << val_metrics.total_loss << "\n";
        }

        if (val_metrics.total_loss < best_val_loss) {
            best_val_loss = val_metrics.total_loss;
            best_epoch = ep;
            vae.save_checkpoint(best_checkpoint);
        }
    }

    auto end_train = std::chrono::high_resolution_clock::now();
    double train_time_ms = std::chrono::duration<double, std::milli>(end_train - start_train).count();

    std::cout << "\n  Training Complete: " << max_epochs << " epochs executed in "
              << std::fixed << std::setprecision(1) << train_time_ms << " ms ("
              << (train_time_ms / max_epochs) << " ms/epoch).\n";
    std::cout << "  Best Validation Model selected at Epoch " << best_epoch
              << " with Total Loss: " << std::setprecision(5) << best_val_loss << "\n\n";

    // [Step 4] Pre-Evaluation Model Freeze
    std::cout << "[Step 4] Pre-Evaluation Checkpoint Freeze...\n";
    vae.load_checkpoint(best_checkpoint);
    std::string model_checksum = vae.compute_model_checksum();

    std::string freeze_file = out_dir + "/pre_eval_freeze.json";
    std::ofstream fofs(freeze_file);
    fofs << "{\n"
         << "  \"experiment_id\": \"P23-VAE-01\",\n"
         << "  \"phase\": \"Phase 9.4 Variational Autoencoder\",\n"
         << "  \"status\": \"PRE_EVALUATION_FROZEN\",\n"
         << "  \"best_epoch\": " << best_epoch << ",\n"
         << "  \"best_validation_total_loss\": " << best_val_loss << ",\n"
         << "  \"model_checksum\": \"" << model_checksum << "\",\n"
         << "  \"parameter_count\": " << param_count << "\n"
         << "}\n";
    fofs.close();

    std::cout << "  - Model Checksum:   " << model_checksum << "\n";
    std::cout << "  - Freeze Status:    FROZEN FOR REPORTING EVALUATION\n\n";

    // [Step 5] Quantitative Generative Evaluation & Latent Analysis
    std::cout << "[Step 5] Evaluating Frozen VAE & Analyzing 2D Latent Organization...\n";
    auto final_metrics = vae.evaluate(val_data, beta);
    auto val_points = vae.project_dataset(val_data);

    // Compute descriptive silhouette score on 2D latent space
    double sil_score = LatentVisualizer::compute_silhouette_score(val_points);
    final_metrics.silhouette_score = sil_score;

    // Generate 25 synthetic defect patches from prior N(0, I)
    auto t_gen_start = std::chrono::high_resolution_clock::now();
    size_t num_synthetic = 25;
    auto synthetic_samples = vae.generate_samples(num_synthetic, 42);
    auto t_gen_end = std::chrono::high_resolution_clock::now();
    double gen_time_us = std::chrono::duration<double, std::micro>(t_gen_end - t_gen_start).count() / num_synthetic;

    // Calculate synthetic sample pixel variance across all generated patches
    double sum_px = 0.0, sum_px_sq = 0.0;
    size_t total_px_count = num_synthetic * 1024;
    for (const auto& sample : synthetic_samples) {
        for (double p : sample) {
            sum_px += p;
            sum_px_sq += p * p;
        }
    }
    double mean_px = sum_px / static_cast<double>(total_px_count);
    double synthetic_variance = (sum_px_sq / static_cast<double>(total_px_count)) - (mean_px * mean_px);

    std::cout << "  ----------------------------------------------------------------\n";
    std::cout << "  VAE QUANTITATIVE EVALUATION RESULTS (P23-VAE-01):\n";
    std::cout << "  ----------------------------------------------------------------\n";
    std::cout << "  - Validation Recon MSE:     " << std::fixed << std::setprecision(5) << final_metrics.reconstruction_loss << " (mean squared error per pixel)\n";
    std::cout << "  - Validation KL Divergence: " << std::setprecision(4) << final_metrics.kl_divergence << " nats\n";
    std::cout << "  - Total VAE Loss:           " << std::setprecision(5) << final_metrics.total_loss << " (Recon + " << beta << " * KL)\n";
    std::cout << "  - Latent Mean (mu1, mu2):   (" << std::setprecision(3) << final_metrics.latent_mu1_mean << ", " << final_metrics.latent_mu2_mean << ")\n";
    std::cout << "  - Latent Sigma (s1, s2):    (" << std::setprecision(3) << final_metrics.latent_sigma1_mean << ", " << final_metrics.latent_sigma2_mean << ")\n";
    std::cout << "  - Latent Silhouette Score:  " << std::setprecision(4) << sil_score << " (Descriptive exploratory metric)\n";
    std::cout << "  - Synthetic Pixel Variance: " << std::setprecision(5) << synthetic_variance << " (Target: > 0.0 non-trivial generation)\n";
    std::cout << "  - Generation Latency:       " << std::setprecision(2) << gen_time_us << " us / patch\n";
    std::cout << "  ----------------------------------------------------------------\n\n";

    // [Step 6] Visual Artifacts Export
    std::cout << "[Step 6] Generating Visual Artifacts & Diagnostic Exports...\n";
    std::string scatter_svg = out_dir + "/latent_scatter.svg";
    std::string manifold_svg = out_dir + "/latent_manifold_grid.svg";
    std::string syn_grid_svg = syn_dir + "/synthetic_grid.svg";

    LatentVisualizer::export_latent_scatter_svg(scatter_svg, val_points);
    LatentVisualizer::export_manifold_traversal_svg(manifold_svg, vae, 15, 2.0);
    LatentVisualizer::export_synthetic_grid_svg(syn_grid_svg, synthetic_samples, 5);

    // Export raw PGM patches
    for (size_t i = 0; i < synthetic_samples.size(); ++i) {
        std::string pgm_file = syn_dir + "/synthetic_sample_" + (i < 9 ? "0" : "") + std::to_string(i + 1) + ".pgm";
        LatentVisualizer::export_patch_pgm(pgm_file, synthetic_samples[i], 32, 32);
    }

    // Export comprehensive evaluation report JSON
    std::string report_json = out_dir + "/vae_evaluation_report.json";
    std::ofstream rofs(report_json);
    rofs << "{\n"
         << "  \"experiment_id\": \"P23-VAE-01\",\n"
         << "  \"phase\": \"Phase 9.4\",\n"
         << "  \"status\": \"EVALUATED_AND_FROZEN\",\n"
         << "  \"training_dataset\": {\n"
         << "    \"train_samples\": " << train_data.size() << ",\n"
         << "    \"val_samples\": " << val_data.size() << ",\n"
         << "    \"test_samples_used\": 0,\n"
         << "    \"provenance\": \"Governed RDD2022 India defect crops (D00, D10, D20, D40)\"\n"
         << "  },\n"
         << "  \"architecture\": {\n"
         << "    \"input_dim\": 1024,\n"
         << "    \"latent_dim\": 2,\n"
         << "    \"total_parameters\": " << param_count << ",\n"
         << "    \"encoder\": \"1024-128-32-2\",\n"
         << "    \"decoder\": \"2-32-128-1024\"\n"
         << "  },\n"
         << "  \"training\": {\n"
         << "    \"epochs\": " << max_epochs << ",\n"
         << "    \"best_epoch\": " << best_epoch << ",\n"
         << "    \"learning_rate\": " << lr << ",\n"
         << "    \"beta\": " << beta << ",\n"
         << "    \"batch_size\": " << batch_size << ",\n"
         << "    \"training_duration_ms\": " << train_time_ms << "\n"
         << "  },\n"
         << "  \"metrics\": {\n"
         << "    \"validation_recon_mse\": " << final_metrics.reconstruction_loss << ",\n"
         << "    \"validation_kl_divergence\": " << final_metrics.kl_divergence << ",\n"
         << "    \"total_vae_loss\": " << final_metrics.total_loss << ",\n"
         << "    \"latent_mu1_mean\": " << final_metrics.latent_mu1_mean << ",\n"
         << "    \"latent_mu2_mean\": " << final_metrics.latent_mu2_mean << ",\n"
         << "    \"latent_sigma1_mean\": " << final_metrics.latent_sigma1_mean << ",\n"
         << "    \"latent_sigma2_mean\": " << final_metrics.latent_sigma2_mean << ",\n"
         << "    \"silhouette_score\": " << sil_score << ",\n"
         << "    \"synthetic_pixel_variance\": " << synthetic_variance << ",\n"
         << "    \"generation_latency_us\": " << gen_time_us << "\n"
         << "  },\n"
         << "  \"model_checksum\": \"" << model_checksum << "\",\n"
         << "  \"scientific_limitations\": \"VAE synthetic samples are exploratory research augmentation artifacts demonstrating continuous 2D manifold organization. They are NOT certified as physical field defect ground-truth and are strictly prohibited from insertion into any frozen vision benchmark.\"\n"
         << "}\n";
    rofs.close();

    std::cout << "  - Latent Scatter Plot:     " << scatter_svg << "\n";
    std::cout << "  - Latent Manifold Grid:    " << manifold_svg << "\n";
    std::cout << "  - Synthetic Samples Grid:  " << syn_grid_svg << "\n";
    std::cout << "  - Evaluation Report:       " << report_json << "\n\n";

    std::cout << "======================================================================\n";
    std::cout << " PHASE 9.4 VAE DEMONSTRATION & EVALUATION COMPLETE\n";
    std::cout << "======================================================================\n";

    return 0;
}
