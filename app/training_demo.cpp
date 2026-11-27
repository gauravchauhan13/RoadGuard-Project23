#include "roadguard/fundamentals/optimizer.hpp"
#include "roadguard/fundamentals/initialization.hpp"
#include "roadguard/fundamentals/dataset.hpp"
#include "roadguard/fundamentals/regularization.hpp"
#include "roadguard/fundamentals/augmentation.hpp"
#include "roadguard/fundamentals/training.hpp"
#include "roadguard/fundamentals/phase6_visualization.hpp"
#include "roadguard/fundamentals/loss.hpp"

#include <iostream>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>
#include <filesystem>
#include <map>

namespace fs = std::filesystem;
using namespace roadguard::fundamentals;

static void ensure_dir(const std::string& path) {
    fs::create_directories(path);
}

// ============================================================================
// Experiment 1: Optimizer Comparison
// ============================================================================
void run_optimizer_comparison(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 6] Experiment 1: Controlled Optimizer Comparison\n";
    std::cout << " Comparing: Batch GD, SGD, Momentum, Nesterov\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    // Controlled dataset: Two Moons (300 samples, noise = 0.15, seed = 42)
    auto raw_data = TwoMoonsDataset::generate(300, 0.15, 42);
    auto parts = partition_dataset(raw_data, 0.60, 0.20, 0.20, 12345);

    // Standardize features using train-fitted scaler
    StandardScaler scaler;
    auto X_train_norm = scaler.fit_transform(parts.train.X);
    auto X_val_norm = scaler.transform(parts.val.X);

    DataSplit train_norm{X_train_norm, parts.train.Y};
    DataSplit val_norm{X_val_norm, parts.val.Y};

    const std::vector<size_t> arch = {2, 8, 4, 1};
    const size_t epochs = 250;
    const unsigned int init_seed = 100;

    // 1. Batch GD
    MultilayerPerceptron mlp_bgd(arch);
    initialize_mlp(mlp_bgd, InitStrategy::XavierGlorot, init_seed);
    BatchGD opt_bgd(0.5); // Batch GD uses higher lr for full-batch accumulation
    TrainingConfig cfg_bgd{epochs, false, 42, 0.0, false};
    auto hist_bgd = Trainer::train(mlp_bgd, opt_bgd, train_norm, &val_norm, cfg_bgd);

    // 2. SGD (true single-sample)
    MultilayerPerceptron mlp_sgd(arch);
    initialize_mlp(mlp_sgd, InitStrategy::XavierGlorot, init_seed);
    SGD opt_sgd(0.05);
    TrainingConfig cfg_sgd{epochs, true, 42, 0.0, true};
    auto hist_sgd = Trainer::train(mlp_sgd, opt_sgd, train_norm, &val_norm, cfg_sgd);

    // 3. Momentum
    MultilayerPerceptron mlp_mom(arch);
    initialize_mlp(mlp_mom, InitStrategy::XavierGlorot, init_seed);
    MomentumOptimizer opt_mom(0.02, 0.9);
    TrainingConfig cfg_mom{epochs, true, 42, 0.0, true};
    auto hist_mom = Trainer::train(mlp_mom, opt_mom, train_norm, &val_norm, cfg_mom);

    // 4. Nesterov
    MultilayerPerceptron mlp_nag(arch);
    initialize_mlp(mlp_nag, InitStrategy::XavierGlorot, init_seed);
    NesterovOptimizer opt_nag(0.02, 0.9);
    TrainingConfig cfg_nag{epochs, true, 42, 0.0, true};
    auto hist_nag = Trainer::train(mlp_nag, opt_nag, train_norm, &val_norm, cfg_nag);

    // Save individual CSVs
    Trainer::export_history_csv(hist_bgd, out_dir + "/batch_gd_history.csv");
    Trainer::export_history_csv(hist_sgd, out_dir + "/sgd_history.csv");
    Trainer::export_history_csv(hist_mom, out_dir + "/momentum_history.csv");
    Trainer::export_history_csv(hist_nag, out_dir + "/nesterov_history.csv");

    // Unified metrics CSV
    std::ofstream ofs(out_dir + "/optimizer_metrics.csv");
    ofs << "optimizer,final_train_loss,final_train_acc,final_val_loss,final_val_acc,total_updates,runtime_ms\n";
    ofs << std::fixed << std::setprecision(6);
    ofs << "BatchGD," << hist_bgd.back().train_loss << "," << hist_bgd.back().train_accuracy << ","
        << hist_bgd.back().val_loss << "," << hist_bgd.back().val_accuracy << "," << hist_bgd.back().update_count << "," << hist_bgd.back().elapsed_ms << "\n";
    ofs << "SGD," << hist_sgd.back().train_loss << "," << hist_sgd.back().train_accuracy << ","
        << hist_sgd.back().val_loss << "," << hist_sgd.back().val_accuracy << "," << hist_sgd.back().update_count << "," << hist_sgd.back().elapsed_ms << "\n";
    ofs << "Momentum," << hist_mom.back().train_loss << "," << hist_mom.back().train_accuracy << ","
        << hist_mom.back().val_loss << "," << hist_mom.back().val_accuracy << "," << hist_mom.back().update_count << "," << hist_mom.back().elapsed_ms << "\n";
    ofs << "Nesterov," << hist_nag.back().train_loss << "," << hist_nag.back().train_accuracy << ","
        << hist_nag.back().val_loss << "," << hist_nag.back().val_accuracy << "," << hist_nag.back().update_count << "," << hist_nag.back().elapsed_ms << "\n";

    // Summary JSON
    std::ofstream jfs(out_dir + "/optimizer_summary.json");
    jfs << "{\n"
        << "  \"experiment\": \"optimizer_comparison\",\n"
        << "  \"architecture\": [2, 8, 4, 1],\n"
        << "  \"epochs\": " << epochs << ",\n"
        << "  \"results\": {\n"
        << "    \"BatchGD\": { \"final_train_loss\": " << hist_bgd.back().train_loss << ", \"val_acc\": " << hist_bgd.back().val_accuracy << ", \"updates\": " << hist_bgd.back().update_count << " },\n"
        << "    \"SGD\": { \"final_train_loss\": " << hist_sgd.back().train_loss << ", \"val_acc\": " << hist_sgd.back().val_accuracy << ", \"updates\": " << hist_sgd.back().update_count << " },\n"
        << "    \"Momentum\": { \"final_train_loss\": " << hist_mom.back().train_loss << ", \"val_acc\": " << hist_mom.back().val_accuracy << ", \"updates\": " << hist_mom.back().update_count << " },\n"
        << "    \"Nesterov\": { \"final_train_loss\": " << hist_nag.back().train_loss << ", \"val_acc\": " << hist_nag.back().val_accuracy << ", \"updates\": " << hist_nag.back().update_count << " }\n"
        << "  }\n"
        << "}\n";

    // Visual SVG output
    std::map<std::string, std::vector<EpochMetrics>> hist_map;
    hist_map["BatchGD"] = hist_bgd;
    hist_map["SGD"] = hist_sgd;
    hist_map["Momentum"] = hist_mom;
    hist_map["Nesterov"] = hist_nag;
    Phase6Visualizer::render_optimizer_comparison(out_dir + "/optimizer_convergence.svg", hist_map);

    std::cout << "  BatchGD   -> Final Loss: " << hist_bgd.back().train_loss << ", Val Acc: " << (hist_bgd.back().val_accuracy * 100.0) << "%, Updates: " << hist_bgd.back().update_count << "\n";
    std::cout << "  SGD       -> Final Loss: " << hist_sgd.back().train_loss << ", Val Acc: " << (hist_sgd.back().val_accuracy * 100.0) << "%, Updates: " << hist_sgd.back().update_count << "\n";
    std::cout << "  Momentum  -> Final Loss: " << hist_mom.back().train_loss << ", Val Acc: " << (hist_mom.back().val_accuracy * 100.0) << "%, Updates: " << hist_mom.back().update_count << "\n";
    std::cout << "  Nesterov  -> Final Loss: " << hist_nag.back().train_loss << ", Val Acc: " << (hist_nag.back().val_accuracy * 100.0) << "%, Updates: " << hist_nag.back().update_count << "\n";
    std::cout << " [DONE] Artifacts written to: " << out_dir << "\n";
}

// ============================================================================
// Experiment 2: Initialization Ablation
// ============================================================================
void run_initialization_ablation(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 6] Experiment 2: Initialization Strategy Ablation\n";
    std::cout << " Comparing: Zero (Symmetry Failure), SmallRandom, XavierGlorot\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    auto raw_data = TwoMoonsDataset::generate(300, 0.15, 42);
    auto parts = partition_dataset(raw_data, 0.60, 0.20, 0.20, 12345);
    StandardScaler scaler;
    auto X_train_norm = scaler.fit_transform(parts.train.X);
    auto X_val_norm = scaler.transform(parts.val.X);
    DataSplit train_norm{X_train_norm, parts.train.Y};
    DataSplit val_norm{X_val_norm, parts.val.Y};

    const std::vector<size_t> arch = {2, 8, 4, 1};
    const size_t epochs = 200;

    // 1. Zero Initialization (Symmetry Breaking Failure)
    MultilayerPerceptron mlp_zero(arch);
    initialize_mlp(mlp_zero, InitStrategy::Zero, 42);
    SGD opt_zero(0.05);
    TrainingConfig cfg_zero{epochs, true, 42, 0.0, true};
    auto hist_zero = Trainer::train(mlp_zero, opt_zero, train_norm, &val_norm, cfg_zero);

    // 2. Small Random Initialization
    MultilayerPerceptron mlp_rand(arch);
    initialize_mlp(mlp_rand, InitStrategy::SmallRandom, 42, 0.05);
    SGD opt_rand(0.05);
    TrainingConfig cfg_rand{epochs, true, 42, 0.0, true};
    auto hist_rand = Trainer::train(mlp_rand, opt_rand, train_norm, &val_norm, cfg_rand);

    // 3. Xavier/Glorot Initialization
    MultilayerPerceptron mlp_xavier(arch);
    initialize_mlp(mlp_xavier, InitStrategy::XavierGlorot, 42);
    SGD opt_xavier(0.05);
    TrainingConfig cfg_xavier{epochs, true, 42, 0.0, true};
    auto hist_xavier = Trainer::train(mlp_xavier, opt_xavier, train_norm, &val_norm, cfg_xavier);

    std::ofstream ofs(out_dir + "/initialization_metrics.csv");
    ofs << "strategy,final_train_loss,final_train_acc,final_val_loss,final_val_acc\n";
    ofs << std::fixed << std::setprecision(6);
    ofs << "Zero," << hist_zero.back().train_loss << "," << hist_zero.back().train_accuracy << "," << hist_zero.back().val_loss << "," << hist_zero.back().val_accuracy << "\n";
    ofs << "SmallRandom," << hist_rand.back().train_loss << "," << hist_rand.back().train_accuracy << "," << hist_rand.back().val_loss << "," << hist_rand.back().val_accuracy << "\n";
    ofs << "XavierGlorot," << hist_xavier.back().train_loss << "," << hist_xavier.back().train_accuracy << "," << hist_xavier.back().val_loss << "," << hist_xavier.back().val_accuracy << "\n";

    std::ofstream jfs(out_dir + "/initialization_summary.json");
    jfs << "{\n"
        << "  \"experiment\": \"initialization_ablation\",\n"
        << "  \"results\": {\n"
        << "    \"Zero\": { \"loss\": " << hist_zero.back().train_loss << ", \"acc\": " << hist_zero.back().train_accuracy << " },\n"
        << "    \"SmallRandom\": { \"loss\": " << hist_rand.back().train_loss << ", \"acc\": " << hist_rand.back().train_accuracy << " },\n"
        << "    \"XavierGlorot\": { \"loss\": " << hist_xavier.back().train_loss << ", \"acc\": " << hist_xavier.back().train_accuracy << " }\n"
        << "  }\n"
        << "}\n";

    std::map<std::string, std::vector<EpochMetrics>> hist_map;
    hist_map["Zero (Symmetry Defect)"] = hist_zero;
    hist_map["SmallRandom"] = hist_rand;
    hist_map["XavierGlorot"] = hist_xavier;
    Phase6Visualizer::render_initialization_comparison(out_dir + "/initialization_comparison.svg", hist_map);

    std::cout << "  Zero Init     -> Loss: " << hist_zero.back().train_loss << ", Acc: " << (hist_zero.back().train_accuracy * 100.0) << "% (Symmetry Trap)\n";
    std::cout << "  SmallRandom   -> Loss: " << hist_rand.back().train_loss << ", Acc: " << (hist_rand.back().train_accuracy * 100.0) << "%\n";
    std::cout << "  XavierGlorot  -> Loss: " << hist_xavier.back().train_loss << ", Acc: " << (hist_xavier.back().train_accuracy * 100.0) << "%\n";
    std::cout << " [DONE] Artifacts written to: " << out_dir << "\n";
}

// ============================================================================
// Experiment 3: Normalization Ablation
// ============================================================================
void run_normalization_ablation(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 6] Experiment 3: Feature Normalization Ablation\n";
    std::cout << " Comparing: Raw Un-normalized Features vs StandardScaler\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    // Two moons scaled with an arbitrary shift & scale to simulate raw multi-modal sensor inputs
    auto raw_data = TwoMoonsDataset::generate(300, 0.15, 42);
    for (size_t i = 0; i < raw_data.num_samples(); ++i) {
        raw_data.X.at({i, 0}) = raw_data.X.at({i, 0}) * 10.0 + 50.0;
        raw_data.X.at({i, 1}) = raw_data.X.at({i, 1}) * 0.1 - 5.0;
    }

    auto parts = partition_dataset(raw_data, 0.60, 0.20, 0.20, 12345);

    // 1. Raw Un-normalized
    const std::vector<size_t> arch = {2, 8, 4, 1};
    const size_t epochs = 200;

    MultilayerPerceptron mlp_raw(arch);
    initialize_mlp(mlp_raw, InitStrategy::XavierGlorot, 42);
    SGD opt_raw(0.01);
    TrainingConfig cfg_raw{epochs, true, 42, 0.0, true};
    auto hist_raw = Trainer::train(mlp_raw, opt_raw, parts.train, &parts.val, cfg_raw);

    // 2. StandardScaler (Fit strictly on TRAIN!)
    StandardScaler scaler;
    auto X_train_norm = scaler.fit_transform(parts.train.X);
    auto X_val_norm = scaler.transform(parts.val.X);
    DataSplit train_norm{X_train_norm, parts.train.Y};
    DataSplit val_norm{X_val_norm, parts.val.Y};

    MultilayerPerceptron mlp_norm(arch);
    initialize_mlp(mlp_norm, InitStrategy::XavierGlorot, 42);
    SGD opt_norm(0.01);
    TrainingConfig cfg_norm{epochs, true, 42, 0.0, true};
    auto hist_norm = Trainer::train(mlp_norm, opt_norm, train_norm, &val_norm, cfg_norm);

    std::ofstream ofs(out_dir + "/normalization_metrics.csv");
    ofs << "setting,final_train_loss,final_train_acc,final_val_loss,final_val_acc\n";
    ofs << std::fixed << std::setprecision(6);
    ofs << "RawUnnormalized," << hist_raw.back().train_loss << "," << hist_raw.back().train_accuracy << "," << hist_raw.back().val_loss << "," << hist_raw.back().val_accuracy << "\n";
    ofs << "StandardScaler," << hist_norm.back().train_loss << "," << hist_norm.back().train_accuracy << "," << hist_norm.back().val_loss << "," << hist_norm.back().val_accuracy << "\n";

    std::ofstream jfs(out_dir + "/normalization_summary.json");
    jfs << "{\n"
        << "  \"experiment\": \"normalization_ablation\",\n"
        << "  \"results\": {\n"
        << "    \"RawUnnormalized\": { \"loss\": " << hist_raw.back().train_loss << ", \"val_acc\": " << hist_raw.back().val_accuracy << " },\n"
        << "    \"StandardScaler\": { \"loss\": " << hist_norm.back().train_loss << ", \"val_acc\": " << hist_norm.back().val_accuracy << " }\n"
        << "  }\n"
        << "}\n";

    std::map<std::string, std::vector<EpochMetrics>> hist_map;
    hist_map["Raw Unnormalized"] = hist_raw;
    hist_map["StandardScaler (Fitted on Train)"] = hist_norm;
    Phase6Visualizer::render_normalization_comparison(out_dir + "/normalization_comparison.svg", hist_map);

    std::cout << "  Raw Features       -> Loss: " << hist_raw.back().train_loss << ", Val Acc: " << (hist_raw.back().val_accuracy * 100.0) << "%\n";
    std::cout << "  StandardScaler     -> Loss: " << hist_norm.back().train_loss << ", Val Acc: " << (hist_norm.back().val_accuracy * 100.0) << "%\n";
    std::cout << " [DONE] Artifacts written to: " << out_dir << "\n";
}

// ============================================================================
// Experiment 4: Regularization Ablation
// ============================================================================
void run_regularization_ablation(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 6] Experiment 4: L2 Regularization Ablation\n";
    std::cout << " Comparing: No Regularization (lambda=0.0) vs L2 (lambda=0.01)\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    auto raw_data = TwoMoonsDataset::generate(300, 0.20, 42);
    auto parts = partition_dataset(raw_data, 0.60, 0.20, 0.20, 12345);
    StandardScaler scaler;
    auto X_train_norm = scaler.fit_transform(parts.train.X);
    auto X_val_norm = scaler.transform(parts.val.X);
    DataSplit train_norm{X_train_norm, parts.train.Y};
    DataSplit val_norm{X_val_norm, parts.val.Y};

    const std::vector<size_t> arch = {2, 12, 6, 1};
    const size_t epochs = 300;

    // 1. No Regularization (lambda = 0.0)
    MultilayerPerceptron mlp_noreg(arch);
    initialize_mlp(mlp_noreg, InitStrategy::XavierGlorot, 42);
    MomentumOptimizer opt_noreg(0.03, 0.9);
    TrainingConfig cfg_noreg{epochs, true, 42, 0.0, true};
    auto hist_noreg = Trainer::train(mlp_noreg, opt_noreg, train_norm, &val_norm, cfg_noreg);

    // 2. L2 Regularization (lambda = 0.01)
    MultilayerPerceptron mlp_l2(arch);
    initialize_mlp(mlp_l2, InitStrategy::XavierGlorot, 42);
    MomentumOptimizer opt_l2(0.03, 0.9);
    TrainingConfig cfg_l2{epochs, true, 42, 0.01, true};
    auto hist_l2 = Trainer::train(mlp_l2, opt_l2, train_norm, &val_norm, cfg_l2);

    std::ofstream ofs(out_dir + "/regularization_metrics.csv");
    ofs << "setting,final_train_loss,final_val_loss,final_train_acc,final_val_acc\n";
    ofs << std::fixed << std::setprecision(6);
    ofs << "NoRegularization," << hist_noreg.back().train_loss << "," << hist_noreg.back().val_loss << "," << hist_noreg.back().train_accuracy << "," << hist_noreg.back().val_accuracy << "\n";
    ofs << "L2Regularization_0.01," << hist_l2.back().train_loss << "," << hist_l2.back().val_loss << "," << hist_l2.back().train_accuracy << "," << hist_l2.back().val_accuracy << "\n";

    std::ofstream jfs(out_dir + "/regularization_summary.json");
    jfs << "{\n"
        << "  \"experiment\": \"regularization_ablation\",\n"
        << "  \"results\": {\n"
        << "    \"NoReg\": { \"train_loss\": " << hist_noreg.back().train_loss << ", \"val_loss\": " << hist_noreg.back().val_loss << ", \"val_acc\": " << hist_noreg.back().val_accuracy << " },\n"
        << "    \"L2\": { \"train_loss\": " << hist_l2.back().train_loss << ", \"val_loss\": " << hist_l2.back().val_loss << ", \"val_acc\": " << hist_l2.back().val_accuracy << " }\n"
        << "  }\n"
        << "}\n";

    std::map<std::string, std::vector<EpochMetrics>> hist_map;
    hist_map["No Regularization (lambda=0.0)"] = hist_noreg;
    hist_map["L2 Regularization (lambda=0.01)"] = hist_l2;
    Phase6Visualizer::render_regularization_comparison(out_dir + "/regularization_comparison.svg", hist_map);

    std::cout << "  No Regularization -> Val Loss: " << hist_noreg.back().val_loss << ", Val Acc: " << (hist_noreg.back().val_accuracy * 100.0) << "%\n";
    std::cout << "  L2 Regularization -> Val Loss: " << hist_l2.back().val_loss << ", Val Acc: " << (hist_l2.back().val_accuracy * 100.0) << "%\n";
    std::cout << " [DONE] Artifacts written to: " << out_dir << "\n";
}

// ============================================================================
// Experiment 5: Augmentation Ablation
// ============================================================================
void run_augmentation_ablation(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 6] Experiment 5: Feature Augmentation Ablation\n";
    std::cout << " Comparing: Standard Training vs Train-Only Feature Jitter\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    auto raw_data = TwoMoonsDataset::generate(200, 0.20, 42);
    auto parts = partition_dataset(raw_data, 0.60, 0.20, 0.20, 12345);
    StandardScaler scaler;
    auto X_train_norm = scaler.fit_transform(parts.train.X);
    auto X_val_norm = scaler.transform(parts.val.X);
    DataSplit train_norm{X_train_norm, parts.train.Y};
    DataSplit val_norm{X_val_norm, parts.val.Y};

    const std::vector<size_t> arch = {2, 8, 4, 1};
    const size_t epochs = 250;

    // 1. Without Augmentation
    MultilayerPerceptron mlp_noaug(arch);
    initialize_mlp(mlp_noaug, InitStrategy::XavierGlorot, 42);
    MomentumOptimizer opt_noaug(0.02, 0.9);
    TrainingConfig cfg_noaug{epochs, true, 42, 0.0, true};
    auto hist_noaug = Trainer::train(mlp_noaug, opt_noaug, train_norm, &val_norm, cfg_noaug);

    // 2. With Feature Jitter on Train (Augmentation NEVER applied to Validation!)
    FeatureAugmenter augmenter(0.08, 0.7, 42);
    DataSplit train_augmented = augmenter.augment_train(train_norm);

    MultilayerPerceptron mlp_aug(arch);
    initialize_mlp(mlp_aug, InitStrategy::XavierGlorot, 42);
    MomentumOptimizer opt_aug(0.02, 0.9);
    TrainingConfig cfg_aug{epochs, true, 42, 0.0, true};
    auto hist_aug = Trainer::train(mlp_aug, opt_aug, train_augmented, &val_norm, cfg_aug);

    std::ofstream ofs(out_dir + "/augmentation_metrics.csv");
    ofs << "setting,final_train_loss,final_val_loss,final_train_acc,final_val_acc\n";
    ofs << std::fixed << std::setprecision(6);
    ofs << "NoAugmentation," << hist_noaug.back().train_loss << "," << hist_noaug.back().val_loss << "," << hist_noaug.back().train_accuracy << "," << hist_noaug.back().val_accuracy << "\n";
    ofs << "WithTrainJitter," << hist_aug.back().train_loss << "," << hist_aug.back().val_loss << "," << hist_aug.back().train_accuracy << "," << hist_aug.back().val_accuracy << "\n";

    std::ofstream jfs(out_dir + "/augmentation_summary.json");
    jfs << "{\n"
        << "  \"experiment\": \"augmentation_ablation\",\n"
        << "  \"results\": {\n"
        << "    \"NoAug\": { \"val_loss\": " << hist_noaug.back().val_loss << ", \"val_acc\": " << hist_noaug.back().val_accuracy << " },\n"
        << "    \"WithAug\": { \"val_loss\": " << hist_aug.back().val_loss << ", \"val_acc\": " << hist_aug.back().val_accuracy << " }\n"
        << "  }\n"
        << "}\n";

    std::map<std::string, std::vector<EpochMetrics>> hist_map;
    hist_map["No Augmentation"] = hist_noaug;
    hist_map["With Feature Jitter (Train Only)"] = hist_aug;
    Phase6Visualizer::render_augmentation_comparison(out_dir + "/augmentation_comparison.svg", hist_map);

    std::cout << "  No Augmentation -> Val Acc: " << (hist_noaug.back().val_accuracy * 100.0) << "%\n";
    std::cout << "  Train Jitter    -> Val Acc: " << (hist_aug.back().val_accuracy * 100.0) << "%\n";
    std::cout << " [DONE] Artifacts written to: " << out_dir << "\n";
}

// ============================================================================
// Experiment 6: Overfitting Demonstration
// ============================================================================
void run_overfitting_study(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 6] Experiment 6: Controlled Overfitting Study\n";
    std::cout << " Design: Small Train Sample (20 pts) + High Capacity Network\n";
    std::cout << " Demonstrating: Train vs Val Loss Divergence (Generalization Gap)\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    auto raw_data = TwoMoonsDataset::generate(300, 0.25, 42);
    auto parts = partition_dataset(raw_data, 0.60, 0.20, 0.20, 12345);
    StandardScaler scaler;
    auto X_train_norm = scaler.fit_transform(parts.train.X);
    auto X_val_norm = scaler.transform(parts.val.X);

    // Create a tiny subsample of only 20 training examples
    const size_t small_n = 20;
    Tensor X_small({small_n, 2}, 0.0);
    Tensor Y_small({small_n, 1}, 0.0);
    for (size_t i = 0; i < small_n; ++i) {
        X_small.at({i, 0}) = X_train_norm.at({i, 0});
        X_small.at({i, 1}) = X_train_norm.at({i, 1});
        Y_small.at({i, 0}) = parts.train.Y.at({i, 0});
    }
    DataSplit train_small{X_small, Y_small};
    DataSplit val_norm{X_val_norm, parts.val.Y};

    // High capacity network: [2 -> 32 -> 16 -> 1] (641 parameters for 20 samples!)
    const std::vector<size_t> high_cap_arch = {2, 32, 16, 1};
    const size_t epochs = 600;

    MultilayerPerceptron mlp_overfit(high_cap_arch);
    initialize_mlp(mlp_overfit, InitStrategy::XavierGlorot, 42);
    MomentumOptimizer opt_overfit(0.05, 0.9);
    TrainingConfig cfg_overfit{epochs, true, 42, 0.0, true}; // No regularization

    auto hist = Trainer::train(mlp_overfit, opt_overfit, train_small, &val_norm, cfg_overfit);

    Trainer::export_history_csv(hist, out_dir + "/overfitting_curves.csv");

    // Compute generalization gap
    double final_train_loss = hist.back().train_loss;
    double final_val_loss = hist.back().val_loss;
    double final_train_acc = hist.back().train_accuracy;
    double final_val_acc = hist.back().val_accuracy;
    double gap_loss = final_val_loss - final_train_loss;
    double gap_acc = final_train_acc - final_val_acc;

    std::ofstream jfs(out_dir + "/overfitting_summary.json");
    jfs << "{\n"
        << "  \"experiment\": \"overfitting_demonstration\",\n"
        << "  \"sample_count\": " << small_n << ",\n"
        << "  \"parameters\": " << mlp_overfit.total_parameters() << ",\n"
        << "  \"final_train_loss\": " << final_train_loss << ",\n"
        << "  \"final_val_loss\": " << final_val_loss << ",\n"
        << "  \"final_train_accuracy\": " << final_train_acc << ",\n"
        << "  \"final_val_accuracy\": " << final_val_acc << ",\n"
        << "  \"generalization_gap_loss\": " << gap_loss << ",\n"
        << "  \"generalization_gap_accuracy\": " << gap_acc << "\n"
        << "}\n";

    Phase6Visualizer::render_overfitting_curves(out_dir + "/overfitting_curves.svg", hist);

    std::cout << "  Train Loss: " << final_train_loss << " (Train Acc: " << (final_train_acc * 100.0) << "%)\n";
    std::cout << "  Val Loss:   " << final_val_loss   << " (Val Acc:   " << (final_val_acc * 100.0) << "%)\n";
    std::cout << "  Generalization Gap (Loss): " << gap_loss << ", (Acc Gap): " << (gap_acc * 100.0) << "%\n";
    std::cout << " [DONE] Artifacts written to: " << out_dir << "\n";
}

// ============================================================================
// Experiment 7: Generalization Study on Unseen Test Partition
// ============================================================================
void run_generalization_study(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 6] Experiment 7: Generalization on Held-Out Test Split\n";
    std::cout << " Strict Protocol: Test set evaluated ONCE after policy freeze!\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    // 1. Load full dataset
    auto raw_data = TwoMoonsDataset::generate(300, 0.15, 42);
    auto parts = partition_dataset(raw_data, 0.60, 0.20, 0.20, 12345);

    // 2. Normalization fit STRICTLY on train
    StandardScaler scaler;
    auto X_train_norm = scaler.fit_transform(parts.train.X);
    auto X_val_norm = scaler.transform(parts.val.X);
    auto X_test_norm = scaler.transform(parts.test.X); // Held out until final evaluation

    DataSplit train_split{X_train_norm, parts.train.Y};
    DataSplit val_split{X_val_norm, parts.val.Y};
    DataSplit test_split{X_test_norm, parts.test.Y};

    // 3. Optimal configuration selected from prior validation ablations:
    //    Architecture: [2 -> 8 -> 4 -> 1], XavierGlorot Init, Momentum (lr=0.03, mu=0.9), L2 reg=0.005
    const std::vector<size_t> arch = {2, 8, 4, 1};
    const size_t epochs = 300;

    MultilayerPerceptron mlp(arch);
    initialize_mlp(mlp, InitStrategy::XavierGlorot, 42);
    MomentumOptimizer opt(0.03, 0.9);
    TrainingConfig cfg{epochs, true, 42, 0.005, true};

    // Train on train, monitor on validation
    auto hist = Trainer::train(mlp, opt, train_split, &val_split, cfg);

    // 4. ONE-TIME EVALUATION ON HELD-OUT TEST PARTITION
    Tensor y_test_pred = mlp.forward(test_split.X);
    double test_loss = MeanSquaredError::forward(y_test_pred, test_split.Y);
    double test_acc = Trainer::compute_accuracy(y_test_pred, test_split.Y);

    double train_loss = hist.back().train_loss;
    double train_acc = hist.back().train_accuracy;
    double val_loss = hist.back().val_loss;
    double val_acc = hist.back().val_accuracy;

    double test_val_gap = std::abs(test_acc - val_acc);

    std::ofstream ofs(out_dir + "/generalization_metrics.csv");
    ofs << "partition,num_samples,loss,accuracy\n";
    ofs << std::fixed << std::setprecision(6);
    ofs << "Train," << train_split.num_samples() << "," << train_loss << "," << train_acc << "\n";
    ofs << "Validation," << val_split.num_samples() << "," << val_loss << "," << val_acc << "\n";
    ofs << "Test," << test_split.num_samples() << "," << test_loss << "," << test_acc << "\n";

    std::ofstream jfs(out_dir + "/generalization_summary.json");
    jfs << "{\n"
        << "  \"experiment\": \"generalization_evaluation\",\n"
        << "  \"train\": { \"samples\": " << train_split.num_samples() << ", \"loss\": " << train_loss << ", \"acc\": " << train_acc << " },\n"
        << "  \"val\": { \"samples\": " << val_split.num_samples() << ", \"loss\": " << val_loss << ", \"acc\": " << val_acc << " },\n"
        << "  \"test\": { \"samples\": " << test_split.num_samples() << ", \"loss\": " << test_loss << ", \"acc\": " << test_acc << " },\n"
        << "  \"generalization_gap_val_test\": " << test_val_gap << "\n"
        << "}\n";

    Phase6Visualizer::render_generalization_summary(
        out_dir + "/generalization_comparison.svg",
        train_acc, val_acc, test_acc,
        train_loss, val_loss, test_loss
    );

    std::cout << "  Train Partition:      Loss = " << train_loss << ", Acc = " << (train_acc * 100.0) << "%\n";
    std::cout << "  Validation Partition: Loss = " << val_loss   << ", Acc = " << (val_acc * 100.0) << "%\n";
    std::cout << "  Held-Out Test Split:  Loss = " << test_loss  << ", Acc = " << (test_acc * 100.0) << "%\n";
    std::cout << "  Val-Test Generalization Gap: " << (test_val_gap * 100.0) << "%\n";
    std::cout << " [DONE] Artifacts written to: " << out_dir << "\n";
}

// ============================================================================
// Main CLI Entrypoint
// ============================================================================
int main(int argc, char* argv[]) {
    std::string mode = "all";
    if (argc > 1) {
        mode = argv[1];
    }

    const std::string base_out = "outputs/phase6";
    ensure_dir(base_out);

    if (mode == "optimizers") {
        run_optimizer_comparison(base_out + "/optimizer_comparison");
    } else if (mode == "initialization") {
        run_initialization_ablation(base_out + "/initialization");
    } else if (mode == "normalization") {
        run_normalization_ablation(base_out + "/normalization");
    } else if (mode == "regularization") {
        run_regularization_ablation(base_out + "/regularization");
    } else if (mode == "augmentation") {
        run_augmentation_ablation(base_out + "/augmentation");
    } else if (mode == "overfitting") {
        run_overfitting_study(base_out + "/overfitting");
    } else if (mode == "generalization") {
        run_generalization_study(base_out + "/generalization");
    } else if (mode == "all") {
        run_optimizer_comparison(base_out + "/optimizer_comparison");
        run_initialization_ablation(base_out + "/initialization");
        run_normalization_ablation(base_out + "/normalization");
        run_regularization_ablation(base_out + "/regularization");
        run_augmentation_ablation(base_out + "/augmentation");
        run_overfitting_study(base_out + "/overfitting");
        run_generalization_study(base_out + "/generalization");

        // Master manifest
        ensure_dir(base_out + "/summary");
        std::ofstream mfs(base_out + "/summary/phase6_summary.json");
        mfs << "{\n"
            << "  \"phase\": 6,\n"
            << "  \"status\": \"COMPLETE\",\n"
            << "  \"target\": \"Project 23 Requirement #5\",\n"
            << "  \"experiments\": [\n"
            << "    \"optimizer_comparison\",\n"
            << "    \"initialization_ablation\",\n"
            << "    \"normalization_ablation\",\n"
            << "    \"regularization_ablation\",\n"
            << "    \"augmentation_ablation\",\n"
            << "    \"overfitting_study\",\n"
            << "    \"generalization_study\"\n"
            << "  ]\n"
            << "}\n";

        std::cout << "\n=======================================================\n";
        std::cout << " [Phase 6] ALL EXPERIMENTS EXECUTED SUCCESSFULLY.\n";
        std::cout << " Summary written to: " << base_out << "/summary/phase6_summary.json\n";
        std::cout << "=======================================================\n";
    } else {
        std::cerr << "Unknown subcommand: " << mode << "\n";
        std::cerr << "Usage: roadguard_training_demo [optimizers|initialization|normalization|regularization|augmentation|overfitting|generalization|all]\n";
        return 1;
    }

    return 0;
}
