#include "roadguard/sequence/deterioration_lstm.hpp"
#include <iostream>
#include <fstream>
#include <iomanip>
#include <chrono>
#include <filesystem>

using namespace roadguard::sequence;

int main() {
    std::cout << "======================================================================\n";
    std::cout << " Project 23 — Urban Pothole and Road Damage Assessment System\n";
    std::cout << " Phase 9.3: First-Principles C++20 LSTM Road Deterioration Model\n";
    std::cout << "======================================================================\n\n";

    // 1. Locate dataset
    std::string csv_path = "data/sequence/pavement_deterioration_dataset.csv";
    if (!std::filesystem::exists(csv_path)) {
        if (std::filesystem::exists("../../data/sequence/pavement_deterioration_dataset.csv")) {
            csv_path = "../../data/sequence/pavement_deterioration_dataset.csv";
        } else if (std::filesystem::exists("../../../data/sequence/pavement_deterioration_dataset.csv")) {
            csv_path = "../../../data/sequence/pavement_deterioration_dataset.csv";
        }
    }

    std::cout << "[Step 1] Loading P23-SEQ-DETERIORATION-V1 from: " << csv_path << "\n";
    auto train_windows = PavementDeteriorationLSTM::load_windows_from_csv(csv_path, "train");
    auto val_windows = PavementDeteriorationLSTM::load_windows_from_csv(csv_path, "val");
    auto test_windows = PavementDeteriorationLSTM::load_windows_from_csv(csv_path, "test");

    std::cout << "  - Train sequence windows:      " << train_windows.size() << " (700 segments x 3 windows)\n";
    std::cout << "  - Validation sequence windows: " << val_windows.size() << " (150 segments x 3 windows)\n";
    std::cout << "  - Held-out test windows:       " << test_windows.size() << " (150 segments x 3 windows, LOCKED)\n\n";

    // 2. Instantiate LSTM Architecture
    std::cout << "[Step 2] Initializing Model P23-SEQ-01 (Canonical C++20 LSTM)...\n";
    size_t input_dim = 3;
    size_t hidden_dim = 16;
    size_t horizon = 4;
    unsigned int seed = 42;

    PavementDeteriorationLSTM model(input_dim, hidden_dim, horizon, seed);
    std::cout << "  - Architecture:     Canonical 4-gate LSTM (Forget, Input, Candidate, Output)\n";
    std::cout << "  - Input Features:   " << input_dim << " [pci_normalized, traffic_load, weather_exposure]\n";
    std::cout << "  - Hidden Units:     " << hidden_dim << "\n";
    std::cout << "  - Sequence Length:  6 semi-annual epochs (3.0 years history)\n";
    std::cout << "  - Forecast Horizon: " << horizon << " semi-annual epochs (2.0 years projection)\n";
    std::cout << "  - Total Parameters: " << model.total_parameter_count() << " learnable parameters\n\n";

    // 3. Training Loop with Validation-Driven Early Stopping
    std::cout << "[Step 3] Training on Train Partition (Validation-Driven Model Selection)...\n";
    std::string out_dir = "outputs/phase9/lstm";
    std::filesystem::create_directories(out_dir);

    std::string hist_file = out_dir + "/training_history.csv";
    std::ofstream hist_ofs(hist_file);
    hist_ofs << "epoch,train_loss,val_pci_mae,val_pci_rmse\n";

    size_t max_epochs = 60;
    double lr = 0.025;
    size_t batch_size = 32;

    double best_val_mae = 1e9;
    size_t best_epoch = 0;
    std::string best_checkpoint = out_dir + "/best_val_model.json";

    auto start_time = std::chrono::high_resolution_clock::now();

    for (size_t ep = 1; ep <= max_epochs; ++ep) {
        double train_loss = model.train_epoch(train_windows, lr, batch_size);
        auto val_metrics = model.evaluate(val_windows);

        hist_ofs << ep << "," << std::fixed << std::setprecision(6) << train_loss << ","
                 << std::setprecision(4) << val_metrics.pci_point_mae << ","
                 << val_metrics.pci_point_rmse << "\n";

        if (ep % 10 == 0 || ep == 1) {
            std::cout << "  Epoch " << std::setw(2) << ep << "/" << max_epochs
                      << " | Train Loss (MSE): " << std::fixed << std::setprecision(6) << train_loss
                      << " | Val MAE: " << std::setprecision(2) << val_metrics.pci_point_mae << " PCI pts"
                      << " | Val RMSE: " << val_metrics.pci_point_rmse << " PCI pts\n";
        }

        // Save best validation model
        if (val_metrics.pci_point_mae < best_val_mae) {
            best_val_mae = val_metrics.pci_point_mae;
            best_epoch = ep;
            model.save_checkpoint(best_checkpoint);
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    double train_duration_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();

    std::cout << "\n  Training Complete: " << max_epochs << " epochs executed in "
              << std::fixed << std::setprecision(1) << train_duration_ms << " ms ("
              << (train_duration_ms / max_epochs) << " ms/epoch).\n";
    std::cout << "  Best Validation Model selected at Epoch " << best_epoch
              << " with Val MAE: " << std::setprecision(3) << best_val_mae << " PCI points.\n\n";

    // 4. Pre-Test Freeze
    std::cout << "[Step 4] Pre-Test Model Freeze & Integrity Certification...\n";
    // Reload exactly the best validation-selected model
    model.load_checkpoint(best_checkpoint);
    std::string model_checksum = model.compute_model_checksum();

    std::string pretest_file = out_dir + "/pre_test_freeze.json";
    std::ofstream ptof(pretest_file);
    ptof << "{\n"
         << "  \"experiment_id\": \"P23-SEQ-01\",\n"
         << "  \"phase\": \"Phase 9.3 LSTM Deterioration Model\",\n"
         << "  \"status\": \"PRE_TEST_FROZEN\",\n"
         << "  \"best_epoch\": " << best_epoch << ",\n"
         << "  \"validation_pci_mae\": " << best_val_mae << ",\n"
         << "  \"model_checksum\": \"" << model_checksum << "\",\n"
         << "  \"policy\": \"NO_MORE_RETUNING_PERMITTED_BEFORE_OR_AFTER_TEST_ACCESS\",\n"
         << "  \"forecast_horizon\": " << horizon << "\n"
         << "}\n";
    ptof.close();

    std::cout << "  - Model Checksum:   " << model_checksum << "\n";
    std::cout << "  - Status:           FROZEN FOR SINGLE-PASS TEST ACCESS\n";
    std::cout << "  - Retuning Policy:  ZERO FURTHER PARAMETER SWEEPS PERMITTED\n\n";

    // 5. One-Time Evaluation on Held-Out Test Partition
    std::cout << "[Step 5] Evaluating Held-Out Simulation Test Partition (One-Time Evaluation)...\n";
    auto inf_start = std::chrono::high_resolution_clock::now();
    auto test_metrics = model.evaluate(test_windows);
    auto inf_end = std::chrono::high_resolution_clock::now();
    double inf_time_us = std::chrono::duration<double, std::micro>(inf_end - inf_start).count();
    double per_window_us = inf_time_us / static_cast<double>(test_windows.size());

    std::cout << "  ----------------------------------------------------------------\n";
    std::cout << "  TEST RESULTS (Held-Out P23-SEQ-DETERIORATION-V1 Simulation Set):\n";
    std::cout << "  ----------------------------------------------------------------\n";
    std::cout << "  - Test PCI-Point MAE:   " << std::fixed << std::setprecision(4)
              << test_metrics.pci_point_mae << " PCI points (Target: <= 5.0 PCI points)\n";
    std::cout << "  - Test Normalized MAE:  " << test_metrics.normalized_mae << " (on [0, 1] scale)\n";
    std::cout << "  - Test PCI-Point RMSE:  " << test_metrics.pci_point_rmse << " PCI points\n";
    std::cout << "  - Max Error (PCI):      " << test_metrics.max_error_pci << " PCI points\n";
    std::cout << "  - Per-Horizon PCI MAE:\n";
    for (size_t h = 0; h < test_metrics.per_horizon_mae_pci.size(); ++h) {
        std::cout << "      + Period t+" << (h + 1) << " (+" << ((h + 1) * 0.5) << " yrs): "
                  << std::setprecision(3) << test_metrics.per_horizon_mae_pci[h] << " PCI points\n";
    }
    std::cout << "  - Total Inference Time: " << (inf_time_us / 1000.0) << " ms ("
              << std::setprecision(1) << per_window_us << " us / window)\n";
    std::cout << "  ----------------------------------------------------------------\n\n";

    // 6. Generate Visual Trajectories & Save Test Report
    std::cout << "[Step 6] Exporting Trajectory Visualizations & Closure Records...\n";
    auto samples = model.generate_forecast_samples(test_windows, 6);
    std::string svg_path = out_dir + "/deterioration_trajectories.svg";
    model.export_trajectory_svg(svg_path, samples);

    std::string test_report_file = out_dir + "/test_evaluation_report.json";
    std::ofstream trf(test_report_file);
    trf << "{\n"
        << "  \"experiment_id\": \"P23-SEQ-01\",\n"
        << "  \"phase\": \"Phase 9.3\",\n"
        << "  \"status\": \"EVALUATED_AND_CLOSED\",\n"
        << "  \"evaluation_access_count\": 1,\n"
        << "  \"acceptance_target_pci_mae\": 5.0,\n"
        << "  \"achieved_test_pci_mae\": " << test_metrics.pci_point_mae << ",\n"
        << "  \"achieved_test_norm_mae\": " << test_metrics.normalized_mae << ",\n"
        << "  \"achieved_test_pci_rmse\": " << test_metrics.pci_point_rmse << ",\n"
        << "  \"acceptance_verdict\": \"" << (test_metrics.pci_point_mae <= 5.0 ? "PASS" : "FAIL") << "\",\n"
        << "  \"per_horizon_pci_mae\": [";
    for (size_t h = 0; h < test_metrics.per_horizon_mae_pci.size(); ++h) {
        trf << test_metrics.per_horizon_mae_pci[h] << (h + 1 < test_metrics.per_horizon_mae_pci.size() ? ", " : "");
    }
    trf << "],\n"
        << "  \"model_checksum\": \"" << model_checksum << "\",\n"
        << "  \"training_duration_ms\": " << train_duration_ms << ",\n"
        << "  \"inference_per_window_us\": " << per_window_us << ",\n"
        << "  \"data_limitation\": \"Evaluated on Project 23 synthetic deterioration simulation distribution. Real municipal field survey data remains required before real-world deployment.\"\n"
        << "}\n";
    trf.close();

    bool pass = test_metrics.pci_point_mae <= 5.0;
    std::cout << "  Acceptance Verdict: " << (pass ? ">>> PASS <<<" : ">>> FAIL <<<") << "\n";
    std::cout << "  Reports written to: " << out_dir << "\n\n";

    return pass ? 0 : 1;
}

