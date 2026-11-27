#pragma once

#include "roadguard/fundamentals/mlp.hpp"
#include "roadguard/fundamentals/optimizer.hpp"
#include "roadguard/fundamentals/dataset.hpp"
#include "roadguard/fundamentals/regularization.hpp"
#include <vector>
#include <string>
#include <functional>

namespace roadguard::fundamentals {

/**
 * @brief Performance and loss metrics recorded at the end of each training epoch.
 */
struct EpochMetrics {
    size_t epoch{0};
    double train_loss{0.0};
    double train_accuracy{0.0};
    double val_loss{0.0};
    double val_accuracy{0.0};
    size_t update_count{0};
    double elapsed_ms{0.0};
};

/**
 * @brief Configuration parameters for an experimental training run.
 */
struct TrainingConfig {
    size_t num_epochs{200};
    bool shuffle{true};
    unsigned int shuffle_seed{42};
    double l2_lambda{0.0};
    bool is_sgd{false}; // If true: updates per sample (SGD); if false: updates per epoch (Batch GD)
};

/**
 * @brief Comprehensive training engine and history recorder.
 */
class Trainer {
public:
    static double compute_accuracy(const Tensor& Y_pred, const Tensor& Y_true, double threshold = 0.5);

    /// Train MLP given training data, optional validation data, optimizer, and configuration
    static std::vector<EpochMetrics> train(
        MultilayerPerceptron& mlp,
        Optimizer& optimizer,
        const DataSplit& train_data,
        const DataSplit* val_data,
        const TrainingConfig& config
    );

    /// Save training history to CSV
    static void export_history_csv(const std::vector<EpochMetrics>& history, const std::string& filepath);
};

} // namespace roadguard::fundamentals
