#pragma once

#include "roadguard/sequence/lstm_cell.hpp"
#include <string>
#include <vector>
#include <memory>

namespace roadguard::sequence {

/**
 * @brief Representation of a single longitudinal sliding window sample.
 */
struct SequenceWindow {
    std::string segment_id;
    std::string split;
    int window_index;
    std::vector<std::vector<double>> x; // T x D matrix (6 x 3)
    std::vector<double> y;             // H values (4 ground-truth normalized PCI values)
};

/**
 * @brief Comprehensive evaluation metrics for road deterioration forecasting.
 */
struct DeteriorationEvalMetrics {
    double normalized_mae{0.0};
    double pci_point_mae{0.0};      // normalized_mae * 100.0 (ASTM D6433 conceptual scale)
    double normalized_rmse{0.0};
    double pci_point_rmse{0.0};     // normalized_rmse * 100.0
    std::vector<double> per_horizon_mae_pci; // Size H (4 elements: +1, +2, +3, +4 periods)
    double max_error_pci{0.0};
    size_t total_windows{0};
};

/**
 * @brief Forward forecast prediction record for visualization and reporting.
 */
struct ForecastRecord {
    std::string segment_id;
    int window_index;
    std::vector<double> historical_pci; // T values (scaled 0-100)
    std::vector<double> ground_truth_y; // H values (scaled 0-100)
    std::vector<double> predicted_y;    // H values (scaled 0-100)
};

/**
 * @brief First-principles C++20 LSTM pavement deterioration forecasting network (P23-SEQ-01).
 * 
 * Ingests historical pavement observations and forecasts multi-step deterioration trajectories.
 */
class PavementDeteriorationLSTM {
public:
    PavementDeteriorationLSTM(
        size_t input_dim = 3,
        size_t hidden_dim = 16,
        size_t horizon = 4,
        unsigned int seed = 42
    );

    [[nodiscard]] size_t input_dim() const noexcept { return cell_.input_dim(); }
    [[nodiscard]] size_t hidden_dim() const noexcept { return cell_.hidden_dim(); }
    [[nodiscard]] size_t horizon() const noexcept { return horizon_; }
    [[nodiscard]] size_t total_parameter_count() const noexcept;

    /// Multi-step forecast forward pass for a single sequence (T x D)
    [[nodiscard]] std::vector<double> forward(
        const std::vector<std::vector<double>>& sequence,
        std::vector<LSTMStepCache>& sequence_cache
    ) const;

    /// Inference convenience method (without caching)
    [[nodiscard]] std::vector<double> predict(
        const std::vector<std::vector<double>>& sequence
    ) const;

    /// Train a single batch/epoch over dataset, returns average MSE loss
    double train_epoch(
        const std::vector<SequenceWindow>& train_set,
        double lr,
        size_t batch_size = 32
    );

    /// Compute detailed evaluation metrics
    [[nodiscard]] DeteriorationEvalMetrics evaluate(
        const std::vector<SequenceWindow>& dataset
    ) const;

    /// Generate forecast records for sample inspection
    [[nodiscard]] std::vector<ForecastRecord> generate_forecast_samples(
        const std::vector<SequenceWindow>& dataset,
        size_t max_samples = 10
    ) const;

    /// Export SVG trajectory plot comparing true deterioration with forecasts
    static bool export_trajectory_svg(
        const std::string& svg_path,
        const std::vector<ForecastRecord>& samples
    );

    /// Compute cryptographic SHA-256 fingerprint of current model parameters
    [[nodiscard]] std::string compute_model_checksum() const;

    /// Serialize model weights to structured JSON
    bool save_checkpoint(const std::string& filepath) const;

    /// Deserialize model weights from structured JSON
    bool load_checkpoint(const std::string& filepath);

    // Direct access to components for testing
    LSTMCell& cell() noexcept { return cell_; }
    const LSTMCell& cell() const noexcept { return cell_; }
    std::vector<double>& W_y() noexcept { return W_y_; }
    const std::vector<double>& W_y() const noexcept { return W_y_; }
    std::vector<double>& b_y() noexcept { return b_y_; }
    const std::vector<double>& b_y() const noexcept { return b_y_; }
    std::vector<double>& dW_y() noexcept { return dW_y_; }
    std::vector<double>& db_y() noexcept { return db_y_; }

    /// Static utility to load dataset CSV into sequence windows
    static std::vector<SequenceWindow> load_windows_from_csv(
        const std::string& csv_path,
        const std::string& split_filter = ""
    );

private:
    LSTMCell cell_;
    size_t horizon_;

    std::vector<double> W_y_;  // Output projection weights: horizon_ x hidden_dim_
    std::vector<double> b_y_;  // Output projection bias: horizon_

    std::vector<double> dW_y_; // Output projection gradients
    std::vector<double> db_y_;

    void init_projection(unsigned int seed);
};

} // namespace roadguard::sequence

