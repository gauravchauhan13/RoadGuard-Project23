#include "roadguard/fundamentals/training.hpp"
#include "roadguard/fundamentals/loss.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <random>
#include <numeric>
#include <algorithm>

namespace roadguard::fundamentals {

double Trainer::compute_accuracy(const Tensor& Y_pred, const Tensor& Y_true, double threshold) {
    if (Y_pred.shape() != Y_true.shape()) {
        throw std::invalid_argument("Trainer::compute_accuracy: shape mismatch.");
    }

    size_t n_samples = Y_pred.shape()[0];
    if (n_samples == 0) return 0.0;

    size_t correct = 0;
    for (size_t i = 0; i < n_samples; ++i) {
        double pred_val = Y_pred.at({i, 0});
        double true_val = Y_true.at({i, 0});

        int pred_class = (pred_val >= threshold) ? 1 : 0;
        int true_class = (true_val >= threshold) ? 1 : 0;

        if (pred_class == true_class) {
            correct++;
        }
    }

    return static_cast<double>(correct) / static_cast<double>(n_samples);
}

std::vector<EpochMetrics> Trainer::train(
    MultilayerPerceptron& mlp,
    Optimizer& optimizer,
    const DataSplit& train_data,
    const DataSplit* val_data,
    const TrainingConfig& config
) {
    std::vector<EpochMetrics> history;
    history.reserve(config.num_epochs);

    size_t n_train = train_data.num_samples();
    size_t n_features = train_data.num_features();
    size_t n_targets = train_data.num_targets();

    L2Regularization l2_reg(config.l2_lambda);
    size_t total_updates = 0;

    std::vector<size_t> indices(n_train);
    std::iota(indices.begin(), indices.end(), 0);
    std::mt19937 shuffle_gen(config.shuffle_seed);

    auto start_time = std::chrono::high_resolution_clock::now();

    for (size_t epoch = 1; epoch <= config.num_epochs; ++epoch) {
        if (config.is_sgd) {
            // True Stochastic Gradient Descent: update per sample
            if (config.shuffle) {
                std::shuffle(indices.begin(), indices.end(), shuffle_gen);
            }

            for (size_t i = 0; i < n_train; ++i) {
                size_t idx = indices[i];

                // Single sample tensors
                Tensor x_sample({1, n_features}, 0.0);
                Tensor y_sample({1, n_targets}, 0.0);
                for (size_t f = 0; f < n_features; ++f) {
                    x_sample.at({0, f}) = train_data.X.at({idx, f});
                }
                for (size_t t = 0; t < n_targets; ++t) {
                    y_sample.at({0, t}) = train_data.Y.at({idx, t});
                }

                Tensor y_hat = mlp.forward(x_sample);
                Tensor dL_dY = MeanSquaredError::gradient(y_hat, y_sample);
                mlp.backward(dL_dY);

                if (config.l2_lambda > 0.0) {
                    l2_reg.apply_gradient(mlp);
                }

                optimizer.step(mlp);
                total_updates++;
            }
        } else {
            // Batch Gradient Descent: update once per epoch using full training set
            Tensor y_hat = mlp.forward(train_data.X);
            Tensor dL_dY = MeanSquaredError::gradient(y_hat, train_data.Y);
            mlp.backward(dL_dY);

            if (config.l2_lambda > 0.0) {
                l2_reg.apply_gradient(mlp);
            }

            optimizer.step(mlp);
            total_updates++;
        }

        // Evaluate epoch metrics
        Tensor train_pred = mlp.forward(train_data.X);
        double train_mse = MeanSquaredError::forward(train_pred, train_data.Y);
        double train_reg = l2_reg.compute_loss(mlp);
        double train_loss = train_mse + train_reg;
        double train_acc = compute_accuracy(train_pred, train_data.Y);

        double val_loss = 0.0;
        double val_acc = 0.0;
        if (val_data != nullptr && val_data->num_samples() > 0) {
            Tensor val_pred = mlp.forward(val_data->X);
            double val_mse = MeanSquaredError::forward(val_pred, val_data->Y);
            val_loss = val_mse + train_reg;
            val_acc = compute_accuracy(val_pred, val_data->Y);
        }

        auto current_time = std::chrono::high_resolution_clock::now();
        double elapsed_ms = std::chrono::duration<double, std::milli>(current_time - start_time).count();

        history.push_back(EpochMetrics{
            epoch,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            total_updates,
            elapsed_ms
        });
    }

    return history;
}

void Trainer::export_history_csv(const std::vector<EpochMetrics>& history, const std::string& filepath) {
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) {
        throw std::runtime_error("Trainer::export_history_csv: unable to open file " + filepath);
    }

    ofs << "epoch,train_loss,train_accuracy,val_loss,val_accuracy,update_count,elapsed_ms\n";
    ofs << std::fixed << std::setprecision(6);
    for (const auto& m : history) {
        ofs << m.epoch << ","
            << m.train_loss << ","
            << m.train_accuracy << ","
            << m.val_loss << ","
            << m.val_accuracy << ","
            << m.update_count << ","
            << m.elapsed_ms << "\n";
    }
}

} // namespace roadguard::fundamentals
