#pragma once

#include "roadguard/fundamentals/tensor.hpp"
#include <vector>
#include <string>
#include <stdexcept>

namespace roadguard::fundamentals {

/**
 * @brief Holds feature matrix X (N x D) and label matrix Y (N x K).
 */
struct DataSplit {
    Tensor X;
    Tensor Y;

    [[nodiscard]] size_t num_samples() const noexcept { return X.shape().empty() ? 0 : X.shape()[0]; }
    [[nodiscard]] size_t num_features() const noexcept { return X.shape().size() > 1 ? X.shape()[1] : 0; }
    [[nodiscard]] size_t num_targets() const noexcept { return Y.shape().size() > 1 ? Y.shape()[1] : 0; }
};

/**
 * @brief Three-way isolated dataset partition: Train, Validation, and Test.
 */
struct DatasetPartition {
    DataSplit train;
    DataSplit val;
    DataSplit test;
};

/**
 * @brief Deterministic 2D synthetic Two-Moons dataset generator.
 * 
 * Generates two interleaving half-circle distributions with controllable noise
 * and exact seed reproducibility. Labeled 0 and 1.
 */
class TwoMoonsDataset {
public:
    static DataSplit generate(size_t num_samples = 300, double noise = 0.15, unsigned int seed = 42);
};

/**
 * @brief Deterministically partitions a dataset into isolated Train, Validation, and Test splits.
 */
DatasetPartition partition_dataset(const DataSplit& data,
                                   double train_ratio = 0.60,
                                   double val_ratio = 0.20,
                                   double test_ratio = 0.20,
                                   unsigned int split_seed = 12345);

/**
 * @brief Z-score standardization (normalizer).
 * 
 * Computes mean and standard deviation strictly on the TRAIN partition:
 *   x' = (x - mu_train) / (sigma_train + eps)
 * 
 * These statistics are frozen and applied to validation and test partitions,
 * strictly preventing data leakage.
 */
class StandardScaler {
public:
    StandardScaler() = default;

    /// Fit mean and standard deviation strictly on the training feature matrix
    void fit(const Tensor& X_train);

    /// Transform any feature matrix using the fitted training statistics
    [[nodiscard]] Tensor transform(const Tensor& X) const;

    /// Combined fit on training data and return of standardized training features
    [[nodiscard]] Tensor fit_transform(const Tensor& X_train);

    [[nodiscard]] bool is_fitted() const noexcept { return is_fitted_; }
    [[nodiscard]] const Tensor& mean() const noexcept { return mean_; }
    [[nodiscard]] const Tensor& std() const noexcept { return std_; }

private:
    bool is_fitted_{false};
    Tensor mean_;
    Tensor std_;
    double epsilon_{1e-8};
};

} // namespace roadguard::fundamentals
