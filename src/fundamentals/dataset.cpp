#include "roadguard/fundamentals/dataset.hpp"
#include <random>
#include <cmath>
#include <numeric>
#include <algorithm>
#include <numbers>

namespace roadguard::fundamentals {

DataSplit TwoMoonsDataset::generate(size_t num_samples, double noise, unsigned int seed) {
    if (num_samples < 2) {
        throw std::invalid_argument("TwoMoonsDataset: num_samples must be at least 2.");
    }

    size_t n_out = num_samples / 2;
    size_t n_in = num_samples - n_out;

    Tensor X({num_samples, 2}, 0.0);
    Tensor Y({num_samples, 1}, 0.0);

    std::mt19937 gen(seed);
    std::normal_distribution<double> noise_dist(0.0, noise);

    const double pi = 3.14159265358979323846;

    // Upper moon (Class 0): outer circle top half
    for (size_t i = 0; i < n_out; ++i) {
        double theta = (static_cast<double>(i) / static_cast<double>(n_out > 1 ? n_out - 1 : 1)) * pi;
        double x_val = std::cos(theta) + noise_dist(gen);
        double y_val = std::sin(theta) + noise_dist(gen);

        X.at({i, 0}) = x_val;
        X.at({i, 1}) = y_val;
        Y.at({i, 0}) = 0.0;
    }

    // Lower moon (Class 1): inner circle bottom half, shifted by (1.0 - cos, 0.5 - sin)
    for (size_t i = 0; i < n_in; ++i) {
        size_t idx = n_out + i;
        double theta = (static_cast<double>(i) / static_cast<double>(n_in > 1 ? n_in - 1 : 1)) * pi;
        double x_val = 1.0 - std::cos(theta) + noise_dist(gen);
        double y_val = 1.0 - std::sin(theta) - 0.5 + noise_dist(gen);

        X.at({idx, 0}) = x_val;
        X.at({idx, 1}) = y_val;
        Y.at({idx, 0}) = 1.0;
    }

    return DataSplit{X, Y};
}

DatasetPartition partition_dataset(const DataSplit& data,
                                   double train_ratio,
                                   double val_ratio,
                                   double test_ratio,
                                   unsigned int split_seed) {
    double sum = train_ratio + val_ratio + test_ratio;
    if (std::abs(sum - 1.0) > 1e-4) {
        throw std::invalid_argument("partition_dataset: split ratios must sum to 1.0 (got " + std::to_string(sum) + ").");
    }

    size_t total = data.num_samples();
    if (total == 0) {
        throw std::invalid_argument("partition_dataset: input dataset is empty.");
    }

    std::vector<size_t> indices(total);
    std::iota(indices.begin(), indices.end(), 0);

    std::mt19937 gen(split_seed);
    std::shuffle(indices.begin(), indices.end(), gen);

    size_t n_train = static_cast<size_t>(std::round(train_ratio * static_cast<double>(total)));
    size_t n_val = static_cast<size_t>(std::round(val_ratio * static_cast<double>(total)));
    if (n_train + n_val > total) {
        n_val = total - n_train;
    }
    size_t n_test = total - n_train - n_val;

    size_t n_feat = data.num_features();
    size_t n_targ = data.num_targets();

    DataSplit train{Tensor({n_train, n_feat}, 0.0), Tensor({n_train, n_targ}, 0.0)};
    DataSplit val{Tensor({n_val, n_feat}, 0.0), Tensor({n_val, n_targ}, 0.0)};
    DataSplit test{Tensor({n_test, n_feat}, 0.0), Tensor({n_test, n_targ}, 0.0)};

    // Populate Train
    for (size_t i = 0; i < n_train; ++i) {
        size_t src_idx = indices[i];
        for (size_t f = 0; f < n_feat; ++f) {
            train.X.at({i, f}) = data.X.at({src_idx, f});
        }
        for (size_t t = 0; t < n_targ; ++t) {
            train.Y.at({i, t}) = data.Y.at({src_idx, t});
        }
    }

    // Populate Validation
    for (size_t i = 0; i < n_val; ++i) {
        size_t src_idx = indices[n_train + i];
        for (size_t f = 0; f < n_feat; ++f) {
            val.X.at({i, f}) = data.X.at({src_idx, f});
        }
        for (size_t t = 0; t < n_targ; ++t) {
            val.Y.at({i, t}) = data.Y.at({src_idx, t});
        }
    }

    // Populate Test
    for (size_t i = 0; i < n_test; ++i) {
        size_t src_idx = indices[n_train + n_val + i];
        for (size_t f = 0; f < n_feat; ++f) {
            test.X.at({i, f}) = data.X.at({src_idx, f});
        }
        for (size_t t = 0; t < n_targ; ++t) {
            test.Y.at({i, t}) = data.Y.at({src_idx, t});
        }
    }

    return DatasetPartition{train, val, test};
}

void StandardScaler::fit(const Tensor& X_train) {
    if (X_train.shape().size() != 2) {
        throw std::invalid_argument("StandardScaler::fit: requires 2D tensor (samples x features).");
    }

    size_t n_samples = X_train.shape()[0];
    size_t n_features = X_train.shape()[1];

    if (n_samples == 0) {
        throw std::invalid_argument("StandardScaler::fit: training tensor has 0 samples.");
    }

    mean_ = Tensor({1, n_features}, 0.0);
    std_ = Tensor({1, n_features}, 0.0);

    // Compute mean
    for (size_t j = 0; j < n_features; ++j) {
        double sum = 0.0;
        for (size_t i = 0; i < n_samples; ++i) {
            sum += X_train.at({i, j});
        }
        mean_.at({0, j}) = sum / static_cast<double>(n_samples);
    }

    // Compute sample standard deviation
    for (size_t j = 0; j < n_features; ++j) {
        double sum_sq_diff = 0.0;
        double m = mean_.at({0, j});
        for (size_t i = 0; i < n_samples; ++i) {
            double diff = X_train.at({i, j}) - m;
            sum_sq_diff += diff * diff;
        }
        double variance = sum_sq_diff / static_cast<double>(n_samples > 1 ? n_samples - 1 : 1);
        std_.at({0, j}) = std::sqrt(variance);
    }

    is_fitted_ = true;
}

Tensor StandardScaler::transform(const Tensor& X) const {
    if (!is_fitted_) {
        throw std::runtime_error("StandardScaler::transform: scaler has not been fitted.");
    }
    if (X.shape().size() != 2 || X.shape()[1] != mean_.shape()[1]) {
        throw std::invalid_argument("StandardScaler::transform: feature dimension mismatch.");
    }

    size_t n_samples = X.shape()[0];
    size_t n_features = X.shape()[1];
    Tensor X_scaled({n_samples, n_features}, 0.0);

    for (size_t i = 0; i < n_samples; ++i) {
        for (size_t j = 0; j < n_features; ++j) {
            double m = mean_.at({0, j});
            double s = std_.at({0, j});
            X_scaled.at({i, j}) = (X.at({i, j}) - m) / (s + epsilon_);
        }
    }

    return X_scaled;
}

Tensor StandardScaler::fit_transform(const Tensor& X_train) {
    fit(X_train);
    return transform(X_train);
}

} // namespace roadguard::fundamentals
