#include "roadguard/fundamentals/competitive.hpp"
#include <stdexcept>
#include <cmath>
#include <random>

namespace roadguard::fundamentals {

CompetitiveLearning::CompetitiveLearning(size_t num_prototypes, size_t feature_dim, double learning_rate)
    : num_prototypes_(num_prototypes), feature_dim_(feature_dim), lr_(learning_rate),
      prototypes_({num_prototypes, feature_dim}, 0.0) {
    if (num_prototypes == 0 || feature_dim == 0) {
        throw std::invalid_argument("CompetitiveLearning: dimensions must be positive.");
    }
    if (learning_rate <= 0.0) {
        throw std::invalid_argument("CompetitiveLearning: learning_rate must be positive.");
    }
}

void CompetitiveLearning::set_learning_rate(double lr) {
    if (lr <= 0.0) {
        throw std::invalid_argument("CompetitiveLearning: learning_rate must be positive.");
    }
    lr_ = lr;
}

void CompetitiveLearning::set_prototypes(const Tensor& prototypes) {
    if (prototypes.shape() != prototypes_.shape()) {
        throw std::invalid_argument("CompetitiveLearning::set_prototypes: shape mismatch.");
    }
    prototypes_ = prototypes;
}

void CompetitiveLearning::initialize_prototypes(unsigned int seed, double scale) {
    std::mt19937 gen(seed);
    std::uniform_real_distribution<double> dist(-scale, scale);

    for (size_t i = 0; i < prototypes_.size(); ++i) {
        prototypes_[i] = dist(gen);
    }
}

double CompetitiveLearning::distance_to_prototype(const Tensor& x, size_t k) const {
    if (x.size() != feature_dim_) {
        throw std::invalid_argument("CompetitiveLearning::distance_to_prototype: feature dimension mismatch.");
    }
    if (k >= num_prototypes_) {
        throw std::out_of_range("CompetitiveLearning::distance_to_prototype: prototype index out of range.");
    }

    double sum_sq = 0.0;
    for (size_t j = 0; j < feature_dim_; ++j) {
        double diff = x[j] - prototypes_.at({k, j});
        sum_sq += diff * diff;
    }
    return std::sqrt(sum_sq);
}

size_t CompetitiveLearning::find_winner(const Tensor& x) const {
    double min_dist = 1e12;
    size_t winner = 0;

    for (size_t k = 0; k < num_prototypes_; ++k) {
        double d = distance_to_prototype(x, k);
        if (d < min_dist) {
            min_dist = d;
            winner = k;
        }
    }
    return winner;
}

CompetitiveStepRecord CompetitiveLearning::train_step(const Tensor& x, size_t step_idx) {
    size_t winner = find_winner(x);
    double min_d = distance_to_prototype(x, winner);

    // Winner-Take-All update: ONLY update prototype winner
    for (size_t j = 0; j < feature_dim_; ++j) {
        double diff = x[j] - prototypes_.at({winner, j});
        prototypes_.at({winner, j}) += lr_ * diff;
    }

    std::vector<double> pt(x.data().begin(), x.data().end());
    std::vector<std::vector<double>> proto_positions(num_prototypes_, std::vector<double>(feature_dim_));
    for (size_t k = 0; k < num_prototypes_; ++k) {
        for (size_t j = 0; j < feature_dim_; ++j) {
            proto_positions[k][j] = prototypes_.at({k, j});
        }
    }

    return CompetitiveStepRecord{step_idx, winner, min_d, pt, proto_positions};
}

std::vector<CompetitiveStepRecord> CompetitiveLearning::train(const Tensor& X, size_t epochs) {
    if (X.shape().size() != 2 || X.shape()[1] != feature_dim_) {
        throw std::invalid_argument("CompetitiveLearning::train: input X must have shape [N, feature_dim].");
    }

    size_t n_samples = X.shape()[0];
    std::vector<CompetitiveStepRecord> records;
    records.reserve(epochs * n_samples);
    size_t step = 0;

    for (size_t ep = 0; ep < epochs; ++ep) {
        for (size_t i = 0; i < n_samples; ++i) {
            Tensor x_sample({feature_dim_}, 0.0);
            for (size_t j = 0; j < feature_dim_; ++j) {
                x_sample[j] = X.at({i, j});
            }
            records.push_back(train_step(x_sample, ++step));
        }
    }
    return records;
}

std::vector<size_t> CompetitiveLearning::predict_cluster_assignments(const Tensor& X) const {
    if (X.shape().size() != 2 || X.shape()[1] != feature_dim_) {
        throw std::invalid_argument("CompetitiveLearning::predict_cluster_assignments: shape mismatch.");
    }
    size_t n_samples = X.shape()[0];
    std::vector<size_t> assignments(n_samples);

    for (size_t i = 0; i < n_samples; ++i) {
        Tensor x_sample({feature_dim_}, 0.0);
        for (size_t j = 0; j < feature_dim_; ++j) {
            x_sample[j] = X.at({i, j});
        }
        assignments[i] = find_winner(x_sample);
    }
    return assignments;
}

double CompetitiveLearning::compute_quantization_error(const Tensor& X) const {
    size_t n_samples = X.shape()[0];
    if (n_samples == 0) return 0.0;

    double total_err = 0.0;
    for (size_t i = 0; i < n_samples; ++i) {
        Tensor x_sample({feature_dim_}, 0.0);
        for (size_t j = 0; j < feature_dim_; ++j) {
            x_sample[j] = X.at({i, j});
        }
        size_t winner = find_winner(x_sample);
        double d = distance_to_prototype(x_sample, winner);
        total_err += d * d;
    }
    return total_err / static_cast<double>(n_samples);
}

} // namespace roadguard::fundamentals
