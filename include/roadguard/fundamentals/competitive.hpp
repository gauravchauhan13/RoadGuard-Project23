#pragma once

#include "roadguard/fundamentals/tensor.hpp"
#include <vector>
#include <string>

namespace roadguard::fundamentals {

/**
 * @brief Step record for competitive learning inspection.
 */
struct CompetitiveStepRecord {
    size_t step{0};
    size_t winner_idx{0};
    double min_distance{0.0};
    std::vector<double> input_point;
    std::vector<std::vector<double>> prototype_positions;
};

/**
 * @brief Winner-Take-All (WTA) Competitive Learning Model.
 * 
 * Manages K prototype vectors in D-dimensional feature space.
 * 
 * Process:
 * 1. Calculate Euclidean distance from input x to each prototype m_k:
 *      d_k = ||x - m_k||_2
 * 2. Select winning prototype:
 *      c = argmin_k d_k
 * 3. Update WINNER ONLY (Winner-Take-All):
 *      m_c <- m_c + eta * (x - m_c)
 * 
 * Prototypes adaptively position themselves at the centroids of data clusters.
 */
class CompetitiveLearning {
public:
    CompetitiveLearning(size_t num_prototypes, size_t feature_dim, double learning_rate = 0.1);

    /// Initialize prototypes deterministically with seed or explicit positions
    void initialize_prototypes(unsigned int seed = 42, double scale = 1.0);
    void set_prototypes(const Tensor& prototypes);

    /// Compute index of winning prototype for a given input vector
    [[nodiscard]] size_t find_winner(const Tensor& x) const;

    /// Compute Euclidean distance between input x and prototype k
    [[nodiscard]] double distance_to_prototype(const Tensor& x, size_t k) const;

    /// Process a single input point: find winner and update winner prototype
    CompetitiveStepRecord train_step(const Tensor& x, size_t step_idx = 0);

    /// Train over a dataset across multiple epochs
    std::vector<CompetitiveStepRecord> train(const Tensor& X, size_t epochs = 20);

    /// Assign all samples in X to their nearest prototype
    [[nodiscard]] std::vector<size_t> predict_cluster_assignments(const Tensor& X) const;

    /// Compute total mean squared quantization error
    [[nodiscard]] double compute_quantization_error(const Tensor& X) const;

    // --- Accessors ---
    [[nodiscard]] const Tensor& prototypes() const noexcept { return prototypes_; }
    [[nodiscard]] size_t num_prototypes() const noexcept { return num_prototypes_; }
    [[nodiscard]] size_t feature_dim() const noexcept { return feature_dim_; }
    [[nodiscard]] double learning_rate() const noexcept { return lr_; }
    void set_learning_rate(double lr);

private:
    size_t num_prototypes_;
    size_t feature_dim_;
    double lr_{0.1};
    Tensor prototypes_; // Shape: [num_prototypes, feature_dim]
};

} // namespace roadguard::fundamentals
