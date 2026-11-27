#pragma once

#include "roadguard/fundamentals/dataset.hpp"

namespace roadguard::fundamentals {

/**
 * @brief Educational feature-space data augmentation.
 * 
 * Applies controlled Gaussian perturbation / jitter to continuous input features:
 *   x_{aug} = x + N(0, jitter_std^2)
 * 
 * CRITICAL SCIENTIFIC RULE:
 * Augmentation is applied exclusively to the TRAINING partition.
 * Validation and Test partitions must NEVER be augmented.
 */
class FeatureAugmenter {
public:
    explicit FeatureAugmenter(double jitter_std = 0.05, double prob = 0.5, unsigned int seed = 42);

    /// Generate an augmented copy of training features
    [[nodiscard]] DataSplit augment_train(const DataSplit& train_data) const;

    [[nodiscard]] double jitter_std() const noexcept { return jitter_std_; }
    [[nodiscard]] double probability() const noexcept { return prob_; }
    [[nodiscard]] unsigned int seed() const noexcept { return seed_; }

private:
    double jitter_std_{0.05};
    double prob_{0.5};
    unsigned int seed_{42};
};

} // namespace roadguard::fundamentals
