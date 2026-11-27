#include "roadguard/fundamentals/augmentation.hpp"
#include <random>
#include <stdexcept>

namespace roadguard::fundamentals {

FeatureAugmenter::FeatureAugmenter(double jitter_std, double prob, unsigned int seed)
    : jitter_std_(jitter_std), prob_(prob), seed_(seed) {
    if (jitter_std < 0.0) {
        throw std::invalid_argument("FeatureAugmenter: jitter_std must be non-negative.");
    }
    if (prob < 0.0 || prob > 1.0) {
        throw std::invalid_argument("FeatureAugmenter: probability must be in [0, 1].");
    }
}

DataSplit FeatureAugmenter::augment_train(const DataSplit& train_data) const {
    if (jitter_std_ == 0.0 || prob_ == 0.0) {
        return train_data;
    }

    size_t n_samples = train_data.num_samples();
    size_t n_feat = train_data.num_features();

    Tensor X_aug = train_data.X;
    Tensor Y_aug = train_data.Y;

    std::mt19937 gen(seed_);
    std::uniform_real_distribution<double> coin(0.0, 1.0);
    std::normal_distribution<double> noise(0.0, jitter_std_);

    for (size_t i = 0; i < n_samples; ++i) {
        if (coin(gen) < prob_) {
            for (size_t j = 0; j < n_feat; ++j) {
                X_aug.at({i, j}) += noise(gen);
            }
        }
    }

    return DataSplit{X_aug, Y_aug};
}

} // namespace roadguard::fundamentals
