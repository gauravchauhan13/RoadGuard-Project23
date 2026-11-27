#pragma once

#include "roadguard/fundamentals/training.hpp"
#include <string>
#include <vector>
#include <map>

namespace roadguard::fundamentals {

/**
 * @brief Standalone C++ vector graphics (SVG) visualization generator for Phase 6.
 * 
 * Generates standards-compliant SVG charts directly from C++ with zero external dependencies.
 */
class Phase6Visualizer {
public:
    /// Multi-series loss/accuracy curves for optimizer comparison (Batch GD, SGD, Momentum, Nesterov)
    static void render_optimizer_comparison(
        const std::string& filepath,
        const std::map<std::string, std::vector<EpochMetrics>>& histories
    );

    /// Comparison curves for initialization strategies (Zero, SmallRandom, XavierGlorot)
    static void render_initialization_comparison(
        const std::string& filepath,
        const std::map<std::string, std::vector<EpochMetrics>>& histories
    );

    /// Comparison curves for normalization (Raw vs StandardScaler)
    static void render_normalization_comparison(
        const std::string& filepath,
        const std::map<std::string, std::vector<EpochMetrics>>& histories
    );

    /// Comparison curves for regularization (No Reg vs L2 Regularization)
    static void render_regularization_comparison(
        const std::string& filepath,
        const std::map<std::string, std::vector<EpochMetrics>>& histories
    );

    /// Comparison curves for feature augmentation (No Aug vs Feature Jitter)
    static void render_augmentation_comparison(
        const std::string& filepath,
        const std::map<std::string, std::vector<EpochMetrics>>& histories
    );

    /// Overfitting train vs validation loss divergence curves
    static void render_overfitting_curves(
        const std::string& filepath,
        const std::vector<EpochMetrics>& history
    );

    /// Generalization comparison bar chart (Train vs Validation vs Test)
    static void render_generalization_summary(
        const std::string& filepath,
        double train_acc, double val_acc, double test_acc,
        double train_loss, double val_loss, double test_loss
    );
};

} // namespace roadguard::fundamentals
