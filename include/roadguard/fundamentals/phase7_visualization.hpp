#pragma once

#include "roadguard/fundamentals/hebbian.hpp"
#include "roadguard/fundamentals/competitive.hpp"
#include "roadguard/fundamentals/error_correction.hpp"
#include "roadguard/fundamentals/energy_model.hpp"
#include <string>
#include <vector>

namespace roadguard::fundamentals {

/**
 * @brief Standalone C++ vector graphics (SVG) visualization generator for Phase 7.
 */
class Phase7Visualizer {
public:
    /// Unconstrained Hebbian weight growth trajectory
    static void render_hebbian_growth(
        const std::string& filepath,
        const std::vector<HebbianStepRecord>& records
    );

    /// Side-by-side weight norm trajectory: Basic Hebbian (explosion) vs Oja's rule (stabilized to 1.0)
    static void render_hebbian_vs_oja(
        const std::string& filepath,
        const std::vector<HebbianStepRecord>& hebbian_records,
        const std::vector<HebbianStepRecord>& oja_records
    );

    /// 2D Competitive learning prototype movement and cluster assignments
    static void render_competitive_clusters(
        const std::string& filepath,
        const Tensor& data_points,
        const std::vector<size_t>& assignments,
        const std::vector<CompetitiveStepRecord>& trajectory,
        const Tensor& final_prototypes
    );

    /// Error-correction learning error count and accuracy curve
    static void render_error_correction_curve(
        const std::string& filepath,
        const std::vector<ErrorCorrectionEpochRecord>& records
    );

    /// Energy-based model Lyapunov energy trajectory: E(t)
    static void render_energy_trajectory(
        const std::string& filepath,
        const std::vector<EnergyStepRecord>& trajectory
    );

    /// Comprehensive conceptual comparison table of classical and modern learning paradigms
    static void render_comparison_table(
        const std::string& filepath
    );
};

} // namespace roadguard::fundamentals
