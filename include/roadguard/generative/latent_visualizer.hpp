#pragma once

#include "roadguard/generative/vae.hpp"
#include <string>
#include <vector>

namespace roadguard::generative {

/// Visualization utilities for VAE latent space and synthetic generations
class LatentVisualizer {
public:
    /// Export 2D latent scatter plot colored by distress class (D00, D10, D20, D40)
    static bool export_latent_scatter_svg(
        const std::string& svg_path,
        const std::vector<LatentPoint>& points,
        const std::string& title = "Project 23 — VAE 2D Latent Organization (P23-VAE-01)"
    );

    /// Export 2D latent manifold traversal grid over [-range, +range] x [-range, +range]
    static bool export_manifold_traversal_svg(
        const std::string& svg_path,
        const VariationalAutoencoder& vae,
        int grid_size = 15,
        double z_range = 2.0
    );

    /// Export grid of synthetic defect samples decoded from prior z ~ N(0, I)
    static bool export_synthetic_grid_svg(
        const std::string& svg_path,
        const std::vector<std::vector<double>>& samples,
        int cols = 5,
        const std::string& title = "P23-VAE-01 Synthetic Defect Augmentation Samples"
    );

    /// Export raw grayscale patch as portable graymap (.pgm)
    static bool export_patch_pgm(
        const std::string& pgm_path,
        const std::vector<double>& pixels,
        size_t width = 32,
        size_t height = 32
    );

    /// Compute silhouette score on 2D latent space with class labels
    static double compute_silhouette_score(const std::vector<LatentPoint>& points);
};

} // namespace roadguard::generative
