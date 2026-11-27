#pragma once

#include "roadguard/fundamentals/convolution.hpp"
#include "roadguard/fundamentals/instance_analysis.hpp"
#include <string>
#include <vector>

namespace roadguard::fundamentals {

/**
 * @brief Standalone C++ vector graphics (SVG) visualization generator for Phase 8.
 */
class Phase8Visualizer {
public:
    /// Visual demonstration of 2D convolution sliding window, element products, and output map
    static void render_2d_convolution(
        const std::string& filepath,
        const Tensor& input,
        const Tensor& kernel,
        const Tensor& output,
        const Conv2DStepRecord& sample_step
    );

    /// Visual demonstration of 3D volumetric convolution across depth slices
    static void render_3d_convolution(
        const std::string& filepath,
        const Tensor& input,
        const Tensor& kernel,
        const Tensor& output
    );

    /// Visual demonstration of instance-level bounding box spatial distribution and area profile
    static void render_instance_analysis(
        const std::string& filepath,
        const FrameInstanceSummary& summary,
        double image_width,
        double image_height
    );
};

} // namespace roadguard::fundamentals
