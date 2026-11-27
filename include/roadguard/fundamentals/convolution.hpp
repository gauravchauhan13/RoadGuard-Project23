#pragma once

#include "roadguard/fundamentals/tensor.hpp"
#include <vector>
#include <string>

namespace roadguard::fundamentals {

/**
 * @brief Configuration parameters for 2D spatial convolution.
 */
struct Conv2DConfig {
    size_t stride_h{1};
    size_t stride_w{1};
    size_t pad_h{0};
    size_t pad_w{0};
};

/**
 * @brief Step record detailing the exact numerical multiply-accumulate computation
 * for a single output feature pixel.
 */
struct Conv2DStepRecord {
    size_t out_r{0};
    size_t out_c{0};
    double mac_sum{0.0};
    std::vector<double> input_patch;
    std::vector<double> kernel_weights;
    std::vector<double> element_products;
};

/**
 * @brief 2D Spatial Convolution Operator.
 * 
 * Computes:
 *   Output[r, c] = sum_{kr=0}^{Kh-1} sum_{kc=0}^{Kw-1} Input[r*S_h + kr - P_h, c*S_w + kc - P_w] * Kernel[kr, kc]
 * 
 * Supports exact numerical step tracing to transparently explain convolution operations.
 */
class Conv2D {
public:
    static Tensor forward(
        const Tensor& input,
        const Tensor& kernel,
        const Conv2DConfig& config = Conv2DConfig{},
        std::vector<Conv2DStepRecord>* trace = nullptr
    );

    /// Helper to apply zero-padding to a 2D tensor
    static Tensor apply_padding(const Tensor& input, size_t pad_h, size_t pad_w);
};

/**
 * @brief Configuration parameters for 3D volumetric / spatiotemporal convolution.
 */
struct Conv3DConfig {
    size_t stride_d{1};
    size_t stride_h{1};
    size_t stride_w{1};
    size_t pad_d{0};
    size_t pad_h{0};
    size_t pad_w{0};
};

/**
 * @brief Step record for a 3D volumetric convolution output voxel.
 */
struct Conv3DStepRecord {
    size_t out_d{0};
    size_t out_r{0};
    size_t out_c{0};
    double mac_sum{0.0};
};

/**
 * @brief 3D Volumetric / Spatiotemporal Convolution Operator.
 * 
 * ARCHITECTURAL CLARIFICATION:
 * - 2D multi-channel convolution (e.g. RGB Conv2D) slides across 2 spatial dimensions (H, W).
 *   Its kernel has 3D shape [C, Kh, Kw] where channel depth matches input C, collapsing to a 2D map.
 * - TRUE 3D convolution (Conv3D) slides across THREE dimensions (D, H, W) such as video temporal
 *   sequences or 3D LiDAR voxel grids, producing a 3D volumetric output map.
 */
class Conv3D {
public:
    static Tensor forward(
        const Tensor& input,
        const Tensor& kernel,
        const Conv3DConfig& config = Conv3DConfig{},
        std::vector<Conv3DStepRecord>* trace = nullptr
    );
};

} // namespace roadguard::fundamentals
