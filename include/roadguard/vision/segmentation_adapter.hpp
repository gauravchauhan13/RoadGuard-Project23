#pragma once

#include "roadguard/core/domain_types.hpp"
#include "roadguard/vision/image_io.hpp"

#include <string>
#include <vector>
#include <memory>

namespace roadguard::vision {

class OnnxRuntimeEngine;

/**
 * @brief Segmentation adapter for the secondary defect boundary model (U-Net).
 * 
 * Evaluates candidate defect ROIs with the frozen P23-SEG-01 U-Net (ResNet-18) ONNX model.
 * Operates at the immutable frozen threshold of exactly 0.5.
 */
class SegmentationAdapter {
public:
    explicit SegmentationAdapter(std::string model_path = "models/deployment/segmentation/p23_seg_01_unet.onnx");
    ~SegmentationAdapter();

    SegmentationAdapter(const SegmentationAdapter&) = delete;
    SegmentationAdapter& operator=(const SegmentationAdapter&) = delete;
    SegmentationAdapter(SegmentationAdapter&&) noexcept;
    SegmentationAdapter& operator=(SegmentationAdapter&&) noexcept;

    /// Initialize the ONNX Runtime session
    bool initialize();

    /// Check if deployment weights are loaded and ready
    [[nodiscard]] bool is_available() const noexcept;

    /// Segment defect boundary on an ROI crop
    [[nodiscard]] core::SegmentationResult segment_roi(
        const ImageBuffer& roi,
        const core::BoundingBox& bbox,
        core::DamageClass damage_class
    );

    /// Compute image-space defect density
    static double compute_defect_density(
        uint32_t affected_pixels,
        uint32_t roi_pixels
    ) noexcept;

    /// Get configured model path
    [[nodiscard]] const std::string& model_path() const noexcept { return model_path_; }

private:
    std::string model_path_;
    std::unique_ptr<OnnxRuntimeEngine> engine_;
    bool is_available_{false};
    static constexpr double FROZEN_THRESHOLD = 0.5;
};

} // namespace roadguard::vision
