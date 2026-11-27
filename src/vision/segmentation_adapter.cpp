#include "roadguard/vision/segmentation_adapter.hpp"
#include "roadguard/vision/onnx_runtime_engine.hpp"

#include <filesystem>
#include <iostream>
#include <cmath>
#include <algorithm>

namespace fs = std::filesystem;

namespace roadguard::vision {

SegmentationAdapter::SegmentationAdapter(std::string model_path)
    : model_path_(std::move(model_path)),
      engine_(std::make_unique<OnnxRuntimeEngine>()) {
    initialize();
}

SegmentationAdapter::~SegmentationAdapter() = default;

SegmentationAdapter::SegmentationAdapter(SegmentationAdapter&&) noexcept = default;
SegmentationAdapter& SegmentationAdapter::operator=(SegmentationAdapter&&) noexcept = default;

bool SegmentationAdapter::initialize() {
    std::string path_to_load = model_path_;
    if (!fs::exists(path_to_load)) {
        fs::path curr = fs::current_path();
        for (int i = 0; i < 6; ++i) {
            if (fs::exists(curr / model_path_)) {
                path_to_load = (curr / model_path_).string();
                break;
            }
            if (!curr.has_parent_path() || curr == curr.parent_path()) break;
            curr = curr.parent_path();
        }
    }

    if (!fs::exists(path_to_load)) {
        is_available_ = false;
        return false;
    }

    try {
        is_available_ = engine_->load_model(path_to_load, 2);
    } catch (const std::exception& e) {
        std::cerr << "[SegmentationAdapter] Exception loading U-Net model: " << e.what() << "\n";
        is_available_ = false;
    }
    return is_available_;
}

bool SegmentationAdapter::is_available() const noexcept {
    return is_available_ && engine_ && engine_->is_loaded();
}

double SegmentationAdapter::compute_defect_density(
    uint32_t affected_pixels,
    uint32_t roi_pixels
) noexcept {
    if (roi_pixels == 0) return 0.0;
    return static_cast<double>(affected_pixels) / static_cast<double>(roi_pixels);
}

core::SegmentationResult SegmentationAdapter::segment_roi(
    const ImageBuffer& roi,
    const core::BoundingBox& bbox,
    core::DamageClass damage_class
) {
    core::SegmentationResult result;
    result.frozen_threshold = FROZEN_THRESHOLD; // Strictly locked at 0.5
    result.model_identity = "P23-SEG-01 (U-Net)";

    uint32_t roi_pixels = static_cast<uint32_t>(std::max(1.0, std::round(bbox.area())));
    result.roi_total_pixels = roi_pixels;

    // Scientific Boundary: P23-SEG-01 U-Net is trained on DeepCrack linear surface cracking,
    // NOT 3D volumetric pothole cavities. Potholes must NEVER undergo crack segmentation.
    if (damage_class == core::DamageClass::D40) {
        result.available = true;
        result.status = core::SegmentationStatus::NOT_APPLICABLE_POTHOLE;
        result.affected_pixels = 0;
        result.affected_area_ratio = 0.0;
        result.note = "DeepCrack U-Net crack segmentation not applicable to 3D pothole structural cavity; geometric footprint proxy used.";
        return result;
    }

    if (!is_available()) {
        result.available = false;
        result.status = core::SegmentationStatus::INFERENCE_FAILED;
        result.affected_area_ratio = 0.05;
        result.affected_pixels = static_cast<uint32_t>(std::max(1u, static_cast<uint32_t>(std::round(roi_pixels * 0.05))));
        result.note = "U-Net ONNX engine unavailable; fallback geometric estimation applied.";
        return result;
    }

    if (!roi.is_valid()) {
        result.available = false;
        result.status = core::SegmentationStatus::INVALID_ROI;
        result.affected_area_ratio = 0.0;
        result.affected_pixels = 0;
        result.note = "Invalid ROI image dimensions; segmentation skipped.";
        return result;
    }

    try {
        // Preprocess to 544x384 (WxH) RGB NCHW with ImageNet mean/std
        const int input_w = 544;
        const int input_h = 384;
        const std::vector<float> mean = {0.485f, 0.456f, 0.406f};
        const std::vector<float> std = {0.229f, 0.224f, 0.225f};
        std::vector<float> tensor = ImageIO::resize_normalize_nchw(roi, input_w, input_h, mean, std);

        std::vector<int64_t> in_shape = {1, 3, input_h, input_w};
        std::vector<float> logits = engine_->run(tensor, in_shape);

        const size_t expected_size = static_cast<size_t>(input_w * input_h);
        if (logits.size() != expected_size) {
            result.available = false;
            result.status = core::SegmentationStatus::INFERENCE_FAILED;
            result.affected_area_ratio = 0.0;
            result.affected_pixels = 0;
            result.note = "Unexpected output dimension from U-Net model.";
            return result;
        }

        // Sigmoid and thresholding at exactly 0.5 (logit > 0.0)
        uint32_t fg_count = 0;
        for (float l : logits) {
            if (l > 0.0f) {
                ++fg_count;
            }
        }

        result.available = true;

        if (fg_count == 0) {
            // Strictly zero foreground pixels: ratio MUST be 0.0 and pixels MUST be 0
            result.affected_pixels = 0;
            result.affected_area_ratio = 0.0;
            if (damage_class == core::DamageClass::D40) {
                result.status = core::SegmentationStatus::NOT_APPLICABLE_POTHOLE;
                result.note = "U-Net produced zero crack foreground; crack boundary mask not applicable for 3D pothole structural cavity.";
            } else {
                result.status = core::SegmentationStatus::EMPTY_MASK;
                result.note = "U-Net produced zero crack foreground pixels at frozen threshold 0.5.";
            }
            return result;
        }

        // Positive foreground detected
        double ratio = static_cast<double>(fg_count) / static_cast<double>(expected_size);
        uint32_t px = static_cast<uint32_t>(std::max(1.0, std::round(roi_pixels * ratio)));

        result.status = core::SegmentationStatus::VALID;
        result.affected_area_ratio = ratio;
        result.affected_pixels = px;
        result.note = "Active U-Net ONNX boundary inference at frozen threshold 0.5.";
        return result;

    } catch (const std::exception& e) {
        std::cerr << "[SegmentationAdapter] Inference exception: " << e.what() << "\n";
        result.available = false;
        result.status = core::SegmentationStatus::INFERENCE_FAILED;
        result.affected_area_ratio = 0.0;
        result.affected_pixels = 0;
        result.note = std::string("Runtime inference failure: ") + e.what();
        return result;
    }
}

} // namespace roadguard::vision
