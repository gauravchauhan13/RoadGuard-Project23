#pragma once

#include "roadguard/core/domain_types.hpp"
#include "roadguard/vision/onnx_runtime_engine.hpp"
#include "roadguard/vision/image_io.hpp"

#include <string>
#include <vector>
#include <memory>

namespace roadguard::vision {

/**
 * @brief Configuration parameters for the frozen RoadGuard-E08 detection engine.
 */
struct E08Config {
    std::string e01_model_path{"models/deployment/detection/e01_best.onnx"};
    std::string e07_model_path{"models/deployment/detection/e07_r1_best.onnx"};
    
    int e01_imgsz{640};
    int e07_imgsz{960};

    // Frozen router parameters
    double delta_d40_threshold{0.050}; // If delta_D40_max > 0.050 -> E07-R1, else E01

    // Operational post-processing
    double raw_conf_threshold{0.001};   // Raw confidence for delta calculation
    double operational_conf_threshold{0.25}; // Minimum detection confidence for reporting
    double nms_iou_threshold{0.70};     // Non-Maximum Suppression IoU
    int max_detections{300};
};

/**
 * @brief Frozen RoadGuard E08 Dual-Specialist Detection Adapter.
 * 
 * Executes Specialist E01 (YOLOv8n @ 640px) and Specialist E07-R1 (YOLO11n @ 960px),
 * evaluates the frozen router rule delta_D40_max > 0.050, performs NMS, and scales
 * detections to original image pixel coordinates.
 */
class E08DetectionAdapter {
public:
    explicit E08DetectionAdapter(E08Config config = {});
    ~E08DetectionAdapter();

    /// Initialize both specialist models
    bool initialize();

    /// Check if models are loaded and ready
    [[nodiscard]] bool is_ready() const noexcept;

    /// Detect road defects in an RGB image buffer
    [[nodiscard]] std::vector<core::DetectionResult> detect(
        const ImageBuffer& image,
        std::string* out_selected_specialist = nullptr,
        double* out_delta_d40 = nullptr,
        double conf_threshold = -1.0
    );

    /// Compute Intersection over Union between two bounding boxes
    static double compute_iou(const core::BoundingBox& a, const core::BoundingBox& b) noexcept;

    /// Apply Non-Maximum Suppression on raw detection candidates
    static std::vector<core::DetectionResult> apply_nms(
        std::vector<core::DetectionResult>& candidates,
        double iou_threshold,
        int max_det
    );

    [[nodiscard]] const E08Config& config() const noexcept { return config_; }

private:
    E08Config config_;
    std::unique_ptr<OnnxRuntimeEngine> engine_e01_;
    std::unique_ptr<OnnxRuntimeEngine> engine_e07_;
    bool initialized_{false};

    /// Parse raw YOLO output tensor [1, 8, num_anchors]
    std::vector<core::DetectionResult> decode_yolo_output(
        const std::vector<float>& raw_output,
        int64_t num_anchors,
        const LetterboxTransform& transform,
        double conf_threshold,
        const std::string& specialist_name
    );
};

} // namespace roadguard::vision
