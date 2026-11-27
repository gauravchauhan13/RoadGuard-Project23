#pragma once

#include "roadguard/core/domain_types.hpp"
#include "roadguard/vision/e08_detection_adapter.hpp"
#include "roadguard/vision/classification_adapter.hpp"
#include "roadguard/vision/segmentation_adapter.hpp"
#include "roadguard/severity/severity_engine.hpp"
#include "roadguard/severity/urgency_engine.hpp"
#include "roadguard/vision/image_io.hpp"

#include <string>
#include <vector>
#include <memory>
#include <optional>

namespace roadguard::vision {

/**
 * @brief Runtime operational options for the RoadGuard pipeline.
 */
struct PipelineOptions {
    std::string output_directory{"outputs/phase10a"};
    bool save_annotated_image{true};
    bool save_json_report{true};
    bool save_csv_report{true};
    double confidence_threshold{0.20};
    bool enable_borderline_verification{true}; // RC2 Rule B (0.15 <= conf < 0.20 D40 verification)
    std::string device{"cpu"};
    std::optional<severity::RoadOperationalContext> operational_context;
};

/**
 * @brief Unified End-to-End RoadGuard Still-Image Assessment Pipeline.
 * 
 * Orchestrates:
 * Image Ingress -> E08 Detection -> ROI Extraction -> Classification ->
 * Segmentation -> Geometry Analysis -> Severity Scoring -> Urgency Ranking ->
 * Visual Annotation -> Structured JSON/CSV Export.
 */
class RoadGuardPipeline {
public:
    explicit RoadGuardPipeline(
        E08Config e08_config = {},
        std::string classification_model_path = "models/deployment/classification/p23_cls_02_googlenet.onnx",
        std::string segmentation_model_path = "models/deployment/segmentation/p23_seg_01_unet.onnx"
    );
    ~RoadGuardPipeline();

    /// Initialize models and internal engines
    bool initialize();

    /// Check if pipeline is initialized
    [[nodiscard]] bool is_ready() const noexcept;

    /// Execute complete end-to-end analysis on a still image file
    [[nodiscard]] core::ImageAnalysisResult analyze_image(
        const std::string& image_path,
        const PipelineOptions& options = {}
    );

    /// Application-level duplicate candidate consolidation (nested containment + IoU)
    [[nodiscard]] static std::vector<core::DetectionResult> consolidate_candidates(
        std::vector<core::DetectionResult> candidates,
        double containment_threshold = 0.80,
        double iou_threshold = 0.60
    );

    /// Geometric plausibility validation for borderline candidates (RC2 Rule B)
    [[nodiscard]] static bool evaluate_geometric_plausibility(
        const core::BoundingBox& bbox,
        int img_w,
        int img_h
    );

    /// Access underlying adapters
    [[nodiscard]] E08DetectionAdapter& detection_adapter() noexcept { return *detection_adapter_; }
    [[nodiscard]] ClassificationAdapter& classification_adapter() noexcept { return *classification_adapter_; }
    [[nodiscard]] SegmentationAdapter& segmentation_adapter() noexcept { return *segmentation_adapter_; }

private:
    std::unique_ptr<E08DetectionAdapter> detection_adapter_;
    std::unique_ptr<ClassificationAdapter> classification_adapter_;
    std::unique_ptr<SegmentationAdapter> segmentation_adapter_;
    bool initialized_{false};
};

} // namespace roadguard::vision
