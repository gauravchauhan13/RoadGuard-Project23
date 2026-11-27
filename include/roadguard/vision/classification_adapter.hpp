#pragma once

#include "roadguard/core/domain_types.hpp"
#include "roadguard/vision/image_io.hpp"

#include <string>
#include <vector>
#include <memory>

namespace roadguard::vision {

class OnnxRuntimeEngine;

/**
 * @brief Classification adapter for the secondary distress classifier (GoogLeNet).
 * 
 * Evaluates candidate defect ROIs with the frozen P23-CLS-02 GoogLeNet ONNX model.
 * Provides graceful fallback with explicit warning if the deployment weights cannot load.
 */
class ClassificationAdapter {
public:
    explicit ClassificationAdapter(std::string model_path = "models/deployment/classification/p23_cls_02_googlenet.onnx");
    ~ClassificationAdapter();

    ClassificationAdapter(const ClassificationAdapter&) = delete;
    ClassificationAdapter& operator=(const ClassificationAdapter&) = delete;
    ClassificationAdapter(ClassificationAdapter&&) noexcept;
    ClassificationAdapter& operator=(ClassificationAdapter&&) noexcept;

    /// Initialize the ONNX Runtime session
    bool initialize();

    /// Check if deployment weights are loaded and ready
    [[nodiscard]] bool is_available() const noexcept;

    /// Classify a cropped damage patch
    [[nodiscard]] core::ClassificationResult classify_roi(
        const ImageBuffer& roi,
        core::DamageClass detector_class,
        double detector_confidence
    );

    /// Get configured model path
    [[nodiscard]] const std::string& model_path() const noexcept { return model_path_; }

private:
    std::string model_path_;
    std::unique_ptr<OnnxRuntimeEngine> engine_;
    bool is_available_{false};
};

} // namespace roadguard::vision
