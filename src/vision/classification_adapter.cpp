#include "roadguard/vision/classification_adapter.hpp"
#include "roadguard/vision/onnx_runtime_engine.hpp"

#include <filesystem>
#include <iostream>
#include <cmath>
#include <algorithm>

namespace fs = std::filesystem;

namespace roadguard::vision {

ClassificationAdapter::ClassificationAdapter(std::string model_path)
    : model_path_(std::move(model_path)),
      engine_(std::make_unique<OnnxRuntimeEngine>()) {
    initialize();
}

ClassificationAdapter::~ClassificationAdapter() = default;

ClassificationAdapter::ClassificationAdapter(ClassificationAdapter&&) noexcept = default;
ClassificationAdapter& ClassificationAdapter::operator=(ClassificationAdapter&&) noexcept = default;

bool ClassificationAdapter::initialize() {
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
        std::cerr << "[ClassificationAdapter] Exception loading GoogLeNet model: " << e.what() << "\n";
        is_available_ = false;
    }
    return is_available_;
}

bool ClassificationAdapter::is_available() const noexcept {
    return is_available_ && engine_ && engine_->is_loaded();
}

core::ClassificationResult ClassificationAdapter::classify_roi(
    const ImageBuffer& roi,
    core::DamageClass detector_class,
    double detector_confidence
) {
    core::ClassificationResult result;
    result.model_identity = "P23-CLS-02 (GoogLeNet)";

    if (!is_available() || !roi.is_valid()) {
        result.available = false;
        result.predicted_class = detector_class;
        result.class_code = core::damage_class_to_string(detector_class);
        result.confidence = detector_confidence;
        result.note = "GoogLeNet model unavailable or invalid ROI; fallback to detector class.";
        
        result.class_probabilities.assign(4, 0.05);
        int idx = static_cast<int>(detector_class);
        if (idx >= 0 && idx < 4) {
            result.class_probabilities[idx] = detector_confidence;
        }
        return result;
    }

    try {
        // Preprocess to 224x224 RGB NCHW with ImageNet mean/std
        const std::vector<float> mean = {0.485f, 0.456f, 0.406f};
        const std::vector<float> std = {0.229f, 0.224f, 0.225f};
        std::vector<float> tensor = ImageIO::resize_normalize_nchw(roi, 224, 224, mean, std);

        std::vector<int64_t> in_shape = {1, 3, 224, 224};
        std::vector<float> logits = engine_->run(tensor, in_shape);

        if (logits.size() != 4) {
            result.available = false;
            result.predicted_class = detector_class;
            result.class_code = core::damage_class_to_string(detector_class);
            result.confidence = detector_confidence;
            result.note = "Unexpected output dimension from GoogLeNet model; fallback to detector class.";
            return result;
        }

        // Softmax
        float max_l = *std::max_element(logits.begin(), logits.end());
        std::vector<double> probs(4, 0.0);
        double sum_exp = 0.0;
        for (size_t i = 0; i < 4; ++i) {
            probs[i] = std::exp(static_cast<double>(logits[i] - max_l));
            sum_exp += probs[i];
        }
        int argmax_idx = 0;
        double max_prob = 0.0;
        for (size_t i = 0; i < 4; ++i) {
            probs[i] /= sum_exp;
            if (probs[i] > max_prob) {
                max_prob = probs[i];
                argmax_idx = static_cast<int>(i);
            }
        }

        result.available = true;
        result.predicted_class = core::damage_class_from_id(argmax_idx);
        result.class_code = core::damage_class_to_string(result.predicted_class);
        result.confidence = max_prob;
        result.class_probabilities = probs;
        result.note = "Active GoogLeNet ONNX inference.";
        return result;

    } catch (const std::exception& e) {
        std::cerr << "[ClassificationAdapter] Inference exception: " << e.what() << "\n";
        result.available = false;
        result.predicted_class = detector_class;
        result.class_code = core::damage_class_to_string(detector_class);
        result.confidence = detector_confidence;
        result.note = std::string("Runtime inference failure: ") + e.what() + "; fallback to detector class.";
        return result;
    }
}

} // namespace roadguard::vision
