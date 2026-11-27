#include "roadguard/vision/e08_detection_adapter.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>

namespace roadguard::vision {

E08DetectionAdapter::E08DetectionAdapter(E08Config config)
    : config_(std::move(config)),
      engine_e01_(std::make_unique<OnnxRuntimeEngine>()),
      engine_e07_(std::make_unique<OnnxRuntimeEngine>()) {}

E08DetectionAdapter::~E08DetectionAdapter() = default;

bool E08DetectionAdapter::initialize() {
    bool ok_e01 = engine_e01_->load_model(config_.e01_model_path);
    bool ok_e07 = engine_e07_->load_model(config_.e07_model_path);

    if (!ok_e01 || !ok_e07) {
        std::cerr << "[E08DetectionAdapter] Failed to initialize specialist models: E01=" 
                  << ok_e01 << ", E07-R1=" << ok_e07 << "\n";
        initialized_ = false;
        return false;
    }

    initialized_ = true;
    return true;
}

bool E08DetectionAdapter::is_ready() const noexcept {
    return initialized_ && engine_e01_->is_loaded() && engine_e07_->is_loaded();
}

double E08DetectionAdapter::compute_iou(const core::BoundingBox& a, const core::BoundingBox& b) noexcept {
    double inter_x0 = std::max(a.x_min, b.x_min);
    double inter_y0 = std::max(a.y_min, b.y_min);
    double inter_x1 = std::min(a.x_max, b.x_max);
    double inter_y1 = std::min(a.y_max, b.y_max);

    double inter_w = std::max(0.0, inter_x1 - inter_x0);
    double inter_h = std::max(0.0, inter_y1 - inter_y0);
    double inter_area = inter_w * inter_h;

    double area_a = a.area();
    double area_b = b.area();
    double union_area = area_a + area_b - inter_area;

    if (union_area <= 0.0) return 0.0;
    return inter_area / union_area;
}

std::vector<core::DetectionResult> E08DetectionAdapter::apply_nms(
    std::vector<core::DetectionResult>& candidates,
    double iou_threshold,
    int max_det
) {
    if (candidates.empty()) return {};

    // Sort descending by confidence
    std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        return a.confidence > b.confidence;
    });

    std::vector<core::DetectionResult> selected;
    selected.reserve(std::min(static_cast<size_t>(max_det), candidates.size()));
    std::vector<bool> suppressed(candidates.size(), false);

    for (size_t i = 0; i < candidates.size() && selected.size() < static_cast<size_t>(max_det); ++i) {
        if (suppressed[i]) continue;

        selected.push_back(candidates[i]);

        for (size_t j = i + 1; j < candidates.size(); ++j) {
            if (suppressed[j]) continue;

            // NMS is evaluated per-class or across classes; standard YOLO uses per-class NMS
            if (candidates[i].class_id == candidates[j].class_id) {
                double iou = compute_iou(candidates[i].bbox, candidates[j].bbox);
                if (iou >= iou_threshold) {
                    suppressed[j] = true;
                }
            }
        }
    }

    return selected;
}

std::vector<core::DetectionResult> E08DetectionAdapter::decode_yolo_output(
    const std::vector<float>& raw_output,
    int64_t num_anchors,
    const LetterboxTransform& transform,
    double conf_threshold,
    const std::string& specialist_name
) {
    std::vector<core::DetectionResult> candidates;
    const int num_classes = 4;
    const int num_attrs = 4 + num_classes; // 8: cx, cy, w, h, D00, D10, D20, D40

    if (raw_output.size() < static_cast<size_t>(num_attrs * num_anchors)) {
        return candidates;
    }

    candidates.reserve(100);

    for (int64_t a = 0; a < num_anchors; ++a) {
        // Find best class
        int best_cls = -1;
        float best_conf = -1.0f;

        for (int c = 0; c < num_classes; ++c) {
            float conf = raw_output[(4 + c) * num_anchors + a];
            if (conf > best_conf) {
                best_conf = conf;
                best_cls = c;
            }
        }

        if (best_conf < conf_threshold || best_cls < 0) {
            continue;
        }

        float cx = raw_output[0 * num_anchors + a];
        float cy = raw_output[1 * num_anchors + a];
        float w  = raw_output[2 * num_anchors + a];
        float h  = raw_output[3 * num_anchors + a];

        core::BoundingBox letterbox_box{
            static_cast<double>(cx - w * 0.5f),
            static_cast<double>(cy - h * 0.5f),
            static_cast<double>(cx + w * 0.5f),
            static_cast<double>(cy + h * 0.5f)
        };

        core::BoundingBox orig_box = ImageIO::unletterbox_box(letterbox_box, transform);

        if (orig_box.width() <= 1.0 || orig_box.height() <= 1.0) {
            continue;
        }

        core::DetectionResult det;
        det.bbox = orig_box;
        det.class_id = best_cls;
        det.damage_class = core::damage_class_from_id(best_cls);
        det.class_code = core::damage_class_to_string(det.damage_class);
        det.confidence = static_cast<double>(best_conf);
        det.detector_identity = "RoadGuard-E08";
        det.specialist_selected = specialist_name;

        candidates.push_back(det);
    }

    return candidates;
}

std::vector<core::DetectionResult> E08DetectionAdapter::detect(
    const ImageBuffer& image,
    std::string* out_selected_specialist,
    double* out_delta_d40,
    double conf_threshold
) {
    if (!is_ready()) {
        throw std::runtime_error("E08DetectionAdapter::detect: Adapter is not ready. Call initialize() first.");
    }

    double effective_conf = (conf_threshold > 0.0) ? conf_threshold : config_.operational_conf_threshold;

    // 1. Preprocess for E01 (640x640)
    LetterboxTransform tf_e01;
    auto tensor_e01 = ImageIO::letterbox_normalize_nchw(image, config_.e01_imgsz, config_.e01_imgsz, tf_e01);

    // 2. Preprocess for E07-R1 (960x960)
    LetterboxTransform tf_e07;
    auto tensor_e07 = ImageIO::letterbox_normalize_nchw(image, config_.e07_imgsz, config_.e07_imgsz, tf_e07);

    // 3. Run Inference on both specialists
    auto out_e01 = engine_e01_->run(tensor_e01, {1, 3, config_.e01_imgsz, config_.e01_imgsz});
    auto out_e07 = engine_e07_->run(tensor_e07, {1, 3, config_.e07_imgsz, config_.e07_imgsz});

    const int64_t anchors_e01 = 8400;
    const int64_t anchors_e07 = 18900;

    // 4. Calculate maximum D40 confidence for each specialist (Row 7)
    float max_d40_e01 = 0.0f;
    for (int64_t a = 0; a < anchors_e01; ++a) {
        float conf = out_e01[7 * anchors_e01 + a];
        if (conf > max_d40_e01) max_d40_e01 = conf;
    }

    float max_d40_e07 = 0.0f;
    for (int64_t a = 0; a < anchors_e07; ++a) {
        float conf = out_e07[7 * anchors_e07 + a];
        if (conf > max_d40_e07) max_d40_e07 = conf;
    }

    double delta_d40 = static_cast<double>(max_d40_e07 - max_d40_e01);
    if (out_delta_d40) *out_delta_d40 = delta_d40;

    // 5. Evaluate Frozen Router Decision Rule:
    // If delta_D40_max > 0.050, select E07-R1; otherwise select E01. Tie policy: E01.
    std::string selected_specialist = "E01";
    if (delta_d40 > config_.delta_d40_threshold) {
        selected_specialist = "E07-R1";
    }

    if (out_selected_specialist) *out_selected_specialist = selected_specialist;

    // 6. Decode Winning Specialist
    std::vector<core::DetectionResult> candidates;
    if (selected_specialist == "E07-R1") {
        candidates = decode_yolo_output(
            out_e07, anchors_e07, tf_e07, effective_conf, "E07-R1"
        );
    } else {
        candidates = decode_yolo_output(
            out_e01, anchors_e01, tf_e01, effective_conf, "E01"
        );
    }

    for (auto& det : candidates) {
        det.delta_d40 = delta_d40;
    }

    // 7. Apply Non-Maximum Suppression (NMS IoU 0.70)
    auto nms_detections = apply_nms(candidates, config_.nms_iou_threshold, config_.max_detections);

    return nms_detections;
}

} // namespace roadguard::vision
