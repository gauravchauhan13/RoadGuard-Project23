#include "roadguard/vision/pipeline.hpp"
#include "roadguard/evaluation/report_exporter.hpp"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <iomanip>
#include <sstream>

namespace fs = std::filesystem;

namespace roadguard::vision {

RoadGuardPipeline::RoadGuardPipeline(
    E08Config e08_config,
    std::string classification_model_path,
    std::string segmentation_model_path
) : detection_adapter_(std::make_unique<E08DetectionAdapter>(std::move(e08_config))),
    classification_adapter_(std::make_unique<ClassificationAdapter>(std::move(classification_model_path))),
    segmentation_adapter_(std::make_unique<SegmentationAdapter>(std::move(segmentation_model_path))) {}

RoadGuardPipeline::~RoadGuardPipeline() = default;

bool RoadGuardPipeline::initialize() {
    bool ok_det = detection_adapter_->initialize();
    if (!ok_det) {
        std::cerr << "[RoadGuardPipeline] Warning: E08 detection adapter could not be initialized.\n";
        initialized_ = false;
        return false;
    }
    classification_adapter_->initialize();
    segmentation_adapter_->initialize();
    initialized_ = true;
    return true;
}

bool RoadGuardPipeline::is_ready() const noexcept {
    return initialized_ && detection_adapter_->is_ready();
}

core::ImageAnalysisResult RoadGuardPipeline::analyze_image(
    const std::string& image_path,
    const PipelineOptions& options
) {
    auto t_start = std::chrono::steady_clock::now();

    core::ImageAnalysisResult result;
    fs::path p(image_path);
    std::string stem = p.stem().string();

    // Generate ISO timestamp and unique analysis ID
    auto now = std::chrono::system_clock::now();
    auto now_time_t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#if defined(_WIN32)
    gmtime_s(&tm_buf, &now_time_t);
#else
    gmtime_r(&now_time_t, &tm_buf);
#endif
    std::ostringstream time_oss;
    time_oss << std::put_time(&tm_buf, "%Y-%m-%dT%H:%M:%SZ");
    result.timestamp_iso = time_oss.str();

    std::ostringstream id_oss;
    id_oss << "RG-" << stem << "-" << std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
    result.analysis_id = id_oss.str();
    result.source_image_path = image_path;

    // 1. Ingress: Load Image
    ImageBuffer img;
    try {
        img = ImageIO::load_rgb(image_path);
    } catch (const std::exception& e) {
        result.system_warnings.push_back(std::string("Image loading error: ") + e.what());
        return result;
    }

    result.image_width = static_cast<uint32_t>(img.width);
    result.image_height = static_cast<uint32_t>(img.height);

    // 2. Detection via frozen E08 dual-specialist router
    auto t_det_start = std::chrono::steady_clock::now();
    std::string router_selection = "E01";
    double router_delta_d40 = 0.0;

    double detect_thresh = (options.enable_borderline_verification && options.confidence_threshold >= 0.16)
        ? 0.15 : options.confidence_threshold;

    std::vector<core::DetectionResult> raw_detections;
    try {
        raw_detections = detection_adapter_->detect(img, &router_selection, &router_delta_d40, detect_thresh);
    } catch (const std::exception& e) {
        result.system_warnings.push_back(std::string("Detection error: ") + e.what());
        return result;
    }
    auto t_det_end = std::chrono::steady_clock::now();
    double det_latency = std::chrono::duration<double, std::milli>(t_det_end - t_det_start).count();

    result.summary.router_selection = router_selection;
    result.summary.router_delta_d40 = router_delta_d40;
    result.summary.detection_latency_ms = det_latency;

    // Partition into Strong (>= confidence_threshold) and Borderline (0.15 <= conf < confidence_threshold)
    std::vector<core::DetectionResult> strong_detections;
    std::vector<core::DetectionResult> borderline_detections;

    for (const auto& det : raw_detections) {
        if (det.confidence >= options.confidence_threshold) {
            strong_detections.push_back(det);
        } else if (options.enable_borderline_verification && det.confidence >= 0.15 && det.damage_class == core::DamageClass::D40) {
            borderline_detections.push_back(det);
        }
    }

    // 2b. Application-Level Duplicate Detection Consolidation (Prior to Secondary Inference)
    // Collapses nested candidate boxes (containment >= 80% or IoU >= 0.60) of the same class
    // before running secondary models, slashing latency and eliminating duplicate work orders.
    auto consolidated_detections = consolidate_candidates(strong_detections, 0.80, 0.60);

    // 2c. RC2 Selective Secondary Verification Gate (Rule B for Still Imagery)
    std::vector<core::DetectionResult> verified_borderline_detections;
    std::vector<core::ClassificationResult> verified_borderline_classifications;

    for (const auto& b_det : borderline_detections) {
        // A. Duplicate check against accepted strong candidates.
        // A D40 structural cavity frequently develops inside a wider D20 fatigue zone;
        // only suppress if overlapping an already confirmed D40 pothole detection,
        // or if geometric IoU with another defect is near-identical (>= 0.75).
        bool is_duplicate = false;
        double a_cand = b_det.bbox.area();
        for (const auto& kept : consolidated_detections) {
            double a_kept = kept.bbox.area();
            double inter_x1 = std::max(b_det.bbox.x_min, kept.bbox.x_min);
            double inter_y1 = std::max(b_det.bbox.y_min, kept.bbox.y_min);
            double inter_x2 = std::min(b_det.bbox.x_max, kept.bbox.x_max);
            double inter_y2 = std::min(b_det.bbox.y_max, kept.bbox.y_max);
            double inter_w = std::max(0.0, inter_x2 - inter_x1);
            double inter_h = std::max(0.0, inter_y2 - inter_y1);
            double inter_area = inter_w * inter_h;

            if (inter_area > 0.0) {
                double union_area = a_cand + a_kept - inter_area;
                double iou = (union_area > 0.0) ? (inter_area / union_area) : 0.0;

                if (kept.damage_class != core::DamageClass::D40) {
                    if (iou >= 0.75) {
                        is_duplicate = true;
                        break;
                    }
                    continue; // Pothole cavity inside crack area is preserved
                }

                double min_area = std::min(a_cand, a_kept);
                double containment = (min_area > 0.0) ? (inter_area / min_area) : 0.0;
                if (containment >= 0.80 || iou >= 0.50) {
                    is_duplicate = true;
                    break;
                }
            }
        }
        if (is_duplicate) continue;

        // B. Geometric Plausibility Check (RC2 Rule B)
        if (!evaluate_geometric_plausibility(b_det.bbox, img.width, img.height)) {
            continue;
        }

        // C. Crop ROI and Run GoogLeNet Secondary Inference
        ImageBuffer b_roi = ImageIO::crop_roi(img, b_det.bbox);
        auto cls_res = classification_adapter_->classify_roi(b_roi, b_det.damage_class, b_det.confidence);

        // D. Rule B Verification: GoogLeNet predicted class == D40 AND P(D40) >= 0.50
        bool passes_rule_b = (cls_res.available &&
                              cls_res.predicted_class == core::DamageClass::D40 &&
                              cls_res.confidence >= 0.50);

        if (passes_rule_b) {
            verified_borderline_detections.push_back(b_det);
            verified_borderline_classifications.push_back(cls_res);
        }
    }

    // 3. Process each consolidated instance through classification, segmentation, severity, urgency
    auto t_assess_start = std::chrono::steady_clock::now();
    double img_area = static_cast<double>(img.width * img.height);
    double total_damaged_area = 0.0;
    double severity_sum = 0.0;
    double max_urgency = 0.0;

    result.events.reserve(consolidated_detections.size() + verified_borderline_detections.size());

    // Process Strong Detections
    for (size_t i = 0; i < consolidated_detections.size(); ++i) {
        const auto& det = consolidated_detections[i];

        core::DamageEvent ev;
        std::ostringstream ev_id_oss;
        ev_id_oss << result.analysis_id << "-EV" << std::setw(2) << std::setfill('0') << (i + 1);
        ev.event_id = ev_id_oss.str();
        ev.source_image_path = image_path;
        ev.timestamp_iso = result.timestamp_iso;

        ev.verification_state = core::CandidateVerificationState::STANDARD;
        ev.verification_rule = "NONE";

        ev.bbox = det.bbox;
        ev.detected_class = det.damage_class;
        ev.detected_class_code = det.class_code;
        ev.detection_confidence = det.confidence;
        ev.detector_provenance = det.detector_identity;
        ev.specialist_provenance = det.specialist_selected;

        ev.image_width = static_cast<double>(img.width);
        ev.image_height = static_cast<double>(img.height);
        ev.bbox_area_px = det.bbox.area();
        ev.relative_image_area = (img_area > 0.0) ? (ev.bbox_area_px / img_area) : 0.0;
        ev.aspect_ratio = det.bbox.aspect_ratio();

        total_damaged_area += ev.relative_image_area;

        // Crop ROI for secondary models
        ImageBuffer roi = ImageIO::crop_roi(img, det.bbox);

        // Secondary Classification (GoogLeNet)
        ev.classification = classification_adapter_->classify_roi(
            roi, det.damage_class, det.confidence
        );

        // Authoritative final class determination:
        // Detector = localization/proposal; GoogLeNet = final ROI damage classifier
        core::DamageClass final_cls = det.damage_class;
        std::string final_code = det.class_code;
        std::string final_name = core::damage_class_name(det.damage_class);
        std::string final_source = "RoadGuard-E08 (Detector)";
        double final_conf = det.confidence;

        if (ev.classification.available) {
            final_cls = ev.classification.predicted_class;
            final_code = ev.classification.class_code;
            final_name = core::damage_class_name(ev.classification.predicted_class);
            final_source = "P23-CLS-02 (GoogLeNet)";
            final_conf = ev.classification.confidence;
        }

        ev.final_class = final_cls;
        ev.final_class_code = final_code;
        ev.final_class_name = final_name;
        ev.final_class_source = final_source;
        ev.final_confidence = final_conf;

        // Secondary Segmentation:
        // Scientific boundary & latency optimization:
        // P23-SEG-01 U-Net is trained on DeepCrack linear cracks, NOT 3D pothole cavities.
        // If final_cls is D40 Pothole, skip U-Net ONNX inference entirely and apply
        // canonical NOT_APPLICABLE_POTHOLE domain state with 0 affected crack pixels.
        if (final_cls == core::DamageClass::D40) {
            core::SegmentationResult seg;
            seg.available = true;
            seg.status = core::SegmentationStatus::NOT_APPLICABLE_POTHOLE;
            seg.model_identity = "P23-SEG-01 (U-Net)";
            seg.frozen_threshold = 0.5;
            seg.affected_pixels = 0;
            seg.affected_area_ratio = 0.0;
            seg.roi_total_pixels = static_cast<uint32_t>(std::max(1.0, std::round(det.bbox.area())));
            seg.note = "U-Net crack segmentation not applicable to 3D pothole structural cavity; geometric footprint proxy used.";
            ev.segmentation = seg;
        } else {
            ev.segmentation = segmentation_adapter_->segment_roi(
                roi, det.bbox, final_cls
            );
        }
        ev.final_class_code = final_code;
        ev.final_class_name = final_name;
        ev.final_class_source = final_source;
        ev.final_confidence = final_conf;

        result.summary.class_counts[final_code]++;

        // Municipal Severity Assessment MUST consume final_cls and final_conf
        ev.severity = severity::SeverityEngine::evaluate_severity(
            final_cls,
            final_conf,
            ev.bbox_area_px,
            ev.relative_image_area,
            ev.aspect_ratio,
            ev.segmentation
        );
        severity_sum += ev.severity.score;

        // Municipal Maintenance Priority Ranking MUST consume final_cls and final_conf
        ev.maintenance_priority = severity::UrgencyEngine::evaluate_priority(
            final_cls,
            final_conf,
            ev.severity,
            ev.relative_image_area,
            options.operational_context
        );

        if (ev.maintenance_priority.priority_score > max_urgency) {
            max_urgency = ev.maintenance_priority.priority_score;
        }

        if (ev.maintenance_priority.category == core::MaintenancePriorityCategory::CRITICAL) {
            result.summary.critical_defects++;
        } else if (ev.maintenance_priority.category == core::MaintenancePriorityCategory::HIGH) {
            result.summary.high_priority_defects++;
        }

        result.events.push_back(std::move(ev));
    }

    // Process Verified Borderline Detections (RC2 Rule B)
    for (size_t j = 0; j < verified_borderline_detections.size(); ++j) {
        const auto& b_det = verified_borderline_detections[j];
        const auto& b_cls = verified_borderline_classifications[j];

        core::DamageEvent ev;
        std::ostringstream ev_id_oss;
        ev_id_oss << result.analysis_id << "-EV" << std::setw(2) << std::setfill('0') << (consolidated_detections.size() + j + 1);
        ev.event_id = ev_id_oss.str();
        ev.source_image_path = image_path;
        ev.timestamp_iso = result.timestamp_iso;

        ev.verification_state = core::CandidateVerificationState::VERIFIED_BORDERLINE;
        ev.verification_rule = "RC2_RULE_B";

        ev.bbox = b_det.bbox;
        ev.detected_class = b_det.damage_class;
        ev.detected_class_code = b_det.class_code;
        ev.detection_confidence = b_det.confidence; // Preserved e.g. 0.1623
        ev.detector_provenance = b_det.detector_identity;
        ev.specialist_provenance = b_det.specialist_selected;

        ev.image_width = static_cast<double>(img.width);
        ev.image_height = static_cast<double>(img.height);
        ev.bbox_area_px = b_det.bbox.area();
        ev.relative_image_area = (img_area > 0.0) ? (ev.bbox_area_px / img_area) : 0.0;
        ev.aspect_ratio = b_det.bbox.aspect_ratio();

        total_damaged_area += ev.relative_image_area;

        // Attach precomputed classification
        ev.classification = b_cls;

        // Pothole segmentation boundary: geometric cavity proxy
        // U-Net crack segmentation is not applicable for 3D pothole structural cavity.
        // Skip ONNX crack inference entirely to preserve scientific validity & minimize latency.
        core::SegmentationResult b_seg;
        b_seg.available = true;
        b_seg.status = core::SegmentationStatus::NOT_APPLICABLE_POTHOLE;
        b_seg.model_identity = "P23-SEG-01 (U-Net)";
        b_seg.frozen_threshold = 0.5;
        b_seg.affected_pixels = 0;
        b_seg.affected_area_ratio = 0.0;
        b_seg.roi_total_pixels = static_cast<uint32_t>(std::max(1.0, std::round(b_det.bbox.area())));
        b_seg.note = "U-Net crack segmentation not applicable to 3D pothole structural cavity; geometric footprint proxy used.";
        ev.segmentation = b_seg;

        ev.final_class = core::DamageClass::D40;
        ev.final_class_code = "D40";
        ev.final_class_name = "Pothole";
        ev.final_class_source = "P23-CLS-02 (GoogLeNet) [RC2 Verified]";
        ev.final_confidence = b_cls.confidence; // e.g. 0.5122

        result.summary.class_counts["D40"]++;

        ev.severity = severity::SeverityEngine::evaluate_severity(
            ev.final_class,
            ev.final_confidence,
            ev.bbox_area_px,
            ev.relative_image_area,
            ev.aspect_ratio,
            ev.segmentation
        );
        severity_sum += ev.severity.score;

        ev.maintenance_priority = severity::UrgencyEngine::evaluate_priority(
            ev.final_class,
            ev.final_confidence,
            ev.severity,
            ev.relative_image_area,
            options.operational_context
        );

        if (ev.maintenance_priority.priority_score > max_urgency) {
            max_urgency = ev.maintenance_priority.priority_score;
        }

        if (ev.maintenance_priority.category == core::MaintenancePriorityCategory::CRITICAL) {
            result.summary.critical_defects++;
        } else if (ev.maintenance_priority.category == core::MaintenancePriorityCategory::HIGH) {
            result.summary.high_priority_defects++;
        }

        result.events.push_back(std::move(ev));
    }

    auto t_assess_end = std::chrono::steady_clock::now();
    double assess_latency = std::chrono::duration<double, std::milli>(t_assess_end - t_assess_start).count();
    result.summary.assessment_latency_ms = assess_latency;

    // 4. Rank Events in Priority Order (Highest Urgency First)
    severity::UrgencyEngine::rank_events_in_place(result.events);

    result.summary.total_defects = result.events.size();
    result.summary.total_damaged_area_ratio = total_damaged_area;
    result.summary.max_urgency_score = max_urgency;
    if (!result.events.empty()) {
        result.summary.average_severity_score = severity_sum / static_cast<double>(result.events.size());
    }

    // 5. Output Generation
    auto t_pipeline_end = std::chrono::steady_clock::now();
    result.summary.total_pipeline_latency_ms = std::chrono::duration<double, std::milli>(t_pipeline_end - t_start).count();

    fs::create_directories(options.output_directory);

    if (options.save_annotated_image) {
        std::string ann_path = (fs::path(options.output_directory) / (stem + "_annotated.jpg")).string();
        ImageBuffer annotated = ImageIO::render_inspection_frame(img, result.events, "RoadGuard E08 Municipal Inspection");
        if (ImageIO::save_jpeg(ann_path, annotated, 90)) {
            result.annotated_image_path = ann_path;
        }
    }

    if (options.save_json_report) {
        std::string json_path = (fs::path(options.output_directory) / (stem + "_report.json")).string();
        if (evaluation::ReportExporter::export_json(json_path, result, true)) {
            result.json_report_path = json_path;
        }
    }

    if (options.save_csv_report) {
        std::string csv_path = (fs::path(options.output_directory) / (stem + "_work_order.csv")).string();
        if (evaluation::ReportExporter::export_csv(csv_path, result)) {
            result.csv_report_path = csv_path;
        }
    }

    return result;
}

std::vector<core::DetectionResult> RoadGuardPipeline::consolidate_candidates(
    std::vector<core::DetectionResult> candidates,
    double containment_threshold,
    double iou_threshold
) {
    if (candidates.size() <= 1) return candidates;

    std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
        return a.confidence > b.confidence;
    });

    std::vector<core::DetectionResult> survivors;
    survivors.reserve(candidates.size());

    for (const auto& cand : candidates) {
        bool is_duplicate = false;
        double a_cand = cand.bbox.area();

        for (const auto& kept : survivors) {
            if (cand.class_id != kept.class_id) continue;

            double a_kept = kept.bbox.area();
            double inter_x1 = std::max(cand.bbox.x_min, kept.bbox.x_min);
            double inter_y1 = std::max(cand.bbox.y_min, kept.bbox.y_min);
            double inter_x2 = std::min(cand.bbox.x_max, kept.bbox.x_max);
            double inter_y2 = std::min(cand.bbox.y_max, kept.bbox.y_max);

            double inter_w = std::max(0.0, inter_x2 - inter_x1);
            double inter_h = std::max(0.0, inter_y2 - inter_y1);
            double inter_area = inter_w * inter_h;

            if (inter_area <= 0.0) continue;

            double min_area = std::min(a_cand, a_kept);
            double containment = (min_area > 0.0) ? (inter_area / min_area) : 0.0;
            double union_area = a_cand + a_kept - inter_area;
            double iou = (union_area > 0.0) ? (inter_area / union_area) : 0.0;

            if (containment >= containment_threshold || iou >= iou_threshold) {
                is_duplicate = true;
                break;
            }
        }

        if (!is_duplicate) {
            survivors.push_back(cand);
        }
    }

    return survivors;
}

bool RoadGuardPipeline::evaluate_geometric_plausibility(
    const core::BoundingBox& bbox,
    int img_w,
    int img_h
) {
    double bw = bbox.width();
    double bh = bbox.height();
    if (bw < 14.0 || bh < 14.0) {
        return false;
    }
    double img_area = static_cast<double>(img_w * img_h);
    if (img_area > 0.0 && (bbox.area() / img_area) > 0.70) {
        return false;
    }
    double aspect = bbox.aspect_ratio();
    if (aspect < 0.15 || aspect > 6.5) {
        return false;
    }
    return true;
}

} // namespace roadguard::vision
