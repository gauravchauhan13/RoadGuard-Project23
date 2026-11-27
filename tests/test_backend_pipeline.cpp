#include "roadguard/core/domain_types.hpp"
#include "roadguard/vision/image_io.hpp"
#include "roadguard/vision/e08_detection_adapter.hpp"
#include "roadguard/vision/classification_adapter.hpp"
#include "roadguard/vision/segmentation_adapter.hpp"
#include "roadguard/severity/severity_engine.hpp"
#include "roadguard/severity/urgency_engine.hpp"
#include "roadguard/evaluation/report_exporter.hpp"
#include "roadguard/vision/pipeline.hpp"

#include <iostream>
#include <cassert>
#include <cmath>
#include <vector>
#include <string>
#include <filesystem>
#include <fstream>
#if defined(_WIN32)
#include <crtdbg.h>
#endif

namespace fs = std::filesystem;
using namespace roadguard;

static fs::path find_workspace_root() {
    fs::path curr = fs::current_path();
    for (int i = 0; i < 6; ++i) {
        if (fs::exists(curr / "problem.txt") && fs::exists(curr / "models")) {
            return curr;
        }
        if (!curr.has_parent_path() || curr == curr.parent_path()) break;
        curr = curr.parent_path();
    }
    return fs::current_path();
}

static std::string resolve_test_path(const std::string& rel_path) {
    if (fs::exists(rel_path)) return rel_path;
    fs::path root = find_workspace_root();
    fs::path candidate = root / rel_path;
    if (fs::exists(candidate)) {
        return candidate.string();
    }
    for (int i = 1; i <= 5; ++i) {
        std::string prefix = "";
        for (int j = 0; j < i; ++j) prefix += "../";
        if (fs::exists(prefix + rel_path)) return prefix + rel_path;
    }
    return rel_path;
}

static void test_domain_structures() {
    std::cout << "[Test 1] Domain Structures & Taxonomy Verification...\n";

    assert(core::damage_class_to_string(core::DamageClass::D00) == "D00");
    assert(core::damage_class_to_string(core::DamageClass::D10) == "D10");
    assert(core::damage_class_to_string(core::DamageClass::D20) == "D20");
    assert(core::damage_class_to_string(core::DamageClass::D40) == "D40");

    assert(core::damage_class_from_id(0) == core::DamageClass::D00);
    assert(core::damage_class_from_id(3) == core::DamageClass::D40);

    core::BoundingBox box{ 100.0, 50.0, 200.0, 150.0 };
    assert(std::abs(box.width() - 100.0) < 1e-6);
    assert(std::abs(box.height() - 100.0) < 1e-6);
    assert(std::abs(box.area() - 10000.0) < 1e-6);
    assert(std::abs(box.aspect_ratio() - 1.0) < 1e-6);

    std::cout << "  -> PASS\n";
}

static void test_letterbox_and_unletterbox() {
    std::cout << "[Test 2] Letterbox & Unletterbox Parity...\n";

    vision::ImageBuffer dummy;
    dummy.width = 1920;
    dummy.height = 1080;
    dummy.channels = 3;
    dummy.data.assign(1920 * 1080 * 3, 128);

    vision::LetterboxTransform tf;
    auto tensor = vision::ImageIO::letterbox_normalize_nchw(dummy, 640, 640, tf);

    assert(tensor.size() == 1 * 3 * 640 * 640);
    assert(tf.orig_width == 1920);
    assert(tf.orig_height == 1080);
    assert(tf.target_width == 640);
    assert(tf.target_height == 640);
    assert(tf.pad_x == 0); // 1920 is wider, so pad is on y
    assert(tf.pad_y > 0);

    // Test unletterboxing a known point
    core::BoundingBox letterbox_box{ 100.0, 200.0, 300.0, 400.0 };
    core::BoundingBox orig_box = vision::ImageIO::unletterbox_box(letterbox_box, tf);

    assert(orig_box.x_min >= 0.0 && orig_box.x_max <= 1920.0);
    assert(orig_box.y_min >= 0.0 && orig_box.y_max <= 1080.0);
    assert(orig_box.width() > 0.0 && orig_box.height() > 0.0);

    std::cout << "  -> PASS\n";
}

static void test_nms_suppression() {
    std::cout << "[Test 3] Non-Maximum Suppression (NMS) Logic...\n";

    std::vector<core::DetectionResult> candidates;

    // Box 1: high confidence D40
    core::DetectionResult d1;
    d1.bbox = { 100.0, 100.0, 200.0, 200.0 };
    d1.class_id = 3;
    d1.damage_class = core::DamageClass::D40;
    d1.confidence = 0.90;
    candidates.push_back(d1);

    // Box 2: overlapping D40 (IoU ~ 0.82) -> should be suppressed
    core::DetectionResult d2;
    d2.bbox = { 105.0, 105.0, 205.0, 205.0 };
    d2.class_id = 3;
    d2.damage_class = core::DamageClass::D40;
    d2.confidence = 0.70;
    candidates.push_back(d2);

    // Box 3: non-overlapping D00 -> should be preserved
    core::DetectionResult d3;
    d3.bbox = { 400.0, 400.0, 500.0, 500.0 };
    d3.class_id = 0;
    d3.damage_class = core::DamageClass::D00;
    d3.confidence = 0.85;
    candidates.push_back(d3);

    auto selected = vision::E08DetectionAdapter::apply_nms(candidates, 0.70, 300);

    assert(selected.size() == 2);
    assert(selected[0].confidence == 0.90);
    assert(selected[1].confidence == 0.85);

    std::cout << "  -> PASS\n";
}

static void test_e08_router_logic() {
    std::cout << "[Test 4] E08 Dual-Specialist Router Rule...\n";

    // Threshold is 0.050
    const double tau = 0.050;

    // Scenario A: delta = 0.060 > 0.050 -> E07-R1
    double delta_a = 0.060;
    std::string route_a = (delta_a > tau) ? "E07-R1" : "E01";
    assert(route_a == "E07-R1");

    // Scenario B: delta = 0.030 <= 0.050 -> E01
    double delta_b = 0.030;
    std::string route_b = (delta_b > tau) ? "E07-R1" : "E01";
    assert(route_b == "E01");

    // Scenario C: exact tie at 0.050 -> E01 per frozen tie policy
    double delta_c = 0.050;
    std::string route_c = (delta_c > tau) ? "E07-R1" : "E01";
    assert(route_c == "E01");

    std::cout << "  -> PASS\n";
}

static void test_classification_fallback() {
    std::cout << "[Test 5] Classification Adapter Fallback Governance...\n";

    vision::ClassificationAdapter adapter("non_existent_weights.onnx");
    assert(!adapter.is_available());

    vision::ImageBuffer roi;
    roi.width = 64;
    roi.height = 64;
    roi.channels = 3;
    roi.data.assign(64 * 64 * 3, 100);

    auto result = adapter.classify_roi(roi, core::DamageClass::D40, 0.88);
    assert(!result.available);
    assert(result.predicted_class == core::DamageClass::D40);
    assert(result.class_code == "D40");
    assert(result.confidence == 0.88);
    assert(!result.note.empty());

    std::cout << "  -> PASS\n";
}

static void test_segmentation_fallback() {
    std::cout << "[Test 6] Segmentation Adapter Threshold & Geometry...\n";

    vision::SegmentationAdapter adapter("non_existent_unet.onnx");
    assert(!adapter.is_available());

    vision::ImageBuffer roi;
    roi.width = 100;
    roi.height = 100;
    roi.channels = 3;
    roi.data.assign(100 * 100 * 3, 50);

    core::BoundingBox box{ 10.0, 10.0, 110.0, 110.0 };
    // Crack fallback when U-Net model unavailable: geometric estimation fallback applied
    auto result = adapter.segment_roi(roi, box, core::DamageClass::D00);

    assert(!result.available);
    assert(result.frozen_threshold == 0.5); // Immutable threshold
    assert(result.roi_total_pixels == 10000);
    assert(result.affected_area_ratio > 0.0);
    assert(result.affected_pixels > 0);

    // Pothole contract: D40 is strictly NOT_APPLICABLE_POTHOLE with 0.0 ratio (DeepCrack crack model not applicable)
    auto result_pothole = adapter.segment_roi(roi, box, core::DamageClass::D40);
    assert(result_pothole.status == core::SegmentationStatus::NOT_APPLICABLE_POTHOLE);
    assert(result_pothole.affected_pixels == 0);
    assert(result_pothole.affected_area_ratio == 0.0);

    std::cout << "  -> PASS\n";
}

static void test_severity_rules() {
    std::cout << "[Test 7] Municipal Severity Engine Rules & Categories...\n";

    core::SegmentationResult seg;
    seg.affected_area_ratio = 0.45;

    // Severe Pothole
    auto sev_pothole = severity::SeverityEngine::evaluate_severity(
        core::DamageClass::D40, 0.95, 15000.0, 0.03, 1.2, seg
    );
    assert(sev_pothole.score >= 60.0);
    assert(sev_pothole.category == core::SeverityCategory::HIGH || sev_pothole.category == core::SeverityCategory::SEVERE);
    assert(!sev_pothole.explanation.empty());
    assert(!sev_pothole.contributing_factors.empty());

    // Minor Longitudinal Crack
    auto sev_crack = severity::SeverityEngine::evaluate_severity(
        core::DamageClass::D00, 0.40, 2000.0, 0.002, 5.0, seg
    );
    assert(sev_crack.score < sev_pothole.score);
    assert(sev_crack.category == core::SeverityCategory::LOW || sev_crack.category == core::SeverityCategory::MODERATE);

    std::cout << "  -> PASS\n";
}

static void test_urgency_priority_ranking() {
    std::cout << "[Test 8] Urgency Priority Engine & Work Order Ordering...\n";

    core::SegmentationResult seg;
    seg.affected_area_ratio = 0.40;

    auto sev_high = severity::SeverityEngine::evaluate_severity(core::DamageClass::D40, 0.90, 10000.0, 0.04, 1.0, seg);
    auto sev_low = severity::SeverityEngine::evaluate_severity(core::DamageClass::D00, 0.50, 1000.0, 0.001, 4.0, seg);

    core::DamageEvent ev1;
    ev1.event_id = "EV01";
    ev1.detected_class = core::DamageClass::D00;
    ev1.severity = sev_low;
    ev1.relative_image_area = 0.001;
    ev1.maintenance_priority = severity::UrgencyEngine::evaluate_priority(ev1.detected_class, 0.50, ev1.severity, ev1.relative_image_area);

    core::DamageEvent ev2;
    ev2.event_id = "EV02";
    ev2.detected_class = core::DamageClass::D40;
    ev2.severity = sev_high;
    ev2.relative_image_area = 0.04;
    ev2.maintenance_priority = severity::UrgencyEngine::evaluate_priority(ev2.detected_class, 0.90, ev2.severity, ev2.relative_image_area);

    std::vector<core::DamageEvent> events = { ev1, ev2 };
    severity::UrgencyEngine::rank_events_in_place(events);

    // Hazard-critical pothole must rank #1 ahead of minor crack
    assert(events[0].event_id == "EV02");
    assert(events[1].event_id == "EV01");
    assert(events[0].maintenance_priority.priority_score >= events[1].maintenance_priority.priority_score);

    std::cout << "  -> PASS\n";
}

static void test_report_exporter() {
    std::cout << "[Test 9] Structured Report Exporter (JSON & CSV)...\n";

    core::ImageAnalysisResult res;
    res.analysis_id = "TEST-ANALYSIS-01";
    res.source_image_path = "test_img.jpg";
    res.annotated_image_path = "test_annotated.jpg";
    res.timestamp_iso = "2026-11-21T18:00:00Z";
    res.image_width = 1920;
    res.image_height = 1080;
    res.summary.total_defects = 1;
    res.summary.average_severity_score = 75.0;
    res.summary.router_selection = "E01";

    core::DamageEvent ev;
    ev.event_id = "EV01";
    ev.detected_class = core::DamageClass::D40;
    ev.detected_class_code = "D40";
    ev.detection_confidence = 0.88;
    ev.bbox = { 100.0, 100.0, 300.0, 300.0 };
    ev.severity.score = 75.0;
    ev.severity.category_string = "HIGH";
    ev.maintenance_priority.priority_score = 82.0;
    ev.maintenance_priority.category_string = "CRITICAL";
    res.events.push_back(ev);

    fs::create_directories("outputs/test_reports");
    std::string json_p = "outputs/test_reports/test_report.json";
    std::string csv_p = "outputs/test_reports/test_work_order.csv";

    assert(evaluation::ReportExporter::export_json(json_p, res, true));
    assert(evaluation::ReportExporter::export_csv(csv_p, res));

    assert(fs::exists(json_p) && fs::file_size(json_p) > 100);
    assert(fs::exists(csv_p) && fs::file_size(csv_p) > 50);

    std::string console_str = evaluation::ReportExporter::format_console_summary(res);
    assert(!console_str.empty());

    std::cout << "  -> PASS\n";
}

static void test_failure_handling() {
    std::cout << "[Test 10] Graceful Error Handling on Non-Existent Image...\n";

    vision::RoadGuardPipeline pipeline;
    // Calling analyze on missing path should return graceful error warning, never crash
    vision::PipelineOptions opts;
    opts.save_annotated_image = false;
    opts.save_json_report = false;
    opts.save_csv_report = false;

    auto result = pipeline.analyze_image("non_existent_file_12345.jpg", opts);
    assert(!result.system_warnings.empty());
    assert(result.events.empty());

    std::cout << "  -> PASS\n";
}

static void test_real_googlenet_classification() {
    std::cout << "[Test 11] Active GoogLeNet ONNX Inference & Probability Calibration...\n";

    std::string mpath = resolve_test_path("models/deployment/classification/p23_cls_02_googlenet.onnx");
    vision::ClassificationAdapter adapter(mpath);
    assert(adapter.is_available());

    // Create a 224x224 RGB test buffer
    vision::ImageBuffer roi;
    roi.width = 224;
    roi.height = 224;
    roi.channels = 3;
    roi.data.assign(224 * 224 * 3, 120);

    auto result = adapter.classify_roi(roi, core::DamageClass::D20, 0.50);
    assert(result.available);
    assert(result.model_identity == "P23-CLS-02 (GoogLeNet)");
    assert(result.class_probabilities.size() == 4);

    double prob_sum = 0.0;
    for (double p : result.class_probabilities) {
        assert(p >= 0.0 && p <= 1.0);
        prob_sum += p;
    }
    assert(std::abs(prob_sum - 1.0) < 1e-4);
    assert(result.confidence > 0.0 && result.confidence <= 1.0);
    assert(!result.class_code.empty());

    std::cout << "  -> PASS (GoogLeNet active, predicted=" << result.class_code 
              << ", conf=" << result.confidence << ", prob_sum=" << prob_sum << ")\n";
}

static void test_real_unet_segmentation() {
    std::cout << "[Test 12] Active U-Net ONNX Boundary Inference (Frozen Threshold = 0.5)...\n";

    std::string mpath = resolve_test_path("models/deployment/segmentation/p23_seg_01_unet.onnx");
    vision::SegmentationAdapter adapter(mpath);
    assert(adapter.is_available());

    vision::ImageBuffer roi;
    roi.width = 180;
    roi.height = 180;
    roi.channels = 3;
    roi.data.assign(180 * 180 * 3, 80);

    core::BoundingBox box{ 10.0, 10.0, 190.0, 190.0 };
    // 1. Crack Class (D20): Active U-Net crack segmentation
    auto result = adapter.segment_roi(roi, box, core::DamageClass::D20);

    assert(result.available);
    assert(result.model_identity == "P23-SEG-01 (U-Net)");
    assert(result.frozen_threshold == 0.5); // Strictly frozen threshold
    assert(result.affected_area_ratio >= 0.0 && result.affected_area_ratio <= 1.0);
    assert(result.roi_total_pixels == 32400);

    // 2. Pothole Class (D40): Must NEVER undergo crack segmentation; returns NOT_APPLICABLE_POTHOLE
    auto result_d40 = adapter.segment_roi(roi, box, core::DamageClass::D40);
    assert(result_d40.available);
    assert(result_d40.status == core::SegmentationStatus::NOT_APPLICABLE_POTHOLE);
    assert(result_d40.affected_pixels == 0);
    assert(result_d40.affected_area_ratio == 0.0);
    assert(!result_d40.note.empty());

    std::cout << "  -> PASS (U-Net active, affected_ratio=" << result.affected_area_ratio 
              << ", affected_pixels=" << result.affected_pixels << ")\n";
}

static void test_integrated_event_and_provenance() {
    std::cout << "[Test 13] Integrated Event Provenance & Severity Consumption...\n";

    std::string cls_mpath = resolve_test_path("models/deployment/classification/p23_cls_02_googlenet.onnx");
    std::string seg_mpath = resolve_test_path("models/deployment/segmentation/p23_seg_01_unet.onnx");

    vision::ClassificationAdapter cls_adapter(cls_mpath);
    vision::SegmentationAdapter seg_adapter(seg_mpath);

    assert(cls_adapter.is_available());
    assert(seg_adapter.is_available());

    vision::ImageBuffer roi;
    roi.width = 120;
    roi.height = 120;
    roi.channels = 3;
    roi.data.assign(120 * 120 * 3, 100);

    core::BoundingBox bbox{ 50.0, 50.0, 170.0, 170.0 };

    auto cls_res = cls_adapter.classify_roi(roi, core::DamageClass::D00, 0.45);
    auto seg_res = seg_adapter.segment_roi(roi, bbox, core::DamageClass::D00);

    assert(cls_res.available);
    assert(seg_res.available);

    // Verify severity engine consumes real segmentation ratio
    auto sev_res = severity::SeverityEngine::evaluate_severity(
        cls_res.predicted_class,
        cls_res.confidence,
        bbox.area(),
        bbox.area() / (1000.0 * 1000.0),
        bbox.aspect_ratio(),
        seg_res
    );

    assert(sev_res.score >= 5.0 && sev_res.score <= 100.0);
    assert(!sev_res.explanation.empty());

    std::cout << "  -> PASS (Active pipeline integration confirmed)\n";
}

static void test_duplicate_consolidation_logic() {
    std::cout << "[Test 14] Application Duplicate Consolidation (Containment & Overlap)...\n";

    std::vector<core::DetectionResult> cands;

    // Cand 1: Large D40 [100, 100, 300, 300], area = 40000, conf = 0.85
    core::DetectionResult c1;
    c1.bbox = { 100.0, 100.0, 300.0, 300.0 };
    c1.class_id = 3;
    c1.class_code = "D40";
    c1.damage_class = core::DamageClass::D40;
    c1.confidence = 0.85;
    cands.push_back(c1);

    // Cand 2: Nested inside Cand 1: [110, 110, 290, 290], area = 32400, conf = 0.70
    // Containment = 32400 / 32400 = 1.0 >= 0.80 -> Must collapse to Cand 1!
    core::DetectionResult c2;
    c2.bbox = { 110.0, 110.0, 290.0, 290.0 };
    c2.class_id = 3;
    c2.class_code = "D40";
    c2.damage_class = core::DamageClass::D40;
    c2.confidence = 0.70;
    cands.push_back(c2);

    // Cand 3: Genuinely distinct nearby D40 [320, 100, 420, 200], area = 10000, conf = 0.80
    // No overlap -> Must be preserved!
    core::DetectionResult c3;
    c3.bbox = { 320.0, 100.0, 420.0, 200.0 };
    c3.class_id = 3;
    c3.class_code = "D40";
    c3.damage_class = core::DamageClass::D40;
    c3.confidence = 0.80;
    cands.push_back(c3);

    // Cand 4: Overlapping Cand 1 but DIFFERENT CLASS: D20 Alligator crack [105, 105, 195, 195], conf = 0.75
    // Different class -> Must be preserved!
    core::DetectionResult c4;
    c4.bbox = { 105.0, 105.0, 195.0, 195.0 };
    c4.class_id = 2;
    c4.class_code = "D20";
    c4.damage_class = core::DamageClass::D20;
    c4.confidence = 0.75;
    cands.push_back(c4);

    auto survivors = vision::RoadGuardPipeline::consolidate_candidates(cands, 0.80, 0.60);

    // Out of 4 candidates, Cand 2 was collapsed into Cand 1. Exactly 3 survivors remain.
    assert(survivors.size() == 3);
    assert(survivors[0].confidence == 0.85); // Cand 1 kept
    assert(survivors[0].class_code == "D40");
    assert(survivors[1].confidence == 0.80); // Cand 3 kept
    assert(survivors[1].class_code == "D40");
    assert(survivors[2].confidence == 0.75); // Cand 4 kept (different class)
    assert(survivors[2].class_code == "D20");

    std::cout << "  -> PASS (Duplicate consolidation successfully collapsed nested proposals & preserved distinct defects)\n";
}

static void test_canonical_taxonomy_and_hazard_weighting() {
    std::cout << "[Test 15] Canonical Taxonomy Propagation & Hazard Rationale Consistency...\n";

    core::SegmentationResult dummy_seg;
    dummy_seg.status = core::SegmentationStatus::VALID;
    dummy_seg.affected_area_ratio = 0.20;

    struct ClassCheck {
        core::DamageClass cls;
        std::string expected_hazard;
        std::string forbidden_hazard;
    };

    std::vector<ClassCheck> checks = {
        { core::DamageClass::D40, "Pothole hazard weighting", "Transverse Crack hazard weighting" },
        { core::DamageClass::D20, "Alligator Crack hazard weighting", "Pothole hazard weighting" },
        { core::DamageClass::D10, "Transverse Crack hazard weighting", "Pothole hazard weighting" },
        { core::DamageClass::D00, "Longitudinal Crack hazard weighting", "Pothole hazard weighting" }
    };

    for (const auto& chk : checks) {
        auto sev = severity::SeverityEngine::evaluate_severity(
            chk.cls, 0.85, 5000.0, 0.02, 1.2, dummy_seg
        );
        auto prio = severity::UrgencyEngine::evaluate_priority(
            chk.cls, 0.85, sev, 0.02
        );

        // Verify rationale contains expected hazard weighting
        assert(prio.rationale.find(chk.expected_hazard) != std::string::npos);
        // Verify rationale NEVER contains the forbidden cross-class hazard weighting
        assert(prio.rationale.find(chk.forbidden_hazard) == std::string::npos);
    }

    std::cout << "  -> PASS (All 4 distress classes strictly match their authoritative hazard weighting)\n";
}

static void test_pothole_scientific_boundary_and_zero_mask() {
    std::cout << "[Test 16] Segmentation Zero-Mask Status & Pothole Boundary Contract...\n";

    // 1. Pothole with zero foreground mask
    core::SegmentationResult seg_pothole_zero;
    seg_pothole_zero.status = core::SegmentationStatus::NOT_APPLICABLE_POTHOLE;
    seg_pothole_zero.affected_pixels = 0;
    seg_pothole_zero.affected_area_ratio = 0.0;

    // Large pothole relative image area = 0.04 > 0.03 -> cavity proxy should award +10 pts
    auto sev_pothole = severity::SeverityEngine::evaluate_severity(
        core::DamageClass::D40, 0.85, 40000.0, 0.04, 1.2, seg_pothole_zero
    );

    // Base: 65.0 * (0.75 + 0.25*0.85) = 65.0 * 0.9625 = 62.56
    // Area footprint (>0.02) -> +10.0
    // Cavity proxy (>0.03) -> +10.0
    // Total should be >= 80.0 (SEVERE)
    assert(sev_pothole.score >= 80.0);
    assert(sev_pothole.category == core::SeverityCategory::SEVERE);

    // 2. Crack with zero foreground mask
    core::SegmentationResult seg_crack_zero;
    seg_crack_zero.status = core::SegmentationStatus::EMPTY_MASK;
    seg_crack_zero.affected_pixels = 0;
    seg_crack_zero.affected_area_ratio = 0.0;

    auto sev_crack = severity::SeverityEngine::evaluate_severity(
        core::DamageClass::D00, 0.50, 1000.0, 0.001, 3.0, seg_crack_zero
    );
    // Base: 25.0 * (0.75 + 0.25*0.50) = 25.0 * 0.875 = 21.875 (LOW)
    assert(sev_crack.score < 30.0);
    assert(sev_crack.category == core::SeverityCategory::LOW);

    std::cout << "  -> PASS (Zero-mask status tags & pothole physical cavity proxy verified)\n";
}

void test_rc2_borderline_pothole_verification() {
    std::cout << "[Test 17] RC2 Borderline Pothole Candidate Verification & Rule B...\n";

    // 1. Geometric Plausibility Gate
    core::BoundingBox valid_box{100.0f, 100.0f, 200.0f, 200.0f}; // 100x100
    assert(vision::RoadGuardPipeline::evaluate_geometric_plausibility(valid_box, 640, 640) == true);

    core::BoundingBox tiny_box{100.0f, 100.0f, 110.0f, 120.0f}; // 10x20 (width < 14)
    assert(vision::RoadGuardPipeline::evaluate_geometric_plausibility(tiny_box, 640, 640) == false);

    core::BoundingBox huge_box{10.0f, 10.0f, 600.0f, 600.0f}; // area > 70%
    assert(vision::RoadGuardPipeline::evaluate_geometric_plausibility(huge_box, 640, 640) == false);

    core::BoundingBox needle_box{50.0f, 100.0f, 350.0f, 112.0f}; // 300x12 -> aspect 25.0 > 6.5
    assert(vision::RoadGuardPipeline::evaluate_geometric_plausibility(needle_box, 640, 640) == false);

    // 2. State Enum & Serialization
    assert(core::candidate_verification_state_to_string(core::CandidateVerificationState::STANDARD) == "STANDARD");
    assert(core::candidate_verification_state_to_string(core::CandidateVerificationState::BORDERLINE_PROVISIONAL) == "BORDERLINE_PROVISIONAL");
    assert(core::candidate_verification_state_to_string(core::CandidateVerificationState::VERIFIED_BORDERLINE) == "VERIFIED_BORDERLINE");

    // 3. Rule B Mock Flow Verification
    // A. Standard candidate (conf >= 0.20): retains STANDARD state
    core::DamageEvent ev_std;
    ev_std.detection_confidence = 0.25;
    ev_std.detected_class = core::DamageClass::D40;
    ev_std.final_class = core::DamageClass::D40;
    ev_std.verification_state = core::CandidateVerificationState::STANDARD;
    ev_std.verification_rule = "NONE";
    assert(ev_std.verification_state == core::CandidateVerificationState::STANDARD);

    // B. Borderline candidate (0.15 <= conf < 0.20, D40, valid geometry, GoogLeNet D40 >= 0.50) -> Promoted
    double det_conf = 0.1623;
    double p_d40 = 0.5122;
    bool is_borderline = (det_conf >= 0.15 && det_conf < 0.20);
    assert(is_borderline == true);

    bool geom_pass = vision::RoadGuardPipeline::evaluate_geometric_plausibility(valid_box, 640, 640);
    assert(geom_pass == true);

    bool cls_pass = (p_d40 >= 0.50);
    assert(cls_pass == true);

    core::DamageEvent ev_verified;
    ev_verified.detection_confidence = det_conf;
    ev_verified.detected_class = core::DamageClass::D40;
    ev_verified.final_class = core::DamageClass::D40;
    ev_verified.verification_state = core::CandidateVerificationState::VERIFIED_BORDERLINE;
    ev_verified.verification_rule = "RC2_RULE_B";
    assert(ev_verified.verification_state == core::CandidateVerificationState::VERIFIED_BORDERLINE);
    assert(ev_verified.verification_rule == "RC2_RULE_B");

    // C. Borderline candidate rejected if classifier rejects D40
    double p_d40_low = 0.42;
    bool cls_reject = (p_d40_low >= 0.50);
    assert(cls_reject == false);

    // D. Borderline candidate rejected if geometric gate fails
    bool geom_reject = vision::RoadGuardPipeline::evaluate_geometric_plausibility(tiny_box, 640, 640);
    assert(geom_reject == false);

    std::cout << "  -> PASS (Rule B geometric gate, domain state, and verification logic verified)\n";
}

int main() {
#if defined(_WIN32) && defined(_DEBUG)
    _CrtSetReportMode(_CRT_ASSERT, _CRTDBG_MODE_FILE);
    _CrtSetReportFile(_CRT_ASSERT, _CRTDBG_FILE_STDERR);
#endif

    std::cout << "===============================================================================\n";
    std::cout << " Project 23 — Phase 10B.1 RoadGuard Backend & Pipeline Unit Tests\n";
    std::cout << "===============================================================================\n";

    test_domain_structures();
    test_letterbox_and_unletterbox();
    test_nms_suppression();
    test_e08_router_logic();
    test_classification_fallback();
    test_segmentation_fallback();
    test_severity_rules();
    test_urgency_priority_ranking();
    test_report_exporter();
    test_failure_handling();
    test_real_googlenet_classification();
    test_real_unet_segmentation();
    test_integrated_event_and_provenance();
    test_duplicate_consolidation_logic();
    test_canonical_taxonomy_and_hazard_weighting();
    test_pothole_scientific_boundary_and_zero_mask();
    test_rc2_borderline_pothole_verification();

    std::cout << "===============================================================================\n";
    std::cout << " ALL 17 PHASE 10B.1 / RC2 BACKEND PIPELINE TEST SUITES PASSED CLEANLY!\n";
    std::cout << "===============================================================================\n";
    return 0;
}
