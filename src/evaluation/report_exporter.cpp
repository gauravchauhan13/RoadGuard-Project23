#include "roadguard/evaluation/report_exporter.hpp"
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>

namespace roadguard::evaluation {

static std::string escape_json(const std::string& s) {
    std::ostringstream o;
    for (char c : s) {
        if (c == '"') o << "\\\"";
        else if (c == '\\') o << "\\\\";
        else if (c == '\b') o << "\\b";
        else if (c == '\f') o << "\\f";
        else if (c == '\n') o << "\\n";
        else if (c == '\r') o << "\\r";
        else if (c == '\t') o << "\\t";
        else if ('\x00' <= c && c <= '\x1f') {
            o << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c);
        } else {
            o << c;
        }
    }
    return o.str();
}

bool ReportExporter::export_json(
    const std::string& output_path,
    const core::ImageAnalysisResult& result,
    bool pretty_print
) {
    std::ofstream ofs(output_path);
    if (!ofs.is_open()) return false;

    const std::string ind = pretty_print ? "  " : "";
    const std::string ind2 = pretty_print ? "    " : "";
    const std::string ind3 = pretty_print ? "      " : "";
    const std::string ind4 = pretty_print ? "        " : "";
    const std::string nl = pretty_print ? "\n" : "";

    ofs << "{" << nl;
    ofs << ind << "\"analysis_id\": \"" << escape_json(result.analysis_id) << "\"," << nl;
    ofs << ind << "\"source_image_path\": \"" << escape_json(result.source_image_path) << "\"," << nl;
    ofs << ind << "\"annotated_image_path\": \"" << escape_json(result.annotated_image_path) << "\"," << nl;
    ofs << ind << "\"timestamp_iso\": \"" << escape_json(result.timestamp_iso) << "\"," << nl;
    ofs << ind << "\"image_dimensions\": [" << result.image_width << ", " << result.image_height << "]," << nl;
    
    // Model provenance
    ofs << ind << "\"models\": {" << nl;
    ofs << ind2 << "\"detection\": \"RoadGuard-E08 (YOLOv8n + YOLO11n Confidence Router)\"," << nl;
    ofs << ind2 << "\"router_selected_specialist\": \"" << escape_json(result.summary.router_selection) << "\"," << nl;
    ofs << ind2 << "\"router_delta_d40\": " << std::fixed << std::setprecision(6) << result.summary.router_delta_d40 << "," << nl;
    ofs << ind2 << "\"classification\": \"P23-CLS-02 (GoogLeNet) [ACTIVE ONNX Inference]\"," << nl;
    ofs << ind2 << "\"segmentation\": \"P23-SEG-01 (U-Net) [ACTIVE ONNX Inference at Frozen Threshold 0.5]\"" << nl;
    ofs << ind << "}," << nl;

    // Summary
    ofs << ind << "\"summary\": {" << nl;
    ofs << ind2 << "\"total_defects\": " << result.summary.total_defects << "," << nl;
    ofs << ind2 << "\"critical_defects\": " << result.summary.critical_defects << "," << nl;
    ofs << ind2 << "\"high_priority_defects\": " << result.summary.high_priority_defects << "," << nl;
    ofs << ind2 << "\"average_severity_score\": " << std::fixed << std::setprecision(2) << result.summary.average_severity_score << "," << nl;
    ofs << ind2 << "\"max_urgency_score\": " << std::fixed << std::setprecision(2) << result.summary.max_urgency_score << "," << nl;
    ofs << ind2 << "\"total_damaged_area_ratio\": " << std::fixed << std::setprecision(6) << result.summary.total_damaged_area_ratio << "," << nl;
    ofs << ind2 << "\"class_counts\": {" << nl;
    size_t cc_idx = 0;
    for (const auto& [cname, cnt] : result.summary.class_counts) {
        ofs << ind3 << "\"" << escape_json(cname) << "\": " << cnt;
        if (++cc_idx < result.summary.class_counts.size()) ofs << ",";
        ofs << nl;
    }
    ofs << ind2 << "}," << nl;
    ofs << ind2 << "\"latencies_ms\": {" << nl;
    ofs << ind3 << "\"total\": " << std::fixed << std::setprecision(2) << result.summary.total_pipeline_latency_ms << "," << nl;
    ofs << ind3 << "\"detection\": " << result.summary.detection_latency_ms << "," << nl;
    ofs << ind3 << "\"assessment\": " << result.summary.assessment_latency_ms << nl;
    ofs << ind2 << "}" << nl;
    ofs << ind << "}," << nl;

    // Events array
    ofs << ind << "\"events\": [" << nl;
    for (size_t i = 0; i < result.events.size(); ++i) {
        const auto& ev = result.events[i];
        ofs << ind2 << "{" << nl;
        ofs << ind3 << "\"event_id\": \"" << escape_json(ev.event_id) << "\"," << nl;
        ofs << ind3 << "\"damage_class\": \"" << escape_json(ev.final_class_code.empty() ? ev.detected_class_code : ev.final_class_code) << "\"," << nl;
        ofs << ind3 << "\"damage_name\": \"" << escape_json(ev.final_class_name.empty() ? core::damage_class_name(ev.detected_class) : ev.final_class_name) << "\"," << nl;
        ofs << ind3 << "\"final_class_source\": \"" << escape_json(ev.final_class_source.empty() ? "RoadGuard-E08 (Detector)" : ev.final_class_source) << "\"," << nl;
        ofs << ind3 << "\"confidence\": " << std::fixed << std::setprecision(4) << ((ev.final_confidence > 0.0) ? ev.final_confidence : ev.detection_confidence) << "," << nl;
        ofs << ind3 << "\"detection_confidence\": " << std::fixed << std::setprecision(4) << ev.detection_confidence << "," << nl;
        
        // Verification metadata (RC2 Borderline Candidate Verification)
        ofs << ind3 << "\"verification\": {" << nl;
        ofs << ind4 << "\"state\": \"" << core::candidate_verification_state_to_string(ev.verification_state) << "\"," << nl;
        ofs << ind4 << "\"rule\": \"" << escape_json(ev.verification_rule) << "\"," << nl;
        ofs << ind4 << "\"detector_confidence\": " << std::fixed << std::setprecision(4) << ev.detection_confidence << "," << nl;
        ofs << ind4 << "\"classifier_class\": \"" << escape_json(ev.classification.class_code) << "\"," << nl;
        ofs << ind4 << "\"classifier_confidence\": " << std::fixed << std::setprecision(4) << ev.classification.confidence << nl;
        ofs << ind3 << "}," << nl;
        
        // Bounding box
        ofs << ind3 << "\"bounding_box\": {" << nl;
        ofs << ind4 << "\"x_min\": " << std::fixed << std::setprecision(1) << ev.bbox.x_min << "," << nl;
        ofs << ind4 << "\"y_min\": " << ev.bbox.y_min << "," << nl;
        ofs << ind4 << "\"x_max\": " << ev.bbox.x_max << "," << nl;
        ofs << ind4 << "\"y_max\": " << ev.bbox.y_max << "," << nl;
        ofs << ind4 << "\"width_px\": " << ev.bbox.width() << "," << nl;
        ofs << ind4 << "\"height_px\": " << ev.bbox.height() << "," << nl;
        ofs << ind4 << "\"area_px\": " << ev.bbox.area() << "," << nl;
        ofs << ind4 << "\"relative_image_area\": " << std::fixed << std::setprecision(6) << ev.relative_image_area << nl;
        ofs << ind3 << "}," << nl;

        // Detection provenance
        ofs << ind3 << "\"detection\": {" << nl;
        ofs << ind4 << "\"model\": \"" << escape_json(ev.detector_provenance) << "\"," << nl;
        ofs << ind4 << "\"specialist\": \"" << escape_json(ev.specialist_provenance) << "\"," << nl;
        ofs << ind4 << "\"class\": \"" << escape_json(ev.detected_class_code) << "\"," << nl;
        ofs << ind4 << "\"confidence\": " << std::fixed << std::setprecision(4) << ev.detection_confidence << nl;
        ofs << ind3 << "}," << nl;

        // Classification
        ofs << ind3 << "\"classification\": {" << nl;
        ofs << ind4 << "\"available\": " << (ev.classification.available ? "true" : "false") << "," << nl;
        ofs << ind4 << "\"model\": \"P23-CLS-02\"," << nl;
        ofs << ind4 << "\"architecture\": \"GoogLeNet\"," << nl;
        ofs << ind4 << "\"class\": \"" << escape_json(ev.classification.class_code) << "\"," << nl;
        ofs << ind4 << "\"confidence\": " << std::fixed << std::setprecision(4) << ev.classification.confidence << "," << nl;
        ofs << ind4 << "\"probabilities\": [";
        for (size_t p_i = 0; p_i < ev.classification.class_probabilities.size(); ++p_i) {
            ofs << std::fixed << std::setprecision(4) << ev.classification.class_probabilities[p_i];
            if (p_i + 1 < ev.classification.class_probabilities.size()) ofs << ", ";
        }
        ofs << "]," << nl;
        ofs << ind4 << "\"note\": \"" << escape_json(ev.classification.note) << "\"" << nl;
        ofs << ind3 << "}," << nl;

        // Segmentation
        ofs << ind3 << "\"segmentation\": {" << nl;
        ofs << ind4 << "\"available\": " << (ev.segmentation.available ? "true" : "false") << "," << nl;
        ofs << ind4 << "\"status\": \"" << core::segmentation_status_to_string(ev.segmentation.status) << "\"," << nl;
        ofs << ind4 << "\"model\": \"P23-SEG-01\"," << nl;
        ofs << ind4 << "\"architecture\": \"UNet-ResNet18\"," << nl;
        ofs << ind4 << "\"threshold\": " << ev.segmentation.frozen_threshold << "," << nl;
        ofs << ind4 << "\"affected_pixels\": " << ev.segmentation.affected_pixels << "," << nl;
        ofs << ind4 << "\"affected_area_ratio\": " << std::fixed << std::setprecision(4) << ev.segmentation.affected_area_ratio << "," << nl;
        if (ev.final_class == core::DamageClass::D40) {
            ofs << ind4 << "\"crack_segmentation_applicable\": false," << nl;
            ofs << ind4 << "\"footprint_proxy\": " << std::fixed << std::setprecision(6) << ev.relative_image_area << "," << nl;
        } else {
            ofs << ind4 << "\"crack_segmentation_applicable\": true," << nl;
        }
        ofs << ind4 << "\"note\": \"" << escape_json(ev.segmentation.note) << "\"" << nl;
        ofs << ind3 << "}," << nl;

        // Severity
        ofs << ind3 << "\"severity\": {" << nl;
        ofs << ind4 << "\"score\": " << std::fixed << std::setprecision(1) << ev.severity.score << "," << nl;
        ofs << ind4 << "\"category\": \"" << escape_json(ev.severity.category_string) << "\"," << nl;
        ofs << ind4 << "\"explanation\": \"" << escape_json(ev.severity.explanation) << "\"," << nl;
        ofs << ind4 << "\"contributing_factors\": [" << nl;
        for (size_t f = 0; f < ev.severity.contributing_factors.size(); ++f) {
            ofs << ind4 << "  \"" << escape_json(ev.severity.contributing_factors[f]) << "\"";
            if (f + 1 < ev.severity.contributing_factors.size()) ofs << ",";
            ofs << nl;
        }
        ofs << ind4 << "]" << nl;
        ofs << ind3 << "}," << nl;

        // Maintenance Priority
        ofs << ind3 << "\"maintenance_priority\": {" << nl;
        ofs << ind4 << "\"priority_score\": " << std::fixed << std::setprecision(1) << ev.maintenance_priority.priority_score << "," << nl;
        ofs << ind4 << "\"category\": \"" << escape_json(ev.maintenance_priority.category_string) << "\"," << nl;
        ofs << ind4 << "\"rationale\": \"" << escape_json(ev.maintenance_priority.rationale) << "\"," << nl;
        ofs << ind4 << "\"context_notes\": [" << nl;
        for (size_t cn = 0; cn < ev.maintenance_priority.context_notes.size(); ++cn) {
            ofs << ind4 << "  \"" << escape_json(ev.maintenance_priority.context_notes[cn]) << "\"";
            if (cn + 1 < ev.maintenance_priority.context_notes.size()) ofs << ",";
            ofs << nl;
        }
        ofs << ind4 << "]" << nl;
        ofs << ind3 << "}" << nl;

        ofs << ind2 << "}";
        if (i + 1 < result.events.size()) ofs << ",";
        ofs << nl;
    }
    ofs << ind << "]," << nl;

    // Responsible AI disclaimer
    ofs << ind << "\"responsible_ai_notice\": \"RoadGuard automated distress ratings are advisory decision-support estimates. Human engineering verification is required before field work-order dispatch.\"" << nl;
    ofs << "}" << nl;

    return true;
}

bool ReportExporter::export_csv(
    const std::string& output_path,
    const core::ImageAnalysisResult& result
) {
    std::ofstream ofs(output_path);
    if (!ofs.is_open()) return false;

    // Header line
    ofs << "event_id,source_image,timestamp,damage_class,damage_name,detection_confidence,"
        << "bbox_x_min,bbox_y_min,bbox_x_max,bbox_y_max,bbox_area_px,relative_area_fraction,"
        << "classification_status,classification_confidence,segmentation_status,affected_area_ratio,"
        << "severity_score,severity_category,priority_score,priority_category,detector_specialist,"
        << "verification_state,latitude,longitude,road_segment_id\n";

    for (const auto& ev : result.events) {
        std::string cls_code = ev.final_class_code.empty() ? ev.detected_class_code : ev.final_class_code;
        std::string cls_name = ev.final_class_name.empty() ? core::damage_class_name(ev.detected_class) : ev.final_class_name;
        double conf = (ev.final_confidence > 0.0) ? ev.final_confidence : ev.detection_confidence;

        ofs << ev.event_id << ","
            << "\"" << ev.source_image_path << "\","
            << ev.timestamp_iso << ","
            << cls_code << ","
            << "\"" << cls_name << "\","
            << std::fixed << std::setprecision(4) << conf << ","
            << std::setprecision(1) << ev.bbox.x_min << ","
            << ev.bbox.y_min << ","
            << ev.bbox.x_max << ","
            << ev.bbox.y_max << ","
            << ev.bbox.area() << ","
            << std::setprecision(6) << ev.relative_image_area << ","
            << (ev.classification.available ? "VERIFIED" : "FALLBACK") << ","
            << std::setprecision(4) << ev.classification.confidence << ","
            << ((cls_code == "D40") ? "NOT_APPLICABLE_POTHOLE" : (ev.segmentation.available ? "VERIFIED" : "FALLBACK")) << ","
            << std::setprecision(4) << ((cls_code == "D40") ? 0.0 : ev.segmentation.affected_area_ratio) << ","
            << std::setprecision(1) << ev.severity.score << ","
            << ev.severity.category_string << ","
            << ev.maintenance_priority.priority_score << ","
            << ev.maintenance_priority.category_string << ","
            << ev.specialist_provenance << ","
            << core::candidate_verification_state_to_string(ev.verification_state) << ",";

        // Telemetry placeholders
        if (ev.latitude.has_value()) ofs << std::setprecision(6) << ev.latitude.value() << ",";
        else ofs << ",";

        if (ev.longitude.has_value()) ofs << std::setprecision(6) << ev.longitude.value() << ",";
        else ofs << ",";

        if (ev.road_segment_id.has_value()) ofs << "\"" << ev.road_segment_id.value() << "\"";

        ofs << "\n";
    }

    return true;
}

std::string ReportExporter::format_console_summary(const core::ImageAnalysisResult& result) {
    std::ostringstream oss;
    oss << "\n+=============================================================================+\n";
    oss << "|            ROADGUARD URBAN PAVEMENT ASSESSMENT REPORT                      |\n";
    oss << "+=============================================================================+\n";
    oss << " Analysis ID:        " << result.analysis_id << "\n";
    oss << " Source Image:       " << result.source_image_path << "\n";
    oss << " Dimensions:         " << result.image_width << " x " << result.image_height << " px\n";
    oss << " Router Decision:    " << result.summary.router_selection 
        << " (Delta D40 max: " << std::fixed << std::setprecision(4) << result.summary.router_delta_d40 << ")\n";
    oss << " Total Defects:      " << result.summary.total_defects << "\n";
    oss << " Critical / High:    " << result.summary.critical_defects << " Critical / " 
        << result.summary.high_priority_defects << " High Priority\n";
    oss << " Average Severity:   " << std::fixed << std::setprecision(1) << result.summary.average_severity_score << " / 100\n";
    oss << " Max Urgency Score:  " << std::fixed << std::setprecision(1) << result.summary.max_urgency_score << " / 100\n";
    oss << " Pipeline Latency:   " << std::fixed << std::setprecision(1) << result.summary.total_pipeline_latency_ms << " ms\n";
    oss << "-----------------------------------------------------------------------------\n";
    oss << " PRIORITY-RANKED DEFECT WORK-ORDER QUEUE:\n";

    if (result.events.empty()) {
        oss << "   (No pavement distress detected above operational confidence threshold)\n";
    } else {
        for (size_t i = 0; i < result.events.size(); ++i) {
            const auto& ev = result.events[i];
            std::string code = ev.final_class_code.empty() ? ev.detected_class_code : ev.final_class_code;
            std::string name = ev.final_class_name.empty() ? core::damage_class_name(ev.detected_class) : ev.final_class_name;
            double conf = (ev.final_confidence > 0.0) ? ev.final_confidence : ev.detection_confidence;
            std::string v_badge = (ev.verification_state == core::CandidateVerificationState::VERIFIED_BORDERLINE)
                ? " [RC2-VERIFIED]" : "";

            oss << "  #" << (i + 1) << " [" << ev.maintenance_priority.category_string << "]"
                << v_badge << " "
                << code << " (" << name << ") "
                << "- Urgency: " << std::fixed << std::setprecision(1) << ev.maintenance_priority.priority_score
                << " | Severity: " << ev.severity.score << " (" << ev.severity.category_string << ") "
                << " | Conf: " << std::fixed << std::setprecision(1) << (conf * 100.0) << "%\n"
                << "     BBox: [" << std::fixed << std::setprecision(0) << ev.bbox.x_min << ", " << ev.bbox.y_min 
                << " to " << ev.bbox.x_max << ", " << ev.bbox.y_max << "] (" << ev.bbox.width() << "x" << ev.bbox.height() << " px)\n"
                << "     Rationale: " << ev.maintenance_priority.rationale << "\n";
        }
    }
    oss << "-----------------------------------------------------------------------------\n";
    oss << " Outputs Generated:\n";
    oss << "  - Annotated Image: " << result.annotated_image_path << "\n";
    oss << "  - JSON Report:     " << result.json_report_path << "\n";
    oss << "  - CSV Work Order:  " << result.csv_report_path << "\n";
    oss << "+=============================================================================+\n";
    return oss.str();
}

} // namespace roadguard::evaluation
