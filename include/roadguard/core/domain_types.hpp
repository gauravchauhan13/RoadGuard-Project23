#pragma once

#include <string>
#include <vector>
#include <map>
#include <optional>
#include <cstdint>

namespace roadguard::core {

/**
 * @brief Axis-aligned bounding box coordinates in image pixel space.
 */
struct BoundingBox {
    double x_min{0.0};
    double y_min{0.0};
    double x_max{0.0};
    double y_max{0.0};

    [[nodiscard]] double width() const noexcept { return (x_max >= x_min) ? (x_max - x_min) : 0.0; }
    [[nodiscard]] double height() const noexcept { return (y_max >= y_min) ? (y_max - y_min) : 0.0; }
    [[nodiscard]] double area() const noexcept { return width() * height(); }
    [[nodiscard]] double aspect_ratio() const noexcept { return (height() > 0.0) ? (width() / height()) : 0.0; }
    [[nodiscard]] double center_x() const noexcept { return 0.5 * (x_min + x_max); }
    [[nodiscard]] double center_y() const noexcept { return 0.5 * (y_min + y_max); }
};

/**
 * @brief Road distress class taxonomy (RDD2022 / Project 23).
 */
enum class DamageClass {
    D00 = 0, // Longitudinal Cracking
    D10 = 1, // Transverse Cracking
    D20 = 2, // Alligator Fatigue Cracking
    D40 = 3  // Pothole / Structural Cavity
};

[[nodiscard]] inline std::string damage_class_to_string(DamageClass cls) {
    switch (cls) {
        case DamageClass::D00: return "D00";
        case DamageClass::D10: return "D10";
        case DamageClass::D20: return "D20";
        case DamageClass::D40: return "D40";
        default: return "UNKNOWN";
    }
}

[[nodiscard]] inline std::string damage_class_name(DamageClass cls) {
    switch (cls) {
        case DamageClass::D00: return "Longitudinal Crack";
        case DamageClass::D10: return "Transverse Crack";
        case DamageClass::D20: return "Alligator Crack";
        case DamageClass::D40: return "Pothole";
        default: return "Unknown Distress";
    }
}

[[nodiscard]] inline DamageClass damage_class_from_id(int id) {
    switch (id) {
        case 0: return DamageClass::D00;
        case 1: return DamageClass::D10;
        case 2: return DamageClass::D20;
        case 3: return DamageClass::D40;
        default: return DamageClass::D00;
    }
}

/**
 * @brief Damage severity assessment categories (ASTM D6433 aligned).
 */
enum class SeverityCategory {
    LOW = 0,
    MODERATE = 1,
    HIGH = 2,
    SEVERE = 3
};

[[nodiscard]] inline std::string severity_category_to_string(SeverityCategory cat) {
    switch (cat) {
        case SeverityCategory::LOW: return "LOW";
        case SeverityCategory::MODERATE: return "MODERATE";
        case SeverityCategory::HIGH: return "HIGH";
        case SeverityCategory::SEVERE: return "SEVERE";
        default: return "UNKNOWN";
    }
}

/**
 * @brief Maintenance priority ranking categories.
 */
enum class MaintenancePriorityCategory {
    LOW = 0,
    MEDIUM = 1,
    HIGH = 2,
    CRITICAL = 3
};

[[nodiscard]] inline std::string maintenance_priority_to_string(MaintenancePriorityCategory prio) {
    switch (prio) {
        case MaintenancePriorityCategory::LOW: return "LOW";
        case MaintenancePriorityCategory::MEDIUM: return "MEDIUM";
        case MaintenancePriorityCategory::HIGH: return "HIGH";
        case MaintenancePriorityCategory::CRITICAL: return "CRITICAL";
        default: return "UNKNOWN";
    }
}

/**
 * @brief Candidate verification state distinguishing standard detections from borderline candidates (RC2).
 */
enum class CandidateVerificationState {
    STANDARD = 0,
    BORDERLINE_PROVISIONAL = 1,
    VERIFIED_BORDERLINE = 2
};

[[nodiscard]] inline std::string candidate_verification_state_to_string(CandidateVerificationState s) {
    switch (s) {
        case CandidateVerificationState::STANDARD: return "STANDARD";
        case CandidateVerificationState::BORDERLINE_PROVISIONAL: return "BORDERLINE_PROVISIONAL";
        case CandidateVerificationState::VERIFIED_BORDERLINE: return "VERIFIED_BORDERLINE";
        default: return "STANDARD";
    }
}

/**
 * @brief Defect detection result from the frozen E08 detector ensemble.
 */
struct DetectionResult {
    BoundingBox bbox;
    DamageClass damage_class{DamageClass::D00};
    int class_id{0};
    std::string class_code{"D00"};
    double confidence{0.0};
    std::string detector_identity{"RoadGuard-E08"};
    std::string specialist_selected{"E01"};
    double delta_d40{0.0};
};

/**
 * @brief Defect classification result from the secondary classifier.
 */
struct ClassificationResult {
    bool available{false};
    DamageClass predicted_class{DamageClass::D00};
    std::string class_code{"D00"};
    double confidence{0.0};
    std::vector<double> class_probabilities; // [D00, D10, D20, D40]
    std::string model_identity{"P23-CLS-02 (GoogLeNet)"};
    std::string note;
};

/**
 * @brief Segmentation state indicators distinguishing valid masks from empty/inapplicable states.
 */
enum class SegmentationStatus {
    VALID = 0,
    EMPTY_MASK = 1,
    NOT_APPLICABLE_POTHOLE = 2,
    INFERENCE_FAILED = 3,
    INVALID_ROI = 4
};

[[nodiscard]] inline std::string segmentation_status_to_string(SegmentationStatus s) {
    switch (s) {
        case SegmentationStatus::VALID: return "VALID";
        case SegmentationStatus::EMPTY_MASK: return "EMPTY_MASK";
        case SegmentationStatus::NOT_APPLICABLE_POTHOLE: return "NOT_APPLICABLE_POTHOLE";
        case SegmentationStatus::INFERENCE_FAILED: return "INFERENCE_FAILED";
        case SegmentationStatus::INVALID_ROI: return "INVALID_ROI";
        default: return "UNKNOWN";
    }
}

/**
 * @brief Defect segmentation result from the semantic boundary model.
 */
struct SegmentationResult {
    bool available{false};
    SegmentationStatus status{SegmentationStatus::VALID};
    double frozen_threshold{0.5};
    uint32_t affected_pixels{0};
    uint32_t roi_total_pixels{0};
    double affected_area_ratio{0.0}; // affected_pixels / roi_total_pixels
    std::string model_identity{"P23-SEG-01 (U-Net)"};
    std::string note;
};

/**
 * @brief Municipal severity evaluation result.
 */
struct SeverityResult {
    double score{0.0}; // 0.0 to 100.0
    SeverityCategory category{SeverityCategory::LOW};
    std::string category_string{"LOW"};
    std::string explanation;
    std::vector<std::string> contributing_factors;
};

/**
 * @brief Municipal maintenance priority ranking result.
 */
struct MaintenancePriorityResult {
    double priority_score{0.0}; // 0.0 to 100.0 (higher = more urgent)
    MaintenancePriorityCategory category{MaintenancePriorityCategory::LOW};
    std::string category_string{"LOW"};
    std::string rationale;
    std::vector<std::string> context_notes;
};

/**
 * @brief Central application-level damage event representation.
 * 
 * Provides an immutable, auditable record connecting the detected defect
 * instance to all derived metrics, provenance, and municipal decisions.
 */
struct DamageEvent {
    std::string event_id;
    std::string source_image_path;
    std::string timestamp_iso;
    
    // Detection details
    BoundingBox bbox;
    DamageClass detected_class{DamageClass::D00};
    std::string detected_class_code{"D00"};
    double detection_confidence{0.0};
    std::string detector_provenance{"RoadGuard-E08"};
    std::string specialist_provenance{"E01"};

    // Classification details
    ClassificationResult classification;

    // Final Authoritative Class (selected from GoogLeNet refinement when available)
    DamageClass final_class{DamageClass::D00};
    std::string final_class_code{"D00"};
    std::string final_class_name{"Longitudinal Crack"};
    std::string final_class_source{"RoadGuard-E08 (Detector)"};
    double final_confidence{0.0};

    // Segmentation details
    SegmentationResult segmentation;

    // Geometric properties (in image space)
    double image_width{0.0};
    double image_height{0.0};
    double bbox_area_px{0.0};
    double relative_image_area{0.0}; // bbox_area / (image_width * image_height)
    double aspect_ratio{0.0};

    // Municipal assessment
    SeverityResult severity;
    MaintenancePriorityResult maintenance_priority;

    // Optional telemetry / location metadata
    std::optional<double> latitude;
    std::optional<double> longitude;
    std::optional<std::string> road_segment_id;

    // Optional sequence forecast
    std::optional<double> forecasted_pci_2yr;

    // Candidate verification state (RC2 Borderline Candidate Verification)
    CandidateVerificationState verification_state{CandidateVerificationState::STANDARD};
    std::string verification_rule{"NONE"};

    // Governance & limitations
    std::vector<std::string> warnings;
};

/**
 * @brief Aggregate summary metrics for an analyzed image frame.
 */
struct ImageAnalysisSummary {
    size_t total_defects{0};
    size_t critical_defects{0};
    size_t high_priority_defects{0};
    double average_severity_score{0.0};
    double max_urgency_score{0.0};
    double total_damaged_area_ratio{0.0};
    std::map<std::string, size_t> class_counts;
    std::string router_selection{"E01"};
    double router_delta_d40{0.0};
    double total_pipeline_latency_ms{0.0};
    double detection_latency_ms{0.0};
    double assessment_latency_ms{0.0};
};

/**
 * @brief Complete output container for a still-image inspection run.
 */
struct ImageAnalysisResult {
    std::string analysis_id;
    std::string source_image_path;
    std::string annotated_image_path;
    std::string json_report_path;
    std::string csv_report_path;
    std::string timestamp_iso;
    uint32_t image_width{0};
    uint32_t image_height{0};

    ImageAnalysisSummary summary;
    std::vector<DamageEvent> events;
    std::vector<std::string> system_warnings;
};

/**
 * @brief Discrete observation of a defect within a single frame track.
 */
struct TrackObservation {
    size_t frame_index{0};
    double timestamp_seconds{0.0};
    BoundingBox bbox;
    double confidence{0.0};
    DamageEvent event;
    std::optional<double> latitude;
    std::optional<double> longitude;
};

/**
 * @brief Unique, deduplicated damage event tracked across video frames.
 */
struct TrackedDefect {
    std::string track_id;                  // "RG-EVENT-000001"
    DamageClass damage_class{DamageClass::D00};
    std::string class_code{"D00"};
    
    size_t first_frame_index{0};
    size_t last_frame_index{0};
    double first_timestamp_seconds{0.0};
    double last_timestamp_seconds{0.0};
    size_t observation_count{0};

    double max_confidence{0.0};
    double mean_confidence{0.0};
    DamageEvent representative_event;      // Best observation (highest confidence)
    
    // Geotagging
    std::optional<double> latitude;
    std::optional<double> longitude;
    double geotag_sync_error_seconds{0.0};
    std::string sync_quality{"NONE"};

    // Trajectory observations
    std::vector<TrackObservation> observations;

    // Municipal assessment aggregation
    double peak_severity_score{0.0};
    SeverityCategory severity_category{SeverityCategory::LOW};
    MaintenancePriorityCategory priority_category{MaintenancePriorityCategory::LOW};
    std::string priority_string{"LOW"};
};

/**
 * @brief Aggregate summary metrics for a processed video inspection run.
 */
struct VideoAnalysisSummary {
    size_t total_frames{0};
    size_t sampled_frames{0};
    double video_duration_seconds{0.0};
    double fps{0.0};
    double analysis_fps{0.0};
    size_t total_raw_detections{0};
    size_t unique_defects_count{0};
    size_t critical_defects_count{0};
    size_t high_priority_defects_count{0};
    size_t geotagged_events_count{0};
    std::map<std::string, size_t> class_counts;
    double processing_time_seconds{0.0};
};

/**
 * @brief Complete output container for a video inspection run.
 */
struct VideoAnalysisResult {
    std::string analysis_id;
    std::string video_path;
    std::string telemetry_path;
    std::string annotated_video_path;
    std::string json_report_path;
    std::string csv_report_path;
    std::string timestamp_iso;

    VideoAnalysisSummary summary;
    std::vector<TrackedDefect> unique_events;
    std::vector<std::string> system_warnings;
};

} // namespace roadguard::core
