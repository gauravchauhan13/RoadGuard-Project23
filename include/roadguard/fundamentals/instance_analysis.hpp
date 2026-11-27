#pragma once

#include <string>
#include <vector>
#include <map>

namespace roadguard::fundamentals {

/**
 * @brief Axis-aligned bounding box coordinates in image space (pixel coordinates).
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
};

/**
 * @brief Raw instance detection result from an object detection model (e.g. YOLO, RetinaNet).
 */
struct InstanceDetection {
    int class_id{0};
    std::string class_name;
    double confidence{0.0};
    BoundingBox bbox;
};

/**
 * @brief Derived geometric and statistical instance features.
 * 
 * STRICT SCIENTIFIC RULE:
 * All dimensions are reported strictly in IMAGE PIXEL SPACE and RELATIVE IMAGE FRACTION.
 * NO physical square meters or metric physical units are reported without explicit
 * camera calibration and homography parameters.
 */
struct InstanceFeatures {
    int class_id{0};
    std::string class_name;
    double confidence{0.0};
    double bbox_width_px{0.0};
    double bbox_height_px{0.0};
    double bbox_area_px{0.0};
    double aspect_ratio{0.0};
    double relative_image_area{0.0}; // bbox_area / (image_width * image_height)
};

/**
 * @brief Frame-level aggregate summary of detected instances.
 */
struct FrameInstanceSummary {
    size_t total_instances{0};
    std::map<std::string, size_t> class_counts;
    double mean_confidence{0.0};
    double total_relative_damage_area{0.0};
    std::vector<InstanceFeatures> instances;
};

/**
 * @brief Instance-Level Geometric and Statistical Analysis Engine.
 */
class InstanceAnalyzer {
public:
    /// Compute derived geometric features for a single detection instance
    static InstanceFeatures analyze_instance(
        const InstanceDetection& det,
        double image_width,
        double image_height
    );

    /// Summarize all detected instances across an image frame
    static FrameInstanceSummary summarize_frame(
        const std::vector<InstanceDetection>& detections,
        double image_width,
        double image_height
    );
};

} // namespace roadguard::fundamentals
