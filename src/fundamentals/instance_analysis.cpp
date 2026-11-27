#include "roadguard/fundamentals/instance_analysis.hpp"
#include <stdexcept>
#include <numeric>

namespace roadguard::fundamentals {

InstanceFeatures InstanceAnalyzer::analyze_instance(
    const InstanceDetection& det,
    double image_width,
    double image_height
) {
    if (image_width <= 0.0 || image_height <= 0.0) {
        throw std::invalid_argument("InstanceAnalyzer: image dimensions must be positive.");
    }

    double w = det.bbox.width();
    double h = det.bbox.height();
    double area = det.bbox.area();
    double aspect = det.bbox.aspect_ratio();

    double total_img_area = image_width * image_height;
    double rel_area = (total_img_area > 0.0) ? (area / total_img_area) : 0.0;

    return InstanceFeatures{
        det.class_id,
        det.class_name,
        det.confidence,
        w,
        h,
        area,
        aspect,
        rel_area
    };
}

FrameInstanceSummary InstanceAnalyzer::summarize_frame(
    const std::vector<InstanceDetection>& detections,
    double image_width,
    double image_height
) {
    FrameInstanceSummary summary;
    summary.total_instances = detections.size();

    if (detections.empty()) {
        return summary;
    }

    double conf_sum = 0.0;
    double total_rel_area = 0.0;
    summary.instances.reserve(detections.size());

    for (const auto& det : detections) {
        auto feat = analyze_instance(det, image_width, image_height);
        summary.instances.push_back(feat);

        summary.class_counts[det.class_name]++;
        conf_sum += det.confidence;
        total_rel_area += feat.relative_image_area;
    }

    summary.mean_confidence = conf_sum / static_cast<double>(detections.size());
    summary.total_relative_damage_area = total_rel_area;

    return summary;
}

} // namespace roadguard::fundamentals
