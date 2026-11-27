#pragma once

#include "roadguard/core/domain_types.hpp"
#include <string>
#include <vector>

namespace roadguard::severity {

/**
 * @brief Transparent, deterministic road distress severity estimation engine.
 * 
 * Implements standard municipal engineering severity criteria aligned with ASTM D6433:
 * - Structural cavity hazards (D40 Pothole) have elevated baseline severity.
 * - Fatigue cracking (D20 Alligator) indicates structural base failure.
 * - Linear cracking (D00 Longitudinal, D10 Transverse) indicates joint/thermal stress.
 * - Severity scores range from 0.0 to 100.0, classified into LOW, MODERATE, HIGH, SEVERE.
 */
class SeverityEngine {
public:
    SeverityEngine() = default;

    /// Calculate severity for a single detected defect instance
    [[nodiscard]] static core::SeverityResult evaluate_severity(
        core::DamageClass damage_class,
        double detection_confidence,
        double bbox_area_px,
        double relative_image_area,
        double aspect_ratio,
        const core::SegmentationResult& segmentation
    );

    /// Map numeric severity score to category
    [[nodiscard]] static core::SeverityCategory score_to_category(double score) noexcept;
};

} // namespace roadguard::severity
