#pragma once

#include "roadguard/core/domain_types.hpp"
#include <string>
#include <vector>
#include <optional>

namespace roadguard::severity {

/**
 * @brief Contextual operational metadata for a road section (optional).
 */
struct RoadOperationalContext {
    std::string road_functional_class{"LOCAL_STREET"}; // ARTERIAL, COLLECTOR, LOCAL_STREET
    std::string traffic_tier{"MEDIUM"};                // HIGH, MEDIUM, LOW
    double speed_limit_kmh{50.0};
    bool school_or_hospital_zone{false};
    bool heavy_bus_transit_route{false};
};

/**
 * @brief Multi-factor municipal maintenance urgency priority engine.
 * 
 * Computes an auditable urgency priority score (0.0 to 100.0) combining:
 * 1. Base distress severity score (from SeverityEngine)
 * 2. Damage type hazard weighting (Potholes > Alligator Cracks > Transverse > Longitudinal)
 * 3. Defect physical footprint (relative image area)
 * 4. Detection reliability (confidence)
 * 5. Optional road operational context (functional class, speed limit, transit route)
 * 
 * Sorts defects monotonically non-increasing into a prioritized work-order queue.
 */
class UrgencyEngine {
public:
    UrgencyEngine() = default;

    /// Calculate maintenance priority for a single defect event
    [[nodiscard]] static core::MaintenancePriorityResult evaluate_priority(
        const core::DamageClass damage_class,
        double detection_confidence,
        const core::SeverityResult& severity,
        double relative_image_area,
        const std::optional<RoadOperationalContext>& context = std::nullopt
    );

    /// Sort a list of damage events into descending priority order (highest urgency first)
    static void rank_events_in_place(std::vector<core::DamageEvent>& events);

    /// Map numeric priority score to category
    [[nodiscard]] static core::MaintenancePriorityCategory score_to_category(double score) noexcept;
};

} // namespace roadguard::severity
