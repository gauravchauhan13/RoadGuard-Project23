#include "roadguard/severity/urgency_engine.hpp"
#include <algorithm>
#include <sstream>
#include <iomanip>

namespace roadguard::severity {

core::MaintenancePriorityCategory UrgencyEngine::score_to_category(double score) noexcept {
    if (score >= 80.0) return core::MaintenancePriorityCategory::CRITICAL;
    if (score >= 60.0) return core::MaintenancePriorityCategory::HIGH;
    if (score >= 35.0) return core::MaintenancePriorityCategory::MEDIUM;
    return core::MaintenancePriorityCategory::LOW;
}

core::MaintenancePriorityResult UrgencyEngine::evaluate_priority(
    const core::DamageClass damage_class,
    double detection_confidence,
    const core::SeverityResult& severity,
    double relative_image_area,
    const std::optional<RoadOperationalContext>& context
) {
    (void)detection_confidence;
    core::MaintenancePriorityResult result;
    std::vector<std::string> notes;

    // 1. Base Priority initialized from Distress Severity Score
    double base_component = severity.score * 0.60;

    // 2. Hazard Multiplier based on physical distress type
    double hazard_bonus = 0.0;
    switch (damage_class) {
        case core::DamageClass::D40: // Pothole - Direct vehicle hazard
            hazard_bonus = 20.0;
            notes.push_back("Immediate safety hazard: Pothole cavities create immediate tire/suspension hazard (+20.0 pts).");
            break;
        case core::DamageClass::D20: // Alligator - Structural failure
            hazard_bonus = 12.0;
            notes.push_back("Structural integrity risk: Interconnected fatigue cracking admits moisture causing rapid base wash-out (+12.0 pts).");
            break;
        case core::DamageClass::D10: // Transverse
            hazard_bonus = 5.0;
            notes.push_back("Preventive intervention: Transverse lateral crack sealing recommended (+5.0 pts).");
            break;
        case core::DamageClass::D00: // Longitudinal
            hazard_bonus = 2.0;
            notes.push_back("Routine monitoring: Longitudinal seam crack prioritized for standard maintenance cycle (+2.0 pts).");
            break;
    }

    // 3. Footprint Contribution
    double footprint_bonus = std::min(10.0, relative_image_area * 200.0);

    double priority_score = base_component + hazard_bonus + footprint_bonus;

    // 4. Contextual Modulation (if provided)
    if (context.has_value()) {
        const auto& ctx = context.value();
        if (ctx.road_functional_class == "ARTERIAL") {
            priority_score += 15.0;
            notes.push_back("High-traffic arterial corridor: Dispatches prioritized ahead of local streets (+15.0 pts).");
        } else if (ctx.road_functional_class == "COLLECTOR") {
            priority_score += 8.0;
            notes.push_back("Collector road corridor (+8.0 pts).");
        }

        if (ctx.school_or_hospital_zone) {
            priority_score += 12.0;
            notes.push_back("Sensitive zone: Located in designated school/hospital zone (+12.0 pts).");
        }

        if (ctx.heavy_bus_transit_route) {
            priority_score += 8.0;
            notes.push_back("Heavy axle loads: Bus transit route experiences accelerated deterioration (+8.0 pts).");
        }
    } else {
        notes.push_back("Operational context not provided; evaluated strictly from distress type and physical measurements.");
    }

    // Clamp priority score to [5.0, 100.0]
    priority_score = std::clamp(priority_score, 5.0, 100.0);

    result.priority_score = priority_score;
    result.category = score_to_category(priority_score);
    result.category_string = core::maintenance_priority_to_string(result.category);
    result.context_notes = notes;

    std::ostringstream rat_oss;
    rat_oss << "Ranked " << result.category_string << " priority (" 
            << std::fixed << std::setprecision(1) << priority_score << "/100) combining " 
            << severity.category_string << " severity (" << severity.score << "), " 
            << core::damage_class_name(damage_class) << " hazard weighting, and area footprint.";
    result.rationale = rat_oss.str();

    return result;
}

void UrgencyEngine::rank_events_in_place(std::vector<core::DamageEvent>& events) {
    std::sort(events.begin(), events.end(), [](const auto& a, const auto& b) {
        // Monotonically non-increasing order by maintenance priority score
        if (std::abs(a.maintenance_priority.priority_score - b.maintenance_priority.priority_score) > 1e-4) {
            return a.maintenance_priority.priority_score > b.maintenance_priority.priority_score;
        }
        // Secondary sort: severity score
        return a.severity.score > b.severity.score;
    });
}

} // namespace roadguard::severity
