#include "roadguard/severity/severity_engine.hpp"
#include <algorithm>
#include <sstream>
#include <iomanip>

namespace roadguard::severity {

core::SeverityCategory SeverityEngine::score_to_category(double score) noexcept {
    if (score >= 80.0) return core::SeverityCategory::SEVERE;
    if (score >= 60.0) return core::SeverityCategory::HIGH;
    if (score >= 35.0) return core::SeverityCategory::MODERATE;
    return core::SeverityCategory::LOW;
}

core::SeverityResult SeverityEngine::evaluate_severity(
    core::DamageClass damage_class,
    double detection_confidence,
    double bbox_area_px,
    double relative_image_area,
    double aspect_ratio,
    const core::SegmentationResult& segmentation
) {
    (void)aspect_ratio;
    core::SeverityResult result;
    std::vector<std::string> factors;

    // 1. Base Distress Severity Score (ASTM D6433 principle)
    double base_score = 25.0;
    std::string type_name = "Longitudinal Crack (D00)";
    
    switch (damage_class) {
        case core::DamageClass::D40:
            base_score = 65.0;
            type_name = "Pothole Structural Cavity (D40)";
            factors.push_back("High structural baseline: Pothole cavity impacts tire safety and structural integrity.");
            break;
        case core::DamageClass::D20:
            base_score = 50.0;
            type_name = "Alligator Fatigue Cracking (D20)";
            factors.push_back("Moderate-to-high baseline: Fatigue interconnected cracking indicates structural subbase failure.");
            break;
        case core::DamageClass::D10:
            base_score = 30.0;
            type_name = "Transverse Lateral Cracking (D10)";
            factors.push_back("Moderate baseline: Lateral thermal/traffic crack requires sealing before moisture infiltration.");
            break;
        case core::DamageClass::D00:
            base_score = 25.0;
            type_name = "Longitudinal Linear Cracking (D00)";
            factors.push_back("Low-to-moderate baseline: Longitudinal crack along pavement seam or wheel path.");
            break;
    }

    // 2. Confidence Modulation
    double conf_weight = 0.75 + 0.25 * std::clamp(detection_confidence, 0.0, 1.0);
    double score = base_score * conf_weight;

    std::ostringstream conf_oss;
    conf_oss << "Detection confidence (" << std::fixed << std::setprecision(1) 
             << (detection_confidence * 100.0) << "%) scaled score by factor " 
             << std::setprecision(2) << conf_weight << ".";
    factors.push_back(conf_oss.str());

    // 3. Physical Footprint / Relative Image Area Modifier
    if (relative_image_area > 0.05) {
        score += 15.0;
        factors.push_back("Large physical footprint: Defect spans > 5% of captured image frame (+15.0 pts).");
    } else if (relative_image_area > 0.02) {
        score += 10.0;
        factors.push_back("Significant physical footprint: Defect spans > 2% of captured image frame (+10.0 pts).");
    } else if (relative_image_area > 0.005) {
        score += 5.0;
        factors.push_back("Moderate physical footprint: Defect spans > 0.5% of captured image frame (+5.0 pts).");
    }

    // 4. Defect Surface Density / Footprint Modifier
    if (damage_class == core::DamageClass::D40) {
        // Pothole (D40): U-Net is trained on DeepCrack linear surface cracking,
        // not 3D volumetric pothole cavities. Pothole physical severity is scientifically
        // grounded in relative image footprint (calibrated geometric proxy).
        if (relative_image_area > 0.03) {
            score += 10.0;
            factors.push_back("Severe cavity footprint: Structural cavity spans > 3% of captured image frame (+10.0 pts).");
        } else if (relative_image_area > 0.01) {
            score += 5.0;
            factors.push_back("Moderate cavity footprint: Structural cavity spans > 1% of captured image frame (+5.0 pts).");
        }
    } else {
        // Cracks (D00, D10, D20): Semantic crack boundary ratio
        if (segmentation.status == core::SegmentationStatus::VALID && segmentation.affected_area_ratio > 0.50) {
            score += 10.0;
            factors.push_back("Dense surface degradation: Affected crack area ratio within ROI > 50% (+10.0 pts).");
        } else if (segmentation.status == core::SegmentationStatus::VALID && segmentation.affected_area_ratio > 0.30) {
            score += 5.0;
            factors.push_back("Moderate surface degradation: Affected crack area ratio within ROI > 30% (+5.0 pts).");
        }
    }

    // Clamp score to [5.0, 100.0]
    score = std::clamp(score, 5.0, 100.0);

    result.score = score;
    result.category = score_to_category(score);
    result.category_string = core::severity_category_to_string(result.category);
    result.contributing_factors = factors;

    std::ostringstream expl_oss;
    expl_oss << "Assigned " << result.category_string << " severity (" 
             << std::fixed << std::setprecision(1) << score << "/100) for " 
             << type_name << " based on distress class, physical dimensions (" 
             << std::setprecision(0) << bbox_area_px << " px), and surface density.";
    result.explanation = expl_oss.str();

    return result;
}

} // namespace roadguard::severity
