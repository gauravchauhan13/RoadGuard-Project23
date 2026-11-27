# RoadGuard 0.2.0-rc2.1 — Final Stabilization & Scientific Boundary Enforcement

**Release Identifier:** `RoadGuard-0.2.0-rc2.1`  
**Base Release:** `RoadGuard-0.2.0-rc2` (Preserving `RoadGuard-0.2.0-rc1` immutable baseline)  
**Date:** November 22, 2026  
**Status:** **RELEASE CANDIDATE 2.1 (STABILIZED)**

---

## 1. Executive Summary

RoadGuard `0.2.0-rc2.1` completes the final targeted stabilization pass following RC2 user acceptance and operational testing. RC2 successfully proved that **Borderline Pothole Candidate Verification** (Rule B for still images and Rule T1 for video streams) accurately recovers sub-0.20 pothole cavities (`0.15 <= conf < 0.20`) without retraining or modifying frozen model checkpoints.

This stabilization release resolves the scientific presentation regression and internal execution boundary regarding **P23-SEG-01 U-Net** and **D40 Pothole Cavities**, while delivering a **~9.7x latency speedup** on dense distress scenes.

---

## 2. Release-Blocking Issue & Root Cause

### 2.1 The Problem
During manual testing of RC2, D40 Pothole event cards in the dashboard displayed values such as:
- `U-Net Area: 30.86%`
- `U-Net Area: 21.12%`
- `U-Net Area: 23.54%`
- `U-Net Area: 0.07% (1 px)`

### 2.2 Scientific Boundary Violation
The `P23-SEG-01 U-Net` model was trained exclusively on **DeepCrack 2D surface crack masks**, NOT 3D volumetric pothole cavities. Presenting a DeepCrack mask to municipal engineers as "pothole area" or "crack area" within a pothole violates the established domain model boundary.

### 2.3 Execution & Presentation Correction
1. **Internal Execution Skip**:
   - In both C++ still image pipeline (`pipeline.cpp`) and Python video processor (`video_processor.py`), secondary classification (GoogLeNet) runs first to determine the authoritative distress class.
   - When the final class is `D40 (Pothole)`, U-Net ONNX execution is **completely skipped**.
   - For cracks (`D00`, `D10`, `D20`), active U-Net boundary inference continues at the locked 0.50 threshold.
2. **Canonical Domain Contract**:
   - For all D40 events (both standard and verified borderline), `segmentation.status` is strictly assigned to `NOT_APPLICABLE_POTHOLE` with `affected_pixels = 0` and `affected_area_ratio = 0.0000`.
   - Bounding box relative image geometry is exposed separately as `footprint_proxy`.
3. **UI & Reporting Presentation**:
   - Event cards and exports present:
     - For D40: `Crack Segmentation: Not Applicable (Pothole Cavity) · Footprint Proxy: X.XX%`
     - For Cracks: `U-Net Crack Area: X.XX% (N px)`
   - Never displays `U-Net Area: X%` for D40.

---

## 3. Severity & Urgency Mathematical Invariance

Audit of `src/severity/severity_engine.cpp` and `scripts/video_processor.py` confirms:
```cpp
if (damage_class == core::DamageClass::D40) {
    // Pothole (D40): U-Net is trained on DeepCrack linear surface cracking,
    // not 3D volumetric pothole cavities. Pothole physical severity is scientifically
    // grounded in relative image footprint (calibrated geometric proxy).
    if (relative_image_area > 0.03) {
        score += 10.0;
    } else if (relative_image_area > 0.01) {
        score += 5.0;
    }
} else {
    // Cracks (D00, D10, D20): Semantic crack boundary ratio
    if (segmentation.status == core::SegmentationStatus::VALID && segmentation.affected_area_ratio > 0.50) {
        score += 10.0;
    } else if (segmentation.status == core::SegmentationStatus::VALID && segmentation.affected_area_ratio > 0.30) {
        score += 5.0;
    }
}
```
D40 severity **already mathematically ignores** `segmentation.affected_area_ratio` and relies strictly on `relative_image_area`. Skipping U-Net for D40 has **zero impact** on severity scores or urgency ranking, preserving mathematical invariance across all distress classes.

---

## 4. Dense-Scene Latency Audit

Benchmarked on `images (13).jpeg` (dense road pavement scene with 12 priority-ranked distress defects):

| Metric | RC2 Baseline | RC2.1 Stabilized | Improvement |
| :--- | :---: | :---: | :---: |
| **Total Pipeline Latency** | `12,828.1 ms` | `1,311.6 ms` | **9.7x faster (-89.8%)** |
| **Assessment Latency** | `12,623.5 ms` | `1,110.5 ms` | **11.4x faster (-91.2%)** |
| **Detection Latency** | `186.7 ms` | `188.2 ms` | Invariant |
| **D40 U-Net Inferences** | 10 executed | 0 executed (skipped) | 100% eliminated |
| **Crack U-Net Inferences** | 2 executed | 2 executed (preserved) | 100% retained |
| **D40 Segmentation Status**| `VALID` (leaked) | `NOT_APPLICABLE_POTHOLE` | Scientifically valid |

---

## 5. Duplicate Consolidation Audit

Visual and bounding box coordinate analysis of the 12 defects in `images (13).jpeg`:
- All 12 surviving proposals correspond to separate, distinct physical damage regions spread across different lateral (x) and longitudinal (y) positions on the pavement surface.
- Overlapping internal proposals were collapsed by containment ($\ge 0.80$) and IoU ($\ge 0.60$) suppression.
- Distinct adjacent potholes and transverse cracks traversing the lane are correctly preserved.

---

## 6. Verification & Governance Summary

- **Frozen Models**: E08 YOLO ensemble, GoogLeNet classifier, and U-Net segmenter remain 100% frozen.
- **Zero Retraining**: Zero weights altered, zero fine-tuning performed.
- **Locked Test Sets**: Benchmark test sets remain untouched and sealed.
- **RC1 Archive**: `RoadGuard-0.2.0-rc1.zip` verified 100% byte-identical (`002adb4733b092ddb1b5f1245ecfd5f6af8e1a77fd7ade9efca49d337c0463e6`).
- **CTest Suite**: 11/11 PASS in Release and 11/11 PASS in Debug.
- **Python Suite**: 40/40 PASS.
