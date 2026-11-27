# RoadGuard Release Notes — Version 0.2.0-rc2.1

**Release Identifier:** `RoadGuard-0.2.0-rc2.1`  
**Release Name:** Project 23 Release Candidate 2.1 (Stabilized Preferred Release)  
**Release Date:** November 22, 2026  
**Status:** **FROZEN — PREFERRED RELEASE CANDIDATE**  
**Base Release:** `RoadGuard-0.2.0-rc2`  
**Baseline Release:** `RoadGuard-0.2.0-rc1` (Immutable Baseline)

---

## Executive Overview

`RoadGuard-0.2.0-rc2.1` represents the stabilized, final, and preferred release candidate for RoadGuard Project 23. It builds upon the immutable `0.2.0-rc1` production baseline and incorporates the validated borderline pothole secondary-verification framework from `rc2`, while resolving presentation and latency regressions through strict scientific domain boundaries.

---

## Key Improvements Over Release Candidate 1 (RC1)

### 1. Borderline Pothole Recovery Without Retraining
- Integrated **Rule B (Dual-Confidence Secondary Verification)** for D40 pothole candidates in the borderline confidence region $[0.15, 0.20)$.
- Recovers visually confirmed pothole cavities that were previously discarded by the global 0.20 operating threshold.
- Employs secondary confirmation from GoogLeNet ($P(\text{D40}) \ge 0.50$) and geometric plausibility gating ($\text{area} \ge 400\text{ px}$, $\text{aspect ratio} \in [0.25, 4.0]$).
- Preserves frozen model weights: zero retraining, zero fine-tuning, zero weight updates.

### 2. Explicit Detector & Classifier Confidence Provenance
- Segregated detector proposal confidence and GoogLeNet classification confidence in internal data structures, JSON event schemas, and dashboard event cards.
- Introduces provenance metadata:
  - `VERIFIED_BORDERLINE` badge for recovered candidates.
  - Separate display of `Detector Conf` and `GoogLeNet Conf`.
  - Elimination of ambiguous blended confidence values.

### 3. Temporal Verification of Borderline Video Detections
- Enforced **Rule T1 (Temporal Persistence Gating)** across video streams.
- Borderline pothole candidates in video are required to persist across multiple consecutive frames within a calibrated spatial IoU tracker window ($\text{IoU} \ge 0.30$, track length $\ge 2$ observations) before promotion to confirmed municipal work-order events.
- Prevents single-frame transient detector flickers on shadows or pavement discoloration.

### 4. Correct D40 Scientific Segmentation Boundary
- Enforces strict scientific domain separation between crack morphology and volumetric pothole cavities.
- U-Net (`P23-SEG-01`) was trained exclusively on the DeepCrack benchmark. Applying crack-trained weights to 2D pothole bounding boxes generated misleading "crack area" metrics inside pothole cavities.
- D40 pothole events now explicitly report:
  - **Crack Segmentation:** `NOT_APPLICABLE_POTHOLE`
  - **Affected Crack Pixels:** `0`
  - **Affected Crack Area Ratio:** `0.0000`
  - **UI Display:** `Crack Segmentation: Not Applicable (Pothole Cavity)`
- Pothole surface extent is accurately presented using the bounding-box **Footprint Proxy** ($(\text{bbox\_area} / \text{frame\_area}) \times 100\%$).

### 5. D40 U-Net Inference Elimination
- Eliminates unnecessary U-Net forward passes when an ROI's final resolved classification is `D40 Pothole`.
- Saves up to 256×256 tensor allocations, CUDA/CPU inference latency, and bilateral post-processing operations per pothole detection.

### 6. Major Dense-Scene Latency Reduction
- Elimination of redundant U-Net inference on potholes yields a dramatic **9.7× latency speedup** on dense multi-defect road scenes:
  - Dense test case (`images (13).jpeg`, 12 distinct pothole cavities): Latency dropped from **12.83 s** (RC2-dev) to **1.31 s** (RC2.1 automated) and **1.295 s** (RC2.1 manual smoke test).
  - Normal single/dual-defect road scenes maintain rapid edge execution ($< 250\text{ ms}$).

### 7. Improved Video Progress Monotonicity
- Video processing polling endpoints (`/api/video/status/<task_id>`) enforce strict monotonic clamping ($progress_{t} \ge progress_{t-1}$).
- Eliminates UI jitter, backward-stepping progress bars, and indefinite hanging states.

### 8. Honestly Documented Clean-Road Crack False-Positive Limitation
- Retains empirical honesty regarding clean-road pavement detection limitations.
- A read-only experiment established that 44.9% of genuine road cracks produce empty masks under the frozen DeepCrack U-Net model due to wide-angle resolution differences (`EMPTY_MASK != NO_CRACK`).
- Rejecting empty masks would eliminate almost half of genuine crack detections. Consequently, no unprincipled post-processing rejection heuristic was added; the limitation is honestly documented as a model domain boundary for future training.

---

## Release Lineage & Comparison

| Feature / Metric | Release Candidate 1 (`rc1`) | Release Candidate 2 (`rc2`) | Preferred Release Candidate (`rc2.1`) |
| :--- | :---: | :---: | :---: |
| **Operating Threshold** | Balanced: `0.20` | Balanced: `0.20` | Balanced: `0.20` |
| **Borderline Pothole Recovery [0.15, 0.20)** | Inactive (Proposal dropped) | Active (Rule B & Rule T1) | Active (Rule B & Rule T1) |
| **Confidence Provenance** | Blended | Segregated | Segregated |
| **D40 Pothole Segmentation** | Ran U-Net (Erroneous crack area) | Ran U-Net (Erroneous crack area) | `NOT_APPLICABLE_POTHOLE` (Skipped) |
| **D40 Surface Metric** | Misleading U-Net Area % | Misleading U-Net Area % | **Footprint Proxy %** |
| **Dense Scene Latency (`images (13)`)** | ~12.5 s | ~12.83 s | **~1.31 s (9.7× faster)** |
| **Video Monotonic Progress** | Standard | Standard | **Strict Monotonic Clamped** |
| **Clean-Road D00 FP Handling** | Un-gated | Un-gated | **Documented Limitation (No Unsafe Heuristic)** |
| **Release Archive SHA-256** | `002adb4733b0...` | `e5971f42300b...` | `16be2e446261...` |
| **Status** | Historical Baseline | Development Stage | **FROZEN PREFERRED RELEASE** |

---

## Known Limitations

1. **Occasional Clean-Road Crack False Positives:**
   - RoadGuard may occasionally produce low-priority crack false positives on visually clean or low-contrast pavement (e.g. `01_clean_road.jpeg` producing a low-severity D00 detection).
   - Post-processing empty-mask rejection was experimentally evaluated and rejected because 44.9% of genuine cracks also produce `EMPTY_MASK` under `P23-SEG-01`.
2. **Field Validation Gaps:**
   - Physical RTK-GPS dashcam validation and civil engineering severity ground-truth remain designated for municipal field pilot programs.
