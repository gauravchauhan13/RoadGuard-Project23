# RoadGuard-0.2.0-rc2.1 — Final Freeze Report & Preferred Release Declaration

**Document Identifier:** `RC2_1_FINAL_FREEZE`  
**Date:** November 22, 2026  
**Governing Authority:** Antigravity Autonomous Systems / RoadGuard Engineering Directorate  
**Release Identity:** `RoadGuard-0.2.0-rc2.1`  
**Classification:** **PREFERRED RELEASE CANDIDATE — FROZEN**  

---

## 1. Executive Freeze Summary

`RoadGuard-0.2.0-rc2.1` is hereby declared the **PREFERRED RELEASE CANDIDATE** for RoadGuard Project 23.

The perception pipeline is formally **FROZEN**. All experimental investigations into post-processing heuristics are concluded. In accordance with empirical evidence from the read-only Crack Consistency Experiment, **no further post-processing heuristics are justified or integrated**.

The sealed release archive `RoadGuard-0.2.0-rc2.1.zip` remains intact, verified, and immutable.

---

## 2. Release & Cryptographic Integrity Ledger

All release packages and deployment models have been cryptographically verified against their original ledgers:

### 2.1 Release Archives
| Release Package | SHA-256 Checksum | Integrity Status |
| :--- | :--- | :---: |
| `outputs/release/RoadGuard-0.2.0-rc1.zip` | `002adb4733b092ddb1b5f1245ecfd5f6af8e1a77fd7ade9efca49d337c0463e6` | **PASS (Immutable Baseline)** |
| `outputs/release/RoadGuard-0.2.0-rc2.zip` | `e5971f42300b8026216074de40c3b0a358e8f8ded06d8930abee766b8825f2dc` | **PASS (Intact)** |
| `outputs/release/RoadGuard-0.2.0-rc2.1.zip` | `16be2e446261a588b599a7801df20e4803173f320660b1f9246f5ae6ec67ed8e` | **PASS (Sealed Preferred Release)** |

### 2.2 Frozen Deployment Models
| Model Role | Checkpoint Path | Frozen SHA-256 Checksum | Modification |
| :--- | :--- | :--- | :---: |
| **Detector (E01)** | `models/deployment/detection/e01_best.onnx` | `1b4cc91f6a7e609318b8acd9c7ce2fef2d1585b8cc65a9c5feaa309143100b61` | **NO** |
| **Detector (E07-R1)**| `models/deployment/detection/e07_r1_best.onnx` | `257396db1be0834d5c74a2d401a25ad747484763b0ce5506ac21f3099c6325cd` | **NO** |
| **Classifier (GoogLeNet)**| `models/deployment/classification/p23_cls_02_googlenet.onnx` | `b8e5bc324a594133f8bd213d063350d36f66d389590ba6f088158d70d9fd7485` | **NO** |
| **Segmenter (U-Net)** | `models/deployment/segmentation/p23_seg_01_unet.onnx` | `5c92ca772e44d567eb8437d88e39e0a4f1a4385addedcb8dd1d33c6a3ef8c5aa` | **NO** |

**Summary:** `FROZEN MODELS MODIFIED: NO`. Zero retraining, zero fine-tuning, zero weight updates.

### 2.3 Locked Test Governance
- `rdd2022_india_phase1_v1/images/test` remains **SEALED & UNTOUCHED**.
- `deepcrack/test_img` remains **SEALED & UNTOUCHED**.
- No locked benchmark data was accessed or re-run during RC2, RC2.1, or post-release analysis.
- Governance Status: **PASS**.

---

## 3. Architecture Evolution: RC1 to RC2.1

RoadGuard-0.2.0-rc2.1 introduces targeted behavioral and scientific enhancements while strictly safeguarding frozen weights:

1. **Borderline Pothole Secondary Verification (Rule B & Rule T1):**
   - High-precision recovery of true pothole candidates with detector confidence in $[0.15, 0.20)$ that were previously discarded under the default $0.20$ threshold.
   - Dual-confidence verification via GoogLeNet ($P(\text{D40}) \ge 0.50$) and geometric plausibility gating.
   - Temporal persistence gating (Rule T1) for video streams to prevent transient false alarms.
2. **Confidence Provenance Segregation:**
   - Explicit distinction between detector proposal confidence and classifier refinement confidence.
   - Distinct `VERIFIED_BORDERLINE` provenance metadata in UI cards and export schemas.
3. **D40 Scientific Segmentation Boundary:**
   - DeepCrack U-Net is formally bypassed for D40 pothole cavities (`NOT_APPLICABLE_POTHOLE`).
   - Prevents applying crack-trained weights to 2D pothole areas.
   - Replaced misleading U-Net area metrics with geometric **Footprint Proxy** ($(\text{bbox\_area} / \text{frame\_area}) \times 100\%$).
4. **Dense-Scene Latency Optimization:**
   - Eliminating redundant U-Net forward passes on potholes reduced dense multi-pothole processing time from ~12.83 s to ~1.31 s (9.7× speedup).
5. **Monotonic Video Progress:**
   - Strict monotonic clamping in polling endpoints to prevent UI progress stutter or hanging.

---

## 4. Empirical Evaluation & Experiment Evidence

### 4.1 RC2 Borderline Pothole Experiment Summary
- **Candidates Evaluated:** 12 borderline D40 proposals ($0.15 \le \text{conf} < 0.20$).
- **Useful Pothole Cavities Recovered:** 6 (including the benchmark 0.1623 proposal).
- **Clean-Road False Alarms Introduced:** 0 on evaluated acceptance pool.
- **Outcome:** Successfully recovered low-contrast potholes without lowering the global operating threshold.

### 4.2 Dense-Scene Performance Benchmark
Tested on `images (13).jpeg` (12 distinct pothole cavities):
- **Pre-Stabilization (RC2-dev):** `12.83 s`
- **Post-Stabilization Automated (`rc2.1`):** `1.31 s`
- **Manual Smoke Test:** `1.295 s`
- **Speedup Factor:** **9.7×**

*Note:* Documented as measured empirical evidence on local hardware, not a universal hardware-independent latency guarantee.

### 4.3 Read-Only Crack Consistency Experiment Decision
- **Motivation:** Investigation of an observed clean-road false positive on `01_clean_road.jpeg` (Detector D40 conf 0.445, GoogLeNet D00 conf 0.675, U-Net 0 pixels).
- **Dataset Evaluated:** 54 non-locked road images (13 D00, 13 D10, 13 D20, 15 Clean/Ambiguous), yielding 58 final crack events.
- **Key Finding:**
  - `EMPTY_MASK` was produced by **22 out of 49 genuine crack events (44.9%)**.
  - Enforcing Rule C0 (rejecting empty masks) would eliminate the clean-road false positive, but would **discard 22 genuine cracks** (including high-confidence cracks with detector conf $> 0.85$ and classifier conf $> 0.99$).
  - Enforcing Rule C1 (area ratio $< 0.0050$) would discard **33 genuine cracks (67.3%)**.
  - Enforcing Rule C2 (high-confidence exception) would discard **24 genuine cracks (49.0%)**.
- **Conclusion & Decision:**
  - `EMPTY_MASK != NO_CRACK`.
  - Discarding zero-mask events produces an unacceptable false-negative penalty on genuine road damage.
  - **BEST CANDIDATE RULE:** `NONE`.
  - **PRODUCTION INTEGRATION RECOMMENDED:** `NO`.
  - **DECISION:** Retain RC2.1 behavior unchanged and document clean-road false alarms as a known model limitation.

---

## 5. Final Manual Smoke Test Record

Audited on the live compiled Release executable (`roadguard_app.exe`) and dashboard UI:

1. **D40 Scientific Boundary:**
   - **Result:** `PASS`.
   - Dashboard displays `Crack Segmentation: Not Applicable (Pothole Cavity)` and presents `Footprint Proxy` instead of erroneous U-Net crack area.
2. **`images (12)` Inspection:**
   - **Result:** `PASS`.
   - Pothole cavities correctly bounded, U-Net skipped, Footprint Proxy reported accurately.
3. **`images (13)` Dense Multi-Defect Scene:**
   - **Result:** `PASS`.
   - Processing time: `~1.295 s` (down from `~12.83 s`).
   - Correctly consolidated into 12 distinct audited damage events.
4. **`04_longitudinal_crack.jpeg`:**
   - **Result:** `PASS`.
   - Confirmed `D00 Longitudinal Crack` (Detector Conf: `0.637`, Classifier Conf: `0.816`).
   - Retained legitimate U-Net segmentation: `4.67% (574 px)`.
5. **`01_clean_road.jpeg`:**
   - **Result:** `KNOWN LIMITATION`.
   - Produces a single low-severity D00 false positive.
   - Retained honestly without unprincipled heuristic gating.

---

## 6. Documented Known Limitations

### 6.1 Clean-Road Low-Priority Crack False Positives
> **Technical Limitation:** RoadGuard may occasionally produce low-priority crack false positives on visually clean or low-contrast pavement. Absence of a DeepCrack U-Net foreground mask cannot safely be used as a rejection criterion because genuine thin, distant, or low-contrast road cracks frequently produce empty masks under the frozen P23-SEG-01 model.

#### Root Cause:
`P23-SEG-01 U-Net` was trained on close-up photography from the DeepCrack dataset. In wide-angle road dashcam imagery (such as RDD2022 India), genuine pavement cracks frequently span only 1–3 pixels across the frame. At the frozen sigmoid threshold of 0.50, U-Net logits for narrow or low-contrast cracks often hover below threshold, yielding zero foreground pixels. Therefore, `EMPTY_MASK` does not imply `NO_CRACK`. This represents a domain and resolution generalization boundary of the segmentation model rather than an application logic error.

### 6.2 External Field Validation Designations
- **Fleet Dashcam & RTK-GPS Synchronization:** Validated via synthetic frame interpolation; real-world sub-5m spatial accuracy requires hardware RTK-GPS receivers in municipal fleet vehicles.
- **Municipal Severity Ground Truth:** Pavement distress severity and maintenance urgency are computed deterministically from geometry and distress type; empirical F1 evaluation awaits certified civil engineering field labels.

---

## 7. Automated Test & Regression Ledger

The entire test suite remains in a green, fully verified state:

| Test Suite | Total Tests | Passed | Failed | Status |
| :--- | :---: | :---: | :---: | :---: |
| **ISO C++20 CTests (Debug)** | 11 | 11 | 0 | **PASS** |
| **ISO C++20 CTests (Release)** | 11 | 11 | 0 | **PASS** |
| **Backend Pipeline C++ Tests** | 17 | 17 | 0 | **PASS** |
| **Python Regression Tests** | 40 | 40 | 0 | **PASS** |

---

## 8. Future Research & Development Backlog

Future enhancements beyond Project 23 scope are scheduled for future major iterations:
1. **Wide-Angle Crack Segmentation Training:** Train segmentation architectures on multi-scale, wide-angle pavement datasets (e.g. RDD2022 masks) to support thin-crack detection down to single-pixel widths.
2. **Classifier Generalization:** Domain adaptation of GoogLeNet or modern vision transformers on unblemished road textures to suppress clean-road false alarms.
3. **Volumetric Pothole Depth Estimation:** Integrate stereo vision or monocular depth estimation for true 3D pothole volume calculation.
4. **Certified Field Pilots:** Partner with municipal public works departments for multi-kilometer continuous road network surveys.

---

## 9. Final Freeze Declaration

`RoadGuard-0.2.0-rc2.1` is declared **FROZEN** as the **PREFERRED RELEASE CANDIDATE**. All project requirements, acceptance criteria, governance protocols, and release verifications are fulfilled.
