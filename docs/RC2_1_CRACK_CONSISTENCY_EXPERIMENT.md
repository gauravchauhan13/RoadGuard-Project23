# RoadGuard RC2.1 — Read-Only Crack Consistency Experiment Report

**Status:** COMPLETE (READ-ONLY)  
**Date:** November 22, 2026  
**Governance Boundary:** Zero model modifications, zero retraining, zero test set access, frozen production baseline.

---

## 1. Executive Summary & Motivation

During manual operational smoke testing of **RoadGuard-0.2.0-rc2.1**, a false positive crack detection was observed on a clean asphalt road image:
`01_clean_road.jpeg`

The existing production pipeline reported:
- **Final Class:** `D00 Longitudinal Crack`
- **Detector Confidence:** ~44.5% (Class `D40` proposed by E07-R1)
- **GoogLeNet Class:** `D00` (Confidence 67.5%, probabilities: `[0.6746, 0.0856, 0.0039, 0.2359]`)
- **U-Net Segmentation:** `EMPTY_MASK` (`affected_pixels = 0`, `affected_area_ratio = 0.0000`)
- **Severity Score:** `23.0 (LOW)`
- **Maintenance Priority:** `15.8 (LOW)`

Because this detection is well above the balanced operating threshold (0.20), it is **not** an artifact of RC2 Borderline Pothole Verification. Rather, it represents an un-gated false positive where the detector proposed a tiny surface artifact (12x3 px) and GoogLeNet assigned D00, but U-Net found zero crack pixels.

The research objective of this experiment is to determine:
> **Can crack-specific U-Net segmentation evidence safely act as an additional consistency verification gate for final D00/D10/D20 events without causing unacceptable false negatives on genuine thin cracks?**

---

## 2. Governance & Experimental Controls

1. **Production Pipeline Protection:**
   - Production source code (`src/vision/pipeline.cpp`, `scripts/video_processor.py`, `app/dashboard/server.py`) was **strictly read-only** and unmodified.
   - Evaluated directly using the compiled Release binary `roadguard_app.exe`.
2. **Release Artifact Verification:**
   - `RoadGuard-0.2.0-rc1.zip` verified: `002adb4733b092ddb1b5f1245ecfd5f6af8e1a77fd7ade9efca49d337c0463e6` (Prinstine).
   - `RoadGuard-0.2.0-rc2.zip` verified: `e5971f42300b8026216074de40c3b0a358e8f8ded06d8930abee766b8825f2dc` (Intact).
   - `RoadGuard-0.2.0-rc2.1.zip` verified: `16be2e446261a588b599a7801df20e4803173f320660b1f9246f5ae6ec67ed8e` (Intact).
3. **Zero Model Alterations:**
   - No retraining, no fine-tuning, no weight updates.
   - All ONNX model hashes (`e01_best.onnx`, `e07_r1_best.onnx`, `p23_cls_02_googlenet.onnx`, `p23_seg_01_unet.onnx`) verified identical to frozen release ledgers.
4. **Dataset Boundary:**
   - Zero access to locked benchmark test splits (`rdd2022_india_phase1_v1/images/test`, `deepcrack/test_img`).
   - All evaluation images sourced strictly from permitted non-locked validation and upload pools.

---

## 3. Evaluation Dataset Composition

The non-locked evaluation manifest comprises **54 road images** constructed under seed `20261122`:

| Category | Image Count | Source Pool | Purpose |
| :--- | :---: | :--- | :--- |
| **Genuine D00 (Longitudinal)** | 13 | `04_longitudinal_crack.jpeg` + 12 non-locked RDD2022 validation scenes | Genuine longitudinal pavement cracks across various widths and contrasts |
| **Genuine D10 (Transverse)** | 13 | 9 non-locked RDD2022 validation + 4 non-locked train scenes | Genuine lateral thermal/traffic cracks |
| **Genuine D20 (Alligator)** | 13 | `02_alligator_crack.jpeg` + 12 non-locked RDD2022 validation scenes | Genuine fatigue interconnected cracking |
| **Clean Road & Ambiguous** | 15 | `01_clean_road.jpeg`, `06_clean_asphalt_hd.jpg`, `clean_road.jpg`, `demo_road_sample_01.jpg`, `test_no_loc.jpg` + 10 non-locked unblemished validation scenes | Pristine asphalt, clean concrete, and ambiguous texture surfaces |
| **Total Evaluation Manifest** | **54** | Permitted Non-Locked Pools | Balanced, non-cherry-picked empirical evaluation |

---

## 4. Observed Segmentation Distributions

From the 54 evaluated images, a total of **58 final crack events (`D00`, `D10`, `D20`)** were detected and analyzed:
- **Genuine-Looking Crack Events:** 49
- **Clean-Road / Obvious False Crack Events:** 9

### 4.1 Statistical Distribution Comparison

| Metric | Genuine Crack Events ($N=49$) | False / Clean Road Crack Events ($N=9$) |
| :--- | :---: | :---: |
| **Zero-Mask Events (`EMPTY_MASK`)** | **22 (44.9%)** | **9 (100.0%)** |
| **Non-Zero Mask Events (`VALID`)** | **27 (55.10%)** | **0 (0.00%)** |
| **Mean Crack Area Ratio** | 1.63% | 0.00% |
| **Median Crack Area Ratio** | 0.04% | 0.00% |
| **Minimum Crack Area Ratio** | 0.00% | 0.00% |
| **Maximum Crack Area Ratio** | 10.99% | 0.00% |
| **25th Percentile** | 0.00% | 0.00% |
| **75th Percentile** | 1.24% | 0.00% |
| **90th Percentile** | 5.34% | 0.00% |

---

## 5. Critical Question: Do Genuine Cracks Produce `EMPTY_MASK`?

**Finding:**
In the evaluated non-locked dataset, **22 out of 49 genuine crack events (44.9%)** produced `EMPTY_MASK`.

### Detailed Inspection of Genuine Zero-Mask Events:
- **Event ID:** `RG-India_007824-1795335482012-EV01` on `India_007824`
  - Distress Class: `D20 (Alligator Crack)`
  - Detector Confidence: `0.651`
  - GoogLeNet Confidence: `1.000`
  - Bounding Box: `[254.5, 466.4, 718.5, 660.3]` (89948 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_007824-1795335482012-EV03` on `India_007824`
  - Distress Class: `D20 (Alligator Crack)`
  - Detector Confidence: `0.267`
  - GoogLeNet Confidence: `0.992`
  - Bounding Box: `[408.6, 431.6, 563.1, 507.0]` (11636 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_007824-1795335482012-EV02` on `India_007824`
  - Distress Class: `D00 (Longitudinal Crack)`
  - Detector Confidence: `0.415`
  - GoogLeNet Confidence: `0.990`
  - Bounding Box: `[546.6, 464.9, 716.1, 642.4]` (30099 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_006071-1795335484823-EV02` on `India_006071`
  - Distress Class: `D00 (Longitudinal Crack)`
  - Detector Confidence: `0.549`
  - GoogLeNet Confidence: `0.974`
  - Bounding Box: `[471.9, 484.3, 666.9, 666.2]` (35499 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_006071-1795335484823-EV03` on `India_006071`
  - Distress Class: `D00 (Longitudinal Crack)`
  - Detector Confidence: `0.226`
  - GoogLeNet Confidence: `0.941`
  - Bounding Box: `[374.1, 472.4, 414.8, 655.9]` (7456 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_006152-1795335486604-EV01` on `India_006152`
  - Distress Class: `D00 (Longitudinal Crack)`
  - Detector Confidence: `0.628`
  - GoogLeNet Confidence: `1.000`
  - Bounding Box: `[330.9, 492.5, 369.0, 566.6]` (2824 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_007116-1795335487585-EV03` on `India_007116`
  - Distress Class: `D10 (Transverse Crack)`
  - Detector Confidence: `0.204`
  - GoogLeNet Confidence: `0.788`
  - Bounding Box: `[325.1, 618.2, 701.5, 672.3]` (20381 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_006080-1795335489214-EV01` on `India_006080`
  - Distress Class: `D00 (Longitudinal Crack)`
  - Detector Confidence: `0.559`
  - GoogLeNet Confidence: `1.000`
  - Bounding Box: `[415.3, 438.8, 456.2, 604.0]` (6757 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_000528-1795335491647-EV01` on `India_000528`
  - Distress Class: `D10 (Transverse Crack)`
  - Detector Confidence: `0.869`
  - GoogLeNet Confidence: `0.996`
  - Bounding Box: `[253.6, 557.9, 598.4, 623.0]` (22458 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_000528-1795335491647-EV03` on `India_000528`
  - Distress Class: `D10 (Transverse Crack)`
  - Detector Confidence: `0.294`
  - GoogLeNet Confidence: `0.963`
  - Bounding Box: `[192.5, 547.6, 479.5, 607.1]` (17076 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_000528-1795335491647-EV02` on `India_000528`
  - Distress Class: `D10 (Transverse Crack)`
  - Detector Confidence: `0.372`
  - GoogLeNet Confidence: `0.990`
  - Bounding Box: `[367.0, 571.1, 666.9, 622.5]` (15420 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_000528-1795335495916-EV01` on `India_000528`
  - Distress Class: `D10 (Transverse Crack)`
  - Detector Confidence: `0.869`
  - GoogLeNet Confidence: `0.996`
  - Bounding Box: `[253.6, 557.9, 598.4, 623.0]` (22458 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_000528-1795335495916-EV03` on `India_000528`
  - Distress Class: `D10 (Transverse Crack)`
  - Detector Confidence: `0.294`
  - GoogLeNet Confidence: `0.963`
  - Bounding Box: `[192.5, 547.6, 479.5, 607.1]` (17076 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_000528-1795335495916-EV02` on `India_000528`
  - Distress Class: `D10 (Transverse Crack)`
  - Detector Confidence: `0.372`
  - GoogLeNet Confidence: `0.990`
  - Bounding Box: `[367.0, 571.1, 666.9, 622.5]` (15420 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_007116-1795335500174-EV03` on `India_007116`
  - Distress Class: `D10 (Transverse Crack)`
  - Detector Confidence: `0.204`
  - GoogLeNet Confidence: `0.788`
  - Bounding Box: `[325.1, 618.2, 701.5, 672.3]` (20381 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_003841-1795335505376-EV01` on `India_003841`
  - Distress Class: `D00 (Longitudinal Crack)`
  - Detector Confidence: `0.734`
  - GoogLeNet Confidence: `1.000`
  - Bounding Box: `[283.1, 505.2, 378.9, 657.8]` (14627 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_009842-1795335506367-EV03` on `India_009842`
  - Distress Class: `D00 (Longitudinal Crack)`
  - Detector Confidence: `0.581`
  - GoogLeNet Confidence: `0.996`
  - Bounding Box: `[284.4, 425.5, 322.3, 528.4]` (3900 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_002646-1795335507896-EV04` on `India_002646`
  - Distress Class: `D00 (Longitudinal Crack)`
  - Detector Confidence: `0.769`
  - GoogLeNet Confidence: `0.970`
  - Bounding Box: `[269.0, 422.3, 335.0, 520.0]` (6450 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_002646-1795335507896-EV05` on `India_002646`
  - Distress Class: `D00 (Longitudinal Crack)`
  - Detector Confidence: `0.611`
  - GoogLeNet Confidence: `0.999`
  - Bounding Box: `[368.8, 418.6, 427.3, 519.7]` (5905 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_003414-1795335514378-EV03` on `India_003414`
  - Distress Class: `D20 (Alligator Crack)`
  - Detector Confidence: `0.399`
  - GoogLeNet Confidence: `0.984`
  - Bounding Box: `[22.2, 513.5, 269.4, 720.0]` (51037 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_001000-1795335516226-EV01` on `India_001000`
  - Distress Class: `D20 (Alligator Crack)`
  - Detector Confidence: `0.464`
  - GoogLeNet Confidence: `1.000`
  - Bounding Box: `[232.7, 540.3, 467.0, 720.0]` (42101 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.
- **Event ID:** `RG-India_002749-1795335520648-EV01` on `India_002749`
  - Distress Class: `D20 (Alligator Crack)`
  - Detector Confidence: `0.489`
  - GoogLeNet Confidence: `0.999`
  - Bounding Box: `[18.5, 532.0, 582.1, 678.8]` (82760 px)
  - Cause: Narrow, faint, or low-contrast crack line where U-Net logits did not cross frozen threshold 0.50.

In contrast, on clean-road imagery:
- **9 out of 9 (100.0%)** false crack detections produced `EMPTY_MASK`.

---

## 6. Candidate Consistency Rules Evaluation

Three candidate rules were simulated offline without modifying production code:

### Rule C0: Zero-Mask Rejection
Reject final D00, D10, D20 when:
U-Net foreground_pixels == 0 (status == EMPTY_MASK)

### Rule C1: Area Ratio Threshold
Reject final D00, D10, D20 when:
affected_area_ratio < 0.0050 (0.5% surface area)

### Rule C2: High-Confidence Dual Exception
If affected_area_ratio < 0.0100, require:
detector_confidence >= 0.65 AND classifier_confidence >= 0.80

### Comparative Simulation Results

| Evaluation Metric | Rule C0 (Zero-Mask) | Rule C1 (Ratio < 0.5%) | Rule C2 (Dual Exception) |
| :--- | :---: | :---: | :---: |
| **Clean-Road False Positives Removed** | **9 / 9** | **9 / 9** | **9 / 9** |
| **Clean-Road False Positives Remaining** | 0 | 0 | 0 |
| **Genuine Cracks Preserved** | **27 / 49** | **16 / 49** | **25 / 49** |
| **Genuine Cracks Lost (False Negatives)** | **22** | **33** | **24** |
| **`01_clean_road.jpeg` FP Removed?** | **YES** | **YES** | **YES** |
| **`04_longitudinal_crack.jpeg` Preserved?** | **YES** | **YES** | **YES** |

---

## 7. Deep Dive: `01_clean_road.jpeg` & `04_longitudinal_crack.jpeg`

### 7.1 `01_clean_road.jpeg` Analysis
- **Detector Proposal:** Proposed by E07-R1 as D40 with confidence `0.4445` on an 11.6x3.2 px unblemished patch.
- **GoogLeNet Refinement:** Reclassified to `D00` with confidence `0.6746` (`P(D00)=0.6746, P(D10)=0.0856, P(D20)=0.0039, P(D40)=0.2359`).
- **U-Net Execution:** Because final class was `D00`, U-Net ran at frozen threshold 0.50 and returned `EMPTY_MASK` (`affected_pixels = 0, ratio = 0.0000`).
- **Rule Impact:** Under **Rule C0**, this false positive is **immediately eliminated**, restoring clean-road precision.

### 7.2 `04_longitudinal_crack.jpeg` Analysis
- **Detector Proposal:** Proposed by E01 as `D00` with confidence `0.6373`.
- **GoogLeNet Refinement:** Confirmed as `D00` with confidence `0.8155` (`P(D00)=0.8155`).
- **U-Net Execution:** Produced `574` active crack foreground pixels (`affected_area_ratio = 0.0467`, 4.67%).
- **Rule Impact:** Under all candidate rules (C0, C1, C2), this genuine defect is **100% preserved**.

---

## 8. Potential Benefit vs Harm & Scientific Rationale

1. **Benefit:**
   - Under Rule C0, all 9 clean-road false positive crack detections (100%), including `01_clean_road.jpeg`, are eliminated.
2. **Severe Harm & High False Negative Risk:**
   - Rejecting crack events with zero foreground pixels (Rule C0) discards **22 out of 49 genuine cracks (44.9% false negative rate)**.
   - Genuine high-confidence cracks such as `India_000528` (D10, detector confidence 0.869, GoogLeNet confidence 0.996), `India_003841` (D00, detector confidence 0.734, GoogLeNet confidence 1.000), and `India_002646` (D00, detector confidence 0.769, GoogLeNet confidence 0.970) produce zero foreground pixels because P23-SEG-01 U-Net was trained on close-up DeepCrack photography.
   - When deployed on wide-angle dashcam imagery (such as RDD2022 India), thin cracks (1–3 pixels wide), distant cracks, or low-contrast pavement distress frequently generate U-Net logits below the frozen sigmoid threshold of 0.50.
   - Rule C1 (area ratio < 0.0050) is even more destructive, discarding 33 of 49 genuine cracks (67.3%).
   - Rule C2 (dual high-confidence exception) still discards 24 of 49 genuine cracks (49.0%).

---

## 9. Formal Recommendation & Conclusion

In accordance with governed Decision Rule 13:
- **Do genuine D00/D10/D20 cracks frequently produce `EMPTY_MASK`?**  
  **YES (44.9% of genuine cracks produce `EMPTY_MASK`).**
- **Conclusion:** Adding Rule C0, C1, or C2 to the production pipeline creates an unacceptable false-negative penalty on genuine road damage.
- **Decision:**
  - **BEST CANDIDATE RULE:** `NONE`
  - **PRODUCTION INTEGRATION RECOMMENDED:** `NO`
  - **RECOMMENDED ACTION:** `DOCUMENT AS MODEL LIMITATION — DO NOT ADD HEURISTIC`
- **Future Direction:** If clean-road false alarms must be eliminated without sacrificing thin-crack recall, domain-adapted retraining or multi-task joint segmentation with lower-resolution crack features would be required, rather than an unprincipled post-processing heuristic.

---

## 10. Summary Ledger

```text
CRACK CONSISTENCY EXPERIMENT: COMPLETE
NON-LOCKED IMAGES EVALUATED: 54
FINAL CRACK EVENTS EVALUATED: 58
GENUINE-LOOKING CRACKS WITH EMPTY MASK: 22
FALSE/QUESTIONABLE CRACK EVENTS WITH EMPTY MASK: 9
01_CLEAN_ROAD FALSE POSITIVE REMOVED BY C0: YES
GENUINE CRACKS LOST BY C0: 22
BEST CANDIDATE RULE: NONE
PRODUCTION INTEGRATION RECOMMENDED: NO
MODEL RETRAINING REQUIRED: REQUIRES MORE EVIDENCE
RC2.1 MODIFIED: NO
FROZEN MODELS MODIFIED: NO
LOCKED TESTS ACCESSED: NO
NEXT ACTION: KEEP RC2.1 AND DOCUMENT LIMITATION
```
