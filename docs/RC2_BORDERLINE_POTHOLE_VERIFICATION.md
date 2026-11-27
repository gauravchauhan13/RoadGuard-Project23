# RoadGuard RC2 — Borderline Pothole Candidate Verification

## 1. Executive Summary & Objective

In **RoadGuard 0.2.0-rc1**, the production operational detection confidence threshold was frozen at `0.20` ("Balanced" mode). Real-world user acceptance testing revealed a critical operational edge case: certain genuine, hazardous potholes produce raw YOLO detector confidence scores marginally below `0.20` (specifically within the $[0.15, 0.20)$ confidence band). For instance, in `demo_road_sample_02_potholes.jpg`, a clearly visible pothole generated a detector confidence of `0.1623` (16.2%), causing it to be silently pruned prior to secondary classification and spatial segmentation.

Lowering the global operational threshold from `0.20` down to `0.15` across all classes is scientifically inadvisable because unconstrained low-confidence detection introduces unacceptable false positive rates on linear cracks, horizon artifacts, and road shoulder texture noise.

**RoadGuard 0.2.0-rc2** introduces **Borderline Pothole Candidate Verification**—a targeted, multi-stage secondary verification layer that inspects D40 (Pothole Structural Cavity) proposals in $0.15 \le \text{conf} < 0.20$ using independent spatial geometry and high-capacity classification evidence, while leaving all frozen model weights untouched and preserving the baseline production threshold at `0.20`.

---

## 2. Scientific & Architectural Constraints

1. **Zero Retraining & Zero Weight Modification**:
   All 4 deployment models—E01, E07-R1, P23-CLS-02 GoogLeNet, and P23-SEG-01 U-Net—remain strictly frozen and byte-identical to RC1.
2. **Immutable RC1 Baseline**:
   `RoadGuard-0.2.0-rc1.zip`, its SHA-256 checksum, and associated manifests are archived and untouched.
3. **No Locked Test Set Contamination**:
   No locked benchmark test datasets or evaluation splits were accessed during development or validation.
4. **Strict Provenance Separation**:
   Raw YOLO proposal confidence (e.g. 16.2%) and GoogLeNet class probability (e.g. 51.2%) are kept strictly distinct in memory, database records, API payloads, and exported reports. Confidences are never averaged, combined, or artificially inflated.

---

## 3. Policy Specification

### 3.1 Still Image Verification: Rule B

When an image is inspected under default Balanced production mode (`conf_threshold = 0.20`):

1. **Standard Detection**:
   Candidates with detector confidence $\ge 0.20$ are classified as `STANDARD` and undergo normal pipeline execution.
2. **Borderline Proposal Gating ($0.15 \le \text{conf} < 0.20$)**:
   Only proposals where the detector predicted class `D40` are considered. All other classes below `0.20` are rejected immediately.
3. **Geometric Plausibility Filter**:
   The proposal bounding box must satisfy physical structural plausibility:
   - Minimum dimension: $\text{width} \ge 14\text{ px}$ and $\text{height} \ge 14\text{ px}$ (prunes distant horizon specks and line slivers).
   - Maximum area: $\frac{\text{width} \times \text{height}}{\text{image\_width} \times \text{image\_height}} \le 70\%$ (prunes full-frame camera flare).
   - Aspect ratio: $0.15 \le \frac{\text{width}}{\text{height}} \le 6.5$ (prunes needle-thin longitudinal/transverse crack misdetections).
4. **Deduplication / Containment Check**:
   If the borderline proposal heavily overlaps or is contained ($\ge 70\%$ containment or $\ge 50\%$ IoU) within an already confirmed strong detection ($\ge 0.20$), it is suppressed to prevent duplicated municipal work orders.
5. **Secondary Classification Verification**:
   The candidate ROI is cropped with $10\%$ spatial padding, resized to $224 \times 224$, normalized using standard ImageNet parameters, and passed to GoogLeNet (`P23-CLS-02`).
   - If GoogLeNet independently predicts class `D40` with softmax probability $P(\text{D40}) \ge 0.50$, the candidate is **accepted** with state `VERIFIED_BORDERLINE` and rule `RC2_RULE_B`.
   - If GoogLeNet predicts any other class (D00, D10, D20) or $P(\text{D40}) < 0.50$, the candidate is rejected.
6. **Segmentation Boundary**:
   Following RoadGuard's frozen pothole domain rules, the pothole cavity is evaluated via its geometric footprint proxy, while U-Net segmentation is assigned status `NOT_APPLICABLE_POTHOLE` with 0 foreground pixels.

```mermaid
flowchart TD
    A["Raw YOLO Proposal (0.15 <= conf < 0.20)"] --> B{"Class == D40?"}
    B -- No --> R1["Reject (Drop candidate)"]
    B -- Yes --> C{"Geometric Plausibility Gate<br/>w, h >= 14px; area <= 70%; aspect 0.15-6.5"}
    C -- Fails --> R2["Reject (Geometric noise)"]
    C -- Passes --> D{"Deduplication with Strong Detections"}
    D -- Overlaps Strong --> R3["Reject (Duplicate)"]
    D -- Independent --> E["Crop ROI with 10% Padding"]
    E --> F["Run GoogLeNet Classification"]
    F --> G{"Pred Class == D40 && P(D40) >= 0.50?"}
    G -- No --> R4["Reject (Classifier Veto)"]
    G -- Yes --> H["Promote to VERIFIED_BORDERLINE<br/>Rule: RC2_RULE_B"]
```

---

### 3.2 Video Stream Verification: Rule T1

In continuous video streams, single-frame false alarms can occur due to transient shadows, motion blur, or dynamic lighting. Rule T1 establishes temporal hysteresis:

1. **Provisional State (`BORDERLINE_PROVISIONAL`)**:
   A borderline candidate passing the geometric gate and GoogLeNet verification in an individual frame enters the tracker with state `BORDERLINE_PROVISIONAL`.
2. **Multi-Frame Persistence Promotion**:
   - If the track is re-observed in a subsequent sampled frame ($\ge 2$ analyzed frames), it is promoted to `VERIFIED_BORDERLINE` (`RC2_RULE_T1`).
   - If in any frame an observation reaches confidence $\ge 0.20$, the track is immediately promoted to `STANDARD` (`NONE`).
3. **Flicker Expiration**:
   Any track that concludes the video with only 1 observation and remains in `BORDERLINE_PROVISIONAL` is expired and discarded during `tracker.finalize()`. It never becomes a municipal work order.

---

## 4. System Implementation & Integration

### 4.1 C++ Core Engine
- **Domain Types** (`include/roadguard/core/domain_types.hpp`):
  Added `CandidateVerificationState` enum (`STANDARD`, `BORDERLINE_PROVISIONAL`, `VERIFIED_BORDERLINE`) and string converter. Extended `DamageEvent` with `verification_state` and `verification_rule`.
- **Pipeline & Geometrics** (`include/roadguard/vision/pipeline.hpp`, `src/vision/pipeline.cpp`):
  Implemented `evaluate_geometric_plausibility()`. Added Rule B logic in `Pipeline::analyze_image()` and updated options to include `enable_borderline_verification` (default `true`).
- **Reports & Visuals** (`src/evaluation/report_exporter.cpp`, `src/vision/image_io.cpp`):
  JSON reports output a dedicated `verification` block. CSV reports output `verification_state`. Image visualizer tags verified boxes with `[V]`.
- **CLI Options** (`app/main.cpp`):
  Added `--no-borderline-verification` flag to allow operator override.

### 4.2 Python Video Processor & Dashboard
- **Video Processing** (`scripts/video_processor.py`):
  Implemented `evaluate_geometric_plausibility_py()`, candidate partitioning, and Rule T1 lifecycle in `ProductionTemporalTracker`. Video annotation overlays display `[V]` on verified borderline tracks.
- **Persistence Layer** (`app/dashboard/database.py`):
  Added `verification_state` and `verification_rule` columns to SQLite `damage_events` table with automatic, backward-compatible migration.
- **REST API & UI** (`app/dashboard/server.py`, `app/dashboard/static/app.js`):
  Exposed verification metadata across endpoints. Dashboard work order table, image cards, and video track tables render a green `[Verified]` badge for `VERIFIED_BORDERLINE` detections.

---

## 5. Verification & Validation Evidence

### 5.1 Motivating Regression Case
In `demo_road_sample_02_potholes.jpg`:
- Baseline `0.2.0-rc1` at `0.20` threshold: **0 defects detected** (pothole proposal with detector confidence $0.1623$ rejected).
- `0.2.0-rc2` at `0.20` threshold with Rule B:
  - Raw detector confidence: `0.1623` (preserved).
  - GoogLeNet class prediction: `D40` (Pothole Structural Cavity).
  - GoogLeNet confidence: `0.5122` ($51.22\% \ge 50\%$).
  - Result: **1 defect detected** (`VERIFIED_BORDERLINE`, `RC2_RULE_B`, Priority `HIGH`, Severity `69.3`).

### 5.2 Clean Road Specificity
Across 7 confirmed clean road surfaces evaluated in acceptance testing:
- Detections $\ge 0.15$: **0**
- False alarms introduced: **0**
- Specificity: **100%**

### 5.3 Video Temporal Hysteresis (Rule T1)
Tested on `gemini_generated_video_424a94b3.mp4`:
- Genuine multi-frame pothole tracks persist and promote cleanly.
- Single-frame detector flickers ($0.15 \le \text{conf} < 0.20$) cleanly expire upon `finalize()` and produce zero false municipal work orders.

---

## 6. CLI & Configuration Guide

| Mode | Command / Flag | Behavior |
| :--- | :--- | :--- |
| **Default Production (RC2)** | `roadguard_app.exe --input <file> --output <dir>` | Threshold 0.20 with Rule B/T1 verification active. |
| **Bypass Verification (RC1)**| `roadguard_app.exe --input <file> --no-borderline-verification` | Strict 0.20 cutoff; identical to RC1 behavior. |
| **Custom Sensitivity** | `roadguard_app.exe --input <file> --conf 0.15` | Manual low-threshold inspection mode. |
