# Project 23 Dataset Card: Urban Road Damage Assessment
## Industry Domain: Municipal Infrastructure

---

### 1. Dataset Card Summary
- **Project Identity**: Project 23 — Urban Pothole and Road Damage Assessment System.
- **Current Status**: **PHASE 3 GOVERNANCE AND INVENTORY BASELINE ESTABLISHED**.
- **Governance Standards**: Adheres strictly to `docs/SRS.md` (DR-001 through DR-007) and `problem.txt` Requirement #2.
- **Authoritative Data Boundary**: Clearly distinguishes historical frozen experiment evidence (`Project23_RoadGuard_E08_Frozen/`) from planned operational datasets. Raw image and video files are **NOT** stored in the Git repository.

---

### 2. Dataset Purpose & Intended Use
Municipal roadway infrastructure management requires automated, reproducible identification and prioritization of pavement surface distresses. The RoadGuard data system is designed to support:
1. **Pavement Distress Detection**: Localizing road surface anomalies (linear cracking, alligator cracking, and potholes) via 2D bounding boxes.
2. **Distress Segmentation**: Delineating geometric distress contours and pothole cavity areas via pixel-level masks.
3. **Pavement Classification**: Screening scenes for structural damage vs. pristine pavement (positive vs. negative classification).
4. **Maintenance Urgency & Severity Scoring**: Estimating defect progression and ranking intervention priority for municipal public works departments.
5. **Geospatial Infrastructure Mapping**: Correlating detected road defects with WGS84 GPS coordinates for GIS integration and road asset management systems.
6. **Temporal Deterioration Modeling**: Analyzing sequence transitions over time to forecast pavement decay trajectories.

---

### 3. Historical Data Foundation (RoadGuard E08 Evidence)
The project inherits scientific evidence from the frozen **RoadGuard E08** ensemble routing study.

#### 3.1 Historical Sources Identified in Workspace Records
From `Project23_RoadGuard_E08_Frozen/` records (`e08_frozen_config.json`, `E08_PRETEST_FREEZE.json`, `E08_EXPERIMENT_CLOSURE.json`):
1. **RDD2022 India Subset**:
   - *Role in E08*: Primary training and validation domain for the E01 specialist (YOLOv8n @ 640px).
   - *Locked-Test Evaluation Slice*: 715 evaluation images containing linear and fatigue cracks and potholes.
   - *Local Raw Data Availability*: **NO** (Only model weights, validation predictions, and test summary records are locally present).
2. **HRP4K (High-Resolution Potholes 4K)**:
   - *Role in E08*: Specialized high-resolution pothole domain for the E07-R1 specialist (YOLO11n @ 960px).
   - *Locked-Test Evaluation Slice*: 900 high-resolution evaluation images focusing on pothole distress (D40).
   - *Local Raw Data Availability*: **NO** (Raw image files reside on upstream Kaggle archive; only serialized checkpoints and evaluation summaries are locally present).

#### 3.2 Locked-Test Evidence Summary (Immutable Baseline)
The historical E08 evaluation was conducted on a combined locked test partition of **1,615 images** (715 RDD2022 India + 900 HRP4K) with **1,581 ground-truth bounding boxes**:
- **E01 Standalone (YOLOv8n @ 640px)**: $mAP_{50} = 0.457526$, $mAP_{50-95} = 0.245635$
- **E07-R1 Standalone (YOLO11n @ 960px)**: $mAP_{50} = 0.364323$, $mAP_{50-95} = 0.162243$
- **E08 Routed Ensemble ($\Delta D40_{max} > 0.050$)**: $mAP_{50} = 0.543951$, $mAP_{50-95} = 0.292505$
- **E08 Relative Gain**: $+19.08\%$ vs. E01, $+80.29\%$ vs. E07-R1.

> [!IMPORTANT]
> **E08 Frozen Status**: The E08 experiment is formally **CLOSED**. The 1,615 locked test images and their associated labels must remain strictly immutable. They CANNOT be used for training, hyperparameter tuning, model selection, or feature engineering for future Project 23 components.

---

### 4. Current Raw Data Availability vs. Evidence Status
| Data Modality / Source | Evidence in Workspace | Raw Data Available Locally? | Status |
| :--- | :--- | :--- | :--- |
| **E08 Historical Test Records** | Full JSON/CSV metrics, config, weights | No raw image tensors | **EVIDENCE VERIFIED / RAW ABSENT** |
| **RDD2022 India (Raw Images)** | Cited in closure logs & test splits | No | **MISSING IN WORKSPACE** |
| **HRP4K (Raw Images)** | Cited in closure logs & test splits | No | **MISSING IN WORKSPACE** |
| **Municipal Road Video Streams** | Mandated by `problem.txt` Req #2 | No | **MISSING IN WORKSPACE** |
| **GPS Telemetry Tracks** | Mandated by `problem.txt` Req #2 | No | **MISSING IN WORKSPACE** |
| **Semantic Segmentation Masks**| Mandated by `problem.txt` Req #7 | No | **MISSING IN WORKSPACE** |
| **Temporal Pavement Sequences** | Mandated by `problem.txt` Req #9 | No | **MISSING IN WORKSPACE** |
| **Negative (Undamaged) Frames** | Mandated by `docs/SRS.md` DR-004 | No | **MISSING IN WORKSPACE** |

---

### 5. Class Taxonomy and Label Contracts

#### 5.1 Authoritative Detection Taxonomy (Preserved from E08)
The project strictly preserves the frozen 4-class road damage taxonomy established in E08 (`Project23_RoadGuard_E08_Frozen/config/e08_frozen_config.json`):
- **Class 0 (`D00`)**: Longitudinal Linear Cracking (parallel to traffic direction).
- **Class 1 (`D10`)**: Transverse Linear Cracking (perpendicular to traffic direction).
- **Class 2 (`D20`)**: Alligator Cracking / Fatigue Network Cracking (interconnected mesh).
- **Class 3 (`D40`)**: Potholes / Severe Cavity Depression.

#### 5.2 Extended Project 23 Multitask Contracts
To satisfy `problem.txt` Requirements 7, 8, 9, and 10, the taxonomy is mapped to multiple downstream representation contracts:
1. **Binary Classification**:
   - `0`: Undamaged / Pristine Road Surface (Negative sample).
   - `1`: Damaged Pavement (Presence of any distress $\ge 1$ of D00, D10, D20, D40).
2. **Object Detection**:
   - 2D Bounding Boxes: $[x_{center}, y_{center}, w, h]$ normalized to $[0.0, 1.0]$.
   - Classes: $\{0: \text{D00}, 1: \text{D10}, 2: \text{D20}, 3: \text{D40}\}$.
3. **Semantic Segmentation**:
   - Pixel-level single-channel 8-bit mask ($H \times W$):
     - `0`: Background / Undamaged Pavement / Non-Road pixels.
     - `1`: Longitudinal Cracks (D00).
     - `2`: Transverse Cracks (D10).
     - `3`: Alligator Cracks (D20).
     - `4`: Potholes (D40).
     - `255`: Ignore / Unlabeled (road edges, glare, occlusions).
4. **Maintenance Urgency / Severity Index**:
   - Domain-neutral severity metric computed from localized defect geometry, area fraction, and depth indicators (severity ranking 1 to 5).
5. **Temporal Pavement History**:
   - Time series of distress indices $(t_0, t_1, \dots, t_k)$ associated with specific road segment identifiers for LSTM sequence learning.

---

### 6. Provenance and Legal Licensing Review (Local Evidence Audit)

#### 6.1 Audit Methodology
A strict local audit of all text-readable files in `Project23_RoadGuard_E08_Frozen/` and the workspace root was conducted without external web assumptions.

#### 6.2 Evidence Findings
1. **RDD2022 India Evidence**:
   - Mentioned in `E08_PRETEST_FREEZE.json` and `E08_EXPERIMENT_CLOSURE.json`.
   - Originated from the IEEE BigData Global Road Damage Detection Challenge (RDD2022).
   - *License Status in Workspace*: **LICENSE UNKNOWN — VERIFICATION REQUIRED**. No license agreement text file or explicit copyright header is stored in the local frozen package.
   - *Action*: Formal license verification required before raw dataset re-ingestion or commercial deployment.
2. **HRP4K Evidence**:
   - Mentioned in `E08_PRETEST_FREEZE.json` as `/kaggle/input/datasets/gauravchauhan13/roadguard-e07-r1-final-model/weights/best.pt`.
   - *License Status in Workspace*: **LICENSE UNKNOWN — VERIFICATION REQUIRED**. Upstream Kaggle repository terms and redistribution constraints are not locally documented.
   - *Action*: Conduct licensing audit of upstream source before raw asset ingestion.

---

### 7. Data Quality, Deduplication, and Leakage Prevention Policies

#### 7.1 Deduplication Framework
To comply with `docs/SRS.md` DR-003:
- **Level 1 (Exact Deduplication)**: SHA256 cryptographic byte hashes are computed across all raw media files. Duplicate byte hashes are grouped, logged, and isolated to prevent multi-copy redundancy.
- **Level 2 (Near-Duplicate Screening)**: Perceptual hashing (e.g., 64-bit difference hash `dHash` or perceptual hash `pHash`) and feature similarity screening are applied to identify visually identical video frames captured in rapid succession.

#### 7.2 Leakage-Safe Partitioning Policy
To comply with `docs/SRS.md` DR-005 and DR-006:
- **Group-Aware Isolation**: Partitioning into Train, Validation, and Test sets is performed strictly at the **Leakage Group** level (`leakage_group_id`).
  - All frames from a given video capture sequence MUST reside entirely within ONE split.
  - All images captured along the same continuous road segment (within a 500-meter spatial buffer) MUST reside entirely within ONE split.
  - Perceptual near-duplicate pairs MUST be assigned to the same split.
- **Split Proportions**: Proportions are task- and dataset-specific (e.g. 70/15/15 or 80/10/10 by group count), rather than arbitrary rigid image counts.
- **Negative Sample Guarantee**: Undamaged road frames (negative samples) are explicitly included across all partitions in equal representative proportions to ensure false-positive calibration.

---

### 8. Ethical, Privacy, and Responsible-Use Considerations
1. **Personally Identifiable Information (PII) Protection**:
   - Roadway imagery frequently captures pedestrian faces and vehicle license plates.
   - Pre-ingestion automated blurring or redaction must be enforced prior to public release or non-confidential model benchmarking.
2. **Municipal Operational Accountability**:
   - Model detections are diagnostic recommendations intended to assist municipal road maintenance engineers, not autonomous legal determinations.
   - System error bounds and confidence thresholds must be transparently surfaced to prevent misallocation of public municipal infrastructure repair budgets.
3. **Geographic and Socioeconomic Bias**:
   - Street surface distress appearance varies across climate zones, pavement materials (asphalt vs. concrete), and municipal maintenance regimes.
   - Models trained predominantly on high-income arterial roadways must be audited for equitable performance across suburban, rural, and under-resourced local streets.

---

### 9. Dataset Versioning Policy
All future dataset releases will adhere to `data/schemas/dataset_version.schema.json`:
- Semantic versioning format (`vMAJOR.MINOR.PATCH`).
- Cryptographic SHA256 manifest hash guaranteeing byte-level reproducibility.
- Deterministic partition checksums locking Train, Validation, and Test memberships.
