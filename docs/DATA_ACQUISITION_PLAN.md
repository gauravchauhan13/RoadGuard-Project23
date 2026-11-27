# Project 23 Data Acquisition Plan
## Targeted Procurement Strategy for Genuinely Missing Data Capabilities

---

### 1. Overview and Operational Principles
Following the exhaustive data readiness audit conducted in `docs/DATA_READINESS.md`, this plan details the specific procurement, licensing, metadata verification, and quality screening procedures for **genuinely missing data capabilities** in **Project 23 (Urban Pothole and Road Damage Assessment System)**.

In strict compliance with Phase 3 instructions:
- **No data is downloaded or fabricated in this phase.**
- Where final dataset selection requires further empirical or legal investigation, it is formally designated as **`CANDIDATE DATASET RESEARCH REQUIRED`**.
- This plan targets only identified gaps necessary to satisfy `problem.txt` Requirements 2, 7, 8, 9, and 10.

---

### 2. Targeted Acquisition Gaps

#### Gap 1: Raw Still Images and 2D Detection Annotations (RDD2022 & HRP4K)
1. **Why Needed**: Required to rehydrate the vision pipeline for detection benchmarking (`problem.txt` Req #7 & #8) and to support C++ runtime evaluation against frozen E08 metrics.
2. **Requirements Mapping**: `problem.txt` Req #2, #7, #8; `docs/SRS.md` DR-001, DR-004, FR-001.
3. **Minimum Metadata**: Image filename, width ($\ge 640$), height ($\ge 480$), format (JPEG/PNG), SHA256 hash.
4. **Minimum Labels**: 2D bounding boxes normalized in YOLO format for classes D00, D10, D20, D40.
5. **Provenance Requirement**: Must document upstream Kaggle/IEEE repository URL, release version, and author attribution.
6. **Licensing Requirement**: Formal verification of open-access redistribution rights (e.g. CC BY-SA 4.0 or academic evaluation license).
7. **Quality Checks**: Image decodability, non-zero dimensions, coordinate bounds $[0.0, 1.0]$, box area $> 16\text{ px}^2$.
8. **Split/Leakage Constraints**: The 1,615 locked test images identified in E08 records must be partitioned strictly into the frozen Test split; zero test images may enter training or validation.
9. **Status**: **`CANDIDATE DATASET RESEARCH REQUIRED`** (Formal legal audit of RDD2022 and HRP4K redistribution terms required before local ingestion).

---

#### Gap 2: Road Video Inspection Streams and Frame Extraction
1. **Why Needed**: Required to satisfy `problem.txt` Req #2 ("video and GPS-tagged frames") and edge inference streaming benchmarks (`problem.txt` Req #10).
2. **Requirements Mapping**: `problem.txt` Req #2, #10; `docs/SRS.md` DR-001, DR-003, DR-005, NFR-001.
3. **Minimum Metadata**: Video container format (MP4/H.264), frame rate (FPS), duration, spatial resolution ($\ge 1080\text{p}$ preferred), capture timestamp.
4. **Minimum Labels**: Extracted frame indices, timestamps, and bounding box annotations for visible road surface defects.
5. **Provenance Requirement**: Municipal DOT partner records, licensed public road inspection dashcam repositories, or open-access driving datasets.
6. **Licensing Requirement**: Open-access commercial/research permissive license or formal municipal data transfer agreement.
7. **Quality Checks**: Bitrate stability, absence of severe lens blur, windshield glare $< 20\%$ of frame area.
8. **Split/Leakage Constraints**: Entire video stream (`video_id`) must be assigned to ONE partition; zero cross-split frame leakage permitted.
9. **Status**: **`CANDIDATE DATASET RESEARCH REQUIRED`** (Evaluate candidate open driving datasets such as BDD100K dashcam sequences or municipal open data feeds).

---

#### Gap 3: Synchronized GPS Telemetry and Geotag Validation Tracks
1. **Why Needed**: Required to validate "geotag error" (`problem.txt` Req #10) and enable municipal GIS work order mapping.
2. **Requirements Mapping**: `problem.txt` Req #2, #10; `docs/SRS.md` DR-001, ER-004.
3. **Minimum Metadata**: WGS84 Latitude, Longitude, Altitude, GPS horizontal accuracy (m), UTC timestamp, location source (NMEA/EXIF).
4. **Minimum Labels**: Ground-truth surveyed spatial coordinates for road defects to measure localization error distance ($E_{\text{geo}} = \|\mathbf{x}_{\text{pred}} - \mathbf{x}_{\text{gt}}\|_2$).
5. **Provenance Requirement**: Logged GPS receiver hardware specs (e.g. u-blox GNSS receiver) or recorded NMEA sentence stream.
6. **Licensing Requirement**: Unrestricted or compatible with municipal spatial data standards.
7. **Quality Checks**: Coordinates strictly within $[-90, 90]$ and $[-180, 180]$, horizontal dilution of precision (HDOP) $< 2.5$, camera-GPS sync offset $|\Delta t| \le 250\text{ ms}$.
8. **Split/Leakage Constraints**: Geographic road segment spatial clustering ($\ge 500\text{m}$ buffer) preventing spatial correlation between Train and Test.
9. **Status**: **`CANDIDATE DATASET RESEARCH REQUIRED`** (Assess whether municipal GIS feeds or open GNSS vehicle logs are viable).

---

#### Gap 4: Semantic Segmentation Ground Truth Masks
1. **Why Needed**: Required to satisfy `problem.txt` Req #7 ("segment road defects") and Req #8 ("benchmark semantic segmentation", reporting IoU).
2. **Requirements Mapping**: `problem.txt` Req #7, #8, #10; `docs/SRS.md` DR-004, ER-002.
3. **Minimum Metadata**: Paired image path, mask dimensions ($H \times W$), color space (`CV_8UC1`).
4. **Minimum Labels**: Pixel-level class masks with classes $\{0: \text{Background}, 1: \text{D00}, 2: \text{D10}, 3: \text{D20}, 4: \text{D40}, 255: \text{Ignore}\}$.
5. **Provenance Requirement**: Upstream annotated benchmark or municipal public works manual polygon annotation log.
6. **Licensing Requirement**: Permissive open-access or research license.
7. **Quality Checks**: Exact dimensional match with parent image, valid pixel palette $\{0, 1, 2, 3, 4, 255\}$.
8. **Split/Leakage Constraints**: Masked images must inherit the exact `leakage_group_id` of the source image.
9. **Status**: **`CANDIDATE DATASET RESEARCH REQUIRED`** (Investigate candidate road surface segmentation benchmarks such as CrackForest, CFD, or GAPs384, or municipal polygon annotation toolchain).

---

#### Gap 5: Longitudinal Temporal Deterioration Time Series
1. **Why Needed**: Required for the LSTM deterioration forecasting model (`problem.txt` Req #9).
2. **Requirements Mapping**: `problem.txt` Req #9; `docs/SRS.md` DR-001, FR-004.
3. **Minimum Metadata**: Municipal road segment ID, inspection date/epoch, traffic loading volume (AADT), precipitation/environmental variables.
4. **Minimum Labels**: Historical pavement condition indices or observed distress densities across $\ge 3$ consecutive inspection epochs.
5. **Provenance Requirement**: Municipal Department of Transportation pavement management databases (PMS) or calibrated physical decay models.
6. **Licensing Requirement**: Public sector open data license or synthetic physics-based decay simulation protocol.
7. **Quality Checks**: Strictly monotonically increasing timestamps ($t_0 < t_1 < \dots < t_K$), positive distress metrics.
8. **Split/Leakage Constraints**: Group-level split by `road_segment_id` or strictly forward-looking chronological split ($t \le T_{\text{cutoff}}$ for Train).
9. **Status**: **`CANDIDATE DATASET RESEARCH REQUIRED`** (Investigate municipal open infrastructure datasets or design physics-informed synthetic degradation curves).

---

#### Gap 6: Verified Negative (Undamaged) Road Pavement Samples
1. **Why Needed**: Required to calibrate model precision and prevent false positive alarms on pristine roads (`docs/SRS.md` DR-004).
2. **Requirements Mapping**: `problem.txt` Req #2; `docs/SRS.md` DR-004, ER-001.
3. **Minimum Metadata**: Image dimensions, capture timestamp, camera specifications, SHA256 hash.
4. **Minimum Labels**: Empty 2D detection text file (0 bytes), confirmed by secondary human review.
5. **Provenance Requirement**: Ingested alongside inspection video streams or public benchmark negative subsets.
6. **Licensing Requirement**: Identical to primary vision dataset.
7. **Quality Checks**: Thorough visual audit confirming 0 distress instances across all 4 classes.
8. **Split/Leakage Constraints**: Partitioned alongside positive samples within each leakage group.
9. **Status**: **`CANDIDATE DATASET RESEARCH REQUIRED`** (Curate negative frames from public road video archives).

---

### 3. Implementation Phasing
```
  [Phase 3: Governance & Readiness Audit] (CURRENT - COMPLETE)
                    │
                    ▼
  [Candidate Research & Licensing Clearance]
                    │
                    ▼
  [Targeted Ingestion & Verification Scripts]
                    │
                    ▼
  [Deduplication, Annotation & Partitioning]
                    │
                    ▼
  [Dataset Version Manifest Freeze (v1.0.0)]
```
No raw data acquisition will proceed until formal legal clearance and verification scripts are reviewed and authorized.
