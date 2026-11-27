# RoadGuard (Project 23) — Urban Pavement Assessment Engine

**Live Dashboard:** https://roadguard-dashboard.onrender.com  
**Industry Domain:** Municipal Infrastructure & Public Works  
**Release Identifier:** `RoadGuard-0.2.0-rc2.1` (Project 23 Preferred Release Candidate)  
**Status:** **FROZEN — PREFERRED RELEASE CANDIDATE**  
**Audit & Closure Date:** November 22, 2026  

---

## 1. Project Title & Overview
**RoadGuard (Project 23)** is a production-grade, AI-assisted engineering system developed for municipal public works departments, road authorities, and highway maintenance contractors. The system automates the inspection of urban road surfaces by processing dashcam imagery, video streams, and synchronized GPS telemetry to detect, classify, segment, score, and rank pavement defects for maintenance work orders.

The platform integrates native high-performance ISO C++20 core libraries with deep learning perception models, real-time temporal tracking, spatial deduplication, geospatial mapping, and an interactive local operations dashboard.

---

## 2. Core Purpose
Manual road condition assessment is slow, hazardous, expensive, and subject to human observer bias. RoadGuard solves this by providing:
- **Objective Distress Auditing:** Automated detection of longitudinal cracks, transverse cracks, alligator cracking, and potholes.
- **Priority-Ranked Work Orders:** Deterministic scoring that prioritizes severe hazards (e.g. deep potholes and fatigue cracking) into actionable municipal maintenance queues.
- **Operational Efficiency:** Edge-capable inference running locally on standard x86 CPU hardware without cloud dependencies.
- **Auditable Records:** Immutable, reproducible JSON reports, CSV work orders, GIS-compatible geospatial logs, and annotated video streams.

---

## 3. Key Features
- **Dual-Specialist Perception Router (E08):** Dynamically routes frames between crack specialist E01 (YOLOv8n) and pothole specialist E07-R1 (YOLO11n) based on local confidence margin analysis.
- **Secondary Classification Refinement:** Deep crop-level classification using GoogLeNet ONNX to suppress false alarms from lane markings, oil stains, and road shadows.
- **Crack Pixel Segmentation:** High-precision U-Net (ResNet-18 backbone) segmentation providing exact pixel-level area ratios for crack distresses.
- **Spatial Duplicate Consolidation:** Intelligent bounding-box suppression using IoU ($\ge 0.50$) and geometric containment ($\ge 0.70$) to prevent duplicate counts in dense defect clusters.
- **Inter-Frame Temporal Tracking:** Multi-frame spatial IoU tracker consolidating moving video detections into persistent damage tracks, saving up to 70% of redundant secondary inferences.
- **Geospatial Synchronization:** NMEA GPS parsing with high-accuracy linear timestamp interpolation ($\Delta t < 0.1$s) and visual-only fallback for un-geotagged footage.
- **Zero-Cloud Offline Autonomy:** 100% self-contained inference via ONNX Runtime CPU with graceful offline grid mapping when internet tiles are unreachable.
- **Modern Municipal Dashboard:** Local web application with live processing progress, video scrubbing, interactive map defect pins, work order management, and analytics charts.

---

## 4. Architecture Summary
RoadGuard operates as a deterministic multi-stage perception and assessment pipeline:

```text
Input Video / Image Ingress
           ↓
Letterbox Preprocessing (NCHW)
           ↓
E08 Dual-Specialist Detection (YOLOv8n + YOLO11n)
           ↓
Spatial IoU & Containment Consolidation
           ↓
P23-CLS-02 GoogLeNet Secondary Classification (Active ONNX)
           ↓
Secondary Segmentation:
  - Cracks (D00, D10, D20) → P23-SEG-01 U-Net ONNX
  - Potholes (D40)         → Geometric Cavity Proxy (N/A Mask)
           ↓
Deterministic Severity Engine [0, 100]
           ↓
Municipal Urgency Engine (Critical / High / Medium / Low)
           ↓
Temporal Tracking & Multi-Frame Deduplication
           ↓
Geospatial Synchronization (NMEA GPS / Geolocation)
           ↓
Local SQLite Audit Persistence (roadguard_pavement.db)
           ↓
Web Dashboard / JSON Reports / CSV Work Orders / Annotated Media
```

---

## 5. Damage Distress Taxonomy
RoadGuard adheres strictly to the canonical international pavement distress taxonomy established by RDD2022:

| Class Code | Distress Name | Visual Description | Municipal Hazard Profile | Segmentation Policy |
| :---: | :--- | :--- | :--- | :--- |
| **D00** | Longitudinal Crack | Cracks aligned parallel to traffic direction | Moisture ingress leading to sub-base softening | U-Net binary crack mask |
| **D10** | Transverse Crack | Cracks perpendicular to traffic direction | Thermal contraction / structural joint distress | U-Net binary crack mask |
| **D20** | Alligator Crack | Interconnected polygonal fatigue cracking | Structural base failure requiring milling/patching | U-Net binary crack mask |
| **D40** | Pothole | Bowl-shaped structural depression | Immediate tire/wheel hazard; critical priority | Geometric cavity proxy |

---

## 6. Production Model Inventory

| Specialist ID | Task | Architecture | Checkpoint Path | Checkpoint SHA-256 |
| :--- | :--- | :--- | :--- | :--- |
| **E01** | Crack Detection | YOLOv8n ($640\times640$) | `models/deployment/detection/e01_best.onnx` | `1b4cc91f6a7e609318b8acd9c7ce2fef2d1585b8cc65a9c5feaa309143100b61` |
| **E07-R1** | Pothole Detection | YOLO11n ($960\times960$) | `models/deployment/detection/e07_r1_best.onnx` | `257396db1be0834d5c74a2d401a25ad747484763b0ce5506ac21f3099c6325cd` |
| **E08** | Specialist Router | Confidence Margin Policy | Policy Rule ($\tau = 0.050$) | Governed in `Project23_RoadGuard_E08_Frozen/` |
| **P23-CLS-02**| Classification | GoogLeNet (Inception) | `models/deployment/classification/p23_cls_02_googlenet.onnx` | `b8e5bc324a594133f8bd213d063350d36f66d389590ba6f088158d70d9fd7485` |
| **P23-SEG-01**| Crack Segmentation | U-Net (ResNet-18) | `models/deployment/segmentation/p23_seg_01_unet.onnx` | `5c92ca772e44d567eb8437d88e39e0a4f1a4385addedcb8dd1d33c6a3ef8c5aa` |
| **P23-SEQ-01**| Deterioration | 2-Layer LSTM | `src/sequence/deterioration_lstm.cpp` | `4dc722a2c606d22d35878ba6391db7e8a56dbd6c0d822bf6d699b0ccdc4611c5` (dataset) |
| **P23-VAE-01**| Augmentation | Conv-VAE | `src/generative/vae.cpp` | Quarantined research asset (Zero production inference) |

---

## 7. Installation Prerequisites
Tested on standard Windows 11 / Server 2022 (x86_64):
- **C++ Compiler:** Microsoft Visual C++ 19.40+ (Visual Studio 2022 or Build Tools).
- **Build System:** CMake 3.20+ and MSBuild (or Ninja).
- **Python:** Python 3.12 (x86_64).
- **Video Codec:** OpenH264 runtime DLL (`openh264-2.5.0-win64.dll` included in repository root).

---

## 8. Build Instructions (C++ Core)

From the project root (`D:\RG`):

```powershell
# 1. Configure Release build
cmake -B build/release -S . -DCMAKE_BUILD_TYPE=Release

# 2. Compile Release executable and libraries
cmake --build build/release --config Release

# 3. Configure and compile Debug build (optional for developer auditing)
cmake -B build/debug -S . -DCMAKE_BUILD_TYPE=Debug
cmake --build build/debug --config Debug
```

---

## 9. Dashboard Installation (Python Environment)

Install the pinned runtime and verification dependencies:

```powershell
# Create and activate virtual environment (optional)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install required dependencies
pip install -r requirements.txt
```

---

## 10. Running RoadGuard

### Starting the Operations Dashboard
Launch the unified FastAPI server and web dashboard:

```powershell
python app/dashboard/server.py
```
Open your browser to:
```text
http://127.0.0.1:8000
```
The dashboard provides full access to Overview, Analyze Image, Analyze Video, Map Locations, Work Order Management, Analytics Charts, and Audit History.

---

## 11. Command-Line Image Analysis
The native C++ assessment engine can be invoked directly from PowerShell:

```powershell
# Analyze a single road image using the Balanced Production Profile (0.20):
.\build\release\Release\roadguard_app.exe analyze data\demo\demo_road_sample_01.jpg --output outputs\inspections --conf 0.20

# Analyze using the High-Recall Audit Profile (0.15):
.\build\release\Release\roadguard_app.exe analyze data\demo\demo_road_sample_02_potholes.jpg --output outputs\inspections --conf 0.15
```

---

## 12. Video Stream Processing
Video streams can be analyzed via the web dashboard or directly using the video processor script:

```powershell
python -c "
from scripts.video_processor import process_video_inspection
res = process_video_inspection(
    video_path='outputs/dashboard_videos/SES-DEMO-20261122_013532/gemini_generated_video_424a94b3.mp4',
    output_dir='outputs/video_inspections',
    analysis_fps=2.0,
    conf_threshold=0.20,
    session_id='SES-CLI-RUN-01'
)
print('Status:', res['session']['status'], '| Tracks:', len(res['damage_events']))
"
```

---

## 13. GPS Telemetry Format
RoadGuard supports optional GPS telemetry in two industry-standard formats:

### NMEA Sentences (`.nmea` / `.txt` / `.log`)
Standard `$GPRMC` or `$GPGGA` sentences:
```text
$GPRMC,032512.000,A,1308.2345,N,08016.5432,E,15.2,180.0,221126,,,A*7C
$GPGGA,032512.000,1308.2345,N,08016.5432,E,1,08,1.2,15.4,M,-2.5,M,,*4A
```

### Telemetry CSV (`.csv`)
Comma-separated values with timestamp, latitude, and longitude:
```csv
timestamp,latitude,longitude,speed_kmh
0.0,13.082345,80.165432,25.4
0.5,13.082378,80.165455,25.6
1.0,13.082412,80.165478,25.3
```
*Note:* GPS is completely optional. Footage uploaded without GPS telemetry processes normally in visual-only mode with null coordinates in the database.

---

## 14. Sovereign Offline Operation
RoadGuard requires **zero cloud connectivity** during inference:
- All neural networks run locally via ONNX Runtime CPU.
- Work orders, sessions, and telemetry are persisted to local SQLite (`roadguard_pavement.db`).
- In air-gapped environments where OpenStreetMap tiles cannot be retrieved, the Leaflet map UI automatically degrades into an **Offline Grid Coordinate Mode**, displaying defect pins and GPS track lines without freezing or throwing UI errors.

---

## 15. Operating Profiles

1. **Balanced Production Profile (Default: `0.20`)**:
   - Primary operational threshold for municipal maintenance crews.
   - Verified 0% false-positive rate across clean road surfaces (7/7 clean roads produced 0 false alarms).
   - Minimizes unnecessary work-order triage.
2. **High-Recall Audit Profile (`0.15`)**:
   - Recommended for post-disaster, post-monsoon, or warranty-claim inspections.
   - Recovers faint, low-contrast, or shadow-obscured defects (e.g. raw detector proposals around confidence 0.162).
   - Accepts a modest increase in candidate defect volume in exchange for maximum hazard recall.

---

## 16. Output Deliverables & Artifacts
Every inspection session produces:
1. **Annotated Imagery:** High-resolution JPEG with color-coded bounding boxes, defect tags, severity scores, and urgency badges.
2. **Annotated Video:** H.264/AVC1 MP4 video with real-time HUD overlays, bounding boxes, and track IDs.
3. **Structured JSON Report:** ISO-compliant audit file containing image dimensions, router decisions, model versions, and complete defect arrays.
4. **Municipal Work Order CSV:** Tabular dispatch file ready for direct import into municipal GIS / Cityworks work management databases.

---

## 17. Automated Testing & Verification

### C++ ISO C++20 CTest Suite (11 Tests)
```powershell
# Run Release CTests
ctest --test-dir build/release -C Release --output-on-failure

# Run Debug CTests
ctest --test-dir build/debug -C Debug --output-on-failure
```
*Result:* 11/11 tests pass in Debug (3.59s) and Release (1.80s), including 16 backend pipeline validation checks.

### Python Automated Suite (36 Tests)
```powershell
python -m pytest tests/ -W ignore
```
*Result:* 36/36 tests pass across API endpoints, video playback, geolocation, duplicate consolidation, and the 17-point robustness fault-injection suite.

---

## 18. Benchmark Summary (Persisted Governed Records)

- **Detection (E08 Dual Router):** $\text{mAP50} = \mathbf{0.5512}$, $\text{mAP50-95} = \mathbf{0.2925}$ on locked test set.
- **Classification (P23-CLS-02 GoogLeNet):** Validation Macro-F1 = $\mathbf{0.7034}$, Locked Test Accuracy = $\mathbf{0.8013}$.
- **Crack Segmentation (P23-SEG-01 U-Net):** Locked Test Global IoU = $\mathbf{0.7030}$, Dice = $\mathbf{0.8256}$, Precision = $\mathbf{0.8078}$, Recall = $\mathbf{0.8443}$.
- **Inference Latency:** Image analysis = **150–250 ms**; Video 2.0 FPS analysis = **~245 ms/frame** on standard CPU.

---

## 19. Known Limitations & Error Analysis

| Observation / Case | Classification | Explanation & Operational Handling |
| :--- | :---: | :--- |
| **0.162 Pothole Proposal Cutoff** | `OPERATING TRADE-OFF` | In `demo_road_sample_02_potholes.jpg`, a pothole proposal has raw YOLO confidence 0.162. Pruned at 0.20; successfully recovered in High-Recall mode (0.15). |
| **D20 (Alligator) vs D40 Spalling** | `MODEL LIMITATION` | Incipient potholes forming within deep alligator cracking may exhibit mixed class proposals. Temporal tracking stabilizes this via observation voting. |
| **Roadside Shadow False Positives** | `OPERATING TRADE-OFF` | High-contrast linear tree shadows can occasionally mimic longitudinal cracks at confidence $< 0.15$. Pruned effectively at default threshold 0.20. |
| **DeepCrack Pothole Boundary** | `EXPECTED SCIENTIFIC LIMITATION` | U-Net was trained on crack distress. Potholes (D40) report `N/A (Pothole Cavity)` in the UI and use bounding-box geometric area as a physical proxy. |
| **Small / Distant Defect Misses** | `MODEL LIMITATION` | Defect patches smaller than $16 \times 16$ px at image horizons are filtered out to prevent noise. Vehicle approach naturally resolves defects as camera draws closer. |

---

## 20. Responsible Use & Governance Statement
- **Decision-Support Only:** RoadGuard is designed to assist, not replace, certified municipal civil engineers and road safety inspectors.
- **Field Verification Required:** Automated work orders must undergo supervisor triage prior to asphalt milling, excavation, or crew dispatch.
- **Environmental Limitations:** Visual perception requires adequate ambient daylight. System is not validated under heavy snow cover, deep standing water reflections, or zero-lux nighttime conditions without high-intensity vehicle lighting.
- **Camera Calibration:** Pixel-derived measurements represent image-plane metrics. Metric millimeter conversions require calibrated camera height and focal length models.

---

## 21. Project Repository Structure

```text
D:\RG\
├── app/                        # Application entry points (main.cpp CLI, dashboard/ web server)
├── build/                      # Build outputs (debug/ and release/ build trees)
├── cmake/                      # CMake modular configuration helpers
├── config/                     # Default operational parameters (default.json)
├── data/                       # Dataset manifests, audit logs, test locks, demo media
├── docs/                       # Authoritative documentation, SRS, architecture, validation reports
├── experiments/                # Governed experiment configs and closure records
├── include/roadguard/          # ISO C++20 public header interfaces
├── models/                     # Production ONNX and frozen source checkpoints
├── outputs/                    # Runtime outputs (inspections, videos, acceptance evidence)
├── Project23_RoadGuard_E08_Frozen/ # Authoritative immutable E08 research baseline
├── research/                   # Offline research & training references
├── scratch/                    # Diagnostic audit utilities
├── scripts/                    # Automation utilities & video processing pipeline
├── src/                        # ISO C++20 implementation sources
├── tests/                      # C++ CTests and Python automated regression suites
├── third_party/                # Header-only dependencies (ONNX Runtime headers, STB)
├── CMakeLists.txt              # Root CMake build specification
├── CMakePresets.json           # Standardized configure and build presets
├── openh264-2.5.0-win64.dll    # OpenH264 video encoding runtime
├── problem.txt                 # Authoritative Project 23 requirements specification
├── PROJECT_STATUS.md           # Concise authoritative project status
├── requirements.txt            # Python pinned runtime dependencies
└── README.md                   # Complete system overview and operational guide
```

---

## 22. Requirements 1–10 Status Summary

- **Req #1 (SRS & Use Case):** **COMPLETE**
- **Req #2 (Video & GPS Telemetry):** **PARTIAL** (Full pipeline functional; authentic municipal hardware fleet GPS unverified)
- **Req #3 (Mathematical Sandbox):** **COMPLETE**
- **Req #4 (Neural Fundamentals):** **COMPLETE**
- **Req #5 (Optimization & Ablations):** **COMPLETE**
- **Req #6 (Alternative Learning Rules):** **COMPLETE**
- **Req #7 (Perception & Urgency Engine):** **COMPLETE**
- **Req #8 (Vision Benchmark):** **COMPLETE**
- **Req #9 (LSTM & VAE Advanced ML):** **COMPLETE**
- **Req #10 (Integrated C++ Application):** **PARTIAL** (Exceeds latency/perception metrics; Severity F1 and GPS meter error unmeasurable without governed ground truth)

---

## 23. Official Release Status

# **RELEASE CANDIDATE (RC1)**
**Build Identifier:** `RoadGuard-0.2.0-rc1`  
**Closure State:** Formally closed for research and core development; operational pipeline verified and packaged for municipal pilot trials.
