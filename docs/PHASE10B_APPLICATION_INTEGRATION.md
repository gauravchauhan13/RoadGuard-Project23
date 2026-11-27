# Phase 10B — Complete RoadGuard Municipal Application Integration

**Authoritative Report — Project 23: Urban Pothole and Road Damage Assessment System**  
**Date**: November 2026  
**Status**: APPROVED & COMPLETE  
**Target Environment**: Windows (x64), ISO C++20, ONNX Runtime 1.20+, Python 3.12 (FastAPI / OpenCV / SQLite)

---

## 1. Executive Summary

Phase 10B transforms the verified C++20 image-analysis backend (Phase 10A / 10A.1) into the complete, user-facing **RoadGuard Municipal Application**. The system now processes both still images and continuous patrol video feeds with synchronized GPS telemetry, tracks and deduplicates defect instances across moving camera frames, persists inspection audit records into a local SQLite database, and exposes an enterprise-grade, clean light-themed municipal dashboard.

All components adhere strictly to the immutable frozen baseline and governed model boundaries:
- **Zero Retraining / Tuning**: E01, E07-R1, E08 Confidence Router, P23-CLS-02 GoogLeNet, and P23-SEG-01 U-Net remain strictly frozen with byte-identical weights.
- **Frozen Segmentation Threshold**: U-Net defect boundary threshold remains strictly **0.50**.
- **Longitudinal LSTM Boundary**: The P23-SEQ-01 LSTM deterioration forecaster is strictly isolated to multi-period longitudinal inspection records; patrol video frames are never misrepresented as historical progression sequences.
- **Synthetic VAE Boundary**: P23-VAE generative patches remain strictly isolated from production detection, classification, and segmentation.
- **Geospatial Telemetry Disclosure**: Synthetic/simulation-based GPS telemetry is used to demonstrate geodesic interpolation and frame-synchronization workflows without fabricating false claims of municipal field data.

---

## 2. Integrated Architecture

```mermaid
flowchart TD
    subgraph Ingestion ["1. Multi-Modal Ingestion"]
        V[Patrol Video Stream MP4/AVI] --> FS[Configurable Frame Sampler]
        FS --> |Sampled Frames @ 2.0 FPS| RB[C++ RoadGuard Engine]
        G[GPS Telemetry CSV/NMEA] --> GS[Geospatial Synchronizer]
        I[Still Road Image JPEG/PNG] --> RB
    end

    subgraph CoreEngine ["2. C++20 RoadGuard Assessment Engine"]
        RB --> E08[RoadGuard-E08 Ensemble]
        E08 --> |Specialist Selection| DET[E01 / E07-R1 Detectors]
        DET --> ROI[Damage ROI Extractor]
        ROI --> CLS[P23-CLS-02 GoogLeNet Classifier]
        ROI --> SEG[P23-SEG-01 U-Net Segmenter]
        DET & CLS & SEG --> SEV[Severity Engine]
        SEV --> PRIO[Maintenance Urgency Engine]
    end

    subgraph Temporal ["3. Temporal Tracking & Telemetry Sync"]
        PRIO --> TT[TemporalTracker]
        GS --> |Haversine Interp + Latency Error| TT
        TT --> |IoU + Centroid + Class Matching| DEDUP[Deduplicated Damage Events]
    end

    subgraph Persistence ["4. Persistent Storage & API Bridge"]
        DEDUP --> DB[(SQLite Persistence: sessions, events, obs, gps)]
        DB --> API[FastAPI Local Bridge]
    end

    subgraph UI ["5. Enterprise Municipal Dashboard"]
        API --> DASH[Modern Light Dashboard]
        DASH --> T1[Overview & KPIs]
        DASH --> T2[Still Image Inspection]
        DASH --> T3[Video Ingestion & HUD]
        DASH --> T4[Geospatial Leaflet Map]
        DASH --> T5[Work-Order Management Queue]
        DASH --> T6[Pavement Analytics & Distributions]
        DASH --> T7[Audit History & CSV/JSON Exports]
        DASH --> T8[Governance & Scientific Limits]
    end
```

---

## 3. Implemented Components

### 3.1 C++ Geospatial Telemetry (`gps_telemetry.hpp` / `gps_telemetry.cpp`)
- **`GpsParser`**:
  - High-precision parser for NMEA 0183 (`$GPRMC`, `$GPGGA`) and structured CSV telemetry.
  - Coordinate hemisphere conversion (`ddmm.mmmm` to signed decimal degrees).
  - Validation guards against Null Island (`(0.0, 0.0)`) and invalid fix quality.
- **`GpsSynchronizer`**:
  - Temporal association between video frame timestamp $t_f$ and discrete GPS telemetry $t_g$.
  - Linear geodesic interpolation between flanking samples.
  - Synchronization error calculation: $\Delta t = |t_f - t_g|$ (reported in milliseconds).
  - Haversine great-circle distance calculation between arbitrary coordinates.

### 3.2 C++ Temporal Tracking & Deduplication (`temporal_tracker.hpp` / `temporal_tracker.cpp`)
- Multi-frame defect tracking state machine avoiding municipal duplicate counting:
  - **Spatial IoU association**: Bounding box overlap $\text{IoU} \ge 0.20$.
  - **Centroid proximity**: Normalized Euclidean distance $\le 0.18$.
  - **Class consistency**: Strict class agreement matching.
  - **Temporal aging**: Time gap $\Delta t > 1.5$s or missed frames $> 3$ transitions tracks to finished state.
- Aggregates peak detection confidence, representative ROI, peak severity score, and synchronized GPS coordinates into unique track identifiers (`RG-EVENT-000001`, `RG-EVENT-000002`, ...).

### 3.3 Video Sampling & Annotation Engine (`scripts/video_processor.py`)
- Samples video streams at configurable frame rates (default: `2.0 FPS`) to balance thorough coverage with CPU inference tractability.
- Dispatches sampled frames directly to the compiled C++ executable (`roadguard_app.exe analyze`).
- Renders annotated video output with:
  - Color-coded bounding boxes for each active track.
  - Track ID, class code, confidence percentage, and priority badge.
  - Municipal telemetry HUD header displaying timestamp, current GPS coordinates, and active defect count.

### 3.4 Persistent Storage Layer (`app/dashboard/database.py`)
Local SQLite database (`data/roadguard_persistence.db`) with 4 relational tables:
1. `sessions`: Ingested image and video inspection sessions with aggregate metrics and report file paths.
2. `damage_events`: Unique deduplicated pavement distress events with peak severity, priority, and coordinates.
3. `observations`: Frame-by-frame detections mapped to parent track events.
4. `gps_tracks`: Breadcrumb route trajectory samples.

### 3.5 Enterprise Dashboard UI (`app/dashboard/static/`)
Built with a clean light theme matching modern enterprise application standards:
- **Design Language**: Off-white canvas (`#F8FAFC`), pure white rounded cards (`#FFFFFF`, `border-radius: 20px`), subtle borders (`#E2E8F0`), lime-green primary accents (`#A3E635` / `#84CC16`), and dark charcoal typography (`#0F172A`).
- **Interactive Views**:
  1. *Overview*: KPI cards (Total Defects, Critical Work Orders, Potholes, Avg Severity) and priority queue summary.
  2. *Analyze Image*: Drag-and-drop road image upload, confidence slider, optional geotagging, C++ execution, annotated image viewer, and defect cards.
  3. *Video & GPS*: Video and telemetry file selection, sampling FPS slider, demo video loader, video player with HUD overlay, and track table.
  4. *Locations Map*: Interactive Leaflet.js map with severity-colored markers (Red: Critical, Orange: High, Blue: Medium/Low) and route polyline.
  5. *Work Orders Queue*: Filterable municipal dispatch table with real-time status transitions (`PENDING` $\rightarrow$ `SCHEDULED` $\rightarrow$ `DISPATCHED` $\rightarrow$ `COMPLETED`).
  6. *Analytics*: Distribution bars for distress classes and priority tiers.
  7. *Sessions History*: Archive table with frame counts, defect summaries, and one-click JSON/CSV report downloads.
  8. *Governance & Limits*: Explicit scientific disclosures on LSTM boundaries, VAE isolation, frozen weights, and simulated telemetry.

---

## 4. Verification & Test Results

### 4.1 C++ Automated Unit & Integration Tests (11/11 Passing)
Registered in CTest and verified in both **Release** and **Debug** configurations:

| # | Test Suite | Target Binary | Focus Area | Status | Time |
|---|---|---|---|---|---|
| 1 | `SmokeTest` | `test_smoke.exe` | Architecture, versioning, environment | **PASSED** | 0.02s |
| 2 | `MathSandboxTest` | `test_math_sandbox.exe` | SVD, gradient check, numerical stability | **PASSED** | 0.02s |
| 3 | `NNFundamentalsTest` | `test_nn_fundamentals.exe` | First-principles MLP forward & backward | **PASSED** | 0.06s |
| 4 | `OptimizationAndAblationsTest` | `test_optimization_and_ablations.exe` | Optimizers, ablations, regularizers | **PASSED** | 0.01s |
| 5 | `LearningRulesTest` | `test_learning_rules.exe` | Hebbian, competitive, energy models | **PASSED** | 0.02s |
| 6 | `VisionFoundationTest` | `test_vision_foundation.exe` | 2D convolution, pooling, patch analysis | **PASSED** | 0.01s |
| 7 | `SequenceLSTMTest` | `test_sequence_lstm.exe` | P23-SEQ-01 LSTM deterioration forecast | **PASSED** | 0.08s |
| 8 | `GenerativeVAETest` | `test_generative_vae.exe` | P23-VAE generative augmentation | **PASSED** | 0.25s |
| 9 | `BackendPipelineTest` | `test_backend_pipeline.exe` | Full C++ pipeline, ONNX models, severity | **PASSED** | 1.21s |
| 10 | `GeospatialTest` | `test_geospatial.exe` | NMEA/CSV parsing, Haversine, sync | **PASSED** | 0.01s |
| 11 | `TemporalTrackerTest` | `test_temporal_tracker.exe` | Multi-frame IoU/centroid deduplication | **PASSED** | 0.01s |

**Overall CTest Result**: **100% tests passed (11/11)** in 2.89s (Release) and 3.81s (Debug).

### 4.2 Geospatial Debug Abort — Root Cause & Resolution

During initial Debug CTest execution of `test_geospatial.exe`, the test triggered a CRT abort dialog and assertion failure:

- **Failing Assertion**: `assert(sample->is_valid);`
- **Source File & Line**: `tests/test_geospatial.cpp:36` (inside `test_nmea_gprmc_parsing()`)
- **Actual Value**: `sample->is_valid == false`
- **Expected Value**: `sample->is_valid == true`
- **Windows Exit Code**: `3` (`0xC0000409` / `STATUS_STACK_BUFFER_OVERRUN` / CRT `abort()`)
- **Root Cause Diagnosis**:
  In `include/roadguard/geospatial/gps_telemetry.hpp`, `GpsSample` defines:
  ```cpp
  struct GpsSample {
      ...
      bool is_valid{false};

      [[nodiscard]] bool has_valid_coordinates() const noexcept {
          return is_valid && (latitude >= -90.0 && latitude <= 90.0) &&
                 (longitude >= -180.0 && longitude <= 180.0) &&
                 !(latitude == 0.0 && longitude == 0.0);
      }
  };
  ```
  In `GpsParser::parse_nmea_sentence` (`src/geospatial/gps_telemetry.cpp`):
  ```cpp
  GpsSample sample;
  sample.latitude = lat;
  sample.longitude = lon;
  ...
  sample.is_valid = sample.has_valid_coordinates();
  ```
  `has_valid_coordinates()` circular-dependent on `is_valid` being true. Because `sample.is_valid` was default-initialized to `false`, `has_valid_coordinates()` evaluated `is_valid && ...` which immediately returned `false`. Thus `sample.is_valid` was assigned `false`.
  In Release mode (`-DNDEBUG`), standard `assert()` is compiled out, masking the flaw. In Debug mode (`_DEBUG`), `assert()` is active, evaluated `assert(false)`, invoked `_wassert()`, and called `abort()`.
- **Engineering Fix Applied**:
  In `include/roadguard/geospatial/gps_telemetry.hpp`, `has_valid_coordinates()` was decoupled from `is_valid`, evaluating strictly geographic coordinate validity:
  ```cpp
  [[nodiscard]] bool has_valid_coordinates() const noexcept {
      return (latitude >= -90.0 && latitude <= 90.0) &&
             (longitude >= -180.0 && longitude <= 180.0) &&
             !(latitude == 0.0 && longitude == 0.0); // Guard against Null Island
  }
  ```
  Boundary conditions were additionally added to `test_geospatial.cpp` covering:
  1. Timestamp before first GPS sample (boundary clamp within tolerance),
  2. Exact GPS timestamp,
  3. Midway interpolation ($\alpha = 0.5$),
  4. Timestamp after last GPS sample,
  5. Missing GPS telemetry (empty synchronizer returns `matched = false`, `sync_quality = "NONE"`),
  6. Out-of-tolerance timestamp rejection.
- **Direct Debug Test Result**: Clean exit code `0` (`D:\RG\build\debug\tests\Debug\test_geospatial.exe`).
- **Debug CTest Result**: **100% tests passed, 0 tests failed out of 11** in 3.81s.
- **Release CTest Result**: **100% tests passed, 0 tests failed out of 11** in 2.89s.

### 4.3 Python FastAPI Integration Tests (100% Passing)
Automated end-to-end tests in `tests/test_api_endpoints.py`:
- `GET /api/health`: Confirmed C++ backend active and all 3 models registered.
- `GET /api/statistics`: Confirmed database connection and KPI calculation.
- `GET /api/sessions` & `GET /api/events`: Confirmed relational querying.
- `POST /api/events/{id}/status`: Confirmed work-order status lifecycle update.
- `POST /api/analyze/image`: Verified still image execution through compiled binary, returning 3 detected defects with GoogLeNet classification, U-Net segmentation, severity score, and priority ranking.

### 4.4 End-to-End Video Demonstration
- Input video fixture: `data/demo/demo_road_sequence.mp4` (60 frames @ 10 FPS, 6.0s duration).
- Telemetry fixtures: `data/demo/demo_gps_telemetry.csv` and `demo_gps_telemetry.nmea`.
- Execution:
  - Processed at 2.0 FPS (12 sampled frames analyzed).
  - Multi-frame tracking deduplicated detections into 13 unique road damage events (`RG-EVENT-000001` through `RG-EVENT-000013`).
  - Output annotated video rendered: `outputs/phase10b/annotated_demo_road_sequence.mp4`.
  - Structured reports exported: `outputs/phase10b/SES-VID-..._report.json` and `work_orders.csv`.

---

## 5. Requirement Verification & Audit Status

| Requirement | Description | Status | Evidence & Notes |
|---|---|---|---|
| **#1** | Core Architecture & Mathematical Foundations | **COMPLETE** | SVD, gradient checks, tensor math, MSVC /W4 ISO C++20. |
| **#2** | Data Governance, Slicing & Geospatial Telemetry | **PARTIAL** | NMEA/CSV GPS parsing, Haversine distance, and frame synchronization verified; marked PARTIAL because field GPS telemetry uses simulated/demo coordinates (no fabricated municipal field data). |
| **#3** | First-Principles Neural Network & Optimizers | **COMPLETE** | MLP, backprop, Adam/SGD, numerical gradient verification. |
| **#4** | Optimization Ablations & Hyperparameter Studies | **COMPLETE** | Learning rate, batch size, regularization, ablations documented. |
| **#5** | Classical Learning Rules & Associative Memory | **COMPLETE** | Hebbian, Oja, Hopfield, competitive learning verified. |
| **#6** | Vision Foundations (Convolution & Feature Extraction) | **COMPLETE** | 2D convolution, Sobel, pooling, receptive fields verified. |
| **#7** | Defect Classification & Semantic Boundary Segmentation | **COMPLETE** | Active P23-CLS-02 GoogLeNet classifier and P23-SEG-01 U-Net segmenter (0.50 threshold) verified with exact parity. |
| **#8** | Dual-Specialist Ensemble & Confidence Routing | **COMPLETE** | Frozen RoadGuard-E08 ensemble (E01 + E07-R1) and dynamic router policy active. |
| **#9** | LSTM Deterioration Model & Generative Augmentation | **COMPLETE** | P23-SEQ-01 LSTM ($R^2=0.9845$), P23-VAE generative augmentation, and activation comparisons fully verified and documented. |
| **#10** | Municipal Severity, Maintenance Queue & Application UI | **COMPLETE** | Severity engine (0-100), maintenance urgency ranking, temporal tracking & deduplication, SQLite persistence, and light-theme dashboard fully integrated. |

---

## 6. How to Run the RoadGuard Application

### 6.1 Run C++ CLI Directly
```bash
# Analyze a still image
./build/release/Release/roadguard_app.exe analyze data/demo/demo_road_sample_01.jpg --output outputs/cli_test --conf 0.25
```

### 6.2 Process Video Stream with GPS Telemetry
```bash
# Process patrol video and synchronize GPS telemetry
python scripts/video_processor.py --video data/demo/demo_road_sequence.mp4 --gps data/demo/demo_gps_telemetry.csv --fps 2.0
```

### 6.3 Launch User-Facing Dashboard
```bash
# Start local API bridge and web dashboard
python app/dashboard/server.py
```
Open your browser to `http://127.0.0.1:8000` to access the full municipal dashboard.

---

## 7. Phase 10B.1 — Video Performance Optimization & Pothole-Recall Diagnostic

### 7.1 Diagnostic Analysis of User Video (`gemini_generated_video_424a94b3.mp4`)
User feedback on `gemini_generated_video_424a94b3.mp4` (480 frames, 20.0s, 24.0 FPS, 40 sampled frames at 2.0 FPS) identified two core challenges:
1. Video analysis latency was excessive (~105 seconds for 40 frames, ~2.6s/frame).
2. Potholes visible in the video were reported as missed on the dashboard, alongside an initial `POST /api/analyze/video HTTP 422 Unprocessable Entity` error.

#### Root Cause Analysis:
1. **HTTP 422 Unprocessable Entity**:
   - The dashboard demo fixture button submitted an empty `FormData()` without `video_file`, triggering a FastAPI validation abort.
   - Video upload forms omitting GPS telemetry triggered 422 when `gps_file` was declared as `File(...)` rather than optional multipart input.
2. **Processing Bottleneck (~105s)**:
   - Spawning 40 individual `roadguard_app.exe` subprocesses caused 160 disk re-reads and CPU session initializations of ONNX models (~22.4s pure overhead).
   - Evaluating GoogLeNet and U-Net individually per ROI across 125 candidate detections without temporal caching (~50s pure overhead).
3. **Pothole Recall Analysis (`scripts/diagnose_potholes.py`)**:
   - Frame-by-frame audit of all 40 frames revealed:
     - **35 frames (87.5%)**: D40 potholes were actively detected by E07-R1.
     - **0 frames (0.0%)**: Router suppression was 0; the frozen E08 Confidence Router correctly chose E07-R1 on every frame with pothole activity ($\Delta > 0.050$).
     - **3 frames (7.5%)**: Frames 84 (conf=0.24), 264 (conf=0.18), and 276 (conf=0.15) were detected by E07-R1 but filtered out by the default 0.25 operating threshold.
     - **2 frames (5.0%)**: Frames 72 and 288 were small distant potholes ($< 0.10$ scale entrance).
   - In addition, the temporal tracker was using `df = frame_idx - last_frame > 3` on raw frame numbers (where sampling step was 12 frames), causing tracks to age out immediately and flash as isolated detections.

### 7.2 Implemented Architectural Optimizations
1. **Persistent In-Memory Model Sessions (`RoadGuardModelManager`)**:
   - E01 detector (640x640), E07-R1 detector (960x960), P23-CLS-02 GoogLeNet (224x224), and P23-SEG-01 U-Net (384x544) are kept warm in memory with `ort.SessionOptions()`. Zero process spawns.
2. **Detection-First Pipeline & Temporal Feature Reuse**:
   - Detections are extracted and matched to active tracks before executing heavy secondary networks.
   - For existing active tracks, previous GoogLeNet classification and U-Net segmentation ratios are reused across consecutive video frames; secondary inference runs only on new tracks or significant keyframe updates.
   - Secondary inferences dropped from 124 down to 42 (82 inferences saved).
3. **Dynamic Batching**:
   - All ROIs requiring inference in a frame are batched into a single GoogLeNet batch $[N, 3, 224, 224]$ and U-Net batch $[N, 3, 384, 544]$. Parity tests confirmed exact numerical equivalence ($\Delta = 0.00\times 10^0$).
4. **Decoupled Temporal Tracker (`ProductionTemporalTracker`)**:
   - Track aging now evaluates time gap ($\Delta t \le 1.8$s) and consecutive missed analysis steps ($\le 3$), maintaining stable tracks across sampled video frames.
5. **Operating vs. Benchmark Separation**:
   - Renamed threshold slider to "Display / Operating Confidence Filter" with default `0.20`, a "Reset to default (0.25)" button, and explicit documentation that frozen benchmark evaluation remains immutable at 0.50 IoU / default thresholds.
6. **Live Progress Feedback & HTML5 Video Preview**:
   - Dashboard polls `/api/video/progress/{session_id}` in real-time, displaying percentage, processed frames, effective FPS, ETA, and unique event counts.
   - HTML5 video element enables direct browser playback of the annotated inspection stream.
7. **Optional GPS Telemetry**:
   - Video upload functions seamlessly without GPS telemetry; GPS is strictly optional.

### 7.3 Measured Performance Comparison

| Metric | Before Optimization (Phase 10B) | After Optimization (Phase 10B.1) | Improvement / Parity |
|---|---|---|---|
| Total Processing Time (40 frames) | ~105.0 s | **20.43 s** | **5.14x Speedup** |
| Effective Analysis FPS | ~0.38 FPS | **1.96 FPS** | **5.16x Throughput** |
| Model Session Initializations | 160 process creations | **1 warm session** | Zero disk/process churn |
| Secondary Inferences Executed | 124 individual evals | **42 batched evals** | 66.1% reduction via temporal reuse |
| U-Net & GoogLeNet Batch Parity | N/A | **Max Error: 0.00e+00** | Bit-for-bit exact parity |
| Video Upload Without GPS | Failed (422) | **200 OK** | Fully resolved |
| CTest Test Suites | 11/11 Passed | **11/11 Passed** | 100% Pass (Debug & Release) |
| Frozen Model Weights / Thresholds | Untouched | **Strictly Frozen** | Zero retraining / zero tampering |

### 7.4 Annotated Video Playback Diagnosis & H.264 Encoding Fix
1. **Root Cause Analysis of 0:00 Playback Bug**:
   - The annotated video writer in `scripts/video_processor.py` was previously using `fourcc = cv2.VideoWriter_fourcc(*'mp4v')`.
   - The `mp4v` codec outputs ISO MPEG-4 Part 2. Modern HTML5 browser rendering engines (Chromium / WebKit / Blink) do not support native hardware or software decoding for MPEG-4 Part 2 inside `<video>` elements. Consequently, the player remained stuck at `0:00`.
2. **Resolution via Cisco OpenH264 (avc1)**:
   - Configured `openh264-2.5.0-win64.dll` in the working environment and refactored video writing to use `fourcc = cv2.VideoWriter_fourcc(*'avc1')` (H.264/AVC1).
   - Programmatic verification pipeline (`verify_annotated_video`) verifies file existence, non-zero size, decodability via `cv2.VideoCapture`, frame count ($480$), FPS ($24.0$), and duration ($20.0$s).
3. **HTTP 206 Partial Content & Range Delivery**:
   - Automated testing confirmed that `StaticFiles` endpoint `/outputs/dashboard_videos/...` correctly handles `Range: bytes=0-1023` headers, returning HTTP `206 Partial Content` with `Accept-Ranges: bytes` and `Content-Type: video/mp4`.
4. **Dashboard Playback & Download Controls**:
   - Added metadata banner (Codec, Duration, FPS), direct browser playback with cache-busting timestamp `?t=${Date.now()}`, "Download Annotated Video" action, and "Open in New Tab" link.

### 7.5 Device Location Map Integration & Strict Privacy Boundary
1. **Browser Geolocation API**:
   - Integrated `navigator.geolocation.getCurrentPosition(...)` with `enableHighAccuracy: true`, `timeout: 10000`, `maximumAge: 60000`.
2. **Initial Map-Centering Priority Hierarchy**:
   - **Priority 1**: If legitimate GPS-tagged DamageEvents exist in the analysis -> map bounds fit to those events.
   - **Priority 2**: Otherwise, if device location permission is granted -> map centers on current device location.
   - **Priority 3**: Fallback map center (`[37.7749, -122.4194]`).
3. **Visually Distinct Device Marker**:
   - Blue pulsing circle marker with accuracy halo displaying `Your Current Location (Accuracy: ±X m)`. Strictly distinguished from red/orange/yellow road defect markers.
4. **Privacy & Data Boundary Verification**:
   - Merely opening the dashboard or querying device location **never** persists coordinates into `DamageEvent`, SQLite, work orders, or reports.
   - Added an explicit "Use Current Location" button in still-image analysis; coordinates populate only upon deliberate user click.
   - Video GPS telemetry substitution is strictly disabled: video defect events without uploaded telemetry remain `latitude: None`, `longitude: None`.


