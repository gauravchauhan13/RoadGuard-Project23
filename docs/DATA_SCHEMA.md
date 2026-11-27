# Project 23 Data Schema Specification
## Multitask Labels, Media Manifests, and Telemetry Contracts

---

### 1. Document Overview
This document specifies the canonical technical contracts, data schemas, field types, validation rules, coordinate representations, and label definitions for **Project 23 (Urban Pothole and Road Damage Assessment System)**. All media assets and downstream model annotations must adhere to these schemas to ensure cross-module compatibility between the Python training pipeline and the high-performance C++20 inference engine.

> [!NOTE]
> All examples presented in this document are **EXPLICITLY SYNTHETIC EXAMPLES** designed for schema validation. They do not represent real raw media in the local repository.

---

### 2. Master Data Manifest Schema
The master data manifest records every ingested media asset (still image or extracted video frame) and maps it to its provenance, splits, annotations, and quality status.

| Field | Type | Required? | Description | Validation Rule | Synthetic Example |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `record_id` | String | **Yes** | Globally unique identifier for this asset. | Non-empty; UUID or deterministic namespace string. | `"SYNTH-00129"` |
| `source_dataset` | String | **Yes** | Upstream originating dataset name. | Matches registered dataset inventory ID. | `"SYNTH_RDD_MUNI"` |
| `source_asset_id` | String | **Yes** | Original asset filename in upstream source. | Non-empty string. | `"frame_04921.jpg"` |
| `asset_type` | Enum | **Yes** | Media classification discriminator. | Must be `"IMAGE"` or `"VIDEO_FRAME"`. | `"VIDEO_FRAME"` |
| `file_path` | String | **Yes** | Relative path to local media storage. | File exists when downloaded; POSIX forward slashes. | `"data/raw/synth/frame_04921.jpg"` |
| `video_id` | String | Cond. | Upstream parent video ID. | **Required** if `asset_type == "VIDEO_FRAME"`, else `null`. | `"VID_2026_ROUTE9"` |
| `frame_index` | Integer | Cond. | Zero-based index within parent video. | $\ge 0$ if `asset_type == "VIDEO_FRAME"`, else `null`. | `4920` |
| `timestamp_sec` | Float | Cond. | Playback offset in seconds from video start. | $\ge 0.0$ if `asset_type == "VIDEO_FRAME"`, else `null`. | `164.000` |
| `capture_timestamp` | String | Optional | ISO 8601 UTC timestamp of camera capture. | ISO 8601 format (`YYYY-MM-DDTHH:MM:SSZ`) or `null`. | `"2026-06-12T14:22:10Z"` |
| `gps_latitude` | Float | Optional | WGS84 latitude coordinate in decimal degrees. | Range: $[-90.0, 90.0]$ or `null`. | `28.613939` |
| `gps_longitude` | Float | Optional | WGS84 longitude coordinate in decimal degrees. | Range: $[-180.0, 180.0]$ or `null`. | `77.209021` |
| `gps_accuracy_m` | Float | Optional | Estimated horizontal radius error in meters. | $\ge 0.0$ or `null`. Values $> 15.0$ flagged. | `2.8` |
| `location_source` | Enum | Optional | Positional acquisition mechanism. | `"EXIF"`, `"NMEA"`, `"TELEMETRY"`, `"MANUAL"`, `"NONE"`. | `"NMEA"` |
| `width` | Integer | **Yes** | Image width in pixels. | Integer $\ge 640$. | `1920` |
| `height` | Integer | **Yes** | Image height in pixels. | Integer $\ge 480$. | `1080` |
| `file_format` | Enum | **Yes** | Image container format. | `"JPEG"`, `"PNG"`, `"WEBP"`, `"TIFF"`. | `"JPEG"` |
| `file_hash_sha256` | String | **Yes** | Cryptographic SHA256 byte digest. | Exactly 64 lower-case hexadecimal characters. | `"e3b0c44298fc1c14...855"` |
| `perceptual_hash` | String | Optional | 64-bit perceptual hash (dHash/pHash). | 16 lower-case hexadecimal characters or `null`. | `"a1b2c3d4e5f60718"` |
| `duplicate_group_id`| String | Optional | Duplicate cluster identifier. | Non-empty string if duplicate/near-duplicate, else `null`.| `"DUP_0042"` |
| `leakage_group_id` | String | **Yes** | Leakage isolation grouping key. | Non-empty string (e.g. `video_id` or `road_segment_id`). | `"ROUTE9_KM12_14"` |
| `split` | Enum | **Yes** | Assigned evaluation partition. | Must be `"TRAIN"`, `"VAL"`, `"TEST"`, or `"UNASSIGNED"`. | `"TRAIN"` |
| `annotation_status`| Enum | **Yes** | Label verification state. | `"UNLABELED"`, `"LABELED"`, `"VERIFIED"`, `"REJECTED"`. | `"VERIFIED"` |
| `classification_label`| String | Optional | Binary scene classification. | `"DAMAGED"`, `"UNDAMAGED"`, or `null`. | `"DAMAGED"` |
| `detection_annotation_path`| String | Optional | Relative path to bounding box label file. | Valid relative path or `null` for negative/unlabeled. | `"labels/det/synth_04921.txt"` |
| `segmentation_annotation_path`| String | Optional | Relative path to pixel mask image. | Valid relative path or `null` if unannotated. | `"labels/seg/synth_04921.png"` |
| `damage_classes` | String | **Yes** | Comma-separated list of confirmed damage classes. | Subset of `["D00", "D10", "D20", "D40"]`. Empty if undamaged. | `"D00,D40"` |
| `license_id` | String | **Yes** | Foreign key into provenance registry. | Matches `provenance_id` in `provenance.csv`. | `"PROV-SYNTH-MUNI"` |
| `provenance_id` | String | **Yes** | Foreign key into provenance registry. | Matches `provenance_id` in `provenance.csv`. | `"PROV-SYNTH-MUNI"` |
| `quality_status` | Enum | **Yes** | Image integrity check outcome. | `"PASSED"`, `"FLAGGED"`, `"FAILED"`, `"PENDING"`. | `"PASSED"` |
| `notes` | String | Optional | Operational commentary. | Free text or `null`. | `"Synthetic test record"` |

---

### 3. Classification Label Contract
Supports binary and multi-label pavement condition classification:
- **Binary Classification Target**:
  - `0` (`UNDAMAGED`): Negative pavement image containing no actionable distress instances.
  - `1` (`DAMAGED`): Positive pavement image containing $\ge 1$ verified distress instances.
- **Multilabel Class Vector**:
  $$\mathbf{y}_{\text{multi}} = [y_{D00}, y_{D10}, y_{D20}, y_{D40}] \in \{0, 1\}^4$$
- **Missing-Value Handling**: If annotation is pending, the vector is omitted or marked as `null`. Unannotated frames are rejected by the training data loader.

---

### 4. 2D Object Detection Label Contract

#### 4.1 Canonical YOLO Format
Each detection label is stored as a plain text file (`.txt`) with the same base name as the image:
$$\langle \text{class\_id} \rangle \quad \langle x_{\text{center}} \rangle \quad \langle y_{\text{center}} \rangle \quad \langle \text{width} \rangle \quad \langle \text{height} \rangle$$

| Component | Type | Valid Range | Definition |
| :--- | :--- | :--- | :--- |
| `class_id` | Integer | $\{0, 1, 2, 3\}$ | $0=\text{D00}, 1=\text{D10}, 2=\text{D20}, 3=\text{D40}$. |
| $x_{\text{center}}$ | Float | $(0.0, 1.0)$ | Bounding box horizontal center normalized by image width $W$. |
| $y_{\text{center}}$ | Float | $(0.0, 1.0)$ | Bounding box vertical center normalized by image height $H$. |
| $\text{width}$ | Float | $(0.0, 1.0]$ | Bounding box width normalized by image width $W$. |
| $\text{height}$ | Float | $(0.0, 1.0]$ | Bounding box height normalized by image height $H$. |

*Validation Rule*:
- $x_{\text{center}} \pm \frac{\text{width}}{2} \in [0.0, 1.0]$ and $y_{\text{center}} \pm \frac{\text{height}}{2} \in [0.0, 1.0]$.
- Negative images (undamaged roadway) **MUST** have an empty `.txt` file (0 bytes).

#### 4.2 Pascal VOC XML Conversion Rules
When converting legacy Pascal VOC XML annotations (used in RDD benchmarks) to canonical YOLO format:
$$\begin{aligned}
x_{\text{center}} &= \frac{x_{\min} + x_{\max}}{2 \cdot W}, \quad y_{\text{center}} = \frac{y_{\min} + y_{\max}}{2 \cdot H} \\
\text{width} &= \frac{x_{\max} - x_{\min}}{W}, \quad \text{height} = \frac{y_{\max} - y_{\min}}{H}
\end{aligned}$$
*Clipping Constraint*: Any coordinate with $x_{\min} < 0$ or $x_{\max} > W$ is clipped to image boundaries $[0, W]$, $[0, H]$. If clipped area is $< 16\text{ px}^2$, the box is discarded as invalid noise.

---

### 5. Semantic Segmentation Mask Contract
Semantic segmentation provides dense pixel-level delineation of distress boundaries:
- **Format**: Single-channel 8-bit unsigned integer grayscale PNG (`CV_8UC1`).
- **Dimensions**: Must strictly match the paired image spatial dimensions ($H \times W$).
- **Pixel Class ID Mapping**:
  - `0`: Background (undamaged pavement, curb, shoulder, sky, vehicles).
  - `1`: Longitudinal Cracking (`D00`).
  - `2`: Transverse Cracking (`D10`).
  - `3`: Alligator Cracking (`D20`).
  - `4`: Pothole Cavity (`D40`).
  - `255`: Ignore / Void (occlusions, overexposed glare, lane markings, image borders).
- **Overlap Resolution Policy**: Where cracking defects intersect or overlap with potholes, pothole cavities (`4`) take precedence over cracking (`1`, `2`, `3`).
- **Validation Rule**: Every pixel value must belong to $\{0, 1, 2, 3, 4, 255\}$. Any other value fails mask validation.

---

### 6. Geospatial Telemetry Contract
Geospatial metadata enables GIS roadway defect mapping and geotag error validation:
- **Coordinate Reference System (CRS)**: WGS84 (EPSG:4326).
- **Latitude / Longitude**: Expressed in decimal degrees to 6 decimal places ($\approx 0.11\text{m}$ resolution).
- **Camera-to-GPS Synchronization**:
  - Maximum allowable shutter-to-GPS offset: $|\Delta t| \le 250\text{ ms}$.
  - At an inspection vehicle speed of $50\text{ km/h}$ ($13.9\text{ m/s}$), a $250\text{ ms}$ delay introduces a maximum positional shift of $\approx 3.47\text{ meters}$, well within municipal lane localization limits.
- **Missing Telemetry Policy**: Assets without GPS receive `gps_latitude = null` and `location_source = "NONE"`. They remain valid for pure vision training, but are flagged as ineligible for geospatial GIS evaluation.

---

### 7. Temporal Road Deterioration Schema (LSTM Sequences)
To support sequence learning for pavement decay forecasting (`problem.txt` Requirement #9):
- **Segment Record ID**: `segment_id` (Unique municipal road block identifier).
- **Inspection Time Series**: Ordered sequence of observation tuples:
  $$\mathcal{T} = \{(t_0, \mathbf{s}_0), (t_1, \mathbf{s}_1), \dots, (t_K, \mathbf{s}_K)\}$$
  where $t_k$ is the inspection epoch (UTC date) and $\mathbf{s}_k$ is the distress state vector:
  $$\mathbf{s}_k = [C_{\text{cracking\_density}}, C_{\text{pothole\_count}}, C_{\text{severity\_index}}, \text{traffic\_load}, \text{weather\_precip}]$$
- **Temporal Integrity Rule**: Inspection epochs must be strictly monotonically increasing: $t_0 < t_1 < \dots < t_K$.

---

### 8. Maintenance Urgency and Severity Placeholder Schema
Severity and urgency ranking are downstream outputs derived from detection and segmentation geometry:
- **Severity Rating**: Ordinal scale $1$ (Minor superficial) to $5$ (Critical structural failure).
- **Urgency Classification**:
  - `LOW`: Monitoring only; schedule during annual maintenance.
  - `MEDIUM`: Repair within 90 days.
  - `HIGH`: Repair within 14 days.
  - `EMERGENCY`: Immediate hazard to vehicular safety; dispatch within 24 hours.
- *Schema Placeholder*: Stored as downstream output structures in `roadguard::severity` without inflating raw data ingestion schemas prematurely.
