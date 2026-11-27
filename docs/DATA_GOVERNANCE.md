# Project 23 Data Governance Framework
## Municipal Infrastructure Road Damage Assessment

---

### 1. Purpose and Scope
This document formalizes the data governance policy, regulatory lifecycle, legal compliance protocols, quality assurance standards, and responsible engineering practices for **Project 23 (Urban Pothole and Road Damage Assessment System)**. It establishes auditable operational controls covering every stage of dataset acquisition, curation, transformation, and utilization in accordance with `problem.txt` Requirement #2 and `docs/SRS.md` DR-001 through DR-007.

---

### 2. End-to-End Data Lifecycle
The Project 23 data lifecycle consists of seven sequential, auditable phases:
```
  [1. Proposal & Legal Review]
              │
              ▼
  [2. Acquisition & Ingestion]
              │
              ▼
  [3. Decode & Quality Validation] ──(Failed)──► [Quarantine / Rejection]
              │
              ▼
  [4. Deduplication & Grouping]
              │
              ▼
  [5. Task Annotation & Curation]
              │
              ▼
  [6. Leakage-Safe Partitioning] ──► [Locked Test Partition]
              │
              ▼
  [7. Version Release & Manifest Freeze]
```

#### 2.1 Stage 1: Proposal and Legal Review
Prior to downloading or transferring any external media (public benchmarks, municipal camera feeds, citizen reports):
1. A **Data Acquisition Proposal** must be submitted detailing: source origin, hosting organization, legal license terms, redistribution permissions, PII presence risk, and alignment with municipal requirements.
2. The proposal must receive formal sign-off confirming that licensing terms are compatible with academic research and municipal operational deployment.

#### 2.2 Stage 2: Acquisition and Secure Ingestion
1. Media assets are downloaded via documented, deterministic scripts.
2. Raw files are placed in isolated storage paths (e.g. `data/raw/<dataset_name>/`) that are excluded from Git version control.
3. Raw archives are verified against upstream SHA256 checksums upon completion of transfer.

#### 2.3 Stage 3: Image Decode and Integrity Validation
1. Every ingested asset is parsed with OpenCV / image decode libraries to verify:
   - File header integrity and format conformity (JPEG, PNG, WEBP).
   - Valid non-zero spatial dimensions ($W \ge 640$, $H \ge 480$).
   - Standard 3-channel BGR/RGB color representation.
   - Non-corrupted bitstreams (no truncation or decoding panic).
2. Assets failing validation are logged and moved to a quarantined storage partition.

#### 2.4 Stage 4: Deduplication and Grouping
1. Cryptographic SHA256 hashes are computed on all raw image files to identify exact bit-for-bit duplicates.
2. Perceptual hashing (64-bit `dHash`/`pHash`) is executed across sequential frames to group near-duplicate captures.
3. Each asset is assigned a `leakage_group_id` based on video ID, continuous roadway segment, or geographic proximity.

#### 2.5 Stage 5: Multitask Annotation and Quality Control
1. Annotations (bounding boxes, polygons, semantic masks, severity scores) are created or imported following canonical contracts defined in `docs/DATA_SCHEMA.md`.
2. Negative images (undamaged roadway frames) are explicitly retained and verified as containing zero distress annotations.
3. A minimum of 10% of annotated records undergo secondary cross-annotator validation to measure inter-annotator agreement (Cohen's Kappa / box IoU overlap).

#### 2.6 Stage 6: Leakage-Safe Partitioning
1. Dataset records are partitioned into Train, Validation, and Test sets strictly by `leakage_group_id`.
2. Designated Test partitions are cryptographically sealed and locked.

#### 2.7 Stage 7: Version Release and Freeze
1. Master manifest CSV and dataset version JSON descriptors are generated and committed.
2. Partition checksums are permanently registered in the project repository.

---

### 3. Legal Licensing and Provenance Governance

#### 3.1 Provenance Registry Requirements (`docs/SRS.md` DR-001)
Every dataset ingested into Project 23 must maintain an entry in `data/templates/provenance.csv` adhering to `data/schemas/provenance.schema.json`. At minimum, each provenance record documents:
- `provenance_id`: Unique identifier (e.g. `PROV-RDD2022-IN`).
- `source_name` and `source_url`: Verifiable upstream authority and repository URL.
- `acquisition_method`: Benchmark import, municipal transfer, or direct survey.
- `license_name` and `license_status`: Exact governing license and verification state (`LICENSE_VERIFIED`, `LICENSE_PARTIAL`, `LICENSE_UNKNOWN`).
- `allowed_usage`: Permitted operational envelope (`RESEARCH_ONLY`, `COMMERCIAL_AND_RESEARCH`, `MUNICIPAL_OPERATIONAL_ONLY`).
- `annotation_origin`: Upstream author labels vs. municipal expert annotations.

#### 3.2 Licensing Verification Policy (`docs/SRS.md` DR-002)
- Datasets with **`LICENSE_UNKNOWN`** cannot be integrated into production runtime deliverables until full license documentation is verified and recorded.
- In Phase 3, historical E08 datasets (RDD2022 and HRP4K) are audited from workspace evidence as **`LICENSE_UNKNOWN — VERIFICATION REQUIRED`** because formal license agreement texts were not packaged with the frozen weights.

---

### 4. Deduplication and Redundancy Control (`docs/SRS.md` DR-003)
Video cameras mounted on municipal inspection vehicles capture at 30 or 60 frames per second, resulting in massive frame-to-frame redundancy when vehicles are stopped at intersections or moving in heavy traffic.
1. **Level 1 (Exact Deduplication)**:
   - Any image possessing an identical SHA256 hash to a previously registered asset is flagged.
   - Exact duplicates are never placed into separate partitions; redundant copies are removed from the active training manifest.
2. **Level 2 (Near-Duplicate Detection)**:
   - Perceptual hash Hamming distance $\le 4$ indicates near-duplicate scenes.
   - All near-duplicates from the same capture event are grouped under a common `duplicate_group_id` and assigned to the identical partition.

---

### 5. Leakage Prevention and Test Partition Protection (`docs/SRS.md` DR-005, DR-006)

#### 5.1 Leakage Vectors and Mitigation Controls
| Leakage Vector | Description | Prevention Control |
| :--- | :--- | :--- |
| **Exact Duplicate Leakage** | Same identical image present in Train and Test. | SHA256 hash collision screening. |
| **Video Frame Temporal Leakage** | Frame $N$ in Train, Frame $N+1$ in Test. | Mandatory video-level partitioning (`video_id` as `leakage_group_id`). |
| **Road Segment Spatial Leakage** | Camera passes same pothole from opposite direction. | Geospatial clustering ($\ge 500\text{m}$ buffer) or street segment ID grouping. |
| **Synthetic Lineage Leakage** | GAN-generated variant in Train, real parent in Test. | Lineage tracking tying synthetic assets to parent real `leakage_group_id`. |
| **Temporal Horizon Leakage** | Future inspection records used to train past LSTM state. | Strict chronological cutoff: Train $t \le T_{split}$, Test $t > T_{split}$. |

#### 5.2 Immutable Test Set Lock
1. The **E08 Frozen Test Set** (1,615 images: 715 RDD2022 India + 900 HRP4K) is permanently sealed. No tuning, threshold selection, or specialist retraining may ever touch these images.
2. All future Project 23 Test sets must be declared and locked before model development begins.
3. Any test set evaluation run must be logged with an automated audit trail recording: model checkpoint hash, test manifest hash, evaluation timestamp, and unaltered metric output.

---

### 6. Synthetic Data Lineage and Governance
To support GAN/VAE data augmentation (`problem.txt` Requirement #9):
1. **Parentage Tracking**: Every synthetic image must record the `record_id` and `file_hash` of the seed real images used to condition the generator.
2. **Partition Containment**: A synthetic sample generated from a training image MUST inherit the `leakage_group_id` of the parent image and MUST NEVER be placed into Validation or Test sets.
3. **Purity of Benchmarks**: Official benchmark evaluations must report metrics separately on purely real test data. Synthetic images are strictly prohibited from test partitions.

---

### 7. Responsible Use, Privacy, and Ethical AI
1. **PII Anonymization**: All roadway inspection footage must be screened for human faces and vehicle registration plates. If detected, reversible or irreversible Gaussian blurring must be applied before inclusion in public manifests.
2. **Municipal Bias Mitigation**: Public works resources must be deployed equitably. Models must not systematically under-detect damage on unpaved or aged asphalt types prevalent in low-density municipal zones.
3. **Safety and Advisory Scope**: The system provides automated decision-support tooling for municipal public works engineering teams. It does not replace certified structural engineering inspections for critical bridge decks, tunnels, or highway structures.
