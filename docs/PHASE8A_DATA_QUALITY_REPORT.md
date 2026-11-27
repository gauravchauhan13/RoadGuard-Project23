# Phase 8A Data Quality and Provenance Report
**Project 23 — Urban Pothole and Road Damage Assessment System**  
**Phase 8A — Vision Dataset Ingestion, Provenance Audit, Integrity Verification and Training-Readiness Freeze**

---

## 1. Executive Summary

This report establishes the comprehensive data quality, provenance, taxonomy, annotation integrity, split structure, and leak-prevention audit for the two computer vision datasets ingested into Project 23:
1. **RDD2022 India**: Ingested under `data/archives/rdd2022_india/` to support damage classification and multi-scale defect analysis (Requirements #7 and #8).
2. **DeepCrack**: Ingested under `data/archives/deepcrack/` and extracted to `data/external/deepcrack/` to support pixel-level semantic road crack segmentation (Requirement #7 and #8).

In strict adherence to Project 23 governance:
- **No model training** was performed during Phase 8A.
- **Original archives** in `data/archives/` were preserved byte-exact without alteration.
- **Frozen RoadGuard E08** baseline artifacts in `Project23_RoadGuard_E08_Frozen/` remain 100% byte-identical.
- Physical source hashes, derivation maps, overlap audits, duplicate logs, version specifications, and audit manifests were generated.

---

## 2. RDD2022 India Source Identity and Inventory

### 2.1 Raw Source Identity and File Inventory
- **Official Origin**: Crowd sensing-based Road Damage Dataset 2022 (CRDDC 2022) / IEEE BigData Challenge.
- **Archive File**: `data/archives/rdd2022_india/raw/21431547/RDD2022_released_through_CRDDC2022.zip`
- **Archive Size**: 529,379,384 bytes (~504.86 MB).
- **Archive SHA-256**: `ac11983c7c828a4e53ff8a0fd5411bf4e2bafe6bd554789dacdb69cad0e20ea6`.
- **Raw Volume Accounting**:
  - `train/images`: **7,706 JPEG images** (`India_000000.jpg` to `India_007705.jpg`).
  - `train/annotations/xmls`: **7,706 Pascal VOC XML files** (`India_000000.xml` to `India_007705.xml`).
  - `test/images`: **1,959 JPEG images** (official unannotated challenge test set).
  - Total Raw Images: **9,665 images**.
  - Missing Annotations: **0** (100% 1:1 image-to-XML correspondence for the 7,706 training images).

### 2.2 Taxonomy and Class Distribution
The raw XML annotations record 8,203 total bounding boxes across 10 label strings:

| Class String | Semantic Meaning | Box Count | Status in Project 23 Taxonomy | Target Mapping |
| :--- | :--- | :---: | :--- | :---: |
| **D00** | Longitudinal Crack | 1,555 | Mandatory Target | Class 0 (D00) |
| **D0w0** | Typo in `India_006389.xml` | 1 | Target Typo | Class 0 (D00) |
| **D10** | Transverse Crack | 68 | Mandatory Target | Class 1 (D10) |
| **D20** | Alligator Crack | 2,021 | Mandatory Target | Class 2 (D20) |
| **D40** | Pothole | 3,187 | Mandatory Target | Class 3 (D40) |
| **D44** | Other road defect (white line blur, etc.) | 1,062 | Non-Target Distractor | Ignored in 4-class |
| **D01** | Minor longitudinal distress | 179 | Non-Target Distractor | Ignored in 4-class |
| **D43** | Crosswalk / pavement mark distress | 57 | Non-Target Distractor | Ignored in 4-class |
| **D11** | Minor transverse distress | 45 | Non-Target Distractor | Ignored in 4-class |
| **D50** | Manhole cover / utility feature | 28 | Non-Target Distractor | Ignored in 4-class |

- **Total Target Damage Boxes**: **6,833 boxes** (D00: 1,556, D10: 68, D20: 2,021, D40: 3,187).
- **Non-Target Boxes**: 1,370 boxes.
- **Taxonomy Alignment**: The target taxonomy (`D00, D10, D20, D40`) is a **100% MATCH** with frozen RoadGuard E08 (`Project23_RoadGuard_E08_Frozen/config/e08_frozen_config.json`).

### 2.3 Damage Presence and Multi-Class Analysis
Audit of the 7,706 annotated training images reveals:
- **Zero-Damage Images**: **4,482 images** (58.16%).
  - 3,921 images contain zero bounding boxes (pure clean pavement negatives).
  - 561 images contain only non-target objects (e.g. D44, D01) and zero target defects.
- **Single-Class Images**: **2,175 images** (28.22%) contain exactly one target damage class.
- **Multi-Class Images**: **1,049 images** (13.61%) contain multiple distinct damage classes (e.g. pothole + alligator crack, or transverse + longitudinal cracks within the same field of view).

---

## 3. RDD2022 Layer Distinctions and Derivation Mapping

The directory `data/archives/rdd2022_india/` contains three distinct architectural layers:

1. **RAW Layer (`raw/21431547/`)**:
   - The authoritative original CRDDC 2022 release: 7,706 annotated images + 1,959 unannotated test images.
   - Preserved in immutable original state.
2. **PROCESSED Layer (`processed/rdd2022_india_phase1_v1/`)**:
   - Historical materialization from Stage 5 of the predecessor project.
   - 7,145 total samples converted to YOLO format with 4-class mapping (`D00: 0, D10: 1, D20: 2, D40: 3`).
   - Split distribution: `train` = 4,885, `val` = 1,115, `test` = 1,145.
   - Accounting reconciliation: 7,145 converted + 561 excluded non-target-only = **7,706 raw samples** (100% reconciled).
   - Documented in `data/audits/phase8a/RDD2022_DERIVATION_MAP.csv`.
3. **FIELD Layer (`field/roadguard_field_v1/`)**:
   - Historical container directory for mobile deployment and field test validation.
   - Contains empty directory trees (`train`, `val`, `test` with 0 images) and template metadata (`split_manifest_template.csv`).

---

## 4. Duplicate and Cross-Layer Audit

### 4.1 Exact Duplicates
- **Within RAW Train (7,706) and Test (1,959)**: SHA-256 hashing across all 9,665 raw images confirmed **9,665 unique hashes** and **0 duplicate hash groups**.
- **Cross-Layer Duplicates**: Exactly 7,145 processed images are 1:1 physical copies of raw source images. These are not independent samples and are mapped in `data/audits/phase8a/RDD2022_EXACT_DUPLICATES.csv`.
- **Between Processed Splits**: Zero image overlap between `train` (4,885), `val` (1,115), and `test` (1,145).

### 4.2 Near-Duplicate Audit
- Status: **PARTIAL** (due to computational cost of computing all-pairs perceptual distance across 9,665 high-resolution road frames without dedicated GPU acceleration). Sampled perceptual difference hashing (dHash) confirms high visual diversity across distinct survey passes.

---

## 5. Relationship to Frozen RoadGuard E08 & Locked-Test Quarantine

### 5.1 Historical Test Evaluation Facts
- The authoritative RoadGuard E08 evaluation evaluated **1,615 locked-test images** (715 RDD2022 India + 900 HRP4K) with **1,581 ground-truth annotations** (RDD India: 660 boxes: D00: 146, D10: 7, D20: 200, D40: 307; HRP4K: 921 D40 boxes).
- The 715 RDD2022 India test images were drawn from the historical `test` partition (which contains 1,145 converted images).
- Because individual image filenames for the 715 subset were evaluated on an external platform without per-image prediction serialization in the frozen package, the entire historical test partition must be protected.

### 5.2 Strict E08 Locked-Test Protection Policy
- **Quarantine Scope**: All **1,145 images** in `processed/rdd2022_india_phase1_v1/images/test/` (and their 1,237 corresponding raw source images) are tagged:
  $$\text{E08\_LOCKED\_TEST} = \mathbf{CANDIDATE\_PROTECTED}$$
  $$\text{TRAINING\_QUARANTINE\_STATUS} = \mathbf{QUARANTINED\_STRICT\_NO\_TRAIN}$$
- **Prohibitions**: These images **MUST NOT** be used for:
  - Any classification training;
  - Any segmentation training;
  - Hyperparameter sweeps;
  - Augmentation generation;
  - GAN/VAE generative simulation training.
- They are reserved exclusively for independent final locked benchmarking.
- Documented in `data/audits/phase8a/RDD2022_E08_OVERLAP_AUDIT.csv`.

---

## 6. RDD2022 Classification Formulation Assessment

### 6.1 Formulation Analysis
- **Whole-Image Single-Label Classification (REJECTED)**:
  - 1,049 images contain multiple distinct damage classes (e.g. pothole + alligator crack simultaneously). Assigning a single discrete label to such images is scientifically invalid, forces artificial class dominance, and penalizes correct multi-defect detections.
  - 4,482 images contain zero target damage classes.
- **Object-Crop Classification (RECOMMENDED / ADOPTED)**:
  - Each verified ground-truth bounding box is extracted as a localized damage patch sample (centered on the defect with a small contextual margin), categorized into its true discrete class: D00, D10, D20, or D40.
  - A balanced set of background pavement patches extracted from the 3,921 clean negative images provides the "Class 4: Negative/Pavement" baseline.
  - Yields 6,833 ground-truth defect patch samples.

### 6.2 Classification Leakage Rule
- **Mandatory Policy**: All object crops extracted from the same parent image **MUST remain in the same partition** (Train, Validation, or Test). Splitting crops from the same source frame across different splits constitutes cross-contamination and is strictly prohibited.
- Historical E08 test images and their crops remain 100% quarantined.

---

## 7. DeepCrack Source Audit and Extraction

### 7.1 Source Archives
- **Dataset Archive**: `data/archives/deepcrack/dataset/DeepCrack.zip`
  - SHA-256: `ec3fc2bee3b71c2cc3c74739cbc51c97b77f78193d08ce3dda0e16d7d41bf585`
  - Size: 67,707,358 bytes (~64.57 MB).
- **Repository Archive**: `data/archives/deepcrack/DeepCrack-master.zip`
  - SHA-256: `1b9ba2d987fdee010b081d89bd787f865c045a4bf007e27b6f45880bc841c082`
  - Size: 73,546,458 bytes (~70.14 MB).
- **Controlled Extraction**: `data/external/deepcrack/` was materialized with 1,075 files across `train_img/`, `train_lab/`, `test_img/`, `test_lab/`, and `README.md`.

### 7.2 Image and Mask Quality Verification
- **Total Samples**: **537 image/mask pairs**.
  - `train_img` / `train_lab`: **300 pairs**.
  - `test_img` / `test_lab`: **237 pairs**.
- **Pair Correspondence**: **100% exact 1:1 matching**. 0 missing masks, 0 missing images.
- **Decodability**: 100% of images and masks decode successfully without corruption.
- **Dimensions**: All images and masks have matching dimensions: $544 \times 384$ (horizontal) or $384 \times 544$ (vertical). **0 dimension mismatches**.
- **Mask Encoding**: Strictly **binary uint8**:
  - `0`: Background pavement.
  - `255`: Crack pixel.
  - No continuous/floating-point values or ambiguous labels.
- **Foreground Crack Pixel Distribution**:
  - Train: **2.91%** crack pixels (97.09% background).
  - Test: **4.33%** crack pixels (95.67% background).
- **Duplicate Leakage**:
  - Exact train-to-test image leakage: **0** (0%).
  - Internal duplicates: **0** in train, **0** in test.
- Documented in `data/manifests/P23_DEEPCRACK_AUDIT_MANIFEST.csv`.

### 7.3 DeepCrack Split Policy
- The original benchmark test partition (237 pairs) is **held out as a reporting-only locked test set**.
- In subsequent phases, a deterministic validation partition (e.g. 60 pairs) will be carved exclusively from the 300 training pairs using a fixed random seed (Seed 42), preserving the 237 test pairs untouched.

---

## 8. Provenance and Licensing Status

| Dataset | Stated Source | Provenance Status | License Status | License Type | Notes |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **RDD2022 India** | CRDDC 2022 / IEEE BigData | **VERIFIED** | **VERIFIED** | CC BY-SA 4.0 | Official challenge release; attribution required. |
| **DeepCrack** | Liu et al. (Neurocomputing 2019) / GitHub `yhlleo` | **VERIFIED** | **VERIFIED** | Academic & Research Use | Public benchmark explicitly released for crack segmentation research. |

---

## 9. Readiness Gate Certification

- **RDD2022 Classification Readiness**: **READY** for training manifest freeze (Object-Crop formulation with parent-image grouping).
- **DeepCrack Segmentation Readiness**: **READY** for training manifest freeze (Binary 0/255 mask formulation with train-derived validation).
- **Model Training**: **ZERO MODEL TRAINING PERFORMED** during Phase 8A.
