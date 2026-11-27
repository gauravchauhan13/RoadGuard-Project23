# Phase 8B Training Data Freeze and Kaggle Package Preparation Report
**Project 23 — Urban Pothole and Road Damage Assessment System**  
**Phase 8B — Vision Training Manifest Freeze, Derived Dataset Construction, and Kaggle Package Preparation**

---

## 1. Executive Summary

Phase 8B bridges the gap between raw vision dataset ingestion (Phase 8A) and empirical model training on GPU accelerators. In this phase:
1. Two derived vision datasets were constructed from verified source data:
   - **`P23_CLS_V1`**: 4-class object-crop classification dataset derived from RDD2022 India.
   - **`P23_SEG_V1`**: Pixel-level binary semantic crack segmentation dataset derived from DeepCrack.
2. Scientifically rigorous, deterministic, group-aware train, validation, and test splits were generated and cryptographically frozen.
3. Test partitions for both datasets were formally locked as **REPORTING ONLY** to eliminate test-driven optimization and data leakage.
4. Pre-training configurations and reproducible training scripts were created for:
   - **`P23-CLS-01`**: ResNet-18 baseline classifier.
   - **`P23-CLS-02`**: GoogLeNet comparator classifier.
   - **`P23-SEG-01`**: Lightweight U-Net segmentation baseline.
5. Standalone Kaggle GPU training packages and ZIP archives were assembled and verified with zero missing files and zero split leakage.
6. **Zero model training was performed** during Phase 8B.

---

## 2. RDD2022 Classification Formulation & Crop Extraction Policy

### 2.1 Formulation Selection: Object-Crop Classification
In Phase 8A, analysis of the 7,706 raw annotated training images revealed:
- 1,049 images contain multiple distinct damage classes simultaneously (e.g. both a pothole and an alligator crack in the same frame).
- 4,482 images contain zero target damage classes.
- Only 2,175 images contain a single damage class.

Assigning a single categorical label to an entire multi-defect road image is scientifically invalid. Therefore, **Object-Crop Classification** was formally adopted:
- Every verified ground-truth bounding box belonging to target classes `D00`, `D10`, `D20`, or `D40` is cropped as an independent classification instance.
- Ground truth comes strictly from authoritative Pascal VOC XML annotations; no model predictions or confidence thresholds are used.

### 2.2 Quality & Geometry Policy
- **Boundary Clamping**: Bounding boxes are clamped to image boundaries $[0, W-1]$ and $[0, H-1]$.
- **Degenerate Box Rejection**: Crops with width $< 4\text{ px}$ or height $< 4\text{ px}$ are rejected (0 boxes were rejected; all 5,824 eligible boxes passed).
- **Deterministic Padding**: 0% context padding (exact bounding-box crop with boundary clamping) was selected as the frozen policy to preserve defect aspect ratios and avoid arbitrariness.
- **Output Encoding**: JPEG (quality 95) with deterministic naming `{source_image_id}_obj{object_index:02d}_{class_name}.jpg`.

---

## 3. RDD2022 Group-Aware Splitting & E08 Quarantine

### 3.1 Historical E08 Locked-Test Protection
To prevent benchmark contamination, all 1,145 test images in the historical processed representation (and their 1,237 raw counterpart samples) are tagged:
$$\text{QUARANTINED\_STRICT\_NO\_TRAIN}$$
This encompasses the 715 RDD2022 India images evaluated in the historical RoadGuard E08 locked test. None of these images enter new training or validation sets.

### 3.2 Deterministic Group-Aware Stratification
From the 6,469 eligible unquarantined source images, 2,717 contain target damage.
- **Group Key**: `source_image_id`. All crops originating from the same parent image belong **exclusively to the same split**.
- **Split Ratio**: ~75% Train, ~12.5% Validation, ~12.5% Test.
- **D10 Rare-Class Handling**: 50 parent images contain the rare transverse crack class D10 (57 boxes total). These images were allocated deterministically (Seed 42): 38 images to Train (43 crops), 6 images to Validation (7 crops), and 6 images to Test (7 crops).
- **Accounting Breakdown**:

| Split Partition | Source Images | Total Crops | Class D00 | Class D10 | Class D20 | Class D40 | Split % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TRAIN** | 2,038 | **4,327** | 970 | 43 | 1,301 | 2,013 | 74.30% |
| **VALIDATION** | 339 | **722** | 168 | 7 | 205 | 342 | 12.40% |
| **TEST (LOCKED)** | 340 | **775** | 186 | 7 | 214 | 368 | 13.31% |
| **Total** | **2,717** | **5,824** | **1,324** | **57** | **1,720** | **2,723** | **100.0%** |

- **Group Leakage Audit**: Train-Val = **0**, Train-Test = **0**, Val-Test = **0**.

---

## 4. DeepCrack Segmentation Split & Derived Materialization

### 4.1 Split Policy & Test Protection
- DeepCrack contains 537 image/mask pairs ($544 \times 384$ or $384 \times 544$ resolution).
- **Original Test (237 pairs)**: Preserved untouched as **LOCKED TEST (REPORTING ONLY)**.
- **Original Train (300 pairs)**: Deterministically partitioned (Seed 42) into:
  - **Derived Train**: **240 pairs** (80.0%, average foreground crack ratio: 2.93%).
  - **Derived Validation**: **60 pairs** (20.0%, average foreground crack ratio: 2.86%).
- **Mask Encoding**: Strictly binary uint8 (0 = background pavement, 255 = crack).
- **Leakage Audit**:
  - Sample ID Leakage: Train-Val = **0**, Train-Test = **0**, Val-Test = **0**.
  - Content Hash Leakage: Train-Val = **0**, Train-Test = **0**, Val-Test = **0**.

---

## 5. Pre-Training Experiment Configurations

Three formal experiment configurations were generated under `experiments/phase8b/`:

### 5.1 `P23-CLS-01` (Primary Classification Baseline)
- **Architecture**: ResNet-18 (`torchvision.models.resnet18`, ImageNet-1k pre-trained).
- **Input Resolution**: $224 \times 224$ pixels.
- **Optimizer**: AdamW ($\text{lr} = 3 \times 10^{-4}$, weight decay $= 0.01$, Cosine Annealing scheduler).
- **Loss**: CrossEntropyLoss with inverse-frequency class weighting to manage D10/D40 imbalance.
- **Model Selection**: Early stopping on **Validation Macro F1** (Patience: 5 epochs, Max epochs: 25).
- **Locked Test**: Evaluated once at the end using the best validation checkpoint; reporting-only.

### 5.2 `P23-CLS-02` (GoogLeNet Comparator)
- **Architecture**: GoogLeNet (`torchvision.models.googlenet`, ImageNet-1k pre-trained).
- **Identical Setup**: Same frozen splits, manifest, input resolution, optimizer, loss, and metrics as `P23-CLS-01` to guarantee rigorous scientific comparability.

### 5.3 `P23-SEG-01` (Lightweight U-Net Segmentation Baseline)
- **Architecture**: Standard U-Net with DoubleConv blocks and skip connections.
- **Input Resolution**: $384 \times 544$ pixels.
- **Optimizer**: AdamW ($\text{lr} = 2 \times 10^{-4}$, weight decay $= 10^{-4}$).
- **Loss**: Hybrid BCE + Dice Loss ($0.5 \times \text{BCE} + 0.5 \times \text{Dice}$) to counter the extreme ~3% foreground crack pixel sparsity.
- **Model Selection**: Early stopping on **Validation mIoU / IoU** (Patience: 6 epochs, Max epochs: 30).
- **Locked Test**: Evaluated once at the end; reporting-only.

---

## 6. Kaggle GPU Package Assembly and Verification

Two self-contained packages were prepared under `kaggle_packages/`:

### 6.1 Classification Package (`P23_CLS_V1`)
- **Directory**: `kaggle_packages/P23_CLS_V1/`
- **ZIP Archive**: `kaggle_packages/P23_CLS_V1_KAGGLE.zip` (42.30 MB)
- **Archive SHA-256**: `b38307931c88da20ac855d71e5dc51c45f120f1ca4b9b77e6f8b6112c25425ca`
- **Contents**: 5,824 crops organized by `data/{split}/{class_name}/`, `P23_CLS_V1_FROZEN_MANIFEST.csv`, `P23_CLS_V1_SPLIT_SUMMARY.json`, `class_map.json`, configs, and README.
- **Verification**: 0 missing files, 0 group leakage.

### 6.2 Segmentation Package (`P23_SEG_V1`)
- **Directory**: `kaggle_packages/P23_SEG_V1/`
- **ZIP Archive**: `kaggle_packages/P23_SEG_V1_KAGGLE.zip` (64.66 MB)
- **Archive SHA-256**: `0900f581f82984045f8897ff5b6b4ece27366f3c819a9f7d7aa38de147e67bb8`
- **Contents**: 537 image/mask pairs organized by `data/{split}/images/` and `masks/`, `P23_SEG_V1_FROZEN_MANIFEST.csv`, `P23_SEG_V1_SPLIT_SUMMARY.json`, config, and README.
- **Verification**: 0 missing files, 0 content leakage.

---

## 7. Master Cryptographic Freeze Hashes

Persisted in `data/manifests/P23_VISION_FREEZE_HASHES.json`:

| File Name | Relative Path | SHA-256 Hash | Purpose |
| :--- | :--- | :--- | :--- |
| `P23_CLS_V1_FROZEN_MANIFEST.csv` | `data/manifests/` | `6c4ccb292597241f99dccbf442617b1fe2d6e66501e9ab594ea87b2baae95ec9` | Frozen classification crop manifest |
| `P23_CLS_V1_SPLIT_SUMMARY.json` | `data/manifests/` | `f287612f00a68d06bcf12c8b7f872f2a74c49f872c608fbe7d51934ba85c35b6` | Classification split accounting summary |
| `P23_SEG_V1_FROZEN_MANIFEST.csv` | `data/manifests/` | `f02ab86f23603299784cb71e5590cb8278bbf9f64549eef80b53d6d6f576958f` | Frozen segmentation pair manifest |
| `P23_SEG_V1_SPLIT_SUMMARY.json` | `data/manifests/` | `4322479e0bf8b659c402127db83dd60a63aa3bb519fbb8ec160cf1c0245a90ad` | Segmentation split accounting summary |
| `P23_VISION_TEST_LOCK.json` | `data/manifests/` | `1527237fbd745f59611a4b40867aa5cd767d0ee0c2360405f2d0337fc7d01d44` | Formal test lock & quarantine specification |
| `P23-CLS-01_CONFIG.json` | `experiments/phase8b/` | `4a331aa5ecf1f33fef9b8ad309d43666b69faeb40da681816e87900b171f251c` | ResNet-18 pre-training configuration |
| `P23-CLS-02_CONFIG.json` | `experiments/phase8b/` | `ad42f2e5ae6c1f1fc837cfcb0fdb67d9dc297e6417772186835be26e10398f62` | GoogLeNet comparator configuration |
| `P23-SEG-01_CONFIG.json` | `experiments/phase8b/` | `82f4d6d025114138e6e8e89f899e9b2511b7a2453664d4ec62b083bda4959db1` | U-Net segmentation configuration |
| `P23_CLS_V1_KAGGLE.zip` | `kaggle_packages/` | `b38307931c88da20ac855d71e5dc51c45f120f1ca4b9b77e6f8b6112c25425ca` | Self-contained classification training package |
| `P23_SEG_V1_KAGGLE.zip` | `kaggle_packages/` | `0900f581f82984045f8897ff5b6b4ece27366f3c819a9f7d7aa38de147e67bb8` | Self-contained segmentation training package |

---

## 8. Kaggle Checkpoint Persistence Policy

As established in training scripts `kaggle/P23_CLS_TRAIN.py` and `kaggle/P23_SEG_TRAIN.py`:
- All training runs execute with strict assertion checking on the manifest SHA-256 hash before commencing optimization.
- Because ephemeral `/kaggle/working` directories are cleared at kernel shutdown, the training scripts generate a consolidated `*_RESULTS.json` bundle containing:
  - Best model checkpoint state dict (`*_best.pt`) and SHA-256.
  - Final checkpoint state dict (`*_last.pt`) and SHA-256.
  - Training and validation metrics history per epoch.
  - Locked test reporting metrics.
  - Full environment metadata (GPU name, PyTorch version, CUDA version).
- Per project rules, this bundle must be exported to a persistent private Kaggle dataset upon run completion.
