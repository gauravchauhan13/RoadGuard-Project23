# Project 23 Dataset Split Policy
## Leakage-Safe Partitioning and Immutable Evaluation Protocol

---

### 1. Executive Summary
This policy defines the mathematical and operational rules governing the partitioning of media assets into **Training**, **Validation**, and **Test** sets for **Project 23 (Urban Pothole and Road Damage Assessment System)**. It enforces strict compliance with `docs/SRS.md` DR-005 (Leakage-Safe Partitioning) and DR-006 (Immutable Test Partition Policy), ensuring that evaluation metrics reflect true generalization performance on unseen municipal roadways.

---

### 2. Separation of Historical E08 Splits from Future Project 23 Splits

```
  ┌────────────────────────────────────────────────────────────────────────┐
  │                 HISTORICAL FROZEN E08 FOUNDATION                       │
  │  • Evaluation: 1,615 locked test images (715 RDD2022 + 900 HRP4K)      │
  │  • Status: EXPERIMENT CLOSED (No retraining, no post-test tuning)      │
  │  • Rule: PERMANENTLY IMMUTABLE — NEVER REPARTITIONED OR RETUNED        │
  └────────────────────────────────────────────────────────────────────────┘
                                     ≠
  ┌────────────────────────────────────────────────────────────────────────┐
  │                   FUTURE PROJECT 23 DATA SPLITS                        │
  │  • Scope: Multi-task vision, segmentation, LSTM, and generative tasks  │
  │  • Partitioning: Leakage-Group deterministic hashing                   │
  │  • Rule: Predeclared before model training; test sets sealed           │
  └────────────────────────────────────────────────────────────────────────┘
```

#### 2.1 The Historical Frozen E08 Baseline
- The RoadGuard E08 experiment represents a completed, frozen scientific investigation.
- Its validation sweep (threshold $\Delta D40_{max} = 0.050$) and locked-test evaluation (1,615 images) are sealed in `Project23_RoadGuard_E08_Frozen/records/E08_EXPERIMENT_CLOSURE.json`.
- **Zero-Modification Rule**: Under no circumstances may E08 test images be imported into training sets, validation sets, or hyperparameter search spaces for any new Project 23 model.

#### 2.2 Future Project 23 Splits
- New datasets acquired for Project 23 (video streams, GPS frames, segmentation masks, time-series logs) will be partitioned according to the leakage-safe policies detailed herein.
- Different Project 23 tasks operate under distinct eligibility criteria and may require distinct, specialized partition splits.

---

### 3. Leakage-Safe Grouping Methodology

#### 3.1 Defining the Leakage Group (`leakage_group_id`)
A naive random split at the individual image level results in catastrophic data leakage due to visual correlation. In Project 23, all partitioning is performed at the **Leakage Group** level:

$$\text{Partition}(\text{image}_i) = f(\text{leakage\_group\_id}(\text{image}_i))$$

Every media asset must be assigned a `leakage_group_id` according to the following strict hierarchy:
1. **Video Sequence Clustering**: For media extracted from dashcam or inspection videos, the entire video stream shares a single `leakage_group_id` (`video_id`). All frames extracted from that video MUST belong to the same partition.
2. **Geographic / Road Segment Clustering**: For still images collected via vehicle survey, images captured along the same continuous municipal road segment (defined by GIS street segment ID or a 500-meter bounding radius) share a single `leakage_group_id`.
3. **Temporal Capture Session**: Images captured by the same vehicle on the same inspection route within a 1-hour window share a single `leakage_group_id`.
4. **Near-Duplicate Grouping**: Any image pair flagged by perceptual hashing ($d(\text{pHash}_a, \text{pHash}_b) \le 4$) must share the same `leakage_group_id`.

#### 3.2 Deterministic Split Assignment Algorithm
To guarantee 100% reproducibility without relying on volatile random seeds across runtime environments:
1. Compute the SHA256 cryptographic hash of the UTF-8 string:
   $$\text{hash\_val} = \text{SHA256}(\text{dataset\_salt} \,\|\, \text{leakage\_group\_id})$$
2. Interpret the first 8 hex characters of the hash as an unsigned 32-bit integer $U$.
3. Compute the normalized assignment score:
   $$S = \frac{U}{2^{32} - 1} \in [0.0, 1.0]$$
4. Assign to partition based on predeclared group-ratio cutoffs $(\tau_{\text{train}}, \tau_{\text{val}})$:
   $$\text{Partition} = \begin{cases} 
   \text{TRAIN}, & \text{if } S < \tau_{\text{train}} \\
   \text{VAL}, & \text{if } \tau_{\text{train}} \le S < \tau_{\text{train}} + \tau_{\text{val}} \\
   \text{TEST}, & \text{if } S \ge \tau_{\text{train}} + \tau_{\text{val}}
   \end{cases}$$

#### 3.3 Rejection of Arbitrary Fixed Percentages
In accordance with Phase 1 guidance, Project 23 does NOT mandate arbitrary fixed percentages (e.g. 70/15/15 or 80/10/10) for all datasets:
- Split ratios are determined on a **per-dataset, per-task basis** depending on total group count, class rarity, and municipal survey constraints.
- Cutoffs must be documented in the corresponding `DATASET_CARD.md` and frozen in `dataset_version.json` before training commences.

---

### 4. Task-Specific Eligibility and Partitioning Requirements

Because Project 23 spans diverse model paradigms (classification, detection, segmentation, LSTM, and GANs), eligible records differ across tasks:

#### 4.1 2D Object Detection and Pavement Classification
- **Eligible Records**: High-quality still images and curated, non-redundant video frames.
- **Negative Sample Policy**: Negative samples (undamaged pavement) MUST be partitioned alongside positive samples within each leakage group.
- **Class Balance**: Partitioning must be audited across minority distress classes (e.g. D10 transverse cracks) to ensure each class is represented across all three splits.

#### 4.2 Semantic Segmentation
- **Eligible Records**: Only records possessing verified pixel-level annotation masks ($H \times W$).
- **Boundary Handling**: Must not include images with ambiguous road boundaries or partial camera occlusions unless designated as class `255` (ignore).

#### 4.3 Temporal Road Deterioration (LSTM Sequences)
- **Leakage Prevention**: Spatial leakage is critical; an entire road segment's multi-year inspection sequence $(t_0, t_1, \dots, t_T)$ must remain within a single partition.
- **Chronological Split Alternative**: If predicting future road distress across all segments, a chronological cutoff is enforced:
  - $\text{Train}: t \le T_{\text{cutoff}}$
  - $\text{Test}: t > T_{\text{cutoff}}$
  - This prevents future inspection states from leaking into past model states.

#### 4.4 Generative Modeling (GAN / VAE)
- **Training Pool**: Generative models are trained **exclusively** on the **TRAIN** partition of detection/segmentation data.
- **Isolation**: Under no circumstances may real validation or test images be used to train GAN discriminators or VAE encoders.

---

### 5. Test Partition Immutability and Audit Controls
1. **Cryptographic Sealing**:
   Once a test partition is established, its member `record_id` list is sorted alphabetically, and a SHA256 digest is computed and committed to `data/templates/dataset_version.json`:
   $$\text{test\_sha256} = \text{SHA256}(\text{record\_id}_1 \,\|\, \text{record\_id}_2 \,\|\, \dots \,\|\, \text{record\_id}_K)$$
2. **Access Restrictions**:
   - The test partition is strictly inaccessible during model exploration, architecture selection, hyperparameter tuning, and routing threshold sweeps.
   - Test evaluation is executed exactly once during formal model benchmarking (`docs/SRS.md` ER-001 through ER-006).
3. **Audit Log**:
   Every test execution must produce an immutable audit log detailing:
   - Date and UTC timestamp.
   - Evaluated model checkpoint SHA256.
   - Test partition SHA256.
   - Unmodified test metric results.
