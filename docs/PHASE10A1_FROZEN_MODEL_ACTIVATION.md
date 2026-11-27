# Phase 10A.1 Technical Report — Activation of Frozen Classification & Segmentation Models

**Project 23 — Urban Pothole and Road Damage Assessment System**  
**Industry Domain: Municipal Infrastructure**  
**Execution Date:** 2026-11-22  
**Phase Target:** Phase 10A.1 — Production Activation of Real Frozen Vision Models  
**First Fully Integrated RoadGuard Image Application:** **YES**  
**Requirement #7 Status:** **COMPLETE** (All multi-task vision components fully active with real weights)  
**Requirement #10 Status:** **PARTIAL** (Still-image application fully operational; video, continuous GPS, and dashboard scheduled for Phase 10B)  
**Ready for Phase 10B:** **YES**

---

## 1. Executive Summary & Production Progression

Phase 10A established the initial C++20 RoadGuard still-image inference pipeline, but operated with **governed fallback adapters** for the secondary classification and semantic segmentation tasks because physical model weights from the Phase 8C Kaggle cloud benchmarks had not yet been locally archived.

In **Phase 10A.1**, the two authoritative frozen checkpoints (`p23_cls_02_googlenet_best.pt` and `p23_seg_01_unet_best.pt`) were downloaded from verified Kaggle persistent storage, cryptographically verified down to the exact byte, converted to production ONNX format, rigorously verified for numerical parity on strictly non-locked validation partitions, integrated into the native C++20 `ClassificationAdapter` and `SegmentationAdapter`, and tested on real-world demonstration road imagery.

With this release:
- **E01 Crack Detection Specialist**: **ACTIVE** (`e01_best.onnx`)
- **E07-R1 Pothole Detection Specialist**: **ACTIVE** (`e07_r1_best.onnx`)
- **E08 Confidence Router**: **ACTIVE** ($\Delta D40_{\max} > 0.050$)
- **GoogLeNet Secondary Classifier**: **ACTIVE** (`p23_cls_02_googlenet.onnx`)
- **U-Net ResNet-18 Defect Segmenter**: **ACTIVE** (`p23_seg_01_unet.onnx`, frozen threshold $0.5$)
- **ASTM D6433 Severity Engine**: **ACTIVE** (Consumes real U-Net affected-area ratio & GoogLeNet class)
- **Multi-Factor Maintenance Urgency Engine**: **ACTIVE** (Monotonically ranked municipal work orders)

---

## 2. Cryptographic Checkpoint Verification & Provenance

Both source `.pt` checkpoints were checked against their expected cryptographic hashes prior to loading. Both matched byte-for-byte:

| Model ID | Task | Architecture | Local Source Path | Expected & Verified SHA-256 Checksum | Checkpoint Verification Verdict |
| :---: | :---: | :---: | :--- | :--- | :---: |
| **P23-CLS-02** | Defect Classification | GoogLeNet (Inception v1) | `models/source_frozen/classification/p23_cls_02_googlenet_best.pt` | `e83eaa39772a34dd3c753580610a547bb280334fd89a90281a8925e262edeccf` | **PASS (EXACT)** |
| **P23-SEG-01** | Semantic Segmentation | U-Net with ResNet-18 Encoder | `models/source_frozen/segmentation/p23_seg_01_unet_best.pt` | `f3aae16de3d188f9e47568120d4b31d585f0c4b1220a445ff58c2adcce43ec84` | **PASS (EXACT)** |

### Checkpoint Metadata Analysis:
1. **P23-CLS-02 Checkpoint**:
   - Manifest SHA-256: `6c4ccb292597241f99dccbf442617b1fe2d6e66501e9ab594ea87b2baae95ec9`
   - Best Epoch: 14 / 25
   - Validation Metrics at Save: `accuracy: 0.8726`, `macro_f1: 0.703403` (Identical to Phase 8C frozen benchmark record)
   - Class Mapping: `{'D00': 0, 'D10': 1, 'D20': 2, 'D40': 3}`
   - Input Dimensions: $224 \times 224 \times 3$
2. **P23-SEG-01 Checkpoint**:
   - Manifest SHA-256: `f02ab86f23603299784cb71e5590cb8278bbf9f64549eef80b53d6d6f576958f`
   - Best Epoch: 8 / 30
   - Validation Metrics at Save: `val_iou: 0.7152`, `val_dice: 0.8340` (Identical to Phase 8C frozen benchmark record)
   - Frozen Threshold: $0.5$
   - Input Dimensions: $384 \times 544 \times 3$ ($H=384, W=544$)

---

## 3. ONNX Model Conversion & Numerical Parity Verification

Models were exported using PyTorch TorchScript-based ONNX export (`opset=17`) with dynamic batch support on dimension 0 (`["batch_size", ...]`).

```
+---------------------------------------------------------------------------------------------------------+
|                                    ONNX Conversion & Deployment Artifacts                                |
+------------------+------------------------------------+------------------------------------+------------+
| Model            | Deployment File                    | SHA-256 Checksum                   | Dimensions |
+------------------+------------------------------------+------------------------------------+------------+
| P23-CLS-02       | p23_cls_02_googlenet.onnx          | b8e5bc324a594133f8bd213d063350...  | [B,3,224,224] -> [B,4]
| P23-SEG-01       | p23_seg_01_unet.onnx               | 5c92ca772e44d567eb8437d88e39e0...  | [B,3,384,544] -> [B,1,384,544]
+------------------+------------------------------------+------------------------------------+------------+
```

### 3.1 Numerical Parity Protocol (Zero Test Leakage Certified)
To preserve test lock integrity, numerical parity was evaluated **strictly on non-locked validation partitions** (`split == 'val'`). Zero test samples were accessed.

1. **GoogLeNet Classification Parity (`P23-CLS-02`)**:
   - Samples Tested: 37 non-locked validation crops spanning all four classes ($D00, D10, D20, D40$).
   - Max Absolute Logit Difference: **$0.00000858$** ($8.58 \times 10^{-6} < 10^{-4}$ tolerance).
   - Max Softmax Probability Difference: **$0.00000200$** ($2.00 \times 10^{-6} < 10^{-4}$ tolerance).
   - Class Prediction Agreement: **37 / 37 (100.00%)**.
   - Parity Verdict: **PASS**.

2. **U-Net Segmentation Parity (`P23-SEG-01`)**:
   - Samples Tested: 60 non-locked validation image/mask pairs.
   - Total Pixels Compared: **12,533,760 pixels**.
   - Max Absolute Logit Difference: **$0.00017703$** (Standard single-precision floating-point divergence).
   - Max Sigmoid Probability Difference: **$0.00003588$** ($3.59 \times 10^{-5} < 10^{-4}$ tolerance).
   - Differing Pixels at Frozen Threshold $\tau = 0.5$: **0 pixels**.
   - Binary Mask Agreement Percentage: **100.000000%**.
   - Parity Verdict: **PASS**.

---

## 4. Production Application Integration Details

### 4.1 C++20 `ClassificationAdapter`
- **Location**: `include/roadguard/vision/classification_adapter.hpp` & `src/vision/classification_adapter.cpp`.
- **Inference Engine**: `OnnxRuntimeEngine` loading `p23_cls_02_googlenet.onnx`.
- **Pre-processing**: Direct bilinear resize to $224 \times 224$ via `ImageIO::resize_normalize_nchw`, normalized with ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`.
- **Post-processing**: Softmax probability computation over 4 logits, selecting argmax class with full probability vector preservation.
- **Fail-Safe**: If the model is missing or an invalid ROI is passed, falls back to the detector's class while emitting an explicit warning flag.

### 4.2 C++20 `SegmentationAdapter`
- **Location**: `include/roadguard/vision/segmentation_adapter.hpp` & `src/vision/segmentation_adapter.cpp`.
- **Inference Engine**: `OnnxRuntimeEngine` loading `p23_seg_01_unet.onnx`.
- **Pre-processing**: Bilinear resize to $544 \times 384$ ($W=544, H=384$) RGB NCHW, normalized with ImageNet mean and std.
- **Post-processing**: Sigmoid activation thresholded strictly at $\tau = 0.5$ (`logit > 0.0f`).
- **Defect Density**: Calculates exact foreground crack pixel count and affected-area ratio $\in [0.0, 1.0]$.
- **Fail-Safe**: If the model is missing, estimates bounding geometry with explicit warning flag.

### 4.3 Severity & Urgency Pipeline Integration
- In `RoadGuardPipeline::analyze_image`:
  - `ev.classification` and `ev.segmentation` receive real model outputs.
  - Primary evaluated distress class uses `ev.classification.predicted_class` and `ev.classification.confidence`, while `ev.detected_class` and `ev.detection_confidence` remain preserved as detector provenance.
  - `SeverityEngine::evaluate_severity` consumes the real U-Net `affected_area_ratio`.
  - `UrgencyEngine::evaluate_priority` computes multi-factor municipal priority rankings using the evaluated class, severity score, and hazard bonuses.

---

## 5. Real Demonstration Image Smoke Test Results

Both non-locked demonstration images were evaluated using `roadguard_app.exe`:

### Sample 1: `data/demo/demo_road_sample_01.jpg` (`India_000014.jpg`)
- **Dimensions**: $720 \times 720$ px
- **Router Evaluation**: $\Delta D40_{\max} = -0.0060 \le 0.050 \implies \mathbf{E01\ (Crack\ Specialist)\ Selected}$
- **Total Localized Defects**: 3 instances
- **Model Executions**:
  - Detection: 3 instances localized by E01.
  - Classification: 3 ROIs classified by GoogLeNet (all identified as $D20$ Alligator Crack with $99.99\%$ confidence).
  - Segmentation: 3 ROIs segmented by U-Net at threshold $0.5$.
- **Latency Breakdown**:
  - E08 Detection: $197.94$ ms
  - Assessment (GoogLeNet + U-Net + Severity + Urgency): $1259.77$ ms ($~420$ ms per ROI on CPU)
  - **Total Pipeline Latency**: **1461.64 ms**
- **Priority Queue**:
  1. #1 [HIGH Priority: 61.0/100]: D20 (Alligator Crack), Severity: 65.0 (HIGH), Conf: 99.99%
  2. #2 [HIGH Priority: 61.0/100]: D20 (Alligator Crack), Severity: 65.0 (HIGH), Conf: 99.99%
  3. #3 [HIGH Priority: 60.8/100]: D20 (Alligator Crack), Severity: 64.6 (HIGH), Conf: 99.99%

### Sample 2: `data/demo/demo_road_sample_02_potholes.jpg` (`India_000017.jpg`)
- **Dimensions**: $720 \times 720$ px
- **Router Evaluation**: $\Delta D40_{\max} = -0.1025 \le 0.050 \implies \mathbf{E01\ Selected}$
- **Total Localized Defects**: 13 instances (at confidence threshold 0.05)
- **Model Executions**:
  - 13 ROIs evaluated through active GoogLeNet and active U-Net.
  - Active U-Net detected real foreground crack pixels (e.g., Event #5: 1,392 crack pixels, affected area ratio $0.0496$).
- **Total Pipeline Latency**: **5525.09 ms** (Detection: $184.88$ ms, Assessment across 13 ROIs: $5336.45$ ms)

---

## 6. Automated Regression & Asset Integrity

- **CTest Regression Suite Execution**:
  - **Release Configuration**: **9/9 test suites passed** in 1.91 seconds ($100\%$ pass rate).
  - **Debug Configuration**: **9/9 test suites passed** in 3.81 seconds ($100\%$ pass rate).
  - `BackendPipelineTest` expanded from 10 to **13 unit tests** (all 13 tests passing cleanly).
- **Cryptographic Asset Integrity (Zero Contamination Certified)**:
  - `Project23_RoadGuard_E08_Frozen/*`: 8/8 files match `SHA256SUMS.json` byte-for-byte.
  - `data/manifests/P23_VISION_TEST_LOCK.json`: `B5B05DEB871154C26AE526B1D7C5B9FDF19B015DA16553AF7A2D533C2D268670` (Invariable).
  - `data/sequence/pavement_deterioration_dataset.csv`: `4DC722A2C606D22D35878BA6391DB7E8A56DBD6C0D822BF6D699B0CCDC4611C5` (Invariable).
  - `data/vae/vae_train_patches.bin`: `75E82EF93ED878AE509A2A97E3CA91B1320E22BD3939DFBA3D1806BA77F2B3C7` (Invariable).
  - `data/vae/vae_val_patches.bin`: `2083FD3DAC7A378946184C6EABB7A86648780E82FD3E880270DBCEF5C64E031C` (Invariable).

---

## 7. Requirement #7 Legitimate Elevation to COMPLETE

In Phase 10A, Requirement #7 was marked COMPLETE prematurely while classification and segmentation operated with fallback stubs. With Phase 10A.1:
1. **Damage Classification**: Active ONNX inference via frozen GoogLeNet (`P23-CLS-02`).
2. **Road Defect Segmentation**: Active ONNX inference via frozen U-Net (`P23-SEG-01`) at locked threshold $0.5$.
3. **Instance Detection**: Active dual-specialist E08 YOLO ensemble with confidence routing.
4. **Maintenance Urgency Ranking**: Active multi-factor municipal priority engine.
5. **Convolution Visualizations**: 2D and 3D convolution operations verified in Phase 8.

Therefore, **Requirement #7 is now legitimately and verifiably COMPLETE**.
