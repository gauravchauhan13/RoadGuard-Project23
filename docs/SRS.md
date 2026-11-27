# Software Requirements Specification
## Project 23 — Urban Pothole and Road Damage Assessment System

---

## 1. Introduction

### 1.1 Purpose
This Software Requirements Specification (SRS) establishes the complete, formal engineering and functional requirements for the **Urban Pothole and Road Damage Assessment System (Project 23)**. It defines the operational capabilities, architectural boundaries, mathematical foundations, deep learning pipelines, and verification protocols necessary to transition road condition auditing from manual inspections into an automated, verifiable, AI-assisted municipal engineering system.

### 1.2 Scope
The system specified herein encompasses:
1. Ingestion and preprocessing of municipal road imagery, digital video streams, and GPS-synchronized metadata.
2. An integrated C++ mathematical and neural sandbox implementing foundational linear algebra, tensor abstractions, analytical gradient checking, baseline neuron models, multi-layer perceptrons, and first-principles optimization routines.
3. Multi-paradigm machine learning capabilities including Hebbian associative memory, documented modified Hebbian learning, competitive clustering, and a compact Boltzmann-learning or energy-based experiment.
4. Deep learning vision pipelines incorporating the immutable, frozen RoadGuard E08 dual-specialist detection router (YOLOv8n + YOLO11n), patch/damage classification, semantic defect segmentation, instance-level analysis, and convolution operation visualizers.
5. Advanced machine learning extensions comprising recurrent LSTM road deterioration forecasting over temporal inspection sequences and generative adversarial / variational autoencoder (GAN/VAE) synthetic defect augmentation with latent space visualization.
6. A municipal decision support engine calculating pavement damage severity ratings, prioritizing maintenance work orders based on risk, and generating geo-referenced work orders.
7. A modular, high-performance C++20 production executable managed by CMake, offering command-line controls or a lightweight GUI, structured logging, configuration management, and comprehensive automated test suites.

### 1.3 Intended Audience
This document is prepared for:
- Municipal Public Works Departments and City Transportation Authorities.
- Senior Software Architects, ML Systems Engineers, and C++ Systems Developers.
- Quality Assurance Engineers, Research Reproducibility Reviewers, and Academic Evaluators.

### 1.4 Definitions and Acronyms
- **AP**: Average Precision.
- **ASTM D6433**: Standard Practice for Roads and Parking Lots Pavement Condition Index Surveys *(Potential domain reference standard to evaluate during design)*.
- **BCE**: Binary Cross-Entropy Loss.
- **BBox**: Bounding Box $[x_{min}, y_{min}, x_{max}, y_{max}]$.
- **CLI**: Command-Line Interface.
- **CNN**: Convolutional Neural Network.
- **D00**: Longitudinal Linear Cracking.
- **D10**: Transverse / Lateral Linear Cracking.
- **D20**: Alligator / Fatigue Cracking.
- **D40**: Pothole / Structural Cavity.
- **E01**: Frozen YOLOv8n RDD Specialist Model ($640\times640$).
- **E07-R1**: Frozen YOLO11n HRP4K Pothole Specialist Model ($960\times960$).
- **E08**: Frozen RoadGuard Dual-Specialist Confidence Router.
- **FPS**: Frames Per Second.
- **GAN**: Generative Adversarial Network.
- **GD**: Gradient Descent.
- **GPS**: Global Positioning System.
- **GUI**: Graphical User Interface.
- **HRP4K**: High-Resolution Pothole 4K Dataset.
- **IoU**: Intersection over Union.
- **LSTM**: Long Short-Term Memory Recurrent Neural Network.
- **mAP**: Mean Average Precision.
- **MLP**: Multilayer Perceptron.
- **MSE**: Mean Squared Error.
- **NMEA**: National Marine Electronics Association 0183 GPS Data Standard.
- **NMS**: Non-Maximum Suppression.
- **PCI**: Pavement Condition Index *(Candidate temporal condition metric)*.
- **RDD**: Road Damage Dataset (e.g., RDD2022).
- **SGD**: Stochastic Gradient Descent.
- **SVD**: Singular Value Decomposition.
- **VAE**: Variational Autoencoder.
- **WTA**: Winner-Take-All Competitive Learning.

### 1.5 Source Documents
1. `problem.txt`: Official Project 23 Specification (Municipal Infrastructure Domain).
2. `Project23_RoadGuard_E08_Frozen/`: Official Frozen Foundation Package:
   - `config/e08_frozen_config.json`
   - `records/E08_PRETEST_FREEZE.json`
   - `records/E08_EXPERIMENT_CLOSURE.json`
   - `results/E08_FINAL_LOCKED_TEST_RESULTS.json`
   - `results/E08_FINAL_LOCKED_TEST_SUMMARY.csv`
   - `results/E08_FINAL_LOCKED_TEST_CLASS_AP.csv`

### 1.6 Document Conventions and Requirement Classification
Every technical statement in this document belongs to exactly one of the following three governance categories:
- **[MANDATORY REQUIREMENT]**: Directly required by `problem.txt`. Mandatory requirements SHALL use **SHALL**. Unestablished numeric thresholds are explicitly designated as **TBD — MUST BE ESTABLISHED BEFORE FINAL ACCEPTANCE TESTING**.
- **[DESIGN DECISION / PROPOSED IMPLEMENTATION]**: Chosen or proposed by the engineering team to satisfy a mandatory requirement. Labeled as proposed and subject to architectural review in Phase 2.
- **[OPTIONAL / FUTURE ENHANCEMENT]**: Non-mandatory capability that may provide operational value but is not required for Project 23 completion.

---

## 2. Municipal Infrastructure Problem

### 2.1 Industry Context
Municipal road networks represent critical public infrastructure. Pavement surfaces suffer continuous degradation caused by vehicular traffic, environmental weathering, water infiltration, and subgrade movement. Left unaddressed, initial surface distresses (such as longitudinal and transverse cracks) can develop into extensive fatigue networks and localized structural cavities (potholes), impacting vehicular safety and increasing eventual rehabilitation expenses.

### 2.2 Current Inspection Problem
Conventional road condition surveys face significant operational challenges:
1. **Manual Visual Audits**: Visual road inspections conducted by personnel are labor-intensive, hazardous on high-speed roadways, subjective between different raters, and difficult to execute frequently across entire networks.
2. **Dedicated Specialized Survey Vehicles**: Specialized inspection vehicles equipped with custom sensors involve substantial acquisition and operational costs, limiting their widespread, continuous deployment across all local road classes.

### 2.3 Proposed AI-Assisted Workflow
Project 23 establishes an accessible, vehicle-mounted, edge-computing vision and deterioration assessment system:
1. **Ingestion**: Standard vehicle-mounted camera video or images record pavement surfaces while an onboard GPS receiver logs synchronized coordinates.
2. **Perception**: The native C++ system executes dual-model confidence-routed damage detection (using frozen RoadGuard E08), damage classification, and semantic defect segmentation.
3. **Assessment**: Detected distresses are evaluated, categorized by severity, and prioritized based on municipal operational urgency.
4. **Deterioration Modeling**: Recurrent temporal sequence models (LSTM) project road deterioration trajectories over available temporal sequences, supporting data-driven maintenance scheduling.

### 2.4 System Objectives
1. **Accuracy**: Deliver reliable, multi-domain road defect detection outperforming single-model baselines across cracks and potholes.
2. **Reproducibility**: Provide full scientific provenance, deterministic random seeding, and byte-verified model checkpoints.
3. **Traceability**: Ensure maintenance recommendations are linked to GPS coordinates, raw media frames, and confidence scores.
4. **Computational Efficiency**: Achieve responsive processing on standard municipal edge hardware.

---

## 3. Stakeholders

| Stakeholder Role | Operational Needs | System Interaction | Relevant Requirements | Classification |
| :--- | :--- | :--- | :--- | :--- |
| **Municipal Transportation Authority (Asset Director / Manager)** | Network-wide road condition analytics, long-term condition forecasting, auditable repair prioritization. | Reviews summary dashboards, exportable condition maps, and deterioration forecasts. | FR-010, FR-012, DLR-006, DEP-001, DOC-005 | Mandatory Need |
| **Road Safety Inspector (Field Operator)** | Rapid mobile data collection, inspection coverage verification, review of flagged defects. | Mounts camera/hardware in vehicle, monitors CLI/GUI inspection progress, reviews flagged frames. | FR-001, FR-002, FR-003, FR-013, NFR-006 | Mandatory Need |
| **Public Works Maintenance Engineer** | Actionable repair work orders detailing defect type, dimensions, GPS coordinates, and urgency ranking. | Ingests structured work order reports (JSON/CSV) into maintenance planning workflows. | FR-008, FR-009, FR-011, FR-012, RAI-001 | Mandatory Need |
| **Maintenance Contractor** | Defect localization, prioritized repair dispatches, location verification. | Receives daily repair manifests, executes patching or crack sealing, logs completion. | FR-003, FR-008, FR-009, FR-012 | Mandatory Need |
| **System Administrator / IT Operations** | Clean CMake compilation, configurable deployment, containerized execution, verifiable log audits. | Builds C++ binaries, configures runtime paths, monitors system resource consumption. | FR-014, FR-015, NFR-001, NFR-002, NFR-004 | Mandatory Need |

---

## 4. System Context

The Urban Pothole and Road Damage Assessment System operates at the boundary between edge sensing, machine learning inference, and municipal maintenance planning:

```
+-----------------------------------------------------------------------------------+
|                              FIELD SENSING DOMAIN                                 |
|                                                                                   |
|   +-----------------------+                    +-----------------------------+    |
|   | Dashboard Video Camera|                    | GNSS / GPS Receiver         |    |
|   | (Digital Video/Images)|                    | (NMEA Telemetry / Geotags)  |    |
|   +-----------+-----------+                    +--------------+--------------+    |
+---------------|-----------------------------------------------|-------------------+
                | Raw Video Frames                              | NMEA Sentences / Geotags
                v                                               v
+-----------------------------------------------------------------------------------+
|                        PROJECT 23 C++ APPLICATION RUNTIME                         |
|                                                                                   |
|   +---------------------------------------------------------------------------+   |
|   | Ingestion & Preprocessing Engine                                          |   |
|   +-------------------------------------+-------------------------------------+   |
|                                         | Synchronized Frames + Geotags           |
|                                         v                                         |
|   +---------------------------------------------------------------------------+   |
|   | Perception Layer                                                          |   |
|   |  - Frozen RoadGuard E08 Detection Adapter (E01 @ 640px + E07-R1 @ 960px)  |   |
|   |  - Damage Classification & Semantic Segmentation Components               |   |
|   +-------------------------------------+-------------------------------------+   |
|                                         | BBoxes, Masks, Classes, Confidences     |
|                                         v                                         |
|   +---------------------------------------------------------------------------+   |
|   | Municipal Decision Engine                                                 |   |
|   |  - Damage Severity Assessment Engine                                      |   |
|   |  - Maintenance Urgency Ranking Engine                                     |   |
|   |  - Geospatial Association & Coordinate Validation                         |   |
|   +-------------------------------------+-------------------------------------+   |
|                                         |                                         |
+-----------------------------------------|-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                            MUNICIPAL ENTERPRISE OUTPUTS                           |
|                                                                                   |
|   +--------------------+     +---------------------+     +--------------------+   |
|   | Condition Maps /   |     | Work Order Reports  |     | Pavement Decay     |   |
|   | Spatial Overlays   |     | (JSON, CSV)         |     | Forecasts (LSTM)   |   |
|   +--------------------+     +---------------------+     +--------------------+   |
+-----------------------------------------------------------------------------------+
```

---

## 5. Functional Requirements

- **FR-001 (Image Ingestion)**: The system SHALL ingest single road images in standard uncompressed or compressed formats (e.g., PNG, JPEG) with arbitrary input resolutions. *(Mandatory Requirement)*
- **FR-002 (Video Stream Ingestion)**: The system SHALL ingest and decode digital video formats (e.g., MP4, AVI), extracting individual video frames sequentially for processing. *(Mandatory Requirement)*
- **FR-003 (GPS Metadata Extraction)**: The system SHALL extract geospatial telemetry (latitude, longitude, timestamp) from embedded image metadata (EXIF) or synchronized GPS logs (e.g., NMEA sentences). *(Mandatory Requirement)*
- **FR-004 (Dual-Specialist Road Damage Detection)**: The system SHALL execute object detection across input frames utilizing the frozen RoadGuard E08 dual-specialist ensemble, detecting longitudinal cracks ($D00$), transverse cracks ($D10$), alligator cracks ($D20$), and potholes ($D40$). *(Mandatory Requirement)*
- **FR-005 (Damage Classification)**: The system SHALL classify road damage patches/images into discrete distress categories using a convolutional classification network. *(Mandatory Requirement)*
- **FR-006 (Semantic Defect Segmentation)**: The system SHALL perform semantic segmentation of road defects, outputting pixel-level masks that delineate defects from surrounding road surface. *(Mandatory Requirement)*
- **FR-007 (Instance-Level Geometric Analysis)**: The system SHALL compute geometric attributes for detected defect instances in image space, including bounding-box dimensions, pixel area, relative image area, and aspect ratio. Real-world physical dimensions (such as area in square meters) SHALL be OPTIONAL and require camera calibration evidence before use. *(Mandatory Requirement for image space; Physical area is Optional)*
- **FR-008 (Damage Severity Assessment)**: The system SHALL estimate an objective severity rating (e.g., Low, Medium, High or numeric severity index) for each detected defect instance based on its physical characteristics, dimensions, and damage class. *(Mandatory Requirement; ASTM D6433 is a Potential Domain Standard to evaluate during design)*
- **FR-009 (Maintenance Urgency Ranking)**: The system SHALL rank maintenance urgency for detected defects and road sections based on distress severity, defect frequency/density, and road operational context. *(Mandatory Requirement)*
- **FR-010 (Road Deterioration Forecasting)**: The system SHALL implement an LSTM-based deterioration model to forecast road condition deterioration over temporal inspection sequences, using an appropriate road-condition target supported by the available dataset. The target variable, sequence length, forecast horizon, and sampling interval SHALL be determined and documented upon temporal dataset selection. *(Mandatory Requirement; PCI is a Candidate Target)*
- **FR-011 (Defect Visualization)**: The system SHALL render visual inspection overlays on processed frames, drawing color-coded bounding boxes, class labels, confidence scores, and defect outlines, writing the rendered frames to disk. *(Mandatory Requirement)*
- **FR-012 (Automated Report Generation)**: The system SHALL generate structured inspection reports/work orders in machine-readable formats (JSON/CSV) and summary formats detailing detected defects, GPS coordinates, severity ratings, and urgency rankings. *(Mandatory Requirement)*
- **FR-013 (CLI and Lightweight GUI Controls)**: The system SHALL provide command-line controls or a lightweight graphical interface for operating the assessment system. *(Mandatory Requirement)*
- **FR-014 (System Configuration Management)**: The system SHALL load operational parameters, model paths, routing thresholds, and hardware settings from structured configuration files without requiring recompilation. *(Mandatory Requirement)*
- **FR-015 (Structured System Logging)**: The system SHALL provide structured, configurable system logging supporting multiple log levels (DEBUG, INFO, WARN, ERROR) and output destinations (console and file). *(Mandatory Requirement; spdlog is Proposed Implementation)*
- **FR-016 (Deterministic Reproducibility)**: The system SHALL support a reproducible execution mode enforcing fixed random seeds, verified checkpoint hashing, and documented environment settings to ensure consistent outputs across repeated runs. *(Mandatory Requirement)*

---

## 6. Deep Learning Requirements

- **DLR-001 (Frozen E08 Detection Engine)**: The system SHALL incorporate the frozen RoadGuard E08 architecture without modifying its weights, hyperparameters, or decision rule:
  - Specialist E01 (YOLOv8n) running at native resolution $640 \times 640$.
  - Specialist E07-R1 (YOLO11n) running at native resolution $960 \times 960$.
  - Raw prediction extraction at confidence threshold $0.001$, NMS IoU $0.70$, and maximum detections $300$.
  - Confidence router feature: $\Delta D40_{max} = \max(\text{conf}_{E07\text{-}R1}(D40)) - \max(\text{conf}_{E01}(D40))$.
  - Frozen routing threshold: $\tau = 0.050$. If $\Delta D40_{max} > 0.050$, select E07-R1 detections; otherwise select E01 detections. *(Mandatory Requirement)*
- **DLR-002 (Classification Baseline)**: The system SHALL implement a convolutional neural network capable of classifying road damage patches into discrete distress categories, achieving top-1 classification accuracy $\ge \text{TBD — MUST BE ESTABLISHED BEFORE FINAL ACCEPTANCE TESTING}$. (ResNet and GoogLeNet are candidate architectures). *(Mandatory Requirement)*
- **DLR-003 (Semantic Segmentation Pipeline)**: The system SHALL implement a semantic segmentation model outputting defect boundary masks and evaluate it with quantitative Mean Intersection over Union ($mIoU$) $\ge \text{TBD — MUST BE ESTABLISHED BEFORE FINAL ACCEPTANCE TESTING}$. (U-Net, FCN, DeepLab, and other candidate architectures SHALL be evaluated during architectural design). *(Mandatory Requirement)*
- **DLR-004 (Instance Analysis Pipeline)**: The system SHALL perform instance-level analysis to differentiate discrete adjacent defects and extract shape attributes. *(Mandatory Requirement)*
- **DLR-005 (Architecture Benchmarking Suite)**: The system SHALL benchmark candidate vision architectures across classification, semantic segmentation, instance-level analysis, and detection, selecting relevant candidates from R-CNN, Fast R-CNN, Faster R-CNN, YOLO, ResNet, GoogLeNet, and RetinaNet. *(Mandatory Requirement)*
- **DLR-006 (LSTM Road Deterioration Model)**: The system SHALL implement an LSTM recurrent neural network to model road deterioration over sequential inspection data, achieving prediction accuracy with Mean Absolute Error (MAE) $\le \text{TBD — MUST BE ESTABLISHED BEFORE FINAL ACCEPTANCE TESTING}$. Target variable, horizon, and sequence structure SHALL be established based on the chosen temporal dataset. *(Mandatory Requirement)*
- **DLR-007 (Generative Augmentation Engine)**: The system SHALL implement a GAN or VAE augmentation model capable of generating synthetic road damage samples. *(Mandatory Requirement)*
- **DLR-008 (Latent Space Visualization)**: The system SHALL visualize the latent-space organization of the generative model using an appropriate dimensionality reduction or projection method (e.g., t-SNE, PCA, UMAP, or direct projection). *(Mandatory Requirement)*
- **DLR-009 (Convolution Operation Visualization)**: The system SHALL visualize representative 2D and, where appropriate, 3D convolution operations and intermediate feature activations. *(Mandatory Requirement)*

---

## 7. Neural Network Fundamentals Requirements

- **NNF-001 (Tensor Data Structure)**: The system SHALL implement a native C++ multi-dimensional Tensor class supporting dynamic dimensions, arbitrary shapes, contiguous row-major memory layouts, and element-wise arithmetic operations. *(Mandatory Requirement)*
- **NNF-002 (Tensor Broadcasting)**: The system SHALL implement tensor broadcasting rules complying with standard multi-dimensional alignment. *(Mandatory Requirement)*
- **NNF-003 (Inner Products & Contractions)**: The system SHALL implement matrix multiplication (GEMM), dot products, and tensor contractions. *(Mandatory Requirement)*
- **NNF-004 (Tensor Reshaping & Slicing)**: The system SHALL support tensor reshaping, transposing, flattening, and strided slicing. *(Mandatory Requirement)*
- **NNF-005 (Singular Value Decomposition)**: The system SHALL implement Singular Value Decomposition ($A = U \Sigma V^T$) for low-rank matrix approximation and feature compression. *(Mandatory Requirement)*
- **NNF-006 (Numerical Gradient Checking)**: The system SHALL implement two-sided finite difference numerical gradient verification:
  $$\frac{\partial f}{\partial \theta_i} \approx \frac{f(\theta + \epsilon e_i) - f(\theta - \epsilon e_i)}{2\epsilon}$$
  verifying analytical backpropagation gradients to a relative error tolerance $\le 10^{-6}$. *(Mandatory Requirement)*
- **NNF-007 (McCulloch-Pitts Neuron)**: The system SHALL implement a threshold logic McCulloch-Pitts neuron supporting binary inputs, inhibitory inputs, and configurable firing thresholds. *(Mandatory Requirement)*
- **NNF-008 (Sigmoid & Activation Primitives)**: The system SHALL implement continuous activation primitives and their exact analytical derivatives:
  - Step Activation
  - Logistic Sigmoid: $\sigma(z) = \frac{1}{1 + e^{-z}}$, $\sigma'(z) = \sigma(z)(1 - \sigma(z))$
  - Hyperbolic Tangent: $\tanh(z)$, $\tanh'(z) = 1 - \tanh^2(z)$ where required
  - Additional activations (e.g., ReLU, Linear) as appropriate. *(Mandatory Requirement)*
- **NNF-009 (Multilayer Feed-Forward Baseline)**: The system SHALL implement a multilayer feed-forward baseline (MLP) supporting arbitrary layer counts and forward propagation passes. *(Mandatory Requirement)*
- **NNF-010 (Analytical Backpropagation)**: The system SHALL implement exact reverse-mode backpropagation for dense layers, computing parameter gradients ($\frac{\partial L}{\partial W}$, $\frac{\partial L}{\partial b}$). *(Mandatory Requirement)*
- **NNF-011 (Loss Functions)**: The system SHALL implement loss functions and their exact gradient formulations, including MSE and Cross-Entropy. *(Mandatory Requirement)*
- **NNF-012 (Parameter & Hyperparameter Tracking)**: The system SHALL maintain an explicit separation and tracking registry between learnable model parameters (weights, biases) and operational hyperparameters. *(Mandatory Requirement)*
- **NNF-013 (Batch Gradient Descent)**: The system SHALL implement full-batch Gradient Descent updating parameters over the complete dataset. *(Mandatory Requirement)*
- **NNF-014 (Stochastic Gradient Descent)**: The system SHALL implement Stochastic Gradient Descent (SGD) and Mini-Batch SGD. *(Mandatory Requirement)*
- **NNF-015 (Momentum Optimization)**: The system SHALL implement Classical Momentum gradient optimization with configurable velocity damping. *(Mandatory Requirement)*
- **NNF-016 (Nesterov Accelerated Gradient)**: The system SHALL implement Nesterov Accelerated Gradient (NAG) optimization evaluating gradients at look-ahead parameter coordinates. *(Mandatory Requirement)*
- **NNF-017 (Weight Initialization Schemes)**: The system SHALL implement and study parameter initialization strategies (e.g., Xavier, He). *(Mandatory Requirement)*
- **NNF-018 (Normalization & Regularization)**: The system SHALL implement and study normalization (batch/layer) and regularization ($L_1, L_2$) techniques. *(Mandatory Requirement)*
- **NNF-019 (Ablation Experimentation Engine)**: The system SHALL execute controlled ablation experiments studying initialization, normalization, regularization, augmentation, overfitting, and generalization. *(Mandatory Requirement)*
- **NNF-020 (Classical Hebbian Learning)**: The system SHALL implement an unsupervised Hebbian learning demonstration illustrating synaptic weight strengthening under correlated activations. *(Mandatory Requirement)*
- **NNF-021 (Modified Hebbian Learning)**: The system SHALL implement a documented modified Hebbian learning demonstration, illustrating stable weight convergence without unbounded divergence. (Oja's rule is identified as a candidate design decision). *(Mandatory Requirement)*
- **NNF-022 (Competitive Learning)**: The system SHALL implement a competitive learning demonstration clustering input patterns into discrete prototypes. *(Mandatory Requirement)*
- **NNF-023 (Error-Correction Learning)**: The system SHALL implement an error-correction learning demonstration (e.g., Perceptron or Delta rule) for pattern classification. *(Mandatory Requirement)*
- **NNF-024 (Boltzmann or Energy-Based Experiment)**: The system SHALL implement a compact Boltzmann-learning or energy-based experiment for conceptual comparison, demonstrating energy minimization and pattern recall or equilibrium behavior. (Hopfield network or Boltzmann machine are candidate design decisions). *(Mandatory Requirement)*

---

## 8. Dataset Requirements

- **DR-001 (Media Provenance & Ingestion)**: The system SHALL maintain an auditable provenance registry for all acquired or curated street images, video, and GPS-tagged frames, documenting source origin and capture characteristics. *(Mandatory Requirement)*
- **DR-002 (Licensing & Legal Compliance)**: The system SHALL document and verify open-access licensing terms for all ingested media datasets. *(Mandatory Requirement)*
- **DR-003 (Duplicate & Near-Duplicate Removal)**: The system SHALL execute duplicate removal across input datasets to eliminate redundant frames. *(Mandatory Requirement)*
- **DR-004 (Multi-Task Label Standards)**: The system SHALL establish and validate annotation schemas across supported tasks: bounding boxes for detection, class labels for classification, and masks for semantic segmentation where required. *(Mandatory Requirement)*
- **DR-005 (Leakage-Safe Partitioning)**: The system SHALL partition datasets into mutually exclusive Training, Validation, and Test partitions using a documented, leakage-safe grouping methodology (e.g., grouped by road segment, physical location, or video sequence). Exact split proportions SHALL be dataset-specific and documented in the dataset card. The existing frozen E08 test partition SHALL remain preserved. *(Mandatory Requirement)*
- **DR-006 (Immutable Test Partition Policy)**: The system SHALL enforce an immutable lock on designated test partitions. Test partitions SHALL NOT be accessed during feature engineering, threshold sweeps, or model selection. *(Mandatory Requirement)*
- **DR-007 (Dataset Card Deliverable)**: The project SHALL publish a formal Dataset Card detailing curation methodology, class distributions, provenance, and known limitations. *(Mandatory Requirement)*

---

## 9. Evaluation Requirements

- **ER-001 (Object Detection Metrics)**: The system SHALL evaluate road damage detection performance using Mean Average Precision at IoU threshold 0.50 ($mAP_{50}$) and across thresholds 0.50 to 0.95 ($mAP_{50\text{-}95}$), including per-class AP. *(Mandatory Requirement)*
- **ER-002 (Semantic Segmentation Metrics)**: The system SHALL evaluate semantic segmentation models using Mean Intersection over Union ($mIoU$). *(Mandatory Requirement)*
- **ER-003 (Severity Assessment F1)**: The system SHALL evaluate damage severity predictions using $F_1$ score against reference ground-truth severity ratings. *(Mandatory Requirement)*
- **ER-004 (Geospatial Positional Error)**: The system SHALL evaluate geospatial positioning error between estimated defect coordinates and ground-truth GNSS reference points, verifying mean error $\le \text{TBD — MUST BE ESTABLISHED BEFORE FINAL ACCEPTANCE TESTING}$ meters. *(Mandatory Requirement)*
- **ER-005 (Edge Inference Latency & Throughput)**: The system SHALL benchmark execution latency per frame (milliseconds) and processing throughput (FPS) on target hardware, verifying latency $\le \text{TBD — MUST BE ESTABLISHED BEFORE FINAL ACCEPTANCE TESTING}$ ms. *(Mandatory Requirement)*
- **ER-006 (Memory Footprint Profiling)**: The system SHALL monitor and record peak memory consumption during inference, verifying memory usage $\le \text{TBD — MUST BE ESTABLISHED BEFORE FINAL ACCEPTANCE TESTING}$ MB. *(Mandatory Requirement)*
- **ER-007 (Confusion Matrix Analysis)**: The system SHALL generate confusion matrices across classification and detection classes, highlighting inter-class confusion patterns. *(Mandatory Requirement)*
- **ER-008 (Robustness Testing)**: The system SHALL execute robustness tests subjecting input frames to environmental variations (e.g., blur, lighting changes, noise). *(Mandatory Requirement)*
- **ER-009 (Ablation Experiments)**: The system SHALL execute ablation experiments quantifying performance deltas across model components and optimization settings. *(Mandatory Requirement)*
- **ER-010 (Failure & Error Analysis)**: The system SHALL analyze and document failure cases and error modes across detection, classification, and segmentation tasks. *(Mandatory Requirement)*
- **ER-011 (Industry Deployment Go/No-Go Recommendation)**: The evaluation package SHALL synthesize empirical metrics into an evidence-based industry deployment recommendation. *(Mandatory Requirement)*

---

## 10. Non-Functional Requirements

- **NFR-001 (C++ Implementation Standard)**: The core production application and neural fundamentals module SHALL be implemented in standard C++ (C++20 recommended for modern memory safety and standard library features). *(Mandatory Requirement)*
- **NFR-002 (CMake Build System)**: The project SHALL build cleanly and reproducibly using CMake without compilation errors or unhandled warnings. *(Mandatory Requirement)*
- **NFR-003 (Modularity & Decoupling)**: The codebase SHALL be structured into decoupled, modular components with clear interfaces. *(Mandatory Requirement)*
- **NFR-004 (Maintainability & Code Quality)**: The code SHALL adhere to consistent formatting and architectural style, ensuring readable headers and separation of implementation. *(Mandatory Requirement)*
- **NFR-005 (Reliability & Exception Safety)**: The system SHALL provide defensive error handling, ensuring malformed inputs, missing frames, or corrupted telemetry do not cause unhandled crashes. *(Mandatory Requirement)*
- **NFR-006 (Portability & Edge Suitability)**: The compiled application SHALL execute cleanly on standard computing platforms without requiring specialized cloud infrastructure. *(Mandatory Requirement)*
- **NFR-007 (Automated Unit & Integration Testing)**: The project SHALL provide automated unit and integration tests executed via CTest / GoogleTest, verifying system math and pipelines. *(Mandatory Requirement)*
- **NFR-008 (Configurable Structured Logging)**: The system SHALL support configurable, structured logging to facilitate diagnostic analysis and auditability. *(Mandatory Requirement)*

---

## 11. Deployment Requirements

- **DEP-001 (Edge Deployment Model)**: The primary deployment configuration SHALL support standalone execution on local edge computing systems operating without mandatory cloud connectivity. *(Mandatory Requirement)*
- **DEP-002 (Inference Runtime Support)**: The C++ application SHALL interface with deep learning models through portable C++ inference runtimes (e.g., ONNX Runtime or LibTorch). *(Mandatory Requirement)*
- **DEP-003 (Domain Deployment Policy)**: In accordance with frozen E08 empirical evidence, the deployment runtime SHALL enforce the following model selection policy:
  - Unknown or Mixed Imagery: Deploy E08 Dual-Specialist Routed Ensemble.
  - Known RDD-Only Imagery (crack-dominant): Deploy E01 Standalone ($640\times640$).
  - Known HRP4K-Only Imagery (pothole-dominant): Deploy E07-R1 Standalone ($960\times960$). *(Mandatory Requirement)*

---

## 12. Responsible-Use Requirements

- **RAI-001 (Human-in-the-Loop Governance)**: The system SHALL serve as an advisory decision-support tool. It SHALL NOT automatically issue binding municipal construction contracts or disburse public funds without certified review and sign-off by a qualified civil engineer. *(Mandatory Requirement)*
- **RAI-002 (Privacy & PII Anonymization)**: The system SHALL NOT store or index Personally Identifiable Information (PII). Vehicle license plates or pedestrian faces captured accidentally in roadside video streams SHALL be redacted or excluded from public inspection archives. *(Mandatory Requirement)*
- **RAI-003 (Geographic & Infrastructure Bias Auditing)**: System documentation SHALL document geographical and dataset boundaries to prevent unrecognized bias when deploying across unrepresented pavement compositions. *(Mandatory Requirement)*
- **RAI-004 (Safety-Critical Operational Limits)**: The system documentation SHALL define operational boundary conditions (e.g., severe weather, snow cover, unlit night driving) where computer vision assessment is invalidated. *(Mandatory Requirement)*

---

## 13. Documentation Requirements

- **DOC-001 (System README)**: The project SHALL provide a comprehensive root `README.md` detailing project identity, architecture overview, build instructions, test commands, and quick-start guides. *(Mandatory Requirement)*
- **DOC-002 (Dataset Card)**: The project SHALL publish a formal Dataset Card documenting provenance, curation, class distributions, and split methodology. *(Mandatory Requirement)*
- **DOC-003 (Model Card)**: The project SHALL publish a formal Model Card documenting architecture specifications, training hyperparameters, evaluation metrics, and operational limitations for all deployed models. *(Mandatory Requirement)*
- **DOC-004 (Reproducibility Guide)**: The project SHALL provide a step-by-step Reproducibility Guide detailing exact environment configurations, dependency versions, random seed configurations, and commands required to reproduce all published benchmarks. *(Mandatory Requirement)*
- **DOC-005 (Technical Report)**: The project SHALL deliver an in-depth Technical Report describing the municipal engineering problem, mathematical formulations, architectural design, experimental results, and deployment recommendations. *(Mandatory Requirement)*
- **DOC-006 (User Guide)**: The project SHALL deliver an operational User Guide instructing personnel on hardware setup, CLI parameters, GUI controls, and work order interpretation. *(Mandatory Requirement)*
- **DOC-007 (Demonstration Video & Presentation)**: The project SHALL produce a demonstration video and a final presentation summarizing technical achievements and municipal impact. *(Mandatory Requirement)*

---

## 14. Acceptance Overview

Acceptance of the system is governed by the four core criteria specified in `problem.txt`:
1. **C++ Implementation**: Clean compilation under CMake, functional tensor math sandbox, verified baseline training and inference, and clean test execution.
2. **Model Breadth**: CNN plus detection/segmentation, sequence (LSTM), and generative (GAN/VAE) components, supported by saved experiments and comparative metrics.
3. **Engineering Quality**: Modular code, configurations, logging, documentation, and a reproducible test command and demonstration.
4. **Industry Readiness**: Documented frame latency, memory footprint, errors, risks, and an evidence-based deployment recommendation.

---

## 15. Frozen E08 Baseline

### 15.1 Architectural Identity
- **Specialist E01**:
  - Architecture: YOLOv8n (Ultralytics)
  - Native Resolution: $640 \times 640$ pixels
  - Checkpoint: `Project23_RoadGuard_E08_Frozen/models/e01_best.pt`
  - SHA256: `acbca4937256d3f518e3413fe0e5a0c4fa8a9bc4f8f97bfc56b96e438a95bab0`
  - Domain Role: RDD specialist (optimized for crack classes $D00, D10, D20$).
- **Specialist E07-R1**:
  - Architecture: YOLO11n (Ultralytics)
  - Native Resolution: $960 \times 960$ pixels
  - Checkpoint: `Project23_RoadGuard_E08_Frozen/models/e07_r1_best.pt`
  - SHA256: `e92a0d16b5543eab5abafeef35e973b5e5cfbf6dc0185637200424943095f51d`
  - Domain Role: HRP4K specialist (optimized for localized pothole class $D40$).

### 15.2 Inference & Routing Parameters
- **Raw Inference Policy**:
  - Confidence Threshold: $0.001$ (mandatory for unbiased candidate extraction).
  - NMS IoU Threshold: $0.70$.
  - Maximum Detections per Image: $300$.
- **Router Logic**:
  - Router Feature: $\Delta D40_{max} = \max(\text{conf}_{E07\text{-}R1}(D40)) - \max(\text{conf}_{E01}(D40))$.
  - Frozen Threshold: $\tau = 0.050$.
  - Routing Rule: Select E07-R1 detections if $\Delta D40_{max} > 0.050$; otherwise select E01 detections.
  - Default Fallback / Tie Policy: E01.

### 15.3 Locked Test Performance
Evaluated across 1,615 locked test images (715 RDD2022 India + 900 HRP4K) with 1,581 ground-truth boxes:
- **E01 Standalone**: mAP50 = 0.457526, mAP50-95 = **0.245635**
- **E07-R1 Standalone**: mAP50 = 0.364323, mAP50-95 = **0.162243**
- **E08 Routed Ensemble**: mAP50 = 0.543951, mAP50-95 = **0.292505**
- **Relative Gain**: +19.08% over E01; +80.29% over E07-R1.

### 15.4 Scientific Boundaries & Restrictions
- The E08 foundation is strictly **CLOSED**.
- No retraining of E01 or E07-R1 is permitted.
- No tuning or adjustment of the $0.050$ routing threshold is permitted.
- The raw inference confidence ($0.001$) is integral to router behavior and must not be altered. Any user-facing display threshold (e.g., $0.25$) must be applied strictly downstream of the routing decision.

---

## 16. Traceability Matrix

| Official Requirement | SRS Requirement IDs | Planned Architecture Module | Verification Method |
| :--- | :--- | :--- | :--- |
| **PE-01** (Municipal Use Case) | FR-008, FR-009, FR-012, RAI-001, DOC-005 | `severity_assessment_module`, `maintenance_priority_engine`, `reporting_module` | Stakeholder review, simulated work order generation. |
| **PE-02** (Data Curation & Splits) | DR-001, DR-002, DR-003, DR-004, DR-005, DR-006, DR-007 | `data_pipeline`, `dataset_card` | SHA256 manifest check, deduplication audit, split leakage test. |
| **PE-03** (C++ Math Sandbox) | NNF-001, NNF-002, NNF-003, NNF-004, NNF-005, NNF-006 | `tensor_sandbox` | GoogleTest numerical unit tests, finite difference gradient verification ($< 10^{-6}$). |
| **PE-04** (Neurons, MLP, Backprop) | NNF-007, NNF-008, NNF-009, NNF-010, NNF-011, NNF-012 | `neuron_module`, `mlp_module` | Synthetic non-linear convergence test, analytical vs numerical gradient comparison. |
| **PE-05** (Optimizers & Ablations) | NNF-013, NNF-014, NNF-015, NNF-016, NNF-017, NNF-018, NNF-019 | `optimizer_module`, `ablation_suite` | Convergence trajectory benchmark, ablation log verification. |
| **PE-06** (Alternative Learning Rules)| NNF-020, NNF-021, NNF-022, NNF-023, NNF-024 | `learning_rules_module` | Weight convergence test, energy minimization log. |
| **PE-07** (Main Product & ConvViz) | FR-004, FR-005, FR-006, FR-007, FR-008, FR-009, DLR-009 | `frozen_e08_adapter`, `classification_module`, `semantic_segmentation_module`, `severity_assessment_module`, `visualization_module` | End-to-end media inference execution, feature map visual export. |
| **PE-08** (Architecture Benchmark) | DLR-002, DLR-003, DLR-004, DLR-005, ER-001 | `benchmark_suite` | Multi-model comparative metrics table (mAP, latency, parameters). |
| **PE-09** (LSTM & Generative Models)| DLR-006, DLR-007, DLR-008 | `deterioration_lstm_module`, `generative_augmentation_module` | Sequence forecast MAE validation, latent projection inspection. |
| **PE-10** (Integration & Validation)| FR-011, FR-012, FR-013, ER-001 to ER-011, RAI-001 to RAI-004 | `app_core`, `eval_framework`, `reporting_module` | Automated full-suite evaluation script, edge latency/memory profile. |
| **EP-01** (Working C++ App) | FR-001, FR-002, FR-013, NFR-001, NFR-002 | `app_core`, `gui_module` | CMake build, CLI command execution, GUI interactive test. |
| **EP-02** (Reusable NN Library) | NNF-001 to NNF-024, NFR-003, NFR-007 | `libnn_fundamentals` | Automated GoogleTest suite execution, CTest reporting. |
| **EP-03** (Vision Pipeline & Weights)| DLR-001, DLR-002, DLR-003, FR-011 | `frozen_e08_adapter`, `vision_pipeline` | Cryptographic weight hash verification, parity test with PyTorch baseline. |
| **EP-04** (Advanced Models) | DLR-006, DLR-007, DLR-008 | `deterioration_lstm_module`, `generative_augmentation_module` | Checkpoint verification, generation quality audit. |
| **EP-05** (Evaluation Package) | ER-001 to ER-011 | `eval_framework` | Automated generation of comprehensive evaluation markdown/JSON report. |
| **EP-06** (Repository & Deliverables)| DOC-001 to DOC-007, NFR-002 | `docs/`, `build_system` | Document completeness audit, build system execution. |
| **MAC-01** (C++ Build & Tests) | NFR-001, NFR-002, NFR-007 | `build_system`, `testing_infrastructure` | Clean CMake build log, 100% CTest pass rate. |
| **MAC-02** (Model Breadth) | DLR-001, DLR-002, DLR-003, DLR-006, DLR-007 | `frozen_e08_adapter`, `research_models` | Multi-model evaluation manifest and artifact archive. |
| **MAC-03** (Engineering Quality) | FR-014, FR-015, FR-016, NFR-003, NFR-004 | `app_core`, `config`, `logging` | Code review against style guide, configuration and log audit. |
| **MAC-04** (Industry Readiness) | ER-004, ER-005, ER-006, ER-011, DEP-001, RAI-001 | `eval_framework`, `deployment_plan` | Hardware profiling benchmarks, formal Go/No-Go Decision Document. |

---

## 17. Assumptions and Dependencies

1. **Host Compiler Support**: Standard ISO C++20 compliant compilers (GCC 11+, Clang 13+, or MSVC 2019+). *(Design Decision)*
2. **Proposed Third-Party Libraries**: External dependencies proposed for evaluation:
   - Linear Algebra: Eigen 3.4+. *(Proposed Implementation)*
   - Computer Vision & GUI: OpenCV 4.x. *(Proposed Implementation)*
   - Deep Learning Inference: ONNX Runtime or LibTorch C++ API. *(Proposed Implementation)*
   - Unit Testing: GoogleTest. *(Proposed Implementation)*
   - Structured Logging: Configurable logging library (spdlog proposed). *(Proposed Implementation)*
   - Configuration: JSON parser (nlohmann/json proposed). *(Proposed Implementation)*
3. **Hardware Availability**: Standard x86_64 or ARM64 computing platform.
4. **Authoritative Checkpoints**: The checkpoints `e01_best.pt` and `e07_r1_best.pt` remain byte-identical to their frozen SHA256 hashes.

---

## 18. Constraints

1. **Scientific Immutability of E08**: The weights of E01 and E07-R1, the router feature $\Delta D40_{max}$, and the threshold $\tau = 0.050$ are permanently locked. No post-test optimization or retraining is permitted.
2. **Computational Constraints**: The edge system must operate efficiently within local computing resources.
3. **Execution Separation**: A strict boundary must be preserved between the offline research/training toolchains and the final native C++ production application.

---

## 19. Out of Scope / Future Work

The following items are explicitly recognized as future enhancements and are **NOT** required for Project 23 completion:
1. Dynamic real-time RTK-GPS differential base station correction (standard NMEA 0183 standalone GPS ingestion is required).
2. Direct cloud telematics streaming to external proprietary municipal ERP databases (local file-based JSON/CSV work order exports are required).
3. LiDAR 3D point cloud surface reconstruction (monocular camera vision is required).
4. Automated closed-loop robotic asphalt patching hardware control.
5. Five-year municipal capital budgeting forecasting algorithms.
