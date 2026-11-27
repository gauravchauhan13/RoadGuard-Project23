# Project 23 System Architecture
## Urban Pothole and Road Damage Assessment System

---

## 1. Architectural Philosophy and System Principles

The **Project 23 System Architecture** establishes a modular, high-performance, and verifiable C++20 platform for automated road infrastructure assessment. The architecture is engineered around the following core design principles:

1. **Strict Separation of Concerns**: Foundational mathematics, neural computing primitives, deep learning vision models, municipal decision logic, and user interfaces are decoupled into independent subsystems.
2. **Clear Separation of Engineering Levels**:
   - **Mandatory Requirements**: Capabilities directly mandated by `problem.txt`.
   - **Design Decisions / Proposed Implementations**: Concrete technical selections proposed by the engineering team to satisfy mandatory requirements (explicitly labeled as **PROPOSED / NOT FROZEN**).
   - **Optional / Future Enhancements**: Capabilities that provide potential utility but are not required for Project 23 completion.
3. **Immutability of Frozen Scientific Baselines**: The RoadGuard E08 dual-specialist detection engine is integrated as an external, immutable specialist adapter. Its weights, native input resolutions, raw prediction thresholds, and routing logic are strictly isolated from application-level modifications.
4. **Hard Boundary Between Research and Production**: Offline Python/PyTorch model exploration and training remain strictly separated from the native C++20 production runtime. No PyTorch runtime dependencies exist within the final C++ deployment application.
5. **Edge Efficiency**: The architecture targets vehicle-mounted edge computers, enforcing zero-copy frame handling, efficient memory layouts, and accelerated neural inference via standard C++ runtimes.
6. **Auditable Decision Pipeline**: Every municipal work order produced by the system is traceable to its source video frame, raw detection coordinates, bounding geometry, severity rating, and calibrated GPS telemetry.

---

## 2. Architecture Diagrams

### Diagram A: System Context

```mermaid
flowchart TD
    subgraph SENSING["Field Vehicle Sensing"]
        CAM["Roof/Dash Camera<br/>(Video / Images)"]
        GPS["GNSS Receiver<br/>(NMEA Telemetry / Geotags)"]
    end

    subgraph SYSTEM["Project 23: Urban Road Damage Assessment System"]
        CORE["Core Processing Engine<br/>(C++20 / CMake)"]
    end

    subgraph STAKEHOLDERS["Municipal Decision Domain"]
        ENG["Public Works Engineer<br/>(Maintenance Work Orders)"]
        DIR["Municipal Asset Director<br/>(Network Condition & Deterioration Models)"]
        INSP["Road Safety Inspector<br/>(Inspection Progress & Alerts)"]
    end

    CAM -->|"Raw Video / Frames"| CORE
    GPS -->|"NMEA Sentences / Geotags"| CORE

    CORE -->|"Prioritized Work Orders (JSON/CSV)"| ENG
    CORE -->|"Deterioration Curves & Condition Overlays"| DIR
    CORE -->|"Visual Inspection Alerts"| INSP
```

---

### Diagram B: Complete High-Level Architecture

```mermaid
flowchart TB
    subgraph INGRESS["1. Ingress & Telemetry Layer"]
        IN_IMG["Image Ingestion"]
        IN_VID["Video Stream Decoder"]
        IN_GPS["GPS / NMEA Parser"]
    end

    subgraph CORE_INFRA["2. Core Infrastructure & Fundamentals"]
        MATH["C++ Tensor & Math Sandbox<br/>(Tensors, Broadcasting, SVD, Grad Check)"]
        NEURON["Neural Fundamentals<br/>(McCulloch-Pitts, Sigmoid, MLP)"]
        OPT["Optimizers & Ablations<br/>(Batch GD, SGD, Momentum, NAG)"]
        LRN["Alternative Learning Rules<br/>(Hebbian, Modified Hebbian, Competitive, Boltzmann/Energy)"]
        CONF["Configuration Manager"]
        LOG["Structured Logger<br/>(Proposed: spdlog)"]
    end

    subgraph PERCEPTION["3. Perception & Computer Vision Layer"]
        PRE["Preprocessing Engine"]
        E08_ADAPT["Frozen E08 Detection Adapter<br/>(E01 @ 640 + E07-R1 @ 960)"]
        CLS["Damage Classification Module<br/>(Candidate: ResNet)"]
        SEG["Semantic Segmentation Module<br/>(Candidate: U-Net / FCN)"]
        INST["Instance Geometry Analyzer<br/>(Image-Space Dimensions & Area)"]
        CONV_VIZ["2D/3D Conv Visualizer"]
    end

    subgraph ADV_ML["4. Advanced ML Subsystem"]
        LSTM_DET["LSTM Road Deterioration Model<br/>(Target & Horizon TBD upon Dataset Audit)"]
        GEN_AUG["Generative Augmentation<br/>(VAE / GAN)"]
        LAT_VIZ["Latent Space Visualizer<br/>(Candidates: t-SNE / PCA / UMAP)"]
    end

    subgraph MUNICIPAL["5. Municipal Assessment & Decision Engine"]
        SEV["Severity Assessment<br/>(ASTM D6433 Candidate Standard)"]
        PRIO["Maintenance Priority Engine<br/>(Urgency Ranking)"]
        GEO_MAP["Geospatial Defect Mapper"]
    end

    subgraph PRESENTATION["6. Presentation & Delivery Layer"]
        CLI["Command-Line Interface"]
        GUI["Lightweight Review GUI (Optional/OpenCV)"]
        REP["Automated Report Generator<br/>(Work Orders, Markdown, CSV)"]
        EVAL["Automated Evaluation Suite<br/>(mAP, IoU, Severity F1, Latency, Memory)"]
    end

    INGRESS --> PRE
    IN_GPS --> GEO_MAP

    PRE --> E08_ADAPT
    PRE --> CLS
    PRE --> SEG
    PRE --> CONV_VIZ

    E08_ADAPT --> INST
    SEG --> INST
    INST --> SEV

    SEV --> PRIO
    GEO_MAP --> PRIO
    PRIO --> LSTM_DET

    PRIO --> REP
    SEV --> GUI
    E08_ADAPT --> GUI
    CORE_INFRA -.-> PERCEPTION
    CORE_INFRA -.-> ADV_ML

    PERCEPTION --> EVAL
    ADV_ML --> EVAL
    MUNICIPAL --> EVAL
    EVAL --> REP
    CLI --> INGRESS
```

---

### Diagram C: E08 Image Inference and Confidence Routing

```mermaid
flowchart TD
    IMG["Input Road Image<br/>(Arbitrary Resolution)"]

    subgraph PREPROC["Dual Preprocessing Pipeline"]
        P640["Letterbox & Normalize<br/>Shape: (1, 3, 640, 640)"]
        P960["Letterbox & Normalize<br/>Shape: (1, 3, 960, 960)"]
    end

    subgraph INFERENCE["Parallel Frozen Specialist Inference"]
        E01["E01 Specialist (YOLOv8n)<br/>RDD Specialist<br/>Native imgsz = 640"]
        E07["E07-R1 Specialist (YOLO11n)<br/>HRP4K Pothole Specialist<br/>Native imgsz = 960"]
    end

    subgraph RAW_EXTRACTION["Raw Candidate Extraction"]
        R01["Extract Raw Candidates<br/>conf >= 0.001, IoU = 0.70, max_det = 300"]
        R07["Extract Raw Candidates<br/>conf >= 0.001, IoU = 0.70, max_det = 300"]
    end

    subgraph ROUTER["Deterministic Confidence Router"]
        MAX01["Compute max D40 Conf:<br/>E01_D40_max"]
        MAX07["Compute max D40 Conf:<br/>E07_R1_D40_max"]
        DELTA["Compute Router Metric:<br/>delta_D40_max = E07_R1_D40_max - E01_D40_max"]
        CHECK{"delta_D40_max > 0.050 ?"}
    end

    subgraph SELECTION["Output Detection Assignment"]
        SEL_E07["Select E07-R1 Detections"]
        SEL_E01["Select E01 Detections<br/>(Default / Fallback)"]
    end

    IMG --> P640
    IMG --> P960

    P640 --> E01
    P960 --> E07

    E01 --> R01
    E07 --> R07

    R01 --> MAX01
    R07 --> MAX07

    MAX01 --> DELTA
    MAX07 --> DELTA

    DELTA --> CHECK
    CHECK -->|YES| SEL_E07
    CHECK -->|NO| SEL_E01

    SEL_E07 --> OUT["Final E08 Raw Detections"]
    SEL_E01 --> OUT
```

---

### Diagram D: Complete Product Image Pipeline

```mermaid
flowchart TD
    RAW_IN["Input Media Frame"] --> EXIF["Extract Embedded GPS / Timestamp"]
    RAW_IN --> ROUTE_DET["Frozen E08 Detection Adapter"]

    ROUTE_DET --> RAW_BOXES["Raw Bounding Boxes<br/>(D00, D10, D20, D40)"]

    RAW_IN --> PATCH_GEN["Extract Bounding Patches"]
    PATCH_GEN --> CLS_NET["Patch Classifier<br/>(Candidate: ResNet)"]
    RAW_IN --> SEG_NET["Semantic Segmenter<br/>(Candidate: U-Net / FCN)"]

    RAW_BOXES --> INST_ANALYSIS["Instance Geometry Analysis<br/>(Width, Length, Aspect Ratio, Pixel Area)"]
    SEG_NET --> INST_ANALYSIS
    CLS_NET --> INST_ANALYSIS

    INST_ANALYSIS --> SEV_ENGINE["Severity Assessment Engine<br/>(ASTM D6433 Candidate Standard)"]
    EXIF --> GEO_REF["Geospatial Association Engine"]

    SEV_ENGINE --> PRIO_ENGINE["Maintenance Priority Engine"]
    GEO_REF --> PRIO_ENGINE

    PRIO_ENGINE --> WORK_ORDER["Municipal Work Order Manifest<br/>(Urgency Rank)"]
    PRIO_ENGINE --> VIZ_OVERLAY["Render Inspection Overlays"]
    VIZ_OVERLAY --> DISPLAY["CLI / GUI / Disk Export"]
```

---

### Diagram E: Video Pipeline

```mermaid
flowchart LR
    VID["Video File / Stream<br/>(Digital Video)"] --> DECODE["OpenCV / FFmpeg VideoCapture"]

    subgraph FRAME_LOOP["Per-Frame Ingestion Loop"]
        DECODE --> EXTRACT["Extract Frame [k]"]
        NMEA["GPS Log Stream"] --> SYNC["Temporal GPS Interpolator"]
        EXTRACT --> SYNC
        SYNC --> INFER["E08 Detection + Assessment"]
        INFER --> TRACK["Spatial Defect Association"]
    end

    TRACK --> ACCUM["Cluster Defects into Road Sections"]
    ACCUM --> SUMMARY["Section Maintenance Scorecard"]
    ACCUM --> ANNOT_VID["Annotated Video Writer"]
```

---

### Diagram F: Research vs. Production Separation

```mermaid
flowchart TB
    subgraph RESEARCH["RESEARCH & TRAINING ENVIRONMENT (Offline / Python / PyTorch)"]
        DS_RAW["Raw Datasets<br/>(RDD2022, HRP4K)"]
        PY_TRAIN["PyTorch / Ultralytics Training Harness"]
        EXP_SWEEP["Pre-Test Threshold Sweeps (tau = 0.050)"]
        E08_LOCK["Locked Test Evaluation & Closure"]
        EXP_EXP["Model Checkpoint Exporter"]
    end

    subgraph VALIDATION_GATE["NUMERICAL PARITY GATEWAY"]
        NUM_CHECK["Numerical Precision Assertion<br/>Max Coord Diff < 1.0px<br/>Conf Diff < 1e-3<br/>Zero Routing Divergence"]
    end

    subgraph PRODUCTION["PRODUCTION APPLICATION ENVIRONMENT (C++20 / CMake)"]
        CPP_BUILD["CMake Build System<br/>(GCC / Clang / MSVC)"]
        ORT_RT["Inference Engine (Proposed: ONNX Runtime C++)"]
        NATIVE_CORE["Native C++ Application Executable"]
        MUNI_LOGIC["Municipal Decision & Reporting Engines"]
    end

    DS_RAW --> PY_TRAIN
    PY_TRAIN --> EXP_SWEEP
    EXP_SWEEP --> E08_LOCK
    E08_LOCK --> EXP_EXP

    EXP_EXP --> NUM_CHECK
    NUM_CHECK -->|PASSED| ORT_RT

    CPP_BUILD --> NATIVE_CORE
    ORT_RT --> NATIVE_CORE
    NATIVE_CORE --> MUNI_LOGIC
```

---

### Diagram G: Evaluation Pipeline

```mermaid
flowchart TD
    DATASET["Evaluation Dataset"] --> SPLIT["Immutable Test Partition<br/>(1,615 Images, 1,581 Boxes for E08)"]

    SPLIT --> INFER_EXEC["Inference Execution Engine"]

    subgraph METRIC_ENGINES["Quantitative Metric Calculators"]
        M_MAP["Detection Evaluator<br/>(mAP50, mAP50-95, Per-Class AP)"]
        M_IOU["Segmentation Evaluator<br/>(Mean IoU)"]
        M_SEV["Severity Evaluator<br/>(F1 Score)"]
        M_GPS["Geospatial Evaluator<br/>(Horizontal Error in Meters)"]
        M_PRF["Hardware Profiler<br/>(Latency ms, FPS, Peak Memory)"]
        M_ROB["Robustness Suite<br/>(Blur, Lighting, Noise Perturbations)"]
    end

    INFER_EXEC --> M_MAP
    INFER_EXEC --> M_IOU
    INFER_EXEC --> M_SEV
    INFER_EXEC --> M_GPS
    INFER_EXEC --> M_PRF
    INFER_EXEC --> M_ROB

    M_MAP --> SYNTH["Evaluation Report Synthesizer"]
    M_IOU --> SYNTH
    M_SEV --> SYNTH
    M_GPS --> SYNTH
    M_PRF --> SYNTH
    M_ROB --> SYNTH

    SYNTH --> OUT_JSON["evaluation_summary.json"]
    SYNTH --> OUT_MD["EVALUATION_REPORT.md"]
    SYNTH --> GONO_GO["Industry Deployment Go/No-Go Recommendation"]
```

---

### Diagram H: Module Dependencies

```mermaid
graph TD
    %% Core Infrastructure
    config["2. config"]
    logging["3. logging"]
    tensor["4. tensor_sandbox"]

    %% Neural Fundamentals
    neuron["5. neuron_module"]
    mlp["6. mlp_module"]
    opt["7. optimizer_module"]
    lrn["8. learning_rules_module"]

    %% Vision & Models
    e08["9. frozen_e08_adapter"]
    cls["10. classification_module"]
    seg["11. semantic_segmentation_module"]
    inst["12. instance_analysis_module"]
    lstm["16. deterioration_lstm_module"]
    gan["17. generative_augmentation_module"]
    conv_viz["19. visualization_module"]

    %% Municipal Core
    sev["13. severity_assessment_module"]
    prio["14. maintenance_priority_engine"]
    gps["15. geospatial_module"]

    %% Delivery & Interface
    app["1. app_core"]
    gui["20. gui_module"]
    test_infra["21. testing_infrastructure"]
    rep["22. reporting_module"]
    eval["18. evaluation_framework"]

    %% Dependencies
    app --> config
    app --> logging
    app --> e08
    app --> prio
    app --> rep
    app --> gui

    tensor --> logging
    neuron --> tensor
    mlp --> neuron
    mlp --> tensor
    opt --> mlp
    lrn --> tensor

    e08 --> config
    e08 --> logging
    cls --> config
    seg --> config

    inst --> e08
    inst --> seg
    sev --> inst
    prio --> sev
    prio --> gps

    rep --> prio
    rep --> logging

    eval --> e08
    eval --> cls
    eval --> seg
    eval --> sev
    eval --> gps

    test_infra --> tensor
    test_infra --> mlp
    test_infra --> opt
    test_infra --> lrn
    test_infra --> e08
    test_infra --> sev
```

---

## 3. Detailed Module Specifications

### Module 1: Application Core (`app_core`)
- **Classification**: **MANDATORY REQUIREMENT**
- **Purpose**: Acts as the central orchestrator and application entry point, managing startup, command-line parsing, pipeline dispatch, and graceful shutdown.
- **Responsibilities**:
  - Parse CLI arguments (input paths, config flags, output dirs).
  - Initialize logging, configuration, and hardware runtimes.
  - Dispatch execution to batch image processing, video analysis, or test harnesses.
  - Coordinate lifecycle across subsystems.
- **Inputs**: Command-line arguments (`argc`, `argv`), environment variables.
- **Outputs**: Process exit status codes, operational execution summaries.
- **Dependencies**: `config`, `logging`, `frozen_e08_adapter`, `maintenance_priority_engine`, `reporting_module`.
- **Configuration**: `app_config.json` (runtime modes, device IDs).
- **Conceptual Public Interfaces**:
  ```cpp
  class ApplicationCore {
  public:
      explicit ApplicationCore(int argc, char** argv);
      int run();
      void shutdown();
  };
  ```
- **Failure Handling**: Catches top-level unhandled exceptions; writes fatal crash traces to log sinks; returns non-zero error codes.
- **Testing Strategy**: End-to-end integration tests verifying valid/invalid CLI flag combinations.
- **Mapped Requirement IDs**: FR-001, FR-002, FR-013, EP-01, MAC-01, MAC-03.
- **Implementation Status**: **PLANNED**.

---

### Module 2: Configuration (`config`)
- **Classification**: **MANDATORY REQUIREMENT**
- **Purpose**: Provides centralized, type-safe loading, validation, and retrieval of runtime configurations.
- **Responsibilities**:
  - Ingest structured configuration files (e.g., JSON/YAML).
  - Validate parameters against schemas (ranges, paths, types).
  - Provide read-only configuration access across all active modules.
- **Inputs**: Configuration file paths on disk.
- **Outputs**: Strongly-typed configuration objects.
- **Dependencies**: `logging`, JSON/YAML parser *(Proposed Implementation: nlohmann/json)*.
- **Configuration**: Path to active configuration file.
- **Conceptual Public Interfaces**:
  ```cpp
  class ConfigurationManager {
  public:
      static ConfigurationManager& instance();
      bool load(const std::filesystem::path& config_path);
      template<typename T> T get(const std::string& key_path) const;
  };
  ```
- **Failure Handling**: Rejects missing required keys with explicit schema violation exceptions; provides sensible fallback defaults for optional flags.
- **Testing Strategy**: Unit tests verifying schema parsing, boundary value acceptance, and malformed config rejection.
- **Mapped Requirement IDs**: FR-014, MAC-03.
- **Implementation Status**: **PLANNED**.

---

### Module 3: Logging (`logging`)
- **Classification**: **MANDATORY REQUIREMENT** *(spdlog is a Proposed Implementation / Not Frozen)*
- **Purpose**: Delivers structured, configurable event logging for diagnostic monitoring and post-mission auditability.
- **Responsibilities**:
  - Manage leveled logging sinks (Console, rotating file logs).
  - Format log records with timestamps, log levels, and source locations.
  - Ensure thread-safe operation.
- **Inputs**: Formatted log messages and metadata.
- **Outputs**: Console log stream, persistent disk log files.
- **Dependencies**: Proposed logging library (e.g., `spdlog` or equivalent).
- **Configuration**: Log level thresholds, max file sizes, file rotation counts.
- **Conceptual Public Interfaces**:
  ```cpp
  namespace logger {
      void init(const std::string& log_path, LogLevel level);
      void log(LogLevel level, std::string_view msg);
  }
  ```
- **Failure Handling**: Fails gracefully to standard error if disk sinks become unwritable.
- **Testing Strategy**: Unit test asserting log formatting and multi-threaded throughput.
- **Mapped Requirement IDs**: FR-015, NFR-008, MAC-03.
- **Implementation Status**: **PLANNED**.

---

### Module 4: Tensor / Math Sandbox (`tensor_sandbox`)
- **Classification**: **MANDATORY REQUIREMENT**
- **Purpose**: Provides foundational multi-dimensional tensor abstractions, linear algebra transformations, and analytical gradient validation routines implemented from first principles.
- **Responsibilities**:
  - Implement dynamic multi-dimensional tensor storage in row-major order.
  - Execute tensor broadcasting, strided reshaping, slicing, and transposition.
  - Compute matrix products (GEMM) and SVD decompositions *(Proposed Implementation: Eigen)*.
  - Provide two-sided numerical gradient checking.
- **Inputs**: Dimensions, strides, numeric buffer pointers.
- **Outputs**: Evaluated mathematical tensors, decomposed matrices ($U, \Sigma, V^T$), gradient discrepancy metrics.
- **Dependencies**: `logging`, Linear algebra library *(Proposed: Eigen3)*.
- **Configuration**: Numeric epsilon tolerances ($10^{-5}$ for gradients).
- **Conceptual Public Interfaces**:
  ```cpp
  template<typename T>
  class Tensor {
  public:
      Tensor(std::vector<size_t> shape);
      Tensor<T> broadcast_to(const std::vector<size_t>& target_shape) const;
      Tensor<T> reshape(const std::vector<size_t>& new_shape) const;
      static Tensor<T> matmul(const Tensor<T>& a, const Tensor<T>& b);
  };
  ```
- **Failure Handling**: Throws shape mismatch exceptions on incompatible broadcast or matrix multiplication dimensions.
- **Testing Strategy**: Unit tests verifying broadcasting algebra, SVD orthogonality, and gradient checks against analytical derivatives.
- **Mapped Requirement IDs**: PE-03, NNF-001, NNF-002, NNF-003, NNF-004, NNF-005, NNF-006, EP-02, MAC-01.
- **Implementation Status**: **PLANNED**.

---

### Module 5: Neuron Module (`neuron_module`)
- **Classification**: **MANDATORY REQUIREMENT**
- **Purpose**: Encapsulates atomic artificial neuron primitives and continuous non-linear activation functions with exact derivatives.
- **Responsibilities**:
  - Execute threshold logic for McCulloch-Pitts binary neurons.
  - Compute activation outputs and analytical derivatives for Sigmoid, Tanh, Step, and other activations where required.
- **Inputs**: Scalar or tensor activation inputs.
- **Outputs**: Activated values and derivative tensors.
- **Dependencies**: `tensor_sandbox`.
- **Configuration**: Neuron threshold parameters.
- **Conceptual Public Interfaces**:
  ```cpp
  class McCullochPittsNeuron {
  public:
      bool evaluate(const std::vector<bool>& inputs, const std::vector<bool>& inhibitory) const;
  };

  class ActivationFunction {
  public:
      virtual Tensor<float> forward(const Tensor<float>& z) const = 0;
      virtual Tensor<float> backward(const Tensor<float>& z) const = 0;
  };
  ```
- **Failure Handling**: Protects against numerical overflow in exponential computations.
- **Testing Strategy**: Unit tests evaluating logical truth tables and analytical derivative parity.
- **Mapped Requirement IDs**: PE-04, NNF-007, NNF-008, EP-02.
- **Implementation Status**: **PLANNED**.

---

### Module 6: MLP Module (`mlp_module`)
- **Classification**: **MANDATORY REQUIREMENT**
- **Purpose**: Implements a configurable multilayer feed-forward neural network baseline supporting forward propagation, backpropagation, and parameter tracking.
- **Responsibilities**:
  - Maintain dense weight and bias matrices across arbitrary hidden layers.
  - Execute forward activation propagation.
  - Execute reverse-mode backpropagation, calculating parameter gradients.
  - Compute loss metrics (MSE, Cross-Entropy).
- **Inputs**: Input feature tensors, target label tensors.
- **Outputs**: Prediction logits/probabilities, layer-wise parameter gradient tensors.
- **Dependencies**: `tensor_sandbox`, `neuron_module`.
- **Configuration**: Layer dimension vector, activation types, loss function type.
- **Conceptual Public Interfaces**:
  ```cpp
  class MultiLayerPerceptron {
  public:
      explicit MultiLayerPerceptron(const std::vector<size_t>& layer_dims);
      Tensor<float> forward(const Tensor<float>& x);
      void backward(const Tensor<float>& y_true);
      void set_weights(const std::vector<Tensor<float>>& weights);
  };
  ```
- **Failure Handling**: Validates input batch dimensions; throws exceptions on target dimension mismatches.
- **Testing Strategy**: Verification of convergence on non-linear benchmarks (XOR) and gradient check validation.
- **Mapped Requirement IDs**: PE-04, NNF-009, NNF-010, NNF-011, NNF-012, EP-02, MAC-01.
- **Implementation Status**: **PLANNED**.

---

### Module 7: Optimizer Module (`optimizer_module`)
- **Classification**: **MANDATORY REQUIREMENT**
- **Purpose**: Provides first-principles parameter optimization algorithms and training ablation harnesses.
- **Responsibilities**:
  - Implement parameter update equations for Batch GD, SGD, Momentum, and Nesterov Accelerated Gradient (NAG).
  - Manage velocity vectors and momentum damping.
  - Support learning rate schedules, weight decay ($L_2$), and regularizations.
  - Execute automated ablation sweeps across optimizers and initializations.
- **Inputs**: Learnable parameters, gradient tensors, hyperparameter settings.
- **Outputs**: Updated parameter tensors, ablation convergence histories.
- **Dependencies**: `mlp_module`, `tensor_sandbox`.
- **Configuration**: Learning rate $\eta$, momentum $\gamma$, decay $\lambda$, batch size.
- **Conceptual Public Interfaces**:
  ```cpp
  class Optimizer {
  public:
      virtual void step(std::vector<Tensor<float>>& params, const std::vector<Tensor<float>>& grads) = 0;
  };
  class NesterovOptimizer : public Optimizer { /* ... */ };
  ```
- **Failure Handling**: Detects NaN or Inf values in parameter updates; halts step on gradient explosion.
- **Testing Strategy**: Convergence rate comparison across standard convex test functions.
- **Mapped Requirement IDs**: PE-05, NNF-013, NNF-014, NNF-015, NNF-016, NNF-017, NNF-018, NNF-019, EP-02.
- **Implementation Status**: **PLANNED**.

---

### Module 8: Learning Rules Module (`learning_rules_module`)
- **Classification**: **MANDATORY REQUIREMENT** *(Oja's rule, Hopfield, and Boltzmann machine are Design Decisions / Candidate Implementations)*
- **Purpose**: Demonstrates non-gradient, associative, and energy-based learning mechanisms.
- **Responsibilities**:
  - Implement classical Hebbian learning demonstration.
  - Implement a documented modified Hebbian learning demonstration ensuring stable bounded weight convergence *(Oja's rule is a Candidate Implementation)*.
  - Implement competitive learning demonstration.
  - Implement error-correction learning demonstration.
  - Implement a compact Boltzmann-learning or energy-based experiment for conceptual comparison *(Hopfield network or Boltzmann machine are Candidate Implementations)*.
- **Inputs**: Input pattern vectors.
- **Outputs**: Stabilized weight vectors, clustered prototypes, recalled patterns or state configurations.
- **Dependencies**: `tensor_sandbox`.
- **Configuration**: Learning rates, energy iteration limits.
- **Conceptual Public Interfaces**:
  ```cpp
  class ModifiedHebbianNeuron {
  public:
      void update(const Tensor<float>& x, float eta);
      Tensor<float> weights() const;
  };
  class EnergyBasedModel {
  public:
      void train(const std::vector<Tensor<int>>& patterns);
      Tensor<int> recall(Tensor<int> noisy_pattern);
      float compute_energy(const Tensor<int>& state) const;
  };
  ```
- **Failure Handling**: Limits maximum iterations during energy minimization loops.
- **Testing Strategy**: Bounded weight norm verification for modified Hebbian; energy descent logging for energy model.
- **Mapped Requirement IDs**: PE-06, NNF-020, NNF-021, NNF-022, NNF-023, NNF-024.
- **Implementation Status**: **PLANNED**.

---

### Module 9: Frozen E08 Detection Adapter (`frozen_e08_adapter`)
- **Classification**: **MANDATORY REQUIREMENT**
- **Purpose**: Encapsulates the immutable RoadGuard E08 dual-specialist detection system, strictly preserving the frozen inference policy and routing rule.
- **Responsibilities**:
  - Ingest preprocessed road images.
  - Preprocess inputs into parallel specialist branches ($640\times640$ for E01, $960\times960$ for E07-R1).
  - Execute inference via portable C++ runtime *(Proposed: ONNX Runtime C++ API)*.
  - Extract raw prediction candidates at confidence threshold $0.001$, NMS IoU $0.70$, and max detections $300$.
  - Evaluate router metric $\Delta D40_{max} = \text{conf}_{E07\text{-}R1}(D40)_{max} - \text{conf}_{E01}(D40)_{max}$.
  - Apply frozen routing rule: select E07-R1 if $\Delta D40_{max} > 0.050$; otherwise select E01.
  - Output selected specialist detections.
- **Inputs**: Preprocessed image tensors.
- **Outputs**: List of detected bounding boxes, class indices ($0\dots3$), and confidence scores.
- **Dependencies**: `config`, `logging`, C++ inference runtime *(Proposed: ONNX Runtime / LibTorch)*.
- **Configuration**:
  - `e01_imgsz`: 640
  - `e07_r1_imgsz`: 960
  - `raw_confidence`: 0.001
  - `nms_iou`: 0.70
  - `max_det`: 300
  - `router_threshold`: 0.050
  - `tie_policy`: "E01"
- **Conceptual Public Interfaces**:
  ```cpp
  struct Detection {
      int class_id;
      float confidence;
      float xmin, ymin, xmax, ymax;
  };

  struct E08InferenceResult {
      std::string selected_specialist;
      float delta_d40_max;
      std::vector<Detection> detections;
  };

  class FrozenE08Adapter {
  public:
      explicit FrozenE08Adapter(const std::filesystem::path& model_dir);
      E08InferenceResult infer(const cv::Mat& image);
  };
  ```
- **Failure Handling**: Rejects corrupt checkpoint files that fail cryptographic hash verification; reports runtime inference errors.
- **Testing Strategy**: Cryptographic hash audit against `SHA256SUMS.json`; numerical parity test against PyTorch locked test outputs.
- **Mapped Requirement IDs**: PE-07, DLR-001, ER-001, EP-03, MAC-02.
- **Implementation Status**: **EXISTING FROZEN COMPONENT** (Weights and configuration locked; C++ runtime adapter is PLANNED).

---

### Module 10: Classification Module (`classification_module`)
- **Classification**: **MANDATORY REQUIREMENT** *(ResNet and GoogLeNet are Candidate Architectures)*
- **Purpose**: Provides image-level and patch-level damage categorization and architecture benchmarking.
- **Responsibilities**:
  - Ingest cropped road defect regions or full road frames.
  - Execute convolutional classification inference.
  - Output multi-class probability distributions across distress categories.
- **Inputs**: Image crops / frames.
- **Outputs**: Predicted distress classes with confidence probabilities.
- **Dependencies**: `config`, `logging`.
- **Configuration**: Input crop sizes, normalization parameters.
- **Conceptual Public Interfaces**:
  ```cpp
  class RoadClassificationEngine {
  public:
      ClassificationResult classify_patch(const cv::Mat& patch);
  };
  ```
- **Failure Handling**: Handles empty or corrupted crops safely.
- **Testing Strategy**: Evaluation of top-1 accuracy on labeled patch test splits.
- **Mapped Requirement IDs**: PE-07, PE-08, DLR-002, DLR-005.
- **Implementation Status**: **PLANNED**.

---

### Module 11: Semantic Segmentation Module (`semantic_segmentation_module`)
- **Classification**: **MANDATORY REQUIREMENT** *(U-Net, FCN, DeepLab are Candidate Architectures / Not Frozen)*
- **Purpose**: Performs pixel-level delineation of road defects, separating damaged asphalt from intact surfaces.
- **Responsibilities**:
  - Ingest normalized road images.
  - Execute semantic segmentation inference.
  - Output dense pixel-level class probability masks.
  - Compute Mean IoU.
- **Inputs**: Input image tensor.
- **Outputs**: Pixel mask array $[H, W]$ where each element denotes defect class.
- **Dependencies**: `config`, `logging`.
- **Configuration**: Segmentation threshold, output resolution.
- **Conceptual Public Interfaces**:
  ```cpp
  class SemanticSegmentationEngine {
  public:
      cv::Mat segment(const cv::Mat& image);
      float compute_iou(const cv::Mat& pred_mask, const cv::Mat& gt_mask);
  };
  ```
- **Failure Handling**: Returns empty mask if input tensor contains invalid dimensions.
- **Testing Strategy**: Benchmark test evaluating mIoU against ground-truth segmentation masks.
- **Mapped Requirement IDs**: PE-07, PE-08, DLR-003, ER-002, MAC-02.
- **Implementation Status**: **PLANNED**.

---

### Module 12: Instance Analysis Module (`instance_analysis_module`)
- **Classification**: **MANDATORY REQUIREMENT for Image Space** *(Physical area in $m^2$ is an Optional / Calibration-Dependent Enhancement)*
- **Purpose**: Extracts structural and geometric metrics for individual detected defect instances in image space.
- **Responsibilities**:
  - Extract connected components and contours from segmentation masks and bounding boxes.
  - Calculate major axis length, minor axis length, orientation, aspect ratio, and pixel area.
  - Optionally calculate real-world physical area ($m^2$) if extrinsic/intrinsic camera calibration parameters are supplied.
- **Inputs**: Bounding boxes, segmentation masks, optional camera calibration parameters.
- **Outputs**: Struct containing geometric properties per defect instance.
- **Dependencies**: `semantic_segmentation_module`, `frozen_e08_adapter`.
- **Configuration**: Calibration flags, aspect ratio thresholds.
- **Conceptual Public Interfaces**:
  ```cpp
  struct DefectGeometry {
      float pixel_area;
      float bounding_width;
      float bounding_height;
      float aspect_ratio;
      std::optional<float> physical_area_m2; // Optional, calibration-dependent
  };

  class InstanceAnalyzer {
  public:
      DefectGeometry analyze(const Detection& det, const cv::Mat& mask, const std::optional<CameraCalib>& calib = std::nullopt);
  };
  ```
- **Failure Handling**: Defaults to image-space measurements when calibration is unavailable.
- **Testing Strategy**: Unit test with synthetic shapes of known analytical geometric dimensions.
- **Mapped Requirement IDs**: PE-07, FR-007, DLR-004.
- **Implementation Status**: **PLANNED**.

---

### Module 13: Severity Assessment Module (`severity_assessment_module`)
- **Classification**: **MANDATORY REQUIREMENT** *(ASTM D6433 is a Potential Domain Standard to evaluate during design)*
- **Purpose**: Translates defect characteristics, dimensions, and classes into standardized pavement condition distress severity ratings.
- **Responsibilities**:
  - Evaluate defect dimensions and classes to assign discrete severity levels (e.g., Low, Medium, High or numeric index).
  - Provide configurable severity thresholds for potholes and linear cracking distresses.
- **Inputs**: `Detection` objects, `DefectGeometry` objects.
- **Outputs**: Discrete severity rating (`SeverityLevel::LOW`, `MEDIUM`, `HIGH`) or continuous severity score.
- **Dependencies**: `instance_analysis_module`.
- **Configuration**: Severity threshold lookup tables.
- **Conceptual Public Interfaces**:
  ```cpp
  enum class SeverityLevel { LOW, MEDIUM, HIGH };

  class SeverityAssessmentEngine {
  public:
      SeverityLevel evaluate(int class_id, const DefectGeometry& geom);
  };
  ```
- **Failure Handling**: Defaults to conservative higher severity rating if measurements exhibit high uncertainty.
- **Testing Strategy**: Unit test verifying severity assignments against reference engineering test cases.
- **Mapped Requirement IDs**: PE-07, FR-008, ER-003.
- **Implementation Status**: **PLANNED**.

---

### Module 14: Maintenance Priority Engine (`maintenance_priority_engine`)
- **Classification**: **MANDATORY REQUIREMENT**
- **Purpose**: Ranks detected defects and road sections into an actionable municipal maintenance priority queue.
- **Responsibilities**:
  - Compute composite maintenance urgency scores based on defect severity, defect frequency/density, and road operational context.
  - Sort work orders into an optimal dispatch priority queue.
- **Inputs**: Severity ratings, road operational classifications, spatial defect density.
- **Outputs**: Ordered work order queue with priority rankings.
- **Dependencies**: `severity_assessment_module`, `geospatial_module`.
- **Configuration**: Weighting coefficients, road priority factors.
- **Conceptual Public Interfaces**:
  ```cpp
  struct WorkOrder {
      uint64_t id;
      float urgency_score;
      SeverityLevel severity;
      GPSCoordinate location;
      std::string recommended_action;
  };

  class MaintenancePriorityEngine {
  public:
      std::vector<WorkOrder> prioritize(const std::vector<AssessedDefect>& defects);
  };
  ```
- **Failure Handling**: Assigns default risk factors when road operational metadata is unavailable.
- **Testing Strategy**: Assertion that severe hazards rank above cosmetic fissures under identical road contexts.
- **Mapped Requirement IDs**: PE-07, FR-009.
- **Implementation Status**: **PLANNED**.

---

### Module 15: GPS / Geospatial Module (`geospatial_module`)
- **Classification**: **MANDATORY REQUIREMENT**
- **Purpose**: Parses, validates, and synchronizes geospatial telemetry with inspection media.
- **Responsibilities**:
  - Ingest EXIF geotags from still imagery.
  - Parse NMEA 0183 sentences ($GPRMC, GPGGA$) from GPS logs.
  - Interpolate coordinates for video frames across GPS sample intervals.
  - Validate checksums and filter anomalous telemetry spikes.
- **Inputs**: Image EXIF metadata, GPS text streams, frame timestamps.
- **Outputs**: Calibrated GPS coordinates (Latitude, Longitude, Altitude).
- **Dependencies**: `logging`.
- **Configuration**: Max acceptable satellite dilution of precision.
- **Conceptual Public Interfaces**:
  ```cpp
  struct GPSCoordinate {
      double latitude;
      double longitude;
      double altitude;
      uint64_t timestamp_ms;
  };

  class GeospatialEngine {
  public:
      bool parse_nmea_sentence(std::string_view sentence, GPSCoordinate& out_coord);
      GPSCoordinate interpolate_coordinate(uint64_t frame_timestamp_ms);
  };
  ```
- **Failure Handling**: Drops corrupt sentences with invalid checksums; flags frames with missing GPS lock.
- **Testing Strategy**: Unit tests feeding valid and deliberately corrupted GPS sentences.
- **Mapped Requirement IDs**: FR-003, ER-004.
- **Implementation Status**: **PLANNED**.

---

### Module 16: LSTM Deterioration Module (`deterioration_lstm_module`)
- **Classification**: **MANDATORY REQUIREMENT** *(Target variable, horizon, and sequence structure remain TBD until temporal dataset is audited; PCI is a Candidate Target)*
- **Purpose**: Forecasts future pavement deterioration trajectories over temporal inspection sequences using an LSTM network.
- **Responsibilities**:
  - Ingest sequential historical road condition features.
  - Execute multi-layer LSTM forward passes.
  - Project future condition trajectories over a defined forecast horizon.
- **Inputs**: Sequential temporal feature tensor.
- **Outputs**: Forecasted condition trajectory vector.
- **Dependencies**: `tensor_sandbox`.
- **Configuration**: Sequence lengths, hidden state dimensions.
- **Conceptual Public Interfaces**:
  ```cpp
  class PavementDeteriorationLSTM {
  public:
      std::vector<float> forecast_deterioration(const std::vector<float>& history, size_t horizon);
  };
  ```
- **Failure Handling**: Checks for non-physical condition recovery in the absence of recorded repairs.
- **Testing Strategy**: MAE evaluation against sequential test records.
- **Mapped Requirement IDs**: PE-09, FR-010, DLR-006, EP-04, MAC-02.
- **Implementation Status**: **PLANNED**.

---

### Module 17: Generative Augmentation Module (`generative_augmentation_module`)
- **Classification**: **MANDATORY REQUIREMENT** *(t-SNE, PCA, UMAP are Candidate Visualization Techniques)*
- **Purpose**: Synthesizes realistic synthetic road defect patches and provides latent manifold representations.
- **Responsibilities**:
  - Implement Variational Autoencoder (VAE) or Generative Adversarial Network (GAN) architectures.
  - Generate synthetic samples for underrepresented distress classes.
  - Export latent space coordinates for visualization.
- **Inputs**: Random noise / latent vectors $z \sim \mathcal{N}(0, I)$.
- **Outputs**: Synthetic image patches, latent embeddings.
- **Dependencies**: `tensor_sandbox`.
- **Configuration**: Latent space dimension.
- **Conceptual Public Interfaces**:
  ```cpp
  class GenerativeDefectAugmenter {
  public:
      cv::Mat generate_sample(int class_id);
      std::vector<float> encode_latent(const cv::Mat& patch);
  };
  ```
- **Failure Handling**: Checks generated images for mode collapse or numeric infinities.
- **Testing Strategy**: Verification of non-trivial image variance and successful latent cluster separation.
- **Mapped Requirement IDs**: PE-09, DLR-007, DLR-008, EP-04, MAC-02.
- **Implementation Status**: **PLANNED**.

---

### Module 18: Evaluation Framework (`evaluation_framework`)
- **Classification**: **MANDATORY REQUIREMENT**
- **Purpose**: Computes comprehensive, reproducible scientific evaluation metrics across detection, segmentation, severity, geospatial, and hardware performance dimensions.
- **Responsibilities**:
  - Compute mAP50, mAP50-95, and per-class AP.
  - Compute Mean IoU for segmentation.
  - Compute $F_1$ scores for severity ratings.
  - Benchmark inference latency (ms), frame throughput (FPS), and peak memory.
  - Execute robustness stress tests (blur, lighting, noise).
  - Synthesize findings into the formal Go/No-Go Industry Deployment Recommendation.
- **Inputs**: Ground-truth annotation files, model prediction files, hardware profile timers.
- **Outputs**: Structured evaluation JSON, Markdown performance tables, confusion matrices.
- **Dependencies**: `frozen_e08_adapter`, `logging`, `config`.
- **Configuration**: Evaluation IoU thresholds, target latency thresholds.
- **Conceptual Public Interfaces**:
  ```cpp
  class EvaluationFramework {
  public:
      EvaluationReport evaluate_detection(const std::filesystem::path& gt_path, const std::filesystem::path& pred_path);
      HardwareProfile profile_hardware(const std::function<void()>& infer_func, size_t warmups, size_t runs);
  };
  ```
- **Failure Handling**: Detects missing ground-truth keys; logs un-evaluated classes cleanly.
- **Testing Strategy**: Verification against frozen locked test baseline values ($0.292505$ mAP50-95 for E08).
- **Mapped Requirement IDs**: PE-10, ER-001 through ER-011, EP-05, MAC-04.
- **Implementation Status**: **PARTIALLY SATISFIED** (Detection evaluation complete; segmentation, severity, latency, and robustness evaluators PLANNED).

---

### Module 19: Visualization Module (`visualization_module`)
- **Classification**: **MANDATORY REQUIREMENT**
- **Purpose**: Generates visual diagnostic artifacts, feature activation maps, inspection overlays, and latent manifold plots.
- **Responsibilities**:
  - Render color-coded bounding boxes, class labels, and confidence tags onto road imagery.
  - Extract and visualize intermediate 2D/3D convolutional feature activations.
  - Generate visual representations of latent embeddings.
- **Inputs**: Media frames, detection structs, layer activation tensors.
- **Outputs**: Rendered PNG images and annotated video frames.
- **Dependencies**: `OpenCV` *(Proposed Implementation)*.
- **Configuration**: Bounding box line thickness, font scale, color palette per class.
- **Conceptual Public Interfaces**:
  ```cpp
  class Visualizer {
  public:
      static cv::Mat draw_detections(const cv::Mat& frame, const std::vector<Detection>& detections);
      static void export_feature_maps(const Tensor<float>& activations, const std::string& out_prefix);
  };
  ```
- **Failure Handling**: Handles out-of-bound box coordinates by clamping to image dimensions.
- **Testing Strategy**: Visual inspection and automated validation of exported non-blank image files.
- **Mapped Requirement IDs**: PE-07, DLR-008, DLR-009, FR-011, EP-03.
- **Implementation Status**: **PLANNED**.

---

### Module 20: CLI / Lightweight GUI (`gui_module`)
- **Classification**: **MANDATORY REQUIREMENT**
- **Purpose**: Provides operational user interfaces for command-line operation and optional inspection reviews.
- **Responsibilities**:
  - CLI: Provide command parsing, progress indicators, batch directory processing, and headless operation.
  - GUI: Provide lightweight window displaying frame playback, bounding overlays, and inspection review.
- **Inputs**: User input, processed frame stream.
- **Outputs**: Terminal output, visual window display.
- **Dependencies**: `app_core`, GUI library *(Proposed: OpenCV highgui)*.
- **Configuration**: Window resolution, playback speed (FPS).
- **Conceptual Public Interfaces**:
  ```cpp
  class InspectionReviewGUI {
  public:
      void show_frame(const cv::Mat& annotated_frame, const E08InferenceResult& result);
      bool poll_events();
  };
  ```
- **Failure Handling**: Automatically suppresses GUI initialization in headless server environments.
- **Testing Strategy**: Interactive verification and automated headless CLI execution tests.
- **Mapped Requirement IDs**: FR-013, EP-01.
- **Implementation Status**: **PLANNED**.

---

### Module 21: Testing Infrastructure (`testing_infrastructure`)
- **Classification**: **MANDATORY REQUIREMENT**
- **Purpose**: Implements automated unit, integration, regression, and mathematical tests.
- **Responsibilities**:
  - House test fixtures covering mathematical, neural, and pipeline components.
  - Provide automated assertions for tensor algebra, gradient checking, and model inference parity.
  - Integrate with CTest for unified test reporting.
- **Inputs**: Test datasets, compiled library targets.
- **Outputs**: CTest execution logs, XML/JSON test reports.
- **Dependencies**: Testing framework *(Proposed: GoogleTest)*, `CTest`.
- **Configuration**: Test timeouts, tolerance thresholds.
- **Conceptual Public Interfaces**:
  ```cpp
  TEST(TensorMathTest, BroadcastingEquivalence);
  TEST(E08AdapterTest, CheckpointHashParity);
  ```
- **Failure Handling**: Captures assertion failures with line numbers and expected vs. actual values.
- **Testing Strategy**: 100% CTest pass rate required for build sign-off.
- **Mapped Requirement IDs**: MAC-01, NFR-007.
- **Implementation Status**: **PLANNED**.

---

### Module 22: Evidence / Report Generation (`reporting_module`)
- **Classification**: **MANDATORY REQUIREMENT**
- **Purpose**: Synthesizes inspection findings into formal, auditable municipal engineering work orders and executive summaries.
- **Responsibilities**:
  - Generate machine-readable JSON work order manifests.
  - Generate tabular CSV logs detailing defect coordinates and urgency scores.
  - Generate summary Markdown/HTML reports with embedded imagery and responsible-use disclaimers.
- **Inputs**: `std::vector<WorkOrder>`, system configuration, execution metadata.
- **Outputs**: Work order files (JSON, CSV, Markdown).
- **Dependencies**: `maintenance_priority_engine`, `logging`.
- **Configuration**: Report output directory.
- **Conceptual Public Interfaces**:
  ```cpp
  class ReportGenerator {
  public:
      static void export_work_orders(const std::vector<WorkOrder>& orders, const std::filesystem::path& out_dir);
  };
  ```
- **Failure Handling**: Ensures atomic file writing to prevent partial/corrupted reports if interrupted.
- **Testing Strategy**: Automated schema validation and file integrity checks.
- **Mapped Requirement IDs**: FR-012, RAI-001, DOC-005.
- **Implementation Status**: **PLANNED**.

---

## 4. E08 Integration Details

The RoadGuard E08 foundation is incorporated into the architecture under strict scientific preservation rules:

### 4.1 Frozen Configuration Parameters
The architecture mandates that the runtime values defined in `config/e08_frozen_config.json` remain immutable:
- **E01 Input Resolution**: $640 \times 640$ pixels.
- **E07-R1 Input Resolution**: $960 \times 960$ pixels.
- **Raw Inference Confidence Threshold**: $0.001$.
- **Non-Maximum Suppression (NMS) IoU**: $0.70$.
- **Maximum Detections per Specialist**: $300$.
- **Router Feature**: $\Delta D40_{max} = \text{conf}_{E07\text{-}R1}(D40)_{max} - \text{conf}_{E01}(D40)_{max}$.
- **Frozen Routing Threshold**: $\tau = 0.050$.
- **Routing Decision Rule**:
  $$\text{Selected Specialist} = \begin{cases} \text{E07-R1}, & \text{if } \Delta D40_{max} > 0.050 \\ \text{E01}, & \text{otherwise} \end{cases}$$
- **Tie-Breaker / Fallback Policy**: E01.

### 4.2 Raw Confidence vs. Display Threshold Separation
A critical architectural boundary is enforced between **routing candidate extraction** and **user presentation**:
1. **Raw Routing Extraction**: The raw confidence threshold of $0.001$ is mathematically essential to the E08 decision rule. It ensures that subtle background pothole activations in both models are captured to evaluate the true confidence differential $\Delta D40_{max}$. Modifying this threshold will invalidate the empirical router performance proven on the locked test set.
2. **Display & Work Order Threshold**: Presenting detections with $0.001$ confidence to municipal inspectors would result in severe false-positive clutter. Therefore, the architecture enforces a downstream **Display Confidence Threshold** (configurable, default $0.250$) applied **strictly after** the specialist routing decision is locked.
3. **Architectural Guarantee**: Under no circumstances shall the display threshold filter candidates prior to the evaluation of $\Delta D40_{max}$.


---

## 11. Authoritative Final Implementation Architecture (Phase 10B.1 / Release Candidate)

### 11.1 End-to-End Operational Pipeline Flow

The final production implementation of RoadGuard executes the following deterministic dataflow:

```text
       +-------------------------------------------------------+
       |             Ingress: Road Image or Video Stream        |
       +-------------------------------------------------------+
                                  |
                                  v
       +-------------------------------------------------------+
       |   Frame Extraction & Letterbox Normalization (NCHW)   |
       +-------------------------------------------------------+
                                  |
                                  v
       +-------------------------------------------------------+
       |           E08 Dual-Specialist Detection Stage         |
       |  E01 (YOLOv8n @ 640x640) + E07-R1 (YOLO11n @ 960x960)  |
       |         Routing Policy: Delta D40_max > 0.050         |
       +-------------------------------------------------------+
                                  |
                                  v
       +-------------------------------------------------------+
       |     Spatial Duplicate Consolidation & Suppression     |
       |       (IoU >= 0.50 & Geometric Containment >= 0.70)   |
       +-------------------------------------------------------+
                                  |
                                  v
       +-------------------------------------------------------+
       |     P23-CLS-02 GoogLeNet Secondary Classification     |
       |  (Active ONNX Inference on letterboxed 224x224 crops) |
       |   Refines D00, D10, D20, D40 & Prunes False Positives |
       +-------------------------------------------------------+
                                  |
                                  v
       +-------------------------------------------------------+
       |          Secondary Segmentation & Boundary Gate       |
       |  Crack Distress (D00/D10/D20) -> P23-SEG-01 U-Net ONNX|
       |  Potholes (D40) -> N/A (Geometric Cavity Area Proxy)  |
       +-------------------------------------------------------+
                                  |
                                  v
       +-------------------------------------------------------+
       |         Deterministic Severity & Urgency Engine       |
       |    Severity Score [0, 100] + Municipal Urgency Rank   |
       |     (Critical / High / Medium / Low Work Orders)      |
       +-------------------------------------------------------+
                                  |
                                  v
       +-------------------------------------------------------+
       |      Temporal Tracking & Inter-Frame Deduplication    |
       |    (IoU >= 0.30 Track Matching Across Frame Window)   |
       |        Consolidates Multi-Frame Observations          |
       +-------------------------------------------------------+
                                  |
                                  v
       +-------------------------------------------------------+
       |     Geospatial Synchronization & NMEA GPS Parser      |
       |    (Temporal Delta < 0.1s Linear Geotag Interpolation)|
       |         Graceful No-GPS Visual-Only Fallback          |
       +-------------------------------------------------------+
                                  |
                                  v
       +-------------------------------------------------------+
       |         Local SQLite Persistence & Audit Store        |
       |     (sessions, damage_events, raw observations)       |
       +-------------------------------------------------------+
                                  |
                                  v
       +-------------------------------------------------------+
       |            Delivery & Presentation Layer              |
       |  - Web Operations Dashboard (FastAPI / Leaflet.js)    |
       |  - Annotated H.264/MP4 Video Transcoding & Playback   |
       |  - Municipal Work Order Reports (JSON & CSV Formats)  |
       |  - High-Resolution Annotated Still Images             |
       +-------------------------------------------------------+
```

### 11.2 Architectural Governance Boundaries

1. **LSTM Historical Sequence Boundary**:
   - The recurrent LSTM module (`src/sequence/deterioration_lstm.cpp`) is engineered specifically for multi-month / multi-year infrastructure degradation forecasting.
   - It is strictly quarantined from real-time high-frequency video frames. It executes only when authentic longitudinal sequence records are supplied.
2. **VAE Generative Augmentation Boundary**:
   - The Convolutional VAE module (`src/generative/vae.cpp`) serves exclusively as an offline augmentation and latent-space research exploration tool.
   - Synthetic VAE images are strictly isolated and never introduced into production inference or benchmark test sets.
3. **Segmentation Scientific Boundary**:
   - P23-SEG-01 U-Net was trained on DeepCrack crack masks. It is rigorously validated for crack-like distresses ($D00, D10, D20$).
   - Pothole cavities ($D40$) report `N/A (Pothole Cavity)` in the UI and utilize bounding-box geometric area as a physical proxy, preventing unscientific zero-mask reporting.
4. **Offline Autonomy Boundary**:
   - All ONNX models run locally on CPU via ONNX Runtime. The application operates with zero external network access, satisfying complete municipal data sovereignty.
