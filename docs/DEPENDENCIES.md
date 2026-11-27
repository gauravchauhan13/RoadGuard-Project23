# Project 23 Dependency Management Strategy
## Urban Pothole and Road Damage Assessment System

---

## 1. Overview and Architecture Principles

This document defines the dependency management strategy for **Project 23 (Urban Pothole and Road Damage Assessment System)** across all development phases. In strict accordance with the approved Phase 1 SRS (`docs/SRS.md`) and System Architecture (`docs/ARCHITECTURE.md`), the project maintains:
1. **Minimalist Foundations**: Phase 2 introduces zero unnecessary third-party dependencies into the build tree.
2. **Standard C++20 Primitives**: Core interfaces, logging, configuration, and data structures are implemented using standard ISO C++20 primitives.
3. **Decoupled Future Integrations**: Future heavy computational libraries (Eigen, OpenCV, ONNX Runtime) will be integrated in subsequent phases using standard CMake target-based mechanisms without contaminating the base repository structure.

---

## 2. Current Phase 2 Dependencies

Phase 2 establishes the verifiable C++20/CMake repository foundation with zero external library footprint.

| Dependency | Category | Minimum Version | Purpose | Integration Method |
| :--- | :--- | :--- | :--- | :--- |
| **ISO C++20** | Language Standard | Standard ISO C++20 | Core application, type-safe abstractions, structured logging, RAII | Direct compiler compliance (`set(CMAKE_CXX_STANDARD 20)`) |
| **CMake** | Build System | 3.20+ (Verified on 4.3.1) | Cross-platform build configuration, presets, compiler options | Root `CMakeLists.txt` and `CMakePresets.json` |
| **CTest** | Test Driver | 3.20+ | Automated test discovery, execution, and reporting | `include(CTest)` in CMake |
| **C++ Compiler** | Toolchain | MSVC 19.40+ / GCC 11+ / Clang 13+ | Compilation of C++20 targets | Native platform toolchain |

---

## 3. Planned Future Dependencies

The table below catalogs future dependencies identified during Phase 1 architecture design, their designated phases, necessity levels, and planned integration strategies.

| Library | Architectural Purpose | Target Phase & Module | Classification | Integration Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **Eigen3** | High-performance matrix mathematics, tensor contractions, SVD decomposition, and numerical linear algebra. | **Phase 3**: `tensor_sandbox` (Module 4) | **Proposed Design Decision** (Candidate linear algebra engine) | CMake `find_package(Eigen3 CONFIG)` or header-only `FetchContent` targeting official stable releases (3.4+). |
| **OpenCV** | Image loading, video decoding (H.264), frame letterbox preprocessing, visual overlay rendering, and review GUI. | **Phase 3/4**: `frozen_e08_adapter` (Module 9), `visualization_module` (Module 19), `gui_module` (Module 20) | **Proposed Design Decision** (Candidate computer vision engine) | CMake `find_package(OpenCV REQUIRED)` linking `opencv_core`, `opencv_imgproc`, `opencv_videoio`, `opencv_highgui`. |
| **ONNX Runtime (C++ API)** | High-throughput, hardware-accelerated execution of deep learning models natively in C++ on edge CPUs/GPUs. | **Phase 4**: `frozen_e08_adapter` (Module 9), `classification_module` (Module 10), `semantic_segmentation_module` (Module 11) | **Proposed Design Decision** (Candidate inference runtime) | Pre-built official binaries linked via CMake interface targets (`onnxruntime.lib` / `libonnxruntime.so`). LibTorch C++ API remains an alternative candidate. |
| **GoogleTest / GMock** | Advanced unit testing, parameterized tests, and test fixture management for tensor math and layer backpropagation. | **Phase 3**: `testing_infrastructure` (Module 21) | **Proposed Design Decision** (Candidate unit test framework) | CMake `FetchContent` fetching release `v1.14.0` or system package, integrating with CTest via `gtest_discover_tests()`. |
| **spdlog** | High-throughput asynchronous multi-threaded file and console logging. | **Phase 4**: `logging` (Module 3) | **Proposed Design Decision** (Candidate logging library; current standard library logger is functional) | Header-only target or pre-compiled library linked via CMake `find_package(spdlog CONFIG)`. |
| **nlohmann/json** | Comprehensive JSON schema validation and structured serialization of municipal work orders. | **Phase 4**: `config` (Module 2), `reporting_module` (Module 22) | **Proposed Design Decision** (Candidate JSON parser; current lightweight parser is functional) | Header-only `FetchContent` or single-header inclusion. |

---

## 4. Scientific Dependency Isolation (Frozen E08)

The existing RoadGuard E08 foundation is archived under:
`Project23_RoadGuard_E08_Frozen/`

- Contains frozen PyTorch model checkpoints: `models/e01_best.pt` and `models/e07_r1_best.pt`.
- Operates under Python / PyTorch / Ultralytics exclusively during offline research and parity verification.
- **Production Isolation**: The C++ production repository foundation (`app/`, `src/`, `include/`) contains **zero runtime dependencies on Python or PyTorch**. Any future C++ execution of E08 models will operate through standard C++ runtimes (e.g., ONNX Runtime) and must pass numerical parity validation against the frozen PyTorch reference prior to production deployment.
