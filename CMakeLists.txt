cmake_minimum_required(VERSION 3.20)

project(Project23_RoadGuard
    VERSION 0.2.0
    DESCRIPTION "Urban Pothole and Road Damage Assessment System"
    LANGUAGES CXX
)

# Enforce ISO C++20 Standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Ensure Debug and Release are standard options
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the build type (Debug, Release, RelWithDebInfo, MinSizeRel)" FORCE)
endif()

# Include Compiler Warnings and Options
include(cmake/ProjectOptions.cmake)

# Reusable Core Library (Including Neural Network Fundamentals)
add_library(roadguard_core
    src/core/version.cpp
    src/config/config.cpp
    src/logging/logger.cpp
    src/fundamentals/tensor.cpp
    src/fundamentals/svd.cpp
    src/fundamentals/gradient_check.cpp
    src/fundamentals/math_visualization.cpp
    src/fundamentals/activation.cpp
    src/fundamentals/activation_comparison.cpp
    src/fundamentals/neuron.cpp
    src/fundamentals/dense_layer.cpp
    src/fundamentals/loss.cpp
    src/fundamentals/mlp.cpp
    src/fundamentals/parameters.cpp
    src/fundamentals/nn_visualization.cpp
    src/fundamentals/optimizer.cpp
    src/fundamentals/initialization.cpp
    src/fundamentals/dataset.cpp
    src/fundamentals/regularization.cpp
    src/fundamentals/augmentation.cpp
    src/fundamentals/training.cpp
    src/fundamentals/phase6_visualization.cpp
    src/fundamentals/hebbian.cpp
    src/fundamentals/competitive.cpp
    src/fundamentals/error_correction.cpp
    src/fundamentals/energy_model.cpp
    src/fundamentals/phase7_visualization.cpp
    src/fundamentals/convolution.cpp
    src/fundamentals/instance_analysis.cpp
    src/fundamentals/phase8_visualization.cpp
    src/sequence/lstm_cell.cpp
    src/sequence/deterioration_lstm.cpp
    src/generative/vae.cpp
    src/generative/latent_visualizer.cpp
    src/vision/onnx_runtime_engine.cpp
    src/vision/image_io.cpp
    src/vision/e08_detection_adapter.cpp
    src/vision/classification_adapter.cpp
    src/vision/segmentation_adapter.cpp
    src/severity/severity_engine.cpp
    src/severity/urgency_engine.cpp
    src/evaluation/report_exporter.cpp
    src/vision/pipeline.cpp
    src/geospatial/gps_telemetry.cpp
    src/vision/temporal_tracker.cpp
)

target_include_directories(roadguard_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/include>
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(roadguard_core
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/lib/onnxruntime.lib
)

roadguard_apply_compiler_warnings(roadguard_core)

# Main Application Executable
add_executable(roadguard_app
    app/main.cpp
)

target_link_libraries(roadguard_app
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(roadguard_app)

if(WIN32)
    add_custom_command(TARGET roadguard_app POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime/bin/onnxruntime.dll"
            "$<TARGET_FILE_DIR:roadguard_app>"
    )
endif()

# Phase 4 Mathematical & Tensor Sandbox Demonstration Executable
add_executable(roadguard_math_demo
    app/math_demo.cpp
)

target_link_libraries(roadguard_math_demo
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(roadguard_math_demo)

# Phase 5 Neural Network Fundamentals Demonstration Executable
add_executable(roadguard_nn_demo
    app/nn_demo.cpp
)

target_link_libraries(roadguard_nn_demo
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(roadguard_nn_demo)

# Phase 6 Optimization and Ablations Demonstration Executable
add_executable(roadguard_training_demo
    app/training_demo.cpp
)

target_link_libraries(roadguard_training_demo
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(roadguard_training_demo)

# Phase 7 Learning Rules Demonstration Executable
add_executable(roadguard_learning_demo
    app/learning_demo.cpp
)

target_link_libraries(roadguard_learning_demo
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(roadguard_learning_demo)

# Phase 8 Vision Foundations Demonstration Executable
add_executable(roadguard_vision_demo
    app/vision_demo.cpp
)

target_link_libraries(roadguard_vision_demo
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(roadguard_vision_demo)

# Phase 9 Sequence Foundations Demonstration Executable
add_executable(roadguard_sequence_demo
    app/sequence_demo.cpp
)

target_link_libraries(roadguard_sequence_demo
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(roadguard_sequence_demo)

# Phase 9 Generative VAE Demonstration Executable
add_executable(roadguard_generative_demo
    app/generative_demo.cpp
)

target_link_libraries(roadguard_generative_demo
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(roadguard_generative_demo)

# Automated Testing Infrastructure
include(CTest)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
