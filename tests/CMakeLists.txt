add_executable(test_smoke
    test_smoke.cpp
)

target_link_libraries(test_smoke
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(test_smoke)

add_test(NAME SmokeTest COMMAND test_smoke)

# Phase 4 Mathematical & Tensor Sandbox Unit Tests
add_executable(test_math_sandbox
    test_math_sandbox.cpp
)

target_link_libraries(test_math_sandbox
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(test_math_sandbox)

add_test(NAME MathSandboxTest COMMAND test_math_sandbox)

# Phase 5 Neural Network Fundamentals Unit Tests
add_executable(test_nn_fundamentals
    test_nn_fundamentals.cpp
)

target_link_libraries(test_nn_fundamentals
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(test_nn_fundamentals)

add_test(NAME NNFundamentalsTest COMMAND test_nn_fundamentals)

# Phase 6 Optimization & Ablation Unit Tests
add_executable(test_optimization_and_ablations
    test_optimization_and_ablations.cpp
)

target_link_libraries(test_optimization_and_ablations
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(test_optimization_and_ablations)

add_test(NAME OptimizationAndAblationsTest COMMAND test_optimization_and_ablations)

# Phase 7 Learning Rules Unit Tests
add_executable(test_learning_rules
    test_learning_rules.cpp
)

target_link_libraries(test_learning_rules
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(test_learning_rules)

add_test(NAME LearningRulesTest COMMAND test_learning_rules)

# Phase 8 Vision Foundations Unit Tests
add_executable(test_vision_foundation
    test_vision_foundation.cpp
)

target_link_libraries(test_vision_foundation
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(test_vision_foundation)

add_test(NAME VisionFoundationTest COMMAND test_vision_foundation)

# Phase 9 Sequence LSTM Unit Tests
add_executable(test_sequence_lstm
    test_sequence_lstm.cpp
)

target_link_libraries(test_sequence_lstm
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(test_sequence_lstm)

add_test(NAME SequenceLSTMTest COMMAND test_sequence_lstm)

# Phase 9 Generative VAE Unit Tests
add_executable(test_generative_vae
    test_generative_vae.cpp
)

target_link_libraries(test_generative_vae
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(test_generative_vae)

add_test(NAME GenerativeVAETest COMMAND test_generative_vae)

# Phase 10A Backend & Pipeline Unit Tests
add_executable(test_backend_pipeline
    test_backend_pipeline.cpp
)

target_link_libraries(test_backend_pipeline
    PRIVATE
        roadguard_core
)

roadguard_apply_compiler_warnings(test_backend_pipeline)

if(WIN32)
    add_custom_command(TARGET test_backend_pipeline POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/onnxruntime/bin/onnxruntime.dll"
            "$<TARGET_FILE_DIR:test_backend_pipeline>"
    )
endif()

add_test(NAME BackendPipelineTest COMMAND test_backend_pipeline)
set_tests_properties(BackendPipelineTest PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

# Phase 10B Geospatial & Telemetry Unit Tests
add_executable(test_geospatial
    test_geospatial.cpp
)
target_link_libraries(test_geospatial PRIVATE roadguard_core)
roadguard_apply_compiler_warnings(test_geospatial)
add_test(NAME GeospatialTest COMMAND test_geospatial)
set_tests_properties(GeospatialTest PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

# Phase 10B Temporal Tracker & Defect Deduplication Unit Tests
add_executable(test_temporal_tracker
    test_temporal_tracker.cpp
)
target_link_libraries(test_temporal_tracker PRIVATE roadguard_core)
roadguard_apply_compiler_warnings(test_temporal_tracker)
add_test(NAME TemporalTrackerTest COMMAND test_temporal_tracker)
set_tests_properties(TemporalTrackerTest PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

