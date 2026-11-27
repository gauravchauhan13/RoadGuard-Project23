#pragma once

#include <string>
#include <vector>
#include <memory>
#include <cstdint>

// Forward declaration of internal Ort structs
namespace Ort {
    struct Env;
    struct Session;
    struct MemoryInfo;
    struct Value;
}

namespace roadguard::vision {

/**
 * @brief High-performance ONNX Runtime inference wrapper for C++20.
 * 
 * Manages Ort::Session lifecycle, tensor allocations, and CPU execution.
 */
class OnnxRuntimeEngine {
public:
    OnnxRuntimeEngine();
    ~OnnxRuntimeEngine();

    OnnxRuntimeEngine(const OnnxRuntimeEngine&) = delete;
    OnnxRuntimeEngine& operator=(const OnnxRuntimeEngine&) = delete;
    OnnxRuntimeEngine(OnnxRuntimeEngine&&) noexcept;
    OnnxRuntimeEngine& operator=(OnnxRuntimeEngine&&) noexcept;

    /// Initialize the ONNX session with a model file on disk
    bool load_model(const std::string& model_path, int num_threads = 4);

    /// Check if model is successfully loaded and ready for inference
    [[nodiscard]] bool is_loaded() const noexcept;

    /// Run inference with a float input tensor [B, C, H, W]
    /// Returns flattened output vector
    [[nodiscard]] std::vector<float> run(
        const std::vector<float>& input_tensor,
        const std::vector<int64_t>& input_shape
    );

    /// Get input tensor shape reported by model
    [[nodiscard]] std::vector<int64_t> input_shape() const;

    /// Get output tensor shape reported by model
    [[nodiscard]] std::vector<int64_t> output_shape() const;

    /// Get model file path
    [[nodiscard]] const std::string& model_path() const noexcept { return model_path_; }

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
    std::string model_path_;
};

} // namespace roadguard::vision
