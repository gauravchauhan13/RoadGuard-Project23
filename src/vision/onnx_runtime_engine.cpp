#include "roadguard/vision/onnx_runtime_engine.hpp"
#include <onnxruntime_cxx_api.h>

#include <filesystem>
#include <stdexcept>
#include <iostream>
#include <vector>
#include <string>

namespace fs = std::filesystem;

namespace roadguard::vision {

class OnnxRuntimeEngine::Impl {
public:
    Impl() 
        : env_(ORT_LOGGING_LEVEL_WARNING, "RoadGuardOrtEnv"),
          memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {}

    bool load(const std::string& model_path, int num_threads) {
        if (!fs::exists(model_path)) {
            return false;
        }

        try {
            Ort::SessionOptions session_options;
            session_options.SetIntraOpNumThreads(num_threads);
            session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);

#if defined(_WIN32)
            std::wstring wpath = fs::path(model_path).wstring();
            session_ = std::make_unique<Ort::Session>(env_, wpath.c_str(), session_options);
#else
            session_ = std::make_unique<Ort::Session>(env_, model_path.c_str(), session_options);
#endif

            Ort::AllocatorWithDefaultOptions allocator;

            // Cache input name
            size_t num_inputs = session_->GetInputCount();
            if (num_inputs > 0) {
                auto name_ptr = session_->GetInputNameAllocated(0, allocator);
                input_name_ = std::string(name_ptr.get());

                Ort::TypeInfo type_info = session_->GetInputTypeInfo(0);
                auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
                input_shape_ = tensor_info.GetShape();
            }

            // Cache output name
            size_t num_outputs = session_->GetOutputCount();
            if (num_outputs > 0) {
                auto name_ptr = session_->GetOutputNameAllocated(0, allocator);
                output_name_ = std::string(name_ptr.get());

                Ort::TypeInfo type_info = session_->GetOutputTypeInfo(0);
                auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
                output_shape_ = tensor_info.GetShape();
            }

            loaded_ = true;
            return true;
        } catch (const Ort::Exception& e) {
            std::cerr << "[OnnxRuntimeEngine] Ort exception loading " << model_path << ": " << e.what() << "\n";
            loaded_ = false;
            return false;
        } catch (const std::exception& e) {
            std::cerr << "[OnnxRuntimeEngine] Exception loading " << model_path << ": " << e.what() << "\n";
            loaded_ = false;
            return false;
        }
    }

    [[nodiscard]] std::vector<float> run(
        const std::vector<float>& input_tensor,
        const std::vector<int64_t>& input_shape
    ) {
        if (!loaded_ || !session_) {
            throw std::runtime_error("OnnxRuntimeEngine: Model is not loaded.");
        }

        // Create input tensor Value
        Ort::Value input_val = Ort::Value::CreateTensor<float>(
            memory_info_,
            const_cast<float*>(input_tensor.data()),
            input_tensor.size(),
            input_shape.data(),
            input_shape.size()
        );

        const char* input_names[] = { input_name_.c_str() };
        const char* output_names[] = { output_name_.c_str() };

        auto output_values = session_->Run(
            Ort::RunOptions{nullptr},
            input_names,
            &input_val,
            1,
            output_names,
            1
        );

        if (output_values.empty() || !output_values[0].IsTensor()) {
            throw std::runtime_error("OnnxRuntimeEngine: Empty or invalid inference output.");
        }

        float* out_data = output_values[0].GetTensorMutableData<float>();
        auto out_info = output_values[0].GetTensorTypeAndShapeInfo();
        size_t total_elements = out_info.GetElementCount();

        std::vector<float> result(out_data, out_data + total_elements);
        return result;
    }

    [[nodiscard]] bool is_loaded() const noexcept { return loaded_; }
    [[nodiscard]] const std::vector<int64_t>& input_shape() const noexcept { return input_shape_; }
    [[nodiscard]] const std::vector<int64_t>& output_shape() const noexcept { return output_shape_; }

private:
    Ort::Env env_;
    Ort::MemoryInfo memory_info_;
    std::unique_ptr<Ort::Session> session_;
    bool loaded_{false};

    std::string input_name_;
    std::string output_name_;
    std::vector<int64_t> input_shape_;
    std::vector<int64_t> output_shape_;
};

OnnxRuntimeEngine::OnnxRuntimeEngine() : impl_(std::make_unique<Impl>()) {}
OnnxRuntimeEngine::~OnnxRuntimeEngine() = default;

OnnxRuntimeEngine::OnnxRuntimeEngine(OnnxRuntimeEngine&&) noexcept = default;
OnnxRuntimeEngine& OnnxRuntimeEngine::operator=(OnnxRuntimeEngine&&) noexcept = default;

bool OnnxRuntimeEngine::load_model(const std::string& model_path, int num_threads) {
    model_path_ = model_path;
    return impl_->load(model_path, num_threads);
}

bool OnnxRuntimeEngine::is_loaded() const noexcept {
    return impl_->is_loaded();
}

std::vector<float> OnnxRuntimeEngine::run(
    const std::vector<float>& input_tensor,
    const std::vector<int64_t>& input_shape
) {
    return impl_->run(input_tensor, input_shape);
}

std::vector<int64_t> OnnxRuntimeEngine::input_shape() const {
    return impl_->input_shape();
}

std::vector<int64_t> OnnxRuntimeEngine::output_shape() const {
    return impl_->output_shape();
}

} // namespace roadguard::vision
