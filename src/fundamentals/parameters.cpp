#include "roadguard/fundamentals/parameters.hpp"
#include <sstream>
#include <fstream>
#include <iomanip>

namespace roadguard::fundamentals {

std::string HyperparameterConfig::to_json() const {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"category\": \"HYPERPARAMETERS\",\n"
        << "  \"learning_rate\": " << learning_rate << ",\n"
        << "  \"layer_sizes\": [";
    for (size_t i = 0; i < layer_sizes.size(); ++i) {
        oss << layer_sizes[i] << (i + 1 < layer_sizes.size() ? ", " : "");
    }
    oss << "],\n"
        << "  \"activation_type\": \"" << activation_type << "\",\n"
        << "  \"loss_type\": \"" << loss_type << "\",\n"
        << "  \"batch_size\": " << batch_size << ",\n"
        << "  \"num_epochs\": " << num_epochs << ",\n"
        << "  \"random_seed\": " << random_seed << "\n"
        << "}\n";
    return oss.str();
}

void HyperparameterConfig::to_json_file(const std::string& filepath) const {
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) {
        throw std::runtime_error("HyperparameterConfig: failed to write to " + filepath);
    }
    ofs << to_json();
}

void ParameterRegistry::inspect_network(const MultilayerPerceptron& mlp) {
    entries_.clear();
    total_count_ = 0;

    for (size_t l = 0; l < mlp.layers().size(); ++l) {
        const auto& layer = mlp.layers()[l];

        // 1. Weight Tensor Entry
        ParameterEntry w_entry;
        w_entry.name = layer.name() + ".weights";
        w_entry.shape = layer.weights().shape();
        w_entry.element_count = layer.weights().size();
        w_entry.mean_value = layer.weights().mean();
        w_entry.l2_norm = layer.weights().norm_frobenius();
        w_entry.grad_l2_norm = layer.grad_weights().norm_frobenius();
        entries_.push_back(w_entry);
        total_count_ += w_entry.element_count;

        // 2. Bias Tensor Entry
        ParameterEntry b_entry;
        b_entry.name = layer.name() + ".bias";
        b_entry.shape = layer.bias().shape();
        b_entry.element_count = layer.bias().size();
        b_entry.mean_value = layer.bias().mean();
        b_entry.l2_norm = layer.bias().norm_frobenius();
        b_entry.grad_l2_norm = layer.grad_bias().norm_frobenius();
        entries_.push_back(b_entry);
        total_count_ += b_entry.element_count;
    }
}

std::string ParameterRegistry::to_json() const {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"category\": \"TRAINABLE_PARAMETERS\",\n"
        << "  \"total_trainable_parameters\": " << total_count_ << ",\n"
        << "  \"parameters\": [\n";

    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& e = entries_[i];
        oss << "    {\n"
            << "      \"name\": \"" << e.name << "\",\n"
            << "      \"shape\": [";
        for (size_t s = 0; s < e.shape.size(); ++s) {
            oss << e.shape[s] << (s + 1 < e.shape.size() ? ", " : "");
        }
        oss << "],\n"
            << "      \"element_count\": " << e.element_count << ",\n"
            << "      \"mean_value\": " << std::scientific << std::setprecision(5) << e.mean_value << ",\n"
            << "      \"l2_norm\": " << e.l2_norm << ",\n"
            << "      \"grad_l2_norm\": " << e.grad_l2_norm << "\n"
            << "    }" << (i + 1 < entries_.size() ? ",\n" : "\n");
    }
    oss << "  ]\n"
        << "}\n";
    return oss.str();
}

void ParameterRegistry::to_json_file(const std::string& filepath) const {
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) {
        throw std::runtime_error("ParameterRegistry: failed to write to " + filepath);
    }
    ofs << to_json();
}

void ParameterRegistry::print_summary(std::ostream& os) const {
    os << "=== Trainable Parameter Registry ===\n"
       << "Total Learnable Parameters: " << total_count_ << "\n"
       << std::left << std::setw(28) << "Parameter Name"
       << std::setw(14) << "Shape"
       << std::setw(10) << "Count"
       << std::setw(16) << "Param L2 Norm"
       << std::setw(16) << "Grad L2 Norm" << "\n"
       << std::string(84, '-') << "\n";

    for (const auto& e : entries_) {
        std::string shape_str = "[";
        for (size_t s = 0; s < e.shape.size(); ++s) {
            shape_str += std::to_string(e.shape[s]) + (s + 1 < e.shape.size() ? "," : "");
        }
        shape_str += "]";

        os << std::left << std::setw(28) << e.name
           << std::setw(14) << shape_str
           << std::setw(10) << e.element_count
           << std::scientific << std::setprecision(4)
           << std::setw(16) << e.l2_norm
           << std::setw(16) << e.grad_l2_norm << "\n";
    }
}

} // namespace roadguard::fundamentals
