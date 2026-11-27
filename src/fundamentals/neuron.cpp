#include "roadguard/fundamentals/neuron.hpp"

namespace roadguard::fundamentals {

McCullochPittsNeuron::McCullochPittsNeuron(const std::vector<double>& weights, double threshold)
    : weights_(weights), threshold_(threshold) {
    if (weights_.empty()) {
        throw std::invalid_argument("McCullochPittsNeuron: weight vector cannot be empty.");
    }
}

double McCullochPittsNeuron::compute_weighted_sum(const std::vector<double>& inputs) const {
    if (inputs.size() != weights_.size()) {
        throw std::invalid_argument("McCullochPittsNeuron: input size mismatch. Expected " +
                                    std::to_string(weights_.size()) + ", got " + std::to_string(inputs.size()));
    }
    double sum = 0.0;
    for (size_t i = 0; i < weights_.size(); ++i) {
        sum += weights_[i] * inputs[i];
    }
    return sum;
}

double McCullochPittsNeuron::predict(const std::vector<double>& inputs) const {
    double z = compute_weighted_sum(inputs);
    return (z >= threshold_) ? 1.0 : 0.0;
}

double McCullochPittsNeuron::predict(const Tensor& inputs) const {
    return predict(inputs.data());
}

McCullochPittsNeuron McCullochPittsNeuron::create_and() {
    return McCullochPittsNeuron({1.0, 1.0}, 2.0);
}

McCullochPittsNeuron McCullochPittsNeuron::create_or() {
    return McCullochPittsNeuron({1.0, 1.0}, 1.0);
}

McCullochPittsNeuron McCullochPittsNeuron::create_not() {
    return McCullochPittsNeuron({-1.0}, 0.0);
}

McCullochPittsNeuron McCullochPittsNeuron::create_nand() {
    return McCullochPittsNeuron({-1.0, -1.0}, -1.0);
}

// --- SigmoidNeuron ---

SigmoidNeuron::SigmoidNeuron(const std::vector<double>& weights, double bias)
    : weights_(weights), bias_(bias) {
    if (weights_.empty()) {
        throw std::invalid_argument("SigmoidNeuron: weight vector cannot be empty.");
    }
}

double SigmoidNeuron::compute_preactivation(const std::vector<double>& inputs) const {
    if (inputs.size() != weights_.size()) {
        throw std::invalid_argument("SigmoidNeuron: input size mismatch. Expected " +
                                    std::to_string(weights_.size()) + ", got " + std::to_string(inputs.size()));
    }
    double sum = bias_;
    for (size_t i = 0; i < weights_.size(); ++i) {
        sum += weights_[i] * inputs[i];
    }
    return sum;
}

double SigmoidNeuron::predict(const std::vector<double>& inputs) const {
    double z = compute_preactivation(inputs);
    return Activation::sigmoid(z);
}

double SigmoidNeuron::predict(const Tensor& inputs) const {
    return predict(inputs.data());
}

void SigmoidNeuron::set_weights(const std::vector<double>& weights) {
    if (weights.size() != weights_.size()) {
        throw std::invalid_argument("SigmoidNeuron: cannot change weight vector dimension.");
    }
    weights_ = weights;
}

} // namespace roadguard::fundamentals
