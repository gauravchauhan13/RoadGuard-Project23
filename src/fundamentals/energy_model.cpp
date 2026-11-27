#include "roadguard/fundamentals/energy_model.hpp"
#include <stdexcept>
#include <cmath>

namespace roadguard::fundamentals {

DiscreteHopfieldEnergyModel::DiscreteHopfieldEnergyModel(size_t num_neurons)
    : num_neurons_(num_neurons), W_({num_neurons, num_neurons}, 0.0) {
    if (num_neurons == 0) {
        throw std::invalid_argument("DiscreteHopfieldEnergyModel: num_neurons must be positive.");
    }
}

void DiscreteHopfieldEnergyModel::set_weights(const Tensor& W) {
    if (W.shape().size() != 2 || W.shape()[0] != num_neurons_ || W.shape()[1] != num_neurons_) {
        throw std::invalid_argument("DiscreteHopfieldEnergyModel::set_weights: shape mismatch.");
    }

    // Verify symmetry: W == W^T and zero diagonal: W_ii == 0
    for (size_t i = 0; i < num_neurons_; ++i) {
        if (std::abs(W.at({i, i})) > 1e-12) {
            throw std::invalid_argument("DiscreteHopfieldEnergyModel: diagonal elements must be zero.");
        }
        for (size_t j = i + 1; j < num_neurons_; ++j) {
            if (std::abs(W.at({i, j}) - W.at({j, i})) > 1e-12) {
                throw std::invalid_argument("DiscreteHopfieldEnergyModel: weight matrix must be symmetric.");
            }
        }
    }
    W_ = W;
}

void DiscreteHopfieldEnergyModel::store_patterns(const std::vector<std::vector<int>>& patterns) {
    if (patterns.empty()) {
        throw std::invalid_argument("DiscreteHopfieldEnergyModel::store_patterns: pattern list is empty.");
    }

    W_ = Tensor({num_neurons_, num_neurons_}, 0.0);

    // Hebbian outer product rule: W = 1/N * sum_mu (xi^mu * (xi^mu)^T - I)
    double scale = 1.0 / static_cast<double>(num_neurons_);

    for (const auto& pat : patterns) {
        if (pat.size() != num_neurons_) {
            throw std::invalid_argument("DiscreteHopfieldEnergyModel::store_patterns: pattern dimension mismatch.");
        }
        for (size_t i = 0; i < num_neurons_; ++i) {
            for (size_t j = 0; j < num_neurons_; ++j) {
                if (i != j) {
                    W_.at({i, j}) += scale * static_cast<double>(pat[i] * pat[j]);
                }
            }
        }
    }
}

double DiscreteHopfieldEnergyModel::compute_energy(const std::vector<int>& state) const {
    if (state.size() != num_neurons_) {
        throw std::invalid_argument("DiscreteHopfieldEnergyModel::compute_energy: state dimension mismatch.");
    }

    // E = -0.5 * sum_i sum_j w_ij * s_i * s_j
    double energy = 0.0;
    for (size_t i = 0; i < num_neurons_; ++i) {
        double s_i = static_cast<double>(state[i]);
        for (size_t j = 0; j < num_neurons_; ++j) {
            energy += W_.at({i, j}) * s_i * static_cast<double>(state[j]);
        }
    }
    return -0.5 * energy;
}

bool DiscreteHopfieldEnergyModel::update_neuron(std::vector<int>& state, size_t i) const {
    if (i >= num_neurons_) {
        throw std::out_of_range("DiscreteHopfieldEnergyModel::update_neuron: neuron index out of range.");
    }

    // Compute net input: h_i = sum_j w_ij * s_j
    double h_i = 0.0;
    for (size_t j = 0; j < num_neurons_; ++j) {
        h_i += W_.at({i, j}) * static_cast<double>(state[j]);
    }

    int old_s = state[i];
    int new_s = old_s;

    if (h_i > 0.0) {
        new_s = 1;
    } else if (h_i < 0.0) {
        new_s = -1;
    }
    // If h_i == 0.0, state remains unchanged (conservative convention)

    state[i] = new_s;
    return (new_s != old_s);
}

std::vector<EnergyStepRecord> DiscreteHopfieldEnergyModel::retrieve(
    const std::vector<int>& initial_state, size_t max_cycles
) {
    if (initial_state.size() != num_neurons_) {
        throw std::invalid_argument("DiscreteHopfieldEnergyModel::retrieve: initial state dimension mismatch.");
    }

    std::vector<int> state = initial_state;
    std::vector<EnergyStepRecord> trajectory;

    size_t step = 0;
    double current_e = compute_energy(state);
    trajectory.push_back(EnergyStepRecord{step, 0, state[0], state[0], current_e, state});

    for (size_t cycle = 0; cycle < max_cycles; ++cycle) {
        bool any_changed = false;

        // Asynchronous updates across all neurons in fixed order (deterministic)
        for (size_t i = 0; i < num_neurons_; ++i) {
            int old_s = state[i];
            bool changed = update_neuron(state, i);

            if (changed) {
                any_changed = true;
                current_e = compute_energy(state);
                trajectory.push_back(EnergyStepRecord{
                    ++step, i, old_s, state[i], current_e, state
                });
            }
        }

        // Stable attractor reached
        if (!any_changed) {
            break;
        }
    }

    return trajectory;
}

} // namespace roadguard::fundamentals
