#pragma once

#include "roadguard/fundamentals/tensor.hpp"
#include <vector>
#include <string>

namespace roadguard::fundamentals {

/**
 * @brief Step record for energy trajectory inspection.
 */
struct EnergyStepRecord {
    size_t step{0};
    size_t updated_neuron{0};
    int old_state{0};
    int new_state{0};
    double energy{0.0};
    std::vector<int> state_vector;
};

/**
 * @brief Discrete Energy-Based Associative Memory (Discrete Hopfield Energy Network).
 * 
 * OFFICIAL REQUIREMENT MAPPING:
 * Directly satisfies the allowed "energy-based experiment" branch of
 * Project 23 Requirement #6:
 * ("include a compact Boltzmann-learning or energy-based experiment for conceptual comparison").
 * 
 * Energy Function (Lyapunov Function):
 *   E(s) = - 1/2 * sum_i sum_j w_ij * s_i * s_j
 *        = - 1/2 * s^T * W * s
 * 
 * Constraints:
 * 1. Symmetric weights: W = W^T (w_ij = w_ji)
 * 2. Zero self-connections: w_ii = 0 (zero diagonal)
 * 3. Bipolar states: s_i in {-1, +1}
 * 
 * Asynchronous State Update:
 *   h_i = sum_j w_ij * s_j
 *   s_i^{new} = sgn(h_i)
 * 
 * Monotonic Convergence Property:
 *   Delta E = - (s_i^{new} - s_i^{old}) * h_i <= 0
 * Every update strictly non-increases energy, guaranteeing convergence to a stable local minimum.
 */
class DiscreteHopfieldEnergyModel {
public:
    explicit DiscreteHopfieldEnergyModel(size_t num_neurons);

    /// Store a set of prototype bipolar patterns using Hebbian outer-product memory encoding:
    ///   W = 1/N * sum_mu (xi^mu * (xi^mu)^T - I)
    void store_patterns(const std::vector<std::vector<int>>& patterns);

    /// Explicitly set the symmetric weight matrix (validates symmetry and zero diagonal)
    void set_weights(const Tensor& W);

    /// Compute exact scalar energy of state vector s: E = -0.5 * s^T * W * s
    [[nodiscard]] double compute_energy(const std::vector<int>& state) const;

    /// Asynchronous state update of neuron i
    bool update_neuron(std::vector<int>& state, size_t i) const;

    /// Run associative retrieval starting from an initial (potentially corrupted) state
    /// Records step-by-step energy trajectory until a stable attractor is reached.
    std::vector<EnergyStepRecord> retrieve(const std::vector<int>& initial_state, size_t max_cycles = 50);

    // --- Accessors ---
    [[nodiscard]] const Tensor& weights() const noexcept { return W_; }
    [[nodiscard]] size_t num_neurons() const noexcept { return num_neurons_; }

private:
    size_t num_neurons_;
    Tensor W_; // Shape: [num_neurons, num_neurons]
};

} // namespace roadguard::fundamentals
