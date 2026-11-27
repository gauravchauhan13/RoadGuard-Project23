#include "roadguard/fundamentals/hebbian.hpp"
#include "roadguard/fundamentals/competitive.hpp"
#include "roadguard/fundamentals/error_correction.hpp"
#include "roadguard/fundamentals/energy_model.hpp"

#include <iostream>
#include <cassert>
#include <cmath>
#include <vector>

using namespace roadguard::fundamentals;

static int g_pass_count = 0;
static int g_fail_count = 0;

#define TEST_ASSERT(cond, msg) \
    do { \
        if (cond) { \
            std::cout << "  [PASS] " << msg << "\n"; \
            g_pass_count++; \
        } else { \
            std::cerr << "  [FAIL] " << msg << " (line " << __LINE__ << ")\n"; \
            g_fail_count++; \
        } \
    } while(0)

// ============================================================================
// 1. Classical Hebbian Learning Tests
// ============================================================================
void test_hebbian_update() {
    HebbianNeuron neuron(2, 0.1);
    Tensor w({2}, 0.0);
    w[0] = 0.5; w[1] = 0.5;
    neuron.set_weights(w);

    Tensor x({2}, 0.0);
    x[0] = 2.0; x[1] = 4.0;

    // y = 0.5 * 2 + 0.5 * 4 = 1.0 + 2.0 = 3.0
    // Delta w_0 = 0.1 * 3.0 * 2.0 = 0.6 -> new w_0 = 0.5 + 0.6 = 1.1
    // Delta w_1 = 0.1 * 3.0 * 4.0 = 1.2 -> new w_1 = 0.5 + 1.2 = 1.7
    auto rec = neuron.train_step(x, 1);

    bool correct = (std::abs(rec.activity - 3.0) < 1e-12) &&
                   (std::abs(neuron.weights()[0] - 1.1) < 1e-12) &&
                   (std::abs(neuron.weights()[1] - 1.7) < 1e-12);
    TEST_ASSERT(correct, "HebbianNeuron computes exact manual single-step update: Delta w = eta * y * x");

    // Dimension check
    bool caught_dim = false;
    try {
        Tensor x_bad({3}, 1.0);
        auto y_res = neuron.forward(x_bad);
        (void)y_res;
    } catch (const std::invalid_argument&) {
        caught_dim = true;
    }
    TEST_ASSERT(caught_dim, "HebbianNeuron rejects dimension mismatch in forward pass");
}

void test_hebbian_growth() {
    HebbianNeuron neuron(2, 0.05);
    neuron.set_weights(Tensor({2}, 0.2));

    std::vector<Tensor> seq = {Tensor({2}, 1.0), Tensor({2}, 1.5)};
    auto history = neuron.train_sequence(seq, 10);

    double init_norm = history.front().weight_norm;
    double final_norm = history.back().weight_norm;

    TEST_ASSERT(final_norm > init_norm * 3.0, "Classical Hebbian weight norm exhibits unconstrained growth over multiple iterations");
}

// ============================================================================
// 2. Modified Hebbian (Oja's Rule) Tests
// ============================================================================
void test_oja_update() {
    ModifiedHebbianNeuron neuron(2, 0.1);
    Tensor w({2}, 0.0);
    w[0] = 0.6; w[1] = 0.8; // initial norm = 1.0
    neuron.set_weights(w);

    Tensor x({2}, 0.0);
    x[0] = 1.0; x[1] = 2.0;

    // y = 0.6 * 1.0 + 0.8 * 2.0 = 0.6 + 1.6 = 2.2
    // Oja formula: Delta w = eta * y * (x - y * w)
    // For w[0]: 0.1 * 2.2 * (1.0 - 2.2 * 0.6) = 0.22 * (1.0 - 1.32) = 0.22 * (-0.32) = -0.0704
    // New w[0] = 0.6 - 0.0704 = 0.5296
    // For w[1]: 0.1 * 2.2 * (2.0 - 2.2 * 0.8) = 0.22 * (2.0 - 1.76) = 0.22 * (0.24) = 0.0528
    // New w[1] = 0.8 + 0.0528 = 0.8528
    auto rec = neuron.train_step(x, 1);

    bool correct = (std::abs(rec.activity - 2.2) < 1e-12) &&
                   (std::abs(neuron.weights()[0] - 0.5296) < 1e-12) &&
                   (std::abs(neuron.weights()[1] - 0.8528) < 1e-12);
    TEST_ASSERT(correct, "ModifiedHebbianNeuron (Oja) computes exact manual update: Delta w = eta * y * (x - y * w)");
}

void test_oja_stabilization_and_distinction() {
    ModifiedHebbianNeuron oja(2, 0.01);
    HebbianNeuron basic(2, 0.01);

    Tensor w_init({2}, 0.1);
    oja.set_weights(w_init);
    basic.set_weights(w_init);

    std::vector<Tensor> stream;
    for (int i = 0; i < 50; ++i) {
        Tensor x({2}, 0.0);
        x[0] = 1.0;
        x[1] = 2.0;
        stream.push_back(x);
    }

    auto oja_hist = oja.train_sequence(stream, 20); // 1000 steps
    auto basic_hist = basic.train_sequence(stream, 20);

    double oja_final_norm = oja_hist.back().weight_norm;
    double basic_final_norm = basic_hist.back().weight_norm;

    // Oja's rule must stabilize near unit norm (1.0), while basic Hebbian explodes
    bool oja_unit_norm = std::abs(oja_final_norm - 1.0) < 0.02;
    bool basic_exploded = basic_final_norm > 10.0;

    TEST_ASSERT(oja_unit_norm, "Oja's rule stabilizes weight vector norm to ||w|| -> 1.0");
    TEST_ASSERT(basic_exploded, "Basic Hebbian diverges to large magnitude on identical input stream");
}

// ============================================================================
// 3. Competitive Learning (Winner-Take-All) Tests
// ============================================================================
void test_competitive_distance_and_winner() {
    CompetitiveLearning cl(2, 2, 0.1);

    Tensor protos({2, 2}, 0.0);
    // Prototype 0 at (0, 0)
    protos.at({0, 0}) = 0.0; protos.at({0, 1}) = 0.0;
    // Prototype 1 at (10, 10)
    protos.at({1, 0}) = 10.0; protos.at({1, 1}) = 10.0;
    cl.set_prototypes(protos);

    Tensor x1({2}, 0.0);
    x1[0] = 1.0; x1[1] = 1.0;
    // Distance to P0: sqrt(1^2 + 1^2) = sqrt(2) ~= 1.4142
    // Distance to P1: sqrt(9^2 + 9^2) = sqrt(162) ~= 12.7279
    double d0 = cl.distance_to_prototype(x1, 0);
    size_t winner1 = cl.find_winner(x1);

    TEST_ASSERT(std::abs(d0 - std::sqrt(2.0)) < 1e-12, "CompetitiveLearning calculates exact Euclidean distance");
    TEST_ASSERT(winner1 == 0, "CompetitiveLearning correctly selects prototype 0 as winner for point (1, 1)");

    Tensor x2({2}, 0.0);
    x2[0] = 9.0; x2[1] = 9.0;
    size_t winner2 = cl.find_winner(x2);
    TEST_ASSERT(winner2 == 1, "CompetitiveLearning correctly selects prototype 1 as winner for point (9, 9)");
}

void test_competitive_winner_only_update() {
    CompetitiveLearning cl(2, 2, 0.5);

    Tensor protos({2, 2}, 0.0);
    protos.at({0, 0}) = 0.0; protos.at({0, 1}) = 0.0;
    protos.at({1, 0}) = 10.0; protos.at({1, 1}) = 10.0;
    cl.set_prototypes(protos);

    Tensor x({2}, 0.0);
    x[0] = 2.0; x[1] = 4.0;
    // Winner is P0. Update rule: m_c <- m_c + eta * (x - m_c)
    // New P0 = (0, 0) + 0.5 * (2, 4) = (1.0, 2.0)
    // P1 MUST REMAIN EXACTLY UNCHANGED at (10.0, 10.0)
    cl.train_step(x, 1);

    const auto& updated_protos = cl.prototypes();
    bool p0_updated = (std::abs(updated_protos.at({0, 0}) - 1.0) < 1e-12) &&
                      (std::abs(updated_protos.at({0, 1}) - 2.0) < 1e-12);
    bool p1_untouched = (std::abs(updated_protos.at({1, 0}) - 10.0) < 1e-12) &&
                        (std::abs(updated_protos.at({1, 1}) - 10.0) < 1e-12);

    TEST_ASSERT(p0_updated && p1_untouched, "Winner-Take-All strictly updates the winning prototype while leaving others untouched");
}

// ============================================================================
// 4. Error-Correction Learning Tests
// ============================================================================
void test_error_correction_update() {
    ErrorCorrectionNeuron neuron(2, 0.2);
    Tensor w({2}, 0.0);
    w[0] = 0.1; w[1] = 0.2;
    neuron.set_weights(w);
    neuron.set_bias(0.5);

    Tensor x({2}, 0.0);
    x[0] = 1.0; x[1] = 1.0;
    // z = 0.1 * 1 + 0.2 * 1 + 0.5 = 0.8 >= 0 -> pred = 1
    // Target = 0 -> error = 0 - 1 = -1
    // Delta w = 0.2 * (-1) * x = [-0.2, -0.2] -> new w = [0.1 - 0.2, 0.2 - 0.2] = [-0.1, 0.0]
    // Delta b = 0.2 * (-1) = -0.2 -> new b = 0.5 - 0.2 = 0.3
    bool corrected = neuron.train_sample(x, 0);

    TEST_ASSERT(corrected, "ErrorCorrectionNeuron identifies misclassification and triggers correction");
    TEST_ASSERT(std::abs(neuron.weights()[0] - (-0.1)) < 1e-12, "Weight w0 correctly updated by eta * error * x0");
    TEST_ASSERT(std::abs(neuron.weights()[1] - 0.0) < 1e-12, "Weight w1 correctly updated by eta * error * x1");
    TEST_ASSERT(std::abs(neuron.bias() - 0.3) < 1e-12, "Bias correctly updated by eta * error");

    // Correct prediction test: should not update
    // New prediction on x=[1, 1]: z = -0.1 * 1 + 0.0 * 1 + 0.3 = 0.2 >= 0 -> pred = 1
    // If target = 1, error = 0 -> no update
    bool corrected_zero = neuron.train_sample(x, 1);
    TEST_ASSERT(!corrected_zero, "ErrorCorrectionNeuron performs zero update when prediction matches target");
}

void test_error_correction_convergence() {
    ErrorCorrectionNeuron neuron(2, 0.1);

    // Linearly separable AND gate
    Tensor X({4, 2}, 0.0);
    X.at({0, 0}) = 0.0; X.at({0, 1}) = 0.0;
    X.at({1, 0}) = 0.0; X.at({1, 1}) = 1.0;
    X.at({2, 0}) = 1.0; X.at({2, 1}) = 0.0;
    X.at({3, 0}) = 1.0; X.at({3, 1}) = 1.0;

    Tensor Y({4, 1}, 0.0);
    Y.at({0, 0}) = 0.0;
    Y.at({1, 0}) = 0.0;
    Y.at({2, 0}) = 0.0;
    Y.at({3, 0}) = 1.0;

    auto records = neuron.train(X, Y, 50);

    TEST_ASSERT(records.back().error_count == 0, "ErrorCorrectionNeuron converges to zero errors on linearly separable AND problem");
}

// ============================================================================
// 5. Energy-Based Associative Memory (Hopfield Model) Tests
// ============================================================================
void test_energy_calculation() {
    DiscreteHopfieldEnergyModel hopfield(3);

    // Set a known 3x3 symmetric matrix with zero diagonal
    Tensor W({3, 3}, 0.0);
    W.at({0, 1}) = 2.0; W.at({1, 0}) = 2.0;
    W.at({0, 2}) = 1.0; W.at({2, 0}) = 1.0;
    W.at({1, 2}) = -1.0; W.at({2, 1}) = -1.0;
    hopfield.set_weights(W);

    std::vector<int> state = {1, 1, -1};
    // E = -0.5 * sum_i sum_j w_ij * s_i * s_j
    // Terms:
    // (0, 1): 2.0 * 1 * 1 = 2
    // (1, 0): 2.0 * 1 * 1 = 2
    // (0, 2): 1.0 * 1 * (-1) = -1
    // (2, 0): 1.0 * (-1) * 1 = -1
    // (1, 2): -1.0 * 1 * (-1) = +1
    // (2, 1): -1.0 * (-1) * 1 = +1
    // Total sum = 2 + 2 - 1 - 1 + 1 + 1 = 4.0
    // E = -0.5 * 4.0 = -2.0
    double e = hopfield.compute_energy(state);
    TEST_ASSERT(std::abs(e - (-2.0)) < 1e-12, "DiscreteHopfieldEnergyModel calculates exact manual scalar energy");
}

void test_energy_symmetry_and_diagonal_validation() {
    DiscreteHopfieldEnergyModel hopfield(2);

    // Non-zero diagonal should throw
    bool caught_diag = false;
    try {
        Tensor W_diag({2, 2}, 0.0);
        W_diag.at({0, 0}) = 1.0;
        hopfield.set_weights(W_diag);
    } catch (const std::invalid_argument&) {
        caught_diag = true;
    }
    TEST_ASSERT(caught_diag, "DiscreteHopfieldEnergyModel rejects non-zero diagonal entries");

    // Asymmetric matrix should throw
    bool caught_asym = false;
    try {
        Tensor W_asym({2, 2}, 0.0);
        W_asym.at({0, 1}) = 1.0;
        W_asym.at({1, 0}) = -1.0;
        hopfield.set_weights(W_asym);
    } catch (const std::invalid_argument&) {
        caught_asym = true;
    }
    TEST_ASSERT(caught_asym, "DiscreteHopfieldEnergyModel rejects asymmetric weight matrices");
}

void test_energy_monotonic_retrieval() {
    DiscreteHopfieldEnergyModel hopfield(4);
    std::vector<int> prototype = {1, 1, -1, -1};
    hopfield.store_patterns({prototype});

    std::vector<int> corrupted = {-1, 1, -1, -1}; // 1 bit flipped
    auto trajectory = hopfield.retrieve(corrupted, 20);

    bool non_increasing = true;
    for (size_t i = 1; i < trajectory.size(); ++i) {
        if (trajectory[i].energy > trajectory[i - 1].energy + 1e-12) {
            non_increasing = false;
        }
    }

    TEST_ASSERT(non_increasing, "DiscreteHopfieldEnergyModel guarantees strictly non-increasing Lyapunov energy trajectory");
    TEST_ASSERT(trajectory.back().state_vector == prototype, "Associative retrieval restores prototype pattern from corrupted state");
}

int main() {
    std::cout << "=========================================================\n";
    std::cout << " Running Phase 7 Learning Rules Unit Tests\n";
    std::cout << "=========================================================\n";

    test_hebbian_update();
    test_hebbian_growth();
    test_oja_update();
    test_oja_stabilization_and_distinction();
    test_competitive_distance_and_winner();
    test_competitive_winner_only_update();
    test_error_correction_update();
    test_error_correction_convergence();
    test_energy_calculation();
    test_energy_symmetry_and_diagonal_validation();
    test_energy_monotonic_retrieval();

    std::cout << "\n---------------------------------------------------------\n";
    std::cout << " Results: " << g_pass_count << " Passed, " << g_fail_count << " Failed\n";
    std::cout << "=========================================================\n";

    return (g_fail_count == 0) ? 0 : 1;
}
