#include "roadguard/fundamentals/optimizer.hpp"
#include "roadguard/fundamentals/initialization.hpp"
#include "roadguard/fundamentals/dataset.hpp"
#include "roadguard/fundamentals/regularization.hpp"
#include "roadguard/fundamentals/augmentation.hpp"
#include "roadguard/fundamentals/training.hpp"
#include "roadguard/fundamentals/loss.hpp"

#include <iostream>
#include <cassert>
#include <cmath>
#include <vector>
#include <algorithm>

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

// 1. Batch GD numerical update verification
void test_batch_gd_update() {
    Tensor param({2, 2}, 1.0);
    Tensor grad({2, 2}, 0.5);

    BatchGD opt(0.1);
    opt.step_param(param, grad, 0);

    // Expected: param - lr * grad = 1.0 - 0.1 * 0.5 = 0.95
    bool correct = true;
    for (size_t i = 0; i < param.size(); ++i) {
        if (std::abs(param[i] - 0.95) > 1e-12) correct = false;
    }
    TEST_ASSERT(correct, "BatchGD updates parameter correctly according to theta - lr * grad");
}

// 2. SGD numerical update verification
void test_sgd_update() {
    Tensor param({1, 3}, 2.0);
    Tensor grad({1, 3}, -1.0);

    SGD opt(0.2);
    opt.step_param(param, grad, 0);

    // Expected: 2.0 - 0.2 * (-1.0) = 2.2
    bool correct = true;
    for (size_t i = 0; i < param.size(); ++i) {
        if (std::abs(param[i] - 2.2) > 1e-12) correct = false;
    }
    TEST_ASSERT(correct, "SGD updates parameter correctly on single gradient");
}

// 3. Momentum state and update verification
void test_momentum_update() {
    Tensor param({1, 2}, 5.0);
    Tensor grad1({1, 2}, 1.0);
    Tensor grad2({1, 2}, 2.0);

    MomentumOptimizer opt(0.1, 0.9);

    // Step 1: v_1 = 0.9 * 0 + 1.0 = 1.0, theta_1 = 5.0 - 0.1 * 1.0 = 4.9
    opt.step_param(param, grad1, 0);
    bool step1_ok = (std::abs(param[0] - 4.9) < 1e-12);

    // Step 2: v_2 = 0.9 * 1.0 + 2.0 = 2.9, theta_2 = 4.9 - 0.1 * 2.9 = 4.61
    opt.step_param(param, grad2, 0);
    bool step2_ok = (std::abs(param[0] - 4.61) < 1e-12);

    TEST_ASSERT(step1_ok && step2_ok, "Momentum accumulates velocity and updates parameter accurately over multiple steps");
}

// 4. Nesterov update verification
void test_nesterov_update() {
    Tensor param({1, 2}, 5.0);
    Tensor grad1({1, 2}, 1.0);
    Tensor grad2({1, 2}, 2.0);

    NesterovOptimizer opt(0.1, 0.9);

    // Step 1: v_1 = 0.9 * 0 + 1.0 = 1.0, theta_1 = 5.0 - 0.1 * (1.0 + 0.9 * 1.0) = 5.0 - 0.1 * 1.9 = 4.81
    opt.step_param(param, grad1, 0);
    bool step1_ok = (std::abs(param[0] - 4.81) < 1e-12);

    // Step 2: v_2 = 0.9 * 1.0 + 2.0 = 2.9, theta_2 = 4.81 - 0.1 * (2.0 + 0.9 * 2.9) = 4.81 - 0.1 * 4.61 = 4.349
    opt.step_param(param, grad2, 0);
    bool step2_ok = (std::abs(param[0] - 4.349) < 1e-12);

    TEST_ASSERT(step1_ok && step2_ok, "Nesterov applies anticipatory look-ahead velocity correction correctly");
}

// 5. Momentum vs Nesterov distinction test
void test_momentum_vs_nesterov_distinction() {
    Tensor param_mom({1, 1}, 10.0);
    Tensor param_nag({1, 1}, 10.0);
    Tensor grad({1, 1}, 1.0);

    MomentumOptimizer opt_mom(0.1, 0.9);
    NesterovOptimizer opt_nag(0.1, 0.9);

    opt_mom.step_param(param_mom, grad, 0);
    opt_nag.step_param(param_nag, grad, 0);

    // After step 1: Mom theta = 9.9, NAG theta = 9.81
    double diff = std::abs(param_mom[0] - param_nag[0]);
    TEST_ASSERT(diff > 0.05, "Nesterov update strictly differs from ordinary Momentum update on identical gradients");
}

// 6. Dataset generation reproducibility
void test_dataset_reproducibility() {
    auto d1 = TwoMoonsDataset::generate(100, 0.1, 777);
    auto d2 = TwoMoonsDataset::generate(100, 0.1, 777);
    auto d3 = TwoMoonsDataset::generate(100, 0.1, 888);

    bool identical = (d1.X.is_approx(d2.X)) && (d1.Y.is_approx(d2.Y));
    bool distinct = (!d1.X.is_approx(d3.X));

    TEST_ASSERT(identical && distinct, "TwoMoons dataset generation is deterministic with fixed seed and changes with distinct seed");
}

// 7. Train / Validation / Test isolation
void test_split_isolation() {
    auto data = TwoMoonsDataset::generate(200, 0.1, 42);
    auto parts = partition_dataset(data, 0.60, 0.20, 0.20, 999);

    TEST_ASSERT(parts.train.num_samples() == 120, "Train partition size matches 60%");
    TEST_ASSERT(parts.val.num_samples() == 40, "Validation partition size matches 20%");
    TEST_ASSERT(parts.test.num_samples() == 40, "Test partition size matches 20%");

    // Verify zero index overlap / independence
    bool no_leakage = true;
    for (size_t i = 0; i < parts.test.num_samples(); ++i) {
        for (size_t j = 0; j < parts.train.num_samples(); ++j) {
            if (parts.test.X.at({i, 0}) == parts.train.X.at({j, 0}) &&
                parts.test.X.at({i, 1}) == parts.train.X.at({j, 1})) {
                no_leakage = false;
            }
        }
    }
    TEST_ASSERT(no_leakage, "Train and Test partitions have zero sample leakage");
}

// 8. Normalization fit on train only
void test_normalization_fit_on_train_only() {
    Tensor X_train({4, 2}, 0.0);
    X_train.at({0, 0}) = 10.0; X_train.at({0, 1}) = 100.0;
    X_train.at({1, 0}) = 20.0; X_train.at({1, 1}) = 200.0;
    X_train.at({2, 0}) = 30.0; X_train.at({2, 1}) = 300.0;
    X_train.at({3, 0}) = 40.0; X_train.at({3, 1}) = 400.0;

    StandardScaler scaler;
    scaler.fit(X_train);

    // Mean should be [25.0, 250.0]
    double m0 = scaler.mean().at({0, 0});
    double m1 = scaler.mean().at({0, 1});
    TEST_ASSERT(std::abs(m0 - 25.0) < 1e-12 && std::abs(m1 - 250.0) < 1e-12, "StandardScaler computes exact mean on training data");

    // Transform validation sample with extreme value: ensure scaler mean did NOT change
    Tensor X_val({1, 2}, 1000.0);
    Tensor X_val_norm = scaler.transform(X_val);

    TEST_ASSERT(scaler.mean().at({0, 0}) == 25.0, "Validation transformation does not alter fitted training statistics");
}

// 9. L2 Regularization loss and gradient contribution
void test_l2_regularization() {
    MultilayerPerceptron mlp({2, 2, 1});
    // Set known weights: all 1.0
    for (auto& layer : mlp.mutable_layers()) {
        Tensor W(layer.weights().shape(), 1.0);
        layer.set_weights(W);
    }

    // Total weights: 2*2 + 2*1 = 6 weights, all 1.0. Sum sq = 6.0.
    double lambda = 0.05;
    L2Regularization l2(lambda);
    double loss = l2.compute_loss(mlp);
    // Expected loss: 0.5 * lambda * 6.0 = 0.5 * 0.05 * 6.0 = 0.15
    TEST_ASSERT(std::abs(loss - 0.15) < 1e-12, "L2 regularization computes exact penalty: 0.5 * lambda * sum(W^2)");

    // Test gradient addition
    for (auto& layer : mlp.mutable_layers()) {
        layer.mutable_grad_weights() = Tensor(layer.weights().shape(), 0.0);
    }
    l2.apply_gradient(mlp);
    // Each grad_W should be 0.0 + lambda * 1.0 = 0.05
    bool grad_ok = true;
    for (const auto& layer : mlp.layers()) {
        for (size_t i = 0; i < layer.grad_weights().size(); ++i) {
            if (std::abs(layer.grad_weights()[i] - 0.05) > 1e-12) grad_ok = false;
        }
    }
    TEST_ASSERT(grad_ok, "L2 regularization applies exact analytical gradient contribution: lambda * W");
}

// 10. Augmentation applied only to train
void test_augmentation_train_only() {
    DataSplit train{Tensor({5, 2}, 1.0), Tensor({5, 1}, 0.0)};
    FeatureAugmenter aug(0.1, 1.0, 42); // 100% prob, jitter std 0.1

    DataSplit aug_train = aug.augment_train(train);
    bool modified = (!aug_train.X.is_approx(train.X));
    TEST_ASSERT(modified, "FeatureAugmenter successfully applies jitter to training features");
}

// 11. Deterministic experiment replay
void test_deterministic_experiment_replay() {
    auto data = TwoMoonsDataset::generate(50, 0.1, 42);
    auto parts = partition_dataset(data, 0.6, 0.2, 0.2, 100);

    MultilayerPerceptron mlp1({2, 4, 1});
    initialize_mlp(mlp1, InitStrategy::XavierGlorot, 555);
    MomentumOptimizer opt1(0.05, 0.9);
    TrainingConfig cfg{10, true, 42, 0.0, false};
    auto h1 = Trainer::train(mlp1, opt1, parts.train, &parts.val, cfg);

    MultilayerPerceptron mlp2({2, 4, 1});
    initialize_mlp(mlp2, InitStrategy::XavierGlorot, 555);
    MomentumOptimizer opt2(0.05, 0.9);
    auto h2 = Trainer::train(mlp2, opt2, parts.train, &parts.val, cfg);

    bool replay_identical = (h1.back().train_loss == h2.back().train_loss) &&
                            (h1.back().val_loss == h2.back().val_loss);
    TEST_ASSERT(replay_identical, "Deterministic experiment replay yields bit-exact identical loss and accuracy");
}

// 12. Invalid parameters validation
void test_invalid_parameters() {
    bool caught_lr = false;
    try {
        BatchGD opt(-0.01);
    } catch (const std::invalid_argument&) {
        caught_lr = true;
    }
    TEST_ASSERT(caught_lr, "Optimizer throws std::invalid_argument for non-positive learning rate");

    bool caught_mu = false;
    try {
        MomentumOptimizer opt(0.01, 1.5);
    } catch (const std::invalid_argument&) {
        caught_mu = true;
    }
    TEST_ASSERT(caught_mu, "Momentum optimizer throws std::invalid_argument for momentum >= 1.0");

    bool caught_lambda = false;
    try {
        L2Regularization l2(-0.1);
    } catch (const std::invalid_argument&) {
        caught_lambda = true;
    }
    TEST_ASSERT(caught_lambda, "L2 regularization throws std::invalid_argument for negative lambda");
}

int main() {
    std::cout << "=========================================================\n";
    std::cout << " Running Phase 6 Optimization & Ablation Unit Tests\n";
    std::cout << "=========================================================\n";

    test_batch_gd_update();
    test_sgd_update();
    test_momentum_update();
    test_nesterov_update();
    test_momentum_vs_nesterov_distinction();
    test_dataset_reproducibility();
    test_split_isolation();
    test_normalization_fit_on_train_only();
    test_l2_regularization();
    test_augmentation_train_only();
    test_deterministic_experiment_replay();
    test_invalid_parameters();

    std::cout << "\n---------------------------------------------------------\n";
    std::cout << " Results: " << g_pass_count << " Passed, " << g_fail_count << " Failed\n";
    std::cout << "=========================================================\n";

    return (g_fail_count == 0) ? 0 : 1;
}
