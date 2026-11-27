#include "roadguard/fundamentals/activation.hpp"
#include "roadguard/fundamentals/activation_comparison.hpp"
#include "roadguard/fundamentals/neuron.hpp"
#include "roadguard/fundamentals/dense_layer.hpp"
#include "roadguard/fundamentals/loss.hpp"
#include "roadguard/fundamentals/mlp.hpp"
#include "roadguard/fundamentals/parameters.hpp"
#include "roadguard/fundamentals/gradient_check.hpp"

#include <iostream>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <filesystem>

using namespace roadguard::fundamentals;

static int g_nn_passed = 0;
static int g_nn_total = 0;

#define NN_ASSERT(cond, msg) \
    do { \
        g_nn_total++; \
        if (!(cond)) { \
            std::cerr << "FAIL: " << msg << " at line " << __LINE__ << "\n"; \
            return false; \
        } else { \
            g_nn_passed++; \
        } \
    } while (0)

bool test_activation_primitives() {
    // Step activation
    NN_ASSERT(Activation::step(-5.0) == 0.0, "Step activation for negative input");
    NN_ASSERT(Activation::step(0.0) == 1.0, "Step activation for zero input");
    NN_ASSERT(Activation::step(3.5) == 1.0, "Step activation for positive input");

    // Sigmoid activation
    NN_ASSERT(std::abs(Activation::sigmoid(0.0) - 0.5) < 1e-12, "Sigmoid(0) == 0.5");
    NN_ASSERT(Activation::sigmoid(100.0) > 0.999999, "Sigmoid large positive saturates to 1.0");
    NN_ASSERT(Activation::sigmoid(-100.0) < 0.000001, "Sigmoid large negative saturates to 0.0");

    // Sigmoid derivative
    NN_ASSERT(std::abs(Activation::sigmoid_derivative(0.0) - 0.25) < 1e-12, "Sigmoid'(0) == 0.25");
    double a_test = 0.8;
    double d_expected = 0.8 * (1.0 - 0.8); // 0.16
    NN_ASSERT(std::abs(Activation::sigmoid_derivative_from_output(a_test) - d_expected) < 1e-12,
              "Sigmoid derivative from post-activation output");

    // Tensor application
    Tensor z({3}, {-2.0, 0.0, 2.0});
    Tensor sig_t = Activation::apply_sigmoid(z);
    NN_ASSERT(sig_t[1] == 0.5, "Tensor sigmoid at index 1 is 0.5");
    NN_ASSERT(sig_t[0] < 0.5 && sig_t[2] > 0.5, "Tensor sigmoid monotonicity");

    return true;
}

bool test_mcculloch_pitts_logic_gates() {
    auto and_gate = McCullochPittsNeuron::create_and();
    NN_ASSERT(and_gate.predict({0.0, 0.0}) == 0.0, "AND(0,0) == 0");
    NN_ASSERT(and_gate.predict({0.0, 1.0}) == 0.0, "AND(0,1) == 0");
    NN_ASSERT(and_gate.predict({1.0, 0.0}) == 0.0, "AND(1,0) == 0");
    NN_ASSERT(and_gate.predict({1.0, 1.0}) == 1.0, "AND(1,1) == 1");

    auto or_gate = McCullochPittsNeuron::create_or();
    NN_ASSERT(or_gate.predict({0.0, 0.0}) == 0.0, "OR(0,0) == 0");
    NN_ASSERT(or_gate.predict({0.0, 1.0}) == 1.0, "OR(0,1) == 1");
    NN_ASSERT(or_gate.predict({1.0, 0.0}) == 1.0, "OR(1,0) == 1");
    NN_ASSERT(or_gate.predict({1.0, 1.0}) == 1.0, "OR(1,1) == 1");

    auto not_gate = McCullochPittsNeuron::create_not();
    NN_ASSERT(not_gate.predict({0.0}) == 1.0, "NOT(0) == 1");
    NN_ASSERT(not_gate.predict({1.0}) == 0.0, "NOT(1) == 0");

    // Dimension mismatch
    bool threw_dim = false;
    try {
        (void)and_gate.predict({1.0, 0.0, 1.0}); // 3 inputs for 2-input gate
    } catch (const std::invalid_argument&) {
        threw_dim = true;
    }
    NN_ASSERT(threw_dim, "MCP input dimension mismatch throws std::invalid_argument");

    return true;
}

bool test_sigmoid_neuron() {
    SigmoidNeuron neuron({0.5, -0.5}, 0.0);
    // z = 0.5*2 + (-0.5)*2 + 0 = 0 -> sigma(0) = 0.5
    double out1 = neuron.predict({2.0, 2.0});
    NN_ASSERT(std::abs(out1 - 0.5) < 1e-12, "SigmoidNeuron balanced inputs produce 0.5");

    neuron.set_bias(2.0);
    double z = neuron.compute_preactivation({0.0, 0.0});
    NN_ASSERT(z == 2.0, "Preactivation equals bias when inputs are zero");
    NN_ASSERT(std::abs(neuron.predict({0.0, 0.0}) - Activation::sigmoid(2.0)) < 1e-12, "SigmoidNeuron with bias");

    return true;
}

bool test_dense_layer_forward_and_backward() {
    DenseLayer layer(2, 3, "test_dense");
    NN_ASSERT(layer.in_features() == 2, "DenseLayer in_features");
    NN_ASSERT(layer.out_features() == 3, "DenseLayer out_features");
    NN_ASSERT(layer.weights().shape()[0] == 2 && layer.weights().shape()[1] == 3, "W shape");
    NN_ASSERT(layer.bias().shape()[0] == 1 && layer.bias().shape()[1] == 3, "b shape");

    // Set deterministic parameters
    Tensor W = Tensor::from_2d({
        {1.0, 0.0, -1.0},
        {0.0, 2.0,  1.0}
    });
    Tensor b = Tensor::from_2d({{0.5, -0.5, 0.0}});
    layer.set_weights(W);
    layer.set_bias(b);

    // Input batch: 2 samples
    Tensor X = Tensor::from_2d({
        {1.0, 1.0},
        {0.0, 2.0}
    });

    // Forward pass
    Tensor A = layer.forward(X);
    NN_ASSERT(A.shape()[0] == 2 && A.shape()[1] == 3, "DenseLayer output shape (2x3)");

    // Sample 0 linear preactivation:
    // z_0 = [1*1 + 1*0 + 0.5, 1*0 + 1*2 - 0.5, 1*(-1) + 1*1 + 0] = [1.5, 1.5, 0.0]
    NN_ASSERT(std::abs(A(0, 0) - Activation::sigmoid(1.5)) < 1e-12, "A(0,0) value check");
    NN_ASSERT(std::abs(A(0, 2) - 0.5) < 1e-12, "A(0,2) sigmoid(0) is 0.5");

    // Backward pass
    Tensor dL_dA = Tensor::ones({2, 3});
    Tensor dL_dX = layer.backward(dL_dA);
    NN_ASSERT(dL_dX.shape()[0] == 2 && dL_dX.shape()[1] == 2, "dL_dX shape matches input X");
    NN_ASSERT(layer.grad_weights().shape()[0] == 2 && layer.grad_weights().shape()[1] == 3, "grad_W shape");
    NN_ASSERT(layer.grad_bias().shape()[0] == 1 && layer.grad_bias().shape()[1] == 3, "grad_b shape");

    return true;
}

bool test_loss_functions() {
    Tensor y_pred({2, 1}, {0.8, 0.2});
    Tensor y_true({2, 1}, {1.0, 0.0});

    // MSE = ((0.8 - 1.0)^2 + (0.2 - 0.0)^2) / 2 = (0.04 + 0.04) / 2 = 0.04
    double mse = MeanSquaredError::forward(y_pred, y_true);
    NN_ASSERT(std::abs(mse - 0.04) < 1e-12, "MSE forward value matches analytical calculation");

    // Gradient: dL/d_y_pred = (2 / N) * (y_pred - y_true) = (2 / 2) * [-0.2, 0.2] = [-0.2, 0.2]
    Tensor grad = MeanSquaredError::gradient(y_pred, y_true);
    NN_ASSERT(std::abs(grad[0] - (-0.2)) < 1e-12, "MSE gradient index 0");
    NN_ASSERT(std::abs(grad[1] - 0.2) < 1e-12, "MSE gradient index 1");

    return true;
}

bool test_mlp_and_numerical_gradient_verification() {
    // 2 inputs -> 3 hidden -> 1 output
    MultilayerPerceptron mlp({2, 3, 1});
    NN_ASSERT(mlp.num_layers() == 2, "MLP has 2 dense layers");
    // Layer 1: 2*3 + 3 = 9 params. Layer 2: 3*1 + 1 = 4 params. Total = 13 params.
    NN_ASSERT(mlp.total_parameters() == 13, "MLP total parameters count is 13");

    mlp.initialize_parameters(99, 0.6);

    Tensor X = Tensor::from_2d({
        {0.5, -0.3},
        {-0.2, 0.7}
    });
    Tensor Y = Tensor::from_2d({
        {0.8},
        {0.3}
    });

    // 1. Forward pass
    Tensor Y_hat = mlp.forward(X);
    NN_ASSERT(Y_hat.shape()[0] == 2 && Y_hat.shape()[1] == 1, "MLP output shape");

    // 2. Analytical Backward pass
    Tensor dL_dY = MeanSquaredError::gradient(Y_hat, Y);
    mlp.backward(dL_dY);
    Tensor ana_grad = mlp.get_gradient_vector();
    NN_ASSERT(ana_grad.size() == 13, "Analytical gradient vector size matches parameter count");

    // 3. Finite Difference Numerical Verification
    auto loss_eval = [&mlp, &X, &Y](const Tensor& params) -> double {
        MultilayerPerceptron temp = mlp;
        temp.set_parameter_vector(params);
        Tensor pred = temp.forward(X);
        return MeanSquaredError::forward(pred, Y);
    };

    auto grad_eval = [&ana_grad](const Tensor&) -> Tensor {
        return ana_grad;
    };

    Tensor current_params = mlp.get_parameter_vector();
    GradientCheckResult res = GradientChecker::check_vector(loss_eval, grad_eval, current_params, 1e-6, 1e-5);

    NN_ASSERT(res.passed, "Finite difference numerical gradient check PASSED across all 13 parameters");
    NN_ASSERT(res.relative_error < 1e-6, "Gradient check relative error is well below 1e-5");

    return true;
}

bool test_parameter_registry_and_hyperparameters() {
    MultilayerPerceptron mlp({2, 4, 1});
    mlp.initialize_parameters(42, 0.5);

    ParameterRegistry reg;
    reg.inspect_network(mlp);
    NN_ASSERT(reg.total_trainable_parameters() == 17, "ParameterRegistry total count matches 2-4-1 network (17)");
    NN_ASSERT(reg.entries().size() == 4, "4 tensor parameter entries (2 weights + 2 biases)");

    HyperparameterConfig hyper;
    hyper.learning_rate = 0.5;
    hyper.batch_size = 4;
    hyper.num_epochs = 2000;
    NN_ASSERT(hyper.learning_rate == 0.5, "Hyperparameter learning rate recorded");

    std::string p_json = reg.to_json();
    std::string h_json = hyper.to_json();
    NN_ASSERT(p_json.find("TRAINABLE_PARAMETERS") != std::string::npos, "JSON separates trainable parameters");
    NN_ASSERT(h_json.find("HYPERPARAMETERS") != std::string::npos, "JSON separates hyperparameters");

    return true;
}

bool test_xor_learning_acceptance() {
    MultilayerPerceptron mlp({2, 4, 1});
    mlp.initialize_parameters(42, 0.8);

    Tensor X = Tensor::from_2d({
        {0.0, 0.0},
        {0.0, 1.0},
        {1.0, 0.0},
        {1.0, 1.0}
    });

    Tensor Y = Tensor::from_2d({
        {0.0},
        {1.0},
        {1.0},
        {0.0}
    });

    Tensor init_pred = mlp.forward(X);
    double initial_loss = MeanSquaredError::forward(init_pred, Y);

    // Train for 4000 epochs with gradient descent
    double final_loss = 0.0;
    for (size_t ep = 0; ep < 4000; ++ep) {
        final_loss = mlp.train_step(X, Y, 1.0);
    }

    Tensor final_pred = mlp.forward(X);

    // Predeclared acceptance criteria:
    // 1. Final loss must be substantially lower than initial loss (> 90% reduction)
    NN_ASSERT(final_loss < initial_loss * 0.1, "XOR training achieves > 90% loss reduction");
    NN_ASSERT(final_loss < 0.02, "XOR final MSE loss is below 0.02");

    // 2. All 4 XOR outputs must classify correctly at threshold 0.5
    NN_ASSERT(final_pred[0] < 0.2, "XOR(0,0) prediction < 0.2");
    NN_ASSERT(final_pred[1] > 0.8, "XOR(0,1) prediction > 0.8");
    NN_ASSERT(final_pred[2] > 0.8, "XOR(1,0) prediction > 0.8");
    NN_ASSERT(final_pred[3] < 0.2, "XOR(1,1) prediction < 0.2");

    return true;
}

bool test_tanh_and_comparison_infrastructure() {
    // 1. Tanh value at origin
    NN_ASSERT(std::abs(Activation::tanh(0.0) - 0.0) < 1e-12, "tanh(0.0) == 0.0");
    NN_ASSERT(std::abs(Activation::sigmoid(0.0) - 0.5) < 1e-12, "sigmoid(0.0) == 0.5");

    // 2. Analytical derivatives at origin
    NN_ASSERT(std::abs(Activation::tanh_derivative(0.0) - 1.0) < 1e-12, "tanh'(0.0) == 1.0");
    NN_ASSERT(std::abs(Activation::sigmoid_derivative(0.0) - 0.25) < 1e-12, "sigmoid'(0.0) == 0.25");

    // Derivative from post-activation output
    double th_sample = 0.6;
    double d_expected = 1.0 - (th_sample * th_sample); // 0.64
    NN_ASSERT(std::abs(Activation::tanh_derivative_from_output(th_sample) - d_expected) < 1e-12,
              "tanh derivative from output matches 1 - a^2");

    // 3. Tanh odd symmetry: tanh(-z) == -tanh(z)
    std::vector<double> test_z = {0.25, 0.5, 1.0, 2.0, 3.5, 5.0};
    for (double z : test_z) {
        NN_ASSERT(std::abs(Activation::tanh(-z) + Activation::tanh(z)) < 1e-12,
                  "tanh odd symmetry: tanh(-z) == -tanh(z)");
    }

    // 4. Monotonicity checks
    for (size_t i = 0; i < test_z.size() - 1; ++i) {
        NN_ASSERT(Activation::sigmoid(test_z[i]) < Activation::sigmoid(test_z[i+1]),
                  "Sigmoid strict monotonicity");
        NN_ASSERT(Activation::tanh(test_z[i]) < Activation::tanh(test_z[i+1]),
                  "Tanh strict monotonicity");
    }

    // 5. Numerical stability and finite outputs for extreme inputs
    NN_ASSERT(Activation::tanh(100.0) == 1.0, "tanh(+100) saturates cleanly to +1.0");
    NN_ASSERT(Activation::tanh(-100.0) == -1.0, "tanh(-100) saturates cleanly to -1.0");
    NN_ASSERT(std::isfinite(Activation::tanh(1000.0)), "tanh(+1000) is finite");
    NN_ASSERT(std::isfinite(Activation::tanh(-1000.0)), "tanh(-1000) is finite");
    NN_ASSERT(Activation::tanh_derivative(100.0) == 0.0, "tanh derivative at saturation is 0.0");
    NN_ASSERT(Activation::tanh_derivative(-100.0) == 0.0, "tanh derivative at negative saturation is 0.0");

    // 6. Finite-difference numerical gradient verification for Tanh
    const double eps = 1e-6;
    std::vector<double> eval_points = {-4.0, -2.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.5, 4.0};
    for (double z : eval_points) {
        double d_ana = Activation::tanh_derivative(z);
        double d_num = (Activation::tanh(z + eps) - Activation::tanh(z - eps)) / (2.0 * eps);
        double diff = std::abs(d_ana - d_num);
        NN_ASSERT(diff < 1e-6, "Analytical vs finite-difference numerical gradient for tanh");
    }

    // 7. Step threshold & explicit gradient limitation
    NN_ASSERT(Activation::step(-0.0001) == 0.0, "Step negative is 0.0");
    NN_ASSERT(Activation::step(0.0) == 1.0, "Step at 0 is 1.0");
    NN_ASSERT(Activation::step(0.0001) == 1.0, "Step positive is 1.0");
    NN_ASSERT(Activation::step_derivative(-5.0) == 0.0, "Step derivative negative is 0.0");
    NN_ASSERT(Activation::step_derivative(0.0) == 0.0, "Step derivative at origin convention is 0.0");
    NN_ASSERT(Activation::step_derivative(5.0) == 0.0, "Step derivative positive is 0.0");

    // Tensor applications for Tanh and Step Derivative
    Tensor z_t({4}, {-1.0, 0.0, 1.0, 2.0});
    Tensor th_t = Activation::apply_tanh(z_t);
    NN_ASSERT(th_t[1] == 0.0, "Tensor apply_tanh at 0 is 0.0");
    NN_ASSERT(std::abs(th_t[0] + th_t[2]) < 1e-12, "Tensor apply_tanh preserves symmetry");

    Tensor dth_t = Activation::apply_tanh_derivative(z_t);
    NN_ASSERT(std::abs(dth_t[1] - 1.0) < 1e-12, "Tensor apply_tanh_derivative at 0 is 1.0");

    Tensor step_grad_t = Activation::apply_step_derivative(z_t);
    NN_ASSERT(step_grad_t.size() == 4, "Tensor step derivative size match");
    for (size_t k = 0; k < step_grad_t.size(); ++k) {
        NN_ASSERT(step_grad_t[k] == 0.0, "Tensor step derivative is zero everywhere");
    }

    // 8. Activation Comparison Harness Generation and Export
    auto comp_pts = ActivationComparison::generate_comparison(-8.0, 8.0, 0.1);
    NN_ASSERT(comp_pts.size() == 161, "Activation comparison dataset contains exactly 161 evaluation points");
    NN_ASSERT(comp_pts.front().z == -8.0, "Comparison starts at -8.0");
    NN_ASSERT(comp_pts.back().z == 8.0, "Comparison ends at 8.0");

    // Run full comparison to designated Phase 9 directory
    bool run_ok = ActivationComparison::run_full_comparison("outputs/phase9/activation_comparison");
    // Also sync to project root if executed from build tree
    if (std::filesystem::exists("../../../data") || std::filesystem::exists("../../data")) {
        std::string root_dir = std::filesystem::exists("../../../data") ? "../../../outputs/phase9/activation_comparison" : "../../outputs/phase9/activation_comparison";
        ActivationComparison::run_full_comparison(root_dir);
    }
    NN_ASSERT(run_ok, "ActivationComparison run_full_comparison succeeds and exports CSV + SVG");

    return true;
}

int main() {
    std::cout << "=== Running RoadGuard Neural Network Fundamentals Unit Tests ===\n\n";

    bool all_passed = true;
    all_passed &= test_activation_primitives();
    all_passed &= test_tanh_and_comparison_infrastructure();
    all_passed &= test_mcculloch_pitts_logic_gates();
    all_passed &= test_sigmoid_neuron();
    all_passed &= test_dense_layer_forward_and_backward();
    all_passed &= test_loss_functions();
    all_passed &= test_mlp_and_numerical_gradient_verification();
    all_passed &= test_parameter_registry_and_hyperparameters();
    all_passed &= test_xor_learning_acceptance();

    std::cout << "\nTest Results: " << g_nn_passed << " / " << g_nn_total << " checks passed.\n";

    if (all_passed && g_nn_passed == g_nn_total) {
        std::cout << "ALL NEURAL NETWORK FUNDAMENTALS TESTS PASSED SUCCESSFULLY!\n";
        return 0;
    } else {
        std::cerr << "SOME NEURAL NETWORK TESTS FAILED!\n";
        return 1;
    }
}
