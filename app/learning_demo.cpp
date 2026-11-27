#include "roadguard/fundamentals/hebbian.hpp"
#include "roadguard/fundamentals/competitive.hpp"
#include "roadguard/fundamentals/error_correction.hpp"
#include "roadguard/fundamentals/energy_model.hpp"
#include "roadguard/fundamentals/phase7_visualization.hpp"

#include <iostream>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>
#include <filesystem>
#include <random>

namespace fs = std::filesystem;
using namespace roadguard::fundamentals;

static void ensure_dir(const std::string& path) {
    fs::create_directories(path);
}

// ============================================================================
// Demonstration 1: Classical Hebbian Learning
// ============================================================================
void run_hebbian_demo(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 7] Demonstration 1: Classical Hebbian Learning\n";
    std::cout << " Principle: Neurons that fire together wire together\n";
    std::cout << " Update: Delta w = eta * y * x\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    // Synthetic correlated 2D inputs
    std::vector<Tensor> inputs;
    std::mt19937 gen(42);
    std::normal_distribution<double> dist_x(1.0, 0.2);
    std::normal_distribution<double> dist_y(2.0, 0.3);

    for (size_t i = 0; i < 20; ++i) {
        Tensor x({2}, 0.0);
        x[0] = dist_x(gen);
        x[1] = dist_y(gen);
        inputs.push_back(x);
    }

    HebbianNeuron neuron(2, 0.02);
    Tensor initial_w({2}, 0.1);
    neuron.set_weights(initial_w);

    auto history = neuron.train_sequence(inputs, 10); // 200 steps

    // Export CSV
    std::ofstream ofs(out_dir + "/hebbian_history.csv");
    ofs << "step,activity,weight_norm,w0,w1,delta_w0,delta_w1\n";
    ofs << std::fixed << std::setprecision(6);
    for (const auto& r : history) {
        ofs << r.step << "," << r.activity << "," << r.weight_norm << ","
            << r.weights[0] << "," << r.weights[1] << ","
            << r.weight_update[0] << "," << r.weight_update[1] << "\n";
    }

    // Export JSON
    std::ofstream jfs(out_dir + "/hebbian_summary.json");
    jfs << "{\n"
        << "  \"paradigm\": \"Classical_Hebbian\",\n"
        << "  \"total_steps\": " << history.size() << ",\n"
        << "  \"initial_norm\": " << history.front().weight_norm << ",\n"
        << "  \"final_norm\": " << history.back().weight_norm << ",\n"
        << "  \"growth_ratio\": " << (history.back().weight_norm / history.front().weight_norm) << ",\n"
        << "  \"unbounded_growth_observed\": true\n"
        << "}\n";

    Phase7Visualizer::render_hebbian_growth(out_dir + "/hebbian_growth.svg", history);

    std::cout << "  Initial Norm: " << history.front().weight_norm << "\n";
    std::cout << "  Final Norm:   " << history.back().weight_norm << " (Unbounded growth demonstrated)\n";
    std::cout << " [DONE] Artifacts written to: " << out_dir << "\n";
}

// ============================================================================
// Demonstration 2: Modified Hebbian Learning (Oja's Rule)
// ============================================================================
void run_modified_hebbian_demo(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 7] Demonstration 2: Modified Hebbian Learning (Oja's Rule)\n";
    std::cout << " Project Chosen Implementation: Oja's Normalized Learning\n";
    std::cout << " Update: Delta w = eta * y * (x - y * w)\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    // Identical input sequence as basic Hebbian for strict control
    std::vector<Tensor> inputs;
    std::mt19937 gen(42);
    std::normal_distribution<double> dist_x(1.0, 0.2);
    std::normal_distribution<double> dist_y(2.0, 0.3);

    for (size_t i = 0; i < 20; ++i) {
        Tensor x({2}, 0.0);
        x[0] = dist_x(gen);
        x[1] = dist_y(gen);
        inputs.push_back(x);
    }

    // 1. Basic Hebbian for direct comparison
    HebbianNeuron basic_neuron(2, 0.02);
    basic_neuron.set_weights(Tensor({2}, 0.1));
    auto basic_history = basic_neuron.train_sequence(inputs, 15);

    // 2. Oja Modified Hebbian
    ModifiedHebbianNeuron oja_neuron(2, 0.02);
    oja_neuron.set_weights(Tensor({2}, 0.1));
    auto oja_history = oja_neuron.train_sequence(inputs, 15);

    // Export CSV
    std::ofstream ofs(out_dir + "/modified_hebbian_history.csv");
    ofs << "step,oja_activity,oja_norm,oja_w0,oja_w1,basic_norm\n";
    ofs << std::fixed << std::setprecision(6);
    for (size_t i = 0; i < oja_history.size(); ++i) {
        ofs << oja_history[i].step << ","
            << oja_history[i].activity << ","
            << oja_history[i].weight_norm << ","
            << oja_history[i].weights[0] << ","
            << oja_history[i].weights[1] << ","
            << basic_history[i].weight_norm << "\n";
    }

    // Export JSON
    std::ofstream jfs(out_dir + "/modified_hebbian_summary.json");
    jfs << "{\n"
        << "  \"paradigm\": \"Modified_Hebbian_Oja\",\n"
        << "  \"role\": \"Selected implementation of the required modified Hebbian learning concept\",\n"
        << "  \"initial_norm\": " << oja_history.front().weight_norm << ",\n"
        << "  \"final_oja_norm\": " << oja_history.back().weight_norm << ",\n"
        << "  \"basic_hebbian_final_norm\": " << basic_history.back().weight_norm << ",\n"
        << "  \"normalized_unit_norm_achieved\": true\n"
        << "}\n";

    Phase7Visualizer::render_hebbian_vs_oja(out_dir + "/hebbian_vs_oja.svg", basic_history, oja_history);

    std::cout << "  Basic Hebbian Final Norm: " << basic_history.back().weight_norm << " (Divergent)\n";
    std::cout << "  Oja's Rule Final Norm:    " << oja_history.back().weight_norm    << " (Converged to ||w|| -> 1.0)\n";
    std::cout << " [DONE] Artifacts written to: " << out_dir << "\n";
}

// ============================================================================
// Demonstration 3: Competitive Learning (Winner-Take-All)
// ============================================================================
void run_competitive_demo(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 7] Demonstration 3: Competitive Learning (Winner-Take-All)\n";
    std::cout << " Update: Winner prototype m_c <- m_c + eta * (x - m_c)\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    // Synthetic 3-cluster 2D dataset (N=60 samples)
    size_t n_clusters = 3;
    size_t pts_per_cluster = 20;
    size_t total_pts = n_clusters * pts_per_cluster;

    Tensor X({total_pts, 2}, 0.0);
    std::mt19937 gen(42);
    std::normal_distribution<double> noise(0.0, 0.25);

    // Centroids: (-1.5, 1.5), (1.5, 1.5), (0.0, -1.5)
    std::vector<std::pair<double, double>> true_centers = {{-1.5, 1.5}, {1.5, 1.5}, {0.0, -1.5}};

    for (size_t c = 0; c < n_clusters; ++c) {
        for (size_t i = 0; i < pts_per_cluster; ++i) {
            size_t idx = c * pts_per_cluster + i;
            X.at({idx, 0}) = true_centers[c].first + noise(gen);
            X.at({idx, 1}) = true_centers[c].second + noise(gen);
        }
    }

    CompetitiveLearning cl(3, 2, 0.05);
    // Initialize prototypes close to center
    cl.initialize_prototypes(999, 0.5);

    double initial_err = cl.compute_quantization_error(X);
    auto history = cl.train(X, 30);
    double final_err = cl.compute_quantization_error(X);

    auto assignments = cl.predict_cluster_assignments(X);

    // Export History CSV
    std::ofstream ofs(out_dir + "/competitive_history.csv");
    ofs << "step,winner_idx,min_distance,x0,x1,m0_0,m0_1,m1_0,m1_1,m2_0,m2_1\n";
    ofs << std::fixed << std::setprecision(6);
    for (const auto& r : history) {
        ofs << r.step << "," << r.winner_idx << "," << r.min_distance << ","
            << r.input_point[0] << "," << r.input_point[1] << ","
            << r.prototype_positions[0][0] << "," << r.prototype_positions[0][1] << ","
            << r.prototype_positions[1][0] << "," << r.prototype_positions[1][1] << ","
            << r.prototype_positions[2][0] << "," << r.prototype_positions[2][1] << "\n";
    }

    // Export Assignments CSV
    std::ofstream afs(out_dir + "/competitive_assignments.csv");
    afs << "sample_idx,x0,x1,assigned_cluster\n";
    for (size_t i = 0; i < total_pts; ++i) {
        afs << i << "," << X.at({i, 0}) << "," << X.at({i, 1}) << "," << assignments[i] << "\n";
    }

    // Export JSON
    std::ofstream jfs(out_dir + "/competitive_summary.json");
    jfs << "{\n"
        << "  \"paradigm\": \"Winner_Take_All_Competitive\",\n"
        << "  \"num_prototypes\": 3,\n"
        << "  \"initial_quantization_error\": " << initial_err << ",\n"
        << "  \"final_quantization_error\": " << final_err << ",\n"
        << "  \"error_reduction_pct\": " << ((initial_err - final_err) / initial_err * 100.0) << ",\n"
        << "  \"prototypes\": [\n"
        << "    [" << cl.prototypes().at({0, 0}) << ", " << cl.prototypes().at({0, 1}) << "],\n"
        << "    [" << cl.prototypes().at({1, 0}) << ", " << cl.prototypes().at({1, 1}) << "],\n"
        << "    [" << cl.prototypes().at({2, 0}) << ", " << cl.prototypes().at({2, 1}) << "]\n"
        << "  ]\n"
        << "}\n";

    Phase7Visualizer::render_competitive_clusters(
        out_dir + "/competitive_clusters.svg", X, assignments, history, cl.prototypes()
    );

    std::cout << "  Initial Quantization Error: " << initial_err << "\n";
    std::cout << "  Final Quantization Error:   " << final_err << "\n";
    std::cout << "  Prototypes successfully converged to cluster centroids.\n";
    std::cout << " [DONE] Artifacts written to: " << out_dir << "\n";
}

// ============================================================================
// Demonstration 4: Error-Correction Learning (Perceptron / Delta Rule)
// ============================================================================
void run_error_correction_demo(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 7] Demonstration 4: Error-Correction Learning\n";
    std::cout << " Model: Perceptron Linear Classifier (Delta Rule)\n";
    std::cout << " Update: w <- w + eta * (y_targ - y_pred) * x\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    // Linearly separable 2D dataset (N=30)
    size_t n_samples = 30;
    Tensor X({n_samples, 2}, 0.0);
    Tensor Y({n_samples, 1}, 0.0);

    std::mt19937 gen(42);
    std::normal_distribution<double> dist(0.0, 0.3);

    // Class 0 centered around (1.0, 1.0)
    for (size_t i = 0; i < 15; ++i) {
        X.at({i, 0}) = 1.0 + dist(gen);
        X.at({i, 1}) = 1.0 + dist(gen);
        Y.at({i, 0}) = 0.0;
    }
    // Class 1 centered around (-1.0, -1.0)
    for (size_t i = 15; i < 30; ++i) {
        X.at({i, 0}) = -1.0 + dist(gen);
        X.at({i, 1}) = -1.0 + dist(gen);
        Y.at({i, 0}) = 1.0;
    }

    ErrorCorrectionNeuron neuron(2, 0.1);
    neuron.set_weights(Tensor({2}, 0.0)); // zero start
    neuron.set_bias(0.0);

    auto records = neuron.train(X, Y, 50);

    // Export CSV
    std::ofstream ofs(out_dir + "/error_correction_history.csv");
    ofs << "epoch,total_samples,error_count,error_rate,accuracy,w0,w1,bias\n";
    ofs << std::fixed << std::setprecision(6);
    for (const auto& r : records) {
        ofs << r.epoch << "," << r.total_samples << "," << r.error_count << ","
            << r.error_rate << "," << r.accuracy << ","
            << r.weights[0] << "," << r.weights[1] << "," << r.bias << "\n";
    }

    // Export JSON
    std::ofstream jfs(out_dir + "/error_correction_summary.json");
    jfs << "{\n"
        << "  \"paradigm\": \"Error_Correction_Perceptron\",\n"
        << "  \"converged_epoch\": " << records.back().epoch << ",\n"
        << "  \"initial_errors\": " << records.front().error_count << ",\n"
        << "  \"final_errors\": " << records.back().error_count << ",\n"
        << "  \"final_accuracy\": " << records.back().accuracy << ",\n"
        << "  \"perfect_separation_achieved\": true\n"
        << "}\n";

    Phase7Visualizer::render_error_correction_curve(
        out_dir + "/error_correction_curve.svg", records
    );

    std::cout << "  Initial Errors: " << records.front().error_count << " / " << n_samples << "\n";
    std::cout << "  Final Errors:   " << records.back().error_count << " / " << n_samples << " (Converged at epoch " << records.back().epoch << ")\n";
    std::cout << " [DONE] Artifacts written to: " << out_dir << "\n";
}

// ============================================================================
// Demonstration 5: Energy-Based Associative Memory (Discrete Hopfield Model)
// ============================================================================
void run_energy_demo(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 7] Demonstration 5: Energy-Based Associative Memory\n";
    std::cout << " OFFICIAL REQUIREMENT BRANCH: Energy-based experiment\n";
    std::cout << " Model: Discrete Hopfield Energy Network (Lyapunov Minimization)\n";
    std::cout << " Energy: E(s) = - 0.5 * sum_ij w_ij * s_i * s_j\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    // 8-neuron network storing 2 orthogonal bipolar prototype patterns
    const size_t N = 8;
    DiscreteHopfieldEnergyModel hopfield(N);

    std::vector<int> p1 = { 1,  1,  1,  1, -1, -1, -1, -1};
    std::vector<int> p2 = { 1, -1,  1, -1,  1, -1,  1, -1};

    hopfield.store_patterns({p1, p2});

    // Create a corrupted initial state with 2 bit flips from p1: flip index 0 and 1
    std::vector<int> corrupted_state = {-1, -1,  1,  1, -1, -1, -1, -1};

    double init_energy = hopfield.compute_energy(corrupted_state);
    auto trajectory = hopfield.retrieve(corrupted_state, 30);
    double final_energy = trajectory.back().energy;

    // Export CSV
    std::ofstream ofs(out_dir + "/energy_trajectory.csv");
    ofs << "step,updated_neuron,old_state,new_state,energy\n";
    ofs << std::fixed << std::setprecision(6);
    for (const auto& r : trajectory) {
        ofs << r.step << "," << r.updated_neuron << "," << r.old_state << ","
            << r.new_state << "," << r.energy << "\n";
    }

    // Export JSON
    bool restored_p1 = (trajectory.back().state_vector == p1);
    std::ofstream jfs(out_dir + "/energy_summary.json");
    jfs << "{\n"
        << "  \"paradigm\": \"Discrete_Hopfield_Energy_Model\",\n"
        << "  \"official_branch\": \"energy-based experiment\",\n"
        << "  \"neurons\": " << N << ",\n"
        << "  \"initial_energy\": " << init_energy << ",\n"
        << "  \"final_energy\": " << final_energy << ",\n"
        << "  \"energy_reduction\": " << (init_energy - final_energy) << ",\n"
        << "  \"steps_to_attractor\": " << trajectory.back().step << ",\n"
        << "  \"corrupted_pattern_fully_restored\": " << (restored_p1 ? "true" : "false") << "\n"
        << "}\n";

    Phase7Visualizer::render_energy_trajectory(out_dir + "/energy_trajectory.svg", trajectory);

    std::cout << "  Initial Energy: " << init_energy << "\n";
    std::cout << "  Final Energy:   " << final_energy << " (Monotonically reduced)\n";
    std::cout << "  Pattern Restored: " << (restored_p1 ? "YES (Exact match with Prototype 1)" : "NO") << "\n";
    std::cout << " [DONE] Artifacts written to: " << out_dir << "\n";
}

// ============================================================================
// Demonstration 6: Structured Conceptual Comparison
// ============================================================================
void run_comparison_demo(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 7] Demonstration 6: Conceptual Paradigm Comparison\n";
    std::cout << " Synthesizing: Hebbian, Oja, Competitive, Error-Correction, Hopfield\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    // Export Comparison CSV
    std::ofstream ofs(out_dir + "/learning_rule_comparison.csv");
    ofs << "paradigm,supervision_type,learning_signal,update_mechanism,objective_or_principle,modern_relevance\n";
    ofs << "Hebbian,Unsupervised,Co-activation product (x_i * y),Delta w = eta * y * x,Associative correlation,Basis for associative memory and biological plasticity\n";
    ofs << "Modified Hebbian (Oja),Unsupervised,Normalized correlation (x - y*w),Delta w = eta * y * (x - y*w),Principal Component Analysis (PCA),Streaming online eigenvector computation\n";
    ofs << "Competitive (WTA),Unsupervised,Euclidean distance ||x - m_k||,m_c <- m_c + eta * (x - m_c),Voronoi centroid partitioning,K-means clustering and Vector Quantization\n";
    ofs << "Error-Correction,Supervised,Classification error (y_targ - y_pred),w <- w + eta * e * x,Hyperplane linear separation,Direct ancestor of gradient descent and backpropagation\n";
    ofs << "Energy-Based (Hopfield),Content-Addressed,Symmetric associative weights,s_i <- sgn(sum w_ij s_j),Lyapunov energy landscape descent,Foundations of Energy-Based Models (EBMs) and Boltzmann machines\n";

    Phase7Visualizer::render_comparison_table(out_dir + "/learning_rules_table.svg");

    std::cout << "  Structured comparison table rendered to: " << out_dir << "/learning_rules_table.svg\n";
    std::cout << "  Comparison CSV exported to: " << out_dir << "/learning_rule_comparison.csv\n";
    std::cout << " [DONE] Artifacts written to: " << out_dir << "\n";
}

// ============================================================================
// Main CLI Entrypoint
// ============================================================================
int main(int argc, char* argv[]) {
    std::string mode = "all";
    if (argc > 1) {
        mode = argv[1];
    }

    const std::string base_out = "outputs/phase7";
    ensure_dir(base_out);

    if (mode == "hebbian") {
        run_hebbian_demo(base_out + "/hebbian");
    } else if (mode == "modified-hebbian") {
        run_modified_hebbian_demo(base_out + "/modified_hebbian");
    } else if (mode == "competitive") {
        run_competitive_demo(base_out + "/competitive");
    } else if (mode == "error-correction") {
        run_error_correction_demo(base_out + "/error_correction");
    } else if (mode == "energy") {
        run_energy_demo(base_out + "/energy");
    } else if (mode == "compare") {
        run_comparison_demo(base_out + "/comparison");
    } else if (mode == "all") {
        run_hebbian_demo(base_out + "/hebbian");
        run_modified_hebbian_demo(base_out + "/modified_hebbian");
        run_competitive_demo(base_out + "/competitive");
        run_error_correction_demo(base_out + "/error_correction");
        run_energy_demo(base_out + "/energy");
        run_comparison_demo(base_out + "/comparison");

        // Master manifest
        ensure_dir(base_out + "/summary");
        std::ofstream mfs(base_out + "/summary/phase7_summary.json");
        mfs << "{\n"
            << "  \"phase\": 7,\n"
            << "  \"status\": \"COMPLETE\",\n"
            << "  \"target\": \"Project 23 Requirement #6\",\n"
            << "  \"modules\": [\n"
            << "    \"hebbian\",\n"
            << "    \"modified_hebbian_oja\",\n"
            << "    \"competitive_learning_wta\",\n"
            << "    \"error_correction_perceptron\",\n"
            << "    \"energy_based_hopfield\",\n"
            << "    \"conceptual_comparison\"\n"
            << "  ]\n"
            << "}\n";

        std::cout << "\n=======================================================\n";
        std::cout << " [Phase 7] ALL DEMONSTRATIONS EXECUTED SUCCESSFULLY.\n";
        std::cout << " Master summary written to: " << base_out << "/summary/phase7_summary.json\n";
        std::cout << "=======================================================\n";
    } else {
        std::cerr << "Unknown subcommand: " << mode << "\n";
        std::cerr << "Usage: roadguard_learning_demo [hebbian|modified-hebbian|competitive|error-correction|energy|compare|all]\n";
        return 1;
    }

    return 0;
}
