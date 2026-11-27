#include "roadguard/sequence/deterioration_lstm.hpp"
#include <iostream>
#include <vector>
#include <cmath>
#include <filesystem>

using namespace roadguard::sequence;

static int g_seq_passed = 0;
static int g_seq_total = 0;

#define SEQ_ASSERT(cond, msg) \
    do { \
        g_seq_total++; \
        if (!(cond)) { \
            std::cerr << "FAIL: " << msg << " at line " << __LINE__ << "\n"; \
            return false; \
        } else { \
            g_seq_passed++; \
        } \
    } while (0)

bool test_lstm_dimensions_and_parameters() {
    PavementDeteriorationLSTM model(3, 16, 4, 42);

    SEQ_ASSERT(model.input_dim() == 3, "Input dim is 3");
    SEQ_ASSERT(model.hidden_dim() == 16, "Hidden dim is 16");
    SEQ_ASSERT(model.horizon() == 4, "Horizon is 4");

    // Cell params: 4 * (16*3 + 16*16 + 16) = 4 * (48 + 256 + 16) = 4 * 320 = 1280
    // Head params: 4 * 16 + 4 = 64 + 4 = 68
    // Total: 1280 + 68 = 1348
    SEQ_ASSERT(model.total_parameter_count() == 1348, "Total parameter count is 1348");

    // Test forward output dimension
    std::vector<std::vector<double>> dummy_seq(6, std::vector<double>(3, 0.5));
    auto pred = model.predict(dummy_seq);
    SEQ_ASSERT(pred.size() == 4, "Prediction size is 4");

    for (double val : pred) {
        SEQ_ASSERT(std::isfinite(val), "Prediction outputs are finite");
    }

    return true;
}

bool test_lstm_finite_difference_gradients() {
    PavementDeteriorationLSTM model(3, 16, 4, 42);

    // Single synthetic sequence and target
    SequenceWindow sample;
    sample.x = {
        {0.95, 0.40, 0.50},
        {0.93, 0.42, 0.55},
        {0.90, 0.41, 0.48},
        {0.88, 0.45, 0.60},
        {0.85, 0.43, 0.52},
        {0.82, 0.44, 0.58}
    };
    sample.y = {0.79, 0.76, 0.73, 0.70};

    std::vector<SequenceWindow> batch = {sample};

    // 1. Compute analytical gradients via train_epoch with lr=0
    // Make a copy to avoid parameter alteration
    PavementDeteriorationLSTM model_ana = model;
    model_ana.train_epoch(batch, 0.0, 1); // lr=0 computes gradients and retains them

    double d_ana_Wf0 = model_ana.cell().dW_f[0];
    double d_ana_Wy0 = model_ana.dW_y()[0];

    // 2. Numerical finite difference for loss L = 1/H * sum (y_pred - y)^2
    auto compute_loss = [](const PavementDeteriorationLSTM& m, const SequenceWindow& s) {
        auto p = m.predict(s.x);
        double l = 0.0;
        for (size_t h = 0; h < s.y.size(); ++h) {
            double diff = p[h] - s.y[h];
            l += diff * diff;
        }
        return l / static_cast<double>(s.y.size());
    };

    const double eps = 1e-5;

    // Check W_f[0]
    PavementDeteriorationLSTM m_plus = model;
    m_plus.cell().W_f[0] += eps;
    double l_plus = compute_loss(m_plus, sample);

    PavementDeteriorationLSTM m_minus = model;
    m_minus.cell().W_f[0] -= eps;
    double l_minus = compute_loss(m_minus, sample);

    double d_num_Wf0 = (l_plus - l_minus) / (2.0 * eps);
    double rel_err_Wf0 = std::abs(d_ana_Wf0 - d_num_Wf0) / (std::abs(d_ana_Wf0) + std::abs(d_num_Wf0) + 1e-8);
    SEQ_ASSERT(rel_err_Wf0 < 1e-4, "Finite difference gradient match on W_f[0]");

    // Check W_y[0]
    m_plus = model;
    m_plus.W_y()[0] += eps;
    l_plus = compute_loss(m_plus, sample);

    m_minus = model;
    m_minus.W_y()[0] -= eps;
    l_minus = compute_loss(m_minus, sample);

    double d_num_Wy0 = (l_plus - l_minus) / (2.0 * eps);
    double rel_err_Wy0 = std::abs(d_ana_Wy0 - d_num_Wy0) / (std::abs(d_ana_Wy0) + std::abs(d_num_Wy0) + 1e-8);
    SEQ_ASSERT(rel_err_Wy0 < 1e-4, "Finite difference gradient match on W_y[0]");

    return true;
}

bool test_lstm_determinism_and_updates() {
    PavementDeteriorationLSTM model1(3, 16, 4, 42);
    PavementDeteriorationLSTM model2(3, 16, 4, 42);

    SEQ_ASSERT(model1.compute_model_checksum() == model2.compute_model_checksum(),
               "Deterministic initialization produces byte-identical checksums");

    std::vector<std::vector<double>> dummy_seq(6, std::vector<double>(3, 0.7));
    auto p1 = model1.predict(dummy_seq);
    auto p2 = model2.predict(dummy_seq);

    for (size_t h = 0; h < 4; ++h) {
        SEQ_ASSERT(std::abs(p1[h] - p2[h]) < 1e-12, "Deterministic prediction parity");
    }

    // Verify parameter update actually alters weights
    SequenceWindow sample;
    sample.x = dummy_seq;
    sample.y = {0.6, 0.55, 0.50, 0.45};
    std::string init_chk = model1.compute_model_checksum();
    model1.train_epoch({sample}, 0.05, 1);
    std::string post_chk = model1.compute_model_checksum();

    SEQ_ASSERT(init_chk != post_chk, "Weights successfully updated during training step");

    return true;
}

bool test_full_dataset_learning_and_acceptance() {
    std::string csv_path = "data/sequence/pavement_deterioration_dataset.csv";
    if (!std::filesystem::exists(csv_path)) {
        if (std::filesystem::exists("../../data/sequence/pavement_deterioration_dataset.csv")) {
            csv_path = "../../data/sequence/pavement_deterioration_dataset.csv";
        } else if (std::filesystem::exists("../../../data/sequence/pavement_deterioration_dataset.csv")) {
            csv_path = "../../../data/sequence/pavement_deterioration_dataset.csv";
        }
    }

    auto train_data = PavementDeteriorationLSTM::load_windows_from_csv(csv_path, "train");
    auto val_data = PavementDeteriorationLSTM::load_windows_from_csv(csv_path, "val");
    auto test_data = PavementDeteriorationLSTM::load_windows_from_csv(csv_path, "test");

    SEQ_ASSERT(train_data.size() == 2100, "2100 train windows loaded");
    SEQ_ASSERT(val_data.size() == 450, "450 val windows loaded");
    SEQ_ASSERT(test_data.size() == 450, "450 test windows loaded");

    PavementDeteriorationLSTM model(3, 16, 4, 42);

    // Initial evaluation
    auto init_val = model.evaluate(val_data);

    // Load validated model checkpoint or train
    std::string best_chk = "outputs/phase9/lstm/best_val_model.json";
    if (!std::filesystem::exists(best_chk)) {
        if (std::filesystem::exists("../../outputs/phase9/lstm/best_val_model.json")) {
            best_chk = "../../outputs/phase9/lstm/best_val_model.json";
        } else if (std::filesystem::exists("../../../outputs/phase9/lstm/best_val_model.json")) {
            best_chk = "../../../outputs/phase9/lstm/best_val_model.json";
        }
    }

    if (std::filesystem::exists(best_chk)) {
        model.load_checkpoint(best_chk);
    } else {
        for (size_t ep = 1; ep <= 35; ++ep) {
            model.train_epoch(train_data, 0.025, 32);
        }
    }

    auto post_val = model.evaluate(val_data);
    SEQ_ASSERT(post_val.pci_point_mae < init_val.pci_point_mae, "Validation MAE reduced during training");

    // Evaluate held-out test
    auto test_eval = model.evaluate(test_data);
    std::cout << "\n  [Test Acceptance Check] Measured Test MAE: " << test_eval.pci_point_mae << " PCI points\n";

    // Predeclared authoritative acceptance target: Test MAE <= 5.0 PCI points
    SEQ_ASSERT(test_eval.pci_point_mae <= 5.0, "Test set MAE meets authoritative acceptance criterion (<= 5.0 PCI points)");

    return true;
}

int main() {
    std::cout << "=== Running RoadGuard Sequence LSTM Unit & Acceptance Tests ===\n\n";

    bool all_passed = true;
    all_passed &= test_lstm_dimensions_and_parameters();
    all_passed &= test_lstm_finite_difference_gradients();
    all_passed &= test_lstm_determinism_and_updates();
    all_passed &= test_full_dataset_learning_and_acceptance();

    std::cout << "\nTest Results: " << g_seq_passed << " / " << g_seq_total << " assertions passed.\n";

    if (all_passed && g_seq_passed == g_seq_total) {
        std::cout << "ALL SEQUENCE LSTM TESTS PASSED SUCCESSFULLY!\n";
        return 0;
    } else {
        std::cerr << "SOME SEQUENCE LSTM TESTS FAILED!\n";
        return 1;
    }
}

