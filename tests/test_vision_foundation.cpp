#include "roadguard/fundamentals/convolution.hpp"
#include "roadguard/fundamentals/instance_analysis.hpp"

#include <iostream>
#include <cassert>
#include <cmath>
#include <vector>
#include <fstream>
#include <sstream>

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

// 1. Conv2D forward and exact MAC calculation
void test_conv2d_numerical_calculation() {
    Tensor input({3, 3}, 0.0);
    // [1, 2, 3]
    // [4, 5, 6]
    // [7, 8, 9]
    for (size_t r = 0; r < 3; ++r) {
        for (size_t c = 0; c < 3; ++c) {
            input.at({r, c}) = static_cast<double>(r * 3 + c + 1);
        }
    }

    Tensor kernel({2, 2}, 0.0);
    // [1, 0]
    // [0, 1]
    kernel.at({0, 0}) = 1.0; kernel.at({0, 1}) = 0.0;
    kernel.at({1, 0}) = 0.0; kernel.at({1, 1}) = 1.0;

    // Stride 1, Pad 0 -> Output shape [2, 2]
    // Out[0, 0] = 1*1 + 2*0 + 4*0 + 5*1 = 6.0
    // Out[0, 1] = 2*1 + 3*0 + 5*0 + 6*1 = 8.0
    // Out[1, 0] = 4*1 + 5*0 + 7*0 + 8*1 = 12.0
    // Out[1, 1] = 5*1 + 6*0 + 8*0 + 9*1 = 14.0
    Conv2DConfig cfg{1, 1, 0, 0};
    std::vector<Conv2DStepRecord> trace;
    Tensor out = Conv2D::forward(input, kernel, cfg, &trace);

    bool correct = (out.shape() == std::vector<size_t>{2, 2}) &&
                   (std::abs(out.at({0, 0}) - 6.0) < 1e-12) &&
                   (std::abs(out.at({0, 1}) - 8.0) < 1e-12) &&
                   (std::abs(out.at({1, 0}) - 12.0) < 1e-12) &&
                   (std::abs(out.at({1, 1}) - 14.0) < 1e-12);

    TEST_ASSERT(correct, "Conv2D computes exact manual multiply-accumulate feature map values");
    TEST_ASSERT(trace.size() == 4, "Conv2D produces exact step trace for all output pixels");
}

void test_conv2d_padding_and_stride() {
    Tensor input({3, 3}, 1.0);
    Tensor kernel({2, 2}, 1.0);

    // With pad=1: padded shape is [5, 5].
    // With stride=2: output is (5 - 2)/2 + 1 = 1 + 1 = 2 -> [2, 2].
    Conv2DConfig cfg{2, 2, 1, 1};
    Tensor out = Conv2D::forward(input, kernel, cfg);

    std::vector<size_t> exp_shape = {2, 2};
    TEST_ASSERT(out.shape() == exp_shape, "Conv2D correctly respects padding and stride dimensions");

    // Dimension mismatch validation
    bool caught = false;
    try {
        Tensor bad_in({3, 3, 3}, 1.0);
        Conv2D::forward(bad_in, kernel, cfg);
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    TEST_ASSERT(caught, "Conv2D rejects 3D tensor input with std::invalid_argument");
}

// 2. Conv3D volumetric convolution test
void test_conv3d_volumetric() {
    // Input volume: [3, 3, 3] filled with 2.0
    Tensor input({3, 3, 3}, 2.0);
    // 3D Kernel: [2, 2, 2] filled with 0.5
    Tensor kernel({2, 2, 2}, 0.5);

    // Stride 1, Pad 0 -> Output shape [2, 2, 2]
    // Each output voxel sums 2*2*2 = 8 products of 2.0 * 0.5 = 1.0.
    // Total sum per voxel = 8.0.
    Conv3DConfig cfg{1, 1, 1, 0, 0, 0};
    std::vector<Conv3DStepRecord> trace;
    Tensor out = Conv3D::forward(input, kernel, cfg, &trace);

    bool correct_shape = (out.shape() == std::vector<size_t>{2, 2, 2});
    bool correct_val = true;
    for (size_t i = 0; i < out.size(); ++i) {
        if (std::abs(out[i] - 8.0) > 1e-12) correct_val = false;
    }

    TEST_ASSERT(correct_shape && correct_val, "Conv3D computes exact 3D volumetric convolution output voxels");
    TEST_ASSERT(trace.size() == 8, "Conv3D trace tracks all output voxels across 3 axes");
}

// 3. Instance-Level Analysis Tests
void test_instance_analysis() {
    double img_w = 1000.0;
    double img_h = 500.0;

    InstanceDetection det{
        3, "D40", 0.95, BoundingBox{100.0, 100.0, 300.0, 200.0}
    };

    auto feat = InstanceAnalyzer::analyze_instance(det, img_w, img_h);

    // Width = 200, Height = 100
    // Area = 20000 px
    // Aspect ratio = 200 / 100 = 2.0
    // Relative area = 20000 / (1000 * 500) = 20000 / 500000 = 0.04 (4%)
    bool w_ok = (std::abs(feat.bbox_width_px - 200.0) < 1e-12);
    bool h_ok = (std::abs(feat.bbox_height_px - 100.0) < 1e-12);
    bool area_ok = (std::abs(feat.bbox_area_px - 20000.0) < 1e-12);
    bool aspect_ok = (std::abs(feat.aspect_ratio - 2.0) < 1e-12);
    bool rel_ok = (std::abs(feat.relative_image_area - 0.04) < 1e-12);

    TEST_ASSERT(w_ok && h_ok && area_ok && aspect_ok && rel_ok,
                "InstanceAnalyzer correctly computes pixel geometry and relative image area");

    std::vector<InstanceDetection> frame_dets = {
        det,
        {0, "D00", 0.85, BoundingBox{400.0, 100.0, 450.0, 400.0}}
    };

    auto summary = InstanceAnalyzer::summarize_frame(frame_dets, img_w, img_h);
    TEST_ASSERT(summary.total_instances == 2, "FrameInstanceSummary aggregates total instance count");
    TEST_ASSERT(summary.class_counts["D40"] == 1 && summary.class_counts["D00"] == 1,
                "FrameInstanceSummary tracks per-class distribution correctly");
    TEST_ASSERT(std::abs(summary.mean_confidence - 0.90) < 1e-12,
                "FrameInstanceSummary computes exact mean confidence");
}

// 4. IoU computation test
void test_iou_calculation() {
    BoundingBox b1{0.0, 0.0, 10.0, 10.0};  // Area = 100
    BoundingBox b2{5.0, 0.0, 15.0, 10.0};  // Area = 100
    // Intersection: [5, 10] x [0, 10] -> Area = 50
    // Union = 100 + 100 - 50 = 150
    // IoU = 50 / 150 = 1/3 ~= 0.333333

    double inter_w = std::max(0.0, std::min(b1.x_max, b2.x_max) - std::max(b1.x_min, b2.x_min));
    double inter_h = std::max(0.0, std::min(b1.y_max, b2.y_max) - std::max(b1.y_min, b2.y_min));
    double inter_area = inter_w * inter_h;
    double union_area = b1.area() + b2.area() - inter_area;
    double iou = (union_area > 0.0) ? (inter_area / union_area) : 0.0;

    TEST_ASSERT(std::abs(iou - (1.0 / 3.0)) < 1e-12, "IoU bounding box calculation matches analytical value");
}

// 5. Experiment Registry Integrity
void test_experiment_registry_integrity() {
    std::ifstream ifs;
    std::vector<std::string> candidate_paths = {
        "experiments/EXPERIMENT_REGISTRY.csv",
        "../../../experiments/EXPERIMENT_REGISTRY.csv",
        "../../experiments/EXPERIMENT_REGISTRY.csv",
        "../experiments/EXPERIMENT_REGISTRY.csv",
        "D:/RG/experiments/EXPERIMENT_REGISTRY.csv"
    };

    for (const auto& p : candidate_paths) {
        ifs.open(p);
        if (ifs.is_open()) break;
    }
    TEST_ASSERT(ifs.is_open(), "EXPERIMENT_REGISTRY.csv exists and is readable");

    std::string header;
    std::getline(ifs, header);
    bool has_exp_id = (header.find("experiment_id") != std::string::npos);
    bool has_status = (header.find("status") != std::string::npos);
    bool has_arch = (header.find("architecture") != std::string::npos);

    TEST_ASSERT(has_exp_id && has_status && has_arch, "EXPERIMENT_REGISTRY.csv contains mandatory header columns");

    size_t rows = 0;
    std::string line;
    while (std::getline(ifs, line)) {
        if (!line.empty()) rows++;
    }
    TEST_ASSERT(rows >= 7, "EXPERIMENT_REGISTRY.csv records historical E08 baselines and new Project 23 experiments");
}

int main() {
    std::cout << "=========================================================\n";
    std::cout << " Running Phase 8 Vision Foundation Unit Tests\n";
    std::cout << "=========================================================\n";

    test_conv2d_numerical_calculation();
    test_conv2d_padding_and_stride();
    test_conv3d_volumetric();
    test_instance_analysis();
    test_iou_calculation();
    test_experiment_registry_integrity();

    std::cout << "\n---------------------------------------------------------\n";
    std::cout << " Results: " << g_pass_count << " Passed, " << g_fail_count << " Failed\n";
    std::cout << "=========================================================\n";

    return (g_fail_count == 0) ? 0 : 1;
}
