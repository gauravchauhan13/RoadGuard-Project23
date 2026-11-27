#include "roadguard/fundamentals/convolution.hpp"
#include "roadguard/fundamentals/instance_analysis.hpp"
#include "roadguard/fundamentals/phase8_visualization.hpp"

#include <iostream>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>
#include <filesystem>

namespace fs = std::filesystem;
using namespace roadguard::fundamentals;

static void ensure_dir(const std::string& path) {
    fs::create_directories(path);
}

// ============================================================================
// Demonstration 1: 2D Spatial Convolution
// ============================================================================
void run_conv2d_demo(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 8] Demonstration 1: 2D Spatial Convolution\n";
    std::cout << " Features: Sliding window, padding, stride, multiply-accumulate\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    // 5x5 Input Image (Simulated edge/crack pattern)
    Tensor input({5, 5}, 0.0);
    // Fill horizontal line / crack
    input.at({0, 0}) = 10; input.at({0, 1}) = 10; input.at({0, 2}) = 10; input.at({0, 3}) = 10; input.at({0, 4}) = 10;
    input.at({1, 0}) = 20; input.at({1, 1}) = 20; input.at({1, 2}) = 20; input.at({1, 3}) = 20; input.at({1, 4}) = 20;
    input.at({2, 0}) = 80; input.at({2, 1}) = 90; input.at({2, 2}) = 95; input.at({2, 3}) = 90; input.at({2, 4}) = 80;
    input.at({3, 0}) = 20; input.at({3, 1}) = 20; input.at({3, 2}) = 20; input.at({3, 3}) = 20; input.at({3, 4}) = 20;
    input.at({4, 0}) = 10; input.at({4, 1}) = 10; input.at({4, 2}) = 10; input.at({4, 3}) = 10; input.at({4, 4}) = 10;

    // 3x3 Edge Detection Kernel (Sobel-like horizontal edge)
    Tensor kernel({3, 3}, 0.0);
    kernel.at({0, 0}) = -1; kernel.at({0, 1}) = -2; kernel.at({0, 2}) = -1;
    kernel.at({1, 0}) =  0; kernel.at({1, 1}) =  0; kernel.at({1, 2}) =  0;
    kernel.at({2, 0}) =  1; kernel.at({2, 1}) =  2; kernel.at({2, 2}) =  1;

    Conv2DConfig cfg{1, 1, 0, 0}; // Stride 1, Pad 0 -> Output 3x3
    std::vector<Conv2DStepRecord> trace;
    Tensor output = Conv2D::forward(input, kernel, cfg, &trace);

    // Export CSV
    std::ofstream ofs(out_dir + "/2d_convolution_steps.csv");
    ofs << "out_row,out_col,mac_sum,patch_values,kernel_weights,products\n";
    for (const auto& r : trace) {
        ofs << r.out_r << "," << r.out_c << "," << r.mac_sum << ",\"";
        for (size_t i = 0; i < r.input_patch.size(); ++i) {
            ofs << r.input_patch[i] << (i + 1 < r.input_patch.size() ? " " : "");
        }
        ofs << "\",\"";
        for (size_t i = 0; i < r.kernel_weights.size(); ++i) {
            ofs << r.kernel_weights[i] << (i + 1 < r.kernel_weights.size() ? " " : "");
        }
        ofs << "\",\"";
        for (size_t i = 0; i < r.element_products.size(); ++i) {
            ofs << r.element_products[i] << (i + 1 < r.element_products.size() ? " " : "");
        }
        ofs << "\"\n";
    }

    // Export JSON summary
    std::ofstream jfs(out_dir + "/convolution_summary.json");
    jfs << "{\n"
        << "  \"task\": \"2D_Spatial_Convolution\",\n"
        << "  \"input_shape\": [5, 5],\n"
        << "  \"kernel_shape\": [3, 3],\n"
        << "  \"output_shape\": [3, 3],\n"
        << "  \"stride\": [1, 1],\n"
        << "  \"padding\": [0, 0],\n"
        << "  \"total_mac_operations\": " << trace.size() << ",\n"
        << "  \"sample_pixel_mac_0_0\": " << trace[0].mac_sum << "\n"
        << "}\n";

    // SVG visualization
    Phase8Visualizer::render_2d_convolution(
        out_dir + "/2d_convolution.svg", input, kernel, output, trace[0]
    );

    std::cout << "  Input: [5x5], Kernel: [3x3], Output: [3x3]\n";
    std::cout << "  Sample Output Pixel (0, 0) MAC sum = " << trace[0].mac_sum << "\n";
    std::cout << " [DONE] Artifacts written to: " << out_dir << "\n";
}

// ============================================================================
// Demonstration 2: 3D Volumetric Convolution
// ============================================================================
void run_conv3d_demo(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 8] Demonstration 2: 3D Volumetric Convolution\n";
    std::cout << " Features: Depth/temporal axis sliding window, [D, H, W]\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    // 3D Input Volume: 4 time frames of 4x4 spatial patches [4, 4, 4]
    Tensor input({4, 4, 4}, 1.0);
    for (size_t d = 0; d < 4; ++d) {
        for (size_t r = 0; r < 4; ++r) {
            for (size_t c = 0; c < 4; ++c) {
                input.at({d, r, c}) = static_cast<double>((d + 1) * 10 + r + c);
            }
        }
    }

    // 3D Spatiotemporal Kernel: [2, 2, 2]
    Tensor kernel({2, 2, 2}, 0.5);

    Conv3DConfig cfg{1, 1, 1, 0, 0, 0}; // Stride 1, Pad 0 -> Output [3, 3, 3]
    std::vector<Conv3DStepRecord> trace;
    Tensor output = Conv3D::forward(input, kernel, cfg, &trace);

    // Export CSV
    std::ofstream ofs(out_dir + "/3d_convolution_steps.csv");
    ofs << "out_depth,out_row,out_col,mac_sum\n";
    for (const auto& r : trace) {
        ofs << r.out_d << "," << r.out_r << "," << r.out_c << "," << r.mac_sum << "\n";
    }

    Phase8Visualizer::render_3d_convolution(
        out_dir + "/3d_convolution.svg", input, kernel, output
    );

    std::cout << "  Input Volume: [4x4x4], Kernel: [2x2x2], Output Volume: [3x3x3]\n";
    std::cout << "  Total Output Voxels computed: " << trace.size() << "\n";
    std::cout << " [DONE] Artifacts written to: " << out_dir << "\n";
}

// ============================================================================
// Demonstration 3: Instance-Level Analysis Foundation
// ============================================================================
void run_instance_demo(const std::string& out_dir) {
    std::cout << "\n=======================================================\n";
    std::cout << " [Phase 8] Demonstration 3: Instance-Level Geometry Analysis\n";
    std::cout << " Features: Box dimensions, aspect ratio, relative area (px space)\n";
    std::cout << "=======================================================\n";

    ensure_dir(out_dir);

    double img_w = 1280.0;
    double img_h = 720.0;

    std::vector<InstanceDetection> detections = {
        {0, "D00", 0.88, BoundingBox{120.0, 300.0, 160.0, 520.0}}, // Longitudinal crack (tall)
        {1, "D10", 0.79, BoundingBox{450.0, 400.0, 680.0, 440.0}}, // Transverse crack (wide)
        {2, "D20", 0.84, BoundingBox{800.0, 420.0, 950.0, 580.0}}, // Alligator crack (area)
        {3, "D40", 0.92, BoundingBox{320.0, 480.0, 440.0, 590.0}}  // Pothole
    };

    auto summary = InstanceAnalyzer::summarize_frame(detections, img_w, img_h);

    // Export Instance Features CSV
    std::ofstream ofs(out_dir + "/instance_features.csv");
    ofs << "instance_idx,class_id,class_name,confidence,width_px,height_px,aspect_ratio,area_px,relative_image_area\n";
    ofs << std::fixed << std::setprecision(6);
    for (size_t i = 0; i < summary.instances.size(); ++i) {
        const auto& inst = summary.instances[i];
        ofs << i << "," << inst.class_id << "," << inst.class_name << ","
            << inst.confidence << "," << inst.bbox_width_px << "," << inst.bbox_height_px << ","
            << inst.aspect_ratio << "," << inst.bbox_area_px << "," << inst.relative_image_area << "\n";
    }

    // Export Class Distribution CSV
    std::ofstream cfs(out_dir + "/class_distribution.csv");
    cfs << "class_name,count\n";
    for (const auto& [cname, cnt] : summary.class_counts) {
        cfs << cname << "," << cnt << "\n";
    }

    // Export Summary JSON
    std::ofstream jfs(out_dir + "/instance_summary.json");
    jfs << "{\n"
        << "  \"image_dimensions\": [" << img_w << ", " << img_h << "],\n"
        << "  \"total_instances\": " << summary.total_instances << ",\n"
        << "  \"mean_confidence\": " << summary.mean_confidence << ",\n"
        << "  \"total_relative_damage_area\": " << summary.total_relative_damage_area << ",\n"
        << "  \"physical_units_fabricated\": false,\n"
        << "  \"urgency_derived_from_confidence_alone\": false\n"
        << "}\n";

    Phase8Visualizer::render_instance_analysis(
        out_dir + "/instance_analysis.svg", summary, img_w, img_h
    );

    std::cout << "  Frame Detections: " << summary.total_instances << " instances analyzed.\n";
    std::cout << "  Mean Confidence: " << summary.mean_confidence << "\n";
    std::cout << "  Relative Damage Area: " << (summary.total_relative_damage_area * 100.0) << "% of viewport\n";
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

    const std::string base_out = "outputs/phase8";
    ensure_dir(base_out);

    if (mode == "conv2d") {
        run_conv2d_demo(base_out + "/convolution");
    } else if (mode == "conv3d") {
        run_conv3d_demo(base_out + "/convolution");
    } else if (mode == "instance") {
        run_instance_demo(base_out + "/instance_analysis");
    } else if (mode == "all") {
        run_conv2d_demo(base_out + "/convolution");
        run_conv3d_demo(base_out + "/convolution");
        run_instance_demo(base_out + "/instance_analysis");

        ensure_dir(base_out + "/summary");
        std::ofstream mfs(base_out + "/summary/phase8_summary.json");
        mfs << "{\n"
            << "  \"phase\": 8,\n"
            << "  \"status\": \"COMPLETE_WITH_DATA_BLOCKERS\",\n"
            << "  \"target_requirements\": [\"Requirement #7\", \"Requirement #8\"],\n"
            << "  \"modules\": [\n"
            << "    \"conv2d_engine\",\n"
            << "    \"conv3d_engine\",\n"
            << "    \"instance_analysis_engine\",\n"
            << "    \"experiment_registry\",\n"
            << "    \"data_readiness_audit\"\n"
            << "  ],\n"
            << "  \"data_status\": {\n"
            << "    \"classification\": \"BLOCKED_DATA_ACQUISITION_REQUIRED\",\n"
            << "    \"segmentation\": \"BLOCKED_DATA_ACQUISITION_REQUIRED\",\n"
            << "    \"detection\": \"HISTORICAL_E08_FROZEN_PRESERVED\"\n"
            << "  }\n"
            << "}\n";

        std::cout << "\n=======================================================\n";
        std::cout << " [Phase 8] ALL FOUNDATIONAL VISION DEMONSTRATIONS COMPLETE.\n";
        std::cout << " Master manifest written to: " << base_out << "/summary/phase8_summary.json\n";
        std::cout << "=======================================================\n";
    } else {
        std::cerr << "Unknown subcommand: " << mode << "\n";
        std::cerr << "Usage: roadguard_vision_demo [conv2d|conv3d|instance|all]\n";
        return 1;
    }

    return 0;
}
