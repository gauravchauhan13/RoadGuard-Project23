#include "roadguard/fundamentals/phase8_visualization.hpp"
#include <fstream>
#include <iomanip>
#include <cmath>

namespace roadguard::fundamentals {

void Phase8Visualizer::render_2d_convolution(
    const std::string& filepath,
    const Tensor& input,
    const Tensor& kernel,
    const Tensor& output,
    const Conv2DStepRecord& sample_step
) {
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return;

    size_t width = 850, height = 480;

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    ofs << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n";
    ofs << "<rect width=\"100%\" height=\"100%\" fill=\"#1e1e2e\"/>\n";
    ofs << "<text x=\"" << (width / 2) << "\" y=\"35\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"18\" font-weight=\"bold\" text-anchor=\"middle\">2D Convolution Operation & Multiply-Accumulate Mechanism</text>\n";

    // 1. Draw Input Matrix
    size_t cell_sz = 35;
    size_t in_x = 50, in_y = 90;
    size_t in_h = input.shape()[0];
    size_t in_w = input.shape()[1];

    ofs << "<text x=\"" << (in_x + (in_w * cell_sz) / 2) << "\" y=\"" << (in_y - 15) << "\" fill=\"#89b4fa\" font-family=\"sans-serif\" font-size=\"13\" font-weight=\"bold\" text-anchor=\"middle\">Input Feature Matrix (" << in_h << "x" << in_w << ")</text>\n";

    for (size_t r = 0; r < in_h; ++r) {
        for (size_t c = 0; c < in_w; ++c) {
            double v = input.at({r, c});
            size_t px = in_x + c * cell_sz;
            size_t py = in_y + r * cell_sz;

            // Highlight patch for sample_step
            bool in_patch = (r >= sample_step.out_r && r < sample_step.out_r + kernel.shape()[0] &&
                             c >= sample_step.out_c && c < sample_step.out_c + kernel.shape()[1]);

            std::string fill_col = in_patch ? "#45475a" : "#313244";
            std::string stroke_col = in_patch ? "#f9e2af" : "#585b70";
            double stroke_w = in_patch ? 2.0 : 1.0;

            ofs << "<rect x=\"" << px << "\" y=\"" << py << "\" width=\"" << cell_sz << "\" height=\"" << cell_sz
                << "\" fill=\"" << fill_col << "\" stroke=\"" << stroke_col << "\" stroke-width=\"" << stroke_w << "\"/>\n";
            ofs << "<text x=\"" << (px + cell_sz / 2) << "\" y=\"" << (py + cell_sz / 2 + 5)
                << "\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"11\" text-anchor=\"middle\">" << static_cast<int>(v) << "</text>\n";
        }
    }

    // Kernel Symbol
    ofs << "<text x=\"" << (in_x + in_w * cell_sz + 35) << "\" y=\"" << (in_y + (in_h * cell_sz) / 2 + 8) << "\" fill=\"#fab387\" font-family=\"sans-serif\" font-size=\"24\" font-weight=\"bold\" text-anchor=\"middle\">*</text>\n";

    // 2. Draw Kernel Matrix
    size_t k_x = in_x + in_w * cell_sz + 70;
    size_t k_y = in_y + (in_h > kernel.shape()[0] ? ((in_h - kernel.shape()[0]) * cell_sz) / 2 : 0);
    size_t kh = kernel.shape()[0];
    size_t kw = kernel.shape()[1];

    ofs << "<text x=\"" << (k_x + (kw * cell_sz) / 2) << "\" y=\"" << (in_y - 15) << "\" fill=\"#fab387\" font-family=\"sans-serif\" font-size=\"13\" font-weight=\"bold\" text-anchor=\"middle\">Kernel (" << kh << "x" << kw << ")</text>\n";

    for (size_t kr = 0; kr < kh; ++kr) {
        for (size_t kc = 0; kc < kw; ++kc) {
            double v = kernel.at({kr, kc});
            size_t px = k_x + kc * cell_sz;
            size_t py = k_y + kr * cell_sz;

            ofs << "<rect x=\"" << px << "\" y=\"" << py << "\" width=\"" << cell_sz << "\" height=\"" << cell_sz
                << "\" fill=\"#313244\" stroke=\"#fab387\" stroke-width=\"1.5\"/>\n";
            ofs << "<text x=\"" << (px + cell_sz / 2) << "\" y=\"" << (py + cell_sz / 2 + 5)
                << "\" fill=\"#fab387\" font-family=\"sans-serif\" font-size=\"11\" font-weight=\"bold\" text-anchor=\"middle\">" << static_cast<int>(v) << "</text>\n";
        }
    }

    // Equals Symbol
    ofs << "<text x=\"" << (k_x + kw * cell_sz + 35) << "\" y=\"" << (in_y + (in_h * cell_sz) / 2 + 8) << "\" fill=\"#a6e3a1\" font-family=\"sans-serif\" font-size=\"24\" font-weight=\"bold\" text-anchor=\"middle\">=</text>\n";

    // 3. Draw Output Feature Map
    size_t out_x = k_x + kw * cell_sz + 70;
    size_t out_y = in_y + (in_h > output.shape()[0] ? ((in_h - output.shape()[0]) * cell_sz) / 2 : 0);
    size_t out_h = output.shape()[0];
    size_t out_w = output.shape()[1];

    ofs << "<text x=\"" << (out_x + (out_w * cell_sz) / 2) << "\" y=\"" << (in_y - 15) << "\" fill=\"#a6e3a1\" font-family=\"sans-serif\" font-size=\"13\" font-weight=\"bold\" text-anchor=\"middle\">Output Map (" << out_h << "x" << out_w << ")</text>\n";

    for (size_t r = 0; r < out_h; ++r) {
        for (size_t c = 0; c < out_w; ++c) {
            double v = output.at({r, c});
            size_t px = out_x + c * cell_sz;
            size_t py = out_y + r * cell_sz;

            bool is_curr = (r == sample_step.out_r && c == sample_step.out_c);
            std::string fill_col = is_curr ? "#a6e3a1" : "#313244";
            std::string text_col = is_curr ? "#11111b" : "#cdd6f4";

            ofs << "<rect x=\"" << px << "\" y=\"" << py << "\" width=\"" << cell_sz << "\" height=\"" << cell_sz
                << "\" fill=\"" << fill_col << "\" stroke=\"#a6e3a1\" stroke-width=\"" << (is_curr ? 2.5 : 1.0) << "\"/>\n";
            ofs << "<text x=\"" << (px + cell_sz / 2) << "\" y=\"" << (py + cell_sz / 2 + 5)
                << "\" fill=\"" << text_col << "\" font-family=\"sans-serif\" font-size=\"11\" font-weight=\"bold\" text-anchor=\"middle\">" << static_cast<int>(v) << "</text>\n";
        }
    }

    // 4. Numerical Multiply-Accumulate Calculation Breakdown Box
    size_t box_y = in_y + in_h * cell_sz + 50;
    ofs << "<rect x=\"50\" y=\"" << box_y << "\" width=\"750\" height=\"90\" fill=\"#181825\" stroke=\"#45475a\" rx=\"6\"/>\n";
    ofs << "<text x=\"70\" y=\"" << (box_y + 25) << "\" fill=\"#f9e2af\" font-family=\"sans-serif\" font-size=\"13\" font-weight=\"bold\">"
        << "Numerical Multiply-Accumulate Calculation for Output Pixel (" << sample_step.out_r << ", " << sample_step.out_c << "):</text>\n";

    std::string formula = "MAC = ";
    for (size_t i = 0; i < sample_step.input_patch.size(); ++i) {
        formula += "(" + std::to_string(static_cast<int>(sample_step.input_patch[i])) + "*" +
                   std::to_string(static_cast<int>(sample_step.kernel_weights[i])) + ")";
        if (i + 1 < sample_step.input_patch.size()) formula += " + ";
    }
    formula += " = " + std::to_string(static_cast<int>(sample_step.mac_sum));

    ofs << "<text x=\"70\" y=\"" << (box_y + 55) << "\" fill=\"#cdd6f4\" font-family=\"monospace\" font-size=\"12\">" << formula << "</text>\n";

    ofs << "</svg>\n";
}

void Phase8Visualizer::render_3d_convolution(
    const std::string& filepath,
    const Tensor& input,
    const Tensor& kernel,
    const Tensor& output
) {
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return;

    size_t width = 800, height = 450;

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    ofs << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n";
    ofs << "<rect width=\"100%\" height=\"100%\" fill=\"#1e1e2e\"/>\n";
    ofs << "<text x=\"" << (width / 2) << "\" y=\"35\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"18\" font-weight=\"bold\" text-anchor=\"middle\">3D Volumetric / Spatiotemporal Convolution (Conv3D)</text>\n";

    // Explanatory note
    ofs << "<text x=\"" << (width / 2) << "\" y=\"65\" fill=\"#a6adc8\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\">Volumetric sliding window across 3 axes [Depth, Height, Width] producing a 3D output volume</text>\n";

    // Show 3D dimensions as volumetric blocks
    size_t start_y = 120;
    // Input Volume
    ofs << "<rect x=\"80\" y=\"" << start_y << "\" width=\"180\" height=\"180\" fill=\"#313244\" stroke=\"#89b4fa\" stroke-width=\"2\" rx=\"6\"/>\n";
    ofs << "<rect x=\"110\" y=\"" << (start_y - 25) << "\" width=\"180\" height=\"180\" fill=\"none\" stroke=\"#89b4fa\" stroke-dasharray=\"3,3\" rx=\"6\"/>\n";
    ofs << "<line x1=\"80\" y1=\"" << start_y << "\" x2=\"110\" y2=\"" << (start_y - 25) << "\" stroke=\"#89b4fa\" stroke-dasharray=\"3,3\"/>\n";
    ofs << "<line x1=\"260\" y1=\"" << start_y << "\" x2=\"290\" y2=\"" << (start_y - 25) << "\" stroke=\"#89b4fa\" stroke-dasharray=\"3,3\"/>\n";
    ofs << "<line x1=\"260\" y1=\"" << (start_y + 180) << "\" x2=\"290\" y2=\"" << (start_y + 155) << "\" stroke=\"#89b4fa\" stroke-dasharray=\"3,3\"/>\n";

    ofs << "<text x=\"170\" y=\"" << (start_y + 95) << "\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"14\" font-weight=\"bold\" text-anchor=\"middle\">Input Volume</text>\n";
    ofs << "<text x=\"170\" y=\"" << (start_y + 120) << "\" fill=\"#89b4fa\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\">["
        << input.shape()[0] << " x " << input.shape()[1] << " x " << input.shape()[2] << "]</text>\n";

    // Symbol
    ofs << "<text x=\"345\" y=\"" << (start_y + 95) << "\" fill=\"#fab387\" font-family=\"sans-serif\" font-size=\"24\" font-weight=\"bold\" text-anchor=\"middle\">*</text>\n";

    // Kernel Volume
    ofs << "<rect x=\"390\" y=\"" << (start_y + 40) << "\" width=\"100\" height=\"100\" fill=\"#313244\" stroke=\"#fab387\" stroke-width=\"2\" rx=\"4\"/>\n";
    ofs << "<text x=\"440\" y=\"" << (start_y + 90) << "\" fill=\"#fab387\" font-family=\"sans-serif\" font-size=\"13\" font-weight=\"bold\" text-anchor=\"middle\">3D Kernel</text>\n";
    ofs << "<text x=\"440\" y=\"" << (start_y + 110) << "\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"11\" text-anchor=\"middle\">["
        << kernel.shape()[0] << " x " << kernel.shape()[1] << " x " << kernel.shape()[2] << "]</text>\n";

    // Symbol
    ofs << "<text x=\"535\" y=\"" << (start_y + 95) << "\" fill=\"#a6e3a1\" font-family=\"sans-serif\" font-size=\"24\" font-weight=\"bold\" text-anchor=\"middle\">=</text>\n";

    // Output Volume
    ofs << "<rect x=\"580\" y=\"" << (start_y + 20) << "\" width=\"140\" height=\"140\" fill=\"#313244\" stroke=\"#a6e3a1\" stroke-width=\"2\" rx=\"6\"/>\n";
    ofs << "<text x=\"650\" y=\"" << (start_y + 85) << "\" fill=\"#a6e3a1\" font-family=\"sans-serif\" font-size=\"14\" font-weight=\"bold\" text-anchor=\"middle\">Output 3D Map</text>\n";
    ofs << "<text x=\"650\" y=\"" << (start_y + 110) << "\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\">["
        << output.shape()[0] << " x " << output.shape()[1] << " x " << output.shape()[2] << "]</text>\n";

    // Bottom explanation
    size_t box_y = start_y + 210;
    ofs << "<rect x=\"80\" y=\"" << box_y << "\" width=\"640\" height=\"65\" fill=\"#181825\" stroke=\"#45475a\" rx=\"6\"/>\n";
    ofs << "<text x=\"100\" y=\"" << (box_y + 25) << "\" fill=\"#f9e2af\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\">RGB 2D Conv vs True 3D Conv Distinction:</text>\n";
    ofs << "<text x=\"100\" y=\"" << (box_y + 45) << "\" fill=\"#a6adc8\" font-family=\"sans-serif\" font-size=\"11\">"
        << "Conv2D slides over (H, W) collapsing RGB channels; Conv3D slides over 3 axes (Time/Depth, H, W) preserving volumetric temporal structure.</text>\n";

    ofs << "</svg>\n";
}

void Phase8Visualizer::render_instance_analysis(
    const std::string& filepath,
    const FrameInstanceSummary& summary,
    double image_width,
    double image_height
) {
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return;

    size_t width = 800, height = 500;

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    ofs << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n";
    ofs << "<rect width=\"100%\" height=\"100%\" fill=\"#1e1e2e\"/>\n";
    ofs << "<text x=\"" << (width / 2) << "\" y=\"35\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"18\" font-weight=\"bold\" text-anchor=\"middle\">Instance-Level Damage Geometry & Analysis</text>\n";

    // Simulated frame viewport (scaled to fit)
    size_t frame_x = 50, frame_y = 70;
    size_t frame_w = 400, frame_h = 300;

    ofs << "<rect x=\"" << frame_x << "\" y=\"" << frame_y << "\" width=\"" << frame_w << "\" height=\"" << frame_h
        << "\" fill=\"#181825\" stroke=\"#6c7086\" stroke-width=\"1.5\" rx=\"4\"/>\n";
    ofs << "<text x=\"" << (frame_x + 10) << "\" y=\"" << (frame_y + 20) << "\" fill=\"#6c7086\" font-family=\"sans-serif\" font-size=\"11\">Image Space: " << static_cast<int>(image_width) << "x" << static_cast<int>(image_height) << " px</text>\n";

    // Draw detected instances
    for (const auto& inst : summary.instances) {
        // Draw bounding boxes from instance features
        double fx = static_cast<double>(frame_x);
        double fy = static_cast<double>(frame_y);
        double bx = fx + (inst.class_id == 0 ? 50.0 : (inst.class_id == 1 ? 180.0 : 120.0));
        double by = fy + (inst.class_id == 0 ? 80.0 : (inst.class_id == 1 ? 140.0 : 200.0));
        double bw = (image_width > 0.0) ? (inst.bbox_width_px / image_width) * static_cast<double>(frame_w) : 0.0;
        double bh = (image_height > 0.0) ? (inst.bbox_height_px / image_height) * static_cast<double>(frame_h) : 0.0;

        std::string col = (inst.class_name == "D00") ? "#f38ba8" :
                          (inst.class_name == "D10") ? "#fab387" :
                          (inst.class_name == "D20") ? "#f9e2af" : "#a6e3a1";

        ofs << "<rect x=\"" << bx << "\" y=\"" << by << "\" width=\"" << bw << "\" height=\"" << bh
            << "\" fill=\"none\" stroke=\"" << col << "\" stroke-width=\"2\"/>\n";
        ofs << "<rect x=\"" << bx << "\" y=\"" << (by - 18) << "\" width=\"85\" height=\"18\" fill=\"" << col << "\"/>\n";
        ofs << "<text x=\"" << (bx + 4) << "\" y=\"" << (by - 4) << "\" fill=\"#11111b\" font-family=\"sans-serif\" font-size=\"11\" font-weight=\"bold\">"
            << inst.class_name << " " << std::fixed << std::setprecision(2) << inst.confidence << "</text>\n";
    }

    // Right Side: Summary Statistics Table
    size_t stat_x = 480, stat_y = 70;
    ofs << "<rect x=\"" << stat_x << "\" y=\"" << stat_y << "\" width=\"270\" height=\"300\" fill=\"#181825\" stroke=\"#45475a\" rx=\"6\"/>\n";
    ofs << "<text x=\"" << (stat_x + 15) << "\" y=\"" << (stat_y + 30) << "\" fill=\"#f9e2af\" font-family=\"sans-serif\" font-size=\"14\" font-weight=\"bold\">Frame Instance Summary</text>\n";

    ofs << "<text x=\"" << (stat_x + 15) << "\" y=\"" << (stat_y + 65) << "\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"12\">Total Instances: " << summary.total_instances << "</text>\n";
    ofs << "<text x=\"" << (stat_x + 15) << "\" y=\"" << (stat_y + 90) << "\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"12\">Mean Confidence: "
        << std::fixed << std::setprecision(3) << summary.mean_confidence << "</text>\n";
    ofs << "<text x=\"" << (stat_x + 15) << "\" y=\"" << (stat_y + 115) << "\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"12\">Damage Area (Rel): "
        << std::fixed << std::setprecision(2) << (summary.total_relative_damage_area * 100.0) << "%</text>\n";

    ofs << "<line x1=\"" << (stat_x + 15) << "\" y1=\"" << (stat_y + 130) << "\" x2=\"" << (stat_x + 255) << "\" y2=\"" << (stat_y + 130) << "\" stroke=\"#45475a\"/>\n";
    ofs << "<text x=\"" << (stat_x + 15) << "\" y=\"" << (stat_y + 155) << "\" fill=\"#89b4fa\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\">Class Breakdown:</text>\n";

    size_t cy = stat_y + 180;
    for (const auto& [cname, cnt] : summary.class_counts) {
        ofs << "<text x=\"" << (stat_x + 25) << "\" y=\"" << cy << "\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"12\">"
            << cname << ": " << cnt << " instance(s)</text>\n";
        cy += 24;
    }

    // Bottom warning
    size_t warn_y = 390;
    ofs << "<rect x=\"50\" y=\"" << warn_y << "\" width=\"700\" height=\"55\" fill=\"#181825\" stroke=\"#f38ba8\" stroke-width=\"1.5\" rx=\"6\"/>\n";
    ofs << "<text x=\"70\" y=\"" << (warn_y + 24) << "\" fill=\"#f38ba8\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\">SCIENTIFIC INTEGRITY ENFORCEMENT:</text>\n";
    ofs << "<text x=\"70\" y=\"" << (warn_y + 44) << "\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"11\">"
        << "Instance dimensions reported in pixels and image-fraction only. Physical m² and severity urgency withheld pending calibration.</text>\n";

    ofs << "</svg>\n";
}

} // namespace roadguard::fundamentals
