#include "roadguard/fundamentals/activation_comparison.hpp"
#include "roadguard/fundamentals/activation.hpp"
#include <fstream>
#include <iomanip>
#include <cmath>
#include <filesystem>
#include <iostream>

namespace roadguard::fundamentals {

std::vector<ActivationDataPoint> ActivationComparison::generate_comparison(
    double min_z,
    double max_z,
    double step_size
) {
    std::vector<ActivationDataPoint> points;
    if (step_size <= 0.0 || min_z >= max_z) return points;

    size_t num_steps = static_cast<size_t>(std::round((max_z - min_z) / step_size)) + 1;
    points.reserve(num_steps);

    for (size_t i = 0; i < num_steps; ++i) {
        double z = min_z + static_cast<double>(i) * step_size;
        // avoid floating point precision drift at zero
        if (std::abs(z) < 1e-12) z = 0.0;

        ActivationDataPoint pt;
        pt.z = z;
        pt.step_val = Activation::step(z);
        pt.step_grad = Activation::step_derivative(z); // 0.0 convention
        pt.sigmoid_val = Activation::sigmoid(z);
        pt.sigmoid_grad = Activation::sigmoid_derivative(z);
        pt.tanh_val = Activation::tanh(z);
        pt.tanh_grad = Activation::tanh_derivative(z);

        if (z < -3.0) {
            pt.regime = "Negative Saturation";
        } else if (z > 3.0) {
            pt.regime = "Positive Saturation";
        } else {
            pt.regime = "Active Linear / Transition";
        }

        points.push_back(pt);
    }

    return points;
}

bool ActivationComparison::export_csv(
    const std::string& csv_filepath,
    const std::vector<ActivationDataPoint>& points
) {
    std::ofstream ofs(csv_filepath);
    if (!ofs.is_open()) return false;

    ofs << "z,step_val,step_grad,sigmoid_val,sigmoid_grad,tanh_val,tanh_grad,regime\n";
    ofs << std::fixed << std::setprecision(6);

    for (const auto& pt : points) {
        ofs << pt.z << ","
            << pt.step_val << ","
            << pt.step_grad << ","
            << pt.sigmoid_val << ","
            << pt.sigmoid_grad << ","
            << pt.tanh_val << ","
            << pt.tanh_grad << ","
            << pt.regime << "\n";
    }

    return true;
}

bool ActivationComparison::export_svg(
    const std::string& svg_filepath,
    const std::vector<ActivationDataPoint>& points
) {
    if (points.size() < 2) return false;

    std::ofstream ofs(svg_filepath);
    if (!ofs.is_open()) return false;

    double width = 1000.0;
    double height = 550.0;
    double plot_x = 90.0;
    double plot_y = 440.0;
    double plot_w = 680.0;
    double plot_h = 340.0;

    double min_z = points.front().z;
    double max_z = points.back().z;

    // Y mapping: Y range from -1.1 to +1.1 (2.2 total)
    // -1.1 maps to plot_y, +1.1 maps to plot_y - plot_h
    auto to_screen_x = [&](double z) {
        return plot_x + ((z - min_z) / (max_z - min_z)) * plot_w;
    };
    auto to_screen_y = [&](double val) {
        double norm = (val - (-1.1)) / (1.1 - (-1.1));
        return plot_y - norm * plot_h;
    };

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n"
        << "  <rect width=\"100%\" height=\"100%\" fill=\"#1e1e2e\"/>\n"
        << "  <text x=\"500\" y=\"35\" font-family=\"Arial, sans-serif\" font-size=\"20\" font-weight=\"bold\" fill=\"#cdd6f4\" text-anchor=\"middle\">"
        << "Project 23: Activation Function &amp; Gradient Comparison</text>\n"
        << "  <text x=\"500\" y=\"60\" font-family=\"Arial, sans-serif\" font-size=\"13\" fill=\"#a6adc8\" text-anchor=\"middle\">"
        << "Step vs. Sigmoid vs. Tanh (Outputs [-1, 1] &amp; Analytical Derivatives [0, 1])</text>\n";

    // Gridlines & Zero Axes
    double y_zero = to_screen_y(0.0);
    double x_zero = to_screen_x(0.0);

    // Saturation shaded regions: z < -3 and z > 3
    double x_sat_neg = to_screen_x(-3.0);
    double x_sat_pos = to_screen_x(3.0);
    ofs << "  <rect x=\"" << plot_x << "\" y=\"" << (plot_y - plot_h) << "\" width=\"" << (x_sat_neg - plot_x) << "\" height=\"" << plot_h << "\" fill=\"#313244\" opacity=\"0.4\"/>\n";
    ofs << "  <rect x=\"" << x_sat_pos << "\" y=\"" << (plot_y - plot_h) << "\" width=\"" << (plot_x + plot_w - x_sat_pos) << "\" height=\"" << plot_h << "\" fill=\"#313244\" opacity=\"0.4\"/>\n";
    ofs << "  <text x=\"" << (plot_x + 15) << "\" y=\"" << (plot_y - plot_h + 20) << "\" font-family=\"Arial, sans-serif\" font-size=\"11\" fill=\"#6c7086\">Saturation (z &lt; -3)</text>\n";
    ofs << "  <text x=\"" << (plot_x + plot_w - 120) << "\" y=\"" << (plot_y - plot_h + 20) << "\" font-family=\"Arial, sans-serif\" font-size=\"11\" fill=\"#6c7086\">Saturation (z &gt; 3)</text>\n";

    // Axes
    ofs << "  <line x1=\"" << plot_x << "\" y1=\"" << y_zero << "\" x2=\"" << (plot_x + plot_w) << "\" y2=\"" << y_zero << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";
    ofs << "  <line x1=\"" << x_zero << "\" y1=\"" << (plot_y - plot_h) << "\" x2=\"" << x_zero << "\" y2=\"" << plot_y << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";

    // Y ticks: -1.0, -0.5, 0.0, 0.5, 1.0
    for (double yv = -1.0; yv <= 1.0; yv += 0.5) {
        double sy = to_screen_y(yv);
        ofs << "  <line x1=\"" << (plot_x - 5) << "\" y1=\"" << sy << "\" x2=\"" << plot_x << "\" y2=\"" << sy << "\" stroke=\"#a6adc8\" stroke-width=\"1\"/>\n";
        ofs << "  <text x=\"" << (plot_x - 10) << "\" y=\"" << (sy + 4) << "\" font-family=\"Arial, sans-serif\" font-size=\"11\" fill=\"#a6adc8\" text-anchor=\"end\">"
            << std::fixed << std::setprecision(1) << yv << "</text>\n";
        ofs << "  <line x1=\"" << plot_x << "\" y1=\"" << sy << "\" x2=\"" << (plot_x + plot_w) << "\" y2=\"" << sy << "\" stroke=\"#313244\" stroke-width=\"1\" stroke-dasharray=\"2,4\"/>\n";
    }

    // X ticks: -8, -6, -4, -2, 0, 2, 4, 6, 8
    for (double xv = -8.0; xv <= 8.0; xv += 2.0) {
        double sx = to_screen_x(xv);
        ofs << "  <line x1=\"" << sx << "\" y1=\"" << y_zero << "\" x2=\"" << sx << "\" y2=\"" << (y_zero + 5) << "\" stroke=\"#a6adc8\" stroke-width=\"1\"/>\n";
        ofs << "  <text x=\"" << sx << "\" y=\"" << (y_zero + 20) << "\" font-family=\"Arial, sans-serif\" font-size=\"11\" fill=\"#a6adc8\" text-anchor=\"middle\">"
            << static_cast<int>(xv) << "</text>\n";
    }

    // 1. Tanh Output Curve (Solid Green #a6e3a1)
    ofs << "  <polyline fill=\"none\" stroke=\"#a6e3a1\" stroke-width=\"3\" points=\"";
    for (const auto& pt : points) {
        ofs << to_screen_x(pt.z) << "," << to_screen_y(pt.tanh_val) << " ";
    }
    ofs << "\"/>\n";

    // 2. Sigmoid Output Curve (Solid Blue #89b4fa)
    ofs << "  <polyline fill=\"none\" stroke=\"#89b4fa\" stroke-width=\"3\" points=\"";
    for (const auto& pt : points) {
        ofs << to_screen_x(pt.z) << "," << to_screen_y(pt.sigmoid_val) << " ";
    }
    ofs << "\"/>\n";

    // 3. Step Output Curve (Solid Peach/Red #f38ba8)
    ofs << "  <polyline fill=\"none\" stroke=\"#f38ba8\" stroke-width=\"2.5\" points=\"";
    for (const auto& pt : points) {
        ofs << to_screen_x(pt.z) << "," << to_screen_y(pt.step_val) << " ";
    }
    ofs << "\"/>\n";

    // 4. Tanh Derivative Curve (Dashed Bright Yellow #f9e2af)
    ofs << "  <polyline fill=\"none\" stroke=\"#f9e2af\" stroke-width=\"2\" stroke-dasharray=\"5,3\" points=\"";
    for (const auto& pt : points) {
        ofs << to_screen_x(pt.z) << "," << to_screen_y(pt.tanh_grad) << " ";
    }
    ofs << "\"/>\n";

    // 5. Sigmoid Derivative Curve (Dashed Sky #74c7ec)
    ofs << "  <polyline fill=\"none\" stroke=\"#74c7ec\" stroke-width=\"2\" stroke-dasharray=\"4,3\" points=\"";
    for (const auto& pt : points) {
        ofs << to_screen_x(pt.z) << "," << to_screen_y(pt.sigmoid_grad) << " ";
    }
    ofs << "\"/>\n";

    // 6. Step Derivative (Dotted Red along zero line #eba0ac)
    ofs << "  <polyline fill=\"none\" stroke=\"#eba0ac\" stroke-width=\"2.5\" stroke-dasharray=\"2,4\" points=\"";
    for (const auto& pt : points) {
        ofs << to_screen_x(pt.z) << "," << to_screen_y(pt.step_grad) << " ";
    }
    ofs << "\"/>\n";

    // Legend Block on Right
    double leg_x = 790.0;
    double leg_y = 100.0;
    ofs << "  <rect x=\"" << (leg_x - 10) << "\" y=\"" << (leg_y - 15) << "\" width=\"200\" height=\"350\" fill=\"#181825\" stroke=\"#45475a\" rx=\"6\"/>\n";
    ofs << "  <text x=\"" << leg_x << "\" y=\"" << (leg_y + 10) << "\" font-family=\"Arial, sans-serif\" font-size=\"14\" font-weight=\"bold\" fill=\"#cdd6f4\">Activation Primitives</text>\n";

    // Tanh legend
    ofs << "  <line x1=\"" << leg_x << "\" y1=\"" << (leg_y + 35) << "\" x2=\"" << (leg_x + 30) << "\" y2=\"" << (leg_y + 35) << "\" stroke=\"#a6e3a1\" stroke-width=\"3\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 38) << "\" y=\"" << (leg_y + 39) << "\" font-family=\"Arial, sans-serif\" font-size=\"12\" fill=\"#cdd6f4\">tanh(z) [-1, 1]</text>\n";

    // Tanh grad legend
    ofs << "  <line x1=\"" << leg_x << "\" y1=\"" << (leg_y + 60) << "\" x2=\"" << (leg_x + 30) << "\" y2=\"" << (leg_y + 60) << "\" stroke=\"#f9e2af\" stroke-width=\"2\" stroke-dasharray=\"5,3\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 38) << "\" y=\"" << (leg_y + 64) << "\" font-family=\"Arial, sans-serif\" font-size=\"12\" fill=\"#a6adc8\">tanh'(z) [max=1.0]</text>\n";

    // Sigmoid legend
    ofs << "  <line x1=\"" << leg_x << "\" y1=\"" << (leg_y + 95) << "\" x2=\"" << (leg_x + 30) << "\" y2=\"" << (leg_y + 95) << "\" stroke=\"#89b4fa\" stroke-width=\"3\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 38) << "\" y=\"" << (leg_y + 99) << "\" font-family=\"Arial, sans-serif\" font-size=\"12\" fill=\"#cdd6f4\">sigmoid(z) [0, 1]</text>\n";

    // Sigmoid grad legend
    ofs << "  <line x1=\"" << leg_x << "\" y1=\"" << (leg_y + 120) << "\" x2=\"" << (leg_x + 30) << "\" y2=\"" << (leg_y + 120) << "\" stroke=\"#74c7ec\" stroke-width=\"2\" stroke-dasharray=\"4,3\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 38) << "\" y=\"" << (leg_y + 124) << "\" font-family=\"Arial, sans-serif\" font-size=\"12\" fill=\"#a6adc8\">sigmoid'(z) [max=0.25]</text>\n";

    // Step legend
    ofs << "  <line x1=\"" << leg_x << "\" y1=\"" << (leg_y + 155) << "\" x2=\"" << (leg_x + 30) << "\" y2=\"" << (leg_y + 155) << "\" stroke=\"#f38ba8\" stroke-width=\"2.5\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 38) << "\" y=\"" << (leg_y + 159) << "\" font-family=\"Arial, sans-serif\" font-size=\"12\" fill=\"#cdd6f4\">step(z) {0, 1}</text>\n";

    // Step grad legend
    ofs << "  <line x1=\"" << leg_x << "\" y1=\"" << (leg_y + 180) << "\" x2=\"" << (leg_x + 30) << "\" y2=\"" << (leg_y + 180) << "\" stroke=\"#eba0ac\" stroke-width=\"2.5\" stroke-dasharray=\"2,4\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 38) << "\" y=\"" << (leg_y + 184) << "\" font-family=\"Arial, sans-serif\" font-size=\"12\" fill=\"#a6adc8\">step'(z) = 0 everywhere</text>\n";

    // Key properties summary
    ofs << "  <line x1=\"" << leg_x << "\" y1=\"" << (leg_y + 205) << "\" x2=\"" << (leg_x + 180) << "\" y2=\"" << (leg_y + 205) << "\" stroke=\"#313244\" stroke-width=\"1\"/>\n";
    ofs << "  <text x=\"" << leg_x << "\" y=\"" << (leg_y + 225) << "\" font-family=\"Arial, sans-serif\" font-size=\"12\" font-weight=\"bold\" fill=\"#fab387\">LSTM Gating Note:</text>\n";
    ofs << "  <text x=\"" << leg_x << "\" y=\"" << (leg_y + 245) << "\" font-family=\"Arial, sans-serif\" font-size=\"11\" fill=\"#bac2de\">- Sigmoid: Gating (0=shut, 1=open)</text>\n";
    ofs << "  <text x=\"" << leg_x << "\" y=\"" << (leg_y + 265) << "\" font-family=\"Arial, sans-serif\" font-size=\"11\" fill=\"#bac2de\">- Tanh: State (+/- updates)</text>\n";
    ofs << "  <text x=\"" << leg_x << "\" y=\"" << (leg_y + 285) << "\" font-family=\"Arial, sans-serif\" font-size=\"11\" fill=\"#bac2de\">- Step: Non-differentiable (0 grad)</text>\n";

    ofs << "</svg>\n";
    return true;
}

bool ActivationComparison::run_full_comparison(const std::string& output_dir) {
    std::filesystem::create_directories(output_dir);

    auto points = generate_comparison(-8.0, 8.0, 0.1);
    if (points.empty()) return false;

    std::string csv_file = output_dir + "/activation_comparison.csv";
    std::string svg_file = output_dir + "/activation_curves.svg";

    bool ok_csv = export_csv(csv_file, points);
    bool ok_svg = export_svg(svg_file, points);

    return ok_csv && ok_svg;
}

} // namespace roadguard::fundamentals
