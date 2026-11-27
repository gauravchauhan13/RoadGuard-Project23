#include "roadguard/fundamentals/phase6_visualization.hpp"
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <cmath>

namespace roadguard::fundamentals {

namespace {

void render_multi_line_svg(
    const std::string& filepath,
    const std::string& title,
    const std::string& y_axis_label,
    const std::map<std::string, std::vector<EpochMetrics>>& histories,
    bool plot_loss // true = loss, false = accuracy
) {
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return;

    size_t width = 800;
    size_t height = 500;
    size_t pad_l = 80, pad_r = 180, pad_t = 60, pad_b = 60;
    size_t plot_w = width - pad_l - pad_r;
    size_t plot_h = height - pad_t - pad_b;

    double max_epoch = 1.0;
    double max_val = 0.0;
    double min_val = 1e9;

    for (const auto& [name, hist] : histories) {
        for (const auto& pt : hist) {
            max_epoch = std::max(max_epoch, static_cast<double>(pt.epoch));
            double v = plot_loss ? pt.train_loss : pt.train_accuracy;
            max_val = std::max(max_val, v);
            min_val = std::min(min_val, v);
        }
    }

    if (plot_loss) {
        min_val = 0.0;
        max_val = std::max(max_val, 0.5);
    } else {
        min_val = 0.0;
        max_val = 1.0;
    }

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    ofs << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n";
    ofs << "<rect width=\"100%\" height=\"100%\" fill=\"#1e1e2e\"/>\n";
    ofs << "<text x=\"" << (width / 2) << "\" y=\"35\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"18\" font-weight=\"bold\" text-anchor=\"middle\">" << title << "</text>\n";

    // Axes
    ofs << "<line x1=\"" << pad_l << "\" y1=\"" << (pad_t + plot_h) << "\" x2=\"" << (pad_l + plot_w) << "\" y2=\"" << (pad_t + plot_h) << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";
    ofs << "<line x1=\"" << pad_l << "\" y1=\"" << pad_t << "\" x2=\"" << pad_l << "\" y2=\"" << (pad_t + plot_h) << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";

    // X Axis Labels
    ofs << "<text x=\"" << (pad_l + plot_w / 2) << "\" y=\"" << (height - 15) << "\" fill=\"#a6adc8\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\">Epoch</text>\n";
    // Y Axis Labels
    ofs << "<text x=\"20\" y=\"" << (pad_t + plot_h / 2) << "\" fill=\"#a6adc8\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\" transform=\"rotate(-90 20 " << (pad_t + plot_h / 2) << ")\">" << y_axis_label << "</text>\n";

    // Grid ticks
    for (int t = 0; t <= 5; ++t) {
        double tick_val = min_val + (static_cast<double>(t) / 5.0) * (max_val - min_val);
        double y_pos = (pad_t + plot_h) - (static_cast<double>(t) / 5.0) * plot_h;
        ofs << "<line x1=\"" << (pad_l - 5) << "\" y1=\"" << y_pos << "\" x2=\"" << (pad_l + plot_w) << "\" y2=\"" << y_pos << "\" stroke=\"#313244\" stroke-dasharray=\"3,3\"/>\n";
        ofs << "<text x=\"" << (pad_l - 10) << "\" y=\"" << (y_pos + 4) << "\" fill=\"#9399b2\" font-family=\"sans-serif\" font-size=\"10\" text-anchor=\"end\">" << std::fixed << std::setprecision(2) << tick_val << "</text>\n";
    }

    std::vector<std::string> colors = {"#f38ba8", "#89b4fa", "#a6e3a1", "#fab387", "#cba6f7", "#f9e2af"};
    size_t color_idx = 0;
    size_t legend_y = pad_t + 20;

    for (const auto& [name, hist] : histories) {
        if (hist.empty()) continue;
        std::string color = colors[color_idx % colors.size()];
        color_idx++;

        ofs << "<polyline fill=\"none\" stroke=\"" << color << "\" stroke-width=\"2\" points=\"";
        for (const auto& pt : hist) {
            double v = plot_loss ? pt.train_loss : pt.train_accuracy;
            double norm_x = static_cast<double>(pt.epoch) / max_epoch;
            double norm_y = (v - min_val) / (max_val - min_val > 1e-6 ? max_val - min_val : 1.0);
            norm_y = std::clamp(norm_y, 0.0, 1.0);

            double x_px = pad_l + norm_x * plot_w;
            double y_px = (pad_t + plot_h) - norm_y * plot_h;
            ofs << x_px << "," << y_px << " ";
        }
        ofs << "\"/>\n";

        // Legend entry
        ofs << "<rect x=\"" << (pad_l + plot_w + 20) << "\" y=\"" << (legend_y - 10) << "\" width=\"12\" height=\"12\" fill=\"" << color << "\"/>\n";
        ofs << "<text x=\"" << (pad_l + plot_w + 40) << "\" y=\"" << legend_y << "\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"12\">" << name << "</text>\n";
        legend_y += 24;
    }

    ofs << "</svg>\n";
}

} // anonymous namespace

void Phase6Visualizer::render_optimizer_comparison(
    const std::string& filepath,
    const std::map<std::string, std::vector<EpochMetrics>>& histories
) {
    render_multi_line_svg(filepath, "Optimizer Convergence Comparison (Two-Moons)", "Training Loss (MSE)", histories, true);
}

void Phase6Visualizer::render_initialization_comparison(
    const std::string& filepath,
    const std::map<std::string, std::vector<EpochMetrics>>& histories
) {
    render_multi_line_svg(filepath, "Initialization Strategy Ablation (Two-Moons)", "Training Loss (MSE)", histories, true);
}

void Phase6Visualizer::render_normalization_comparison(
    const std::string& filepath,
    const std::map<std::string, std::vector<EpochMetrics>>& histories
) {
    render_multi_line_svg(filepath, "Input Normalization Ablation (Raw vs StandardScaler)", "Training Loss (MSE)", histories, true);
}

void Phase6Visualizer::render_regularization_comparison(
    const std::string& filepath,
    const std::map<std::string, std::vector<EpochMetrics>>& histories
) {
    render_multi_line_svg(filepath, "Regularization Ablation (No Reg vs L2 Regularization)", "Validation Loss", histories, true);
}

void Phase6Visualizer::render_augmentation_comparison(
    const std::string& filepath,
    const std::map<std::string, std::vector<EpochMetrics>>& histories
) {
    render_multi_line_svg(filepath, "Feature Augmentation Ablation (Train-Only Jitter)", "Validation Accuracy", histories, false);
}

void Phase6Visualizer::render_overfitting_curves(
    const std::string& filepath,
    const std::vector<EpochMetrics>& history
) {
    std::map<std::string, std::vector<EpochMetrics>> map_data;
    // Map train loss and val loss separately
    std::vector<EpochMetrics> train_pts;
    std::vector<EpochMetrics> val_pts;
    for (const auto& pt : history) {
        EpochMetrics m_tr = pt;
        m_tr.train_loss = pt.train_loss;
        train_pts.push_back(m_tr);

        EpochMetrics m_val = pt;
        m_val.train_loss = pt.val_loss; // so the helper plots it
        val_pts.push_back(m_val);
    }
    map_data["Train Loss (High Cap, 20 pts)"] = train_pts;
    map_data["Val Loss (Divergence)"] = val_pts;

    render_multi_line_svg(filepath, "Overfitting Demonstration: Generalization Gap", "Loss (MSE)", map_data, true);
}

void Phase6Visualizer::render_generalization_summary(
    const std::string& filepath,
    double train_acc, double val_acc, double test_acc,
    double train_loss, double val_loss, double test_loss
) {
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return;

    size_t width = 700;
    size_t height = 400;

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    ofs << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n";
    ofs << "<rect width=\"100%\" height=\"100%\" fill=\"#1e1e2e\"/>\n";
    ofs << "<text x=\"" << (width / 2) << "\" y=\"35\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"18\" font-weight=\"bold\" text-anchor=\"middle\">Generalization Performance on Frozen Test Split</text>\n";

    // Draw Bar chart for Accuracies
    double bar_w = 80;
    double start_x = 100;
    double max_h = 200;
    double base_y = 300;

    std::vector<std::string> labels = {"Train Partition", "Val Partition", "Test Partition (Unseen)"};
    std::vector<double> accs = {train_acc, val_acc, test_acc};
    std::vector<double> losses = {train_loss, val_loss, test_loss};
    std::vector<std::string> bar_colors = {"#89b4fa", "#a6e3a1", "#fab387"};

    for (size_t i = 0; i < 3; ++i) {
        double bx = start_x + static_cast<double>(i) * 180.0;
        double bh = accs[i] * max_h;
        double by = base_y - bh;

        ofs << "<rect x=\"" << bx << "\" y=\"" << by << "\" width=\"" << bar_w << "\" height=\"" << bh << "\" fill=\"" << bar_colors[i] << "\" rx=\"4\"/>\n";
        ofs << "<text x=\"" << (bx + bar_w / 2) << "\" y=\"" << (by - 10) << "\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"13\" font-weight=\"bold\" text-anchor=\"middle\">"
            << std::fixed << std::setprecision(1) << (accs[i] * 100.0) << "%</text>\n";
        ofs << "<text x=\"" << (bx + bar_w / 2) << "\" y=\"" << (base_y + 25) << "\" fill=\"#a6adc8\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\">" << labels[i] << "</text>\n";
        ofs << "<text x=\"" << (bx + bar_w / 2) << "\" y=\"" << (base_y + 45) << "\" fill=\"#6c7086\" font-family=\"sans-serif\" font-size=\"11\" text-anchor=\"middle\">Loss: "
            << std::fixed << std::setprecision(4) << losses[i] << "</text>\n";
    }

    ofs << "</svg>\n";
}

} // namespace roadguard::fundamentals
