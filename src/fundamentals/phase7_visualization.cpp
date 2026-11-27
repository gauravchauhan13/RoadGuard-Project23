#include "roadguard/fundamentals/phase7_visualization.hpp"
#include <fstream>
#include <iomanip>
#include <cmath>
#include <algorithm>

namespace roadguard::fundamentals {

void Phase7Visualizer::render_hebbian_growth(
    const std::string& filepath,
    const std::vector<HebbianStepRecord>& records
) {
    std::ofstream ofs(filepath);
    if (!ofs.is_open() || records.empty()) return;

    size_t width = 750, height = 450;
    size_t pad_l = 80, pad_r = 50, pad_t = 60, pad_b = 60;
    size_t plot_w = width - pad_l - pad_r;
    size_t plot_h = height - pad_t - pad_b;

    double max_step = static_cast<double>(records.back().step);
    double max_norm = 0.0;
    for (const auto& r : records) {
        max_norm = std::max(max_norm, r.weight_norm);
    }
    max_norm = std::max(max_norm, 1.0);

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    ofs << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n";
    ofs << "<rect width=\"100%\" height=\"100%\" fill=\"#1e1e2e\"/>\n";
    ofs << "<text x=\"" << (width / 2) << "\" y=\"35\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"16\" font-weight=\"bold\" text-anchor=\"middle\">Unconstrained Hebbian Learning: Weight Magnitude Growth</text>\n";

    // Axes
    ofs << "<line x1=\"" << pad_l << "\" y1=\"" << (pad_t + plot_h) << "\" x2=\"" << (pad_l + plot_w) << "\" y2=\"" << (pad_t + plot_h) << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";
    ofs << "<line x1=\"" << pad_l << "\" y1=\"" << pad_t << "\" x2=\"" << pad_l << "\" y2=\"" << (pad_t + plot_h) << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";

    ofs << "<text x=\"" << (pad_l + plot_w / 2) << "\" y=\"" << (height - 15) << "\" fill=\"#a6adc8\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\">Training Step</text>\n";
    ofs << "<text x=\"20\" y=\"" << (pad_t + plot_h / 2) << "\" fill=\"#a6adc8\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\" transform=\"rotate(-90 20 " << (pad_t + plot_h / 2) << ")\">Weight Norm ||w||</text>\n";

    // Grid ticks
    for (int t = 0; t <= 5; ++t) {
        double val = (static_cast<double>(t) / 5.0) * max_norm;
        double y_pos = (pad_t + plot_h) - (static_cast<double>(t) / 5.0) * plot_h;
        ofs << "<line x1=\"" << (pad_l - 5) << "\" y1=\"" << y_pos << "\" x2=\"" << (pad_l + plot_w) << "\" y2=\"" << y_pos << "\" stroke=\"#313244\" stroke-dasharray=\"3,3\"/>\n";
        ofs << "<text x=\"" << (pad_l - 10) << "\" y=\"" << (y_pos + 4) << "\" fill=\"#9399b2\" font-family=\"sans-serif\" font-size=\"10\" text-anchor=\"end\">" << std::fixed << std::setprecision(1) << val << "</text>\n";
    }

    ofs << "<polyline fill=\"none\" stroke=\"#f38ba8\" stroke-width=\"2.5\" points=\"";
    for (const auto& r : records) {
        double nx = (max_step > 0.0) ? static_cast<double>(r.step) / max_step : 0.0;
        double ny = r.weight_norm / max_norm;
        double px = pad_l + nx * plot_w;
        double py = (pad_t + plot_h) - ny * plot_h;
        ofs << px << "," << py << " ";
    }
    ofs << "\"/>\n";

    ofs << "</svg>\n";
}

void Phase7Visualizer::render_hebbian_vs_oja(
    const std::string& filepath,
    const std::vector<HebbianStepRecord>& hebbian_records,
    const std::vector<HebbianStepRecord>& oja_records
) {
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return;

    size_t width = 800, height = 480;
    size_t pad_l = 80, pad_r = 180, pad_t = 60, pad_b = 60;
    size_t plot_w = width - pad_l - pad_r;
    size_t plot_h = height - pad_t - pad_b;

    double max_step = static_cast<double>(std::max(hebbian_records.size(), oja_records.size()));
    double max_norm = 0.0;
    for (const auto& r : hebbian_records) max_norm = std::max(max_norm, r.weight_norm);
    for (const auto& r : oja_records) max_norm = std::max(max_norm, r.weight_norm);
    max_norm = std::max(max_norm, 1.5);

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    ofs << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n";
    ofs << "<rect width=\"100%\" height=\"100%\" fill=\"#1e1e2e\"/>\n";
    ofs << "<text x=\"" << (width / 2) << "\" y=\"35\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"16\" font-weight=\"bold\" text-anchor=\"middle\">Weight Magnitude: Classical Hebbian vs Oja's Modified Rule</text>\n";

    // Axes
    ofs << "<line x1=\"" << pad_l << "\" y1=\"" << (pad_t + plot_h) << "\" x2=\"" << (pad_l + plot_w) << "\" y2=\"" << (pad_t + plot_h) << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";
    ofs << "<line x1=\"" << pad_l << "\" y1=\"" << pad_t << "\" x2=\"" << pad_l << "\" y2=\"" << (pad_t + plot_h) << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";

    ofs << "<text x=\"" << (pad_l + plot_w / 2) << "\" y=\"" << (height - 15) << "\" fill=\"#a6adc8\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\">Training Step</text>\n";
    ofs << "<text x=\"20\" y=\"" << (pad_t + plot_h / 2) << "\" fill=\"#a6adc8\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\" transform=\"rotate(-90 20 " << (pad_t + plot_h / 2) << ")\">Weight Norm ||w||</text>\n";

    // Grid ticks
    for (int t = 0; t <= 5; ++t) {
        double val = (static_cast<double>(t) / 5.0) * max_norm;
        double y_pos = (pad_t + plot_h) - (static_cast<double>(t) / 5.0) * plot_h;
        ofs << "<line x1=\"" << (pad_l - 5) << "\" y1=\"" << y_pos << "\" x2=\"" << (pad_l + plot_w) << "\" y2=\"" << y_pos << "\" stroke=\"#313244\" stroke-dasharray=\"3,3\"/>\n";
        ofs << "<text x=\"" << (pad_l - 10) << "\" y=\"" << (y_pos + 4) << "\" fill=\"#9399b2\" font-family=\"sans-serif\" font-size=\"10\" text-anchor=\"end\">" << std::fixed << std::setprecision(1) << val << "</text>\n";
    }

    // Hebbian Polyline (Red/Pink)
    ofs << "<polyline fill=\"none\" stroke=\"#f38ba8\" stroke-width=\"2.5\" points=\"";
    for (const auto& r : hebbian_records) {
        double nx = static_cast<double>(r.step) / max_step;
        double ny = r.weight_norm / max_norm;
        double px = pad_l + nx * plot_w;
        double py = (pad_t + plot_h) - ny * plot_h;
        ofs << px << "," << py << " ";
    }
    ofs << "\"/>\n";

    // Oja Polyline (Green)
    ofs << "<polyline fill=\"none\" stroke=\"#a6e3a1\" stroke-width=\"2.5\" points=\"";
    for (const auto& r : oja_records) {
        double nx = static_cast<double>(r.step) / max_step;
        double ny = r.weight_norm / max_norm;
        double px = pad_l + nx * plot_w;
        double py = (pad_t + plot_h) - ny * plot_h;
        ofs << px << "," << py << " ";
    }
    ofs << "\"/>\n";

    // Legend
    size_t leg_x = pad_l + plot_w + 20;
    size_t leg_y = pad_t + 30;

    ofs << "<rect x=\"" << leg_x << "\" y=\"" << (leg_y - 10) << "\" width=\"14\" height=\"14\" fill=\"#f38ba8\"/>\n";
    ofs << "<text x=\"" << (leg_x + 22) << "\" y=\"" << (leg_y + 2) << "\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"12\">Basic Hebbian (Divergent)</text>\n";

    ofs << "<rect x=\"" << leg_x << "\" y=\"" << (leg_y + 20) << "\" width=\"14\" height=\"14\" fill=\"#a6e3a1\"/>\n";
    ofs << "<text x=\"" << (leg_x + 22) << "\" y=\"" << (leg_y + 32) << "\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"12\">Oja's Rule (||w|| -> 1.0)</text>\n";

    ofs << "</svg>\n";
}

void Phase7Visualizer::render_competitive_clusters(
    const std::string& filepath,
    const Tensor& data_points,
    const std::vector<size_t>& assignments,
    const std::vector<CompetitiveStepRecord>& /*trajectory*/,
    const Tensor& final_prototypes
) {
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return;

    size_t width = 650, height = 550;
    size_t pad_l = 60, pad_r = 60, pad_t = 60, pad_b = 60;
    size_t plot_w = width - pad_l - pad_r;
    size_t plot_h = height - pad_t - pad_b;

    double min_x = -3.0, max_x = 3.0;
    double min_y = -3.0, max_y = 3.0;

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    ofs << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n";
    ofs << "<rect width=\"100%\" height=\"100%\" fill=\"#1e1e2e\"/>\n";
    ofs << "<text x=\"" << (width / 2) << "\" y=\"35\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"16\" font-weight=\"bold\" text-anchor=\"middle\">Competitive Learning: Winner-Take-All Prototype Clustering</text>\n";

    // Axes
    ofs << "<line x1=\"" << pad_l << "\" y1=\"" << (pad_t + plot_h) << "\" x2=\"" << (pad_l + plot_w) << "\" y2=\"" << (pad_t + plot_h) << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";
    ofs << "<line x1=\"" << pad_l << "\" y1=\"" << pad_t << "\" x2=\"" << pad_l << "\" y2=\"" << (pad_t + plot_h) << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";

    std::vector<std::string> cluster_colors = {"#89b4fa", "#a6e3a1", "#fab387", "#f38ba8"};

    // Plot data points with cluster color
    size_t n_samples = data_points.shape()[0];
    for (size_t i = 0; i < n_samples; ++i) {
        double x_val = data_points.at({i, 0});
        double y_val = data_points.at({i, 1});
        size_t c = (i < assignments.size()) ? assignments[i] : 0;
        std::string color = cluster_colors[c % cluster_colors.size()];

        double px = pad_l + ((x_val - min_x) / (max_x - min_x)) * plot_w;
        double py = (pad_t + plot_h) - ((y_val - min_y) / (max_y - min_y)) * plot_h;

        ofs << "<circle cx=\"" << px << "\" cy=\"" << py << "\" r=\"4\" fill=\"" << color << "\" opacity=\"0.75\"/>\n";
    }

    // Plot final prototypes as prominent diamonds
    size_t num_prototypes = final_prototypes.shape()[0];
    for (size_t k = 0; k < num_prototypes; ++k) {
        double px_val = final_prototypes.at({k, 0});
        double py_val = final_prototypes.at({k, 1});

        double px = pad_l + ((px_val - min_x) / (max_x - min_x)) * plot_w;
        double py = (pad_t + plot_h) - ((py_val - min_y) / (max_y - min_y)) * plot_h;

        // Prominent diamond
        ofs << "<polygon points=\""
            << px << "," << (py - 10) << " "
            << (px + 10) << "," << py << " "
            << px << "," << (py + 10) << " "
            << (px - 10) << "," << py << "\" "
            << "fill=\"#f9e2af\" stroke=\"#11111b\" stroke-width=\"2\"/>\n";
        ofs << "<text x=\"" << (px + 14) << "\" y=\"" << (py + 4) << "\" fill=\"#f9e2af\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\">P" << (k + 1) << "</text>\n";
    }

    ofs << "</svg>\n";
}

void Phase7Visualizer::render_error_correction_curve(
    const std::string& filepath,
    const std::vector<ErrorCorrectionEpochRecord>& records
) {
    std::ofstream ofs(filepath);
    if (!ofs.is_open() || records.empty()) return;

    size_t width = 750, height = 450;
    size_t pad_l = 80, pad_r = 60, pad_t = 60, pad_b = 60;
    size_t plot_w = width - pad_l - pad_r;
    size_t plot_h = height - pad_t - pad_b;

    double max_epoch = static_cast<double>(records.back().epoch);
    double max_errors = 0.0;
    for (const auto& r : records) max_errors = std::max(max_errors, static_cast<double>(r.error_count));
    max_errors = std::max(max_errors, 1.0);

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    ofs << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n";
    ofs << "<rect width=\"100%\" height=\"100%\" fill=\"#1e1e2e\"/>\n";
    ofs << "<text x=\"" << (width / 2) << "\" y=\"35\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"16\" font-weight=\"bold\" text-anchor=\"middle\">Error-Correction Learning: Misclassifications vs Epoch</text>\n";

    // Axes
    ofs << "<line x1=\"" << pad_l << "\" y1=\"" << (pad_t + plot_h) << "\" x2=\"" << (pad_l + plot_w) << "\" y2=\"" << (pad_t + plot_h) << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";
    ofs << "<line x1=\"" << pad_l << "\" y1=\"" << pad_t << "\" x2=\"" << pad_l << "\" y2=\"" << (pad_t + plot_h) << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";

    ofs << "<text x=\"" << (pad_l + plot_w / 2) << "\" y=\"" << (height - 15) << "\" fill=\"#a6adc8\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\">Epoch</text>\n";
    ofs << "<text x=\"20\" y=\"" << (pad_t + plot_h / 2) << "\" fill=\"#a6adc8\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\" transform=\"rotate(-90 20 " << (pad_t + plot_h / 2) << ")\">Misclassifications Count</text>\n";

    for (int t = 0; t <= 5; ++t) {
        double val = (static_cast<double>(t) / 5.0) * max_errors;
        double y_pos = (pad_t + plot_h) - (static_cast<double>(t) / 5.0) * plot_h;
        ofs << "<line x1=\"" << (pad_l - 5) << "\" y1=\"" << y_pos << "\" x2=\"" << (pad_l + plot_w) << "\" y2=\"" << y_pos << "\" stroke=\"#313244\" stroke-dasharray=\"3,3\"/>\n";
        ofs << "<text x=\"" << (pad_l - 10) << "\" y=\"" << (y_pos + 4) << "\" fill=\"#9399b2\" font-family=\"sans-serif\" font-size=\"10\" text-anchor=\"end\">" << static_cast<int>(val) << "</text>\n";
    }

    ofs << "<polyline fill=\"none\" stroke=\"#89b4fa\" stroke-width=\"2.5\" points=\"";
    for (const auto& r : records) {
        double nx = (max_epoch > 0.0) ? static_cast<double>(r.epoch) / max_epoch : 0.0;
        double ny = static_cast<double>(r.error_count) / max_errors;
        double px = pad_l + nx * plot_w;
        double py = (pad_t + plot_h) - ny * plot_h;
        ofs << px << "," << py << " ";
    }
    ofs << "\"/>\n";

    ofs << "</svg>\n";
}

void Phase7Visualizer::render_energy_trajectory(
    const std::string& filepath,
    const std::vector<EnergyStepRecord>& trajectory
) {
    std::ofstream ofs(filepath);
    if (!ofs.is_open() || trajectory.empty()) return;

    size_t width = 750, height = 450;
    size_t pad_l = 80, pad_r = 60, pad_t = 60, pad_b = 60;
    size_t plot_w = width - pad_l - pad_r;
    size_t plot_h = height - pad_t - pad_b;

    double max_step = static_cast<double>(trajectory.back().step);
    double min_e = 1e9, max_e = -1e9;
    for (const auto& r : trajectory) {
        min_e = std::min(min_e, r.energy);
        max_e = std::max(max_e, r.energy);
    }
    if (std::abs(max_e - min_e) < 1e-4) max_e = min_e + 1.0;

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    ofs << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n";
    ofs << "<rect width=\"100%\" height=\"100%\" fill=\"#1e1e2e\"/>\n";
    ofs << "<text x=\"" << (width / 2) << "\" y=\"35\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"16\" font-weight=\"bold\" text-anchor=\"middle\">Energy Trajectory: Monotonic Energy Minimization</text>\n";

    // Axes
    ofs << "<line x1=\"" << pad_l << "\" y1=\"" << (pad_t + plot_h) << "\" x2=\"" << (pad_l + plot_w) << "\" y2=\"" << (pad_t + plot_h) << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";
    ofs << "<line x1=\"" << pad_l << "\" y1=\"" << pad_t << "\" x2=\"" << pad_l << "\" y2=\"" << (pad_t + plot_h) << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";

    ofs << "<text x=\"" << (pad_l + plot_w / 2) << "\" y=\"" << (height - 15) << "\" fill=\"#a6adc8\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\">Asynchronous Update Step</text>\n";
    ofs << "<text x=\"20\" y=\"" << (pad_t + plot_h / 2) << "\" fill=\"#a6adc8\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\" transform=\"rotate(-90 20 " << (pad_t + plot_h / 2) << ")\">Energy E(s)</text>\n";

    for (int t = 0; t <= 5; ++t) {
        double val = min_e + (static_cast<double>(t) / 5.0) * (max_e - min_e);
        double y_pos = (pad_t + plot_h) - (static_cast<double>(t) / 5.0) * plot_h;
        ofs << "<line x1=\"" << (pad_l - 5) << "\" y1=\"" << y_pos << "\" x2=\"" << (pad_l + plot_w) << "\" y2=\"" << y_pos << "\" stroke=\"#313244\" stroke-dasharray=\"3,3\"/>\n";
        ofs << "<text x=\"" << (pad_l - 10) << "\" y=\"" << (y_pos + 4) << "\" fill=\"#9399b2\" font-family=\"sans-serif\" font-size=\"10\" text-anchor=\"end\">" << std::fixed << std::setprecision(2) << val << "</text>\n";
    }

    ofs << "<polyline fill=\"none\" stroke=\"#fab387\" stroke-width=\"2.5\" points=\"";
    for (const auto& r : trajectory) {
        double nx = (max_step > 0.0) ? static_cast<double>(r.step) / max_step : 0.0;
        double ny = (r.energy - min_e) / (max_e - min_e);
        double px = pad_l + nx * plot_w;
        double py = (pad_t + plot_h) - ny * plot_h;
        ofs << px << "," << py << " ";
    }
    ofs << "\"/>\n";

    // Mark steps with dots
    for (const auto& r : trajectory) {
        double nx = (max_step > 0.0) ? static_cast<double>(r.step) / max_step : 0.0;
        double ny = (r.energy - min_e) / (max_e - min_e);
        double px = pad_l + nx * plot_w;
        double py = (pad_t + plot_h) - ny * plot_h;
        ofs << "<circle cx=\"" << px << "\" cy=\"" << py << "\" r=\"4\" fill=\"#f9e2af\"/>\n";
    }

    ofs << "</svg>\n";
}

void Phase7Visualizer::render_comparison_table(
    const std::string& filepath
) {
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return;

    size_t width = 900, height = 480;

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    ofs << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n";
    ofs << "<rect width=\"100%\" height=\"100%\" fill=\"#1e1e2e\"/>\n";
    ofs << "<text x=\"" << (width / 2) << "\" y=\"35\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"18\" font-weight=\"bold\" text-anchor=\"middle\">Conceptual Comparison of Classical & Alternative Learning Paradigms</text>\n";

    // Table Header
    ofs << "<rect x=\"30\" y=\"60\" width=\"840\" height=\"35\" fill=\"#313244\" rx=\"4\"/>\n";
    ofs << "<text x=\"45\" y=\"83\" fill=\"#89b4fa\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\">Paradigm</text>\n";
    ofs << "<text x=\"165\" y=\"83\" fill=\"#89b4fa\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\">Supervision</text>\n";
    ofs << "<text x=\"265\" y=\"83\" fill=\"#89b4fa\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\">Learning Signal</text>\n";
    ofs << "<text x=\"410\" y=\"83\" fill=\"#89b4fa\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\">Update Mechanism</text>\n";
    ofs << "<text x=\"620\" y=\"83\" fill=\"#89b4fa\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\">Organizing Principle</text>\n";

    struct Row {
        std::string name;
        std::string sup;
        std::string signal;
        std::string update;
        std::string principle;
    };

    std::vector<Row> rows = {
        {"Hebbian", "Unsupervised", "x_i * y correlation", "Delta w = eta * y * x", "Associative co-activation"},
        {"Modified (Oja)", "Unsupervised", "x_i * y - y^2 * w", "Delta w = eta * y (x - y w)", "PCA / Normalized projection"},
        {"Competitive (WTA)", "Unsupervised", "Distance ||x - m_k||", "m_c <- m_c + eta (x - m_c)", "Voronoi clustering / Prototypes"},
        {"Error-Correction", "Supervised", "e = y_targ - y_pred", "w <- w + eta * e * x", "Hyperplane boundary shift"},
        {"Energy-Based (Hopfield)", "Content-Addressed", "Symmetric weights", "s_i <- sgn(sum w_ij s_j)", "Lyapunov energy descent"}
    };

    size_t row_y = 110;
    for (size_t i = 0; i < rows.size(); ++i) {
        std::string bg = (i % 2 == 0) ? "#181825" : "#1e1e2e";
        ofs << "<rect x=\"30\" y=\"" << (row_y - 15) << "\" width=\"840\" height=\"35\" fill=\"" << bg << "\"/>\n";
        ofs << "<text x=\"45\" y=\"" << (row_y + 8) << "\" fill=\"#cba6f7\" font-family=\"sans-serif\" font-size=\"11\" font-weight=\"bold\">" << rows[i].name << "</text>\n";
        ofs << "<text x=\"165\" y=\"" << (row_y + 8) << "\" fill=\"#a6adc8\" font-family=\"sans-serif\" font-size=\"11\">" << rows[i].sup << "</text>\n";
        ofs << "<text x=\"265\" y=\"" << (row_y + 8) << "\" fill=\"#fab387\" font-family=\"sans-serif\" font-size=\"11\">" << rows[i].signal << "</text>\n";
        ofs << "<text x=\"410\" y=\"" << (row_y + 8) << "\" fill=\"#a6e3a1\" font-family=\"sans-serif\" font-size=\"11\">" << rows[i].update << "</text>\n";
        ofs << "<text x=\"620\" y=\"" << (row_y + 8) << "\" fill=\"#cdd6f4\" font-family=\"sans-serif\" font-size=\"11\">" << rows[i].principle << "</text>\n";
        row_y += 40;
    }

    ofs << "</svg>\n";
}

} // namespace roadguard::fundamentals
