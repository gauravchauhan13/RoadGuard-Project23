#include "roadguard/sequence/deterioration_lstm.hpp"
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <random>
#include <numeric>
#include <cmath>
#include <algorithm>
#include <map>

namespace roadguard::sequence {

PavementDeteriorationLSTM::PavementDeteriorationLSTM(
    size_t input_dim,
    size_t hidden_dim,
    size_t horizon,
    unsigned int seed
) : cell_(input_dim, hidden_dim, seed), horizon_(horizon) {
    size_t proj_w_sz = horizon_ * hidden_dim;
    W_y_.resize(proj_w_sz);
    b_y_.resize(horizon_, 0.0);
    dW_y_.resize(proj_w_sz, 0.0);
    db_y_.resize(horizon_, 0.0);

    init_projection(seed + 1);
}

void PavementDeteriorationLSTM::init_projection(unsigned int seed) {
    std::mt19937 gen(seed);
    size_t hidden_dim = cell_.hidden_dim();
    double limit = std::sqrt(6.0 / static_cast<double>(hidden_dim + horizon_));
    std::uniform_real_distribution<double> dist(-limit, limit);

    for (size_t i = 0; i < W_y_.size(); ++i) {
        W_y_[i] = dist(gen);
    }
    for (size_t i = 0; i < b_y_.size(); ++i) {
        b_y_[i] = 0.0;
    }
}

size_t PavementDeteriorationLSTM::total_parameter_count() const noexcept {
    // Cell parameters: 4 * (H * D + H * H + H) + Projection Head: (H * Horizon + Horizon)
    return cell_.parameter_count() + (horizon_ * cell_.hidden_dim() + horizon_);
}

std::vector<double> PavementDeteriorationLSTM::forward(
    const std::vector<std::vector<double>>& sequence,
    std::vector<LSTMStepCache>& sequence_cache
) const {
    size_t T = sequence.size();
    size_t hidden_dim = cell_.hidden_dim();

    sequence_cache.resize(T);

    std::vector<double> h_curr(hidden_dim, 0.0);
    std::vector<double> c_curr(hidden_dim, 0.0);
    std::vector<double> h_next(hidden_dim);
    std::vector<double> c_next(hidden_dim);

    for (size_t t = 0; t < T; ++t) {
        cell_.forward_step(sequence[t], h_curr, c_curr, h_next, c_next, sequence_cache[t]);
        h_curr = h_next;
        c_curr = c_next;
    }

    // Projection head: y_pred = W_y * h_T + b_y
    std::vector<double> y_pred(horizon_, 0.0);
    for (size_t h = 0; h < horizon_; ++h) {
        double val = b_y_[h];
        for (size_t k = 0; k < hidden_dim; ++k) {
            val += W_y_[h * hidden_dim + k] * h_curr[k];
        }
        y_pred[h] = val;
    }

    return y_pred;
}

std::vector<double> PavementDeteriorationLSTM::predict(
    const std::vector<std::vector<double>>& sequence
) const {
    std::vector<LSTMStepCache> cache;
    return forward(sequence, cache);
}

double PavementDeteriorationLSTM::train_epoch(
    const std::vector<SequenceWindow>& train_set,
    double lr,
    size_t batch_size
) {
    if (train_set.empty()) return 0.0;

    size_t hidden_dim = cell_.hidden_dim();
    double total_loss = 0.0;
    size_t num_samples = train_set.size();

    // Zero gradient accumulators
    cell_.zero_gradients();
    std::fill(dW_y_.begin(), dW_y_.end(), 0.0);
    std::fill(db_y_.begin(), db_y_.end(), 0.0);

    size_t accumulated_in_batch = 0;

    for (size_t idx = 0; idx < num_samples; ++idx) {
        const auto& sample = train_set[idx];
        const auto& X = sample.x;
        const auto& Y = sample.y;
        size_t T = X.size();

        // 1. Forward pass
        std::vector<LSTMStepCache> cache;
        std::vector<double> y_pred = forward(X, cache);

        // 2. Compute MSE loss & output error
        std::vector<double> dy_pred(horizon_);
        double sample_loss = 0.0;
        for (size_t h = 0; h < horizon_; ++h) {
            double err = y_pred[h] - Y[h];
            sample_loss += err * err;
            dy_pred[h] = (2.0 / static_cast<double>(horizon_)) * err;
        }
        total_loss += (sample_loss / static_cast<double>(horizon_));

        // 3. Backprop through linear projection head
        std::vector<double> dh_T(hidden_dim, 0.0);
        const auto& h_T = cache.back().h;

        for (size_t h = 0; h < horizon_; ++h) {
            double dy_h = dy_pred[h];
            db_y_[h] += dy_h;
            for (size_t k = 0; k < hidden_dim; ++k) {
                dW_y_[h * hidden_dim + k] += dy_h * h_T[k];
                dh_T[k] += W_y_[h * hidden_dim + k] * dy_h;
            }
        }

        // 4. Backprop through time (BPTT) through unrolled sequence
        std::vector<double> dh_curr = dh_T;
        std::vector<double> dc_curr(hidden_dim, 0.0);
        std::vector<double> dh_prev(hidden_dim);
        std::vector<double> dc_prev(hidden_dim);

        for (int t = static_cast<int>(T) - 1; t >= 0; --t) {
            cell_.backward_step(cache[t], dh_curr, dc_curr, dh_prev, dc_prev);
            dh_curr = dh_prev;
            dc_curr = dc_prev;
        }

        accumulated_in_batch++;

        // Apply parameter updates at mini-batch boundaries or final sample
        if (accumulated_in_batch >= batch_size || idx == num_samples - 1) {
            double batch_scale = 1.0 / static_cast<double>(accumulated_in_batch);

            // Scale linear head gradients
            for (double& g : dW_y_) g *= batch_scale;
            for (double& g : db_y_) g *= batch_scale;

            // Scale cell gradients
            for (double& g : cell_.dW_f) g *= batch_scale;
            for (double& g : cell_.dW_i) g *= batch_scale;
            for (double& g : cell_.dW_c) g *= batch_scale;
            for (double& g : cell_.dW_o) g *= batch_scale;
            for (double& g : cell_.dU_f) g *= batch_scale;
            for (double& g : cell_.dU_i) g *= batch_scale;
            for (double& g : cell_.dU_c) g *= batch_scale;
            for (double& g : cell_.dU_o) g *= batch_scale;
            for (double& g : cell_.db_f) g *= batch_scale;
            for (double& g : cell_.db_i) g *= batch_scale;
            for (double& g : cell_.db_c) g *= batch_scale;
            for (double& g : cell_.db_o) g *= batch_scale;

            // Gradient clipping on projection head
            double wy_norm_sq = 0.0;
            for (double g : dW_y_) wy_norm_sq += g * g;
            for (double g : db_y_) wy_norm_sq += g * g;
            double wy_norm = std::sqrt(wy_norm_sq);
            double wy_scale = (wy_norm > 5.0) ? (5.0 / wy_norm) : 1.0;

            for (size_t i = 0; i < W_y_.size(); ++i) {
                W_y_[i] -= lr * (dW_y_[i] * wy_scale + 0.0001 * W_y_[i]);
            }
            for (size_t i = 0; i < b_y_.size(); ++i) {
                b_y_[i] -= lr * (db_y_[i] * wy_scale);
            }

            // Apply cell parameter update
            cell_.apply_gradients(lr, 5.0, 0.0001);

            // Reset accumulators only if lr > 0 (keep gradients for gradient checking when lr == 0)
            if (lr > 0.0) {
                cell_.zero_gradients();
                std::fill(dW_y_.begin(), dW_y_.end(), 0.0);
                std::fill(db_y_.begin(), db_y_.end(), 0.0);
            }
            accumulated_in_batch = 0;
        }
    }

    return total_loss / static_cast<double>(num_samples);
}

DeteriorationEvalMetrics PavementDeteriorationLSTM::evaluate(
    const std::vector<SequenceWindow>& dataset
) const {
    DeteriorationEvalMetrics metrics;
    metrics.total_windows = dataset.size();
    if (dataset.empty()) return metrics;

    metrics.per_horizon_mae_pci.assign(horizon_, 0.0);

    double sum_abs_err = 0.0;
    double sum_sq_err = 0.0;
    double max_err_pci = 0.0;
    size_t total_points = dataset.size() * horizon_;

    for (const auto& sample : dataset) {
        std::vector<double> y_pred = predict(sample.x);

        for (size_t h = 0; h < horizon_; ++h) {
            double diff = std::abs(y_pred[h] - sample.y[h]);
            double diff_pci = diff * 100.0;

            sum_abs_err += diff;
            sum_sq_err += diff * diff;
            metrics.per_horizon_mae_pci[h] += diff_pci;

            if (diff_pci > max_err_pci) {
                max_err_pci = diff_pci;
            }
        }
    }

    metrics.normalized_mae = sum_abs_err / static_cast<double>(total_points);
    metrics.pci_point_mae = metrics.normalized_mae * 100.0;

    metrics.normalized_rmse = std::sqrt(sum_sq_err / static_cast<double>(total_points));
    metrics.pci_point_rmse = metrics.normalized_rmse * 100.0;

    metrics.max_error_pci = max_err_pci;

    for (size_t h = 0; h < horizon_; ++h) {
        metrics.per_horizon_mae_pci[h] /= static_cast<double>(dataset.size());
    }

    return metrics;
}

std::vector<ForecastRecord> PavementDeteriorationLSTM::generate_forecast_samples(
    const std::vector<SequenceWindow>& dataset,
    size_t max_samples
) const {
    std::vector<ForecastRecord> records;
    size_t count = std::min(max_samples, dataset.size());

    for (size_t i = 0; i < count; ++i) {
        const auto& s = dataset[i];
        std::vector<double> y_pred = predict(s.x);

        ForecastRecord rec;
        rec.segment_id = s.segment_id;
        rec.window_index = s.window_index;

        rec.historical_pci.resize(s.x.size());
        for (size_t t = 0; t < s.x.size(); ++t) {
            rec.historical_pci[t] = s.x[t][0] * 100.0;
        }

        rec.ground_truth_y.resize(s.y.size());
        rec.predicted_y.resize(y_pred.size());
        for (size_t h = 0; h < s.y.size(); ++h) {
            rec.ground_truth_y[h] = s.y[h] * 100.0;
            rec.predicted_y[h] = y_pred[h] * 100.0;
        }

        records.push_back(rec);
    }

    return records;
}

std::string PavementDeteriorationLSTM::compute_model_checksum() const {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(8);

    auto hash_vec = [&ss](const std::vector<double>& v) {
        for (double val : v) ss << val << ",";
    };

    hash_vec(cell_.W_f); hash_vec(cell_.W_i); hash_vec(cell_.W_c); hash_vec(cell_.W_o);
    hash_vec(cell_.U_f); hash_vec(cell_.U_i); hash_vec(cell_.U_c); hash_vec(cell_.U_o);
    hash_vec(cell_.b_f); hash_vec(cell_.b_i); hash_vec(cell_.b_c); hash_vec(cell_.b_o);
    hash_vec(W_y_); hash_vec(b_y_);

    std::string s = ss.str();
    // Simple 64-bit FNV-1a hash formatted as hex string
    uint64_t hash = 14695981039346656037ULL;
    for (char c : s) {
        hash ^= static_cast<uint64_t>(c);
        hash *= 1099511628211ULL;
    }

    std::ostringstream hex_ss;
    hex_ss << std::hex << std::setw(16) << std::setfill('0') << hash;
    return hex_ss.str();
}

bool PavementDeteriorationLSTM::save_checkpoint(const std::string& filepath) const {
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) return false;

    ofs << "{\n";
    ofs << "  \"model_architecture\": \"P23-SEQ-01_LSTM\",\n";
    ofs << "  \"input_dim\": " << cell_.input_dim() << ",\n";
    ofs << "  \"hidden_dim\": " << cell_.hidden_dim() << ",\n";
    ofs << "  \"horizon\": " << horizon_ << ",\n";
    ofs << "  \"total_parameters\": " << total_parameter_count() << ",\n";
    ofs << "  \"checksum\": \"" << compute_model_checksum() << "\",\n";

    auto write_array = [&ofs](const std::string& name, const std::vector<double>& v, bool last = false) {
        ofs << "  \"" << name << "\": [";
        for (size_t i = 0; i < v.size(); ++i) {
            ofs << std::fixed << std::setprecision(6) << v[i] << (i + 1 < v.size() ? ", " : "");
        }
        ofs << "]" << (last ? "\n" : ",\n");
    };

    write_array("W_f", cell_.W_f); write_array("W_i", cell_.W_i); write_array("W_c", cell_.W_c); write_array("W_o", cell_.W_o);
    write_array("U_f", cell_.U_f); write_array("U_i", cell_.U_i); write_array("U_c", cell_.U_c); write_array("U_o", cell_.U_o);
    write_array("b_f", cell_.b_f); write_array("b_i", cell_.b_i); write_array("b_c", cell_.b_c); write_array("b_o", cell_.b_o);
    write_array("W_y", W_y_); write_array("b_y", b_y_, true);

    ofs << "}\n";
    return true;
}

bool PavementDeteriorationLSTM::load_checkpoint(const std::string& filepath) {
    std::ifstream ifs(filepath);
    if (!ifs.is_open()) return false;

    std::string line;
    std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

    auto read_array = [&content](const std::string& name, std::vector<double>& target) {
        std::string search = "\"" + name + "\": [";
        size_t pos = content.find(search);
        if (pos == std::string::npos) return false;
        pos += search.length();
        size_t end_pos = content.find("]", pos);
        if (end_pos == std::string::npos) return false;

        std::string sub = content.substr(pos, end_pos - pos);
        std::stringstream ss(sub);
        std::string item;
        size_t idx = 0;
        while (std::getline(ss, item, ',') && idx < target.size()) {
            try {
                target[idx++] = std::stod(item);
            } catch (...) {}
        }
        return idx == target.size();
    };

    bool ok = true;
    ok &= read_array("W_f", cell_.W_f); ok &= read_array("W_i", cell_.W_i);
    ok &= read_array("W_c", cell_.W_c); ok &= read_array("W_o", cell_.W_o);
    ok &= read_array("U_f", cell_.U_f); ok &= read_array("U_i", cell_.U_i);
    ok &= read_array("U_c", cell_.U_c); ok &= read_array("U_o", cell_.U_o);
    ok &= read_array("b_f", cell_.b_f); ok &= read_array("b_i", cell_.b_i);
    ok &= read_array("b_c", cell_.b_c); ok &= read_array("b_o", cell_.b_o);
    ok &= read_array("W_y", W_y_); ok &= read_array("b_y", b_y_);

    return ok;
}

std::vector<SequenceWindow> PavementDeteriorationLSTM::load_windows_from_csv(
    const std::string& csv_path,
    const std::string& split_filter
) {
    std::vector<SequenceWindow> windows;
    std::ifstream ifs(csv_path);
    if (!ifs.is_open()) return windows;

    std::string line;
    std::getline(ifs, line); // Header line

    struct RawRow {
        std::string segment_id;
        std::string split;
        int time_index;
        double pci_norm;
        double traffic;
        double weather;
    };

    std::map<std::string, std::vector<RawRow>> segment_map;

    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::stringstream ss(line);
        std::string seg_id, split_str, t_idx_str, el_yr, pci_str, pci_norm_str, traf_str, weath_str;

        std::getline(ss, seg_id, ',');
        std::getline(ss, split_str, ',');
        std::getline(ss, t_idx_str, ',');
        std::getline(ss, el_yr, ',');
        std::getline(ss, pci_str, ',');
        std::getline(ss, pci_norm_str, ',');
        std::getline(ss, traf_str, ',');
        std::getline(ss, weath_str, ',');

        if (!split_filter.empty() && split_str != split_filter) {
            continue;
        }

        RawRow r;
        r.segment_id = seg_id;
        r.split = split_str;
        r.time_index = std::stoi(t_idx_str);
        r.pci_norm = std::stod(pci_norm_str);
        r.traffic = std::stod(traf_str);
        r.weather = std::stod(weath_str);

        segment_map[seg_id].push_back(r);
    }

    // Generate 3 sliding windows per segment: [0..5]->[6..9], [1..6]->[7..10], [2..7]->[8..11]
    for (auto& [seg_id, rows] : segment_map) {
        if (rows.size() != 12) continue;

        // Sort by time_index just in case
        std::sort(rows.begin(), rows.end(), [](const RawRow& a, const RawRow& b) {
            return a.time_index < b.time_index;
        });

        for (int w = 0; w < 3; ++w) {
            SequenceWindow win;
            win.segment_id = seg_id;
            win.split = rows[0].split;
            win.window_index = w;
            win.x.resize(6);

            for (size_t t = 0; t < 6; ++t) {
                const auto& r = rows[w + t];
                win.x[t] = {r.pci_norm, r.traffic, r.weather};
            }

            win.y.resize(4);
            for (size_t h = 0; h < 4; ++h) {
                win.y[h] = rows[w + 6 + h].pci_norm;
            }

            windows.push_back(win);
        }
    }

    return windows;
}

bool PavementDeteriorationLSTM::export_trajectory_svg(
    const std::string& svg_path,
    const std::vector<ForecastRecord>& samples
) {
    if (samples.empty()) return false;

    std::ofstream ofs(svg_path);
    if (!ofs.is_open()) return false;

    double width = 950.0;
    double height = 520.0;
    double plot_x = 80.0;
    double plot_y = 420.0;
    double plot_w = 660.0;
    double plot_h = 320.0;

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\"" << height << "\" viewBox=\"0 0 " << width << " " << height << "\">\n"
        << "  <rect width=\"100%\" height=\"100%\" fill=\"#1e1e2e\"/>\n"
        << "  <text x=\"475\" y=\"35\" font-family=\"Arial, sans-serif\" font-size=\"20\" font-weight=\"bold\" fill=\"#cdd6f4\" text-anchor=\"middle\">"
        << "Project 23: Pavement Deterioration LSTM Multi-Step Forecasting (P23-SEQ-01)</text>\n"
        << "  <text x=\"475\" y=\"60\" font-family=\"Arial, sans-serif\" font-size=\"13\" fill=\"#a6adc8\" text-anchor=\"middle\">"
        << "Historical Observations (T=0..5) vs Ground Truth &amp; Predicted Future Trajectory (H=6..9)</text>\n";

    // Axes
    ofs << "  <line x1=\"" << plot_x << "\" y1=\"" << plot_y << "\" x2=\"" << (plot_x + plot_w) << "\" y2=\"" << plot_y << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";
    ofs << "  <line x1=\"" << plot_x << "\" y1=\"" << (plot_y - plot_h) << "\" x2=\"" << plot_x << "\" y2=\"" << plot_y << "\" stroke=\"#6c7086\" stroke-width=\"1.5\"/>\n";

    // History vs Forecast boundary line at t = 5.5 (between step 5 and step 6)
    double split_x = plot_x + (5.5 / 9.0) * plot_w;
    ofs << "  <line x1=\"" << split_x << "\" y1=\"" << (plot_y - plot_h) << "\" x2=\"" << split_x << "\" y2=\"" << plot_y << "\" stroke=\"#f38ba8\" stroke-width=\"1.5\" stroke-dasharray=\"4,4\"/>\n";
    ofs << "  <text x=\"" << (split_x - 10) << "\" y=\"" << (plot_y - plot_h + 20) << "\" font-family=\"Arial, sans-serif\" font-size=\"11\" fill=\"#a6adc8\" text-anchor=\"end\">History (T=6)</text>\n";
    ofs << "  <text x=\"" << (split_x + 10) << "\" y=\"" << (plot_y - plot_h + 20) << "\" font-family=\"Arial, sans-serif\" font-size=\"11\" fill=\"#f38ba8\" text-anchor=\"start\">Forecast (H=4)</text>\n";

    // Y ticks: 30 to 100 in steps of 10
    auto to_screen_y = [&](double pci) {
        return plot_y - ((pci - 30.0) / 70.0) * plot_h;
    };
    auto to_screen_x = [&](int step) {
        return plot_x + (static_cast<double>(step) / 9.0) * plot_w;
    };

    for (double pci = 30.0; pci <= 100.0; pci += 10.0) {
        double sy = to_screen_y(pci);
        ofs << "  <line x1=\"" << (plot_x - 5) << "\" y1=\"" << sy << "\" x2=\"" << plot_x << "\" y2=\"" << sy << "\" stroke=\"#a6adc8\" stroke-width=\"1\"/>\n";
        ofs << "  <text x=\"" << (plot_x - 10) << "\" y=\"" << (sy + 4) << "\" font-family=\"Arial, sans-serif\" font-size=\"11\" fill=\"#a6adc8\" text-anchor=\"end\">"
            << static_cast<int>(pci) << "</text>\n";
        ofs << "  <line x1=\"" << plot_x << "\" y1=\"" << sy << "\" x2=\"" << (plot_x + plot_w) << "\" y2=\"" << sy << "\" stroke=\"#313244\" stroke-width=\"1\" stroke-dasharray=\"2,4\"/>\n";
    }

    // X ticks: 0 through 9
    for (int step = 0; step <= 9; ++step) {
        double sx = to_screen_x(step);
        ofs << "  <line x1=\"" << sx << "\" y1=\"" << plot_y << "\" x2=\"" << sx << "\" y2=\"" << (plot_y + 5) << "\" stroke=\"#a6adc8\" stroke-width=\"1\"/>\n";
        ofs << "  <text x=\"" << sx << "\" y=\"" << (plot_y + 20) << "\" font-family=\"Arial, sans-serif\" font-size=\"11\" fill=\"#a6adc8\" text-anchor=\"middle\">"
            << "t=" << step << "</text>\n";
    }

    // Colors for distinct sample lines
    std::vector<std::string> colors = {"#89b4fa", "#a6e3a1", "#fab387", "#cba6f7", "#94e2d5"};

    // Render up to 3 distinct sample trajectories
    size_t display_count = std::min(samples.size(), size_t(3));
    for (size_t s = 0; s < display_count; ++s) {
        const auto& rec = samples[s];
        std::string col = colors[s % colors.size()];

        // 1. History curve: steps 0 to 5
        ofs << "  <polyline fill=\"none\" stroke=\"" << col << "\" stroke-width=\"3\" points=\"";
        for (int t = 0; t < 6; ++t) {
            ofs << to_screen_x(t) << "," << to_screen_y(rec.historical_pci[t]) << " ";
        }
        ofs << "\"/>\n";

        // 2. Ground truth continuation: steps 5 to 9
        ofs << "  <polyline fill=\"none\" stroke=\"" << col << "\" stroke-width=\"2\" stroke-dasharray=\"3,3\" points=\""
            << to_screen_x(5) << "," << to_screen_y(rec.historical_pci[5]) << " ";
        for (int h = 0; h < 4; ++h) {
            ofs << to_screen_x(6 + h) << "," << to_screen_y(rec.ground_truth_y[h]) << " ";
        }
        ofs << "\"/>\n";

        // 3. Predicted trajectory: steps 5 to 9 (Solid bright line with circles)
        ofs << "  <polyline fill=\"none\" stroke=\"#f9e2af\" stroke-width=\"3\" points=\""
            << to_screen_x(5) << "," << to_screen_y(rec.historical_pci[5]) << " ";
        for (int h = 0; h < 4; ++h) {
            ofs << to_screen_x(6 + h) << "," << to_screen_y(rec.predicted_y[h]) << " ";
        }
        ofs << "\"/>\n";

        // Draw circles on predictions
        for (int h = 0; h < 4; ++h) {
            ofs << "  <circle cx=\"" << to_screen_x(6 + h) << "\" cy=\"" << to_screen_y(rec.predicted_y[h])
                << "\" r=\"4.5\" fill=\"#f9e2af\" stroke=\"#1e1e2e\" stroke-width=\"1.5\"/>\n";
        }
    }

    // Legend
    double leg_x = 760.0;
    double leg_y = 120.0;
    ofs << "  <rect x=\"" << leg_x << "\" y=\"" << (leg_y - 15) << "\" width=\"170\" height=\"160\" fill=\"#181825\" stroke=\"#45475a\" rx=\"6\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 10) << "\" y=\"" << (leg_y + 10) << "\" font-family=\"Arial, sans-serif\" font-size=\"13\" font-weight=\"bold\" fill=\"#cdd6f4\">Legend</text>\n";

    ofs << "  <line x1=\"" << (leg_x + 10) << "\" y1=\"" << (leg_y + 35) << "\" x2=\"" << (leg_x + 40) << "\" y2=\"" << (leg_y + 35) << "\" stroke=\"#89b4fa\" stroke-width=\"3\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 48) << "\" y=\"" << (leg_y + 39) << "\" font-family=\"Arial, sans-serif\" font-size=\"11\" fill=\"#cdd6f4\">Historical PCI</text>\n";

    ofs << "  <line x1=\"" << (leg_x + 10) << "\" y1=\"" << (leg_y + 60) << "\" x2=\"" << (leg_x + 40) << "\" y2=\"" << (leg_y + 60) << "\" stroke=\"#89b4fa\" stroke-width=\"2\" stroke-dasharray=\"3,3\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 48) << "\" y=\"" << (leg_y + 64) << "\" font-family=\"Arial, sans-serif\" font-size=\"11\" fill=\"#a6adc8\">Ground Truth</text>\n";

    ofs << "  <line x1=\"" << (leg_x + 10) << "\" y1=\"" << (leg_y + 85) << "\" x2=\"" << (leg_x + 40) << "\" y2=\"" << (leg_y + 85) << "\" stroke=\"#f9e2af\" stroke-width=\"3\"/>\n";
    ofs << "  <circle cx=\"" << (leg_x + 25) << "\" cy=\"" << (leg_y + 85) << "\" r=\"4\" fill=\"#f9e2af\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 48) << "\" y=\"" << (leg_y + 89) << "\" font-family=\"Arial, sans-serif\" font-size=\"11\" fill=\"#f9e2af\">LSTM Forecast</text>\n";

    ofs << "  <line x1=\"" << (leg_x + 10) << "\" y1=\"" << (leg_y + 110) << "\" x2=\"" << (leg_x + 160) << "\" y2=\"" << (leg_y + 110) << "\" stroke=\"#313244\" stroke-width=\"1\"/>\n";
    ofs << "  <text x=\"" << (leg_x + 10) << "\" y=\"" << (leg_y + 130) << "\" font-family=\"Arial, sans-serif\" font-size=\"11\" fill=\"#bac2de\">Target: MAE &lt; 5.0 PCI</text>\n";

    ofs << "</svg>\n";
    return true;
}

} // namespace roadguard::sequence

