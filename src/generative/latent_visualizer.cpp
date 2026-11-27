#include "roadguard/generative/latent_visualizer.hpp"

#include <fstream>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <map>
#include <limits>

namespace roadguard::generative {

// Helper: base64 encode binary buffer
static std::string base64_encode(const std::vector<uint8_t>& data) {
    static const char* tbl = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);

    size_t i = 0;
    while (i < data.size()) {
        uint32_t b0 = data[i++];
        uint32_t b1 = (i < data.size()) ? data[i++] : 0;
        uint32_t b2 = (i < data.size()) ? data[i++] : 0;

        uint32_t triple = (b0 << 16) | (b1 << 8) | b2;

        out.push_back(tbl[(triple >> 18) & 0x3F]);
        out.push_back(tbl[(triple >> 12) & 0x3F]);
        out.push_back((i > data.size() + 1) ? '=' : tbl[(triple >> 6) & 0x3F]);
        out.push_back((i > data.size()) ? '=' : tbl[triple & 0x3F]);
    }
    return out;
}

// Helper: create uncompressed 24-bit BMP in memory
static std::vector<uint8_t> create_bmp_buffer(size_t width, size_t height, const std::vector<uint8_t>& rgb_data) {
    size_t row_stride = (width * 3 + 3) & ~3;
    size_t image_size = row_stride * height;
    size_t file_size = 54 + image_size;

    std::vector<uint8_t> bmp(file_size, 0);

    // BITMAPFILEHEADER
    bmp[0] = 'B'; bmp[1] = 'M';
    *reinterpret_cast<uint32_t*>(&bmp[2]) = static_cast<uint32_t>(file_size);
    *reinterpret_cast<uint32_t*>(&bmp[10]) = 54; // data offset

    // BITMAPINFOHEADER
    *reinterpret_cast<uint32_t*>(&bmp[14]) = 40; // header size
    *reinterpret_cast<int32_t*>(&bmp[18]) = static_cast<int32_t>(width);
    *reinterpret_cast<int32_t*>(&bmp[22]) = -static_cast<int32_t>(height); // top-down
    *reinterpret_cast<uint16_t*>(&bmp[26]) = 1;  // color planes
    *reinterpret_cast<uint16_t*>(&bmp[28]) = 24; // 24 bpp
    *reinterpret_cast<uint32_t*>(&bmp[34]) = static_cast<uint32_t>(image_size);

    for (size_t y = 0; y < height; ++y) {
        for (size_t x = 0; x < width; ++x) {
            size_t src_idx = (y * width + x) * 3;
            size_t dst_idx = 54 + y * row_stride + x * 3;
            // BMP stores BGR
            bmp[dst_idx + 0] = rgb_data[src_idx + 2]; // B
            bmp[dst_idx + 1] = rgb_data[src_idx + 1]; // G
            bmp[dst_idx + 2] = rgb_data[src_idx + 0]; // R
        }
    }

    return bmp;
}

bool LatentVisualizer::export_patch_pgm(
    const std::string& pgm_path,
    const std::vector<double>& pixels,
    size_t width,
    size_t height
) {
    std::ofstream ofs(pgm_path, std::ios::binary);
    if (!ofs.is_open()) return false;

    ofs << "P5\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> byte_buf(width * height);
    for (size_t i = 0; i < pixels.size() && i < byte_buf.size(); ++i) {
        double v = std::clamp(pixels[i], 0.0, 1.0);
        byte_buf[i] = static_cast<uint8_t>(v * 255.0);
    }
    ofs.write(reinterpret_cast<const char*>(byte_buf.data()), byte_buf.size());
    return true;
}

bool LatentVisualizer::export_latent_scatter_svg(
    const std::string& svg_path,
    const std::vector<LatentPoint>& points,
    const std::string& title
) {
    std::ofstream ofs(svg_path);
    if (!ofs.is_open()) return false;

    if (points.empty()) return false;

    // Find bounding box
    double min_x = std::numeric_limits<double>::infinity();
    double max_x = -std::numeric_limits<double>::infinity();
    double min_y = std::numeric_limits<double>::infinity();
    double max_y = -std::numeric_limits<double>::infinity();

    std::map<uint32_t, size_t> class_counts;

    for (const auto& pt : points) {
        min_x = std::min(min_x, pt.z1);
        max_x = std::max(max_x, pt.z1);
        min_y = std::min(min_y, pt.z2);
        max_y = std::max(max_y, pt.z2);
        class_counts[pt.class_id]++;
    }

    // Add 10% padding
    double pad_x = std::max(0.5, (max_x - min_x) * 0.1);
    double pad_y = std::max(0.5, (max_y - min_y) * 0.1);
    min_x -= pad_x; max_x += pad_x;
    min_y -= pad_y; max_y += pad_y;

    size_t canvas_w = 950;
    size_t canvas_h = 700;
    double plot_x = 90.0;
    double plot_y = 90.0;
    double plot_w = 620.0;
    double plot_h = 520.0;

    auto map_x = [min_x, max_x, plot_x, plot_w](double x) {
        return plot_x + (x - min_x) / (max_x - min_x) * plot_w;
    };
    auto map_y = [min_y, max_y, plot_y, plot_h](double y) {
        return plot_y + plot_h - (y - min_y) / (max_y - min_y) * plot_h;
    };

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << canvas_w << "\" height=\"" << canvas_h << "\" viewBox=\"0 0 " << canvas_w << " " << canvas_h << "\">\n"
        << "<rect width=\"100%\" height=\"100%\" fill=\"#0f172a\"/>\n"
        << "<text x=\"" << (canvas_w / 2) << "\" y=\"40\" fill=\"#f8fafc\" font-family=\"sans-serif\" font-size=\"20\" font-weight=\"bold\" text-anchor=\"middle\">" << title << "</text>\n"
        << "<text x=\"" << (canvas_w / 2) << "\" y=\"65\" fill=\"#94a3b8\" font-family=\"sans-serif\" font-size=\"13\" text-anchor=\"middle\">2D Unsupervised Latent Coordinate Space (z1, z2) Stratified by Distress Class</text>\n";

    // Plot Background
    ofs << "<rect x=\"" << plot_x << "\" y=\"" << plot_y << "\" width=\"" << plot_w << "\" height=\"" << plot_h << "\" fill=\"#1e293b\" stroke=\"#334155\" stroke-width=\"1.5\" rx=\"6\"/>\n";

    // Gridlines and axis ticks
    int num_ticks = 8;
    for (int i = 0; i <= num_ticks; ++i) {
        double t_x = min_x + i * (max_x - min_x) / num_ticks;
        double px = map_x(t_x);
        ofs << "<line x1=\"" << px << "\" y1=\"" << plot_y << "\" x2=\"" << px << "\" y2=\"" << (plot_y + plot_h) << "\" stroke=\"#334155\" stroke-dasharray=\"3,3\" stroke-width=\"0.8\"/>\n";
        ofs << "<text x=\"" << px << "\" y=\"" << (plot_y + plot_h + 20) << "\" fill=\"#94a3b8\" font-family=\"monospace\" font-size=\"11\" text-anchor=\"middle\">"
            << std::fixed << std::setprecision(1) << t_x << "</text>\n";

        double t_y = min_y + i * (max_y - min_y) / num_ticks;
        double py = map_y(t_y);
        ofs << "<line x1=\"" << plot_x << "\" y1=\"" << py << "\" x2=\"" << (plot_x + plot_w) << "\" y2=\"" << py << "\" stroke=\"#334155\" stroke-dasharray=\"3,3\" stroke-width=\"0.8\"/>\n";
        ofs << "<text x=\"" << (plot_x - 12) << "\" y=\"" << (py + 4) << "\" fill=\"#94a3b8\" font-family=\"monospace\" font-size=\"11\" text-anchor=\"end\">"
            << std::fixed << std::setprecision(1) << t_y << "</text>\n";
    }

    // Origin (0,0) axis crosshair if in range
    if (min_x <= 0.0 && max_x >= 0.0) {
        double zx = map_x(0.0);
        ofs << "<line x1=\"" << zx << "\" y1=\"" << plot_y << "\" x2=\"" << zx << "\" y2=\"" << (plot_y + plot_h) << "\" stroke=\"#64748b\" stroke-width=\"1.5\"/>\n";
    }
    if (min_y <= 0.0 && max_y >= 0.0) {
        double zy = map_y(0.0);
        ofs << "<line x1=\"" << plot_x << "\" y1=\"" << zy << "\" x2=\"" << (plot_x + plot_w) << "\" y2=\"" << zy << "\" stroke=\"#64748b\" stroke-width=\"1.5\"/>\n";
    }

    // Axis Labels
    ofs << "<text x=\"" << (plot_x + plot_w / 2) << "\" y=\"" << (plot_y + plot_h + 45) << "\" fill=\"#e2e8f0\" font-family=\"sans-serif\" font-size=\"14\" font-weight=\"bold\" text-anchor=\"middle\">Latent Dimension z1</text>\n";
    ofs << "<text x=\"30\" y=\"" << (plot_y + plot_h / 2) << "\" fill=\"#e2e8f0\" font-family=\"sans-serif\" font-size=\"14\" font-weight=\"bold\" text-anchor=\"middle\" transform=\"rotate(-90 30 " << (plot_y + plot_h / 2) << ")\">Latent Dimension z2</text>\n";

    // Class color map
    auto get_color = [](uint32_t cid) -> std::string {
        switch (cid) {
            case 0: return "#3b82f6"; // D00 - Blue
            case 1: return "#f97316"; // D10 - Orange
            case 2: return "#22c55e"; // D20 - Green
            case 3: return "#ef4444"; // D40 - Red
            default: return "#a855f7";
        }
    };

    // Plot Points
    for (const auto& pt : points) {
        double px = map_x(pt.z1);
        double py = map_y(pt.z2);
        std::string col = get_color(pt.class_id);

        ofs << "<circle cx=\"" << std::fixed << std::setprecision(2) << px
            << "\" cy=\"" << py
            << "\" r=\"3.5\" fill=\"" << col
            << "\" fill-opacity=\"0.75\" stroke=\"" << col << "\" stroke-width=\"0.8\"/>\n";
    }

    // Legend
    size_t leg_x = 735;
    size_t leg_y = 110;
    ofs << "<rect x=\"" << leg_x << "\" y=\"" << leg_y << "\" width=\"195\" height=\"200\" fill=\"#1e293b\" stroke=\"#334155\" stroke-width=\"1\" rx=\"6\"/>\n";
    ofs << "<text x=\"" << (leg_x + 15) << "\" y=\"" << (leg_y + 25) << "\" fill=\"#f8fafc\" font-family=\"sans-serif\" font-size=\"13\" font-weight=\"bold\">Distress Classes</text>\n";

    struct ClassLegend { uint32_t id; const char* name; const char* desc; };
    ClassLegend legends[] = {
        {0, "D00", "Longitudinal"},
        {1, "D10", "Transverse"},
        {2, "D20", "Alligator"},
        {3, "D40", "Pothole"}
    };

    for (size_t i = 0; i < 4; ++i) {
        size_t iy = leg_y + 55 + i * 36;
        std::string col = get_color(legends[i].id);
        size_t count = class_counts[legends[i].id];

        ofs << "<circle cx=\"" << (leg_x + 25) << "\" cy=\"" << (iy - 4) << "\" r=\"5.5\" fill=\"" << col << "\" stroke=\"#ffffff\" stroke-width=\"0.8\"/>\n";
        ofs << "<text x=\"" << (leg_x + 40) << "\" y=\"\"" << iy << "\" fill=\"#f8fafc\" font-family=\"sans-serif\" font-size=\"12\" font-weight=\"bold\">" << legends[i].name << "</text>\n";
        ofs << "<text x=\"" << (leg_x + 72) << "\" y=\"\"" << iy << "\" fill=\"#94a3b8\" font-family=\"sans-serif\" font-size=\"11\">" << legends[i].desc << " (" << count << ")</text>\n";
    }

    // Annotation card: unsupervised nature
    size_t info_y = leg_y + 220;
    ofs << "<rect x=\"" << leg_x << "\" y=\"" << info_y << "\" width=\"195\" height=\"140\" fill=\"#1e293b\" stroke=\"#334155\" stroke-width=\"1\" rx=\"6\"/>\n";
    ofs << "<text x=\"" << (leg_x + 15) << "\" y=\"" << (info_y + 22) << "\" fill=\"#38bdf8\" font-family=\"sans-serif\" font-size=\"11\" font-weight=\"bold\">Governance Notice</text>\n";
    ofs << "<text x=\"" << (leg_x + 15) << "\" y=\"" << (info_y + 42) << "\" fill=\"#cbd5e1\" font-family=\"sans-serif\" font-size=\"10\">VAE trained fully unsupervised.</text>\n";
    ofs << "<text x=\"" << (leg_x + 15) << "\" y=\"" << (info_y + 58) << "\" fill=\"#cbd5e1\" font-family=\"sans-serif\" font-size=\"10\">Class labels used for</text>\n";
    ofs << "<text x=\"" << (leg_x + 15) << "\" y=\"" << (info_y + 74) << "\" fill=\"#cbd5e1\" font-family=\"sans-serif\" font-size=\"10\">descriptive coloring only.</text>\n";
    ofs << "<text x=\"" << (leg_x + 15) << "\" y=\"" << (info_y + 96) << "\" fill=\"#94a3b8\" font-family=\"sans-serif\" font-size=\"9\">Overlapping clusters reflect</text>\n";
    ofs << "<text x=\"" << (leg_x + 15) << "\" y=\"" << (info_y + 110) << "\" fill=\"#94a3b8\" font-family=\"sans-serif\" font-size=\"9\">shared visual features.</text>\n";

    ofs << "</svg>\n";
    return true;
}

bool LatentVisualizer::export_manifold_traversal_svg(
    const std::string& svg_path,
    const VariationalAutoencoder& vae,
    int grid_size,
    double z_range
) {
    if (grid_size <= 1) grid_size = 15;

    size_t patch_dim = 32;
    size_t total_w = grid_size * patch_dim;
    size_t total_h = grid_size * patch_dim;

    std::vector<uint8_t> composite_rgb(total_w * total_h * 3, 0);

    for (int r = 0; r < grid_size; ++r) {
        double z2 = z_range - 2.0 * z_range * r / static_cast<double>(grid_size - 1);
        for (int c = 0; c < grid_size; ++c) {
            double z1 = -z_range + 2.0 * z_range * c / static_cast<double>(grid_size - 1);

            std::vector<double> z = {z1, z2};
            std::vector<double> decoded = vae.decode(z);

            // Copy to composite image
            for (size_t pr = 0; pr < patch_dim; ++pr) {
                for (size_t pc = 0; pc < patch_dim; ++pc) {
                    size_t out_r = r * patch_dim + pr;
                    size_t out_c = c * patch_dim + pc;
                    size_t out_idx = (out_r * total_w + out_c) * 3;

                    double v = std::clamp(decoded[pr * patch_dim + pc], 0.0, 1.0);
                    uint8_t gray = static_cast<uint8_t>(v * 255.0);

                    composite_rgb[out_idx + 0] = gray;
                    composite_rgb[out_idx + 1] = gray;
                    composite_rgb[out_idx + 2] = gray;
                }
            }
        }
    }

    std::vector<uint8_t> bmp_bytes = create_bmp_buffer(total_w, total_h, composite_rgb);
    std::string b64 = base64_encode(bmp_bytes);

    std::ofstream ofs(svg_path);
    if (!ofs.is_open()) return false;

    size_t margin = 60;
    size_t svg_w = total_w + margin * 2;
    size_t svg_h = total_h + margin * 2 + 30;

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<svg xmlns=\"http://www.w3.org/2000/svg\" xmlns:xlink=\"http://www.w3.org/1999/xlink\" width=\"" << svg_w << "\" height=\"" << svg_h << "\" viewBox=\"0 0 " << svg_w << " " << svg_h << "\">\n"
        << "<rect width=\"100%\" height=\"100%\" fill=\"#0f172a\"/>\n"
        << "<text x=\"" << (svg_w / 2) << "\" y=\"32\" fill=\"#f8fafc\" font-family=\"sans-serif\" font-size=\"18\" font-weight=\"bold\" text-anchor=\"middle\">P23-VAE-01: 2D Latent Manifold Traversal Grid</text>\n"
        << "<text x=\"" << (svg_w / 2) << "\" y=\"50\" fill=\"#94a3b8\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\">Continuous Decoded Defect Space over [" << -z_range << ", +" << z_range << "] x [" << -z_range << ", +" << z_range << "] (" << grid_size << "x" << grid_size << " patches)</text>\n";

    ofs << "<rect x=\"" << margin << "\" y=\"" << margin << "\" width=\"" << total_w << "\" height=\"" << total_h << "\" fill=\"none\" stroke=\"#38bdf8\" stroke-width=\"1.5\"/>\n";

    // Embed composite BMP
    ofs << "<image x=\"" << margin << "\" y=\"" << margin << "\" width=\"" << total_w << "\" height=\"" << total_h
        << "\" xlink:href=\"data:image/bmp;base64," << b64 << "\"/>\n";

    // Axis Labels
    ofs << "<text x=\"" << (margin + total_w / 2) << "\" y=\"" << (margin + total_h + 30) << "\" fill=\"#e2e8f0\" font-family=\"sans-serif\" font-size=\"13\" font-weight=\"bold\" text-anchor=\"middle\">Latent Dimension z1 (-2 to +2)</text>\n";
    ofs << "<text x=\"" << (margin - 25) << "\" y=\"" << (margin + total_h / 2) << "\" fill=\"#e2e8f0\" font-family=\"sans-serif\" font-size=\"13\" font-weight=\"bold\" text-anchor=\"middle\" transform=\"rotate(-90 " << (margin - 25) << " " << (margin + total_h / 2) << ")\">Latent Dimension z2 (+2 to -2)</text>\n";

    ofs << "</svg>\n";
    return true;
}

bool LatentVisualizer::export_synthetic_grid_svg(
    const std::string& svg_path,
    const std::vector<std::vector<double>>& samples,
    int cols,
    const std::string& title
) {
    if (samples.empty()) return false;
    if (cols <= 0) cols = 5;

    int num_samples = static_cast<int>(samples.size());
    int rows = (num_samples + cols - 1) / cols;

    size_t patch_dim = 32;
    size_t scale = 3; // display each 32x32 patch at 96x96 px
    size_t cell_w = patch_dim * scale;
    size_t cell_h = patch_dim * scale;
    size_t gap = 12;

    size_t start_x = 50;
    size_t start_y = 75;

    size_t svg_w = start_x * 2 + cols * cell_w + (cols - 1) * gap;
    size_t svg_h = start_y + rows * cell_h + (rows - 1) * gap + 40;

    std::ofstream ofs(svg_path);
    if (!ofs.is_open()) return false;

    ofs << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        << "<svg xmlns=\"http://www.w3.org/2000/svg\" xmlns:xlink=\"http://www.w3.org/1999/xlink\" width=\"" << svg_w << "\" height=\"" << svg_h << "\" viewBox=\"0 0 " << svg_w << " " << svg_h << "\">\n"
        << "<rect width=\"100%\" height=\"100%\" fill=\"#0f172a\"/>\n"
        << "<text x=\"" << (svg_w / 2) << "\" y=\"35\" fill=\"#f8fafc\" font-family=\"sans-serif\" font-size=\"18\" font-weight=\"bold\" text-anchor=\"middle\">" << title << "</text>\n"
        << "<text x=\"" << (svg_w / 2) << "\" y=\"55\" fill=\"#94a3b8\" font-family=\"sans-serif\" font-size=\"12\" text-anchor=\"middle\">Synthetically Generated from Gaussian Prior z ~ N(0, I) — 32x32 Grayscale Patches</text>\n";

    for (int s = 0; s < num_samples; ++s) {
        int r = s / cols;
        int c = s % cols;

        size_t px = start_x + c * (cell_w + gap);
        size_t py = start_y + r * (cell_h + gap);

        const auto& pixels = samples[s];

        std::vector<uint8_t> rgb(patch_dim * patch_dim * 3);
        for (size_t i = 0; i < pixels.size() && i < patch_dim * patch_dim; ++i) {
            double v = std::clamp(pixels[i], 0.0, 1.0);
            uint8_t g = static_cast<uint8_t>(v * 255.0);
            rgb[i * 3 + 0] = g;
            rgb[i * 3 + 1] = g;
            rgb[i * 3 + 2] = g;
        }

        std::vector<uint8_t> bmp_bytes = create_bmp_buffer(patch_dim, patch_dim, rgb);
        std::string b64 = base64_encode(bmp_bytes);

        // Frame
        ofs << "<rect x=\"" << px << "\" y=\"" << py << "\" width=\"" << cell_w << "\" height=\"" << cell_h
            << "\" fill=\"#1e293b\" stroke=\"#475569\" stroke-width=\"1.5\" rx=\"4\"/>\n";

        // Image
        ofs << "<image x=\"" << px << "\" y=\"" << py << "\" width=\"" << cell_w << "\" height=\"" << cell_h
            << "\" xlink:href=\"data:image/bmp;base64," << b64 << "\" style=\"image-rendering: pixelated;\"/>\n";

        // Label
        ofs << "<text x=\"" << (px + 6) << "\" y=\"" << (py + cell_h - 6) << "\" fill=\"#f8fafc\" font-family=\"monospace\" font-size=\"10\" font-weight=\"bold\">#" << (s + 1) << "</text>\n";
    }

    ofs << "</svg>\n";
    return true;
}

double LatentVisualizer::compute_silhouette_score(const std::vector<LatentPoint>& points) {
    if (points.size() < 2) return 0.0;

    // Group by class
    std::map<uint32_t, std::vector<size_t>> class_indices;
    for (size_t i = 0; i < points.size(); ++i) {
        class_indices[points[i].class_id].push_back(i);
    }

    if (class_indices.size() < 2) return 0.0;

    auto dist2d = [](const LatentPoint& p1, const LatentPoint& p2) {
        double d1 = p1.z1 - p2.z1;
        double d2 = p1.z2 - p2.z2;
        return std::sqrt(d1 * d1 + d2 * d2);
    };

    double total_silhouette = 0.0;
    size_t valid_points = 0;

    for (size_t i = 0; i < points.size(); ++i) {
        uint32_t cid = points[i].class_id;
        const auto& same_cluster = class_indices[cid];

        if (same_cluster.size() <= 1) {
            continue; // single point cluster, silhouette undefined/0
        }

        // a(i): mean intra-cluster distance
        double sum_intra = 0.0;
        for (size_t idx : same_cluster) {
            if (idx != i) {
                sum_intra += dist2d(points[i], points[idx]);
            }
        }
        double a_i = sum_intra / static_cast<double>(same_cluster.size() - 1);

        // b(i): min mean distance to any other cluster
        double min_inter = std::numeric_limits<double>::infinity();
        for (const auto& [other_cid, other_indices] : class_indices) {
            if (other_cid == cid || other_indices.empty()) continue;

            double sum_inter = 0.0;
            for (size_t idx : other_indices) {
                sum_inter += dist2d(points[i], points[idx]);
            }
            double mean_inter = sum_inter / static_cast<double>(other_indices.size());
            min_inter = std::min(min_inter, mean_inter);
        }

        double b_i = min_inter;
        double max_ab = std::max(a_i, b_i);
        if (max_ab > 1e-12) {
            double s_i = (b_i - a_i) / max_ab;
            total_silhouette += s_i;
            valid_points++;
        }
    }

    return (valid_points > 0) ? (total_silhouette / static_cast<double>(valid_points)) : 0.0;
}

} // namespace roadguard::generative
