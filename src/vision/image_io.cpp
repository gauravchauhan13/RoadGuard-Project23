#include "roadguard/vision/image_io.hpp"
#include "roadguard/vision/font8x8.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <sstream>
#include <iomanip>

namespace roadguard::vision {

static void draw_char8x8(ImageBuffer& img, int x0, int y0, char c, uint8_t r, uint8_t g, uint8_t b, int scale = 1) {
    if (c < 32 || c > 126) c = '?';
    int char_idx = c - 32;
    for (int y = 0; y < 8; ++y) {
        uint8_t row = FONT8X8[char_idx][y];
        for (int x = 0; x < 8; ++x) {
            if ((row >> (7 - x)) & 1) {
                for (int sy = 0; sy < scale; ++sy) {
                    for (int sx = 0; sx < scale; ++sx) {
                        int px = x0 + x * scale + sx;
                        int py = y0 + y * scale + sy;
                        if (px >= 0 && px < img.width && py >= 0 && py < img.height) {
                            size_t idx = (py * img.width + px) * 3;
                            img.data[idx + 0] = r;
                            img.data[idx + 1] = g;
                            img.data[idx + 2] = b;
                        }
                    }
                }
            }
        }
    }
}

static void draw_text8x8(ImageBuffer& img, int x0, int y0, const std::string& text, uint8_t r, uint8_t g, uint8_t b, int scale = 1) {
    int cur_x = x0;
    for (char c : text) {
        draw_char8x8(img, cur_x, y0, c, r, g, b, scale);
        cur_x += 8 * scale;
    }
}

ImageBuffer ImageIO::load_rgb(const std::string& image_path) {
    int w = 0, h = 0, channels = 0;
    stbi_set_flip_vertically_on_load(0);
    unsigned char* data = stbi_load(image_path.c_str(), &w, &h, &channels, 3);
    if (!data) {
        throw std::runtime_error("ImageIO::load_rgb failed to open: " + image_path + " (" + stbi_failure_reason() + ")");
    }

    ImageBuffer buf;
    buf.width = w;
    buf.height = h;
    buf.channels = 3;
    buf.data.assign(data, data + (w * h * 3));
    stbi_image_free(data);
    return buf;
}

bool ImageIO::save_jpeg(const std::string& output_path, const ImageBuffer& img, int quality) {
    if (!img.is_valid()) {
        return false;
    }
    return stbi_write_jpg(output_path.c_str(), img.width, img.height, img.channels, img.data.data(), quality) != 0;
}

bool ImageIO::save_png(const std::string& output_path, const ImageBuffer& img) {
    if (!img.is_valid()) {
        return false;
    }
    return stbi_write_png(output_path.c_str(), img.width, img.height, img.channels, img.data.data(), img.width * img.channels) != 0;
}

std::vector<float> ImageIO::letterbox_normalize_nchw(
    const ImageBuffer& img,
    int target_w,
    int target_h,
    LetterboxTransform& out_transform
) {
    if (!img.is_valid() || target_w <= 0 || target_h <= 0) {
        throw std::invalid_argument("ImageIO::letterbox_normalize_nchw: Invalid input buffer or dimensions.");
    }

    out_transform.orig_width = img.width;
    out_transform.orig_height = img.height;
    out_transform.target_width = target_w;
    out_transform.target_height = target_h;

    double scale = std::min(
        static_cast<double>(target_w) / img.width,
        static_cast<double>(target_h) / img.height
    );
    out_transform.scale = scale;

    int new_w = static_cast<int>(std::round(img.width * scale));
    int new_h = static_cast<int>(std::round(img.height * scale));

    out_transform.pad_x = (target_w - new_w) / 2;
    out_transform.pad_y = (target_h - new_h) / 2;

    // Allocate NCHW float tensor: 1 x 3 x target_h x target_w
    // Default fill with standard YOLO gray 114/255 = 0.4470588f
    const float fill_val = 114.0f / 255.0f;
    std::vector<float> tensor(1 * 3 * target_h * target_w, fill_val);

    const int channel_stride = target_h * target_w;

    // Bilinear interpolation from source image into the resized subregion
    for (int y = 0; y < new_h; ++y) {
        double src_y = (y + 0.5) / scale - 0.5;
        int y0 = std::clamp(static_cast<int>(std::floor(src_y)), 0, img.height - 1);
        int y1 = std::clamp(y0 + 1, 0, img.height - 1);
        double dy = src_y - y0;

        int dst_y = y + out_transform.pad_y;

        for (int x = 0; x < new_w; ++x) {
            double src_x = (x + 0.5) / scale - 0.5;
            int x0 = std::clamp(static_cast<int>(std::floor(src_x)), 0, img.width - 1);
            int x1 = std::clamp(x0 + 1, 0, img.width - 1);
            double dx = src_x - x0;

            int dst_x = x + out_transform.pad_x;
            int dst_idx = dst_y * target_w + dst_x;

            for (int c = 0; c < 3; ++c) {
                float p00 = img.data[(y0 * img.width + x0) * 3 + c];
                float p01 = img.data[(y0 * img.width + x1) * 3 + c];
                float p10 = img.data[(y1 * img.width + x0) * 3 + c];
                float p11 = img.data[(y1 * img.width + x1) * 3 + c];

                float val = static_cast<float>(
                    (1.0 - dx) * (1.0 - dy) * p00 +
                    dx * (1.0 - dy) * p01 +
                    (1.0 - dx) * dy * p10 +
                    dx * dy * p11
                ) / 255.0f;

                tensor[c * channel_stride + dst_idx] = val;
            }
        }
    }

    return tensor;
}

core::BoundingBox ImageIO::unletterbox_box(
    const core::BoundingBox& box,
    const LetterboxTransform& transform
) {
    if (transform.scale <= 0.0) {
        return box;
    }

    double x_min = (box.x_min - transform.pad_x) / transform.scale;
    double y_min = (box.y_min - transform.pad_y) / transform.scale;
    double x_max = (box.x_max - transform.pad_x) / transform.scale;
    double y_max = (box.y_max - transform.pad_y) / transform.scale;

    x_min = std::clamp(x_min, 0.0, static_cast<double>(transform.orig_width));
    x_max = std::clamp(x_max, 0.0, static_cast<double>(transform.orig_width));
    y_min = std::clamp(y_min, 0.0, static_cast<double>(transform.orig_height));
    y_max = std::clamp(y_max, 0.0, static_cast<double>(transform.orig_height));

    return core::BoundingBox{ x_min, y_min, x_max, y_max };
}

ImageBuffer ImageIO::crop_roi(
    const ImageBuffer& img,
    const core::BoundingBox& bbox
) {
    int x0 = std::clamp(static_cast<int>(std::floor(bbox.x_min)), 0, img.width - 1);
    int y0 = std::clamp(static_cast<int>(std::floor(bbox.y_min)), 0, img.height - 1);
    int x1 = std::clamp(static_cast<int>(std::ceil(bbox.x_max)), x0 + 1, img.width);
    int y1 = std::clamp(static_cast<int>(std::ceil(bbox.y_max)), y0 + 1, img.height);

    int crop_w = x1 - x0;
    int crop_h = y1 - y0;

    ImageBuffer crop;
    crop.width = crop_w;
    crop.height = crop_h;
    crop.channels = 3;
    crop.data.resize(crop_w * crop_h * 3);

    for (int y = 0; y < crop_h; ++y) {
        int src_y = y0 + y;
        const uint8_t* src_ptr = &img.data[(src_y * img.width + x0) * 3];
        uint8_t* dst_ptr = &crop.data[(y * crop_w) * 3];
        std::memcpy(dst_ptr, src_ptr, crop_w * 3);
    }

    return crop;
}

std::vector<float> ImageIO::resize_normalize_nchw(
    const ImageBuffer& img,
    int target_w,
    int target_h,
    const std::vector<float>& mean,
    const std::vector<float>& std
) {
    if (!img.is_valid() || target_w <= 0 || target_h <= 0) {
        throw std::invalid_argument("ImageIO::resize_normalize_nchw: Invalid input buffer or dimensions.");
    }
    if (mean.size() < 3 || std.size() < 3) {
        throw std::invalid_argument("ImageIO::resize_normalize_nchw: mean and std must have at least 3 channels.");
    }

    std::vector<float> tensor(static_cast<size_t>(1 * 3 * target_h * target_w), 0.0f);
    const int channel_stride = target_h * target_w;

    double scale_x = static_cast<double>(img.width) / static_cast<double>(target_w);
    double scale_y = static_cast<double>(img.height) / static_cast<double>(target_h);

    for (int y = 0; y < target_h; ++y) {
        double src_y = (y + 0.5) * scale_y - 0.5;
        int y0 = std::clamp(static_cast<int>(std::floor(src_y)), 0, img.height - 1);
        int y1 = std::clamp(y0 + 1, 0, img.height - 1);
        double dy = src_y - y0;

        for (int x = 0; x < target_w; ++x) {
            double src_x = (x + 0.5) * scale_x - 0.5;
            int x0 = std::clamp(static_cast<int>(std::floor(src_x)), 0, img.width - 1);
            int x1 = std::clamp(x0 + 1, 0, img.width - 1);
            double dx = src_x - x0;

            int dst_idx = y * target_w + x;

            for (int c = 0; c < 3; ++c) {
                double p00 = img.data[(y0 * img.width + x0) * img.channels + c];
                double p01 = img.data[(y0 * img.width + x1) * img.channels + c];
                double p10 = img.data[(y1 * img.width + x0) * img.channels + c];
                double p11 = img.data[(y1 * img.width + x1) * img.channels + c];

                double interp = (1.0 - dx) * (1.0 - dy) * p00 +
                                dx * (1.0 - dy) * p01 +
                                (1.0 - dx) * dy * p10 +
                                dx * dy * p11;

                float norm = static_cast<float>(interp / 255.0);
                float val = (norm - mean[c]) / std[c];
                tensor[c * channel_stride + dst_idx] = val;
            }
        }
    }

    return tensor;
}

static void draw_rect(ImageBuffer& img, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b, int thickness) {
    x0 = std::clamp(x0, 0, img.width - 1);
    x1 = std::clamp(x1, 0, img.width - 1);
    y0 = std::clamp(y0, 0, img.height - 1);
    y1 = std::clamp(y1, 0, img.height - 1);

    for (int t = 0; t < thickness; ++t) {
        int left = x0 + t, right = x1 - t;
        int top = y0 + t, bottom = y1 - t;
        if (left > right || top > bottom) break;

        for (int x = left; x <= right; ++x) {
            // top line
            img.data[(top * img.width + x) * 3 + 0] = r;
            img.data[(top * img.width + x) * 3 + 1] = g;
            img.data[(top * img.width + x) * 3 + 2] = b;
            // bottom line
            img.data[(bottom * img.width + x) * 3 + 0] = r;
            img.data[(bottom * img.width + x) * 3 + 1] = g;
            img.data[(bottom * img.width + x) * 3 + 2] = b;
        }

        for (int y = top; y <= bottom; ++y) {
            // left line
            img.data[(y * img.width + left) * 3 + 0] = r;
            img.data[(y * img.width + left) * 3 + 1] = g;
            img.data[(y * img.width + left) * 3 + 2] = b;
            // right line
            img.data[(y * img.width + right) * 3 + 0] = r;
            img.data[(y * img.width + right) * 3 + 1] = g;
            img.data[(y * img.width + right) * 3 + 2] = b;
        }
    }
}

static void fill_rect(ImageBuffer& img, int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b, float alpha = 1.0f) {
    x0 = std::clamp(x0, 0, img.width - 1);
    x1 = std::clamp(x1, 0, img.width - 1);
    y0 = std::clamp(y0, 0, img.height - 1);
    y1 = std::clamp(y1, 0, img.height - 1);

    for (int y = y0; y <= y1; ++y) {
        for (int x = x0; x <= x1; ++x) {
            size_t idx = (y * img.width + x) * 3;
            if (alpha >= 1.0f) {
                img.data[idx + 0] = r;
                img.data[idx + 1] = g;
                img.data[idx + 2] = b;
            } else {
                img.data[idx + 0] = static_cast<uint8_t>((1.0f - alpha) * img.data[idx + 0] + alpha * r);
                img.data[idx + 1] = static_cast<uint8_t>((1.0f - alpha) * img.data[idx + 1] + alpha * g);
                img.data[idx + 2] = static_cast<uint8_t>((1.0f - alpha) * img.data[idx + 2] + alpha * b);
            }
        }
    }
}

void ImageIO::draw_annotation(
    ImageBuffer& img,
    const core::DamageEvent& event,
    size_t event_index,
    bool draw_details
) {
    // Map color by Maintenance Priority / Severity
    // CRITICAL: Red, HIGH: Coral-Orange, MEDIUM: Amber, LOW: Royal Blue
    uint8_t r = 37, g = 99, b = 235; // Default LOW: Royal Blue
    switch (event.maintenance_priority.category) {
        case core::MaintenancePriorityCategory::CRITICAL:
            r = 220; g = 38; b = 38; break; // Red
        case core::MaintenancePriorityCategory::HIGH:
            r = 234; g = 88; b = 12; break; // Coral / Orange
        case core::MaintenancePriorityCategory::MEDIUM:
            r = 217; g = 119; b = 6; break; // Amber
        case core::MaintenancePriorityCategory::LOW:
            r = 37; g = 99; b = 235; break; // Royal Blue
    }

    int x0 = static_cast<int>(std::round(event.bbox.x_min));
    int y0 = static_cast<int>(std::round(event.bbox.y_min));
    int x1 = static_cast<int>(std::round(event.bbox.x_max));
    int y1 = static_cast<int>(std::round(event.bbox.y_max));

    // Clamp coordinates
    x0 = std::clamp(x0, 0, img.width - 1);
    x1 = std::clamp(x1, 0, img.width - 1);
    y0 = std::clamp(y0, 0, img.height - 1);
    y1 = std::clamp(y1, 0, img.height - 1);

    // Draw main bounding box with 3px thickness
    draw_rect(img, x0, y0, x1, y1, r, g, b, 3);

    if (draw_details) {
        // Construct informative label
        // Format: "#{idx} {Class_Code} {Class_Name} | {Conf}% | Sev {score} | {Priority}"
        // e.g. "#1 D40 Pothole | 79% | Sev 69.9 | HIGH"
        size_t idx = (event_index > 0) ? event_index : 1;
        std::string cls_code = event.final_class_code.empty() ? event.detected_class_code : event.final_class_code;
        std::string cls_name = event.final_class_name.empty() ? core::damage_class_name(event.detected_class) : event.final_class_name;
        double conf = (event.final_confidence > 0.0) ? event.final_confidence : event.detection_confidence;
        int conf_pct = static_cast<int>(std::round(conf * 100.0));
        
        std::ostringstream oss;
        std::string v_prefix = (event.verification_state == core::CandidateVerificationState::VERIFIED_BORDERLINE)
            ? "[V] " : "";
        oss << "#" << idx << " " << v_prefix << cls_code << " " << cls_name 
            << " | " << conf_pct << "%"
            << " | Sev " << std::fixed << std::setprecision(1) << event.severity.score
            << " | " << event.maintenance_priority.category_string;
        std::string label = oss.str();

        // Calculate label tag dimensions
        int char_w = 8;
        int char_h = 8;
        int tag_padding = 4;
        int tag_w = static_cast<int>(label.size()) * char_w + tag_padding * 2;
        int tag_h = char_h + tag_padding * 2;

        // Collision & dense scene handling
        int avail_w = img.width - x0;
        if (tag_w > avail_w && avail_w > 100) {
            // Use compact format
            std::ostringstream compact_oss;
            compact_oss << "#" << idx << " " << cls_code << " | " << event.maintenance_priority.category_string;
            label = compact_oss.str();
            tag_w = static_cast<int>(label.size()) * char_w + tag_padding * 2;
        }

        // Clamp label horizontally
        int tag_x0 = std::clamp(x0, 0, std::max(0, img.width - tag_w));
        int tag_x1 = std::min(img.width - 1, tag_x0 + tag_w);

        // Position label above box if space permits; otherwise inside top edge
        int tag_y0 = (y0 >= tag_h + 3) ? (y0 - tag_h - 2) : (y0 + 3);
        int tag_y1 = tag_y0 + tag_h;

        // Draw solid priority background tag
        fill_rect(img, tag_x0, tag_y0, tag_x1, tag_y1, r, g, b, 0.95f);
        // Draw 1px dark border around tag for contrast
        draw_rect(img, tag_x0, tag_y0, tag_x1, tag_y1, 20, 20, 20, 1);

        // Draw crisp white text
        draw_text8x8(img, tag_x0 + tag_padding, tag_y0 + tag_padding, label, 255, 255, 255, 1);
    }
}

ImageBuffer ImageIO::render_inspection_frame(
    const ImageBuffer& original,
    const std::vector<core::DamageEvent>& events,
    const std::string& title
) {
    (void)title;
    ImageBuffer annotated;
    annotated.width = original.width;
    annotated.height = original.height;
    annotated.channels = original.channels;
    annotated.data = original.data; // deep copy

    // 1. Draw top banner
    int banner_h = std::min(45, original.height / 10);
    fill_rect(annotated, 0, 0, original.width - 1, banner_h, 24, 28, 36, 0.85f);
    // Lime green accent border
    fill_rect(annotated, 0, banner_h - 3, original.width - 1, banner_h, 163, 230, 53, 1.0f);

    // Banner summary text
    std::ostringstream title_oss;
    title_oss << "ROADGUARD MUNICIPAL INSPECTION | DEFECTS: " << events.size();
    draw_text8x8(annotated, 15, (banner_h - 10) / 2, title_oss.str(), 255, 255, 255, 1);

    // 2. Draw annotations for each event with 1-based index
    for (size_t i = 0; i < events.size(); ++i) {
        draw_annotation(annotated, events[i], i + 1, true);
    }

    return annotated;
}

} // namespace roadguard::vision
