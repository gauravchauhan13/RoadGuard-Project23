#pragma once

#include "roadguard/core/domain_types.hpp"
#include <string>
#include <vector>
#include <cstdint>

namespace roadguard::vision {

/**
 * @brief Raw RGB image container with 8-bit unsigned channels.
 */
struct ImageBuffer {
    int width{0};
    int height{0};
    int channels{3}; // 3 = RGB, 1 = Grayscale
    std::vector<uint8_t> data; // Interleaved RGBRGB... or grayscale

    [[nodiscard]] bool is_valid() const noexcept {
        return width > 0 && height > 0 && channels > 0 && 
               data.size() == static_cast<size_t>(width * height * channels);
    }
};

/**
 * @brief Letterbox resize transformation parameters.
 */
struct LetterboxTransform {
    int orig_width{0};
    int orig_height{0};
    int target_width{0};
    int target_height{0};
    double scale{1.0};
    int pad_x{0};
    int pad_y{0};
};

/**
 * @brief Production Image I/O, preprocessing, and visual annotation utility.
 * 
 * Powered by public-domain stb_image and stb_image_write.
 */
class ImageIO {
public:
    /// Load an image from disk as 24-bit RGB
    static ImageBuffer load_rgb(const std::string& image_path);

    /// Save an RGB buffer to disk as JPEG (quality 1-100)
    static bool save_jpeg(const std::string& output_path, const ImageBuffer& img, int quality = 90);

    /// Save an RGB buffer to disk as PNG
    static bool save_png(const std::string& output_path, const ImageBuffer& img);

    /// Perform letterbox resize (preserving aspect ratio with padding) to target [target_w, target_h]
    /// Fills output float tensor in NCHW format scaled to [0.0, 1.0]
    static std::vector<float> letterbox_normalize_nchw(
        const ImageBuffer& img,
        int target_w,
        int target_h,
        LetterboxTransform& out_transform
    );

    /// Scale a bounding box from letterbox coordinates back to original image space
    static core::BoundingBox unletterbox_box(
        const core::BoundingBox& box,
        const LetterboxTransform& transform
    );

    /// Crop an ROI sub-image from an image buffer
    static ImageBuffer crop_roi(
        const ImageBuffer& img,
        const core::BoundingBox& bbox
    );

    /// Resize directly (without letterbox padding) and normalize with custom mean/std into NCHW format
    static std::vector<float> resize_normalize_nchw(
        const ImageBuffer& img,
        int target_w,
        int target_h,
        const std::vector<float>& mean,
        const std::vector<float>& std
    );

    /// Draw bounding box, damage badge, severity, and urgency labels directly onto image buffer
    static void draw_annotation(
        ImageBuffer& img,
        const core::DamageEvent& event,
        size_t event_index = 0,
        bool draw_details = true
    );

    /// Render full inspection frame with all damage events and summary overlay
    static ImageBuffer render_inspection_frame(
        const ImageBuffer& original,
        const std::vector<core::DamageEvent>& events,
        const std::string& title = "RoadGuard E08 Inspection"
    );
};

} // namespace roadguard::vision
