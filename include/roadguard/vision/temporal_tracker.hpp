#pragma once

#include "roadguard/core/domain_types.hpp"
#include "roadguard/geospatial/gps_telemetry.hpp"
#include <vector>
#include <string>
#include <optional>

namespace roadguard::vision {

/**
 * @brief Configuration parameters for temporal tracking and deduplication.
 */
struct TrackerConfig {
    double min_iou_threshold{0.20};
    double max_centroid_distance_normalized{0.20};
    double max_time_gap_seconds{1.5};
    size_t max_missed_frames{3};
    bool require_same_class{true};
};

/**
 * @brief Multi-frame temporal defect tracker and deduplicator.
 *
 * Implements online defect tracking across video frames. Associates bounding boxes
 * using intersection-over-union (IoU), normalized centroid displacement, and class identity.
 * Deduplicates multiple observations of the same physical defect into a unified `TrackedDefect`
 * with a canonical identifier (e.g. RG-EVENT-000001), peak confidence, and synced GPS coordinates.
 */
class TemporalTracker {
public:
    explicit TemporalTracker(TrackerConfig config = {});

    /// Reset tracker state for a new video stream
    void reset();

    /// Process detections from a single sampled frame
    void update(
        size_t frame_index,
        double timestamp_seconds,
        const std::vector<core::DamageEvent>& frame_events,
        const std::optional<geospatial::GpsSample>& gps = std::nullopt
    );

    /// Finalize tracking, close active tracks, and return all unique tracked defects
    [[nodiscard]] std::vector<core::TrackedDefect> finalize();

    /// Get current all tracks (active + completed)
    [[nodiscard]] const std::vector<core::TrackedDefect>& get_all_tracks() const noexcept { return tracks_; }
    [[nodiscard]] size_t active_track_count() const noexcept;
    [[nodiscard]] size_t total_unique_tracks() const noexcept { return tracks_.size(); }

    /// Calculate Intersection-over-Union (IoU) between two bounding boxes
    static double calculate_iou(const core::BoundingBox& a, const core::BoundingBox& b) noexcept;

    /// Calculate Euclidean distance between two bounding box centroids normalized by image dimensions
    static double calculate_normalized_centroid_distance(
        const core::BoundingBox& a,
        const core::BoundingBox& b,
        double img_w,
        double img_h
    ) noexcept;

private:
    std::string generate_track_id(size_t index) const;

    TrackerConfig config_;
    size_t next_track_id_{1};
    std::vector<core::TrackedDefect> tracks_;
    std::vector<bool> track_active_;
    std::vector<size_t> track_last_seen_frame_;
    std::vector<double> track_last_seen_time_;
};

} // namespace roadguard::vision
