#include "roadguard/vision/temporal_tracker.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace roadguard::vision {

TemporalTracker::TemporalTracker(TrackerConfig config)
    : config_(config) {
}

void TemporalTracker::reset() {
    tracks_.clear();
    track_active_.clear();
    track_last_seen_frame_.clear();
    track_last_seen_time_.clear();
    next_track_id_ = 1;
}

size_t TemporalTracker::active_track_count() const noexcept {
    size_t count = 0;
    for (bool active : track_active_) {
        if (active) ++count;
    }
    return count;
}

std::string TemporalTracker::generate_track_id(size_t index) const {
    std::ostringstream oss;
    oss << "RG-EVENT-" << std::setfill('0') << std::setw(6) << index;
    return oss.str();
}

double TemporalTracker::calculate_iou(const core::BoundingBox& a, const core::BoundingBox& b) noexcept {
    const double inter_x1 = std::max(a.x_min, b.x_min);
    const double inter_y1 = std::max(a.y_min, b.y_min);
    const double inter_x2 = std::min(a.x_max, b.x_max);
    const double inter_y2 = std::min(a.y_max, b.y_max);

    const double inter_w = std::max(0.0, inter_x2 - inter_x1);
    const double inter_h = std::max(0.0, inter_y2 - inter_y1);
    const double inter_area = inter_w * inter_h;

    const double area_a = std::max(0.0, (a.x_max - a.x_min) * (a.y_max - a.y_min));
    const double area_b = std::max(0.0, (b.x_max - b.x_min) * (b.y_max - b.y_min));
    const double union_area = area_a + area_b - inter_area;

    if (union_area <= 1e-7) {
        return 0.0;
    }
    return inter_area / union_area;
}

double TemporalTracker::calculate_normalized_centroid_distance(
    const core::BoundingBox& a,
    const core::BoundingBox& b,
    double img_w,
    double img_h
) noexcept {
    const double w = (img_w > 0.0) ? img_w : 1.0;
    const double h = (img_h > 0.0) ? img_h : 1.0;

    const double ca_x = a.center_x() / w;
    const double ca_y = a.center_y() / h;
    const double cb_x = b.center_x() / w;
    const double cb_y = b.center_y() / h;

    const double dx = ca_x - cb_x;
    const double dy = ca_y - cb_y;
    return std::sqrt(dx * dx + dy * dy);
}

void TemporalTracker::update(
    size_t frame_index,
    double timestamp_seconds,
    const std::vector<core::DamageEvent>& frame_events,
    const std::optional<geospatial::GpsSample>& gps
) {
    // 1. Deactivate stale tracks that exceeded time gap or missed frames
    for (size_t i = 0; i < tracks_.size(); ++i) {
        if (!track_active_[i]) continue;

        const double dt = timestamp_seconds - track_last_seen_time_[i];
        const size_t df = frame_index - track_last_seen_frame_[i];

        if (dt > config_.max_time_gap_seconds || df > config_.max_missed_frames) {
            track_active_[i] = false;
        }
    }

    // Track matching: keep track of matched active tracks in this frame to prevent dual-assignment
    std::vector<bool> track_matched_in_frame(tracks_.size(), false);

    // 2. Associate each frame event with active tracks
    for (const auto& event : frame_events) {
        int best_match_idx = -1;
        double best_match_score = -1.0; // Higher score is better

        const double img_w = (event.image_width > 0.0) ? event.image_width : 640.0;
        const double img_h = (event.image_height > 0.0) ? event.image_height : 640.0;

        for (size_t i = 0; i < tracks_.size(); ++i) {
            if (!track_active_[i] || track_matched_in_frame[i]) continue;

            if (config_.require_same_class && tracks_[i].class_code != event.detected_class_code) {
                continue;
            }

            // Retrieve last observation bbox
            const auto& last_obs = tracks_[i].observations.back();
            const double iou = calculate_iou(event.bbox, last_obs.bbox);
            const double dist = calculate_normalized_centroid_distance(event.bbox, last_obs.bbox, img_w, img_h);

            // A valid association occurs if IoU is sufficient OR centroid displacement is small
            bool is_match = false;
            double score = 0.0;

            if (iou >= config_.min_iou_threshold) {
                is_match = true;
                score = 10.0 + iou; // IoU matches prioritized
            } else if (dist <= config_.max_centroid_distance_normalized) {
                is_match = true;
                score = 5.0 + (1.0 - dist); // Proximity match
            }

            if (is_match && score > best_match_score) {
                best_match_score = score;
                best_match_idx = static_cast<int>(i);
            }
        }

        // Build discrete track observation
        core::TrackObservation obs;
        obs.frame_index = frame_index;
        obs.timestamp_seconds = timestamp_seconds;
        obs.bbox = event.bbox;
        obs.confidence = event.detection_confidence;
        obs.event = event;
        if (gps.has_value() && gps->has_valid_coordinates()) {
            obs.latitude = gps->latitude;
            obs.longitude = gps->longitude;
        }

        if (best_match_idx >= 0) {
            // Existing track update
            const size_t idx = static_cast<size_t>(best_match_idx);
            track_matched_in_frame[idx] = true;
            track_last_seen_frame_[idx] = frame_index;
            track_last_seen_time_[idx] = timestamp_seconds;

            auto& track = tracks_[idx];
            track.last_frame_index = frame_index;
            track.last_timestamp_seconds = timestamp_seconds;
            track.observation_count += 1;

            // Recalculate mean confidence
            const double total_conf = track.mean_confidence * static_cast<double>(track.observation_count - 1) + event.detection_confidence;
            track.mean_confidence = total_conf / static_cast<double>(track.observation_count);

            // If this observation has higher confidence, update representative event
            if (event.detection_confidence > track.max_confidence) {
                track.max_confidence = event.detection_confidence;
                track.representative_event = event;
            }

            // Update peak severity score and category
            if (event.severity.score > track.peak_severity_score) {
                track.peak_severity_score = event.severity.score;
                track.severity_category = event.severity.category;
            }

            // Update highest priority category
            if (static_cast<int>(event.maintenance_priority.category) > static_cast<int>(track.priority_category)) {
                track.priority_category = event.maintenance_priority.category;
                track.priority_string = event.maintenance_priority.category_string;
            }

            // Update geotag if current observation has valid GPS and track doesn't, or this observation is the best
            if (gps.has_value() && gps->has_valid_coordinates()) {
                if (!track.latitude.has_value() || event.detection_confidence >= track.max_confidence) {
                    track.latitude = gps->latitude;
                    track.longitude = gps->longitude;
                }
            }

            track.observations.push_back(obs);
        } else {
            // Spawn a new track
            core::TrackedDefect new_track;
            new_track.track_id = generate_track_id(next_track_id_++);
            new_track.damage_class = event.detected_class;
            new_track.class_code = event.detected_class_code;
            new_track.first_frame_index = frame_index;
            new_track.last_frame_index = frame_index;
            new_track.first_timestamp_seconds = timestamp_seconds;
            new_track.last_timestamp_seconds = timestamp_seconds;
            new_track.observation_count = 1;
            new_track.max_confidence = event.detection_confidence;
            new_track.mean_confidence = event.detection_confidence;
            new_track.representative_event = event;
            new_track.peak_severity_score = event.severity.score;
            new_track.severity_category = event.severity.category;
            new_track.priority_category = event.maintenance_priority.category;
            new_track.priority_string = event.maintenance_priority.category_string;

            if (gps.has_value() && gps->has_valid_coordinates()) {
                new_track.latitude = gps->latitude;
                new_track.longitude = gps->longitude;
            }

            new_track.observations.push_back(obs);

            tracks_.push_back(std::move(new_track));
            track_active_.push_back(true);
            track_last_seen_frame_.push_back(frame_index);
            track_last_seen_time_.push_back(timestamp_seconds);
            track_matched_in_frame.push_back(true);
        }
    }
}

std::vector<core::TrackedDefect> TemporalTracker::finalize() {
    for (size_t i = 0; i < track_active_.size(); ++i) {
        track_active_[i] = false;
    }
    return tracks_;
}

} // namespace roadguard::vision
