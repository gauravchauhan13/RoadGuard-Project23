#include "roadguard/vision/temporal_tracker.hpp"
#include <cassert>
#include <iostream>
#include <cmath>

using namespace roadguard;
using namespace roadguard::vision;
using namespace roadguard::core;

void test_iou_math() {
    std::cout << "[Test] IoU bounding box geometry..." << std::endl;
    // Exactly overlapping
    BoundingBox b1{10.0, 10.0, 50.0, 50.0};
    double iou_same = TemporalTracker::calculate_iou(b1, b1);
    (void)iou_same;
    assert(std::abs(iou_same - 1.0) < 1e-5);

    // Non-overlapping
    BoundingBox b2{100.0, 100.0, 150.0, 150.0};
    double iou_disjoint = TemporalTracker::calculate_iou(b1, b2);
    (void)iou_disjoint;
    assert(std::abs(iou_disjoint - 0.0) < 1e-5);

    // 50% overlap horizontally
    // b1: [0, 0] to [10, 10] -> area 100
    // b3: [5, 0] to [15, 10] -> area 100
    // intersection: [5, 0] to [10, 10] -> area 50
    // union: 100 + 100 - 50 = 150
    // IoU: 50/150 = 1/3 ~ 0.333333
    BoundingBox box_a{0.0, 0.0, 10.0, 10.0};
    BoundingBox box_b{5.0, 0.0, 15.0, 10.0};
    double iou_partial = TemporalTracker::calculate_iou(box_a, box_b);
    (void)iou_partial;
    assert(std::abs(iou_partial - (1.0 / 3.0)) < 1e-4);

    std::cout << "  -> Passed!" << std::endl;
}

void test_single_defect_tracking() {
    std::cout << "[Test] Single defect tracking and deduplication across 5 frames..." << std::endl;
    TrackerConfig config;
    config.min_iou_threshold = 0.20;
    TemporalTracker tracker(config);

    // Simulate vehicle driving past a pothole (D40)
    // The pothole shifts slightly downwards in the camera frame across 5 frames
    for (size_t f = 0; f < 5; ++f) {
        double t = static_cast<double>(f) * 0.2; // 5 FPS
        double y_offset = static_cast<double>(f) * 8.0;

        DamageEvent ev;
        ev.event_id = "temp_ev";
        ev.detected_class = DamageClass::D40;
        ev.detected_class_code = "D40";
        ev.detection_confidence = 0.80 + static_cast<double>(f) * 0.03; // Peak at frame 4
        ev.bbox = BoundingBox{200.0, 300.0 + y_offset, 280.0, 370.0 + y_offset};
        ev.image_width = 640.0;
        ev.image_height = 640.0;
        ev.severity.score = 65.0;
        ev.severity.category = SeverityCategory::HIGH;
        ev.maintenance_priority.category = MaintenancePriorityCategory::HIGH;
        ev.maintenance_priority.category_string = "HIGH";

        geospatial::GpsSample gps;
        gps.is_valid = true;
        gps.latitude = 37.7749 + static_cast<double>(f) * 0.00001;
        gps.longitude = -122.4194;

        tracker.update(f, t, {ev}, gps);
    }

    auto tracks = tracker.finalize();
    assert(tracks.size() == 1);
    const auto& track = tracks[0];

    assert(track.track_id == "RG-EVENT-000001");
    assert(track.class_code == "D40");
    assert(track.observation_count == 5);
    assert(track.first_frame_index == 0);
    assert(track.last_frame_index == 4);
    assert(std::abs(track.first_timestamp_seconds - 0.0) < 1e-4);
    assert(std::abs(track.last_timestamp_seconds - 0.8) < 1e-4);
    assert(track.max_confidence >= 0.90);
    assert(track.latitude.has_value());
    assert(track.observations.size() == 5);

    std::cout << "  -> Successfully deduplicated 5 detections into 1 TrackedDefect: " << track.track_id << std::endl;
}

void test_multiple_distinct_defects() {
    std::cout << "[Test] Multiple distinct defects tracked simultaneously..." << std::endl;
    TrackerConfig config;
    TemporalTracker tracker(config);

    // Frame 0: Pothole on left, Longitudinal crack on right
    DamageEvent ev_pothole;
    ev_pothole.detected_class = DamageClass::D40;
    ev_pothole.detected_class_code = "D40";
    ev_pothole.detection_confidence = 0.88;
    ev_pothole.bbox = BoundingBox{100.0, 200.0, 160.0, 260.0};
    ev_pothole.image_width = 640.0;
    ev_pothole.image_height = 640.0;

    DamageEvent ev_crack;
    ev_crack.detected_class = DamageClass::D00;
    ev_crack.detected_class_code = "D00";
    ev_crack.detection_confidence = 0.82;
    ev_crack.bbox = BoundingBox{450.0, 150.0, 520.0, 350.0};
    ev_crack.image_width = 640.0;
    ev_crack.image_height = 640.0;

    tracker.update(0, 0.0, {ev_pothole, ev_crack});

    // Frame 1: Both defects move slightly
    DamageEvent ev_pothole_f1 = ev_pothole;
    ev_pothole_f1.bbox = BoundingBox{102.0, 205.0, 162.0, 265.0};
    ev_pothole_f1.detection_confidence = 0.91;

    DamageEvent ev_crack_f1 = ev_crack;
    ev_crack_f1.bbox = BoundingBox{452.0, 155.0, 522.0, 355.0};
    ev_crack_f1.detection_confidence = 0.85;

    tracker.update(1, 0.2, {ev_pothole_f1, ev_crack_f1});

    auto tracks = tracker.finalize();
    assert(tracks.size() == 2);
    assert(tracks[0].track_id == "RG-EVENT-000001");
    assert(tracks[1].track_id == "RG-EVENT-000002");
    assert(tracks[0].observation_count == 2);
    assert(tracks[1].observation_count == 2);

    std::cout << "  -> Passed! Track 1=" << tracks[0].class_code << ", Track 2=" << tracks[1].class_code << std::endl;
}

void test_temporal_gap_spawns_new_track() {
    std::cout << "[Test] Time gap exceeds max tolerance spawning new track..." << std::endl;
    TrackerConfig config;
    config.max_time_gap_seconds = 1.0;
    TemporalTracker tracker(config);

    DamageEvent ev;
    ev.detected_class = DamageClass::D40;
    ev.detected_class_code = "D40";
    ev.detection_confidence = 0.85;
    ev.bbox = BoundingBox{100.0, 100.0, 200.0, 200.0};
    ev.image_width = 640.0;
    ev.image_height = 640.0;

    tracker.update(0, 0.0, {ev});
    // Jump 2.5 seconds (gap > 1.0s max tolerance)
    tracker.update(10, 2.5, {ev});

    auto tracks = tracker.finalize();
    assert(tracks.size() == 2); // Should have created 2 separate tracks due to time gap
    assert(tracks[0].observation_count == 1);
    assert(tracks[1].observation_count == 1);

    std::cout << "  -> Passed! Gap deactivation correctly separated tracks." << std::endl;
}

int main() {
    std::cout << "=== RUNNING TEMPORAL TRACKER & DEDUPLICATION UNIT TESTS ===" << std::endl;
    try {
        test_iou_math();
        test_single_defect_tracking();
        test_multiple_distinct_defects();
        test_temporal_gap_spawns_new_track();
        std::cout << "\n>>> ALL TEMPORAL TRACKER TESTS PASSED SUCCESSFULLY! <<<" << std::endl;
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAILED with exception: " << e.what() << std::endl;
        return 1;
    }
}
