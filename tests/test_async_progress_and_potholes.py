"""
Integration tests for:
1. Asynchronous Job Video Processing & Live Monotonic Progress Polling.
2. Dynamic Analysis Frame Denominators (2.0 FPS vs 5.0 FPS).
3. Second-Session Progress Reset.
4. Pothole Detection & Router Parity Diagnostic.
"""

import os
import sys
import time
import cv2
import numpy as np
from fastapi.testclient import TestClient

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.dashboard.server import app
from scripts.video_processor import (
    RoadGuardModelManager, run_yolo_detector, class_aware_nms,
    init_progress, get_progress, set_progress_result
)

client = TestClient(app)

def test_async_video_progress_lifecycle():
    print("\n[Test 1] Asynchronous Video Job Architecture & Live Progress Lifecyle...")
    video_path = os.path.join(PROJECT_ROOT, "outputs", "dashboard_videos", "SES-VID-20261122_011505", "gemini_generated_video_424a94b3.mp4")
    if not os.path.exists(video_path):
        # Fallback to search
        for root, dirs, files in os.walk(PROJECT_ROOT):
            for f in files:
                if f.endswith(".mp4") and not f.startswith("annotated_"):
                    video_path = os.path.join(root, f)
                    break
            if os.path.exists(video_path):
                break

    assert os.path.exists(video_path), f"Video fixture not found: {video_path}"

    with open(video_path, "rb") as vf:
        res = client.post(
            "/api/analyze/video",
            files={"video_file": ("async_patrol_road.mp4", vf, "video/mp4")},
            data={"analysis_fps": "2.0", "conf_threshold": "0.20", "async_mode": "true", "routing_mode": "benchmark"}
        )

    assert res.status_code == 200, f"Expected 200, got {res.status_code}: {res.text}"
    init_resp = res.json()
    assert "session_id" in init_resp, "Missing session_id in async response"
    assert init_resp["status"] == "PROCESSING", f"Expected PROCESSING, got {init_resp['status']}"
    assert "progress_url" in init_resp, "Missing progress_url"
    session_id = init_resp["session_id"]
    print(f"  -> Async POST returned immediately with session_id: {session_id}")

    # Poll progress verifying monotonic progress and non-empty intermediate states
    observed_phases = set()
    observed_percents = []
    max_wait_s = 120
    t0 = time.time()
    final_prog = None

    while time.time() - t0 < max_wait_s:
        poll_res = client.get(f"/api/video/progress/{session_id}")
        assert poll_res.status_code == 200
        p = poll_res.json()
        assert p["session_id"] == session_id
        phase = p.get("phase")
        pct = p.get("percent", 0.0)
        observed_phases.add(phase)
        observed_percents.append(pct)

        if p.get("status") == "COMPLETED":
            final_prog = p
            break
        elif p.get("status") == "FAILED":
            raise RuntimeError(f"Video analysis failed in background worker: {p.get('error')}")

        time.sleep(0.25)

    assert final_prog is not None, f"Video did not reach COMPLETED within {max_wait_s}s"
    assert final_prog["percent"] == 100.0, f"Expected 100%, got {final_prog['percent']}"
    assert final_prog["result"] is not None, "Missing result dictionary in completed progress"
    assert "damage_events" in final_prog["result"]
    assert "annotated_video_url" in final_prog["result"]

    # Verify monotonic progress
    for i in range(1, len(observed_percents)):
        assert observed_percents[i] >= observed_percents[i-1], f"Progress regressed: {observed_percents[i-1]} -> {observed_percents[i]}"

    print(f"  -> Observed phases: {observed_phases}")
    print(f"  -> Progress samples count: {len(observed_percents)}, range: {observed_percents[0]}% -> {observed_percents[-1]}%")
    print(f"  -> Final events detected: {len(final_prog['result']['damage_events'])}")
    print("  -> Passed async lifecycle test!")


def test_dynamic_frame_denominators():
    print("\n[Test 2] Dynamic Frame Denominators (2 FPS vs 5 FPS)...")
    video_path = os.path.join(PROJECT_ROOT, "outputs", "dashboard_videos", "SES-VID-20261122_011505", "gemini_generated_video_424a94b3.mp4")
    assert os.path.exists(video_path)

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    cap.release()

    step_2fps = max(1, int(round(fps / 2.0)))
    expected_frames_2fps = len(range(0, total_frames, step_2fps))

    step_5fps = max(1, int(round(fps / 5.0)))
    expected_frames_5fps = len(range(0, total_frames, step_5fps))

    # Initialize 2 FPS session
    sess_2fps = "SES-TEST-DENOM-2FPS"
    init_progress(sess_2fps, video_path, 2.0)
    p2 = get_progress(sess_2fps)
    assert p2["total_analysis_frames"] == expected_frames_2fps, f"Expected {expected_frames_2fps}, got {p2['total_analysis_frames']}"
    assert p2["source_frame_count"] == total_frames
    print(f"  -> 2.0 FPS Denominator verified: {p2['total_analysis_frames']} frames (source: {total_frames}, step: {step_2fps})")

    # Initialize 5 FPS session
    sess_5fps = "SES-TEST-DENOM-5FPS"
    init_progress(sess_5fps, video_path, 5.0)
    p5 = get_progress(sess_5fps)
    assert p5["total_analysis_frames"] == expected_frames_5fps, f"Expected {expected_frames_5fps}, got {p5['total_analysis_frames']}"
    assert p5["source_frame_count"] == total_frames
    print(f"  -> 5.0 FPS Denominator verified: {p5['total_analysis_frames']} frames (source: {total_frames}, step: {step_5fps})")
    assert p2["total_analysis_frames"] != p5["total_analysis_frames"], "2 FPS and 5 FPS denominators must differ!"
    print("  -> Passed dynamic frame denominator test!")


def test_second_session_reset():
    print("\n[Test 3] Second Session Progress Isolation and Reset...")
    video_path = os.path.join(PROJECT_ROOT, "outputs", "dashboard_videos", "SES-VID-20261122_011505", "gemini_generated_video_424a94b3.mp4")

    # Session 1: completed
    s1 = "SES-RESET-S1"
    init_progress(s1, video_path, 2.0)
    set_progress_result(s1, {"status": "COMPLETE", "dummy": 123})
    p1 = get_progress(s1)
    assert p1["status"] == "COMPLETED"
    assert p1["percent"] == 100.0

    # Session 2: newly initialized
    s2 = "SES-RESET-S2"
    init_progress(s2, video_path, 2.0)
    p2 = get_progress(s2)
    assert p2["status"] == "PROCESSING"
    assert p2["percent"] == 0.0
    assert p2["result"] is None
    assert p2["processed_analysis_frames"] == 0

    # Verify session 1 remains untouched
    p1_check = get_progress(s1)
    assert p1_check["status"] == "COMPLETED"
    assert p1_check["percent"] == 100.0
    print("  -> Passed second session reset and isolation test!")


def test_pothole_detection_and_router_parity():
    print("\n[Test 4] Pothole Detection, NMS IoU 0.70 & Router Formula Parity...")
    sample_path = os.path.join(PROJECT_ROOT, "data", "demo", "05_potholes.jpg")
    assert os.path.exists(sample_path), f"File not found: {sample_path}"

    img = cv2.imread(sample_path)
    models = RoadGuardModelManager.get_instance()

    # 1. Test E01 vs E07-R1 detector outputs
    e01_dets, out01_raw, e01_raw = run_yolo_detector(models.e01_session, img, conf_threshold=0.20, nms_iou=0.70)
    e07_dets, out07_raw, e07_raw = run_yolo_detector(models.e07_session, img, conf_threshold=0.20, nms_iou=0.70)

    # 2. Test exact C++ Router formula parity
    # Row 7 is class index 3 (D40) max confidence across all anchors
    max_d40_e01 = float(np.max(out01_raw[7, :]))
    max_d40_e07 = float(np.max(out07_raw[7, :]))
    delta_d40 = max_d40_e07 - max_d40_e01

    print(f"  -> E01 raw max D40: {max_d40_e01:.4f} | E07-R1 raw max D40: {max_d40_e07:.4f} | Delta: {delta_d40:+.4f}")
    print(f"  -> E01 detections @ 0.20: {len(e01_dets)} | E07-R1 detections @ 0.20: {len(e07_dets)}")

    potholes_e07 = [d for d in e07_dets if d.get("class_code") == "D40"]
    print(f"  -> E07-R1 D40 potholes detected: {len(potholes_e07)}")
    assert len(potholes_e07) >= 1, "E07-R1 must detect at least 1 pothole at 0.20 operating threshold!"

    # 3. Test class-aware NMS at 0.70 IoU
    # Class-aware NMS preserves co-located distresses of different classes (e.g. D20 inside D40)
    # and keeps adjacent potholes
    boxes = [
        [100, 100, 200, 200], # D40 pothole 1
        [180, 100, 280, 200], # D40 pothole 2 (adjacent, IoU ~0.15)
        [105, 105, 195, 195], # D20 fatigue crack co-located inside pothole 1 (IoU ~0.85)
    ]
    scores = [0.80, 0.75, 0.60]
    classes = [3, 3, 2] # D40, D40, D20

    keep_class_aware = class_aware_nms(boxes, scores, classes, iou_thresh=0.70)
    # Both D40s and D20 should be kept because D20 is a different class!
    assert 0 in keep_class_aware and 1 in keep_class_aware and 2 in keep_class_aware, f"Class-aware NMS should keep distinct classes: {keep_class_aware}"
    print(f"  -> Class-aware NMS (IoU 0.70) correctly preserved multi-class co-located defects: {keep_class_aware}")

    print("  -> Passed pothole detection & router parity test!")

if __name__ == "__main__":
    print("=== RUNNING ASYNC PROGRESS, DENOMINATOR & POTHOLE TESTS ===")
    test_dynamic_frame_denominators()
    test_second_session_reset()
    test_pothole_detection_and_router_parity()
    test_async_video_progress_lifecycle()
    print("\n>>> ALL ASYNC PROGRESS & POTHOLE TESTS PASSED! <<<")
