"""
Automated Integration Test for RoadGuard Dashboard API.
Tests all endpoints using FastAPI TestClient:
 - GET /api/health
 - GET /api/statistics
 - GET /api/sessions
 - POST /api/analyze/image (end-to-end still image pipeline via C++ backend)
 - POST /api/events/{id}/status (work order transition)
 - GET /api/sessions/{session_id}
"""

import os
import sys
from fastapi.testclient import TestClient

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.dashboard.server import app

client = TestClient(app)

def test_api_health():
    print("[Test] GET /api/health...")
    res = client.get("/api/health")
    assert res.status_code == 200, f"Expected 200, got {res.status_code}: {res.text}"
    data = res.json()
    assert data["status"] == "HEALTHY"
    assert data["cpp_backend"]["status"] == "ACTIVE"
    print("  -> Passed!", data["models"])

def test_api_statistics():
    print("[Test] GET /api/statistics...")
    res = client.get("/api/statistics")
    assert res.status_code == 200
    data = res.json()
    assert "total_sessions" in data
    assert "total_unique_events" in data
    print("  -> Passed! Sessions:", data["total_sessions"], "Events:", data["total_unique_events"])

def test_api_sessions_and_events():
    print("[Test] GET /api/sessions & /api/events...")
    res_sess = client.get("/api/sessions")
    assert res_sess.status_code == 200
    sessions = res_sess.json()
    assert len(sessions) >= 1

    res_ev = client.get("/api/events")
    assert res_ev.status_code == 200
    events = res_ev.json()
    assert len(events) >= 1

    # Test work order status transition
    first_ev_id = events[0]["event_id"]
    print(f"[Test] POST /api/events/{first_ev_id}/status -> SCHEDULED...")
    res_post = client.post(f"/api/events/{first_ev_id}/status", data={"status": "SCHEDULED"})
    assert res_post.status_code == 200
    assert res_post.json()["new_status"] == "SCHEDULED"

    # Test session detail
    first_sess_id = sessions[0]["session_id"]
    res_detail = client.get(f"/api/sessions/{first_sess_id}")
    assert res_detail.status_code == 200
    assert "session" in res_detail.json()
    assert "damage_events" in res_detail.json()
    print("  -> Passed!")

def test_api_analyze_image():
    print("[Test] POST /api/analyze/image with demo_road_sample_01.jpg...")
    sample_path = os.path.join(PROJECT_ROOT, "data", "demo", "demo_road_sample_01.jpg")
    assert os.path.exists(sample_path), f"File not found: {sample_path}"

    with open(sample_path, "rb") as f:
        res = client.post(
            "/api/analyze/image",
            files={"file": ("demo_road_sample_01.jpg", f, "image/jpeg")},
            data={"conf_threshold": "0.25", "latitude": "37.774900", "longitude": "-122.419400"}
        )

    assert res.status_code == 200, f"Expected 200, got {res.status_code}: {res.text}"
    data = res.json()
    assert "session" in data
    assert "damage_events" in data
    sess = data["session"]
    events = data["damage_events"]
    assert len(events) >= 1, f"Expected at least 1 defect, found {len(events)}"
    print(f"  -> Passed! Session: {sess['session_id']}, Detected events: {len(events)}")
    for ev in events:
        print(f"     * [{ev['class_code']}] {ev['damage_class']} | Sev: {ev['peak_severity']} ({ev['severity_category']}) | Prio: {ev['priority_string']}")

def test_api_video_no_gps():
    print("[Test] POST /api/analyze/video WITHOUT GPS telemetry (verifies optional GPS handling & no 422)...")
    video_path = os.path.join(PROJECT_ROOT, "outputs", "dashboard_videos", "SES-VID-20261122_011505", "gemini_generated_video_424a94b3.mp4")
    if not os.path.exists(video_path):
        print("  -> Skipped (video fixture not present at exact path)")
        return

    with open(video_path, "rb") as f:
        res = client.post(
            "/api/analyze/video",
            files={"video_file": ("test_vid.mp4", f, "video/mp4")},
            data={"analysis_fps": "2.0", "conf_threshold": "0.20"}
        )
    assert res.status_code == 200, f"Expected 200, got {res.status_code}: {res.text}"
    data = res.json()
    assert "session" in data
    assert "damage_events" in data
    sess = data["session"]
    print(f"  -> Passed! Video analyzed without GPS: {sess['session_id']}, unique defects: {sess['unique_defects']}")

def test_api_demo_video():
    print("[Test] POST /api/analyze/demo-video...")
    res = client.post(
        "/api/analyze/demo-video",
        data={"analysis_fps": "2.0", "conf_threshold": "0.20"}
    )
    assert res.status_code == 200, f"Expected 200, got {res.status_code}: {res.text}"
    data = res.json()
    assert "session" in data
    sess = data["session"]
    print(f"  -> Passed! Demo session: {sess['session_id']}, defects: {sess['unique_defects']}")

if __name__ == "__main__":
    print("=== RUNNING FASTAPI DASHBOARD API BRIDGE TESTS ===")
    test_api_health()
    test_api_statistics()
    test_api_sessions_and_events()
    test_api_analyze_image()
    test_api_demo_video()
    test_api_video_no_gps()
    print("\n>>> ALL API BRIDGE INTEGRATION TESTS PASSED! <<<")
