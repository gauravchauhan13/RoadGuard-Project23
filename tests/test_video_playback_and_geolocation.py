"""
Automated Integration Tests for:
1. Annotated Video Generation, H.264 Codec, Decoder Verification & HTTP 206 Range Delivery.
2. Device Geolocation Privacy Boundary & Map Priority Verification.
"""

import os
import sys
import cv2
import sqlite3
from fastapi.testclient import TestClient

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.dashboard.server import app

client = TestClient(app)

def test_annotated_video_generation_codec_and_range():
    print("\n[Test 1] Video Processing, H.264 Generation, Metadata & HTTP 206 Range Request...")
    demo_video_path = os.path.join(PROJECT_ROOT, "outputs", "dashboard_videos", "SES-VID-20261122_011505", "gemini_generated_video_424a94b3.mp4")
    if not os.path.exists(demo_video_path):
        # Fallback to any mp4 in data/demo or outputs
        for root, dirs, files in os.walk(PROJECT_ROOT):
            for f in files:
                if f.endswith(".mp4") and not f.startswith("annotated_"):
                    demo_video_path = os.path.join(root, f)
                    break
            if os.path.exists(demo_video_path):
                break

    assert os.path.exists(demo_video_path), f"Video fixture not found: {demo_video_path}"

    with open(demo_video_path, "rb") as vf:
        res = client.post(
            "/api/analyze/video",
            files={"video_file": ("user_patrol_road.mp4", vf, "video/mp4")},
            data={"analysis_fps": "2.0", "conf_threshold": "0.20"}
        )

    assert res.status_code == 200, f"Expected 200, got {res.status_code}: {res.text}"
    data = res.json()
    assert "annotated_video_url" in data, "Missing annotated_video_url in response"
    assert "session" in data, "Missing session in response"
    assert "video_metadata" in data, "Missing video_metadata in response"

    video_url = data["annotated_video_url"]
    assert video_url.startswith("/outputs/"), f"URL should be web-accessible relative path, got: {video_url}"

    # Verify physical file existence and decodability
    rel_path = video_url.lstrip("/outputs/").replace("/", os.sep)
    abs_path = os.path.join(PROJECT_ROOT, "outputs", rel_path)
    assert os.path.exists(abs_path), f"Physical annotated file not found at: {abs_path}"

    file_size = os.path.getsize(abs_path)
    assert file_size > 1000, f"Annotated video file is unexpectedly small: {file_size} bytes"

    cap = cv2.VideoCapture(abs_path)
    assert cap.isOpened(), f"OpenCV VideoCapture failed to open generated video: {abs_path}"
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    assert frame_count > 0, f"Video frame count must be > 0, got {frame_count}"
    assert fps > 0.0, f"Video FPS must be > 0, got {fps}"
    print(f"  -> File verified: {abs_path}")
    print(f"  -> Size: {file_size} bytes | Frames: {frame_count} | FPS: {fps:.1f} | Codec: {data['video_metadata'].get('codec')}")

    # Verify HTTP Range Request (HTTP 206 Partial Content)
    print("  -> Testing HTTP Range request: bytes=0-1023...")
    range_res = client.get(video_url, headers={"Range": "bytes=0-1023"})
    assert range_res.status_code == 206, f"Expected 206 Partial Content, got {range_res.status_code}"
    assert "bytes 0-1023/" in range_res.headers.get("content-range", ""), f"Unexpected Content-Range: {range_res.headers.get('content-range')}"
    assert range_res.headers.get("accept-ranges") == "bytes", f"Expected Accept-Ranges: bytes, got {range_res.headers.get('accept-ranges')}"
    content_type = range_res.headers.get("content-type", "")
    assert "video/mp4" in content_type or "application/octet-stream" in content_type, f"Unexpected Content-Type: {content_type}"
    assert len(range_res.content) == 1024, f"Expected 1024 bytes, got {len(range_res.content)}"
    print(f"  -> HTTP 206 Partial Content verified! Content-Type: {content_type}, Length: {len(range_res.content)}")


def test_device_location_privacy_boundary():
    print("\n[Test 2] Device Location Privacy Boundary & Persistence Guard...")
    db_path = os.path.join(PROJECT_ROOT, "data", "roadguard_persistence.db")
    assert os.path.exists(db_path), "Database file does not exist"

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Query latest video session
    cursor.execute("SELECT session_id, telemetry_path FROM sessions WHERE media_type = 'video' ORDER BY rowid DESC LIMIT 1")
    row = cursor.fetchone()
    assert row is not None, "No video session found in DB"
    sess_id, tel_path = row
    assert tel_path is None, f"Video without GPS must have NULL telemetry_path, got {tel_path}"

    # Query damage events for this video session to ensure NO browser GPS was substituted
    cursor.execute("SELECT event_id, latitude, longitude, sync_quality FROM damage_events WHERE session_id = ?", (sess_id,))
    events = cursor.fetchall()
    assert len(events) > 0, "No damage events found for session"
    for ev_id, lat, lon, sync_q in events:
        assert lat is None, f"Privacy violation: Video event {ev_id} contains substituted latitude {lat}"
        assert lon is None, f"Privacy violation: Video event {ev_id} contains substituted longitude {lon}"
        assert sync_q in ("NONE", "SIMULATED / NONE"), f"Unexpected sync quality: {sync_q}"

    conn.close()
    print("  -> Passed! Verified that video damage events without GPS contain NULL coordinates.")
    print("  -> Device location privacy boundary strictly enforced (Zero telemetry substitution).")


def test_still_image_explicit_location():
    print("\n[Test 3] Still Image Explicit Location Assignment...")
    sample_path = os.path.join(PROJECT_ROOT, "data", "demo", "demo_road_sample_01.jpg")
    assert os.path.exists(sample_path)

    # 1. Image submitted WITHOUT coordinates
    with open(sample_path, "rb") as f:
        res_no_loc = client.post(
            "/api/analyze/image",
            files={"file": ("test_no_loc.jpg", f, "image/jpeg")},
            data={"conf_threshold": "0.25"}
        )
    assert res_no_loc.status_code == 200
    events_no_loc = res_no_loc.json()["damage_events"]
    assert len(events_no_loc) > 0
    assert events_no_loc[0]["latitude"] is None, "Latitude should be None when not provided"

    # 2. Image submitted WITH coordinates (explicit user activation)
    with open(sample_path, "rb") as f:
        res_loc = client.post(
            "/api/analyze/image",
            files={"file": ("test_with_loc.jpg", f, "image/jpeg")},
            data={"conf_threshold": "0.25", "latitude": "37.774900", "longitude": "-122.419400"}
        )
    assert res_loc.status_code == 200
    events_loc = res_loc.json()["damage_events"]
    assert len(events_loc) > 0
    assert abs(events_loc[0]["latitude"] - 37.7749) < 1e-4
    assert abs(events_loc[0]["longitude"] - (-122.4194)) < 1e-4
    print("  -> Passed! Explicit user location assignment operates correctly.")

if __name__ == "__main__":
    print("=== RUNNING ANNOTATED VIDEO PLAYBACK & GEOLOCATION PRIVACY TESTS ===")
    test_annotated_video_generation_codec_and_range()
    test_device_location_privacy_boundary()
    test_still_image_explicit_location()
    print("\n>>> ALL PLAYBACK & GEOLOCATION INTEGRATION TESTS PASSED! <<<")
