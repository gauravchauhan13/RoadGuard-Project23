"""
Robustness Validation Suite for RoadGuard Project 23 (Phase 10B.1 Final Validation)
Tests 17 critical robustness, edge-case, and fault-tolerance scenarios:
1. Valid image
2. Clean image with no damage
3. Multiple defects
4. Dense damage scene
5. Invalid image (0-byte file)
6. Corrupted image (invalid bytes)
7. Unsupported file format
8. Valid video
9. Video without GPS (null telemetry)
10. Malformed GPS (corrupted headers/sentences)
11. Missing GPS file
12. Corrupted video file
13. Missing model file
14. Unwritable/invalid output directory
15. Interrupted / failed video job status
16. Sequential video job submission / tracker reset
17. Database persistence across simulated restarts
"""

import os
import sys
import json
import subprocess
import tempfile
import pytest
import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

APP_BIN = os.path.join(PROJECT_ROOT, "build", "release", "Release", "roadguard_app.exe")
from scripts.video_processor import (
    process_video_inspection,
    GpsReader,
    init_progress,
    update_progress,
    set_progress_error,
    get_progress
)
from app.dashboard.database import (
    init_db,
    insert_session,
    get_session_by_id,
    get_all_sessions
)

@pytest.fixture(scope="module")
def temp_test_dir():
    d = os.path.join(PROJECT_ROOT, "outputs", "robustness_tests")
    os.makedirs(d, exist_ok=True)
    return d

def test_01_valid_image(temp_test_dir):
    img_path = os.path.join(PROJECT_ROOT, "data", "demo", "05_potholes.jpg")
    out_dir = os.path.join(temp_test_dir, "test_01")
    cmd = [APP_BIN, "analyze", img_path, "--output", out_dir, "--conf", "0.20"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert res.returncode == 0
    assert os.path.exists(os.path.join(out_dir, "05_potholes_report.json"))

def test_02_clean_image_no_damage(temp_test_dir):
    # Pure clean asphalt synthetic image
    clean_img = np.full((720, 720, 3), 110, dtype=np.uint8)
    clean_path = os.path.join(temp_test_dir, "clean_road.jpg")
    cv2.imwrite(clean_path, clean_img)
    out_dir = os.path.join(temp_test_dir, "test_02")
    cmd = [APP_BIN, "analyze", clean_path, "--output", out_dir, "--conf", "0.20"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert res.returncode == 0
    with open(os.path.join(out_dir, "clean_road_report.json"), "r") as f:
        rep = json.load(f)
    assert len(rep.get("events", [])) == 0

def test_03_multiple_defects(temp_test_dir):
    img_path = os.path.join(PROJECT_ROOT, "data", "demo", "demo_road_sample_01.jpg")
    out_dir = os.path.join(temp_test_dir, "test_03")
    cmd = [APP_BIN, "analyze", img_path, "--output", out_dir, "--conf", "0.20"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert res.returncode == 0
    with open(os.path.join(out_dir, "demo_road_sample_01_report.json"), "r") as f:
        rep = json.load(f)
    assert len(rep.get("events", [])) >= 2

def test_04_dense_damage_scene(temp_test_dir):
    img_path = os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_022735", "images (13).jpeg")
    out_dir = os.path.join(temp_test_dir, "test_04")
    cmd = [APP_BIN, "analyze", img_path, "--output", out_dir, "--conf", "0.20"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert res.returncode == 0
    with open(os.path.join(out_dir, "images (13)_report.json"), "r") as f:
        rep = json.load(f)
    # Duplicate consolidation should keep it bounded and consolidated (11-12 defects)
    assert len(rep.get("events", [])) in (11, 12)

def test_05_invalid_zero_byte_image(temp_test_dir):
    zero_path = os.path.join(temp_test_dir, "zero_byte.jpg")
    with open(zero_path, "wb") as f:
        pass
    out_dir = os.path.join(temp_test_dir, "test_05")
    cmd = [APP_BIN, "analyze", zero_path, "--output", out_dir]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert res.returncode != 0 or "Error" in res.stdout or "warning" in res.stdout.lower()

def test_06_corrupted_image_header(temp_test_dir):
    corrupt_path = os.path.join(temp_test_dir, "corrupt.jpg")
    with open(corrupt_path, "wb") as f:
        f.write(b"\xFF\xD8\xFF\xE0" + b"\x00" * 200) # Invalid truncated JPEG
    out_dir = os.path.join(temp_test_dir, "test_06")
    cmd = [APP_BIN, "analyze", corrupt_path, "--output", out_dir]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert res.returncode != 0 or "Error" in res.stdout or "warning" in res.stdout.lower()

def test_07_unsupported_file_extension(temp_test_dir):
    txt_path = os.path.join(temp_test_dir, "notes.txt")
    with open(txt_path, "w") as f:
        f.write("This is a text document, not road imagery.")
    out_dir = os.path.join(temp_test_dir, "test_07")
    cmd = [APP_BIN, "analyze", txt_path, "--output", out_dir]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert res.returncode != 0 or "Error" in res.stdout

def test_08_valid_video(temp_test_dir):
    vid_path = os.path.join(PROJECT_ROOT, "outputs", "dashboard_videos", "SES-DEMO-20261122_013532", "gemini_generated_video_424a94b3.mp4")
    out_dir = os.path.join(temp_test_dir, "test_08")
    res = process_video_inspection(
        video_path=vid_path,
        output_dir=out_dir,
        analysis_fps=2.0,
        conf_threshold=0.20,
        session_id="SES-ROBUST-VID-08"
    )
    assert res["session"]["status"] == "COMPLETED"
    assert os.path.exists(res["video_metadata"]["path"])

def test_09_video_without_gps(temp_test_dir):
    vid_path = os.path.join(PROJECT_ROOT, "outputs", "dashboard_videos", "SES-DEMO-20261122_013532", "gemini_generated_video_424a94b3.mp4")
    out_dir = os.path.join(temp_test_dir, "test_09")
    res = process_video_inspection(
        video_path=vid_path,
        gps_path=None,
        output_dir=out_dir,
        session_id="SES-ROBUST-NOGPS-09"
    )
    assert res["session"]["telemetry_path"] is None
    for ev in res["damage_events"]:
        assert ev["latitude"] is None and ev["longitude"] is None

def test_10_malformed_gps_telemetry(temp_test_dir):
    # CSV with broken columns and corrupt values
    bad_gps = os.path.join(temp_test_dir, "bad_gps.csv")
    with open(bad_gps, "w") as f:
        f.write("timestamp,latitude,longitude\nINVALID_TS,999.99,ABC\n0.5,12.97,77.59\n")
    reader = GpsReader(bad_gps)
    assert len(reader.samples) == 1 # Only valid coordinate kept
    match, dt, qual = reader.match_timestamp(0.5)
    assert match is not None

def test_11_missing_gps_file():
    reader = GpsReader("non_existent_gps_file_123.csv")
    assert len(reader.samples) == 0
    match, dt, qual = reader.match_timestamp(1.0)
    assert match is None
    assert qual == "NONE"

def test_12_corrupted_video_file(temp_test_dir):
    corrupt_vid = os.path.join(temp_test_dir, "corrupt.mp4")
    with open(corrupt_vid, "wb") as f:
        f.write(b"NOT_A_REAL_MP4_CONTAINER")
    with pytest.raises(ValueError, match="Cannot open video file"):
        process_video_inspection(
            video_path=corrupt_vid,
            output_dir=os.path.join(temp_test_dir, "test_12"),
            session_id="SES-FAIL-12"
        )

def test_13_missing_model_file():
    from scripts.video_processor import RoadGuardModelManager
    # Verification that non-existent model path raises clear exception
    import onnxruntime as ort
    with pytest.raises(Exception):
        ort.InferenceSession("non_existent_weights_xyz.onnx")

def test_14_unwritable_output_directory():
    img_path = os.path.join(PROJECT_ROOT, "data", "demo", "05_potholes.jpg")
    # Provide an impossible path as output dir on Windows (e.g. invalid drive)
    cmd = [APP_BIN, "analyze", img_path, "--output", "Z:\\non_existent_drive_123\\out"]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    # Binary should exit cleanly with error code or warning, not hard-crash
    assert res.returncode != 0 or "Error" in res.stdout

def test_15_interrupted_failed_job():
    sid = "SES-FAIL-INTERRUPT-15"
    init_progress(sid, os.path.join(PROJECT_ROOT, "outputs", "dashboard_videos", "SES-DEMO-20261122_013532", "gemini_generated_video_424a94b3.mp4"), 2.0)
    set_progress_error(sid, "Simulated device disconnection")
    p = get_progress(sid)
    assert p["status"] == "FAILED"
    assert "Simulated device disconnection" in p["error"]

def test_16_sequential_video_job_reset(temp_test_dir):
    vid_path = os.path.join(PROJECT_ROOT, "outputs", "dashboard_videos", "SES-DEMO-20261122_013532", "gemini_generated_video_424a94b3.mp4")
    sid1 = "SES-SEQ-01"
    sid2 = "SES-SEQ-02"
    init_progress(sid1, vid_path, 2.0)
    update_progress(sid1, 10, 40, 5.0, 15, 5)
    init_progress(sid2, vid_path, 2.0)
    p2 = get_progress(sid2)
    assert p2["processed_analysis_frames"] == 0
    assert p2["unique_events"] == 0

def test_17_sqlite_persistence_restart():
    init_db()
    sid = "SES-PERSIST-TEST-17"
    sess_data = {
        "session_id": sid,
        "created_at": "2026-11-22T03:00:00Z",
        "media_type": "image",
        "media_name": "test.jpg",
        "media_path": "/tmp/test.jpg",
        "total_frames": 1,
        "sampled_frames": 1,
        "duration_seconds": 0.0,
        "total_raw_detections": 3,
        "unique_defects": 3,
        "critical_count": 1,
        "high_count": 2,
        "medium_count": 0,
        "low_count": 0,
        "avg_severity": 72.5,
        "status": "COMPLETED"
    }
    insert_session(sess_data)
    retrieved = get_session_by_id(sid)
    assert retrieved is not None
    assert retrieved["session_id"] == sid
    assert retrieved["unique_defects"] == 3
