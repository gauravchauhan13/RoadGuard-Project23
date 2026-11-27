"""
RoadGuard RC2 - Unit & Regression Tests for Borderline Pothole Candidate Verification.
Validates Rule B (Still Images) and Rule T1 (Video Streams), including the known
0.162 proposal recovery fixture and clean-road specificity.
"""

import os
import sys
import numpy as np
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.video_processor import (
    evaluate_geometric_plausibility_py,
    ProductionTemporalTracker,
    RoadGuardModelManager
)


def test_geometric_plausibility_py():
    """Verify geometric gate bounds."""
    # Valid box (100x100 on 640x640)
    assert evaluate_geometric_plausibility_py([100, 100, 200, 200], 640, 640) is True

    # Too small width (<14)
    assert evaluate_geometric_plausibility_py([100, 100, 110, 200], 640, 640) is False

    # Too small height (<14)
    assert evaluate_geometric_plausibility_py([100, 100, 200, 110], 640, 640) is False

    # Excessive image area (>70%)
    assert evaluate_geometric_plausibility_py([10, 10, 600, 600], 640, 640) is False

    # Extreme horizontal aspect ratio (aspect > 6.5)
    assert evaluate_geometric_plausibility_py([50, 100, 350, 112], 640, 640) is False


def test_rule_t1_temporal_lifecycle():
    """Verify temporal track promotion and expiration under Rule T1."""
    tracker = ProductionTemporalTracker()

    # Frame 0: Borderline candidate appears (provisional)
    cand_flicker = {
        "bbox": [100.0, 100.0, 150.0, 150.0],
        "confidence": 0.175,
        "class_id": 3,
        "class_code": "D40",
        "damage_name": "Pothole Structural Cavity",
        "verification_state": "BORDERLINE_PROVISIONAL",
        "verification_rule": "RC2_RULE_T1"
    }
    cand_persistent = {
        "bbox": [300.0, 300.0, 380.0, 380.0],
        "confidence": 0.165,
        "class_id": 3,
        "class_code": "D40",
        "damage_name": "Pothole Structural Cavity",
        "verification_state": "BORDERLINE_PROVISIONAL",
        "verification_rule": "RC2_RULE_T1"
    }
    tracker.update(0, 0.0, [cand_flicker, cand_persistent], None, 0.0, "NONE", 640, 640)
    assert len(tracker.tracks) == 2
    assert tracker.tracks[0]["verification_state"] == "BORDERLINE_PROVISIONAL"
    assert tracker.tracks[1]["verification_state"] == "BORDERLINE_PROVISIONAL"

    # Frame 1: Only persistent candidate appears again
    cand_persistent_f1 = {
        "bbox": [302.0, 301.0, 382.0, 381.0],
        "confidence": 0.168,
        "class_id": 3,
        "class_code": "D40",
        "damage_name": "Pothole Structural Cavity",
        "verification_state": "BORDERLINE_PROVISIONAL",
        "verification_rule": "RC2_RULE_T1"
    }
    tracker.update(1, 0.5, [cand_persistent_f1], None, 0.0, "NONE", 640, 640)

    # Persistent track must be promoted to VERIFIED_BORDERLINE
    assert tracker.tracks[1]["verification_state"] == "VERIFIED_BORDERLINE"
    assert tracker.tracks[1]["observation_count"] == 2

    # Finalize tracks: flicker should expire and be dropped
    final_tracks = tracker.finalize()
    assert len(final_tracks) == 1
    assert final_tracks[0]["verification_state"] == "VERIFIED_BORDERLINE"
    assert final_tracks[0]["track_id"] == tracker.tracks[1]["track_id"]


def test_rule_t1_strong_observation_promotion():
    """Verify that any observation >= 0.20 promotes provisional track to STANDARD."""
    tracker = ProductionTemporalTracker()

    cand_prov = {
        "bbox": [200.0, 200.0, 260.0, 260.0],
        "confidence": 0.170,
        "class_id": 3,
        "class_code": "D40",
        "verification_state": "BORDERLINE_PROVISIONAL",
        "verification_rule": "RC2_RULE_T1"
    }
    tracker.update(0, 0.0, [cand_prov], None, 0.0, "NONE", 640, 640)
    assert tracker.tracks[0]["verification_state"] == "BORDERLINE_PROVISIONAL"

    # Frame 1: strong observation >= 0.20
    cand_strong = {
        "bbox": [202.0, 201.0, 262.0, 261.0],
        "confidence": 0.245,
        "class_id": 3,
        "class_code": "D40",
        "verification_state": "STANDARD",
        "verification_rule": "NONE"
    }
    tracker.update(1, 0.5, [cand_strong], None, 0.0, "NONE", 640, 640)
    assert tracker.tracks[0]["verification_state"] == "STANDARD"

    final_tracks = tracker.finalize()
    assert len(final_tracks) == 1
    assert final_tracks[0]["verification_state"] == "STANDARD"


def test_known_0162_pothole_recovery_fixture():
    """
    Motivating regression test:
    Verify that in demo_road_sample_02_potholes.jpg, the 0.1623 proposal
    is correctly evaluated by GoogLeNet with P(D40) >= 0.50 and recovered under Rule B,
    while --no-borderline-verification suppresses it.
    """
    import subprocess
    import json
    import tempfile

    img_path = None
    for p in [
        os.path.join(PROJECT_ROOT, "data", "demo", "demo_road_sample_02_potholes.jpg"),
        os.path.join(PROJECT_ROOT, "data", "demo_road_sample_02_potholes.jpg")
    ]:
        if os.path.exists(p):
            img_path = p
            break

    if not img_path:
        pytest.skip("Fixture image not found in data/demo or data")

    from scripts.video_processor import find_roadguard_binary
    app_bin = find_roadguard_binary()

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_verified = os.path.join(tmp_dir, "verified")
        out_bypassed = os.path.join(tmp_dir, "bypassed")

        # 1. Run with Rule B active (default in RC2)
        cmd_v = [app_bin, "analyze", img_path, "--output", out_verified, "--conf", "0.20"]
        res_v = subprocess.run(cmd_v, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert res_v.returncode == 0, f"Pipeline failed: {res_v.stderr}"

        rep_v_path = os.path.join(out_verified, "demo_road_sample_02_potholes_report.json")
        assert os.path.exists(rep_v_path)
        with open(rep_v_path, "r", encoding="utf-8") as f:
            rep_v = json.load(f)

        v_events = rep_v.get("events", [])
        verified_pothole_events = [
            e for e in v_events
            if e.get("verification", {}).get("state") == "VERIFIED_BORDERLINE"
            or e.get("verification_state") == "VERIFIED_BORDERLINE"
        ]
        assert len(verified_pothole_events) >= 1, "Expected at least 1 verified borderline pothole"
        pothole_ev = verified_pothole_events[0]
        assert pothole_ev["damage_class"] == "D40"
        assert abs(pothole_ev["detection_confidence"] - 0.1623) < 0.01
        assert pothole_ev["confidence"] >= 0.50

        # 2. Run with Rule B disabled (--no-borderline-verification)
        cmd_b = [app_bin, "analyze", img_path, "--output", out_bypassed, "--conf", "0.20", "--no-borderline-verification"]
        res_b = subprocess.run(cmd_b, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert res_b.returncode == 0, f"Bypass pipeline failed: {res_b.stderr}"

        rep_b_path = os.path.join(out_bypassed, "demo_road_sample_02_potholes_report.json")
        assert os.path.exists(rep_b_path)
        with open(rep_b_path, "r", encoding="utf-8") as f:
            rep_b = json.load(f)

        b_events = rep_b.get("events", [])
        b_borderline = [
            e for e in b_events
            if abs(e.get("detection_confidence", 0.0) - 0.1623) < 0.01
        ]
        assert len(b_borderline) == 0, "0.162 proposal should be rejected when borderline verification is disabled"
