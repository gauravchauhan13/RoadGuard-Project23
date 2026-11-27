"""
Part 2 & Part 3 of User Acceptance Testing:
- Threshold Stability Sweep across 0.10, 0.15, 0.20, 0.25 on the fixed set
- Video Acceptance Testing with gemini_generated_video_424a94b3.mp4 @ 2.0 FPS
- Optional Production Fusion Comparison
"""

import os
import sys
import json
import time
import subprocess
import cv2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

APP_BIN = os.path.join(PROJECT_ROOT, "build", "release", "Release", "roadguard_app.exe")

from scripts.video_processor import process_video_inspection, get_progress

def run_threshold_sweep():
    print("=" * 80)
    print(" [SWEEP] Running Threshold Stability Sweep (0.10, 0.15, 0.20, 0.25)")
    print("=" * 80)

    # We evaluate on key representative images including the confirmed threshold-sensitive case
    test_images = [
        {"name": "05_potholes.jpg", "path": os.path.join(PROJECT_ROOT, "data", "demo", "05_potholes.jpg")},
        {"name": "02_alligator_crack.jpeg", "path": os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_010641", "02_alligator_crack.jpeg")},
        {"name": "03_road_damage.jpg", "path": os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_011254", "03_road_damage.jpg")},
        {"name": "04_longitudinal_crack.jpeg", "path": os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_022551", "04_longitudinal_crack.jpeg")},
        {"name": "images (12).jpeg", "path": os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_022658", "images (12).jpeg")},
        {"name": "images (13).jpeg", "path": os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_022735", "images (13).jpeg")},
        {"name": "images (14).jpeg", "path": os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_023030", "images (14).jpeg")},
        {"name": "demo_road_sample_01.jpg", "path": os.path.join(PROJECT_ROOT, "data", "demo", "demo_road_sample_01.jpg")},
        {"name": "demo_road_sample_02_potholes.jpg", "path": os.path.join(PROJECT_ROOT, "data", "demo", "demo_road_sample_02_potholes.jpg")}
    ]

    thresholds = [0.10, 0.15, 0.20, 0.25]
    sweep_results = {}

    sweep_dir = os.path.join(PROJECT_ROOT, "outputs", "user_acceptance", "threshold_sweep")
    os.makedirs(sweep_dir, exist_ok=True)

    for item in test_images:
        name = item["name"]
        sweep_results[name] = {}
        print(f"\nSweeping: {name}...")

        for th in thresholds:
            th_str = f"{th:.2f}"
            out_sub = os.path.join(sweep_dir, f"{os.path.splitext(name)[0]}_th_{th_str}")
            os.makedirs(out_sub, exist_ok=True)

            cmd = [APP_BIN, "analyze", item["path"], "--output", out_sub, "--conf", str(th)]
            t0 = time.time()
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            latency = (time.time() - t0) * 1000.0

            stem = os.path.splitext(name)[0]
            json_p = os.path.join(out_sub, f"{stem}_report.json")
            if os.path.exists(json_p):
                with open(json_p, "r", encoding="utf-8") as jf:
                    rep = json.load(jf)
                events = rep.get("events", [])
                classes = [e["damage_class"] for e in events]
                confs = [round(e.get("detection_confidence", e.get("confidence", 0.0)), 3) for e in events]
                sweep_results[name][th_str] = {
                    "total_defects": len(events),
                    "classes": classes,
                    "confs": confs,
                    "latency_ms": round(latency, 1),
                    "router": rep.get("models", {}).get("router_selected_specialist", "E01"),
                    "events": events
                }
                print(f"  @{th_str} -> {len(events)} defects: {classes} (latency {latency:.1f}ms)")
            else:
                sweep_results[name][th_str] = {"error": res.stderr}
                print(f"  @{th_str} -> FAILED")

    with open(os.path.join(PROJECT_ROOT, "outputs", "user_acceptance", "threshold_sweep_results.json"), "w", encoding="utf-8") as f:
        json.dump(sweep_results, f, indent=2)

    return sweep_results

def run_video_acceptance():
    print("\n" + "=" * 80)
    print(" [VIDEO] Running Video User Acceptance on gemini_generated_video_424a94b3.mp4")
    print("=" * 80)

    video_path = os.path.join(PROJECT_ROOT, "outputs", "dashboard_videos", "SES-DEMO-20261122_013532", "gemini_generated_video_424a94b3.mp4")
    assert os.path.exists(video_path), f"Video missing: {video_path}"

    out_video_dir = os.path.join(PROJECT_ROOT, "outputs", "user_acceptance", "video_acceptance")
    os.makedirs(out_video_dir, exist_ok=True)

    session_id = f"SES-ACCEPTANCE-VID-{int(time.time())}"

    # Snapshots collector for progress monitoring verification (0%, 25%, 50%, 75%, 100%)
    progress_snapshots = []
    def on_progress(sid, current, total):
        pct = (current / total * 100.0) if total > 0 else 0.0
        p_state = get_progress(sid)
        if p_state:
            # Capture snapshots near milestones
            milestones = [0, 25, 50, 75, 100]
            for m in milestones:
                if abs(pct - m) < 5.0 and not any(abs(s["percent"] - m) < 4.0 for s in progress_snapshots):
                    progress_snapshots.append(dict(p_state))
                    print(f"  [Progress Snapshot {m}%]: Frame {p_state['processed_analysis_frames']}/{p_state['total_analysis_frames']} | Phase: {p_state['phase']} | Speed: {p_state['fps']:.1f} FPS | ETA: {p_state['eta_s']:.1f}s | Events: {p_state['unique_events']}")

    res = process_video_inspection(
        video_path=video_path,
        gps_path=None, # Explicitly test NO-GPS privacy boundary
        output_dir=out_video_dir,
        analysis_fps=2.0,
        conf_threshold=0.20,
        session_id=session_id,
        progress_callback=on_progress,
        routing_mode="benchmark"
    )

    print(f"\nVideo processing completed successfully.")
    print(f"Session: {res['session']['session_id']}")
    print(f"Total Frames: {res['session']['total_frames']}, Sampled: {res['session']['sampled_frames']}")
    print(f"Total Raw Detections: {res['session']['total_raw_detections']}, Unique Events: {res['session']['unique_defects']}")
    print(f"Annotated Video: {res['annotated_video_url']} ({res['video_metadata']['size_bytes']} bytes, codec={res['video_metadata']['codec']})")

    # Temporal tracking metrics
    tracks = res["damage_events"]
    obs_counts = [t["observation_count"] for t in tracks]
    single_obs = sum(1 for c in obs_counts if c == 1)
    multi_obs = sum(1 for c in obs_counts if c > 1)
    max_obs = max(obs_counts) if obs_counts else 0
    mean_obs = (sum(obs_counts) / len(obs_counts)) if obs_counts else 0.0

    tracking_metrics = {
        "analyzed_frames": res['session']['sampled_frames'],
        "total_raw_detections": res['session']['total_raw_detections'],
        "unique_tracks": len(tracks),
        "one_observation_tracks": single_obs,
        "multi_observation_tracks": multi_obs,
        "max_observations_per_track": max_obs,
        "mean_observations_per_track": round(mean_obs, 2),
        "video_metadata": res["video_metadata"],
        "progress_snapshots": progress_snapshots
    }

    with open(os.path.join(out_video_dir, "video_acceptance_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(tracking_metrics, f, indent=2)

    return tracking_metrics

def run_fusion_comparison():
    print("\n" + "=" * 80)
    print(" [FUSION] Optional Production Fusion vs Frozen E08 Comparison")
    print("=" * 80)

    # Compare on 3 images: 05_potholes.jpg, 03_road_damage.jpg, images (13).jpeg
    targets = [
        {"name": "05_potholes.jpg", "path": os.path.join(PROJECT_ROOT, "data", "demo", "05_potholes.jpg")},
        {"name": "03_road_damage.jpg", "path": os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_011254", "03_road_damage.jpg")},
        {"name": "images (13).jpeg", "path": os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_022735", "images (13).jpeg")}
    ]

    from scripts.video_processor import RoadGuardModelManager, run_yolo_detector, class_aware_nms, consolidate_duplicates_py

    models = RoadGuardModelManager.get_instance()
    fusion_results = {}

    for t in targets:
        name = t["name"]
        frame = cv2.imread(t["path"])
        h, w = frame.shape[:2]

        # 1. E01 & E07
        e01_dets, out01, _ = run_yolo_detector(models.e01_session, frame, conf_threshold=0.20, nms_iou=0.70)
        e07_dets, out07, _ = run_yolo_detector(models.e07_session, frame, conf_threshold=0.20, nms_iou=0.70)

        # E08 Router Decision
        max_d40_e01 = float(np.max(out01[7, :])) if out01 is not None else 0.0
        max_d40_e07 = float(np.max(out07[7, :])) if out07 is not None else 0.0
        delta_d40 = max_d40_e07 - max_d40_e01
        router_sel = "E07-R1" if delta_d40 > 0.050 else "E01"
        e08_active = e07_dets if delta_d40 > 0.050 else e01_dets
        e08_consolidated = consolidate_duplicates_py(e08_active, 0.80, 0.60)

        # Production Fusion
        combined = e01_dets + e07_dets
        if combined:
            c_boxes = [d["bbox"] for d in combined]
            c_scores = [d["confidence"] for d in combined]
            c_classes = [d["class_id"] for d in combined]
            keep = class_aware_nms(c_boxes, c_scores, c_classes, iou_thresh=0.70)
            fusion_raw = [combined[k] for k in keep]
        else:
            fusion_raw = []
        fusion_consolidated = consolidate_duplicates_py(fusion_raw, 0.80, 0.60)

        fusion_results[name] = {
            "delta_d40": round(delta_d40, 4),
            "e08_router": router_sel,
            "e08_defect_count": len(e08_consolidated),
            "e08_classes": [d["class_code"] for d in e08_consolidated],
            "fusion_defect_count": len(fusion_consolidated),
            "fusion_classes": [d["class_code"] for d in fusion_consolidated]
        }
        print(f"Image {name}: E08 -> {len(e08_consolidated)} defects ({router_sel}) vs Fusion -> {len(fusion_consolidated)} defects")

    with open(os.path.join(PROJECT_ROOT, "outputs", "user_acceptance", "fusion_comparison_results.json"), "w", encoding="utf-8") as f:
        json.dump(fusion_results, f, indent=2)

    return fusion_results

if __name__ == "__main__":
    import numpy as np
    run_threshold_sweep()
    run_video_acceptance()
    run_fusion_comparison()
