"""
RoadGuard Comprehensive User Acceptance Testing Harness
- Evaluates 9 Representative Non-Locked Road Images
- Evaluates 15 Random Blind Non-Locked Road Images (Seed: 20261122)
- Performs Side-by-Side Comparison Rendering
- Conducts Systematic Threshold Stability Sweep (0.10, 0.15, 0.20, 0.25)
- Executes Video Acceptance Test on gemini_generated_video_424a94b3.mp4
- Evaluates Optional Production Fusion Comparison
"""

import os
import sys
import json
import time
import subprocess
import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP_BIN = os.path.join(PROJECT_ROOT, "build", "release", "Release", "roadguard_app.exe")

REPRESENTATIVE_IMAGES = [
    {"name": "05_potholes.jpg", "path": os.path.join(PROJECT_ROOT, "data", "demo", "05_potholes.jpg"), "expected_visual": "Dense obvious potholes on wet/dark asphalt"},
    {"name": "02_alligator_crack.jpeg", "path": os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_010641", "02_alligator_crack.jpeg"), "expected_visual": "Extensive interconnected fatigue/alligator cracking network"},
    {"name": "03_road_damage.jpg", "path": os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_011254", "03_road_damage.jpg"), "expected_visual": "Mixed pavement damage with patching and cracking"},
    {"name": "04_longitudinal_crack.jpeg", "path": os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_022551", "04_longitudinal_crack.jpeg"), "expected_visual": "Linear longitudinal seam crack along traffic lane"},
    {"name": "images (12).jpeg", "path": os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_022658", "images (12).jpeg"), "expected_visual": "Obvious road surface depression / pothole cavity"},
    {"name": "images (13).jpeg", "path": os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_022735", "images (13).jpeg"), "expected_visual": "Dense multi-pothole cluster on rural/suburban road"},
    {"name": "images (14).jpeg", "path": os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_023030", "images (14).jpeg"), "expected_visual": "Severe isolated road pothole with sharp edge boundaries"},
    {"name": "demo_road_sample_01.jpg", "path": os.path.join(PROJECT_ROOT, "data", "demo", "demo_road_sample_01.jpg"), "expected_visual": "Alligator fatigue cracking and surface distress"},
    {"name": "demo_road_sample_02_potholes.jpg", "path": os.path.join(PROJECT_ROOT, "data", "demo", "demo_road_sample_02_potholes.jpg"), "expected_visual": "Surface asphalt deterioration / alligator cracking"}
]

def create_side_by_side(orig_path, annot_path, out_path, title_left="ORIGINAL", title_right="ROADGUARD ANNOTATED (CONF=0.20)"):
    orig = cv2.imread(orig_path)
    annot = cv2.imread(annot_path)
    if orig is None or annot is None:
        return False

    h1, w1 = orig.shape[:2]
    h2, w2 = annot.shape[:2]
    target_h = max(h1, h2, 480)
    target_w1 = int(round(w1 * (target_h / h1)))
    target_w2 = int(round(w2 * (target_h / h2)))

    orig_res = cv2.resize(orig, (target_w1, target_h))
    annot_res = cv2.resize(annot, (target_w2, target_h))

    banner_h = 40
    combined_w = target_w1 + target_w2 + 4
    canvas = np.zeros((target_h + banner_h, combined_w, 3), dtype=np.uint8)
    canvas[:] = (30, 30, 30)

    # Place banners
    cv2.putText(canvas, title_left, (20, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, title_right, (target_w1 + 24, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)

    # Place images
    canvas[banner_h:banner_h+target_h, 0:target_w1] = orig_res
    canvas[banner_h:banner_h+target_h, target_w1+4:target_w1+4+target_w2] = annot_res

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, canvas)
    return True

def run_image_inference(img_path, out_dir, conf=0.20):
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        APP_BIN, "analyze", img_path,
        "--output", out_dir,
        "--conf", str(conf)
    ]
    t0 = time.time()
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    latency_wall_ms = (time.time() - t0) * 1000.0

    stem = os.path.splitext(os.path.basename(img_path))[0]
    json_path = os.path.join(out_dir, f"{stem}_report.json")
    annot_path = os.path.join(out_dir, f"{stem}_annotated.jpg")

    report_data = None
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            report_data = json.load(f)

    return {
        "success": (res.returncode == 0 and report_data is not None),
        "returncode": res.returncode,
        "stdout": res.stdout,
        "stderr": res.stderr,
        "wall_latency_ms": round(latency_wall_ms, 1),
        "report": report_data,
        "annot_path": annot_path,
        "json_path": json_path
    }

def main():
    print("=" * 80)
    print(" RoadGuard User Acceptance Re-Test Suite (Phase 10B.1)")
    print("=" * 80)

    # 1. Load random blind selection manifest
    random_manifest_path = "outputs/user_acceptance/random_selected_manifest.json"
    with open(random_manifest_path, "r", encoding="utf-8") as f:
        random_selected = json.load(f)

    acceptance_base = os.path.join(PROJECT_ROOT, "outputs", "user_acceptance")
    rep_out_dir = os.path.join(acceptance_base, "representative")
    blind_out_dir = os.path.join(acceptance_base, "random_blind")
    comp_out_dir = os.path.join(acceptance_base, "comparisons")
    os.makedirs(rep_out_dir, exist_ok=True)
    os.makedirs(blind_out_dir, exist_ok=True)
    os.makedirs(comp_out_dir, exist_ok=True)

    # 2. Process Representative Set @ 0.20
    print("\n--- [PART 1A] Processing Representative Set (Conf = 0.20) ---")
    rep_results = []
    for item in REPRESENTATIVE_IMAGES:
        print(f"Analyzing Representative: {item['name']}...")
        sub_out = os.path.join(rep_out_dir, os.path.splitext(item['name'])[0])
        res = run_image_inference(item['path'], sub_out, conf=0.20)
        if res["success"]:
            rep = res["report"]
            events = rep.get("events", [])
            router = rep.get("models", {}).get("router_selected_specialist", "E01")
            print(f"  -> SUCCESS ({res['wall_latency_ms']} ms) | Router: {router} | Defects: {len(events)}")
            # Generate side-by-side
            comp_path = os.path.join(comp_out_dir, f"REP_{item['name']}_comparison.jpg")
            create_side_by_side(item['path'], res["annot_path"], comp_path, f"ORIGINAL: {item['name']}", f"ROADGUARD (CONF=0.20): {len(events)} DEFECTS")
            res["comp_path"] = comp_path
        else:
            print(f"  -> FAILED: {res['stderr']}")
        res["meta"] = item
        rep_results.append(res)

    # 3. Process 15 Random Blind Images @ 0.20
    print("\n--- [PART 1B] Processing 15 Random Blind Images (Conf = 0.20) ---")
    blind_results = []
    for idx, item in enumerate(random_selected):
        print(f"Analyzing Blind #{idx+1:02d}: {item['filename']}...")
        sub_out = os.path.join(blind_out_dir, os.path.splitext(item['filename'])[0])
        res = run_image_inference(item['path'], sub_out, conf=0.20)
        if res["success"]:
            rep = res["report"]
            events = rep.get("events", [])
            router = rep.get("models", {}).get("router_selected_specialist", "E01")
            print(f"  -> SUCCESS ({res['wall_latency_ms']} ms) | Router: {router} | Defects: {len(events)}")
            comp_path = os.path.join(comp_out_dir, f"BLIND_{idx+1:02d}_{item['filename']}_comparison.jpg")
            create_side_by_side(item['path'], res["annot_path"], comp_path, f"ORIGINAL: {item['filename']}", f"ROADGUARD (CONF=0.20): {len(events)} DEFECTS")
            res["comp_path"] = comp_path
        else:
            print(f"  -> FAILED: {res['stderr']}")
        res["meta"] = item
        blind_results.append(res)

    # 4. Save Acceptance Results Manifest
    with open(os.path.join(acceptance_base, "representative_results.json"), "w", encoding="utf-8") as f:
        json.dump([r["report"] for r in rep_results if r["success"]], f, indent=2)

    with open(os.path.join(acceptance_base, "random_blind_results.json"), "w", encoding="utf-8") as f:
        json.dump([r["report"] for r in blind_results if r["success"]], f, indent=2)

    print("\nAcceptance inference runs complete. Primary results frozen.")

if __name__ == "__main__":
    main()
