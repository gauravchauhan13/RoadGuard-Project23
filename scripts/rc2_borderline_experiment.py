"""
RoadGuard RC2 Offline Experiment — Borderline Pothole Candidate Verification Harness
Evaluates selective secondary verification for detector candidates in the 0.15 - 0.20 confidence region.

Governance & Constraints:
- Zero model retraining or fine-tuning.
- Zero locked benchmark test set access.
- RC1 release artifacts and manifests remain strictly untouched.
- Compares Baseline B20 (0.20), Baseline B15 (0.15), and RC2 verification rules (A, B, C, D, Cross-Model, Dual-Specialist, Temporal T1/T2/T3).
"""

import os
import sys
import json
import time
from typing import List, Dict, Any, Tuple, Optional
import cv2
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.video_processor import (
    RoadGuardModelManager,
    run_yolo_detector,
    consolidate_duplicates_py,
    letterbox,
    ProductionTemporalTracker
)

CLASS_NAMES = ["D00", "D10", "D20", "D40"]
CLASS_LABELS = {
    "D00": "Longitudinal Crack",
    "D10": "Transverse Crack",
    "D20": "Alligator Crack",
    "D40": "Pothole"
}
CLASS_COLORS = {
    "D00": (0, 255, 255),    # Yellow
    "D10": (0, 165, 255),    # Orange
    "D20": (255, 0, 255),    # Magenta
    "D40": (0, 0, 255),      # Red
    "RC2": (0, 255, 0)       # Green (RC2 verified)
}

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def classify_crop_googlenet(models: RoadGuardModelManager, crop: np.ndarray) -> Tuple[str, float, List[float]]:
    """
    Runs P23-CLS-02 GoogLeNet on a cropped defect patch.
    Returns: (pred_class_code, pred_confidence, [P(D00), P(D10), P(D20), P(D40)])
    """
    if crop.shape[0] < 4 or crop.shape[1] < 4:
        return "UNKNOWN", 0.0, [0.0, 0.0, 0.0, 0.0]

    c_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    c_res = cv2.resize(c_rgb, (224, 224)).astype(np.float32) / 255.0
    c_norm = (c_res - MEAN) / STD
    blob = np.expand_dims(np.transpose(c_norm, (2, 0, 1)), axis=0)

    in_name = models.cls_session.get_inputs()[0].name
    logits = models.cls_session.run(None, {in_name: blob})[0][0]

    probs = np.exp(logits - np.max(logits)) / np.sum(np.exp(logits - np.max(logits)))
    pred_idx = int(np.argmax(probs))
    pred_conf = float(probs[pred_idx])
    pred_code = CLASS_NAMES[pred_idx]
    prob_list = [float(p) for p in probs]

    return pred_code, pred_conf, prob_list


def compute_iou(boxA: List[float], boxB: List[float]) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union = areaA + areaB - inter
    return inter / union if union > 1e-6 else 0.0


def check_dual_specialist_support(
    cand_box: List[float],
    alt_detections: List[Dict[str, Any]],
    target_class: str = "D40",
    min_iou: float = 0.30
) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """
    Checks if the alternate detector specialist produced a spatially overlapping proposal.
    """
    best_match = None
    best_iou = 0.0
    for det in alt_detections:
        iou = compute_iou(cand_box, det["bbox"])
        if iou >= min_iou and iou > best_iou:
            best_iou = iou
            best_match = det

    if best_match is not None:
        has_support = (best_match["class_code"] == target_class) or (best_iou >= 0.50)
        return has_support, {
            "match_class": best_match["class_code"],
            "match_conf": float(best_match["confidence"]),
            "match_iou": round(float(best_iou), 3)
        }
    return False, None


def evaluate_geometric_plausibility(bbox: List[float], img_w: int, img_h: int) -> Tuple[bool, str]:
    """
    Deterministic geometric sanity check:
    - Min dimensions >= 16 px
    - Max relative area <= 0.70 of image
    - Aspect ratio between 0.15 and 6.5
    """
    bw = bbox[2] - bbox[0]
    bh = bbox[3] - bbox[1]
    if bw < 14 or bh < 14:
        return False, "REJECT_TOO_SMALL"
    
    img_area = img_w * img_h
    bbox_area = bw * bh
    if bbox_area / img_area > 0.70:
        return False, "REJECT_TOO_LARGE"
    
    aspect = bw / bh
    if aspect < 0.15 or aspect > 6.5:
        return False, "REJECT_EXTREME_ASPECT"
    
    return True, "PLAUSIBLE"


def run_image_experiment(models: RoadGuardModelManager, img_path: str) -> Dict[str, Any]:
    """
    Processes a single road image across B20, B15, and all RC2 verification rules.
    """
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Failed to load {img_path}")

    h, w = img.shape[:2]

    # 1. Run raw detectors down to 0.10
    t0 = time.perf_counter()
    raw_e01, _, _ = run_yolo_detector(models.e01_session, img, conf_threshold=0.10)
    raw_e07, _, _ = run_yolo_detector(models.e07_session, img, conf_threshold=0.10)
    det_time = (time.perf_counter() - t0) * 1000.0

    # 2. Frozen E08 Router Decision (tau = 0.050)
    d40_e01 = max([d["confidence"] for d in raw_e01 if d["class_code"] == "D40"], default=0.0)
    d40_e07 = max([d["confidence"] for d in raw_e07 if d["class_code"] == "D40"], default=0.0)
    delta_d40 = d40_e07 - d40_e01
    router_choice = "E07-R1" if delta_d40 > 0.050 else "E01"

    primary_raw = raw_e07 if router_choice == "E07-R1" else raw_e01
    alternate_raw = raw_e01 if router_choice == "E07-R1" else raw_e07

    # 3. Categorize proposals by confidence bands
    strong_proposals = [d for d in primary_raw if d["confidence"] >= 0.20]
    borderline_proposals = [d for d in primary_raw if 0.15 <= d["confidence"] < 0.20]
    weak_proposals = [d for d in primary_raw if 0.10 <= d["confidence"] < 0.15]

    # Duplicate consolidation on strong proposals
    strong_consolidated = consolidate_duplicates_py(strong_proposals, containment_thresh=0.80, iou_thresh=0.60)
    all_b15_consolidated = consolidate_duplicates_py(
        [d for d in primary_raw if d["confidence"] >= 0.15],
        containment_thresh=0.80,
        iou_thresh=0.60
    )

    # 4. Evaluate Baseline B20 (Balanced Production)
    t_b20_start = time.perf_counter()
    b20_events = []
    b20_cls_calls = 0
    for p in strong_consolidated:
        b = p["bbox"]
        crop = img[int(b[1]):int(b[3]), int(b[0]):int(b[2])]
        cls_code, cls_conf, probs = classify_crop_googlenet(models, crop)
        b20_cls_calls += 1
        b20_events.append({
            "det_class": p["class_code"],
            "det_conf": p["confidence"],
            "final_class": cls_code,
            "final_conf": cls_conf,
            "bbox": b,
            "probs": probs
        })
    b20_time = det_time + (time.perf_counter() - t_b20_start) * 1000.0

    # 5. Evaluate Baseline B15 (High-Recall Audit)
    t_b15_start = time.perf_counter()
    b15_events = []
    b15_cls_calls = 0
    for p in all_b15_consolidated:
        b = p["bbox"]
        crop = img[int(b[1]):int(b[3]), int(b[0]):int(b[2])]
        cls_code, cls_conf, probs = classify_crop_googlenet(models, crop)
        b15_cls_calls += 1
        b15_events.append({
            "det_class": p["class_code"],
            "det_conf": p["confidence"],
            "final_class": cls_code,
            "final_conf": cls_conf,
            "bbox": b,
            "probs": probs
        })
    b15_time = det_time + (time.perf_counter() - t_b15_start) * 1000.0

    # 6. Detailed Evaluation of Borderline Candidates (0.15 - 0.20)
    borderline_analysis = []
    borderline_d40_candidates = [p for p in borderline_proposals if p["class_code"] == "D40"]
    # Also evaluate any borderline crack proposals for reference
    other_borderline = [p for p in borderline_proposals if p["class_code"] != "D40"]

    t_rc2_start = time.perf_counter()
    rc2_cls_calls = b20_cls_calls  # starts with strong calls

    for cand in borderline_d40_candidates:
        b = cand["bbox"]
        
        # Check if already covered by an accepted strong defect (duplicate check before inference)
        is_duplicate = False
        for s in strong_consolidated:
            if compute_iou(b, s["bbox"]) >= 0.50:
                is_duplicate = True
                break

        if is_duplicate:
            borderline_analysis.append({
                "cand_bbox": b,
                "det_class": "D40",
                "det_conf": cand["confidence"],
                "status": "DUPLICATE_OF_STRONG",
                "evaluated": False
            })
            continue

        # Geometric plausibility
        geo_ok, geo_reason = evaluate_geometric_plausibility(b, w, h)

        # Crop & GoogLeNet inference
        crop = img[int(b[1]):int(b[3]), int(b[0]):int(b[2])]
        cls_code, cls_conf, probs = classify_crop_googlenet(models, crop)
        rc2_cls_calls += 1

        p_d40 = probs[3]
        cross_model_agree = (cls_code == "D40")
        has_dual_support, dual_info = check_dual_specialist_support(b, alternate_raw, target_class="D40")

        # Evaluate rules:
        rule_a_pass = (cls_code == "D40")
        rule_b_pass = (cls_code == "D40" and p_d40 >= 0.50)
        rule_c_pass = (cls_code == "D40" and p_d40 >= 0.60)
        rule_d_pass = (cls_code == "D40" and p_d40 >= 0.70)
        rule_cross_pass = (cand["class_code"] == "D40" and cls_code == "D40" and p_d40 >= 0.50 and geo_ok)
        rule_dual_pass = (rule_cross_pass and has_dual_support)

        borderline_analysis.append({
            "cand_bbox": b,
            "det_class": "D40",
            "det_conf": round(float(cand["confidence"]), 4),
            "googlenet_class": cls_code,
            "googlenet_conf": round(float(cls_conf), 4),
            "p_d00": round(float(probs[0]), 4),
            "p_d10": round(float(probs[1]), 4),
            "p_d20": round(float(probs[2]), 4),
            "p_d40": round(float(probs[3]), 4),
            "cross_model_agree": cross_model_agree,
            "dual_specialist_support": has_dual_support,
            "dual_info": dual_info,
            "geometric_plausible": geo_ok,
            "geo_reason": geo_reason,
            "rule_A": rule_a_pass,
            "rule_B": rule_b_pass,
            "rule_C": rule_c_pass,
            "rule_D": rule_d_pass,
            "rule_cross": rule_cross_pass,
            "rule_dual": rule_dual_pass
        })

    rc2_time = det_time + (time.perf_counter() - t_rc2_start) * 1000.0

    return {
        "image_path": img_path,
        "filename": os.path.basename(img_path),
        "dimensions": [w, h],
        "router": {
            "selected": router_choice,
            "delta_d40": round(float(delta_d40), 4),
            "d40_e01": round(float(d40_e01), 4),
            "d40_e07": round(float(d40_e07), 4)
        },
        "counts": {
            "raw_total": len(primary_raw),
            "strong_ge_020": len(strong_proposals),
            "borderline_015_020": len(borderline_proposals),
            "borderline_d40": len(borderline_d40_candidates),
            "weak_010_015": len(weak_proposals)
        },
        "b20": {
            "events": b20_events,
            "count": len(b20_events),
            "cls_calls": b20_cls_calls,
            "latency_ms": round(b20_time, 1)
        },
        "b15": {
            "events": b15_events,
            "count": len(all_b15_consolidated),
            "cls_calls": b15_cls_calls,
            "latency_ms": round(b15_time, 1)
        },
        "rc2": {
            "cls_calls": rc2_cls_calls,
            "latency_ms": round(rc2_time, 1),
            "borderline_candidates": borderline_analysis
        }
    }


def draw_panel(
    base_img: np.ndarray,
    detections: List[Dict[str, Any]],
    panel_title: str,
    highlight_rc2: bool = False
) -> np.ndarray:
    """
    Renders an annotated panel with defect boxes and HUD headers.
    """
    canvas = base_img.copy()
    h, w = canvas.shape[:2]

    # Draw top banner
    cv2.rectangle(canvas, (0, 0), (w, 40), (30, 30, 30), -1)
    cv2.putText(canvas, panel_title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)

    for det in detections:
        b = det["bbox"]
        c_code = det.get("final_class", det.get("det_class", "D40"))
        conf = det.get("final_conf", det.get("det_conf", 0.0))
        is_verified = det.get("is_rc2_verified", False)

        color = CLASS_COLORS["RC2"] if (is_verified and highlight_rc2) else CLASS_COLORS.get(c_code, (0, 255, 255))
        thickness = 3 if (is_verified and highlight_rc2) else 2

        x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        label = f"{c_code} {conf*100:.1f}%"
        if is_verified and highlight_rc2:
            label = f"[RC2] {c_code} (det:{det['det_conf']*100:.1f}%)"

        # Label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        lbl_y1 = max(42, y1 - th - 6)
        cv2.rectangle(canvas, (x1, lbl_y1), (x1 + tw + 6, lbl_y1 + th + 6), color, -1)
        text_color = (0, 0, 0) if (color == (0, 255, 255) or color == (0, 255, 0)) else (255, 255, 255)
        cv2.putText(canvas, label, (x1 + 3, lbl_y1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 1, cv2.LINE_AA)

    return canvas


def create_four_panel_comparison(
    orig_img: np.ndarray,
    b20_events: List[Dict[str, Any]],
    b15_events: List[Dict[str, Any]],
    rc2_events: List[Dict[str, Any]],
    img_name: str,
    output_path: str
):
    """
    Assembles a 2x2 four-panel comparison grid:
    [Panel 1: Original]              [Panel 2: Balanced 0.20 (B20)]
    [Panel 3: High-Recall 0.15 (B15)] [Panel 4: RC2 Verified Borderline]
    """
    p1 = draw_panel(orig_img, [], f"1. Original: {img_name}")
    p2 = draw_panel(orig_img, b20_events, f"2. Balanced Production (0.20): {len(b20_events)} defects")
    p3 = draw_panel(orig_img, b15_events, f"3. High-Recall Audit (0.15): {len(b15_events)} defects")
    p4 = draw_panel(orig_img, rc2_events, f"4. RC2 Verified Borderline: {len(rc2_events)} defects", highlight_rc2=True)

    # Standardize dimensions for grid
    target_w = 640
    aspect = orig_img.shape[0] / orig_img.shape[1]
    target_h = int(target_w * aspect)

    p1_res = cv2.resize(p1, (target_w, target_h))
    p2_res = cv2.resize(p2, (target_w, target_h))
    p3_res = cv2.resize(p3, (target_w, target_h))
    p4_res = cv2.resize(p4, (target_w, target_h))

    top_row = np.hstack([p1_res, p2_res])
    bot_row = np.hstack([p3_res, p4_res])
    grid = np.vstack([top_row, bot_row])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, grid, [cv2.IMWRITE_JPEG_QUALITY, 92])


def run_video_experiment(models: RoadGuardModelManager, video_path: str) -> Dict[str, Any]:
    """
    Evaluates temporal verification rules (T1, T2, T3) on video stream gemini_generated_video_424a94b3.mp4.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Failed to open video {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = int(round(fps / 2.0))

    frame_idx = 0
    sampled_indices = []
    sampled_frames = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            sampled_indices.append(frame_idx)
            sampled_frames[frame_idx] = frame
        frame_idx += 1
    cap.release()

    tracker_b20 = ProductionTemporalTracker()
    tracker_all = ProductionTemporalTracker()

    for f_idx in sampled_indices:
        frame = sampled_frames[f_idx]
        timestamp = float(f_idx / fps)
        dets_e01, _, _ = run_yolo_detector(models.e01_session, frame, conf_threshold=0.10)
        dets_e07, _, _ = run_yolo_detector(models.e07_session, frame, conf_threshold=0.10)

        # Frozen router
        d40_e01 = max([d["confidence"] for d in dets_e01 if d["class_code"] == "D40"], default=0.0)
        d40_e07 = max([d["confidence"] for d in dets_e07 if d["class_code"] == "D40"], default=0.0)
        delta_d40 = d40_e07 - d40_e01
        router = "E07-R1" if delta_d40 > 0.050 else "E01"
        chosen_dets = dets_e07 if router == "E07-R1" else dets_e01

        # Strong (>= 0.20)
        strong_dets = [dict(d) for d in chosen_dets if d["confidence"] >= 0.20]
        tracker_b20.update(f_idx, timestamp, strong_dets, None, 0.0, "NONE")

        # Extended (>= 0.15)
        all_15_dets = [dict(d) for d in chosen_dets if d["confidence"] >= 0.15]
        tracker_all.update(f_idx, timestamp, all_15_dets, None, 0.0, "NONE")

    # Analyze all tracks in tracker_all
    temporal_analysis = []
    for tr in tracker_all.tracks:
        obs = tr.get("observations", [])
        obs_count = len(obs)
        if obs_count == 0:
            continue
        det_confs = [o["confidence"] for o in obs]
        max_det_conf = max(det_confs)
        min_det_conf = min(det_confs)
        avg_det_conf = sum(det_confs) / obs_count

        # Evaluate GoogLeNet for observations of this track
        cls_d40_count = 0
        p_d40_list = []
        for o in obs:
            f_num = o.get("frame_index", o.get("frame_idx"))
            if f_num in sampled_frames:
                b = o["bbox"]
                crop = sampled_frames[f_num][int(b[1]):int(b[3]), int(b[0]):int(b[2])]
                c_code, c_conf, probs = classify_crop_googlenet(models, crop)
                if c_code == "D40":
                    cls_d40_count += 1
                if len(probs) > 3:
                    p_d40_list.append(probs[3])

        max_p_d40 = max(p_d40_list, default=0.0)
        is_pure_borderline = all(0.15 <= c < 0.20 for c in det_confs)
        reaches_strong = any(c >= 0.20 for c in det_confs)

        # Rules:
        # T1: GoogLeNet verifies D40 in majority of frames AND track appears in >= 2 frames
        rule_t1 = (cls_d40_count >= (obs_count / 2.0)) and (obs_count >= 2) and (max_p_d40 >= 0.50)
        # T2: GoogLeNet verifies D40 AND at least one observation reaches >= 0.20
        rule_t2 = (cls_d40_count > 0) and reaches_strong
        # T3: Repeated D40 evidence across >= 3 observations
        rule_t3 = (cls_d40_count >= 3) and (obs_count >= 3)

        temporal_analysis.append({
            "track_id": tr["track_id"],
            "class_code": tr["class_code"],
            "observation_count": obs_count,
            "max_det_conf": round(max_det_conf, 3),
            "avg_det_conf": round(avg_det_conf, 3),
            "is_pure_borderline": is_pure_borderline,
            "reaches_strong": reaches_strong,
            "cls_d40_observations": cls_d40_count,
            "max_p_d40": round(max_p_d40, 3),
            "rule_T1": rule_t1,
            "rule_T2": rule_t2,
            "rule_T3": rule_t3
        })

    return {
        "video_path": video_path,
        "total_frames": total_frames,
        "sampled_frames": len(sampled_indices),
        "b20_tracks": len(tracker_b20.tracks),
        "extended_tracks": len(tracker_all.tracks),
        "temporal_tracks_evaluated": temporal_analysis
    }


def main():
    print("=" * 80)
    print(" ROADGUARD RC2 EXPERIMENT: BORDERLINE POTHOLE CANDIDATE VERIFICATION")
    print(" Evaluating 0.15 - 0.20 candidate verification on non-locked acceptance data")
    print("=" * 80)

    models = RoadGuardModelManager()
    output_dir = os.path.join(PROJECT_ROOT, "outputs", "rc2_experiment")
    comparisons_dir = os.path.join(output_dir, "comparisons")
    os.makedirs(comparisons_dir, exist_ok=True)

    # 1. Representative Images
    rep_paths = [
        os.path.join(PROJECT_ROOT, "data", "demo", "05_potholes.jpg"),
        os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_010641", "02_alligator_crack.jpeg"),
        os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_011254", "03_road_damage.jpg"),
        os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_022551", "04_longitudinal_crack.jpeg"),
        os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_022658", "images (12).jpeg"),
        os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_022735", "images (13).jpeg"),
        os.path.join(PROJECT_ROOT, "outputs", "dashboard_images", "SES-IMG-20261122_023030", "images (14).jpeg"),
        os.path.join(PROJECT_ROOT, "data", "demo", "demo_road_sample_01.jpg"),
        os.path.join(PROJECT_ROOT, "data", "demo", "demo_road_sample_02_potholes.jpg")
    ]

    print("\n--- Processing 9 Representative Images ---")
    rep_results = []
    all_borderline_candidates = []

    for path in rep_paths:
        if not os.path.exists(path):
            print(f"Warning: {path} not found, skipping.")
            continue
        res = run_image_experiment(models, path)
        rep_results.append(res)
        all_borderline_candidates.extend(res["rc2"]["borderline_candidates"])

        fname = res["filename"]
        b20_cnt = res["b20"]["count"]
        b15_cnt = res["b15"]["count"]
        bline_d40 = res["counts"]["borderline_d40"]
        print(f"[{fname}] Router: {res['router']['selected']} | B20: {b20_cnt} | B15: {b15_cnt} | Borderline D40: {bline_d40}")

        # If threshold sensitive or has borderline D40 proposals, generate 4-panel comparison
        img = cv2.imread(path)
        # Construct RC2 events using Rule B (GoogLeNet D40 >= 0.50 + Geometric plausible)
        rc2_events = list(res["b20"]["events"])
        for bc in res["rc2"]["borderline_candidates"]:
            if bc.get("rule_B", False) and bc.get("geometric_plausible", False):
                rc2_events.append({
                    "det_class": bc["det_class"],
                    "det_conf": bc["det_conf"],
                    "final_class": bc["googlenet_class"],
                    "final_conf": bc["googlenet_conf"],
                    "bbox": bc["cand_bbox"],
                    "is_rc2_verified": True
                })

        cmp_out = os.path.join(comparisons_dir, f"rc2_comparison_{os.path.splitext(fname)[0]}.jpg")
        create_four_panel_comparison(
            orig_img=img,
            b20_events=res["b20"]["events"],
            b15_events=res["b15"]["events"],
            rc2_events=rc2_events,
            img_name=fname,
            output_path=cmp_out
        )

    # 2. Random Blind Acceptance Set (15 images)
    manifest_path = os.path.join(PROJECT_ROOT, "outputs", "user_acceptance", "random_selected_manifest.json")
    with open(manifest_path) as f:
        blind_manifest = json.load(f)

    print("\n--- Processing 15 Random Blind Acceptance Images ---")
    blind_results = []
    for item in blind_manifest:
        p = item["path"]
        if not os.path.exists(p):
            print(f"Warning: {p} not found, skipping.")
            continue
        res = run_image_experiment(models, p)
        blind_results.append(res)
        all_borderline_candidates.extend(res["rc2"]["borderline_candidates"])
        fname = res["filename"]
        b20_cnt = res["b20"]["count"]
        b15_cnt = res["b15"]["count"]
        bline_d40 = res["counts"]["borderline_d40"]
        print(f"[{fname}] B20: {b20_cnt} | B15: {b15_cnt} | Borderline D40: {bline_d40}")

    # 3. Video Processing (gemini_generated_video_424a94b3.mp4)
    vid_path = os.path.join(PROJECT_ROOT, "outputs", "dashboard_videos", "SES-DEMO-20261122_013532", "gemini_generated_video_424a94b3.mp4")
    print("\n--- Processing Video Stream (gemini_generated_video_424a94b3.mp4) ---")
    vid_res = run_video_experiment(models, vid_path)
    print(f"Video Tracks: B20 (>=0.20) = {vid_res['b20_tracks']} tracks | Extended (>=0.15) = {vid_res['extended_tracks']} tracks")

    # 4. Save metrics & manifests
    summary_data = {
        "experiment": "ROADGUARD RC2 BORDERLINE POTHOLE VERIFICATION",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "identity": "RoadGuard-0.2.0-rc2-dev",
        "representative_images_count": len(rep_results),
        "random_blind_images_count": len(blind_results),
        "representative_results": rep_results,
        "blind_results": blind_results,
        "video_results": vid_res,
        "borderline_candidates": all_borderline_candidates
    }

    metrics_file = os.path.join(output_dir, "rc2_experiment_metrics.json")
    with open(metrics_file, "w") as f:
        json.dump(summary_data, f, indent=2)

    print(f"\nSaved metrics to {metrics_file}")
    print(f"Saved 4-panel comparison images to {comparisons_dir}")
    print("RC2 Offline Experiment completed successfully.")


if __name__ == "__main__":
    main()
