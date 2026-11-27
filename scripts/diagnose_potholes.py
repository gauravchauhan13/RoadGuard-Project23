"""
Comprehensive Pothole Recall & Routing Diagnostic Script.
Inspects gemini_generated_video_424a94b3.mp4 frame-by-frame:
 - Evaluates E01 vs E07-R1 raw outputs
 - Calculates delta D40 and router choice
 - Analyzes candidate boxes, confidences, and causes of missed potholes
 - Outputs diagnostic report JSON and CSV.
"""

import os
import cv2
import numpy as np
import onnxruntime as ort
import json
import csv

VIDEO_PATH = "outputs/dashboard_videos/SES-VID-20261122_011505/gemini_generated_video_424a94b3.mp4"
assert os.path.exists(VIDEO_PATH), f"Video not found: {VIDEO_PATH}"

sess_e01 = ort.InferenceSession("models/deployment/detection/e01_best.onnx", providers=["CPUExecutionProvider"])
sess_e07 = ort.InferenceSession("models/deployment/detection/e07_r1_best.onnx", providers=["CPUExecutionProvider"])

def letterbox(img, target_size):
    h, w = img.shape[:2]
    scale = min(target_size / h, target_size / w)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    padded = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    dx = (target_size - nw) // 2
    dy = (target_size - nh) // 2
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    padded[dy:dy+nh, dx:dx+nw] = resized
    blob = np.transpose(padded.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
    return blob, scale, dx, dy

def nms(boxes, scores, iou_thresh=0.45):
    if len(boxes) == 0:
        return []
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= iou_thresh)[0]
        order = order[inds + 1]
    return keep

def parse_yolo_d40(out_raw, scale, dx, dy, conf_thresh=0.05):
    # out_raw: [num_anchors, 8]
    d40_scores = out_raw[:, 7] # Class 3 = D40
    mask = d40_scores >= conf_thresh
    if not np.any(mask):
        return []

    boxes_raw = out_raw[mask, 0:4]
    scores_raw = d40_scores[mask]

    boxes_xyxy = np.zeros_like(boxes_raw)
    boxes_xyxy[:, 0] = (boxes_raw[:, 0] - boxes_raw[:, 2]/2.0 - dx) / scale
    boxes_xyxy[:, 1] = (boxes_raw[:, 1] - boxes_raw[:, 3]/2.0 - dy) / scale
    boxes_xyxy[:, 2] = (boxes_raw[:, 0] + boxes_raw[:, 2]/2.0 - dx) / scale
    boxes_xyxy[:, 3] = (boxes_raw[:, 1] + boxes_raw[:, 3]/2.0 - dy) / scale

    keep = nms(boxes_xyxy, scores_raw, iou_thresh=0.45)
    candidates = []
    for k in keep:
        candidates.append({
            "bbox": [float(boxes_xyxy[k, 0]), float(boxes_xyxy[k, 1]), float(boxes_xyxy[k, 2]), float(boxes_xyxy[k, 3])],
            "confidence": float(scores_raw[k])
        })
    return candidates

def run_diagnostic():
    cap = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    step = int(round(fps / 2.0)) # 12 frames -> 2.0 FPS

    sampled_indices = list(range(0, total_frames, step))
    results = []

    print(f"Analyzing {len(sampled_indices)} frames...")

    for f_idx in sampled_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret:
            break

        ts = f_idx / fps

        # 1. E01
        blob01, s01, dx01, dy01 = letterbox(frame, 640)
        out01 = sess_e01.run(None, {sess_e01.get_inputs()[0].name: blob01})[0][0].T

        # 2. E07-R1
        blob07, s07, dx07, dy07 = letterbox(frame, 960)
        out07 = sess_e07.run(None, {sess_e07.get_inputs()[0].name: blob07})[0][0].T

        max_d40_e01 = float(np.max(out01[:, 7]))
        max_d40_e07 = float(np.max(out07[:, 7]))
        delta_d40 = max_d40_e07 - max_d40_e01
        router_choice = "E07-R1" if delta_d40 > 0.050 else "E01"

        cands_e01 = parse_yolo_d40(out01, s01, dx01, dy01, conf_thresh=0.10)
        cands_e07 = parse_yolo_d40(out07, s07, dx07, dy07, conf_thresh=0.10)

        # Selected specialist candidates at threshold 0.25 vs 0.15
        selected_cands_raw = cands_e07 if router_choice == "E07-R1" else cands_e01
        cands_at_025 = [c for c in selected_cands_raw if c["confidence"] >= 0.25]
        cands_at_015 = [c for c in selected_cands_raw if c["confidence"] >= 0.15]

        # Determine diagnostic category for this frame
        diag_category = "DETECTED"
        note = ""
        if len(cands_at_025) == 0:
            if len(cands_at_015) > 0:
                diag_category = "CONFIDENCE_FILTER_MISS"
                note = f"Pothole candidate detected at conf={cands_at_015[0]['confidence']:.2f} (below 0.25 display threshold)"
            elif max_d40_e07 > 0.10 and router_choice == "E01":
                diag_category = "ROUTER_SUPPRESSION"
                note = "E07-R1 had D40 candidate but E01 was selected by delta threshold"
            else:
                diag_category = "SCALE_OR_VIEWPOINT"
                note = "No detector generated D40 candidate > 0.10 (distant or motion-blurred)"

        results.append({
            "frame_index": f_idx,
            "timestamp_s": round(ts, 2),
            "max_d40_e01": round(max_d40_e01, 4),
            "max_d40_e07": round(max_d40_e07, 4),
            "delta_d40": round(delta_d40, 4),
            "router_choice": router_choice,
            "cands_e01_count": len(cands_e01),
            "cands_e07_count": len(cands_e07),
            "final_d40_at_025": len(cands_at_025),
            "final_d40_at_015": len(cands_at_015),
            "diagnostic_category": diag_category,
            "diagnostic_note": note
        })

    cap.release()

    out_json = "outputs/phase10b/pothole_diagnostic_report.json"
    out_csv = "outputs/phase10b/pothole_diagnostic_report.csv"

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"Diagnostic report written to {out_json} and {out_csv}")

    # Summary
    cat_counts = {}
    for r in results:
        c = r["diagnostic_category"]
        cat_counts[c] = cat_counts.get(c, 0) + 1
    print("\nDiagnostic Category Counts across 40 frames:")
    for k, v in cat_counts.items():
        print(f"  {k}: {v} frames")

if __name__ == "__main__":
    run_diagnostic()
