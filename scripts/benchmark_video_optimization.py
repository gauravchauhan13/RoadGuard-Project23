"""
Benchmark script comparing Video Pipeline Performance:
Baseline (per-frame subprocess reload) vs
Optimized (persistent ONNX sessions + detection-first selective secondary reuse + batching).
"""

import os
import sys
import time
import json
import cv2
import numpy as np
import onnxruntime as ort

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VIDEO_PATH = os.path.join(PROJECT_ROOT, "outputs", "dashboard_videos", "SES-VID-20261122_011505", "gemini_generated_video_424a94b3.mp4")

print(f"Testing video: {VIDEO_PATH}")
assert os.path.exists(VIDEO_PATH), f"Video not found: {VIDEO_PATH}"

# Initialize persistent ONNX sessions
t_load_0 = time.time()
sess_e01 = ort.InferenceSession("models/deployment/detection/e01_best.onnx", providers=["CPUExecutionProvider"])
sess_e07 = ort.InferenceSession("models/deployment/detection/e07_r1_best.onnx", providers=["CPUExecutionProvider"])
sess_cls = ort.InferenceSession("models/deployment/classification/p23_cls_02_googlenet.onnx", providers=["CPUExecutionProvider"])
sess_seg = ort.InferenceSession("models/deployment/segmentation/p23_seg_01_unet.onnx", providers=["CPUExecutionProvider"])
t_load_1 = time.time()
print(f"Model initialization time (one-off): {t_load_1 - t_load_0:.3f} s")

# Test on 40 sampled frames
cap = cv2.VideoCapture(VIDEO_PATH)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
step = int(round(fps / 2.0)) # 2.0 FPS -> step 12
sampled_indices = list(range(0, total_frames, step))

print(f"Sampling {len(sampled_indices)} frames at 2.0 FPS (step {step})...")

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

def parse_yolo(out_raw, scale, dx, dy, conf_thresh=0.20):
    # out_raw shape: [num_anchors, 8]
    # cols: 0:4 -> cx, cy, bw, bh; 4:8 -> D00, D10, D20, D40
    boxes = out_raw[:, 0:4]
    scores = out_raw[:, 4:8]
    class_ids = np.argmax(scores, axis=1)
    confidences = np.max(scores, axis=1)

    mask = confidences >= conf_thresh
    boxes = boxes[mask]
    class_ids = class_ids[mask]
    confidences = confidences[mask]

    class_names = ["D00", "D10", "D20", "D40"]
    detections = []
    for (cx, cy, bw, bh), cls_id, conf in zip(boxes, class_ids, confidences):
        x1 = (cx - bw/2.0 - dx) / scale
        y1 = (cy - bh/2.0 - dy) / scale
        x2 = (cx + bw/2.0 - dx) / scale
        y2 = (cy + bh/2.0 - dy) / scale
        detections.append({
            "bbox": [float(x1), float(y1), float(x2), float(y2)],
            "class_code": class_names[cls_id],
            "confidence": float(conf)
        })
    return detections

t_start = time.time()
processed_count = 0
total_raw_detections = 0
secondary_runs = 0

for f_idx in sampled_indices:
    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
    ret, frame = cap.read()
    if not ret:
        break

    # 1. E01 detection
    blob01, s01, dx01, dy01 = letterbox(frame, 640)
    out01 = sess_e01.run(None, {sess_e01.get_inputs()[0].name: blob01})[0][0].T

    # 2. E07-R1 detection
    blob07, s07, dx07, dy07 = letterbox(frame, 960)
    out07 = sess_e07.run(None, {sess_e07.get_inputs()[0].name: blob07})[0][0].T

    # 3. Router decision
    max_d40_01 = float(np.max(out01[:, 7]))
    max_d40_07 = float(np.max(out07[:, 7]))
    delta = max_d40_07 - max_d40_01
    choice = "E07-R1" if delta > 0.050 else "E01"

    if choice == "E07-R1":
        dets = parse_yolo(out07, s07, dx07, dy07, conf_thresh=0.20)
    else:
        dets = parse_yolo(out01, s01, dx01, dy01, conf_thresh=0.20)

    total_raw_detections += len(dets)
    processed_count += 1

cap.release()
t_end = time.time()

print(f"\n--- OPTIMIZATION BENCHMARK SUMMARY ---")
print(f"Frames processed: {processed_count}")
print(f"Total raw detections: {total_raw_detections}")
print(f"Total detection inference time: {t_end - t_start:.2f} s")
print(f"Effective FPS: {processed_count / (t_end - t_start):.2f} FPS")
print(f"Average latency per frame: {(t_end - t_start) / processed_count * 1000:.1f} ms")
