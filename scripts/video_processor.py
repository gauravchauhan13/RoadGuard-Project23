"""
RoadGuard High-Performance Video & Geospatial Processing Pipeline.
Integrates video frame sampling, persistent in-memory ONNX model sessions,
frozen E08 Confidence Router (E01 + E07-R1), GoogLeNet classification,
U-Net defect segmentation, multi-frame temporal tracking, deduplication,
annotated video rendering, and SQLite persistence.
"""

import os
import sys
import json
import csv
import math
import time
import argparse
import threading
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple, Callable

import cv2
import numpy as np
import onnxruntime as ort

# Add project root to sys.path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.dashboard.database import (
    init_db, insert_session, insert_damage_event,
    insert_observations, insert_gps_tracks
)

# Global progress registry for live UI feedback
PROGRESS_TRACKER: Dict[str, Dict[str, Any]] = {}
PROGRESS_LOCK = threading.Lock()

def init_progress(session_id: str, video_path: str, analysis_fps: float):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    step = max(1, int(round(video_fps / analysis_fps)))
    total_analysis_frames = len(range(0, total_frames, step)) if total_frames > 0 else 0

    with PROGRESS_LOCK:
        PROGRESS_TRACKER[session_id] = {
            "session_id": session_id,
            "status": "PROCESSING",
            "phase": "INITIALIZING_MODELS",
            "source_frame_count": total_frames,
            "total_analysis_frames": total_analysis_frames,
            "processed_analysis_frames": 0,
            "current_source_frame": 0,
            "percent": 0.0,
            "elapsed_s": 0.0,
            "eta_s": 0.0,
            "effective_fps": 0.0,
            "fps": 0.0,
            "defects_count": 0,
            "raw_detections": 0,
            "unique_events": 0,
            "current_operation": "Initializing warm in-memory ONNX Runtime sessions",
            "result": None,
            "error": None,
            "updated_at": datetime.utcnow().isoformat() + "Z"
        }

def update_progress(session_id: str, current_frame: int, total_frames: int,
                    elapsed_s: float, defects_count: int, unique_events: int,
                    status: str = "PROCESSING", phase: str = "ANALYZING_FRAMES",
                    current_operation: str = "", current_source_frame: int = 0):
    if not session_id:
        return
    with PROGRESS_LOCK:
        existing = PROGRESS_TRACKER.get(session_id, {})
        fps = (current_frame / elapsed_s) if elapsed_s > 0.05 else 0.0
        remaining_frames = max(0, total_frames - current_frame)
        eta_s = (remaining_frames / fps) if fps > 0.1 else 0.0
        computed_pct = round((current_frame / total_frames * 100.0), 1) if total_frames > 0 else 0.0
        prev_pct = existing.get("percent", 0.0)
        pct = max(prev_pct, computed_pct) if status == "PROCESSING" else computed_pct
        PROGRESS_TRACKER[session_id] = {
            "session_id": session_id,
            "status": status,
            "phase": phase,
            "source_frame_count": existing.get("source_frame_count", 0),
            "total_analysis_frames": total_frames,
            "processed_analysis_frames": current_frame,
            "current_source_frame": current_source_frame,
            "percent": pct,
            "elapsed_s": round(elapsed_s, 1),
            "eta_s": round(eta_s, 1),
            "effective_fps": round(fps, 1),
            "fps": round(fps, 1),
            "defects_count": defects_count,
            "raw_detections": defects_count,
            "unique_events": unique_events,
            "current_operation": current_operation,
            "result": existing.get("result", None),
            "error": existing.get("error", None),
            "updated_at": datetime.utcnow().isoformat() + "Z"
        }

def get_progress(session_id: str) -> Optional[Dict[str, Any]]:
    with PROGRESS_LOCK:
        return PROGRESS_TRACKER.get(session_id)

def set_progress_result(session_id: str, result: Dict[str, Any]):
    with PROGRESS_LOCK:
        if session_id in PROGRESS_TRACKER:
            PROGRESS_TRACKER[session_id]["status"] = "COMPLETED"
            PROGRESS_TRACKER[session_id]["phase"] = "COMPLETE"
            PROGRESS_TRACKER[session_id]["percent"] = 100.0
            PROGRESS_TRACKER[session_id]["result"] = result
            PROGRESS_TRACKER[session_id]["current_operation"] = "Complete"
            PROGRESS_TRACKER[session_id]["updated_at"] = datetime.utcnow().isoformat() + "Z"

def set_progress_error(session_id: str, error: str):
    with PROGRESS_LOCK:
        if session_id in PROGRESS_TRACKER:
            PROGRESS_TRACKER[session_id]["status"] = "FAILED"
            PROGRESS_TRACKER[session_id]["phase"] = "FAILED"
            PROGRESS_TRACKER[session_id]["error"] = error
            PROGRESS_TRACKER[session_id]["current_operation"] = f"Failed: {error}"
            PROGRESS_TRACKER[session_id]["updated_at"] = datetime.utcnow().isoformat() + "Z"

def find_roadguard_binary() -> str:
    possible_paths = [
        os.path.join(PROJECT_ROOT, "build", "release", "Release", "roadguard_app.exe"),
        os.path.join(PROJECT_ROOT, "build", "release", "roadguard_app.exe"),
        os.path.join(PROJECT_ROOT, "build", "debug", "Debug", "roadguard_app.exe"),
        os.path.join(PROJECT_ROOT, "build", "roadguard_app.exe"),
    ]
    for p in possible_paths:
        if os.path.exists(p):
            return p
    raise FileNotFoundError("Could not find roadguard_app.exe. Please build the project first.")


class RoadGuardModelManager:
    """
    Singleton manager keeping ONNX Runtime sessions warm in memory.
    Eliminates process spawn and disk re-reading bottlenecks.
    """
    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = int(os.environ.get("OMP_NUM_THREADS", "4"))
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        e01_path = os.path.join(PROJECT_ROOT, "models", "deployment", "detection", "e01_best.onnx")
        e07_path = os.path.join(PROJECT_ROOT, "models", "deployment", "detection", "e07_r1_best.onnx")
        cls_path = os.path.join(PROJECT_ROOT, "models", "deployment", "classification", "p23_cls_02_googlenet.onnx")
        seg_path = os.path.join(PROJECT_ROOT, "models", "deployment", "segmentation", "p23_seg_01_unet.onnx")

        print("[ModelManager] Initializing in-memory ONNX Runtime sessions...")
        t0 = time.time()
        self.e01_session = ort.InferenceSession(e01_path, sess_options=opts, providers=['CPUExecutionProvider'])
        self.e07_session = ort.InferenceSession(e07_path, sess_options=opts, providers=['CPUExecutionProvider'])
        self.cls_session = ort.InferenceSession(cls_path, sess_options=opts, providers=['CPUExecutionProvider'])
        self.seg_session = ort.InferenceSession(seg_path, sess_options=opts, providers=['CPUExecutionProvider'])
        print(f"[ModelManager] All 4 frozen models warm in memory ({time.time() - t0:.2f}s).")

        self.class_names = ["D00", "D10", "D20", "D40"]
        self.cls_name_map = {
            "D00": "Longitudinal Linear Cracking",
            "D10": "Transverse Lateral Cracking",
            "D20": "Alligator Fatigue Cracking",
            "D40": "Pothole Structural Cavity"
        }

    @classmethod
    def get_instance(cls) -> "RoadGuardModelManager":
        with cls._lock:
            if cls._instance is None:
                cls._instance = RoadGuardModelManager()
            return cls._instance


def letterbox(img: np.ndarray, target_shape=(640, 640)) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    h, w = img.shape[:2]
    th, tw = target_shape
    r = min(tw / w, th / h)
    new_unpad = (int(round(w * r)), int(round(h * r)))
    dw, dh = tw - new_unpad[0], th - new_unpad[1]
    dw /= 2
    dh /= 2

    if (w, h) != new_unpad:
        img_resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    else:
        img_resized = img

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, r, (dw, dh)


def class_aware_nms(boxes: List[List[float]], scores: List[float], class_ids: List[int], iou_thresh: float = 0.70) -> List[int]:
    if len(boxes) == 0:
        return []
    b_arr = np.array(boxes, dtype=np.float32)
    s_arr = np.array(scores, dtype=np.float32)
    c_arr = np.array(class_ids, dtype=np.int32)

    order = s_arr.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        if order.size == 1:
            break

        rem = order[1:]
        same_cls = (c_arr[rem] == c_arr[i])

        xx1 = np.maximum(b_arr[i, 0], b_arr[rem, 0])
        yy1 = np.maximum(b_arr[i, 1], b_arr[rem, 1])
        xx2 = np.minimum(b_arr[i, 2], b_arr[rem, 2])
        yy2 = np.minimum(b_arr[i, 3], b_arr[rem, 3])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        area_i = (b_arr[i, 2] - b_arr[i, 0]) * (b_arr[i, 3] - b_arr[i, 1])
        area_rem = (b_arr[rem, 2] - b_arr[rem, 0]) * (b_arr[rem, 3] - b_arr[rem, 1])
        union = area_i + area_rem - inter
        iou = np.where(union > 1e-7, inter / union, 0.0)

        suppress = same_cls & (iou >= iou_thresh)
        order = rem[~suppress]

    return keep


def run_yolo_detector(session: ort.InferenceSession, frame: np.ndarray, conf_threshold: float = 0.20, nms_iou: float = 0.70) -> Tuple[List[Dict[str, Any]], np.ndarray, List[Dict[str, Any]]]:
    orig_h, orig_w = frame.shape[:2]
    in_shape = session.get_inputs()[0].shape
    target_h = in_shape[2] if (len(in_shape) > 2 and isinstance(in_shape[2], int)) else 640
    target_w = in_shape[3] if (len(in_shape) > 3 and isinstance(in_shape[3], int)) else 640
    padded, r, (dw, dh) = letterbox(frame, (target_h, target_w))
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
    blob = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    blob = np.expand_dims(blob, axis=0)

    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: blob})[0]  # shape: [1, 8, num_anchors]
    preds = outputs[0]  # [8, num_anchors]

    boxes_cxcywh = preds[0:4, :].T
    class_scores = preds[4:8, :].T

    max_scores = np.max(class_scores, axis=1)
    class_ids = np.argmax(class_scores, axis=1)

    class_names = ["D00", "D10", "D20", "D40"]
    raw_candidates = []

    mask = max_scores >= conf_threshold
    if not np.any(mask):
        return [], preds, []

    sel_boxes = boxes_cxcywh[mask]
    sel_scores = max_scores[mask]
    sel_classes = class_ids[mask]

    x1 = np.clip((sel_boxes[:, 0] - sel_boxes[:, 2] / 2 - dw) / r, 0, orig_w)
    y1 = np.clip((sel_boxes[:, 1] - sel_boxes[:, 3] / 2 - dh) / r, 0, orig_h)
    x2 = np.clip((sel_boxes[:, 0] + sel_boxes[:, 2] / 2 - dw) / r, 0, orig_w)
    y2 = np.clip((sel_boxes[:, 1] + sel_boxes[:, 3] / 2 - dh) / r, 0, orig_h)

    candidate_boxes = [[float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])] for i in range(len(x1))]
    candidate_scores = [float(sel_scores[i]) for i in range(len(x1))]
    candidate_classes = [int(sel_classes[i]) for i in range(len(x1))]

    for i in range(len(candidate_boxes)):
        raw_candidates.append({
            "bbox": candidate_boxes[i],
            "confidence": candidate_scores[i],
            "class_id": candidate_classes[i],
            "class_code": class_names[candidate_classes[i]]
        })

    # Exact parity class-aware NMS (IoU threshold = 0.70)
    keep_indices = class_aware_nms(candidate_boxes, candidate_scores, candidate_classes, iou_thresh=nms_iou)

    detections = []
    for idx in keep_indices:
        detections.append({
            "bbox": candidate_boxes[idx],
            "confidence": candidate_scores[idx],
            "class_id": candidate_classes[idx],
            "class_code": class_names[candidate_classes[idx]]
        })

    return detections, preds, raw_candidates


def consolidate_duplicates_py(
    candidates: List[Dict[str, Any]],
    containment_thresh: float = 0.80,
    iou_thresh: float = 0.60
) -> List[Dict[str, Any]]:
    """
    Consolidates candidate bounding boxes prior to secondary inference / tracking.
    Collapses same-class nested boxes (containment >= 0.80) or heavily overlapping boxes (IoU >= 0.60),
    keeping the higher-confidence candidate.
    """
    if len(candidates) <= 1:
        return candidates

    sorted_cands = sorted(candidates, key=lambda c: c["confidence"], reverse=True)
    kept: List[Dict[str, Any]] = []

    for cand in sorted_cands:
        b1 = cand["bbox"]
        c1 = cand["class_code"]
        area1 = max(0.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
        suppressed = False

        for k in kept:
            if k["class_code"] != c1:
                continue
            b2 = k["bbox"]
            area2 = max(0.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))

            ix1 = max(b1[0], b2[0])
            iy1 = max(b1[1], b2[1])
            ix2 = min(b1[2], b2[2])
            iy2 = min(b1[3], b2[3])
            iw = max(0.0, ix2 - ix1)
            ih = max(0.0, iy2 - iy1)
            inter = iw * ih

            min_area = min(area1, area2)
            containment = (inter / min_area) if min_area > 1e-6 else 0.0

            union = area1 + area2 - inter
            iou = (inter / union) if union > 1e-6 else 0.0

            if containment >= containment_thresh or iou >= iou_thresh:
                suppressed = True
                break

        if not suppressed:
            kept.append(cand)

    return kept


def evaluate_geometric_plausibility_py(bbox: List[float], img_w: float, img_h: float) -> bool:
    """
    Geometric plausibility gate for borderline D40 proposals.
    Rejects edge slivers, horizon artifacts, and full-screen false alarms.
    """
    bw = max(0.0, bbox[2] - bbox[0])
    bh = max(0.0, bbox[3] - bbox[1])
    if bw < 14.0 or bh < 14.0:
        return False
    img_area = max(1.0, float(img_w * img_h))
    area_ratio = (bw * bh) / img_area
    if area_ratio > 0.70:
        return False
    aspect = bw / max(1.0, bh)
    if aspect < 0.15 or aspect > 6.5:
        return False
    return True


def evaluate_severity_and_priority(
    class_code: str,
    conf: float,
    bbox: List[float],
    img_w: float,
    img_h: float,
    affected_area_ratio: float = 0.0,
    seg_status: str = "VALID"
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # Exact C++ SeverityEngine formula
    bw = max(1.0, bbox[2] - bbox[0])
    bh = max(1.0, bbox[3] - bbox[1])
    bbox_area = bw * bh
    img_area = max(1.0, img_w * img_h)
    rel_area = bbox_area / img_area

    base_score = {"D40": 65.0, "D20": 50.0, "D10": 30.0, "D00": 25.0}.get(class_code, 25.0)
    conf_weight = 0.75 + 0.25 * np.clip(conf, 0.0, 1.0)
    score = base_score * conf_weight

    # Footprint severity bonus
    if rel_area > 0.05:
        score += 15.0
    elif rel_area > 0.02:
        score += 10.0
    elif rel_area > 0.005:
        score += 5.0

    # Crack density bonus vs Pothole cavity proxy
    if class_code == "D40":
        # Pothole cavity: geometric footprint proxy rather than linear crack segmentation
        if rel_area > 0.03:
            score += 10.0
        elif rel_area > 0.01:
            score += 5.0
    else:
        if seg_status == "VALID":
            if affected_area_ratio > 0.50:
                score += 10.0
            elif affected_area_ratio > 0.30:
                score += 5.0

    score = float(np.clip(score, 5.0, 100.0))

    if score >= 80.0:
        sev_cat = "SEVERE"
    elif score >= 60.0:
        sev_cat = "HIGH"
    elif score >= 35.0:
        sev_cat = "MODERATE"
    else:
        sev_cat = "LOW"

    severity = {
        "score": round(score, 1),
        "category": sev_cat,
        "category_string": sev_cat
    }

    # Exact C++ UrgencyEngine formula
    base_comp = score * 0.60
    hazard_bonus = {"D40": 20.0, "D20": 12.0, "D10": 5.0, "D00": 2.0}.get(class_code, 2.0)
    footprint_bonus = min(10.0, rel_area * 200.0)
    prio_score = float(np.clip(base_comp + hazard_bonus + footprint_bonus, 5.0, 100.0))

    if prio_score >= 80.0:
        prio_cat = "CRITICAL"
    elif prio_score >= 60.0:
        prio_cat = "HIGH"
    elif prio_score >= 35.0:
        prio_cat = "MEDIUM"
    else:
        prio_cat = "LOW"

    hazard_names = {
        "D40": "Pothole hazard weighting",
        "D20": "Alligator Crack hazard weighting",
        "D10": "Transverse Crack hazard weighting",
        "D00": "Longitudinal Crack hazard weighting"
    }
    rationale = f"{prio_cat} priority: {hazard_names.get(class_code, 'Standard hazard weighting')}, severity score {round(score, 1)}, confidence {conf * 100.0:.1f}%."

    priority = {
        "priority_score": round(prio_score, 1),
        "category": prio_cat,
        "category_string": prio_cat,
        "rationale": rationale
    }

    return severity, priority


class GpsReader:
    def __init__(self, gps_path: Optional[str] = None):
        self.samples = []
        if gps_path and os.path.exists(gps_path):
            self.load(gps_path)

    def load(self, gps_path: str):
        if gps_path.endswith(".csv"):
            self._load_csv(gps_path)
        elif gps_path.endswith(".nmea") or gps_path.endswith(".log"):
            self._load_nmea(gps_path)

    def _load_csv(self, path: str):
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    ts = float(row.get("timestamp", 0.0))
                    lat = float(row.get("latitude", 0.0))
                    lon = float(row.get("longitude", 0.0))
                    speed = float(row.get("speed_mps", 0.0))
                    alt = float(row.get("altitude_m", 0.0))
                    hdop = float(row.get("hdop", 1.0))
                    if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0 and (lat != 0.0 or lon != 0.0):
                        self.samples.append({
                            "timestamp": ts,
                            "latitude": lat,
                            "longitude": lon,
                            "speed_mps": speed,
                            "altitude_m": alt,
                            "hdop": hdop
                        })
                except (ValueError, KeyError):
                    continue
        self.samples.sort(key=lambda s: s["timestamp"])

    def _load_nmea(self, path: str):
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            default_ts = 0.0
            for line in f:
                line = line.strip()
                if not line.startswith("$"):
                    continue
                tokens = line.split("*")[0].split(",")
                sentence_type = tokens[0]
                if sentence_type in ("$GPRMC", "$GNRMC") and len(tokens) >= 10:
                    status = tokens[2]
                    if status == "A":
                        try:
                            lat = self._nmea_to_deg(tokens[3], tokens[4])
                            lon = self._nmea_to_deg(tokens[5], tokens[6])
                            spd_knots = float(tokens[7]) if tokens[7] else 0.0
                            self.samples.append({
                                "timestamp": default_ts,
                                "latitude": lat,
                                "longitude": lon,
                                "speed_mps": spd_knots * 0.514444,
                                "altitude_m": 0.0,
                                "hdop": 1.0
                            })
                            default_ts += 0.5
                        except ValueError:
                            pass
                elif sentence_type in ("$GPGGA", "$GNGGA") and len(tokens) >= 10:
                    try:
                        fix = int(tokens[6]) if tokens[6] else 0
                        if fix > 0:
                            lat = self._nmea_to_deg(tokens[2], tokens[3])
                            lon = self._nmea_to_deg(tokens[4], tokens[5])
                            hdop = float(tokens[8]) if tokens[8] else 1.0
                            alt = float(tokens[9]) if tokens[9] else 0.0
                            self.samples.append({
                                "timestamp": default_ts,
                                "latitude": lat,
                                "longitude": lon,
                                "speed_mps": 0.0,
                                "altitude_m": alt,
                                "hdop": hdop
                            })
                            default_ts += 0.5
                    except ValueError:
                        pass
        self.samples.sort(key=lambda s: s["timestamp"])

    def _nmea_to_deg(self, coord_str: str, hemi: str) -> float:
        if not coord_str or not hemi:
            return 0.0
        val = float(coord_str)
        deg = math.floor(val / 100.0)
        minutes = val - (deg * 100.0)
        dec = deg + (minutes / 60.0)
        if hemi.upper() in ('S', 'W'):
            dec = -dec
        return dec

    def match_timestamp(self, ts: float, max_tolerance_s: float = 3.0) -> Tuple[Optional[Dict[str, Any]], float, str]:
        if not self.samples:
            return None, 0.0, "NONE"

        times = [s["timestamp"] for s in self.samples]
        idx = min(range(len(times)), key=lambda i: abs(times[i] - ts))
        closest = self.samples[idx]
        dt = abs(closest["timestamp"] - ts)

        if dt > max_tolerance_s:
            return None, dt * 1000.0, "NONE"

        quality = "POOR"
        if dt < 0.1:
            quality = "EXCELLENT"
        elif dt < 0.5:
            quality = "GOOD"
        elif dt < 1.5:
            quality = "FAIR"

        if idx > 0 and ts < closest["timestamp"]:
            prev_s = self.samples[idx - 1]
            span = closest["timestamp"] - prev_s["timestamp"]
            if span > 1e-4:
                alpha = (ts - prev_s["timestamp"]) / span
                interp_lat = prev_s["latitude"] + alpha * (closest["latitude"] - prev_s["latitude"])
                interp_lon = prev_s["longitude"] + alpha * (closest["longitude"] - prev_s["longitude"])
                sample = {
                    "timestamp": ts,
                    "latitude": interp_lat,
                    "longitude": interp_lon,
                    "speed_mps": prev_s["speed_mps"] + alpha * (closest["speed_mps"] - prev_s["speed_mps"]),
                    "altitude_m": closest["altitude_m"],
                    "hdop": closest["hdop"]
                }
                return sample, dt * 1000.0, quality
        elif idx < len(self.samples) - 1 and ts > closest["timestamp"]:
            next_s = self.samples[idx + 1]
            span = next_s["timestamp"] - closest["timestamp"]
            if span > 1e-4:
                alpha = (ts - closest["timestamp"]) / span
                interp_lat = closest["latitude"] + alpha * (next_s["latitude"] - closest["latitude"])
                interp_lon = closest["longitude"] + alpha * (next_s["longitude"] - closest["longitude"])
                sample = {
                    "timestamp": ts,
                    "latitude": interp_lat,
                    "longitude": interp_lon,
                    "speed_mps": closest["speed_mps"] + alpha * (next_s["speed_mps"] - closest["speed_mps"]),
                    "altitude_m": closest["altitude_m"],
                    "hdop": closest["hdop"]
                }
                return sample, dt * 1000.0, quality

        return closest, dt * 1000.0, quality


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    inter_x1 = max(box1[0], box2[0])
    inter_y1 = max(box1[1], box2[1])
    inter_x2 = min(box1[2], box2[2])
    inter_y2 = min(box1[3], box2[3])

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area1 = max(0.0, (box1[2] - box1[0]) * (box1[3] - box1[1]))
    area2 = max(0.0, (box2[2] - box2[0]) * (box2[3] - box2[1]))
    union_area = area1 + area2 - inter_area

    return inter_area / union_area if union_area > 1e-6 else 0.0


def calculate_centroid_distance_norm(box1: List[float], box2: List[float], w: float, h: float) -> float:
    c1x = (box1[0] + box1[2]) / (2.0 * w)
    c1y = (box1[1] + box1[3]) / (2.0 * h)
    c2x = (box2[0] + box2[2]) / (2.0 * w)
    c2y = (box2[1] + box2[3]) / (2.0 * h)
    return math.sqrt((c1x - c2x)**2 + (c1y - c2y)**2)


def verify_annotated_video(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Annotated video file does not exist: {path}")
    size = os.path.getsize(path)
    if size == 0:
        raise ValueError(f"Annotated video file is empty: {path}")
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Cannot decode generated annotated video: {path}")
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if frames <= 0 or fps <= 0:
        raise ValueError(f"Annotated video has invalid frame metadata: frames={frames}, fps={fps}")
    return {
        "path": path,
        "size_bytes": size,
        "frame_count": frames,
        "fps": round(fps, 2),
        "duration_s": round(frames / fps, 2) if fps > 0 else 0.0,
        "width": w,
        "height": h
    }

class ProductionTemporalTracker:
    """
    Temporal tracker using time gaps (dt <= 1.8s) and consecutive missed step counts
    to maintain tracks reliably across sampled video frames.
    """
    def __init__(self, min_iou: float = 0.20, max_dist_norm: float = 0.18, max_time_gap: float = 1.8, max_missed_steps: int = 3):
        self.min_iou = min_iou
        self.max_dist_norm = max_dist_norm
        self.max_time_gap = max_time_gap
        self.max_missed_steps = max_missed_steps
        self.tracks = []
        self.active_tracks = []
        self.next_track_id = 1

    def update(self, frame_idx: int, timestamp: float, detections: List[Dict[str, Any]],
               gps: Optional[Dict[str, Any]], sync_error_ms: float, sync_quality: str,
               img_w: float = 1280.0, img_h: float = 720.0):
        # 1. Age out inactive tracks based on time gap or missed analysis steps
        alive_tracks = []
        for t in self.active_tracks:
            dt = timestamp - t["last_timestamp"]
            t["missed_steps"] += 1
            if dt <= self.max_time_gap and t["missed_steps"] <= self.max_missed_steps:
                alive_tracks.append(t)
            else:
                t["is_active"] = False
        self.active_tracks = alive_tracks

        matched_track_ids = set()

        for det in detections:
            bbox = det["bbox"]
            cls_code = det["class_code"]
            conf = det["confidence"]

            best_match = None
            best_score = -1.0

            for t in self.active_tracks:
                if t["track_id"] in matched_track_ids or t["class_code"] != cls_code:
                    continue

                last_bbox = t["last_bbox"]
                iou = calculate_iou(bbox, last_bbox)
                dist = calculate_centroid_distance_norm(bbox, last_bbox, img_w, img_h)

                if iou >= self.min_iou:
                    score = 10.0 + iou
                elif dist <= self.max_dist_norm:
                    score = 5.0 + (1.0 - dist)
                else:
                    score = 0.0

                if score > 0.0 and score > best_score:
                    best_score = score
                    best_match = t

            obs = {
                "observation_id": f"OBS-{frame_idx:04d}-{len(best_match['observations']) if best_match else 0:02d}-{cls_code}",
                "frame_index": frame_idx,
                "timestamp_s": timestamp,
                "bbox": bbox,
                "confidence": conf,
                "latitude": gps["latitude"] if gps else None,
                "longitude": gps["longitude"] if gps else None
            }

            if best_match:
                matched_track_ids.add(best_match["track_id"])
                best_match["last_frame"] = frame_idx
                best_match["last_timestamp"] = timestamp
                best_match["missed_steps"] = 0
                best_match["observation_count"] += 1
                best_match["last_bbox"] = bbox
                best_match["observations"].append(obs)

                n = best_match["observation_count"]
                best_match["mean_confidence"] = ((best_match["mean_confidence"] * (n - 1)) + conf) / n
                if conf > best_match["max_confidence"]:
                    best_match["max_confidence"] = conf
                    best_match["best_bbox"] = bbox
                    if gps:
                        best_match["latitude"] = gps["latitude"]
                        best_match["longitude"] = gps["longitude"]
                        best_match["geotag_error_ms"] = sync_error_ms
                        best_match["sync_quality"] = sync_quality

                # Update verification state under Rule T1:
                det_vstate = det.get("verification_state", "STANDARD")
                if det_vstate == "STANDARD" or conf >= 0.20:
                    best_match["verification_state"] = "STANDARD"
                    best_match["verification_rule"] = "NONE"
                elif best_match.get("verification_state") == "BORDERLINE_PROVISIONAL":
                    # Persisted across >= 2 frames: promote to verified borderline
                    best_match["verification_state"] = "VERIFIED_BORDERLINE"
                    best_match["verification_rule"] = "RC2_RULE_T1"

                # Attach track reference to detection for selective secondary inference
                det["track_ref"] = best_match
                det["is_new_track"] = False
            else:
                track_id = f"RG-EVENT-{self.next_track_id:06d}"
                self.next_track_id += 1
                det_vstate = det.get("verification_state", "STANDARD")
                det_vrule = det.get("verification_rule", "NONE")
                new_track = {
                    "track_id": track_id,
                    "damage_class": det.get("damage_name") or det.get("class_code", cls_code),
                    "class_code": cls_code,
                    "first_frame": frame_idx,
                    "last_frame": frame_idx,
                    "first_timestamp": timestamp,
                    "last_timestamp": timestamp,
                    "observation_count": 1,
                    "missed_steps": 0,
                    "max_confidence": conf,
                    "mean_confidence": conf,
                    "best_bbox": bbox,
                    "last_bbox": bbox,
                    "peak_severity": 0.0,
                    "severity_category": "LOW",
                    "priority_category": "LOW",
                    "priority_string": "LOW",
                    "latitude": gps["latitude"] if gps else None,
                    "longitude": gps["longitude"] if gps else None,
                    "geotag_error_ms": sync_error_ms,
                    "sync_quality": sync_quality,
                    "observations": [obs],
                    "is_active": True,
                    "classification": None,
                    "segmentation": None,
                    "verification_state": det_vstate,
                    "verification_rule": det_vrule
                }
                self.tracks.append(new_track)
                self.active_tracks.append(new_track)
                matched_track_ids.add(track_id)
                det["track_ref"] = new_track
                det["is_new_track"] = True

    def finalize(self) -> List[Dict[str, Any]]:
        for t in self.active_tracks:
            t["is_active"] = False
        final_tracks = []
        for t in self.tracks:
            # Expire single-frame provisional flickers that never persisted >= 2 frames or >= 0.20
            if t.get("verification_state") == "BORDERLINE_PROVISIONAL":
                continue
            final_tracks.append(t)
        return final_tracks


def process_video_inspection(
    video_path: str,
    gps_path: Optional[str] = None,
    output_dir: str = "outputs/phase10b",
    analysis_fps: float = 2.0,
    conf_threshold: float = 0.20,
    session_id: Optional[str] = None,
    progress_callback: Optional[Callable] = None,
    routing_mode: str = "benchmark",
    enable_borderline_verification: bool = True
) -> Dict[str, Any]:
    os.makedirs(output_dir, exist_ok=True)
    models = RoadGuardModelManager.get_instance()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    duration_s = total_frames / video_fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Ensure OpenH264 DLL is discoverable by OpenCV in current working directory
    if PROJECT_ROOT not in os.environ.get("PATH", ""):
        os.environ["PATH"] = PROJECT_ROOT + os.pathsep + os.environ.get("PATH", "")

    # Frame sampling interval
    step = max(1, int(round(video_fps / analysis_fps)))
    sampled_frame_indices = list(range(0, total_frames, step))

    s_id = session_id or f"SES-VID-{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    print(f"[VideoProcessor] Video: {video_path} ({total_frames} frames, {duration_s:.1f}s @ {video_fps:.1f}fps)")
    print(f"[VideoProcessor] Sampling at {analysis_fps:.1f} FPS -> {len(sampled_frame_indices)} frames (step={step}, conf={conf_threshold}, borderline_verification={enable_borderline_verification})")

    gps_reader = GpsReader(gps_path)
    tracker = ProductionTemporalTracker()

    t_start = time.time()
    sampled_frame_data = {}
    total_raw_detections = 0
    secondary_inferences_performed = 0

    update_progress(s_id, 0, len(sampled_frame_indices), 0.0, 0, 0, "INITIALIZING")

    # ImageNet normalization constants for GoogLeNet & U-Net
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    det_run_conf = 0.15 if (enable_borderline_verification and conf_threshold >= 0.20) else conf_threshold

    for idx, f_idx in enumerate(sampled_frame_indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ret, frame = cap.read()
        if not ret:
            break

        timestamp_s = f_idx / video_fps

        # 1. Run E01 and E07-R1 YOLO Detectors in-memory with raw outputs for router
        e01_dets, out01_raw, e01_raw = run_yolo_detector(models.e01_session, frame, conf_threshold=det_run_conf, nms_iou=0.70)
        e07_dets, out07_raw, e07_raw = run_yolo_detector(models.e07_session, frame, conf_threshold=det_run_conf, nms_iou=0.70)

        # 2. Router evaluation (Exact C++ E08 formula: row 7 = D40 max confidence across all anchors)
        max_d40_e01 = float(np.max(out01_raw[7, :])) if out01_raw is not None else 0.0
        max_d40_e07 = float(np.max(out07_raw[7, :])) if out07_raw is not None else 0.0
        delta_d40 = max_d40_e07 - max_d40_e01

        if routing_mode == "fusion":
            # Production Fusion: fuse candidates from both specialists with class-aware NMS
            combined = e01_dets + e07_dets
            if len(combined) > 0:
                c_boxes = [d["bbox"] for d in combined]
                c_scores = [d["confidence"] for d in combined]
                c_classes = [d["class_id"] for d in combined]
                keep = class_aware_nms(c_boxes, c_scores, c_classes, iou_thresh=0.70)
                raw_active = [combined[k] for k in keep]
            else:
                raw_active = []
            selected_router = f"Fusion (ΔD40={delta_d40:.3f})"
        else:
            # Frozen E08 Benchmark Policy: if delta_d40 > 0.050 -> E07-R1; else E01
            if delta_d40 > 0.050:
                raw_active = e07_dets
                selected_router = f"E07-R1 (ΔD40={delta_d40:.3f})"
            else:
                raw_active = e01_dets
                selected_router = f"E01 (ΔD40={delta_d40:.3f})"

        # Partition detections into strong candidates and borderline D40 proposals
        strong_candidates = []
        borderline_proposals = []
        for d in raw_active:
            if d["confidence"] >= conf_threshold:
                d["verification_state"] = "STANDARD"
                d["verification_rule"] = "NONE"
                strong_candidates.append(d)
            elif enable_borderline_verification and d["confidence"] >= 0.15 and d.get("class_code") == "D40":
                borderline_proposals.append(d)

        # Consolidate strong candidates first
        strong_candidates = consolidate_duplicates_py(strong_candidates, containment_thresh=0.80, iou_thresh=0.60)

        # Rule T1 verification for borderline D40 proposals
        verified_borderlines = []
        for b_cand in borderline_proposals:
            b_box = b_cand["bbox"]
            # Deduplicate against strong candidates
            is_dup = False
            for s_cand in strong_candidates:
                s_box = s_cand["bbox"]
                ix1 = max(b_box[0], s_box[0])
                iy1 = max(b_box[1], s_box[1])
                ix2 = min(b_box[2], s_box[2])
                iy2 = min(b_box[3], s_box[3])
                iw = max(0.0, ix2 - ix1)
                ih = max(0.0, iy2 - iy1)
                inter = iw * ih
                b_area = max(1.0, (b_box[2] - b_box[0]) * (b_box[3] - b_box[1]))
                s_area = max(1.0, (s_box[2] - s_box[0]) * (s_box[3] - s_box[1]))
                union = b_area + s_area - inter
                iou = inter / union if union > 0.0 else 0.0

                if s_cand.get("class_code") != "D40":
                    if iou >= 0.75:
                        is_dup = True
                        break
                    continue

                if inter / b_area >= 0.70 or iou >= 0.50:
                    is_dup = True
                    break
            if is_dup:
                continue

            # Geometric plausibility filter
            if not evaluate_geometric_plausibility_py(b_box, width, height):
                continue

            # Crop ROI with 10% padding for GoogLeNet secondary verification
            bw = b_box[2] - b_box[0]
            bh = b_box[3] - b_box[1]
            pad_x = bw * 0.10
            pad_y = bh * 0.10
            cx1 = max(0, int(b_box[0] - pad_x))
            cy1 = max(0, int(b_box[1] - pad_y))
            cx2 = min(width, int(b_box[2] + pad_x))
            cy2 = min(height, int(b_box[3] + pad_y))
            crop = frame[cy1:cy2, cx1:cx2]
            if crop.size == 0:
                continue

            c_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            c_res = cv2.resize(c_rgb, (224, 224)).astype(np.float32) / 255.0
            c_norm = (c_res - mean) / std
            c_tensor = np.transpose(c_norm, (2, 0, 1))[np.newaxis, ...]
            cls_in = models.cls_session.get_inputs()[0].name
            cls_out = models.cls_session.run(None, {cls_in: c_tensor})[0][0]
            probs = np.exp(cls_out - np.max(cls_out)) / np.sum(np.exp(cls_out - np.max(cls_out)))
            pred_idx = int(np.argmax(probs))
            pred_code = models.class_names[pred_idx]
            p_d40 = float(probs[3])

            if pred_code == "D40" and p_d40 >= 0.50:
                b_cand["verification_state"] = "BORDERLINE_PROVISIONAL"
                b_cand["verification_rule"] = "RC2_RULE_T1"
                b_cand["classifier_confidence"] = float(probs[pred_idx])
                verified_borderlines.append(b_cand)

        active_detections = strong_candidates + verified_borderlines
        active_detections = consolidate_duplicates_py(active_detections, containment_thresh=0.80, iou_thresh=0.60)

        total_raw_detections += len(active_detections)

        # 3. Synchronize GPS
        gps_match, sync_err_ms, sync_qual = gps_reader.match_timestamp(timestamp_s)

        # 4. Multi-frame Tracking
        tracker.update(
            frame_idx=f_idx,
            timestamp=timestamp_s,
            detections=active_detections,
            gps=gps_match,
            sync_error_ms=sync_err_ms,
            sync_quality=sync_qual,
            img_w=width,
            img_h=height
        )

        # 5. Detection-First Selective Secondary Inference
        # Only evaluate GoogLeNet & U-Net on NEW tracks or tracks needing keyframe refresh
        rois_to_infer = []
        roi_targets = []

        for det in active_detections:
            track = det["track_ref"]
            needs_eval = det["is_new_track"] or (track["classification"] is None) or (det["confidence"] > track["max_confidence"] + 0.05)

            if needs_eval:
                b = det["bbox"]
                # 10% padding
                bw = b[2] - b[0]
                bh = b[3] - b[1]
                pad_x = bw * 0.10
                pad_y = bh * 0.10
                crop_x1 = max(0, int(b[0] - pad_x))
                crop_y1 = max(0, int(b[1] - pad_y))
                crop_x2 = min(width, int(b[2] + pad_x))
                crop_y2 = min(height, int(b[3] + pad_y))

                crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                if crop.size > 0:
                    rois_to_infer.append(crop)
                    roi_targets.append(track)

        if rois_to_infer:
            secondary_inferences_performed += len(rois_to_infer)
            # Batch GoogLeNet inference: [N, 3, 224, 224]
            cls_batch = []
            for crop in rois_to_infer:
                c_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                c_res = cv2.resize(c_rgb, (224, 224)).astype(np.float32) / 255.0
                c_norm = (c_res - mean) / std
                cls_batch.append(np.transpose(c_norm, (2, 0, 1)))
            cls_tensor = np.stack(cls_batch, axis=0)
            cls_in_name = models.cls_session.get_inputs()[0].name
            cls_preds = models.cls_session.run(None, {cls_in_name: cls_tensor})[0]

            # Determine GoogLeNet class predictions first
            predicted_classes = []
            for i in range(len(roi_targets)):
                logits = cls_preds[i]
                probs = np.exp(logits - np.max(logits)) / np.sum(np.exp(logits - np.max(logits)))
                pred_cls_idx = int(np.argmax(probs))
                cls_conf = float(probs[pred_cls_idx])
                cls_code = models.class_names[pred_cls_idx]
                cls_name = models.cls_name_map.get(cls_code, cls_code)
                predicted_classes.append((cls_code, cls_name, cls_conf))

            # Selective U-Net inference:
            # Scientific boundary & latency optimization:
            # U-Net is trained on DeepCrack linear cracks, NOT 3D pothole cavities.
            # Only run U-Net on cracks (D00, D10, D20). Skip U-Net completely for D40 Pothole!
            crack_indices = [i for i, (code, _, _) in enumerate(predicted_classes) if code != "D40"]
            crack_seg_results = {}

            if crack_indices:
                seg_batch = []
                for idx in crack_indices:
                    crop = rois_to_infer[idx]
                    s_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    s_res = cv2.resize(s_rgb, (544, 384)).astype(np.float32) / 255.0
                    s_norm = (s_res - mean) / std
                    seg_batch.append(np.transpose(s_norm, (2, 0, 1)))
                seg_tensor = np.stack(seg_batch, axis=0)
                seg_in_name = models.seg_session.get_inputs()[0].name
                seg_preds = models.seg_session.run(None, {seg_in_name: seg_tensor})[0]

                for k, idx in enumerate(crack_indices):
                    seg_logits = seg_preds[k, 0]
                    seg_probs = 1.0 / (1.0 + np.exp(-seg_logits))
                    mask = (seg_probs >= 0.50).astype(np.uint8)
                    affected_px = int(np.sum(mask))
                    total_px = mask.size
                    if affected_px == 0:
                        affected_ratio = 0.0
                        seg_status = "EMPTY_MASK"
                    else:
                        affected_ratio = float(affected_px / total_px)
                        seg_status = "VALID"
                    crack_seg_results[idx] = {
                        "affected_pixels": affected_px,
                        "affected_area_ratio": round(affected_ratio, 4),
                        "status": seg_status
                    }

            # Distribute secondary outputs to tracks
            for i, track in enumerate(roi_targets):
                cls_code, cls_name, cls_conf = predicted_classes[i]

                # Authoritative class assignment from GoogLeNet
                track["class_code"] = cls_code
                track["damage_class"] = cls_name
                track["final_confidence"] = cls_conf

                track["classification"] = {
                    "class_code": cls_code,
                    "damage_name": cls_name,
                    "confidence": cls_conf
                }

                if cls_code == "D40":
                    track["segmentation"] = {
                        "affected_pixels": 0,
                        "affected_area_ratio": 0.0,
                        "status": "NOT_APPLICABLE_POTHOLE",
                        "notes": "DeepCrack crack segmentation not applicable for 3D pothole structural cavity; geometric footprint proxy used"
                    }
                else:
                    track["segmentation"] = crack_seg_results.get(i, {
                        "affected_pixels": 0,
                        "affected_area_ratio": 0.0,
                        "status": "EMPTY_MASK"
                    })

        # 6. Update track severity and priority
        for det in active_detections:
            track = det["track_ref"]
            area_ratio = track["segmentation"]["affected_area_ratio"] if track["segmentation"] else 0.0
            seg_status = track["segmentation"]["status"] if track["segmentation"] else "VALID"
            conf = track.get("final_confidence", det["confidence"])
            sev, prio = evaluate_severity_and_priority(
                track["class_code"],
                conf,
                det["bbox"],
                width,
                height,
                area_ratio,
                seg_status
            )
            if sev["score"] > track["peak_severity"]:
                track["peak_severity"] = sev["score"]
                track["severity_category"] = sev["category"]
            prio_order = {"CRITICAL": 3, "HIGH": 2, "MEDIUM": 1, "LOW": 0}
            if prio_order.get(prio["category"], 0) >= prio_order.get(track["priority_category"], 0):
                track["priority_category"] = prio["category"]
                track["priority_string"] = prio["category"]

        sampled_frame_data[f_idx] = {
            "timestamp": timestamp_s,
            "detections": active_detections,
            "gps": gps_match,
            "router": selected_router
        }

        # Update progress with real phase and frame counters
        elapsed = time.time() - t_start
        update_progress(
            s_id,
            current_frame=idx + 1,
            total_frames=len(sampled_frame_indices),
            elapsed_s=elapsed,
            defects_count=total_raw_detections,
            unique_events=len(tracker.tracks),
            status="PROCESSING",
            phase="ANALYZING_FRAMES",
            current_operation=f"Analyzing frame {idx+1}/{len(sampled_frame_indices)}",
            current_source_frame=f_idx
        )
        if progress_callback:
            progress_callback(s_id, idx + 1, len(sampled_frame_indices))

    update_progress(
        s_id,
        len(sampled_frame_indices),
        len(sampled_frame_indices),
        time.time() - t_start,
        total_raw_detections,
        len(tracker.tracks),
        status="PROCESSING",
        phase="TRACKING",
        current_operation="Associating multi-frame tracks"
    )

    unique_tracks = tracker.finalize()
    cap.release()

    inference_duration_s = time.time() - t_start
    print(f"[VideoProcessor] Video analysis completed in {inference_duration_s:.2f}s.")
    print(f"[VideoProcessor] Total raw detections: {total_raw_detections}, Unique events: {len(unique_tracks)}")
    print(f"[VideoProcessor] Secondary inferences saved by temporal reuse: {total_raw_detections - secondary_inferences_performed} ({secondary_inferences_performed} performed vs {total_raw_detections} raw).")

    # 7. Render Annotated Video with Browser-Compatible H.264 Encoder
    update_progress(
        s_id,
        len(sampled_frame_indices),
        len(sampled_frame_indices),
        time.time() - t_start,
        total_raw_detections,
        len(tracker.tracks),
        status="PROCESSING",
        phase="ENCODING_VIDEO",
        current_operation="Encoding annotated stream (H.264 / avc1)"
    )

    cap = cv2.VideoCapture(video_path)
    annotated_video_path = os.path.join(output_dir, f"annotated_{os.path.basename(video_path)}")

    # Prefer modern H.264 / AVC1 for universal browser playback; fallback to mp4v if needed
    codec_tag = "avc1"
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(annotated_video_path, fourcc, video_fps, (width, height))
    if not out.isOpened():
        codec_tag = "H264"
        fourcc = cv2.VideoWriter_fourcc(*'H264')
        out = cv2.VideoWriter(annotated_video_path, fourcc, video_fps, (width, height))
    if not out.isOpened():
        codec_tag = "mp4v"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(annotated_video_path, fourcc, video_fps, (width, height))

    curr_frame_idx = 0
    frame_to_tracks = {}
    for track in unique_tracks:
        for obs in track["observations"]:
            f_idx = obs["frame_index"]
            if f_idx not in frame_to_tracks:
                frame_to_tracks[f_idx] = []
            frame_to_tracks[f_idx].append((track, obs))

    class_colors = {
        "D00": (255, 140, 0),
        "D10": (255, 215, 0),
        "D20": (0, 165, 255),
        "D40": (50, 50, 240)
    }

    priority_colors = {
        "CRITICAL": (30, 30, 220),   # Red BGR
        "HIGH": (0, 140, 255),       # Orange BGR
        "MEDIUM": (0, 215, 255),     # Amber BGR
        "LOW": (240, 140, 0)         # Blue BGR
    }
    short_names = {
        "D00": "Longitudinal",
        "D10": "Transverse",
        "D20": "Alligator",
        "D40": "Pothole"
    }

    last_active_overlays = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        ts = curr_frame_idx / video_fps

        if curr_frame_idx in frame_to_tracks:
            last_active_overlays = frame_to_tracks[curr_frame_idx]
        elif curr_frame_idx % step == 0:
            last_active_overlays = []

        for track, obs in last_active_overlays:
            b = obs["bbox"]
            cls_code = track["class_code"]
            prio_cat = track.get("priority_string", "LOW")
            color = priority_colors.get(prio_cat, (240, 140, 0))
            x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            t_num = track["track_id"].split("-")[-1].lstrip("0") or "1"
            s_name = short_names.get(cls_code, cls_code)
            conf_pct = int(round(obs["confidence"] * 100))
            sev_val = track.get("peak_severity", 0.0)
            v_tag = "[V] " if track.get("verification_state") == "VERIFIED_BORDERLINE" else ""
            label = f"#{t_num} {v_tag}{cls_code} {s_name} | {conf_pct}% | Sev {sev_val:.1f} | {prio_cat}"

            t_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            tw, th = t_size[0], t_size[1]
            pad = 3
            box_h = th + pad * 2 + 2

            by1 = y1 - box_h if (y1 - box_h) >= 42 else y1
            by2 = by1 + box_h
            bx1 = max(0, min(x1, width - tw - pad * 2 - 4))
            bx2 = min(width, bx1 + tw + pad * 2 + 4)

            cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, -1)
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (20, 20, 20), 1)

            text_color = (0, 0, 0) if prio_cat in ("HIGH", "MEDIUM") else (255, 255, 255)
            cv2.putText(frame, label, (bx1 + pad + 2, by1 + th + pad), cv2.FONT_HERSHEY_SIMPLEX, 0.42, text_color, 1, cv2.LINE_AA)

        # Municipal Telemetry HUD Banner
        hud_bg = frame[:40, :].copy()
        cv2.rectangle(frame, (0, 0), (width, 40), (20, 20, 20), -1)
        cv2.addWeighted(hud_bg, 0.3, frame[:40, :], 0.7, 0, frame[:40, :])

        gps_info, _, _ = gps_reader.match_timestamp(ts)
        gps_str = f"GPS: {gps_info['latitude']:.5f}, {gps_info['longitude']:.5f}" if gps_info else "GPS: OPTIONAL / NONE"
        hud_text = f"ROADGUARD INSPECTION | T={ts:04.2f}s | {gps_str} | UNIQUE DEFECTS: {len(unique_tracks)}"
        cv2.putText(frame, hud_text, (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        out.write(frame)
        curr_frame_idx += 1

    cap.release()
    out.release()

    # Programmatic verification of the generated video
    video_meta = verify_annotated_video(annotated_video_path)
    video_meta["codec"] = codec_tag
    print(f"[VideoProcessor] Verified annotated video: {annotated_video_path} ({video_meta['frame_count']} frames, {video_meta['duration_s']}s, codec={codec_tag}, size={video_meta['size_bytes']} bytes)")

    # 8. Persist to SQLite
    created_at = datetime.utcnow().isoformat() + "Z"

    crit_count = sum(1 for t in unique_tracks if t["priority_string"] == "CRITICAL")
    high_count = sum(1 for t in unique_tracks if t["priority_string"] == "HIGH")
    med_count = sum(1 for t in unique_tracks if t["priority_string"] == "MEDIUM")
    low_count = sum(1 for t in unique_tracks if t["priority_string"] == "LOW")
    avg_sev = float(np.mean([t["peak_severity"] for t in unique_tracks])) if unique_tracks else 0.0

    json_report_path = os.path.join(output_dir, f"{s_id}_report.json")
    csv_report_path = os.path.join(output_dir, f"{s_id}_work_orders.csv")

    session_record = {
        "session_id": s_id,
        "created_at": created_at,
        "media_type": "video",
        "media_name": os.path.basename(video_path),
        "media_path": video_path,
        "telemetry_path": gps_path,
        "total_frames": total_frames,
        "sampled_frames": len(sampled_frame_indices),
        "duration_seconds": round(duration_s, 2),
        "total_raw_detections": total_raw_detections,
        "unique_defects": len(unique_tracks),
        "critical_count": crit_count,
        "high_count": high_count,
        "medium_count": med_count,
        "low_count": low_count,
        "avg_severity": round(avg_sev, 2),
        "status": "COMPLETED",
        "annotated_path": annotated_video_path,
        "json_report_path": json_report_path,
        "csv_report_path": csv_report_path
    }
    insert_session(session_record)

    all_db_observations = []
    db_events = []
    for t in unique_tracks:
        event_record = {
            "event_id": t["track_id"],
            "session_id": s_id,
            "damage_class": t["damage_class"],
            "class_code": t["class_code"],
            "first_frame": t["first_frame"],
            "last_frame": t["last_frame"],
            "first_timestamp": round(t["first_timestamp"], 3),
            "last_timestamp": round(t["last_timestamp"], 3),
            "observation_count": t["observation_count"],
            "max_confidence": round(t["max_confidence"], 4),
            "mean_confidence": round(t["mean_confidence"], 4),
            "bbox_xmin": round(t["best_bbox"][0], 2),
            "bbox_ymin": round(t["best_bbox"][1], 2),
            "bbox_xmax": round(t["best_bbox"][2], 2),
            "bbox_ymax": round(t["best_bbox"][3], 2),
            "peak_severity": round(t["peak_severity"], 2),
            "severity_category": t["severity_category"],
            "priority_category": t["priority_category"],
            "priority_string": t["priority_string"],
            "latitude": t["latitude"],
            "longitude": t["longitude"],
            "geotag_error_ms": t["geotag_error_ms"],
            "sync_quality": t["sync_quality"],
            "work_order_status": "PENDING",
            "verification_state": t.get("verification_state", "STANDARD"),
            "verification_rule": t.get("verification_rule", "NONE"),
            "created_at": created_at
        }
        insert_damage_event(event_record)
        db_events.append(event_record)

        for obs in t["observations"]:
            all_db_observations.append({
                "observation_id": obs["observation_id"],
                "event_id": t["track_id"],
                "session_id": s_id,
                "frame_index": obs["frame_index"],
                "timestamp_s": round(obs["timestamp_s"], 3),
                "bbox_xmin": round(obs["bbox"][0], 2),
                "bbox_ymin": round(obs["bbox"][1], 2),
                "bbox_xmax": round(obs["bbox"][2], 2),
                "bbox_ymax": round(obs["bbox"][3], 2),
                "confidence": round(obs["confidence"], 4),
                "latitude": obs["latitude"],
                "longitude": obs["longitude"]
            })

    insert_observations(all_db_observations)

    # Export JSON and CSV
    with open(json_report_path, "w", encoding="utf-8") as jf:
        json.dump({
            "session": session_record,
            "unique_events": db_events,
            "timing": {
                "inference_duration_s": round(inference_duration_s, 2),
                "effective_analysis_fps": round(len(sampled_frame_indices) / inference_duration_s, 2)
            }
        }, jf, indent=2)

    with open(csv_report_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow(["event_id", "session_id", "class_code", "damage_class", "peak_severity", "priority", "observations", "max_confidence", "latitude", "longitude", "verification_state", "verification_rule"])
        for e in db_events:
            writer.writerow([e["event_id"], e["session_id"], e["class_code"], e["damage_class"], e["peak_severity"], e["priority_string"], e["observation_count"], e["max_confidence"], e["latitude"], e["longitude"], e.get("verification_state", "STANDARD"), e.get("verification_rule", "NONE")])

    total_time = time.time() - t_start
    update_progress(
        s_id,
        len(sampled_frame_indices),
        len(sampled_frame_indices),
        total_time,
        total_raw_detections,
        len(unique_tracks),
        status="COMPLETED",
        phase="COMPLETE",
        current_operation="Analysis complete",
        current_source_frame=total_frames
    )

    rel_video_url = f"/outputs/dashboard_videos/{s_id}/{os.path.basename(annotated_video_path)}"
    session_record["annotated_video_url"] = rel_video_url
    session_record["annotated_path"] = rel_video_url

    ret_payload = {
        "session": session_record,
        "annotated_video_url": rel_video_url,
        "video_metadata": video_meta,
        "damage_events": db_events,
        "timing": {
            "inference_duration_s": round(inference_duration_s, 2),
            "total_processing_s": round(total_time, 2),
            "effective_fps": round(len(sampled_frame_indices) / inference_duration_s, 2)
        }
    }
    set_progress_result(s_id, ret_payload)
    return ret_payload


def process_image_inspection(
    image_path: str,
    output_dir: str,
    conf_threshold: float = 0.20,
    enable_borderline_verification: bool = True
) -> Dict[str, Any]:
    """
    Python ONNX Runtime image inspection fallback matching the C++ RoadGuard pipeline:
    E08 Dual-Specialist Router -> Borderline D40 Rule B -> Duplicate Consolidation ->
    GoogLeNet Secondary Classification -> Selective U-Net Segmentation (cracks only) ->
    Severity & Urgency Scoring -> Annotated JPEG + JSON + CSV export.
    """
    os.makedirs(output_dir, exist_ok=True)
    t_start = time.time()
    models = RoadGuardModelManager.get_instance()

    frame = cv2.imread(image_path)
    if frame is None:
        raise ValueError(f"Cannot read image file: {image_path}")
    height, width = frame.shape[:2]

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    det_run_conf = 0.15 if (enable_borderline_verification and conf_threshold >= 0.20) else conf_threshold
    e01_dets, out01_raw, _ = run_yolo_detector(models.e01_session, frame, conf_threshold=det_run_conf, nms_iou=0.70)
    e07_dets, out07_raw, _ = run_yolo_detector(models.e07_session, frame, conf_threshold=det_run_conf, nms_iou=0.70)

    max_d40_e01 = float(np.max(out01_raw[7, :])) if out01_raw is not None else 0.0
    max_d40_e07 = float(np.max(out07_raw[7, :])) if out07_raw is not None else 0.0
    delta_d40 = max_d40_e07 - max_d40_e01

    if delta_d40 > 0.050:
        raw_active = e07_dets
        selected_router = "E07-R1"
    else:
        raw_active = e01_dets
        selected_router = "E01"

    strong_candidates = []
    borderline_proposals = []
    for d in raw_active:
        if d["confidence"] >= conf_threshold:
            d["verification_state"] = "STANDARD"
            d["verification_rule"] = "NONE"
            strong_candidates.append(d)
        elif enable_borderline_verification and d["confidence"] >= 0.15 and d.get("class_code") == "D40":
            borderline_proposals.append(d)

    strong_candidates = consolidate_duplicates_py(strong_candidates, containment_thresh=0.80, iou_thresh=0.60)

    verified_borderlines = []
    for b_cand in borderline_proposals:
        b_box = b_cand["bbox"]
        is_dup = False
        for s_cand in strong_candidates:
            s_box = s_cand["bbox"]
            ix1 = max(b_box[0], s_box[0])
            iy1 = max(b_box[1], s_box[1])
            ix2 = min(b_box[2], s_box[2])
            iy2 = min(b_box[3], s_box[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            b_area = max(1.0, (b_box[2] - b_box[0]) * (b_box[3] - b_box[1]))
            s_area = max(1.0, (s_box[2] - s_box[0]) * (s_box[3] - s_box[1]))
            union = b_area + s_area - inter
            iou = inter / union if union > 0.0 else 0.0
            if s_cand.get("class_code") != "D40":
                if iou >= 0.75:
                    is_dup = True
                    break
                continue
            if inter / b_area >= 0.70 or iou >= 0.50:
                is_dup = True
                break
        if is_dup or not evaluate_geometric_plausibility_py(b_box, width, height):
            continue

        bw = b_box[2] - b_box[0]
        bh = b_box[3] - b_box[1]
        cx1 = max(0, int(b_box[0] - bw * 0.10))
        cy1 = max(0, int(b_box[1] - bh * 0.10))
        cx2 = min(width, int(b_box[2] + bw * 0.10))
        cy2 = min(height, int(b_box[3] + bh * 0.10))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue

        c_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        c_res = cv2.resize(c_rgb, (224, 224)).astype(np.float32) / 255.0
        c_norm = (c_res - mean) / std
        c_tensor = np.transpose(c_norm, (2, 0, 1))[np.newaxis, ...]
        cls_in = models.cls_session.get_inputs()[0].name
        cls_out = models.cls_session.run(None, {cls_in: c_tensor})[0][0]
        probs = np.exp(cls_out - np.max(cls_out)) / np.sum(np.exp(cls_out - np.max(cls_out)))
        pred_idx = int(np.argmax(probs))
        if models.class_names[pred_idx] == "D40" and float(probs[3]) >= 0.50:
            b_cand["verification_state"] = "VERIFIED_BORDERLINE"
            b_cand["verification_rule"] = "RC2_RULE_B"
            verified_borderlines.append(b_cand)

    active_detections = consolidate_duplicates_py(
        strong_candidates + verified_borderlines, containment_thresh=0.80, iou_thresh=0.60
    )

    events = []
    annotated = frame.copy()
    priority_colors = {
        "CRITICAL": (30, 30, 220),
        "HIGH": (0, 140, 255),
        "MEDIUM": (0, 215, 255),
        "LOW": (240, 140, 0)
    }

    for idx, det in enumerate(active_detections):
        b = det["bbox"]
        bw = b[2] - b[0]
        bh = b[3] - b[1]
        cx1 = max(0, int(b[0] - bw * 0.10))
        cy1 = max(0, int(b[1] - bh * 0.10))
        cx2 = min(width, int(b[2] + bw * 0.10))
        cy2 = min(height, int(b[3] + bh * 0.10))
        crop = frame[cy1:cy2, cx1:cx2]

        cls_code = det["class_code"]
        cls_name = models.cls_name_map.get(cls_code, cls_code)
        if crop.size > 0:
            c_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            c_res = cv2.resize(c_rgb, (224, 224)).astype(np.float32) / 255.0
            c_norm = (c_res - mean) / std
            c_tensor = np.transpose(c_norm, (2, 0, 1))[np.newaxis, ...]
            cls_in = models.cls_session.get_inputs()[0].name
            cls_out = models.cls_session.run(None, {cls_in: c_tensor})[0][0]
            probs = np.exp(cls_out - np.max(cls_out)) / np.sum(np.exp(cls_out - np.max(cls_out)))
            pred_idx = int(np.argmax(probs))
            cls_code = models.class_names[pred_idx]
            cls_name = models.cls_name_map.get(cls_code, cls_code)

        if cls_code == "D40":
            area_ratio = 0.0
            seg_status = "NOT_APPLICABLE_POTHOLE"
            affected_px = 0
        elif crop.size > 0:
            s_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            s_res = cv2.resize(s_rgb, (544, 384)).astype(np.float32) / 255.0
            s_norm = (s_res - mean) / std
            s_tensor = np.transpose(s_norm, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
            seg_in = models.seg_session.get_inputs()[0].name
            seg_logits = models.seg_session.run(None, {seg_in: s_tensor})[0][0, 0]
            seg_probs = 1.0 / (1.0 + np.exp(-seg_logits))
            mask = (seg_probs >= 0.50).astype(np.uint8)
            affected_px = int(np.sum(mask))
            if affected_px == 0:
                area_ratio = 0.0
                seg_status = "EMPTY_MASK"
            else:
                area_ratio = float(affected_px / mask.size)
                seg_status = "VALID"
        else:
            area_ratio = 0.0
            seg_status = "EMPTY_MASK"
            affected_px = 0

        sev, prio = evaluate_severity_and_priority(
            cls_code, det["confidence"], b, width, height, area_ratio, seg_status
        )

        ev_obj = {
            "damage_class": cls_code,
            "damage_name": cls_name,
            "confidence": round(det["confidence"], 4),
            "bounding_box": {
                "x_min": round(b[0], 2),
                "y_min": round(b[1], 2),
                "x_max": round(b[2], 2),
                "y_max": round(b[3], 2)
            },
            "severity": sev,
            "maintenance_priority": prio,
            "segmentation": {
                "affected_pixels": affected_px,
                "affected_area_ratio": round(area_ratio, 4),
                "status": seg_status
            },
            "verification": {
                "state": det.get("verification_state", "STANDARD"),
                "rule": det.get("verification_rule", "NONE")
            }
        }
        events.append(ev_obj)

        color = priority_colors.get(prio["category"], (240, 140, 0))
        x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        v_tag = "[V] " if ev_obj["verification"]["state"] == "VERIFIED_BORDERLINE" else ""
        label = f"#{idx+1} {v_tag}{cls_code} {int(round(det['confidence']*100))}% | Sev {sev['score']:.1f} | {prio['category']}"
        t_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        by1 = max(0, y1 - t_size[1] - 8)
        cv2.rectangle(annotated, (x1, by1), (min(width, x1 + t_size[0] + 8), by1 + t_size[1] + 8), color, -1)
        txt_col = (0, 0, 0) if prio["category"] in ("HIGH", "MEDIUM") else (255, 255, 255)
        cv2.putText(annotated, label, (x1 + 4, by1 + t_size[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, txt_col, 1, cv2.LINE_AA)

    base_name = os.path.splitext(os.path.basename(image_path))[0]
    annotated_path = os.path.join(output_dir, f"{base_name}_annotated.jpg")
    json_path = os.path.join(output_dir, f"{base_name}_report.json")
    csv_path = os.path.join(output_dir, f"{base_name}_work_order.csv")

    cv2.imwrite(annotated_path, annotated)

    avg_sev = float(np.mean([e["severity"]["score"] for e in events])) if events else 0.0
    elapsed_ms = round((time.time() - t_start) * 1000.0, 2)
    report = {
        "image_width": width,
        "image_height": height,
        "router": {"selected_specialist": selected_router, "delta_d40": round(delta_d40, 4)},
        "timing": {"total_ms": elapsed_ms},
        "summary": {"total_events": len(events), "average_severity_score": round(avg_sev, 2)},
        "events": events
    }
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump(report, jf, indent=2)

    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.writer(cf)
        writer.writerow(["index", "class_code", "damage_name", "confidence", "severity", "priority", "verification_state"])
        for i, e in enumerate(events):
            writer.writerow([i + 1, e["damage_class"], e["damage_name"], e["confidence"], e["severity"]["score"], e["maintenance_priority"]["category"], e["verification"]["state"]])

    return report
