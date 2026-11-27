"""
RoadGuard Local Dashboard API Bridge (FastAPI).
Connects the web-based municipal dashboard to the C++ RoadGuard backend,
SQLite persistence, and inspection artifacts without reimplementing inference.
"""

import os
import sys
import shutil
import tempfile
import threading
import subprocess
from datetime import datetime
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# Ensure project root is in path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.dashboard.database import (
    init_db, get_all_sessions, get_session_by_id,
    get_all_damage_events, get_events_for_session,
    get_gps_track, update_work_order_status, get_statistics,
    insert_session, insert_damage_event, insert_observations
)
from scripts.video_processor import (
    process_video_inspection, process_image_inspection, find_roadguard_binary, get_progress,
    init_progress, set_progress_result, set_progress_error
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield

app = FastAPI(
    title="RoadGuard Municipal Inspection API",
    description="Bridge connecting modern municipal dashboard with C++20 RoadGuard assessment engine.",
    version="0.2.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# Mount outputs for direct annotated image / video serving
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
def read_root():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "RoadGuard Dashboard API Active. Please deploy static/index.html"}

@app.get("/api/health")
def health_check():
    try:
        bin_path = find_roadguard_binary()
        bin_status = "ACTIVE"
    except FileNotFoundError:
        bin_path = "NOT_FOUND"
        bin_status = "UNAVAILABLE"

    return {
        "status": "HEALTHY",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "system": "RoadGuard Pavement Assessment System",
        "version": "0.2.0",
        "cpp_backend": {
            "binary_path": bin_path,
            "status": bin_status
        },
        "models": {
            "detection": "RoadGuard-E08 (E01 + E07-R1 Router Policy)",
            "classification": "P23-CLS-02 GoogLeNet (ONNX)",
            "segmentation": "P23-SEG-01 U-Net (ONNX)"
        },
        "governance": {
            "lstm_boundary": "Historical longitudinal sequence required; video frames strictly isolated",
            "vae_boundary": "Augmentation research only; isolated from production inference"
        }
    }

@app.get("/api/statistics")
def api_statistics():
    return get_statistics()

@app.get("/api/sessions")
def api_sessions(limit: int = 50):
    return get_all_sessions(limit=limit)

@app.get("/api/sessions/{session_id}")
def api_session_detail(session_id: str):
    sess = get_session_by_id(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found")
    events = get_events_for_session(session_id)
    gps = get_gps_track(session_id)
    return {
        "session": sess,
        "damage_events": events,
        "gps_track": gps
    }

@app.get("/api/events")
def api_damage_events(limit: int = 100):
    return get_all_damage_events(limit=limit)

@app.post("/api/events/{event_id}/status")
def api_update_work_order(event_id: str, status: str = Form(...)):
    valid_statuses = ["PENDING", "SCHEDULED", "DISPATCHED", "COMPLETED"]
    if status.upper() not in valid_statuses:
        raise HTTPException(status_code=400, detail=f"Status must be one of {valid_statuses}")
    update_work_order_status(event_id, status.upper())
    return {"event_id": event_id, "new_status": status.upper()}

@app.post("/api/analyze/image")
async def api_analyze_image(
    file: UploadFile = File(...),
    conf_threshold: float = Form(0.25),
    latitude: Optional[float] = Form(None),
    longitude: Optional[float] = Form(None)
):
    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_id = f"SES-IMG-{timestamp_tag}"
    out_dir = os.path.join(OUTPUTS_DIR, "dashboard_images", session_id)
    os.makedirs(out_dir, exist_ok=True)

    input_path = os.path.join(out_dir, file.filename)
    with open(input_path, "wb") as f:
        f.write(await file.read())

    try:
        binary_path = find_roadguard_binary()
        cmd = [
            binary_path, "analyze", input_path,
            "--output", out_dir,
            "--conf", str(conf_threshold)
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if res.returncode != 0:
            raise HTTPException(status_code=500, detail=f"C++ Pipeline failed: {res.stderr}")
    except FileNotFoundError:
        process_image_inspection(
            image_path=input_path,
            output_dir=out_dir,
            conf_threshold=conf_threshold
        )

    base_name = os.path.splitext(file.filename)[0]
    json_path = os.path.join(out_dir, f"{base_name}_report.json")
    csv_path = os.path.join(out_dir, f"{base_name}_work_order.csv")
    annotated_path = os.path.join(out_dir, f"{base_name}_annotated.jpg")

    if not os.path.exists(json_path):
        raise HTTPException(status_code=500, detail="Report JSON was not generated by backend.")

    import json
    with open(json_path, "r", encoding="utf-8") as jf:
        report = json.load(jf)

    # Persist into SQLite
    events = report.get("events", []) or report.get("damage_events", [])
    crit = sum(1 for e in events if (e.get("maintenance_priority", {}).get("category") or e.get("maintenance_priority", {}).get("category_string")) == "CRITICAL")
    high = sum(1 for e in events if (e.get("maintenance_priority", {}).get("category") or e.get("maintenance_priority", {}).get("category_string")) == "HIGH")
    med = sum(1 for e in events if (e.get("maintenance_priority", {}).get("category") or e.get("maintenance_priority", {}).get("category_string")) == "MEDIUM")
    low = sum(1 for e in events if (e.get("maintenance_priority", {}).get("category") or e.get("maintenance_priority", {}).get("category_string")) == "LOW")
    avg_sev = report.get("summary", {}).get("average_severity_score", 0.0)

    # Relative paths for web serving
    rel_annotated = f"/outputs/dashboard_images/{session_id}/{base_name}_annotated.jpg"
    rel_json = f"/outputs/dashboard_images/{session_id}/{base_name}_report.json"
    rel_csv = f"/outputs/dashboard_images/{session_id}/{base_name}_work_order.csv"

    now_iso = datetime.utcnow().isoformat() + "Z"
    sess_record = {
        "session_id": session_id,
        "created_at": now_iso,
        "media_type": "image",
        "media_name": file.filename,
        "media_path": input_path,
        "telemetry_path": None,
        "total_frames": 1,
        "sampled_frames": 1,
        "duration_seconds": 0.0,
        "total_raw_detections": len(events),
        "unique_defects": len(events),
        "critical_count": crit,
        "high_count": high,
        "medium_count": med,
        "low_count": low,
        "avg_severity": round(avg_sev, 2),
        "status": "COMPLETED",
        "annotated_path": rel_annotated,
        "json_report_path": rel_json,
        "csv_report_path": rel_csv
    }
    insert_session(sess_record)

    db_events = []
    db_obs = []
    for idx, ev in enumerate(events):
        ev_id = f"RG-EVT-{session_id[-6:]}-{idx+1:03d}"
        bbox = ev.get("bounding_box", {})
        det_conf = ev.get("confidence") if ev.get("confidence") is not None else ev.get("detection_confidence", 0.0)
        sev = ev.get("severity", {})
        prio = ev.get("maintenance_priority", {})

        cls_code = ev.get("damage_class") or ev.get("class_code", "D00")
        cls_name = ev.get("damage_name") or ev.get("detected_class", cls_code)
        sev_cat = sev.get("category") or sev.get("category_string", "LOW")
        prio_cat = prio.get("category") or prio.get("category_string", "LOW")

        v_block = ev.get("verification", {})
        v_state = v_block.get("state") or ev.get("verification_state", "STANDARD")
        v_rule = v_block.get("rule") or ev.get("verification_rule", "NONE")

        event_rec = {
            "event_id": ev_id,
            "session_id": session_id,
            "damage_class": cls_name,
            "class_code": cls_code,
            "first_frame": 0,
            "last_frame": 0,
            "first_timestamp": 0.0,
            "last_timestamp": 0.0,
            "observation_count": 1,
            "max_confidence": round(det_conf, 4),
            "mean_confidence": round(det_conf, 4),
            "bbox_xmin": round(bbox.get("x_min", 0.0), 2),
            "bbox_ymin": round(bbox.get("y_min", 0.0), 2),
            "bbox_xmax": round(bbox.get("x_max", 0.0), 2),
            "bbox_ymax": round(bbox.get("y_max", 0.0), 2),
            "peak_severity": round(sev.get("score", 0.0), 2),
            "severity_category": sev_cat,
            "priority_category": prio_cat,
            "priority_string": prio_cat,
            "latitude": latitude,
            "longitude": longitude,
            "geotag_error_ms": 0.0,
            "sync_quality": "MANUAL" if latitude else "NONE",
            "work_order_status": "PENDING",
            "verification_state": v_state,
            "verification_rule": v_rule,
            "created_at": now_iso
        }
        insert_damage_event(event_rec)
        db_events.append(event_rec)

        db_obs.append({
            "observation_id": f"OBS-{session_id[-6:]}-{idx+1:03d}",
            "event_id": ev_id,
            "session_id": session_id,
            "frame_index": 0,
            "timestamp_s": 0.0,
            "bbox_xmin": round(bbox.get("x_min", 0.0), 2),
            "bbox_ymin": round(bbox.get("y_min", 0.0), 2),
            "bbox_xmax": round(bbox.get("x_max", 0.0), 2),
            "bbox_ymax": round(bbox.get("y_max", 0.0), 2),
            "confidence": round(det_conf, 4),
            "latitude": latitude,
            "longitude": longitude
        })

    insert_observations(db_obs)

    return {
        "session": sess_record,
        "damage_events": db_events,
        "raw_report": report
    }

def _run_video_worker(
    session_id: str,
    video_path: str,
    gps_path: Optional[str],
    output_dir: str,
    analysis_fps: float,
    conf_threshold: float,
    routing_mode: str,
    enable_borderline_verification: bool = True
):
    try:
        result = process_video_inspection(
            video_path=video_path,
            gps_path=gps_path,
            output_dir=output_dir,
            analysis_fps=analysis_fps,
            conf_threshold=conf_threshold,
            session_id=session_id,
            routing_mode=routing_mode,
            enable_borderline_verification=enable_borderline_verification
        )
        annotated_filename = os.path.basename(result["session"]["annotated_path"])
        video_url = f"/outputs/dashboard_videos/{session_id}/{annotated_filename}"
        result["session"]["annotated_path"] = video_url
        result["session"]["annotated_video_url"] = video_url
        result["annotated_video_url"] = video_url
        set_progress_result(session_id, result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        set_progress_error(session_id, str(e))

@app.get("/api/video/progress/{session_id}")
def api_video_progress(session_id: str):
    prog = get_progress(session_id)
    if not prog:
        return {"session_id": session_id, "status": "PENDING", "percent": 0.0}
    return prog

@app.post("/api/analyze/demo-video")
async def api_analyze_demo_video(
    analysis_fps: float = Form(2.0),
    conf_threshold: float = Form(0.20),
    routing_mode: str = Form("benchmark"),
    enable_borderline_verification: bool = Form(True),
    async_mode: bool = Form(False),
    client_session_id: Optional[str] = Form(None)
):
    demo_video_path = os.path.join(PROJECT_ROOT, "outputs", "dashboard_videos", "SES-VID-20261122_011505", "gemini_generated_video_424a94b3.mp4")
    if not os.path.exists(demo_video_path):
        bundled_demo = os.path.join(PROJECT_ROOT, "data", "demo", "demo_road_sequence.mp4")
        if os.path.exists(bundled_demo):
            demo_video_path = bundled_demo
    if not os.path.exists(demo_video_path):
        # Fallback search for any existing mp4 in outputs
        found = None
        for root, dirs, files in os.walk(os.path.join(PROJECT_ROOT, "outputs")):
            for f in files:
                if f.endswith(".mp4") and not f.startswith("annotated_"):
                    found = os.path.join(root, f)
                    break
            if found:
                break
        if not found:
            raise HTTPException(status_code=404, detail="Demo video fixture not found")
        demo_video_path = found

    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_id = client_session_id if client_session_id else f"SES-DEMO-{timestamp_tag}"
    out_dir = os.path.join(OUTPUTS_DIR, "dashboard_videos", session_id)
    os.makedirs(out_dir, exist_ok=True)

    dest_video = os.path.join(out_dir, "gemini_generated_video_424a94b3.mp4")
    shutil.copy2(demo_video_path, dest_video)

    init_progress(session_id, dest_video, analysis_fps)

    if async_mode:
        worker_thread = threading.Thread(
            target=_run_video_worker,
            args=(session_id, dest_video, None, out_dir, analysis_fps, conf_threshold, routing_mode, enable_borderline_verification),
            daemon=True
        )
        worker_thread.start()
        return {
            "session_id": session_id,
            "status": "PROCESSING",
            "phase": "INITIALIZING_MODELS",
            "progress_url": f"/api/video/progress/{session_id}",
            "message": "Demo video analysis started in background worker."
        }

    result = process_video_inspection(
        video_path=dest_video,
        gps_path=None,
        output_dir=out_dir,
        analysis_fps=analysis_fps,
        conf_threshold=conf_threshold,
        session_id=session_id,
        routing_mode=routing_mode,
        enable_borderline_verification=enable_borderline_verification
    )

    annotated_filename = os.path.basename(result["session"]["annotated_path"])
    video_url = f"/outputs/dashboard_videos/{session_id}/{annotated_filename}"
    result["session"]["annotated_path"] = video_url
    result["session"]["annotated_video_url"] = video_url
    result["annotated_video_url"] = video_url
    set_progress_result(session_id, result)
    return result

@app.post("/api/analyze/video")
async def api_analyze_video(
    video_file: UploadFile = File(...),
    gps_file: Optional[UploadFile] = None,
    analysis_fps: float = Form(2.0),
    conf_threshold: float = Form(0.20),
    routing_mode: str = Form("benchmark"),
    enable_borderline_verification: bool = Form(True),
    async_mode: bool = Form(False),
    client_session_id: Optional[str] = Form(None)
):
    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_id = client_session_id if client_session_id else f"SES-VID-{timestamp_tag}"
    out_dir = os.path.join(OUTPUTS_DIR, "dashboard_videos", session_id)
    os.makedirs(out_dir, exist_ok=True)

    video_path = os.path.join(out_dir, video_file.filename)
    with open(video_path, "wb") as f:
        f.write(await video_file.read())

    gps_path = None
    if gps_file and gps_file.filename and len(gps_file.filename.strip()) > 0:
        gps_path = os.path.join(out_dir, gps_file.filename)
        with open(gps_path, "wb") as f:
            f.write(await gps_file.read())

    init_progress(session_id, video_path, analysis_fps)

    if async_mode:
        worker_thread = threading.Thread(
            target=_run_video_worker,
            args=(session_id, video_path, gps_path, out_dir, analysis_fps, conf_threshold, routing_mode, enable_borderline_verification),
            daemon=True
        )
        worker_thread.start()
        return {
            "session_id": session_id,
            "status": "PROCESSING",
            "phase": "INITIALIZING_MODELS",
            "progress_url": f"/api/video/progress/{session_id}",
            "message": "Video analysis started in background worker."
        }

    result = process_video_inspection(
        video_path=video_path,
        gps_path=gps_path,
        output_dir=out_dir,
        analysis_fps=analysis_fps,
        conf_threshold=conf_threshold,
        session_id=session_id,
        routing_mode=routing_mode,
        enable_borderline_verification=enable_borderline_verification
    )

    # Fix relative paths for response
    annotated_filename = os.path.basename(result["session"]["annotated_path"])
    video_url = f"/outputs/dashboard_videos/{session_id}/{annotated_filename}"
    result["session"]["annotated_path"] = video_url
    result["session"]["annotated_video_url"] = video_url
    result["annotated_video_url"] = video_url
    set_progress_result(session_id, result)
    return result

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    host = os.environ.get("HOST", "0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    uvicorn.run("app.dashboard.server:app", host=host, port=port, reload=False)
