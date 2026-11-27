"""
RoadGuard Persistence Layer (SQLite).
Manages inspection sessions, unique deduplicated damage events,
frame observations, and GPS route tracks.
"""

import sqlite3
import os
import json
from datetime import datetime
from typing import List, Dict, Any, Optional

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "data", "roadguard_persistence.db")

def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    path = db_path or DB_PATH
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn

def init_db(db_path: Optional[str] = None):
    conn = get_db_connection(db_path)
    cursor = conn.cursor()

    # 1. Sessions table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        created_at TEXT NOT NULL,
        media_type TEXT NOT NULL,
        media_name TEXT NOT NULL,
        media_path TEXT NOT NULL,
        telemetry_path TEXT,
        total_frames INTEGER DEFAULT 1,
        sampled_frames INTEGER DEFAULT 1,
        duration_seconds REAL DEFAULT 0.0,
        total_raw_detections INTEGER DEFAULT 0,
        unique_defects INTEGER DEFAULT 0,
        critical_count INTEGER DEFAULT 0,
        high_count INTEGER DEFAULT 0,
        medium_count INTEGER DEFAULT 0,
        low_count INTEGER DEFAULT 0,
        avg_severity REAL DEFAULT 0.0,
        status TEXT DEFAULT 'COMPLETED',
        annotated_path TEXT,
        json_report_path TEXT,
        csv_report_path TEXT
    );
    """)

    # 2. Damage Events (unique deduplicated road defects)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS damage_events (
        event_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        damage_class TEXT NOT NULL,
        class_code TEXT NOT NULL,
        first_frame INTEGER DEFAULT 0,
        last_frame INTEGER DEFAULT 0,
        first_timestamp REAL DEFAULT 0.0,
        last_timestamp REAL DEFAULT 0.0,
        observation_count INTEGER DEFAULT 1,
        max_confidence REAL NOT NULL,
        mean_confidence REAL NOT NULL,
        bbox_xmin REAL NOT NULL,
        bbox_ymin REAL NOT NULL,
        bbox_xmax REAL NOT NULL,
        bbox_ymax REAL NOT NULL,
        peak_severity REAL NOT NULL,
        severity_category TEXT NOT NULL,
        priority_category TEXT NOT NULL,
        priority_string TEXT NOT NULL,
        latitude REAL,
        longitude REAL,
        geotag_error_ms REAL DEFAULT 0.0,
        sync_quality TEXT DEFAULT 'NONE',
        work_order_status TEXT DEFAULT 'PENDING',
        verification_state TEXT DEFAULT 'STANDARD',
        verification_rule TEXT DEFAULT 'NONE',
        created_at TEXT NOT NULL,
        FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
    );
    """)

    # Ensure schema migration for existing SQLite databases
    cursor.execute("PRAGMA table_info(damage_events)")
    existing_cols = [col[1] for col in cursor.fetchall()]
    if "verification_state" not in existing_cols:
        cursor.execute("ALTER TABLE damage_events ADD COLUMN verification_state TEXT DEFAULT 'STANDARD'")
    if "verification_rule" not in existing_cols:
        cursor.execute("ALTER TABLE damage_events ADD COLUMN verification_rule TEXT DEFAULT 'NONE'")

    # 3. Observations (individual detections in specific frames)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS observations (
        observation_id TEXT PRIMARY KEY,
        event_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        frame_index INTEGER NOT NULL,
        timestamp_s REAL NOT NULL,
        bbox_xmin REAL NOT NULL,
        bbox_ymin REAL NOT NULL,
        bbox_xmax REAL NOT NULL,
        bbox_ymax REAL NOT NULL,
        confidence REAL NOT NULL,
        latitude REAL,
        longitude REAL,
        FOREIGN KEY (event_id) REFERENCES damage_events(event_id) ON DELETE CASCADE,
        FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
    );
    """)

    # 4. GPS Tracks (route breadcrumbs)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS gps_tracks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        timestamp_s REAL NOT NULL,
        latitude REAL NOT NULL,
        longitude REAL NOT NULL,
        speed_mps REAL DEFAULT 0.0,
        altitude_m REAL DEFAULT 0.0,
        hdop REAL DEFAULT 1.0,
        FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
    );
    """)

    conn.commit()
    conn.close()

# Auto-initialize/migrate persistence database on import
try:
    init_db()
except Exception:
    pass

def insert_session(session: Dict[str, Any], db_path: Optional[str] = None):
    conn = get_db_connection(db_path)
    defaults = {
        "telemetry_path": None,
        "annotated_path": None,
        "json_report_path": None,
        "csv_report_path": None,
        "total_frames": 0,
        "sampled_frames": 0,
        "duration_seconds": 0.0,
        "total_raw_detections": 0,
        "unique_defects": 0,
        "critical_count": 0,
        "high_count": 0,
        "medium_count": 0,
        "low_count": 0,
        "avg_severity": 0.0,
        "status": "PENDING"
    }
    full_session = {**defaults, **session}
    with conn:
        conn.execute("""
        INSERT OR REPLACE INTO sessions (
            session_id, created_at, media_type, media_name, media_path,
            telemetry_path, total_frames, sampled_frames, duration_seconds,
            total_raw_detections, unique_defects, critical_count, high_count,
            medium_count, low_count, avg_severity, status, annotated_path,
            json_report_path, csv_report_path
        ) VALUES (
            :session_id, :created_at, :media_type, :media_name, :media_path,
            :telemetry_path, :total_frames, :sampled_frames, :duration_seconds,
            :total_raw_detections, :unique_defects, :critical_count, :high_count,
            :medium_count, :low_count, :avg_severity, :status, :annotated_path,
            :json_report_path, :csv_report_path
        )
        """, full_session)
    conn.close()

def insert_damage_event(event: Dict[str, Any], db_path: Optional[str] = None):
    conn = get_db_connection(db_path)
    defaults = {
        "first_frame": 0,
        "last_frame": 0,
        "first_timestamp": 0.0,
        "last_timestamp": 0.0,
        "observation_count": 1,
        "max_confidence": 0.0,
        "mean_confidence": 0.0,
        "bbox_xmin": 0.0,
        "bbox_ymin": 0.0,
        "bbox_xmax": 0.0,
        "bbox_ymax": 0.0,
        "peak_severity": 0.0,
        "severity_category": "LOW",
        "priority_category": "LOW",
        "priority_string": "Routine Monitoring",
        "latitude": None,
        "longitude": None,
        "geotag_error_ms": None,
        "sync_quality": "NONE",
        "work_order_status": "OPEN",
        "verification_state": "STANDARD",
        "verification_rule": "NONE",
        "created_at": ""
    }
    full_event = {**defaults, **event}
    with conn:
        conn.execute("""
        INSERT OR REPLACE INTO damage_events (
            event_id, session_id, damage_class, class_code, first_frame,
            last_frame, first_timestamp, last_timestamp, observation_count,
            max_confidence, mean_confidence, bbox_xmin, bbox_ymin, bbox_xmax,
            bbox_ymax, peak_severity, severity_category, priority_category,
            priority_string, latitude, longitude, geotag_error_ms,
            sync_quality, work_order_status, verification_state, verification_rule,
            created_at
        ) VALUES (
            :event_id, :session_id, :damage_class, :class_code, :first_frame,
            :last_frame, :first_timestamp, :last_timestamp, :observation_count,
            :max_confidence, :mean_confidence, :bbox_xmin, :bbox_ymin, :bbox_xmax,
            :bbox_ymax, :peak_severity, :severity_category, :priority_category,
            :priority_string, :latitude, :longitude, :geotag_error_ms,
            :sync_quality, :work_order_status, :verification_state, :verification_rule,
            :created_at
        )
        """, full_event)
    conn.close()

def insert_observations(observations: List[Dict[str, Any]], db_path: Optional[str] = None):
    if not observations:
        return
    conn = get_db_connection(db_path)
    with conn:
        conn.executemany("""
        INSERT OR REPLACE INTO observations (
            observation_id, event_id, session_id, frame_index, timestamp_s,
            bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax, confidence, latitude, longitude
        ) VALUES (
            :observation_id, :event_id, :session_id, :frame_index, :timestamp_s,
            :bbox_xmin, :bbox_ymin, :bbox_xmax, :bbox_ymax, :confidence, :latitude, :longitude
        )
        """, observations)
    conn.close()

def insert_gps_tracks(points: List[Dict[str, Any]], db_path: Optional[str] = None):
    if not points:
        return
    conn = get_db_connection(db_path)
    with conn:
        conn.executemany("""
        INSERT INTO gps_tracks (
            session_id, timestamp_s, latitude, longitude, speed_mps, altitude_m, hdop
        ) VALUES (
            :session_id, :timestamp_s, :latitude, :longitude, :speed_mps, :altitude_m, :hdop
        )
        """, points)
    conn.close()

def get_all_sessions(limit: int = 50, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    rows = conn.execute("SELECT * FROM sessions ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_session_by_id(session_id: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    row = conn.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
    conn.close()
    return dict(row) if row else None

def get_all_damage_events(limit: int = 200, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    rows = conn.execute("SELECT * FROM damage_events ORDER BY peak_severity DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_events_for_session(session_id: str, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    rows = conn.execute("SELECT * FROM damage_events WHERE session_id = ? ORDER BY peak_severity DESC", (session_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_gps_track(session_id: str, db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    conn = get_db_connection(db_path)
    rows = conn.execute("SELECT * FROM gps_tracks WHERE session_id = ? ORDER BY timestamp_s ASC", (session_id,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def update_work_order_status(event_id: str, status: str, db_path: Optional[str] = None):
    conn = get_db_connection(db_path)
    with conn:
        conn.execute("UPDATE damage_events SET work_order_status = ? WHERE event_id = ?", (status, event_id))
    conn.close()

def get_statistics(db_path: Optional[str] = None) -> Dict[str, Any]:
    conn = get_db_connection(db_path)
    cur = conn.cursor()

    total_sessions = cur.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    total_unique_events = cur.execute("SELECT COUNT(*) FROM damage_events").fetchone()[0]
    total_observations = cur.execute("SELECT COUNT(*) FROM observations").fetchone()[0]

    critical = cur.execute("SELECT COUNT(*) FROM damage_events WHERE priority_string = 'CRITICAL'").fetchone()[0]
    high = cur.execute("SELECT COUNT(*) FROM damage_events WHERE priority_string = 'HIGH'").fetchone()[0]
    medium = cur.execute("SELECT COUNT(*) FROM damage_events WHERE priority_string = 'MEDIUM'").fetchone()[0]
    low = cur.execute("SELECT COUNT(*) FROM damage_events WHERE priority_string = 'LOW'").fetchone()[0]

    potholes = cur.execute("SELECT COUNT(*) FROM damage_events WHERE class_code = 'D40'").fetchone()[0]
    long_cracks = cur.execute("SELECT COUNT(*) FROM damage_events WHERE class_code = 'D00'").fetchone()[0]
    trans_cracks = cur.execute("SELECT COUNT(*) FROM damage_events WHERE class_code = 'D10'").fetchone()[0]
    allig_cracks = cur.execute("SELECT COUNT(*) FROM damage_events WHERE class_code = 'D20'").fetchone()[0]

    avg_sev = cur.execute("SELECT AVG(peak_severity) FROM damage_events").fetchone()[0] or 0.0

    conn.close()

    return {
        "total_sessions": total_sessions,
        "total_unique_events": total_unique_events,
        "total_observations": total_observations,
        "average_severity": round(avg_sev, 2),
        "priority_breakdown": {
            "CRITICAL": critical,
            "HIGH": high,
            "MEDIUM": medium,
            "LOW": low
        },
        "class_breakdown": {
            "D40_Pothole": potholes,
            "D00_Longitudinal": long_cracks,
            "D10_Transverse": trans_cracks,
            "D20_Alligator": allig_cracks
        }
    }

if __name__ == "__main__":
    init_db()
    print("Database initialized successfully at:", DB_PATH)
