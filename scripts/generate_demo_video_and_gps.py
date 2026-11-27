"""
Generate deterministic demo video and synchronized GPS telemetry fixtures for Phase 10B.
Uses existing non-locked road sample images with simulated vehicle camera motion.
Produces:
  - data/demo/demo_road_sequence.mp4
  - data/demo/demo_gps_telemetry.csv
  - data/demo/demo_gps_telemetry.nmea
"""

import os
import cv2
import numpy as np

def generate_fixtures():
    demo_dir = os.path.join(os.path.dirname(__file__), "..", "data", "demo")
    os.makedirs(demo_dir, exist_ok=True)

    img1_path = os.path.join(demo_dir, "demo_road_sample_01.jpg")
    img2_path = os.path.join(demo_dir, "demo_road_sample_02_potholes.jpg")

    if not os.path.exists(img1_path) or not os.path.exists(img2_path):
        raise FileNotFoundError(f"Source images not found in {demo_dir}")

    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    target_w, target_h = 640, 640
    img1 = cv2.resize(img1, (target_w, target_h))
    img2 = cv2.resize(img2, (target_w, target_h))

    video_path = os.path.join(demo_dir, "demo_road_sequence.mp4")
    csv_path = os.path.join(demo_dir, "demo_gps_telemetry.csv")
    nmea_path = os.path.join(demo_dir, "demo_gps_telemetry.nmea")

    fps = 10.0
    total_seconds = 6.0
    total_frames = int(fps * total_seconds) # 60 frames

    # Create video writer (using mp4v or avc1)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(video_path, fourcc, fps, (target_w, target_h))

    # GPS start: Municipal Road Sector (San Francisco Civic Center vicinity: 37.774900, -122.419400)
    base_lat = 37.774900
    base_lon = -122.419400
    speed_mps = 11.11 # ~40 km/h = 11.11 m/s
    # 1 deg latitude ~ 111,139 m -> 11.11 m / 111,139 ~ 0.000100 deg lat/sec
    lat_rate_per_sec = 0.000100

    csv_lines = ["timestamp,latitude,longitude,speed_mps,altitude_m,hdop\n"]
    nmea_lines = []

    print(f"Generating {total_frames} frames ({total_seconds}s @ {fps}fps)...")

    for f in range(total_frames):
        t = f / fps
        # Transition between road scene 1 (first 3s) and road scene 2 with pothole (last 3s)
        if t < 3.0:
            # Subtle forward camera motion simulation via affine warp
            zoom = 1.0 + (t % 3.0) * 0.03
            M = cv2.getRotationMatrix2D((target_w / 2, target_h / 2), 0, zoom)
            M[1, 2] += (t % 3.0) * 4.0 # forward vertical motion
            frame = cv2.warpAffine(img1, M, (target_w, target_h), borderMode=cv2.BORDER_REFLECT)
        else:
            # Transition to pothole scene
            t_rel = t - 3.0
            zoom = 1.0 + t_rel * 0.04
            M = cv2.getRotationMatrix2D((target_w / 2, target_h / 2), 0, zoom)
            M[1, 2] += t_rel * 5.0
            frame = cv2.warpAffine(img2, M, (target_w, target_h), borderMode=cv2.BORDER_REFLECT)

        # Add timestamp watermark in corner
        cv2.putText(frame, f"CAM-FRONT | T={t:04.2f}s | F={f:03d}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        out.write(frame)

        # GPS updates at 2 Hz (every 5 frames at 10 fps) or every frame
        lat = base_lat + t * lat_rate_per_sec
        lon = base_lon + (t * 0.000015) # slight eastward curvature
        alt = 24.5 + np.sin(t * 0.5) * 1.5
        csv_lines.append(f"{t:.2f},{lat:.6f},{lon:.6f},{speed_mps:.2f},{alt:.1f},0.9\n")

        # NMEA 0183 $GPRMC and $GPGGA sentences
        # Formulate NMEA lat: ddmm.mmmm (e.g. 37.774900 -> 3746.4940, N)
        lat_deg = int(lat)
        lat_min = (lat - lat_deg) * 60.0
        lat_str = f"{lat_deg:02d}{lat_min:07.4f}"

        lon_deg = int(abs(lon))
        lon_min = (abs(lon) - lon_deg) * 60.0
        lon_str = f"{lon_deg:03d}{lon_min:07.4f}"

        # NMEA time: hhmmss.ss
        hhmmss = f"{120000 + int(t * 100):06d}"
        speed_knots = speed_mps * 1.94384

        gprmc = f"$GPRMC,{hhmmss},A,{lat_str},N,{lon_str},W,{speed_knots:05.1f},000.0,221126,015.0,W*68\n"
        gpgga = f"$GPGGA,{hhmmss},{lat_str},N,{lon_str},W,1,08,0.9,{alt:.1f},M,0.0,M,,*47\n"
        nmea_lines.append(gprmc)
        nmea_lines.append(gpgga)

    out.release()

    with open(csv_path, "w", encoding="utf-8") as f:
        f.writelines(csv_lines)

    with open(nmea_path, "w", encoding="utf-8") as f:
        f.writelines(nmea_lines)

    print(f"Generated video: {video_path} (size: {os.path.getsize(video_path)} bytes)")
    print(f"Generated CSV GPS: {csv_path} ({len(csv_lines)-1} samples)")
    print(f"Generated NMEA GPS: {nmea_path} ({len(nmea_lines)} sentences)")

if __name__ == "__main__":
    generate_fixtures()
