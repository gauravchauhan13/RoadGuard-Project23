import os, sys
sys.path.insert(0, os.path.abspath("."))
import cv2
from scripts.video_processor import RoadGuardModelManager, run_yolo_detector
from scripts.rc2_borderline_experiment import classify_crop_googlenet

m = RoadGuardModelManager()
img = cv2.imread("data/demo/demo_road_sample_02_potholes.jpg")
d1, _, _ = run_yolo_detector(m.e01_session, img, conf_threshold=0.10)
d7, _, _ = run_yolo_detector(m.e07_session, img, conf_threshold=0.10)

print("=== E01 DETECTIONS (>= 0.10) ===")
for d in d1:
    b = d["bbox"]
    crop = img[int(b[1]):int(b[3]), int(b[0]):int(b[2])]
    cls_c, conf_c, probs = classify_crop_googlenet(m, crop)
    print(" ", d["class_code"], round(d["confidence"], 4), [round(x,1) for x in b], "--> GoogLeNet:", cls_c, round(conf_c, 3), "P40:", round(probs[3], 3))

print("\n=== E07-R1 DETECTIONS (>= 0.10) ===")
for d in d7:
    b = d["bbox"]
    crop = img[int(b[1]):int(b[3]), int(b[0]):int(b[2])]
    cls_c, conf_c, probs = classify_crop_googlenet(m, crop)
    print(" ", d["class_code"], round(d["confidence"], 4), [round(x,1) for x in b], "--> GoogLeNet:", cls_c, round(conf_c, 3), "P40:", round(probs[3], 3))
