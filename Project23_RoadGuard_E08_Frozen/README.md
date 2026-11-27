# Project 23 — Frozen RoadGuard E08 Foundation

This package contains the frozen RoadGuard E08 detection
foundation for the new Urban Pothole and Road Damage
Assessment System.

## Frozen specialists

### E01
Architecture: YOLOv8n
Input size: 640

SHA256:
acbca4937256d3f518e3413fe0e5a0c4fa8a9bc4f8f97bfc56b96e438a95bab0

### E07-R1
Architecture: YOLO11n
Input size: 960

SHA256:
e92a0d16b5543eab5abafeef35e973b5e5cfbf6dc0185637200424943095f51d

## E08 router

delta_D40_max =
E07-R1 max D40 confidence - E01 max D40 confidence

If delta_D40_max > 0.050:
    select E07-R1
else:
    select E01

The threshold is frozen and must not be retuned.

## Classes

0 = D00
1 = D10
2 = D20
3 = D40

## Final locked-test results

E01 mAP50-95    = 0.245635
E07-R1 mAP50-95 = 0.162243
E08 mAP50-95    = 0.292505

E08 improvement over E01    = +19.08%
E08 improvement over E07-R1 = +80.29%

## Scientific integrity

The E08 router was selected before locked-test evaluation.
No post-test tuning is permitted.

The original persistent Kaggle artifacts remain the
authoritative scientific archive. These model files are
deployment copies with byte-identical SHA256 identities.
