# Project 23 — Instance-Level Analysis and Damage Geometry

## 1. Executive Summary

This document details the **Instance-Level Analysis Engine** developed for **Project 23 Requirements #7 and #8**:

> *"classify damage, segment road defects, detect instances, rank maintenance urgency using RetinaNet or YOLO with ResNet; visualize representative 2D and, where appropriate, 3D convolution operations"*
> *"Benchmark classification, semantic segmentation, instance-level analysis, detection..."*

The implementation provides native C++20 structures (`include/roadguard/fundamentals/instance_analysis.hpp`, `src/fundamentals/instance_analysis.cpp`) for extracting precise geometric features from detected road defect bounding boxes.

---

## 2. Mathematical Definition of Instance Features

Given an image of dimensions $W_{img} \times H_{img}$ and an instance bounding box defined by axis-aligned coordinates $B = [x_{\min}, y_{\min}, x_{\max}, y_{\max}]$:

1. **Width and Height (pixels)**:
   $$w = x_{\max} - x_{\min}, \qquad h = y_{\max} - y_{\min}$$

2. **Bounding Box Area (pixels squared)**:
   $$A = w \cdot h$$

3. **Aspect Ratio ($AR$)**:
   $$AR = \frac{w}{h}$$
   *Structural Interpretation*: High aspect ratio ($AR \gg 1.0$) typically characterizes transverse cracks across the lane. Low aspect ratio ($AR \ll 1.0$) corresponds to longitudinal fatigue cracking along wheel paths. Equidimensional ratios ($AR \approx 1.0$) characterize circular or elliptical potholes.

4. **Normalized Centroid**:
   $$\bar{x} = x_{\min} + \frac{w}{2.0}, \qquad \bar{y} = y_{\min} + \frac{h}{2.0}$$

5. **Relative Damage Area Ratio ($R$)**:
   $$R = \frac{A}{W_{img} \cdot H_{img}}$$
   Measures the fraction of the visible field of view occupied by the damage instance.

6. **Intersection over Union (IoU)**:
   $$\text{IoU}(B_1, B_2) = \frac{\text{Area}(B_1 \cap B_2)}{\text{Area}(B_1 \cup B_2)}$$
   Governs non-maximum suppression (NMS) and instance duplicate elimination.

---

## 3. Strict Physical and Scientific Boundaries

### 3.1 Prohibition on Fabricating Physical Metric Units ($m^2$)
Under strict scientific integrity guidelines, **no conversions from image pixels to physical square meters ($m^2$) or centimeters ($cm$) are performed without explicit camera calibration**.
- Converting $A \text{ (pixels)}$ to physical ground area requires:
  1. Intrinsic camera matrix $K$ (focal length $f_x, f_y$, principal point $c_x, c_y$);
  2. Extrinsic camera parameters (mounting height $H_c$, pitch angle $\theta_p$, roll $\theta_r$ relative to road surface);
  3. Ground-plane planar homography matrix $H_{ground}$ or real-time depth/LiDAR sensor readings.
- Without calibrated homography, objects closer to the bottom of the image occupy disproportionately more pixels than identical defects near the horizon due to perspective foreshortening.
- **Project 23 Rule**: All instance metrics are reported strictly in normalized image-space coordinates $[0.0, 1.0]$ and raw pixels ($px$). No speculative physical units ($m^2$) are fabricated.

### 3.2 Detection Confidence vs. Structural Severity
- Detection confidence score $c \in [0.0, 1.0]$ represents the detector's probabilistic certainty that a bounding box belongs to a class (e.g. "92% sure this is a pothole").
- **Confidence is not structural depth or municipal severity**. A shallow hairline crack photographed under sharp lighting may produce 0.98 confidence, while a dangerous 15-cm-deep pothole in shadow might produce 0.65 confidence.
- Project 23 separates confidence filtering from urgency calculation. Urgency scoring combines:
  - Base class structural impact weight (potholes receive higher priority than minor cracks due to tire blowout hazards);
  - Relative spatial extent ratio $R$;
  - Pavement location prior (wheel path vs road shoulder).

---

## 4. Phase 8 Instance Analysis Evidence

The C++ module evaluated a representative multi-instance municipal road scene ($1280 \times 720$ resolution):

| Instance ID | Class Name | Confidence | $x_{\min}, y_{\min}, x_{\max}, y_{\max}$ | Width ($px$) | Height ($px$) | Area ($px^2$) | Aspect Ratio | Relative Area ($R$) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Pothole | 0.94 | [120, 340, 280, 480] | 160 | 140 | 22,400 | 1.14 | 0.0243 (2.43%) |
| 2 | Long Crack | 0.88 | [450, 100, 510, 620] | 60 | 520 | 31,200 | 0.12 | 0.0339 (3.39%) |
| 3 | Alligator Crack | 0.82 | [700, 400, 1100, 680]| 400 | 280 | 112,000 | 1.43 | 0.1215 (12.15%)|
| 4 | Transverse Crack| 0.79 | [300, 250, 950, 310] | 650 | 60 | 39,000 | 10.83 | 0.0423 (4.23%) |

### Generated Artifacts
- `outputs/phase8/instance_analysis/instance_features.csv`: Full tabular export of geometric features.
- `outputs/phase8/instance_analysis/instance_summary.json`: JSON payload containing total instance counts, average aspect ratios, and total coverage.
- `outputs/phase8/instance_analysis/instance_analysis.svg`: High-resolution vector graphic overlaying bounding boxes onto image coordinates with color-coded classes.
- `outputs/phase8/instance_analysis/instance_area_comparison.png`: Bar chart comparing pixel areas across damage instances.
