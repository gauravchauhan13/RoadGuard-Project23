"""
Automated Verification Suite for Phase 10B.1:
- Bounding Box Duplicate Consolidation (Nested Containment & Overlap)
- End-to-End Taxonomy Consistency & Authoritative GoogLeNet Provenance
- Hazard Rationale & Urgency Class Alignment
- Segmentation Zero-Mask Status & Pothole Scientific Boundary
- Informative Annotation Rendering Contract
"""

import os
import sys
import json
import pytest
import numpy as np

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from scripts.video_processor import (
    consolidate_duplicates_py,
    evaluate_severity_and_priority
)


def test_consolidation_collapses_nested_same_class():
    """
    Candidate A: [100, 100, 300, 300], area = 40000, conf = 0.85
    Candidate B: [110, 110, 290, 290], area = 32400, conf = 0.70 (100% inside A)
    Containment = 32400 / 32400 = 1.0 >= 0.80 -> Must collapse to Candidate A.
    """
    candidates = [
        {"bbox": [100.0, 100.0, 300.0, 300.0], "confidence": 0.85, "class_code": "D40"},
        {"bbox": [110.0, 110.0, 290.0, 290.0], "confidence": 0.70, "class_code": "D40"},
    ]
    kept = consolidate_duplicates_py(candidates, containment_thresh=0.80, iou_thresh=0.60)
    assert len(kept) == 1
    assert kept[0]["confidence"] == 0.85
    assert kept[0]["bbox"] == [100.0, 100.0, 300.0, 300.0]


def test_consolidation_collapses_high_iou_same_class():
    """
    Candidate A: [100, 100, 200, 200], conf = 0.80
    Candidate B: [110, 100, 210, 200], conf = 0.75
    IoU = 9000 / 11000 = 0.818 >= 0.60 -> Must collapse to Candidate A.
    """
    candidates = [
        {"bbox": [100.0, 100.0, 200.0, 200.0], "confidence": 0.80, "class_code": "D40"},
        {"bbox": [110.0, 100.0, 210.0, 200.0], "confidence": 0.75, "class_code": "D40"},
    ]
    kept = consolidate_duplicates_py(candidates, containment_thresh=0.80, iou_thresh=0.60)
    assert len(kept) == 1
    assert kept[0]["confidence"] == 0.80


def test_consolidation_preserves_distinct_nearby_potholes():
    """
    Candidate A: [100, 100, 200, 200], area = 10000, conf = 0.80
    Candidate B: [220, 100, 320, 200], area = 10000, conf = 0.78
    No overlap (IoU = 0.0, Containment = 0.0) -> Both must be preserved.
    """
    candidates = [
        {"bbox": [100.0, 100.0, 200.0, 200.0], "confidence": 0.80, "class_code": "D40"},
        {"bbox": [220.0, 100.0, 320.0, 200.0], "confidence": 0.78, "class_code": "D40"},
    ]
    kept = consolidate_duplicates_py(candidates, containment_thresh=0.80, iou_thresh=0.60)
    assert len(kept) == 2


def test_consolidation_preserves_different_classes_at_same_location():
    """
    Candidate A: [100, 100, 200, 200], conf = 0.80, D40 (Pothole)
    Candidate B: [105, 105, 195, 195], conf = 0.75, D20 (Alligator)
    Different classes -> Both must be preserved (specialists may flag crack network at pothole edge).
    """
    candidates = [
        {"bbox": [100.0, 100.0, 200.0, 200.0], "confidence": 0.80, "class_code": "D40"},
        {"bbox": [105.0, 105.0, 195.0, 195.0], "confidence": 0.75, "class_code": "D20"},
    ]
    kept = consolidate_duplicates_py(candidates, containment_thresh=0.80, iou_thresh=0.60)
    assert len(kept) == 2


def test_taxonomy_consistency_and_urgency_rationale():
    """
    Verifies that when a class is evaluated, the urgency rationale strictly matches
    the authoritative class code and hazard weighting.
    """
    classes = [
        ("D40", "Pothole hazard weighting"),
        ("D20", "Alligator Crack hazard weighting"),
        ("D10", "Transverse Crack hazard weighting"),
        ("D00", "Longitudinal Crack hazard weighting")
    ]
    for code, expected_hazard in classes:
        sev, prio = evaluate_severity_and_priority(
            class_code=code,
            conf=0.80,
            bbox=[100.0, 100.0, 300.0, 300.0],
            img_w=1280.0,
            img_h=720.0,
            affected_area_ratio=0.10,
            seg_status="VALID"
        )
        assert expected_hazard in prio["rationale"], f"Expected '{expected_hazard}' in '{prio['rationale']}' for class {code}"
        assert prio["category"] in ("CRITICAL", "HIGH", "MEDIUM", "LOW")
        assert sev["category"] in ("SEVERE", "HIGH", "MODERATE", "LOW")


def test_pothole_scientific_boundary_and_zero_mask():
    """
    Verifies that for D40 (Pothole):
    1. Zero mask is NOT penalized, physical severity uses geometric footprint proxy.
    2. DeepCrack crack area is not misapplied to 3D pothole cavity.
    """
    # Large pothole (rel_area > 0.03): bbox = 300x200 = 60000 px on 1280x720 = 921600 px (rel_area = 0.065 > 0.05 & > 0.03)
    sev_d40_zero_mask, prio_d40_zero_mask = evaluate_severity_and_priority(
        class_code="D40",
        conf=0.80,
        bbox=[100.0, 100.0, 400.0, 300.0],
        img_w=1280.0,
        img_h=720.0,
        affected_area_ratio=0.0,
        seg_status="NOT_APPLICABLE_POTHOLE"
    )
    # Base: 65.0 * (0.75 + 0.25*0.8) = 65.0 * 0.95 = 61.75
    # Footprint: rel_area 0.065 > 0.05 -> +15.0
    # D40 proxy: rel_area > 0.03 -> +10.0
    # Expected sev score = 61.75 + 15 + 10 = 86.75 -> 86.8 (SEVERE)
    assert sev_d40_zero_mask["score"] >= 80.0
    assert sev_d40_zero_mask["category"] == "SEVERE"
    assert "Pothole hazard weighting" in prio_d40_zero_mask["rationale"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
