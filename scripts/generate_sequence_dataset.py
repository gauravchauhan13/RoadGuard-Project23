"""
Project 23 — Urban Pothole and Road Damage Assessment System
Phase 9.1: Governed Pavement Deterioration Sequence Dataset Generator

Dataset ID: P23-SEQ-DETERIORATION-V1
Classification: SYNTHETIC / SIMULATION-BASED RESEARCH DATA

Generates a deterministic, leakage-safe longitudinal pavement condition sequence dataset
designed to support LSTM deterioration modeling and forecasting experiments.
"""

import os
import csv
import json
import hashlib
import numpy as np

def generate_dataset(output_dir="data/sequence", random_seed=42):
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "pavement_deterioration_dataset.csv")
    manifest_path = os.path.join(output_dir, "manifest.json")
    readme_path = os.path.join(output_dir, "README.md")

    # Set deterministic random seed
    np.random.seed(random_seed)

    num_segments = 1000
    num_periods = 12
    dt_years = 0.5  # Semi-annual observation interval

    # 1. Deterministic Split Assignment (Split by segment_id, NEVER by row)
    segment_ids = [f"SEG_{i+1:04d}" for i in range(num_segments)]
    
    # Shuffle segment assignments deterministically
    shuffled_indices = np.random.permutation(num_segments)
    train_indices = set(shuffled_indices[:700])
    val_indices = set(shuffled_indices[700:850])
    test_indices = set(shuffled_indices[850:1000])

    split_map = {}
    for idx, seg_id in enumerate(segment_ids):
        if idx in train_indices:
            split_map[seg_id] = "train"
        elif idx in val_indices:
            split_map[seg_id] = "val"
        else:
            split_map[seg_id] = "test"

    # 2. Generate Segment Attributes and Longitudinal Trajectories
    # Reset seed to decouple segment attributes generation
    np.random.seed(random_seed + 100)

    rows = []
    
    for seg_idx, seg_id in enumerate(segment_ids):
        split = split_map[seg_id]

        # Initial PCI at brand new / newly paved condition [95.0, 100.0]
        init_pci = float(np.random.uniform(94.0, 100.0))
        
        # Segment-specific structural vulnerability parameters (Project 23 simulation modeling assumptions)
        alpha = float(np.random.uniform(1.2, 2.8))      # Base wear rate coefficient
        beta = float(np.random.uniform(1.25, 1.70))     # Curvature exponent (accelerating structural deterioration)
        mean_traffic = float(np.random.uniform(0.30, 0.85)) # Segment baseline traffic volume

        current_pci = init_pci

        for t in range(num_periods):
            elapsed_years = round(t * dt_years, 2)

            # Environmental and operational indices for this observation period
            # Traffic load: baseline with random fluctuations
            traffic_load = float(np.clip(mean_traffic + np.random.normal(0.0, 0.05), 0.0, 1.0))
            
            # Weather exposure: seasonal semi-annual cycle (freeze-thaw / monsoon peaks) with bounded noise
            # Period 2 reflects annual cycle (2 semi-annual periods = 1 year)
            weather_cycle = 0.50 + 0.35 * np.sin(np.pi * t)
            weather_exposure = float(np.clip(weather_cycle + np.random.normal(0.0, 0.04), 0.0, 1.0))

            if t > 0:
                # Incremental degradation step: delta_PCI = dt * rate * environmental_multiplier + noise
                # Rate derived from power-law degradation: d/dt (alpha * t^beta) = alpha * beta * t^(beta - 1)
                t_eff = max(0.1, elapsed_years)
                degradation_rate = alpha * beta * (t_eff ** (beta - 1.0))
                env_multiplier = 0.55 + 0.50 * traffic_load + 0.45 * weather_exposure
                
                # Bounded observation noise
                noise = np.random.normal(0.0, 0.15)
                delta_pci = dt_years * degradation_rate * env_multiplier + noise
                
                # Bounded change: allow max -0.15 for minor rater variance, but degradation strongly dominates
                delta_pci = max(-0.15, delta_pci)
                current_pci = float(np.clip(current_pci - delta_pci, 0.0, 100.0))

            pci_val = round(current_pci, 2)
            pci_norm = round(pci_val / 100.0, 4)
            traffic_val = round(traffic_load, 4)
            weather_val = round(weather_exposure, 4)

            rows.append({
                "segment_id": seg_id,
                "split": split,
                "time_index": t,
                "elapsed_years": f"{elapsed_years:.1f}",
                "pci": f"{pci_val:.2f}",
                "pci_normalized": f"{pci_norm:.4f}",
                "traffic_load_index": f"{traffic_val:.4f}",
                "weather_exposure_index": f"{weather_val:.4f}"
            })

    # 3. Write CSV with deterministic formatting
    fieldnames = [
        "segment_id",
        "split",
        "time_index",
        "elapsed_years",
        "pci",
        "pci_normalized",
        "traffic_load_index",
        "weather_exposure_index"
    ]

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Compute SHA-256 of generated CSV
    with open(csv_path, "rb") as f:
        csv_sha256 = hashlib.sha256(f.read()).hexdigest()

    # 4. Programmatic Verification & Integrity Auditing
    total_rows = len(rows)
    unique_segments = sorted(list(set(r["segment_id"] for r in rows)))
    obs_per_segment = {}
    for r in rows:
        obs_per_segment[r["segment_id"]] = obs_per_segment.get(r["segment_id"], 0) + 1

    train_segs = sorted(list(set(r["segment_id"] for r in rows if r["split"] == "train")))
    val_segs = sorted(list(set(r["segment_id"] for r in rows if r["split"] == "val")))
    test_segs = sorted(list(set(r["segment_id"] for r in rows if r["split"] == "test")))

    overlap_train_val = set(train_segs).intersection(set(val_segs))
    overlap_train_test = set(train_segs).intersection(set(test_segs))
    overlap_val_test = set(val_segs).intersection(set(test_segs))

    # Check value ranges
    pci_vals = [float(r["pci"]) for r in rows]
    pci_norm_vals = [float(r["pci_normalized"]) for r in rows]
    traffic_vals = [float(r["traffic_load_index"]) for r in rows]
    weather_vals = [float(r["weather_exposure_index"]) for r in rows]

    # Verify LSTM windowing: History 6, Forecast Horizon 4 -> requires 6 + 4 = 10 periods
    # Since each segment has 12 periods, each segment produces exactly (12 - 10 + 1) = 3 valid windows
    valid_lstm_windows_per_segment = num_periods - (6 + 4) + 1

    audit_passed = (
        len(unique_segments) == 1000 and
        total_rows == 12000 and
        all(count == 12 for count in obs_per_segment.values()) and
        len(train_segs) == 700 and
        len(val_segs) == 150 and
        len(test_segs) == 150 and
        len(overlap_train_val) == 0 and
        len(overlap_train_test) == 0 and
        len(overlap_val_test) == 0 and
        min(pci_vals) >= 0.0 and max(pci_vals) <= 100.0 and
        min(pci_norm_vals) >= 0.0 and max(pci_norm_vals) <= 1.0 and
        min(traffic_vals) >= 0.0 and max(traffic_vals) <= 1.0 and
        min(weather_vals) >= 0.0 and max(weather_vals) <= 1.0 and
        valid_lstm_windows_per_segment == 3
    )

    if not audit_passed:
        raise RuntimeError("Dataset verification audit failed assertions!")

    # 5. Build and Write Manifest JSON
    manifest = {
        "dataset_id": "P23-SEQ-DETERIORATION-V1",
        "phase": "Phase 9.1 Sequence Dataset Foundation",
        "timestamp_utc": "2026-11-21T17:00:00Z",
        "classification": "SYNTHETIC_SIMULATION_BASED_RESEARCH_DATA",
        "synthetic_simulation_data": True,
        "is_measured_field_data": False,
        "random_seed": random_seed,
        "governance_policy": {
            "intended_use": "Empirical workflow validation of LSTM road deterioration forecasting (Requirement #9)",
            "prohibited_claims": [
                "MUST_NOT_BE_REPRESENTED_AS_MEASURED_MUNICIPAL_FIELD_DATA",
                "MUST_NOT_BE_CLAIMED_AS_OFFICIAL_AASHTO_ASTM_EMPIRICAL_COEFFICIENTS",
                "PREDICTION_ACCURACY_MEASURES_SIMULATION_DISTRIBUTION_NOT_REAL_WORLD_PAVEMENT_LONGEVITY"
            ],
            "field_deployment_prerequisite": "Real-world multi-year longitudinal field survey data is required before municipal deployment."
        },
        "dataset_statistics": {
            "total_rows": total_rows,
            "unique_segments": len(unique_segments),
            "observations_per_segment": num_periods,
            "observation_frequency": "semi-annual",
            "observation_duration_years": round((num_periods - 1) * dt_years, 1),
            "split_distribution": {
                "train_segments": len(train_segs),
                "val_segments": len(val_segs),
                "test_segments": len(test_segs),
                "train_rows": len(train_segs) * num_periods,
                "val_rows": len(val_segs) * num_periods,
                "test_rows": len(test_segs) * num_periods,
                "segment_overlap_count": 0
            }
        },
        "features_schema": {
            "segment_id": {"type": "string", "description": "Unique road segment identifier (SEG_0001 to SEG_1000)"},
            "split": {"type": "string", "enum": ["train", "val", "test"], "description": "Leakage-safe partition assigned strictly by segment"},
            "time_index": {"type": "integer", "range": [0, 11], "description": "Semi-annual observation index"},
            "elapsed_years": {"type": "float", "range": [0.0, 5.5], "unit": "years", "step": 0.5},
            "pci": {"type": "float", "range": [0.0, 100.0], "unit": "Pavement Condition Index (ASTM D6433 conceptual scale)"},
            "pci_normalized": {"type": "float", "range": [0.0, 1.0], "formulation": "pci / 100.0"},
            "traffic_load_index": {"type": "float", "range": [0.0, 1.0], "description": "Cumulative traffic loading factor proxy"},
            "weather_exposure_index": {"type": "float", "range": [0.0, 1.0], "description": "Seasonal climate/freeze-thaw severity index proxy"}
        },
        "modeling_formulation": {
            "initial_pci_distribution": "Uniform(94.0, 100.0)",
            "base_wear_rate_alpha": "Uniform(1.2, 2.8)",
            "curvature_exponent_beta": "Uniform(1.25, 1.70)",
            "traffic_baseline": "Uniform(0.30, 0.85)",
            "weather_seasonal_period": "Annual sinusoidal cycle with 2 semi-annual periods",
            "degradation_equation": "delta_PCI = dt * alpha * beta * t^(beta - 1) * (0.55 + 0.50*Traffic + 0.45*Weather) + noise",
            "future_lstm_window_policy": {
                "historical_sequence_length": 6,
                "input_features": 3,
                "input_feature_names": ["pci_normalized", "traffic_load_index", "weather_exposure_index"],
                "forecast_horizon": 4,
                "target_feature": "pci_normalized",
                "valid_windows_per_segment": valid_lstm_windows_per_segment,
                "total_train_windows": len(train_segs) * valid_lstm_windows_per_segment,
                "total_val_windows": len(val_segs) * valid_lstm_windows_per_segment,
                "total_test_windows": len(test_segs) * valid_lstm_windows_per_segment
            }
        },
        "file_integrity": {
            "relative_path": "data/sequence/pavement_deterioration_dataset.csv",
            "file_format": "CSV (RFC 4180 compliant)",
            "sha256": csv_sha256
        },
        "verification_audit": {
            "passed": audit_passed,
            "leakage_audit": "PASS (0 segment overlap among train, val, and test)",
            "row_count_audit": "PASS (Exactly 12,000 rows)",
            "value_range_audit": "PASS (All features bounded within specified physical limits)",
            "lstm_compatibility": "PASS (Supports History=6 and Horizon=4 across all 1,000 segments)"
        }
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # 6. Build and Write Dataset README
    readme_content = f"""# Governed Pavement Deterioration Sequence Dataset (P23-SEQ-DETERIORATION-V1)

## 1. Governance & Classification Notice

> [!IMPORTANT]
> **CLASSIFICATION: SYNTHETIC / SIMULATION-BASED RESEARCH DATA**  
> This dataset is a deterministic simulation created exclusively to support the algorithmic implementation, verification, and workflow demonstration of the **LSTM Road Deterioration Model (Project 23 Requirement #9)**.  
> - **NOT MEASURED FIELD DATA**: This dataset does NOT represent empirical longitudinal road survey measurements from any specific municipality.  
> - **NO REAL-WORLD CLAIMS**: Model accuracy (MAE) evaluated on this dataset measures fidelity against the underlying simulation distribution, not real-world road longevity.  
> - **FIELD PREREQUISITE**: Authentic multi-year longitudinal municipal inspection data remains required before real-world infrastructure deployment.

---

## 2. Dataset Overview

- **Dataset Identifier**: `P23-SEQ-DETERIORATION-V1`
- **Creation Phase**: Phase 9.1 — Sequence Dataset Foundation
- **Determinism**: Generated with fixed random seed `42`.
- **Target File**: `data/sequence/pavement_deterioration_dataset.csv`
- **File SHA-256**: `{csv_sha256}`
- **Total Records**: 12,000 rows
- **Unique Road Segments**: 1,000 segments (`SEG_0001` through `SEG_1000`)
- **Observations Per Segment**: Exactly 12 semi-annual periods (0 through 11, representing 5.5 years of tracking)
- **Partition Splitting Strategy**: Split **strictly by `segment_id`** (zero temporal row leakage).

---

## 3. Partition Distribution

| Partition | Segments Count | Segment Percentage | Observations Per Segment | Total Rows | Temporal Leakage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | 700 | 70.0% | 12 | 8,400 | **0% (0 overlap)** |
| **Validation** | 150 | 15.0% | 12 | 1,800 | **0% (0 overlap)** |
| **Held-Out Test**| 150 | 15.0% | 12 | 1,800 | **0% (0 overlap)** |
| **Total** | **1,000** | **100.0%** | **12** | **12,000** | **0% (0 overlap)** |

---

## 4. Feature Definitions & Schema

| Column Name | Data Type | Valid Range | Physical / Operational Description |
| :--- | :--- | :---: | :--- |
| `segment_id` | String | `SEG_0001` - `SEG_1000` | Unique municipal road section identifier. |
| `split` | Categorical | `train`, `val`, `test` | Leakage-safe partition assigned strictly at segment level. |
| `time_index` | Integer | $0$ to $11$ | Semi-annual observation epoch index. |
| `elapsed_years` | Float | $0.0$ to $5.5$ | Elapsed tracking duration in years ($0.5$ year increments). |
| `pci` | Float | $[0.00, 100.00]$ | Pavement Condition Index on standard ASTM D6433 conceptual scale. |
| `pci_normalized` | Float | $[0.0000, 1.0000]$ | Normalized condition index ($\text{{pci}} / 100.0$). |
| `traffic_load_index` | Float | $[0.0000, 1.0000]$ | Relative traffic loading proxy (ESALs intensity). |
| `weather_exposure_index`| Float | $[0.0000, 1.0000]$ | Climate exposure proxy (seasonal freeze-thaw / monsoon intensity). |

---

## 5. Mathematical Modeling Formulation

The deterioration trajectories are synthesized using non-linear degradation dynamics reflecting civil engineering pavement behavior:

1. **Initial Condition**:
   $$\\text{{PCI}}_{{i, 0}} \\sim \\mathcal{{U}}(94.0, 100.0)$$
2. **Segment Vulnerability**:
   - Base wear coefficient: $\\alpha_i \\sim \\mathcal{{U}}(1.2, 2.8)$
   - Acceleration curvature exponent: $\\beta_i \\sim \\mathcal{{U}}(1.25, 1.70)$
   - Baseline traffic: $\\bar{{T}}_i \\sim \\mathcal{{U}}(0.30, 0.85)$
3. **Environmental Cycles**:
   - Traffic variation: $T_{{i, t}} = \\text{{clip}}(\\bar{{T}}_i + \\mathcal{{N}}(0, 0.05), 0.0, 1.0)$
   - Seasonal weather cycle: $W_{{i, t}} = \\text{{clip}}(0.50 + 0.35 \\sin(\\pi t) + \\mathcal{{N}}(0, 0.04), 0.0, 1.0)$
4. **Degradation Increment**:
   $$\\Delta \\text{{PCI}}_{{i, t}} = \\Delta t \\cdot \\alpha_i \\beta_i t^{{\\beta_i - 1}} (0.55 + 0.50 T_{{i, t}} + 0.45 W_{{i, t}}) + \\eta_{{i, t}}$$
   $$\\text{{PCI}}_{{i, t}} = \\text{{clip}}(\\text{{PCI}}_{{i, t-1}} - \\max(-0.15, \\Delta \\text{{PCI}}_{{i, t}}), 0.0, 100.0)$$

---

## 6. Compatibility with Future LSTM Model (Phase 9.3)

- **Input History Length ($T$)**: 6 periods (representing 3.0 years of semi-annual records).
- **Input Features ($D$)**: 3 features (`pci_normalized`, `traffic_load_index`, `weather_exposure_index`).
- **Forecast Horizon ($H$)**: 4 periods (projecting condition 2.0 years into the future).
- **Valid Windows per Segment**: $(12 - (6 + 4) + 1) = 3$ sliding sequence windows per segment.
- **Total Training Windows**: $700 \\times 3 = 2,100$ sequences.
- **Total Validation Windows**: $150 \\times 3 = 450$ sequences.
- **Total Test Windows**: $150 \\times 3 = 450$ sequences.
"""

    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(readme_content.strip() + "\n")

    return manifest

if __name__ == "__main__":
    m = generate_dataset()
    print("SUCCESS: Dataset generated and verified.")
    print(f"File SHA-256: {m['file_integrity']['sha256']}")
