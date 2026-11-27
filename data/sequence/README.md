# Governed Pavement Deterioration Sequence Dataset (P23-SEQ-DETERIORATION-V1)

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
- **File SHA-256**: `4dc722a2c606d22d35878ba6391db7e8a56dbd6c0d822bf6d699b0ccdc4611c5`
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
| `pci_normalized` | Float | $[0.0000, 1.0000]$ | Normalized condition index ($	ext{pci} / 100.0$). |
| `traffic_load_index` | Float | $[0.0000, 1.0000]$ | Relative traffic loading proxy (ESALs intensity). |
| `weather_exposure_index`| Float | $[0.0000, 1.0000]$ | Climate exposure proxy (seasonal freeze-thaw / monsoon intensity). |

---

## 5. Mathematical Modeling Formulation

The deterioration trajectories are synthesized using non-linear degradation dynamics reflecting civil engineering pavement behavior:

1. **Initial Condition**:
   $$\text{PCI}_{i, 0} \sim \mathcal{U}(94.0, 100.0)$$
2. **Segment Vulnerability**:
   - Base wear coefficient: $\alpha_i \sim \mathcal{U}(1.2, 2.8)$
   - Acceleration curvature exponent: $\beta_i \sim \mathcal{U}(1.25, 1.70)$
   - Baseline traffic: $\bar{T}_i \sim \mathcal{U}(0.30, 0.85)$
3. **Environmental Cycles**:
   - Traffic variation: $T_{i, t} = \text{clip}(\bar{T}_i + \mathcal{N}(0, 0.05), 0.0, 1.0)$
   - Seasonal weather cycle: $W_{i, t} = \text{clip}(0.50 + 0.35 \sin(\pi t) + \mathcal{N}(0, 0.04), 0.0, 1.0)$
4. **Degradation Increment**:
   $$\Delta \text{PCI}_{i, t} = \Delta t \cdot \alpha_i \beta_i t^{\beta_i - 1} (0.55 + 0.50 T_{i, t} + 0.45 W_{i, t}) + \eta_{i, t}$$
   $$\text{PCI}_{i, t} = \text{clip}(\text{PCI}_{i, t-1} - \max(-0.15, \Delta \text{PCI}_{i, t}), 0.0, 100.0)$$

---

## 6. Compatibility with Future LSTM Model (Phase 9.3)

- **Input History Length ($T$)**: 6 periods (representing 3.0 years of semi-annual records).
- **Input Features ($D$)**: 3 features (`pci_normalized`, `traffic_load_index`, `weather_exposure_index`).
- **Forecast Horizon ($H$)**: 4 periods (projecting condition 2.0 years into the future).
- **Valid Windows per Segment**: $(12 - (6 + 4) + 1) = 3$ sliding sequence windows per segment.
- **Total Training Windows**: $700 \times 3 = 2,100$ sequences.
- **Total Validation Windows**: $150 \times 3 = 450$ sequences.
- **Total Test Windows**: $150 \times 3 = 450$ sequences.
