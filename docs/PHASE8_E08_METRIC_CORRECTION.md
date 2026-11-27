# Phase 8 Audit Record: Critical Scientific-Integrity Correction of Historical RoadGuard E08 Metrics

## 1. Problem Discovered

During a scientific integrity review of the Phase 8 experiment registry and documentation, an error was identified in the representation of historical RoadGuard baseline metrics:
- The historical RoadGuard mAP50-95 values for models E01, E07-R1, and E08 were incorrectly stated as:
  - `E01 = 0.4820`
  - `E07-R1 = 0.5640`
  - `E08 = 0.5810`
- These values did **not** represent the authoritative final locked-test evaluation metrics recorded in the frozen RoadGuard E08 package (`Project23_RoadGuard_E08_Frozen/`).
- Stating these values as the final locked-test $mAP_{50-95}$ violated scientific reproducibility, traceability, and the governance requirements of Project 23.

---

## 2. Authoritative Source Files Consulted

To resolve the discrepancy with absolute scientific precision, the complete frozen RoadGuard E08 historical package was inspected:

1. `Project23_RoadGuard_E08_Frozen/config/e08_frozen_config.json`
2. `Project23_RoadGuard_E08_Frozen/records/E08_PRETEST_FREEZE.json`
3. `Project23_RoadGuard_E08_Frozen/records/E08_EXPERIMENT_CLOSURE.json`
4. `Project23_RoadGuard_E08_Frozen/results/E08_FINAL_LOCKED_TEST_RESULTS.json`
5. `Project23_RoadGuard_E08_Frozen/results/E08_FINAL_LOCKED_TEST_SUMMARY.csv`
6. `Project23_RoadGuard_E08_Frozen/results/E08_FINAL_LOCKED_TEST_CLASS_AP.csv`
7. `Project23_RoadGuard_E08_Frozen/SHA256SUMS.json`

---

## 3. Authoritative Final Locked-Test Ground Truth

The frozen results in `results/E08_FINAL_LOCKED_TEST_RESULTS.json` and `results/E08_FINAL_LOCKED_TEST_SUMMARY.csv` establish the true, unalterable metrics evaluated on the combined locked-test partition (1,615 images: 715 RDD2022 India + 900 HRP4K, with 1,581 ground-truth annotations):

| Model / System | Architecture | Locked-Test $mAP_{50}$ | Authoritative Locked-Test $mAP_{50-95}$ | Final Locked-Test Rank | Relative Gain over E01 | Relative Gain over E07-R1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **E01** (Baseline) | YOLOv8n @ 640px | **0.457526** | **0.245635** | Rank 2 | Baseline | +51.40% |
| **E07-R1** (Specialist) | YOLO11n @ 960px | **0.364323** | **0.162243** | Rank 3 | -33.95% | Baseline |
| **E08** (Ensemble Router) | Routed Ensemble | **0.543951** | **0.292505** | **Rank 1** | **+19.08%** | **+80.29%** |

### Router Specification:
- **Decision Rule**:
  $$\Delta D40_{max} = \text{confidence}_{E07\text{-}R1}(D40) - \text{confidence}_{E01}(D40)$$
  $$\text{IF } \Delta D40_{max} > 0.050 \implies \text{SELECT } E07\text{-}R1, \quad \text{ELSE } \implies \text{SELECT } E01$$
- **Pre-Test Fixed Threshold**: $0.050$ (selected exclusively on validation data prior to test evaluation; no post-test tuning permitted).
- **Status**: CLOSED and FROZEN.

---

## 4. Files Corrected

1. `experiments/EXPERIMENT_REGISTRY.csv`:
   - Updated schema to provide explicit columns for `split`, `metric_name`, and `metric_value`.
   - Updated historical rows for E01, E07-R1, and E08 to record the authoritative locked-test values:
     - `E01`: `locked_test_mAP50-95 = 0.245635`
     - `E07-R1`: `locked_test_mAP50-95 = 0.162243`
     - `E08`: `locked_test_mAP50-95 = 0.292505`
   - Clearly labeled the metric as `locked_test_mAP50-95` to eliminate ambiguity.
2. `docs/PHASE8_IMPLEMENTATION_REPORT.md`:
   - Updated Section 5 table and explanatory notes with the improved registry schema and authoritative locked-test metrics.
3. `docs/PHASE8_AUDIT.md`:
   - Updated item 30 of the 33-point audit to certify verification of the corrected registry schema and historical baseline metrics.
4. `docs/VISION_ARCHITECTURE_CANDIDATES.md`:
   - Added Section 3.4 authoritative subsection explicitly documenting the frozen locked-test metrics ($mAP_{50} = 0.543951, mAP_{50-95} = 0.292505$) and relative gains (+19.08%, +80.29%).

---

## 5. Registry Schema Improvements

To prevent future ambiguity between different evaluation splits (validation vs locked-test) and metric formulations ($mAP_{50}$ vs $mAP_{50-95}$), the registry schema was enhanced while preserving backwards compatibility with automated C++ test assertions:

```csv
experiment_id,phase,model_or_algorithm,architecture,dataset,split,metric_name,metric_value,status,artifact_location,notes
```

- Mandatory C++ test columns (`experiment_id`, `architecture`, `status`) are fully preserved.
- New columns (`split`, `metric_name`, `metric_value`) enforce rigorous provenance for every registered experiment.

---

## 6. Workspace Search and Remaining Occurrences Analysis

An exhaustive search across the entire workspace root was conducted for the incorrect values:
- `0.4820`: **0 matches** found in any project file or documentation.
- `0.5640`: **0 matches** found in any project file or documentation.
- `0.5810`: **0 matches** found in any project file or documentation.

A targeted search for partial substrings (`482`, `564`, `581`) identified the following valid, non-erroneous occurrences:
1. `outputs/phase6/optimizer_comparison/momentum_history.csv`: Line contains `100.564200` (elapsed execution time in milliseconds during Phase 6 optimization testing). Categorized as **Legitimate metric in different evaluation context (Category A)**.
2. `Project23_RoadGuard_E08_Frozen/results/E08_FINAL_LOCKED_TEST_RESULTS.json`: `"boxes": 1581` (the exact number of ground-truth test annotations in the combined locked test split). Categorized as **Legitimate test ground-truth count**.
3. `experiments/README.md`, `docs/DATASET_CARD.md`, `docs/DATA_READINESS.md`: Text references to `1,581` ground-truth test boxes.

Search for the authoritative ground-truth values confirmed clean occurrences in:
- `experiments/EXPERIMENT_REGISTRY.csv`: `0.245635`, `0.162243`, `0.292505`
- `docs/PHASE8_IMPLEMENTATION_REPORT.md`: `0.245635`, `0.162243`, `0.292505`
- `docs/PHASE8_AUDIT.md`: `0.245635`, `0.162243`, `0.292505`
- `docs/VISION_ARCHITECTURE_CANDIDATES.md`: `0.245635`, `0.162243`, `0.292505`
- `docs/ACCEPTANCE_CRITERIA.md`, `docs/REQUIREMENTS_GAP_ANALYSIS.md`, `docs/SRS.md`, `docs/PHASE1_AUDIT.md`: `0.245635`, `0.162243`, `0.292505`

---

## 7. Frozen E08 Cryptographic Verification

All files in the frozen package were verified against `Project23_RoadGuard_E08_Frozen/SHA256SUMS.json`:

| File Path | Expected SHA-256 Hash | Actual SHA-256 Hash | Verification Status |
| :--- | :--- | :--- | :---: |
| `models/e01_best.pt` | `acbca4937256d3f518e3413fe0e5a0c4fa8a9bc4f8f97bfc56b96e438a95bab0` | `acbca4937256d3f518e3413fe0e5a0c4fa8a9bc4f8f97bfc56b96e438a95bab0` | **PASS** |
| `models/e07_r1_best.pt` | `e92a0d16b5543eab5abafeef35e973b5e5cfbf6dc0185637200424943095f51d` | `e92a0d16b5543eab5abafeef35e973b5e5cfbf6dc0185637200424943095f51d` | **PASS** |
| `config/e08_frozen_config.json` | `a14dcd4df27276d54ecad8e35218f85e025b6655adeeb4f0410f1bee19ee65aa` | `a14dcd4df27276d54ecad8e35218f85e025b6655adeeb4f0410f1bee19ee65aa` | **PASS** |
| `records/E08_EXPERIMENT_CLOSURE.json` | `b597010274f78733beee76732a9c60ea14949b5aae1ea95e6df4b2a4a8bb4b11` | `b597010274f78733beee76732a9c60ea14949b5aae1ea95e6df4b2a4a8bb4b11` | **PASS** |
| `records/E08_PRETEST_FREEZE.json` | `9a8f220bd1ec57cc691cfa5105e92019d389ff2601f8493c85d44491958021c7` | `9a8f220bd1ec57cc691cfa5105e92019d389ff2601f8493c85d44491958021c7` | **PASS** |
| `results/E08_FINAL_LOCKED_TEST_RESULTS.json` | `f59990b7952458a230554c304d169ebfa11631520146059c4a861d8b99d5f7fa` | `f59990b7952458a230554c304d169ebfa11631520146059c4a861d8b99d5f7fa` | **PASS** |
| `results/E08_FINAL_LOCKED_TEST_SUMMARY.csv` | `08527a0225d3a54d633c706ff77873bf3e7b165275685a730995fa6554e45c71` | `08527a0225d3a54d633c706ff77873bf3e7b165275685a730995fa6554e45c71` | **PASS** |
| `results/E08_FINAL_LOCKED_TEST_CLASS_AP.csv` | `fe166164ae15a0c102a0a382c7f5bf777e38ba514fa616cb17e889b9d36589d8` | `fe166164ae15a0c102a0a382c7f5bf777e38ba514fa616cb17e889b9d36589d8` | **PASS** |

**Package Integrity**: **100% BYTE-IDENTICAL (PERFECT)**.

---

## 8. Scientific-Integrity Conclusion

The critical correction is complete:
1. All historical RoadGuard metrics in `experiments/EXPERIMENT_REGISTRY.csv` and project documentation are aligned with the authoritative locked-test evaluation ground truth.
2. The experiment registry schema now enforces unambiguous split and metric reporting.
3. No model retraining, re-evaluation, or code modification outside documentation and registry synchronization occurred.
4. The Phase 8 status remains truthfully designated as **COMPLETE WITH DATA BLOCKERS** (Requirements #7 and #8 remain PARTIAL).
