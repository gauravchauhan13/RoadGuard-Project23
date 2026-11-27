# Experiments Directory Policy
## Project 23 — Urban Pothole and Road Damage Assessment System

### Scientific Experiment Governance
1. **E08 is Permanently Closed**:
   The RoadGuard E08 experiment is formally recorded as `CLOSED` in `Project23_RoadGuard_E08_Frozen/records/E08_EXPERIMENT_CLOSURE.json`.
   - No post-test tuning or threshold adjustment is permitted.
   - No retraining of specialist E01 or E07-R1 is permitted under the frozen E08 identity.

2. **New Experiment Identities**:
   Any new experimental investigation conducted in subsequent phases (e.g., architecture comparisons, optimizer ablations, LSTM deterioration modeling, or GAN/VAE generative augmentation) must be assigned a distinct, documented experiment identifier.

3. **Locked Test Data Protection**:
   The 1,615 locked test images (715 RDD2022 India + 900 HRP4K) and their 1,581 ground-truth annotations must never be used for feature engineering, hyperparameter sweeps, or model selection.

4. **Reproducibility Mandate**:
   Every new experiment logged here must record:
   - Git commit hash of the codebase.
   - Random seeds used for execution.
   - Pre-declared parameter search grids.
   - Environment and hardware metadata.
