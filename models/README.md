# Models Directory Policy
## Project 23 — Urban Pothole and Road Damage Assessment System

### Authoritative Scientific Archive vs. Deployment Models
1. **Authoritative Frozen Reference**:
   The immutable, scientifically locked RoadGuard E08 research baseline is located strictly in:
   `Project23_RoadGuard_E08_Frozen/`
   Containing:
   - `models/e01_best.pt` (SHA256: `acbca4937256d3f518e3413fe0e5a0c4fa8a9bc4f8f97bfc56b96e438a95bab0`)
   - `models/e07_r1_best.pt` (SHA256: `e92a0d16b5543eab5abafeef35e973b5e5cfbf6dc0185637200424943095f51d`)
   - `config/e08_frozen_config.json`
   - Complete pre-test lock and final locked-test closure records.

2. **Role of this `models/` Directory**:
   This directory is reserved for **production deployment artifacts** (e.g., exported ONNX models, TensorRT engines, or validated C++ deployment weights) generated in future phases.

3. **Equivalence Validation Requirement**:
   In strict accordance with Phase 1 SRS requirements, **no deployment model checkpoint shall be assumed equivalent to the PyTorch reference implementation**. Any converted ONNX or C++ runtime model placed here must pass numerical parity validation (coordinate divergence $< 1.0$ px, confidence divergence $< 10^{-3}$, zero routing divergence) against the authoritative frozen PyTorch weights before acceptance.

4. **Phase 2 Status**:
   No model conversions, retraining, or checkpoint duplications are performed during Phase 2.
