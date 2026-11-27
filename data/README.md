# Data Directory Structure and Governance Policy
## Project 23 — Urban Pothole and Road Damage Assessment System
### Industry Domain: Municipal Infrastructure

---

### 1. Data Governance and Storage Policy
1. **Git Repository Policy**:
   In strict compliance with professional engineering standards and Phase 1 specifications (`docs/SRS.md` DR-001 through DR-007):
   - **Large media assets (raw road videos, high-resolution image archives, dense annotation tensors) must NEVER be committed directly to Git.**
   - All bulk data paths under `data/raw/`, `data/processed/`, and `data/splits/` are ignored by `.gitignore`.

2. **Version-Controlled Governance Metadata**:
   This directory maintains version-controlled data schemas, formal templates, and governance metadata:
   - `schemas/`: Machine-readable JSON Schemas (Draft 2020-12) validating data manifests, legal provenance, GPS telemetry, and version manifests.
   - `templates/`: Canonical CSV headers and template files for manifests, provenance logs, and dataset version descriptors.
   - `manifests/`: Future version-controlled manifest index files and partition checksums.

3. **Directory Structure**:
   ```
   data/
   ├── README.md                           <- This governance and directory reference
   ├── schemas/                            <- Machine-readable validation schemas
   │   ├── manifest.schema.json            <- Master dataset manifest schema
   │   ├── provenance.schema.json          <- Provenance and legal licensing schema
   │   ├── gps.schema.json                 <- Geospatial telemetry and synchronization schema
   │   └── dataset_version.schema.json     <- Dataset release version descriptor schema
   ├── templates/                          <- CSV and JSON structural templates
   │   ├── master_manifest.csv             <- Header-only CSV manifest template
   │   ├── master_manifest.example.csv     <- Synthetic manifest examples (NOT real data)
   │   ├── provenance.csv                  <- Header-only CSV provenance template
   │   ├── provenance.example.csv          <- Synthetic provenance examples (NOT real data)
   │   └── dataset_version.json            <- Template with placeholder/TBD values
   └── (raw/, processed/, manifests/)      <- Ignored by Git; populated during data acquisition
   ```

4. **Historical Frozen E08 Separation**:
   The frozen RoadGuard E08 experiment (`Project23_RoadGuard_E08_Frozen/`) is completely frozen and closed.
   - The 1,615 locked test images evaluated in E08 must never be repurposed for training, model selection, or hyperparameter sweeps.
   - Historical E08 scientific evidence is documented separately from new Project 23 datasets.

5. **Phase 3 Status**:
   - Governance framework, schemas, templates, and readiness audits established.
   - No raw image or video data is downloaded or fabricated in Phase 3.
