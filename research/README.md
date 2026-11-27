# Research Directory Policy
## Project 23 — Urban Pothole and Road Damage Assessment System

### Strict Separation: Research vs. Production
1. **Purpose**:
   This directory is reserved for offline research, exploratory Python scripts, Jupyter notebooks, model prototyping, and training harnesses.

2. **Hard Architectural Boundary**:
   As established in `docs/SRS.md` Section 18 and `docs/ARCHITECTURE.md` Section 1:
   - **Research / Offline Code** (`research/`, `experiments/`) operates in Python/PyTorch.
   - **Production Application Code** (`src/`, `include/`, `app/`) operates exclusively in ISO C++20 via CMake.
   - The C++ production application must not contain runtime dependencies on Python or PyTorch.

3. **Phase 2 Status**:
   No exploratory scripts are created in Phase 2; the directory structure establishes the architectural boundary for future research activities.
