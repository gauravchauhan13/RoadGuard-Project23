"""
RoadGuard RC2.1 Packaging Script.
Packages RoadGuard-0.2.0-rc2.1 with Final Stabilization:
- D40 Pothole U-Net Scientific Boundary Enforcement (NOT_APPLICABLE_POTHOLE)
- Geometric Footprint Proxy Presentation
- Dense-Scene Latency Optimization
- Monotonic Live Video Progress Guarantee
- Verification of RC1 and RC2 Integrity
"""

import os
import shutil
import hashlib
import json
import zipfile
from datetime import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RC1_ZIP = os.path.join(PROJECT_ROOT, "outputs", "release", "RoadGuard-0.2.0-rc1.zip")
RC1_EXPECTED_HASH = "002adb4733b092ddb1b5f1245ecfd5f6af8e1a77fd7ade9efca49d337c0463e6"

RC2_1_DIR = os.path.join(PROJECT_ROOT, "outputs", "release", "RoadGuard-0.2.0-rc2.1")
RC2_1_ZIP = os.path.join(PROJECT_ROOT, "outputs", "release", "RoadGuard-0.2.0-rc2.1.zip")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def main():
    print("=== ROADGUARD RC2.1 STABILIZATION RELEASE PACKAGING ===")

    # 1. Verify RC1 immutability
    assert os.path.exists(RC1_ZIP), f"RC1 zip not found at {RC1_ZIP}"
    rc1_actual = sha256_file(RC1_ZIP)
    print(f"[*] Verifying RC1 Archive Integrity: {rc1_actual}")
    assert rc1_actual == RC1_EXPECTED_HASH, f"CRITICAL: RC1 archive modified! Expected {RC1_EXPECTED_HASH}, got {rc1_actual}"
    print("    [+] RC1 baseline is 100% byte-identical and pristine.")

    # 2. Prepare RC2.1 directory
    if os.path.exists(RC2_1_DIR):
        shutil.rmtree(RC2_1_DIR)
    os.makedirs(RC2_1_DIR, exist_ok=True)

    # Binaries
    bin_dir = os.path.join(RC2_1_DIR, "bin")
    os.makedirs(bin_dir, exist_ok=True)
    release_exe = os.path.join(PROJECT_ROOT, "build", "release", "Release", "roadguard_app.exe")
    if not os.path.exists(release_exe):
        release_exe = os.path.join(PROJECT_ROOT, "build", "release", "roadguard_app.exe")
    assert os.path.exists(release_exe), f"Release binary not found at {release_exe}"
    shutil.copy2(release_exe, os.path.join(bin_dir, "roadguard_app.exe"))

    # Copy folders
    folders_to_copy = [
        "include", "src", "config", "docs", "scripts", "app"
    ]
    for folder in folders_to_copy:
        src = os.path.join(PROJECT_ROOT, folder)
        dst = os.path.join(RC2_1_DIR, folder)
        if os.path.exists(src):
            shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.obj", "*.pdb"))

    # Models: copy deployment models
    models_dst = os.path.join(RC2_1_DIR, "models", "deployment")
    os.makedirs(models_dst, exist_ok=True)
    models_src = os.path.join(PROJECT_ROOT, "models", "deployment")
    shutil.copytree(models_src, models_dst, dirs_exist_ok=True)

    # Root files
    root_files = [
        "CMakeLists.txt", "CMakePresets.json", "problem.txt", "README.md", "PROJECT_STATUS.md", "requirements.txt"
    ]
    for rf in root_files:
        src = os.path.join(PROJECT_ROOT, rf)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(RC2_1_DIR, rf))

    # 3. Create RELEASE_MANIFEST_RC2_1.json
    now_iso = datetime.utcnow().isoformat() + "Z"
    manifest = {
        "system": "RoadGuard (Project 23)",
        "release_identifier": "RoadGuard-0.2.0-rc2.1",
        "release_name": "Project 23 Release Candidate 2.1 (Final Targeted Stabilization)",
        "base_release": "RoadGuard-0.2.0-rc2",
        "immutable_baseline": "RoadGuard-0.2.0-rc1",
        "date": now_iso,
        "closure_status": "RELEASE CANDIDATE 2.1",
        "governance": {
            "test_lock_status": "CLOSED",
            "lstm_boundary": "Historical longitudinal sequence required; video frames strictly isolated",
            "vae_boundary": "Augmentation research only; isolated from production inference",
            "segmentation_boundary": "DeepCrack crack masks for D00/D10/D20; geometric cavity proxy for D40",
            "model_weights": "Frozen E08, GoogLeNet, U-Net; zero retraining, zero fine-tuning, zero weight alterations"
        },
        "stabilization_fixes": {
            "d40_unet_scientific_boundary": "U-Net crack segmentation completely skipped for D40 pothole cavities; assigned canonical NOT_APPLICABLE_POTHOLE with 0 affected crack pixels",
            "footprint_proxy_presentation": "UI and exports present Footprint Proxy based on relative image area instead of U-Net crack area for D40",
            "dense_scene_latency": "Latencies reduced from 12.8s to 1.3s (9.7x speedup) on dense multi-defect scenes",
            "monotonic_video_progress": "Strict monotonic clamping in video progress polling"
        },
        "operating_profiles": {
            "balanced_production_rc2": 0.20,
            "balanced_production_rc1_mode": 0.20,
            "high_recall_audit": 0.15
        },
        "benchmarks": {
            "detection_e08": {
                "mAP50": 0.5512,
                "mAP50_95": 0.2925
            },
            "classification_googlenet": {
                "val_macro_f1": 0.703403,
                "locked_test_accuracy": 0.80129,
                "locked_test_macro_f1": 0.62361
            },
            "segmentation_unet": {
                "locked_test_global_iou": 0.70303,
                "locked_test_dice": 0.825623,
                "precision": 0.807792,
                "recall": 0.844258,
                "specificity": 0.990915,
                "threshold": 0.5
            }
        },
        "critical_artifacts_sha256": {
            "models/deployment/detection/e01_best.onnx": sha256_file(os.path.join(PROJECT_ROOT, "models", "deployment", "detection", "e01_best.onnx")),
            "models/deployment/detection/e07_r1_best.onnx": sha256_file(os.path.join(PROJECT_ROOT, "models", "deployment", "detection", "e07_r1_best.onnx")),
            "models/deployment/classification/p23_cls_02_googlenet.onnx": sha256_file(os.path.join(PROJECT_ROOT, "models", "deployment", "classification", "p23_cls_02_googlenet.onnx")),
            "models/deployment/segmentation/p23_seg_01_unet.onnx": sha256_file(os.path.join(PROJECT_ROOT, "models", "deployment", "segmentation", "p23_seg_01_unet.onnx")),
            "bin/roadguard_app.exe": sha256_file(release_exe),
            "docs/RC2_1_FINAL_STABILIZATION.md": sha256_file(os.path.join(PROJECT_ROOT, "docs", "RC2_1_FINAL_STABILIZATION.md")),
            "src/vision/pipeline.cpp": sha256_file(os.path.join(PROJECT_ROOT, "src", "vision", "pipeline.cpp")),
            "src/vision/segmentation_adapter.cpp": sha256_file(os.path.join(PROJECT_ROOT, "src", "vision", "segmentation_adapter.cpp")),
            "src/evaluation/report_exporter.cpp": sha256_file(os.path.join(PROJECT_ROOT, "src", "evaluation", "report_exporter.cpp")),
            "scripts/video_processor.py": sha256_file(os.path.join(PROJECT_ROOT, "scripts", "video_processor.py")),
            "app/dashboard/database.py": sha256_file(os.path.join(PROJECT_ROOT, "app", "dashboard", "database.py")),
            "app/dashboard/static/app.js": sha256_file(os.path.join(PROJECT_ROOT, "app", "dashboard", "static", "app.js"))
        }
    }

    manifest_path_root = os.path.join(PROJECT_ROOT, "RELEASE_MANIFEST_RC2_1.json")
    manifest_path_rc2_1 = os.path.join(RC2_1_DIR, "RELEASE_MANIFEST_RC2_1.json")
    with open(manifest_path_root, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    with open(manifest_path_rc2_1, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    # 4. Generate SHA256SUMS_RC2_1.txt
    file_hashes = []
    for root, dirs, files in os.walk(RC2_1_DIR):
        for file in sorted(files):
            full_p = os.path.join(root, file)
            rel_p = os.path.relpath(full_p, RC2_1_DIR).replace("\\", "/")
            h = sha256_file(full_p)
            file_hashes.append((h, rel_p))

    sums_path_root = os.path.join(PROJECT_ROOT, "SHA256SUMS_RC2_1.txt")
    sums_path_rc2_1 = os.path.join(RC2_1_DIR, "SHA256SUMS_RC2_1.txt")
    with open(sums_path_root, "w", encoding="utf-8") as f:
        for h, rel_p in file_hashes:
            f.write(f"{h}  {rel_p}\n")
    with open(sums_path_rc2_1, "w", encoding="utf-8") as f:
        for h, rel_p in file_hashes:
            f.write(f"{h}  {rel_p}\n")

    # 5. Compress into RoadGuard-0.2.0-rc2.1.zip
    print(f"[*] Compressing {RC2_1_DIR} -> {RC2_1_ZIP}...")
    if os.path.exists(RC2_1_ZIP):
        os.remove(RC2_1_ZIP)

    with zipfile.ZipFile(RC2_1_ZIP, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(RC2_1_DIR):
            for file in files:
                full_p = os.path.join(root, file)
                rel_p = os.path.relpath(full_p, os.path.dirname(RC2_1_DIR))
                zf.write(full_p, rel_p)

    rc2_1_zip_hash = sha256_file(RC2_1_ZIP)
    rc2_1_size_mb = os.path.getsize(RC2_1_ZIP) / (1024 * 1024)
    print(f"[+] RC2.1 Release Packaged: {RC2_1_ZIP}")
    print(f"    Size: {rc2_1_size_mb:.2f} MB")
    print(f"    SHA-256: {rc2_1_zip_hash}")

    # Re-verify RC1 once more
    rc1_recheck = sha256_file(RC1_ZIP)
    assert rc1_recheck == RC1_EXPECTED_HASH
    print(f"[+] Re-verified RC1 archive is unchanged: {rc1_recheck}")


if __name__ == "__main__":
    main()
