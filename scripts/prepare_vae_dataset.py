#!/usr/bin/env python3
"""
prepare_vae_dataset.py

Constructs the governed VAE training and validation dataset for Project 23 Phase 9.4 (P23-VAE-01).

STRICT DATA GOVERNANCE POLICIES:
1. ONLY training and validation crops from the already-governed RDD2022 dataset are used.
2. ABSOLUTELY PROHIBITS any use of:
   - P23 classification locked-test crops (split == 'test')
   - P23 segmentation locked-test images/masks
   - E08 locked-test/quarantined images
   - Any test sample from any frozen vision benchmark
3. Provenance is audited directly against data/manifests/P23_CLS_V1_FROZEN_MANIFEST.csv.
4. Input patches are converted to grayscale, resized to 32x32, and normalized to [0, 1].
"""

import os
import sys
import csv
import struct
import hashlib
import json
from pathlib import Path
from PIL import Image
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "data" / "manifests" / "P23_CLS_V1_FROZEN_MANIFEST.csv"
OUTPUT_DIR = REPO_ROOT / "data" / "vae"

CLASS_MAP = {
    "D00": 0,
    "D10": 1,
    "D20": 2,
    "D40": 3
}

MAGIC = b"P23V"
TARGET_SIZE = (32, 32)
NUM_PIXELS = 32 * 32  # 1024

def sha256_file(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 70)
    print(" Project 23 — Phase 9.4 VAE Dataset Construction & Provenance Audit")
    print("=" * 70)

    if not MANIFEST_PATH.exists():
        print(f"ERROR: Classification manifest missing at {MANIFEST_PATH}")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Parse manifest and enforce zero-test contamination
    train_records = []
    val_records = []
    test_records_count = 0

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            split = row["split"]
            if split == "test":
                test_records_count += 1
                # STRICTLY PROHIBIT
                continue
            elif split == "train":
                train_records.append(row)
            elif split == "val":
                val_records.append(row)

    print(f"Manifest Audit Summary:")
    print(f"  - Total Eligible Train Crops: {len(train_records)}")
    print(f"  - Total Eligible Val Crops:   {len(val_records)}")
    print(f"  - Locked-Test Crops (EXCLUDED & LOCKED): {test_records_count}")

    assert test_records_count == 775, f"Expected 775 locked-test crops, got {test_records_count}"
    assert len(train_records) == 4327, f"Expected 4327 train crops, got {len(train_records)}"
    assert len(val_records) == 722, f"Expected 722 val crops, got {len(val_records)}"
    print("  [AUDIT PASS] ZERO test samples included. All test items quarantined.\n")

    # 2. Process and serialize binary datasets
    for split_name, records in [("train", train_records), ("val", val_records)]:
        out_bin = OUTPUT_DIR / f"vae_{split_name}_patches.bin"
        out_meta_csv = OUTPUT_DIR / f"vae_{split_name}_manifest.csv"

        print(f"Processing {split_name} partition ({len(records)} crops)...")

        class_counts = {c: 0 for c in CLASS_MAP}
        saved_samples = 0

        with open(out_bin, "wb") as fb, open(out_meta_csv, "w", newline="", encoding="utf-8") as fm:
            meta_writer = csv.writer(fm)
            meta_writer.writerow(["sample_id", "source_crop_path", "class_name", "class_id", "width", "height"])

            # Write header: Magic (4B), num_samples (uint32), num_pixels (uint32)
            fb.write(MAGIC)
            fb.write(struct.pack("<II", len(records), NUM_PIXELS))

            for row in records:
                crop_rel = row["crop_path"]
                crop_path = REPO_ROOT / crop_rel
                c_name = row["class_name"]
                c_id = CLASS_MAP.get(c_name, 0)
                sample_id = row["sample_id"]

                if not crop_path.exists():
                    print(f"ERROR: Crop file not found: {crop_path}")
                    sys.exit(1)

                # Open, convert to grayscale, resize to 32x32
                with Image.open(crop_path) as img:
                    orig_w, orig_h = img.size
                    gray_img = img.convert("L").resize(TARGET_SIZE, Image.Resampling.BILINEAR)
                    arr = np.asarray(gray_img, dtype=np.float32) / 255.0  # Normalized [0, 1]
                    flat_pixels = arr.flatten()

                # Pack: class_id (uint32), 1024 floats (float32)
                fb.write(struct.pack("<I", c_id))
                fb.write(flat_pixels.tobytes())

                class_counts[c_name] += 1
                saved_samples += 1

                meta_writer.writerow([sample_id, crop_rel, c_name, c_id, orig_w, orig_h])

        bin_hash = sha256_file(out_bin)
        bin_size_kb = out_bin.stat().st_size / 1024.0
        print(f"  -> Generated: {out_bin.name}")
        print(f"     Samples: {saved_samples} | Size: {bin_size_kb:.1f} KB")
        print(f"     SHA-256: {bin_hash}")
        print(f"     Class distribution: {class_counts}\n")

    # 3. Create comprehensive manifest JSON
    train_bin = OUTPUT_DIR / "vae_train_patches.bin"
    val_bin = OUTPUT_DIR / "vae_val_patches.bin"

    manifest_data = {
        "dataset_id": "P23-VAE-AUGMENTATION-DATASET-V1",
        "description": "Governed 32x32 grayscale defect crops for VAE representation learning and augmentation",
        "provenance": {
            "source_manifest": "data/manifests/P23_CLS_V1_FROZEN_MANIFEST.csv",
            "source_manifest_sha256": sha256_file(MANIFEST_PATH),
            "test_samples_included": 0,
            "quarantine_guarantee": "Strict zero-leakage filter applied. 775 locked-test crops excluded."
        },
        "specifications": {
            "channels": 1,
            "width": 32,
            "height": 32,
            "flattened_dimension": 1024,
            "pixel_normalization": "[0.0, 1.0]",
            "class_mapping": CLASS_MAP
        },
        "partitions": {
            "train": {
                "num_samples": len(train_records),
                "binary_file": "vae_train_patches.bin",
                "binary_sha256": sha256_file(train_bin),
                "file_size_bytes": train_bin.stat().st_size,
                "class_distribution": {c: sum(1 for r in train_records if r["class_name"] == c) for c in CLASS_MAP}
            },
            "val": {
                "num_samples": len(val_records),
                "binary_file": "vae_val_patches.bin",
                "binary_sha256": sha256_file(val_bin),
                "file_size_bytes": val_bin.stat().st_size,
                "class_distribution": {c: sum(1 for r in val_records if r["class_name"] == c) for c in CLASS_MAP}
            }
        }
    }

    manifest_json_path = OUTPUT_DIR / "manifest.json"
    with open(manifest_json_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    print(f"Governed Manifest written to: {manifest_json_path}")
    print("=" * 70)
    print(" VAE DATASET CONSTRUCTION & AUDIT COMPLETE — READY FOR C++ VAE TRAINING")
    print("=" * 70)

if __name__ == "__main__":
    main()
