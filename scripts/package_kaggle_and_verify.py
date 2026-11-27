import os
import shutil
import json
import hashlib
import zipfile
import pandas as pd

def get_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

def get_dir_size(path):
    total = 0
    for root, dirs, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total

def main():
    print("=== Packaging Kaggle Bundles & Verification ===")
    
    os.makedirs("kaggle_packages/P23_CLS_V1", exist_ok=True)
    os.makedirs("kaggle_packages/P23_SEG_V1", exist_ok=True)
    os.makedirs("kaggle", exist_ok=True)
    
    # -------------------------------------------------------------
    # 1. Package P23_CLS_V1
    # -------------------------------------------------------------
    print("\n1. Assembling kaggle_packages/P23_CLS_V1...")
    cls_pkg_dir = "kaggle_packages/P23_CLS_V1"
    
    # Copy derived classification data
    dst_data = os.path.join(cls_pkg_dir, "data")
    if os.path.exists(dst_data):
        shutil.rmtree(dst_data)
    shutil.copytree("data/derived/p23_rdd2022_classification_v1", dst_data)
    
    # Copy metadata and configs
    shutil.copy("data/manifests/P23_CLS_V1_FROZEN_MANIFEST.csv", os.path.join(cls_pkg_dir, "P23_CLS_V1_FROZEN_MANIFEST.csv"))
    shutil.copy("data/manifests/P23_CLS_V1_SPLIT_SUMMARY.json", os.path.join(cls_pkg_dir, "P23_CLS_V1_SPLIT_SUMMARY.json"))
    shutil.copy("experiments/phase8b/P23-CLS-01_CONFIG.json", os.path.join(cls_pkg_dir, "P23-CLS-01_CONFIG.json"))
    shutil.copy("experiments/phase8b/P23-CLS-02_CONFIG.json", os.path.join(cls_pkg_dir, "P23-CLS-02_CONFIG.json"))
    shutil.copy("data/archives/rdd2022_india/processed/rdd2022_india_phase1_v1/class_map.json", os.path.join(cls_pkg_dir, "class_map.json"))
    
    # Create README.md
    with open(os.path.join(cls_pkg_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("""# Project 23 — P23-CLS-v1 Kaggle Training Dataset & Configuration Package
**Task:** Urban Road Damage Defect Classification (4-Class Object-Crop)  
**Taxonomy:** D00 (Longitudinal Crack), D10 (Transverse Crack), D20 (Alligator Crack), D40 (Pothole)  
**Dataset Version:** `P23_CLS_V1` (Frozen Baseline)  
**Manifest SHA256:** `6c4ccb292597241f99dccbf442617b1fe2d6e66501e9ab594ea87b2baae95ec9`

## Split Accounting:
- **Train:** 4,327 crops (2,038 source images) | D00: 970, D10: 43, D20: 1,301, D40: 2,013
- **Validation:** 722 crops (339 source images) | D00: 168, D10: 7, D20: 205, D40: 342
- **Test:** 775 crops (340 source images) | D00: 186, D10: 7, D20: 214, D40: 368
- **Quarantined Historical Test Images:** 1,237 images (Strictly protected from training)

## Group-Leakage Protection:
All crops originating from the same parent source image belong exclusively to the same split.

## Primary Model Selection Metric:
Validation Macro F1 (due to class imbalance, especially rare class D10). Test split is strictly reporting-only.
""")

    # Create ZIP archive
    print("Creating P23_CLS_V1_KAGGLE.zip...")
    cls_zip_p = "kaggle_packages/P23_CLS_V1_KAGGLE.zip"
    with zipfile.ZipFile(cls_zip_p, 'w', zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(cls_pkg_dir):
            for file in files:
                full_p = os.path.join(root, file)
                rel_p = os.path.relpath(full_p, cls_pkg_dir)
                zf.write(full_p, rel_p)
                
    cls_zip_sha256 = get_sha256(cls_zip_p)
    print(f"P23_CLS_V1_KAGGLE.zip created (Size: {os.path.getsize(cls_zip_p) / (1024*1024):.2f} MB, SHA256: {cls_zip_sha256})")

    # -------------------------------------------------------------
    # 2. Package P23_SEG_V1
    # -------------------------------------------------------------
    print("\n2. Assembling kaggle_packages/P23_SEG_V1...")
    seg_pkg_dir = "kaggle_packages/P23_SEG_V1"
    
    dst_seg_data = os.path.join(seg_pkg_dir, "data")
    if os.path.exists(dst_seg_data):
        shutil.rmtree(dst_seg_data)
    shutil.copytree("data/derived/p23_deepcrack_segmentation_v1", dst_seg_data)
    
    shutil.copy("data/manifests/P23_SEG_V1_FROZEN_MANIFEST.csv", os.path.join(seg_pkg_dir, "P23_SEG_V1_FROZEN_MANIFEST.csv"))
    shutil.copy("data/manifests/P23_SEG_V1_SPLIT_SUMMARY.json", os.path.join(seg_pkg_dir, "P23_SEG_V1_SPLIT_SUMMARY.json"))
    shutil.copy("experiments/phase8b/P23-SEG-01_CONFIG.json", os.path.join(seg_pkg_dir, "P23-SEG-01_CONFIG.json"))
    
    with open(os.path.join(seg_pkg_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("""# Project 23 — P23-SEG-v1 Kaggle Training Dataset & Configuration Package
**Task:** Urban Pavement Crack Semantic Segmentation (Pixel-Level Binary)  
**Dataset Version:** `P23_SEG_V1` (Frozen Baseline)  
**Mask Encoding:** 0 = Background Pavement, 255 = Crack (binary uint8)  
**Manifest SHA256:** `9d30fe70d3cc15039d4c78971d1373f49b9c4da64bf4aae5c3a75da424490fd3`

## Split Accounting:
- **Train:** 240 image/mask pairs (derived from original train, average foreground ratio: 2.93%)
- **Validation:** 60 image/mask pairs (derived deterministically from original train, average foreground ratio: 2.86%)
- **Locked Test:** 237 image/mask pairs (original DeepCrack benchmark test partition; reporting-only)

## Loss Formulation:
BCEWithLogitsLoss + DiceLoss (50/50 weighted combination) to address the extreme ~3% foreground class imbalance.

## Primary Model Selection Metric:
Validation mean Intersection-over-Union (mIoU / IoU). Locked test is strictly reporting-only.
""")

    print("Creating P23_SEG_V1_KAGGLE.zip...")
    seg_zip_p = "kaggle_packages/P23_SEG_V1_KAGGLE.zip"
    with zipfile.ZipFile(seg_zip_p, 'w', zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(seg_pkg_dir):
            for file in files:
                full_p = os.path.join(root, file)
                rel_p = os.path.relpath(full_p, seg_pkg_dir)
                zf.write(full_p, rel_p)
                
    seg_zip_sha256 = get_sha256(seg_zip_p)
    print(f"P23_SEG_V1_KAGGLE.zip created (Size: {os.path.getsize(seg_zip_p) / (1024*1024):.2f} MB, SHA256: {seg_zip_sha256})")

    # -------------------------------------------------------------
    # 3. Comprehensive Package Verification
    # -------------------------------------------------------------
    print("\n3. Verifying Package Integrity...")
    
    # Verify CLS package
    cls_df = pd.read_csv("kaggle_packages/P23_CLS_V1/P23_CLS_V1_FROZEN_MANIFEST.csv")
    missing_cls_files = 0
    for p in cls_df['crop_path']:
        # relative to package
        rel_inside = p.replace("data/derived/p23_rdd2022_classification_v1/", "data/")
        pkg_fp = os.path.join(cls_pkg_dir, rel_inside)
        if not os.path.exists(pkg_fp):
            missing_cls_files += 1
            
    print(f"P23_CLS_V1: {len(cls_df)} manifest crops, Missing files in package: {missing_cls_files}")
    
    # Check parent image group leakage in CLS
    train_parents = set(cls_df[cls_df['split'] == 'train']['source_image_id'])
    val_parents = set(cls_df[cls_df['split'] == 'val']['source_image_id'])
    test_parents = set(cls_df[cls_df['split'] == 'test']['source_image_id'])
    
    leak_train_val = len(train_parents.intersection(val_parents))
    leak_train_test = len(train_parents.intersection(test_parents))
    leak_val_test = len(val_parents.intersection(test_parents))
    print(f"P23_CLS_V1 Source Image Group Leakage: Train-Val={leak_train_val}, Train-Test={leak_train_test}, Val-Test={leak_val_test}")

    # Verify SEG package
    seg_df = pd.read_csv("kaggle_packages/P23_SEG_V1/P23_SEG_V1_FROZEN_MANIFEST.csv")
    missing_seg_files = 0
    for p in seg_df['image_path']:
        rel_inside = p.replace("data/derived/p23_deepcrack_segmentation_v1/", "data/")
        pkg_fp = os.path.join(seg_pkg_dir, rel_inside)
        if not os.path.exists(pkg_fp):
            missing_seg_files += 1
    for p in seg_df['mask_path']:
        rel_inside = p.replace("data/derived/p23_deepcrack_segmentation_v1/", "data/")
        pkg_fp = os.path.join(seg_pkg_dir, rel_inside)
        if not os.path.exists(pkg_fp):
            missing_seg_files += 1
            
    print(f"P23_SEG_V1: {len(seg_df)} manifest pairs, Missing files in package: {missing_seg_files}")

    # Check DeepCrack leakage
    seg_train_ids = set(seg_df[seg_df['project23_split'] == 'train']['sample_id'])
    seg_val_ids = set(seg_df[seg_df['project23_split'] == 'val']['sample_id'])
    seg_test_ids = set(seg_df[seg_df['project23_split'] == 'test']['sample_id'])
    
    id_leak_tv = len(seg_train_ids.intersection(seg_val_ids))
    id_leak_tt = len(seg_train_ids.intersection(seg_test_ids))
    id_leak_vt = len(seg_val_ids.intersection(seg_test_ids))
    print(f"P23_SEG_V1 Sample ID Leakage: Train-Val={id_leak_tv}, Train-Test={id_leak_tt}, Val-Test={id_leak_vt}")

    seg_train_hashes = set(seg_df[seg_df['project23_split'] == 'train']['image_sha256'])
    seg_val_hashes = set(seg_df[seg_df['project23_split'] == 'val']['image_sha256'])
    seg_test_hashes = set(seg_df[seg_df['project23_split'] == 'test']['image_sha256'])
    
    hash_leak_tv = len(seg_train_hashes.intersection(seg_val_hashes))
    hash_leak_tt = len(seg_train_hashes.intersection(seg_test_hashes))
    hash_leak_vt = len(seg_val_hashes.intersection(seg_test_hashes))
    print(f"P23_SEG_V1 Image Content Hash Leakage: Train-Val={hash_leak_tv}, Train-Test={hash_leak_tt}, Val-Test={hash_leak_vt}")

    # Update P23_VISION_FREEZE_HASHES.json with package zips
    with open("data/manifests/P23_VISION_FREEZE_HASHES.json", "r") as f:
        fh = json.load(f)
    fh["P23_CLS_V1_KAGGLE.zip"] = cls_zip_sha256
    fh["P23_SEG_V1_KAGGLE.zip"] = seg_zip_sha256
    with open("data/manifests/P23_VISION_FREEZE_HASHES.json", "w") as f:
        json.dump(fh, f, indent=2)

    print("\nPackage creation and verification completed successfully!")

if __name__ == '__main__':
    main()
