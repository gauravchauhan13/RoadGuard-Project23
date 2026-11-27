import os
import sys
import json
import hashlib
import xml.etree.ElementTree as ET
import pandas as pd
import numpy as np
from PIL import Image

def get_file_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== Phase 8B Dataset Construction & Manifest Freeze Script ===")
    
    # -------------------------------------------------------------
    # PART 1: RDD2022 OBJECT-CROP CLASSIFICATION DATASET
    # -------------------------------------------------------------
    print("\n--- 1. Constructing RDD2022 Classification Dataset ---")
    
    audit_manifest_p = "data/manifests/P23_RDD2022_INDIA_AUDIT_MANIFEST.csv"
    audit_df = pd.read_csv(audit_manifest_p)
    
    # Filter to eligible unquarantined images with target damage
    eligible = audit_df[(~audit_df['e08_locked_test_quarantine']) & (audit_df['total_target_boxes'] > 0)].copy()
    eligible = eligible.sort_values('sample_id').reset_index(drop=True)
    
    # Deterministic group-aware stratification assignment
    def get_bucket(row):
        if row['d10_count'] > 0:
            return 'HAS_D10'
        elif row['d20_count'] > 0 and (row['d00_count'] > 0 or row['d40_count'] > 0):
            return 'MULTI_D20'
        elif row['d00_count'] > 0 and row['d40_count'] > 0:
            return 'MULTI_D00_D40'
        elif row['d20_count'] > 0:
            return 'ONLY_D20'
        elif row['d00_count'] > 0:
            return 'ONLY_D00'
        else:
            return 'ONLY_D40'

    eligible['bucket'] = eligible.apply(get_bucket, axis=1)

    rng = np.random.RandomState(42)
    split_assignment = {}
    
    for bucket_name, group in eligible.groupby('bucket'):
        indices = group.index.tolist()
        rng.shuffle(indices)
        n = len(indices)
        if bucket_name == 'HAS_D10':
            n_val = 6
            n_test = 6
            n_train = n - n_val - n_test
        else:
            n_train = int(round(n * 0.75))
            n_val = int(round(n * 0.125))
            n_test = n - n_train - n_val
            
        for i in indices[:n_train]:
            split_assignment[eligible.loc[i, 'sample_id']] = 'train'
        for i in indices[n_train:n_train+n_val]:
            split_assignment[eligible.loc[i, 'sample_id']] = 'val'
        for i in indices[n_train+n_val:]:
            split_assignment[eligible.loc[i, 'sample_id']] = 'test'

    eligible['assigned_split'] = eligible['sample_id'].map(split_assignment)
    
    derived_cls_root = "data/derived/p23_rdd2022_classification_v1"
    classes = ["D00", "D10", "D20", "D40"]
    for sp in ["train", "val", "test"]:
        for c in classes:
            os.makedirs(os.path.join(derived_cls_root, sp, c), exist_ok=True)
            
    raw_xml_dir = "data/archives/rdd2022_india/raw/21431547/RDD2022_released_through_CRDDC2022/RDD2022/India/India/train/annotations/xmls"
    raw_img_dir = "data/archives/rdd2022_india/raw/21431547/RDD2022_released_through_CRDDC2022/RDD2022/India/India/train/images"
    
    crop_records = []
    class_map = {"D00": 0, "D10": 1, "D20": 2, "D40": 3}
    
    total_crops_extracted = 0
    excluded_boxes = 0
    
    print(f"Extracting object crops from {len(eligible)} eligible source images...")
    
    # Hash cache for source images
    source_img_hashes = {}
    
    for idx, row in eligible.iterrows():
        sample_id = row['sample_id']
        split = row['assigned_split']
        xml_path = os.path.join(raw_xml_dir, f"{sample_id}.xml")
        img_path = os.path.join(raw_img_dir, f"{sample_id}.jpg")
        
        if sample_id not in source_img_hashes:
            source_img_hashes[sample_id] = get_file_sha256(img_path)
        source_sha256 = source_img_hashes[sample_id]
        
        # Load image with PIL
        try:
            with Image.open(img_path) as im:
                img_w, img_h = im.size
                
                # Parse XML
                tree = ET.parse(xml_path)
                root = tree.getroot()
                objs = root.findall('object')
                
                target_obj_idx = 0
                for obj in objs:
                    cname = obj.find('name').text
                    # Map typo D0w0 to D00
                    if cname == 'D0w0':
                        cname = 'D00'
                        
                    if cname not in class_map:
                        continue # non-target
                        
                    bndbox = obj.find('bndbox')
                    xmin = int(round(float(bndbox.find('xmin').text)))
                    ymin = int(round(float(bndbox.find('ymin').text)))
                    xmax = int(round(float(bndbox.find('xmax').text)))
                    ymax = int(round(float(bndbox.find('ymax').text)))
                    
                    # Boundary clipping quality policy
                    xmin = max(0, min(xmin, img_w - 1))
                    ymin = max(0, min(ymin, img_h - 1))
                    xmax = max(0, min(xmax, img_w))
                    ymax = max(0, min(ymax, img_h))
                    
                    crop_w = xmax - xmin
                    crop_h = ymax - ymin
                    
                    if crop_w < 4 or crop_h < 4:
                        excluded_boxes += 1
                        continue
                        
                    crop_im = im.crop((xmin, ymin, xmax, ymax))
                    
                    crop_filename = f"{sample_id}_obj{target_obj_idx:02d}_{cname}.jpg"
                    rel_crop_path = f"data/derived/p23_rdd2022_classification_v1/{split}/{cname}/{crop_filename}"
                    full_crop_path = os.path.join(derived_cls_root, split, cname, crop_filename)
                    
                    crop_im.save(full_crop_path, format="JPEG", quality=95)
                    total_crops_extracted += 1
                    
                    crop_records.append({
                        "sample_id": f"{sample_id}_crop_{target_obj_idx:02d}",
                        "crop_path": rel_crop_path,
                        "class_id": class_map[cname],
                        "class_name": cname,
                        "source_image_id": sample_id,
                        "source_image_path": img_path.replace("\\", "/"),
                        "source_image_sha256": source_sha256,
                        "annotation_path": xml_path.replace("\\", "/"),
                        "object_index": target_obj_idx,
                        "xmin": xmin,
                        "ymin": ymin,
                        "xmax": xmax,
                        "ymax": ymax,
                        "crop_width": crop_w,
                        "crop_height": crop_h,
                        "split": split,
                        "quarantine_status": "ELIGIBLE_UNQUARANTINED",
                        "dataset_version": "P23_CLS_V1"
                    })
                    
                    target_obj_idx += 1
        except Exception as e:
            print(f"Error processing {sample_id}: {e}")

    cls_manifest_df = pd.DataFrame(crop_records)
    cls_manifest_path = "data/manifests/P23_CLS_V1_FROZEN_MANIFEST.csv"
    cls_manifest_df.to_csv(cls_manifest_path, index=False)
    cls_manifest_sha256 = get_file_sha256(cls_manifest_path)
    
    print(f"Extracted {total_crops_extracted} valid crops (excluded {excluded_boxes} invalid/degenerate boxes).")
    print(f"Classification manifest written to: {cls_manifest_path} (SHA256: {cls_manifest_sha256})")
    
    # Generate P23_CLS_V1_SPLIT_SUMMARY.json
    cls_summary = {
        "dataset_id": "P23-CLS-v1",
        "dataset_version": "1.0.0-frozen",
        "manifest_path": "data/manifests/P23_CLS_V1_FROZEN_MANIFEST.csv",
        "manifest_sha256": cls_manifest_sha256,
        "formulation": "OBJECT_CROP_CLASSIFICATION",
        "padding_policy": "0pct_original_bbox_boundary_clamped",
        "minimum_crop_size": "4x4",
        "total_source_images_eligible": len(eligible),
        "total_crops": total_crops_extracted,
        "quarantined_historical_test_images": 1237,
        "split_counts": {
            "train": {
                "source_images": int((cls_manifest_df['split'] == 'train').groupby(cls_manifest_df['source_image_id']).any().sum()),
                "crops": int((cls_manifest_df['split'] == 'train').sum()),
                "per_class": cls_manifest_df[cls_manifest_df['split'] == 'train']['class_name'].value_counts().to_dict()
            },
            "val": {
                "source_images": int((cls_manifest_df['split'] == 'val').groupby(cls_manifest_df['source_image_id']).any().sum()),
                "crops": int((cls_manifest_df['split'] == 'val').sum()),
                "per_class": cls_manifest_df[cls_manifest_df['split'] == 'val']['class_name'].value_counts().to_dict()
            },
            "test": {
                "source_images": int((cls_manifest_df['split'] == 'test').groupby(cls_manifest_df['source_image_id']).any().sum()),
                "crops": int((cls_manifest_df['split'] == 'test').sum()),
                "per_class": cls_manifest_df[cls_manifest_df['split'] == 'test']['class_name'].value_counts().to_dict()
            }
        },
        "split_seed": 42,
        "split_policy": "deterministic_group_stratified_by_parent_image",
        "excluded_invalid_boxes": excluded_boxes
    }
    
    cls_summary_path = "data/manifests/P23_CLS_V1_SPLIT_SUMMARY.json"
    with open(cls_summary_path, "w", encoding="utf-8") as f:
        json.dump(cls_summary, f, indent=2)
    print(f"Classification split summary written to: {cls_summary_path}")

    # -------------------------------------------------------------
    # PART 2: DEEPCRACK SEGMENTATION DATASET DERIVATION
    # -------------------------------------------------------------
    print("\n--- 2. Constructing DeepCrack Segmentation Dataset ---")
    
    dc_audit_manifest_p = "data/manifests/P23_DEEPCRACK_AUDIT_MANIFEST.csv"
    dc_df = pd.read_csv(dc_audit_manifest_p)
    
    dc_train_df = dc_df[dc_df['original_split'] == 'train'].copy()
    dc_test_df = dc_df[dc_df['original_split'] == 'test'].copy()
    
    # Sort by foreground ratio to stratify
    dc_train_df = dc_train_df.sort_values('foreground_ratio').reset_index(drop=True)
    
    rng_dc = np.random.RandomState(42)
    val_indices = []
    for i in range(0, len(dc_train_df), 5):
        bin_indices = list(range(i, min(i+5, len(dc_train_df))))
        val_indices.append(rng_dc.choice(bin_indices))
        
    train_indices = [i for i in range(len(dc_train_df)) if i not in val_indices]
    
    dc_train_sub = dc_train_df.iloc[train_indices].copy()
    dc_val_sub = dc_train_df.iloc[val_indices].copy()
    
    dc_train_sub['project23_split'] = 'train'
    dc_val_sub['project23_split'] = 'val'
    dc_test_df['project23_split'] = 'test'
    
    dc_all = pd.concat([dc_train_sub, dc_val_sub, dc_test_df]).sort_values('sample_id').reset_index(drop=True)
    
    derived_seg_root = "data/derived/p23_deepcrack_segmentation_v1"
    for sp in ["train", "val", "test"]:
        os.makedirs(os.path.join(derived_seg_root, sp, "images"), exist_ok=True)
        os.makedirs(os.path.join(derived_seg_root, sp, "masks"), exist_ok=True)
        
    dc_frozen_records = []
    print("Materializing derived DeepCrack directory...")
    
    for idx, row in dc_all.iterrows():
        sid = row['sample_id']
        sp = row['project23_split']
        orig_img_p = row['image_path']
        orig_msk_p = row['mask_path']
        
        dst_img_p = f"data/derived/p23_deepcrack_segmentation_v1/{sp}/images/{sid}.jpg"
        dst_msk_p = f"data/derived/p23_deepcrack_segmentation_v1/{sp}/masks/{sid}.png"
        
        # Copy file
        with open(orig_img_p, 'rb') as f_in, open(dst_img_p, 'wb') as f_out:
            f_out.write(f_in.read())
        with open(orig_msk_p, 'rb') as f_in, open(dst_msk_p, 'wb') as f_out:
            f_out.write(f_in.read())
            
        img_sha256 = get_file_sha256(dst_img_p)
        msk_sha256 = get_file_sha256(dst_msk_p)
        
        dc_frozen_records.append({
            "sample_id": f"{row['original_split']}_{sid}",
            "filename": f"{sid}.jpg",
            "image_path": dst_img_p,
            "mask_path": dst_msk_p,
            "image_sha256": img_sha256,
            "mask_sha256": msk_sha256,
            "width": row['width'],
            "height": row['height'],
            "foreground_ratio": row['foreground_ratio'],
            "original_deepcrack_split": row['original_split'],
            "project23_split": sp,
            "dataset_version": "P23_SEG_V1"
        })

    seg_manifest_df = pd.DataFrame(dc_frozen_records)
    seg_manifest_path = "data/manifests/P23_SEG_V1_FROZEN_MANIFEST.csv"
    seg_manifest_df.to_csv(seg_manifest_path, index=False)
    seg_manifest_sha256 = get_file_sha256(seg_manifest_path)
    
    print(f"DeepCrack frozen manifest written to: {seg_manifest_path} (SHA256: {seg_manifest_sha256})")
    
    seg_summary = {
        "dataset_id": "P23-SEG-v1",
        "dataset_version": "1.0.0-frozen",
        "manifest_path": "data/manifests/P23_SEG_V1_FROZEN_MANIFEST.csv",
        "manifest_sha256": seg_manifest_sha256,
        "mask_encoding": "0_background_255_crack",
        "total_pairs": len(seg_manifest_df),
        "split_counts": {
            "train": {
                "pairs": int((seg_manifest_df['project23_split'] == 'train').sum()),
                "avg_foreground_ratio": round(float(seg_manifest_df[seg_manifest_df['project23_split'] == 'train']['foreground_ratio'].mean()), 6)
            },
            "val": {
                "pairs": int((seg_manifest_df['project23_split'] == 'val').sum()),
                "avg_foreground_ratio": round(float(seg_manifest_df[seg_manifest_df['project23_split'] == 'val']['foreground_ratio'].mean()), 6)
            },
            "test": {
                "pairs": int((seg_manifest_df['project23_split'] == 'test').sum()),
                "avg_foreground_ratio": round(float(seg_manifest_df[seg_manifest_df['project23_split'] == 'test']['foreground_ratio'].mean()), 6),
                "status": "LOCKED_REPORTING_ONLY"
            }
        },
        "split_seed": 42,
        "split_policy": "deterministic_stratified_80_20_from_original_train; original_test_held_out_locked",
        "duplicate_audit_reference": "0 exact duplicates between train and test"
    }
    
    seg_summary_path = "data/manifests/P23_SEG_V1_SPLIT_SUMMARY.json"
    with open(seg_summary_path, "w", encoding="utf-8") as f:
        json.dump(seg_summary, f, indent=2)
    print(f"Segmentation split summary written to: {seg_summary_path}")

    # -------------------------------------------------------------
    # PART 3: TEST LOCK & CONFIGURATIONS
    # -------------------------------------------------------------
    print("\n--- 3. Creating Test Lock & Experiment Configurations ---")
    
    os.makedirs("experiments/phase8b", exist_ok=True)
    
    test_lock = {
        "system": "Project 23 — Urban Pothole and Road Damage Assessment System",
        "lock_phase": "Phase 8B Training Manifest Freeze",
        "timestamp_utc": "2026-11-21T14:30:00Z",
        "policy": {
            "rule": "TEST_IS_REPORTING_ONLY",
            "enforcement": [
                "NO_TEST_DRIVEN_HYPERPARAMETER_TUNING",
                "NO_TEST_DRIVEN_MODEL_SELECTION",
                "NO_POST_TEST_SPLIT_REVISIONS",
                "NO_TEST_AUGMENTATION"
            ]
        },
        "locked_test_partitions": {
            "P23_CLS_V1": {
                "manifest_sha256": cls_manifest_sha256,
                "test_crops_count": int((cls_manifest_df['split'] == 'test').sum()),
                "source_image_count": int((cls_manifest_df['split'] == 'test').groupby(cls_manifest_df['source_image_id']).any().sum())
            },
            "P23_SEG_V1": {
                "manifest_sha256": seg_manifest_sha256,
                "locked_test_pairs": 237,
                "original_deepcrack_test_preserved": True
            },
            "HISTORICAL_E08_LOCKED_TEST": {
                "status": "QUARANTINED_UNTOUCHED",
                "images_quarantined": 1237
            }
        }
    }
    
    test_lock_path = "data/manifests/P23_VISION_TEST_LOCK.json"
    with open(test_lock_path, "w", encoding="utf-8") as f:
        json.dump(test_lock, f, indent=2)
    test_lock_sha256 = get_file_sha256(test_lock_path)
    print(f"Test lock written to: {test_lock_path} (SHA256: {test_lock_sha256})")

    # Config 1: P23-CLS-01 (ResNet-18)
    cls_01_cfg = {
        "experiment_id": "P23-CLS-01",
        "phase": "Phase 8C",
        "task": "classification",
        "architecture": "ResNet18",
        "pretrained": True,
        "pretrained_weights": "IMAGENET1K_V1",
        "input_resolution": [224, 224],
        "class_mapping": {"D00": 0, "D10": 1, "D20": 2, "D40": 3},
        "num_classes": 4,
        "dataset_version": "P23_CLS_V1",
        "manifest_path": "data/manifests/P23_CLS_V1_FROZEN_MANIFEST.csv",
        "manifest_sha256": cls_manifest_sha256,
        "train_crops": int((cls_manifest_df['split'] == 'train').sum()),
        "val_crops": int((cls_manifest_df['split'] == 'val').sum()),
        "test_crops": int((cls_manifest_df['split'] == 'test').sum()),
        "random_seed": 42,
        "optimizer": {
            "name": "AdamW",
            "lr": 0.0003,
            "weight_decay": 0.01,
            "scheduler": "CosineAnnealingLR",
            "t_max": 25,
            "min_lr": 1e-6
        },
        "training_hyperparameters": {
            "batch_size": 32,
            "num_epochs": 25,
            "early_stopping_patience": 5,
            "early_stopping_metric": "val_macro_f1",
            "mode": "max"
        },
        "class_imbalance_policy": {
            "loss": "CrossEntropyLoss",
            "class_weights": "inverse_frequency_balanced"
        },
        "augmentation_policy": {
            "train": ["RandomResizedCrop(224, scale=(0.8, 1.0))", "RandomHorizontalFlip(p=0.5)", "ColorJitter(0.1, 0.1, 0.1)", "Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])"],
            "val_test": ["Resize((224, 224))", "Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])"]
        },
        "evaluation_metrics": {
            "primary_model_selection_metric": "val_macro_f1",
            "secondary_metrics": ["accuracy", "macro_precision", "macro_recall", "per_class_f1", "confusion_matrix"]
        },
        "checkpoint_persistence_policy": {
            "save_best": True,
            "save_last": True,
            "persistent_export_required": True,
            "bundle_sha256_logging": True
        }
    }
    
    cls_01_path = "experiments/phase8b/P23-CLS-01_CONFIG.json"
    with open(cls_01_path, "w", encoding="utf-8") as f:
        json.dump(cls_01_cfg, f, indent=2)
    cls_01_sha256 = get_file_sha256(cls_01_path)

    # Config 2: P23-CLS-02 (GoogLeNet Comparator)
    cls_02_cfg = {
        "experiment_id": "P23-CLS-02",
        "phase": "Phase 8C",
        "task": "classification",
        "architecture": "GoogLeNet",
        "pretrained": True,
        "pretrained_weights": "IMAGENET1K_V1",
        "input_resolution": [224, 224],
        "class_mapping": {"D00": 0, "D10": 1, "D20": 2, "D40": 3},
        "num_classes": 4,
        "dataset_version": "P23_CLS_V1",
        "manifest_path": "data/manifests/P23_CLS_V1_FROZEN_MANIFEST.csv",
        "manifest_sha256": cls_manifest_sha256,
        "train_crops": int((cls_manifest_df['split'] == 'train').sum()),
        "val_crops": int((cls_manifest_df['split'] == 'val').sum()),
        "test_crops": int((cls_manifest_df['split'] == 'test').sum()),
        "random_seed": 42,
        "optimizer": {
            "name": "AdamW",
            "lr": 0.0003,
            "weight_decay": 0.01,
            "scheduler": "CosineAnnealingLR",
            "t_max": 25,
            "min_lr": 1e-6
        },
        "training_hyperparameters": {
            "batch_size": 32,
            "num_epochs": 25,
            "early_stopping_patience": 5,
            "early_stopping_metric": "val_macro_f1",
            "mode": "max"
        },
        "class_imbalance_policy": {
            "loss": "CrossEntropyLoss",
            "class_weights": "inverse_frequency_balanced"
        },
        "augmentation_policy": {
            "train": ["RandomResizedCrop(224, scale=(0.8, 1.0))", "RandomHorizontalFlip(p=0.5)", "ColorJitter(0.1, 0.1, 0.1)", "Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])"],
            "val_test": ["Resize((224, 224))", "Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])"]
        },
        "evaluation_metrics": {
            "primary_model_selection_metric": "val_macro_f1",
            "secondary_metrics": ["accuracy", "macro_precision", "macro_recall", "per_class_f1", "confusion_matrix"]
        },
        "checkpoint_persistence_policy": {
            "save_best": True,
            "save_last": True,
            "persistent_export_required": True,
            "bundle_sha256_logging": True
        }
    }
    
    cls_02_path = "experiments/phase8b/P23-CLS-02_CONFIG.json"
    with open(cls_02_path, "w", encoding="utf-8") as f:
        json.dump(cls_02_cfg, f, indent=2)
    cls_02_sha256 = get_file_sha256(cls_02_path)

    # Config 3: P23-SEG-01 (Lightweight U-Net)
    seg_01_cfg = {
        "experiment_id": "P23-SEG-01",
        "phase": "Phase 8C",
        "task": "semantic_segmentation",
        "architecture": "UNet",
        "encoder": "ResNet18",
        "pretrained_encoder": True,
        "input_resolution": [384, 544],
        "mask_encoding": "0_background_1_crack",
        "num_classes": 1,
        "dataset_version": "P23_SEG_V1",
        "manifest_path": "data/manifests/P23_SEG_V1_FROZEN_MANIFEST.csv",
        "manifest_sha256": seg_manifest_sha256,
        "train_pairs": int((seg_manifest_df['project23_split'] == 'train').sum()),
        "val_pairs": int((seg_manifest_df['project23_split'] == 'val').sum()),
        "test_pairs": int((seg_manifest_df['project23_split'] == 'test').sum()),
        "random_seed": 42,
        "optimizer": {
            "name": "AdamW",
            "lr": 0.0002,
            "weight_decay": 0.0001,
            "scheduler": "CosineAnnealingLR",
            "t_max": 30,
            "min_lr": 1e-6
        },
        "training_hyperparameters": {
            "batch_size": 8,
            "num_epochs": 30,
            "early_stopping_patience": 6,
            "early_stopping_metric": "val_iou",
            "mode": "max"
        },
        "loss_formulation": {
            "loss": "BCEWithLogitsLoss_plus_DiceLoss",
            "bce_weight": 0.5,
            "dice_weight": 0.5,
            "rationale": "Mitigates extreme foreground class imbalance (crack pixels ~3% of image area)"
        },
        "augmentation_policy": {
            "train": ["RandomHorizontalFlip(p=0.5)", "RandomVerticalFlip(p=0.5)", "Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])"],
            "val_test": ["Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])"],
            "spatial_sync_rule": "Identical geometric transformations applied synchronously to image and binary mask"
        },
        "evaluation_metrics": {
            "primary_model_selection_metric": "val_iou",
            "secondary_metrics": ["dice_coefficient", "pixel_precision", "pixel_recall", "pixel_f1", "pixel_accuracy"]
        },
        "checkpoint_persistence_policy": {
            "save_best": True,
            "save_last": True,
            "persistent_export_required": True,
            "bundle_sha256_logging": True
        }
    }
    
    seg_01_path = "experiments/phase8b/P23-SEG-01_CONFIG.json"
    with open(seg_01_path, "w", encoding="utf-8") as f:
        json.dump(seg_01_cfg, f, indent=2)
    seg_01_sha256 = get_file_sha256(seg_01_path)

    # -------------------------------------------------------------
    # PART 4: FREEZE HASH SUMMARY
    # -------------------------------------------------------------
    freeze_hashes = {
        "P23_CLS_V1_FROZEN_MANIFEST.csv": cls_manifest_sha256,
        "P23_CLS_V1_SPLIT_SUMMARY.json": get_file_sha256(cls_summary_path),
        "P23_SEG_V1_FROZEN_MANIFEST.csv": seg_manifest_sha256,
        "P23_SEG_V1_SPLIT_SUMMARY.json": get_file_sha256(seg_summary_path),
        "P23_VISION_TEST_LOCK.json": test_lock_sha256,
        "P23-CLS-01_CONFIG.json": cls_01_sha256,
        "P23-CLS-02_CONFIG.json": cls_02_sha256,
        "P23-SEG-01_CONFIG.json": seg_01_sha256
    }
    
    freeze_hash_path = "data/manifests/P23_VISION_FREEZE_HASHES.json"
    with open(freeze_hash_path, "w", encoding="utf-8") as f:
        json.dump(freeze_hashes, f, indent=2)
    print(f"Vision freeze hashes written to: {freeze_hash_path}")

    print("\nPhase 8B Dataset Construction & Manifest Freeze Complete!")

if __name__ == '__main__':
    main()
