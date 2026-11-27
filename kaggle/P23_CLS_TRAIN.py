"""
Project 23 — Urban Pothole and Road Damage Assessment System
Kaggle Training Script: P23-CLS-01 (ResNet-18) & P23-CLS-02 (GoogLeNet)
Task: 4-Class Object-Crop Road Defect Classification

This script is designed for execution in a Kaggle GPU (e.g. Tesla T4) environment.
DO NOT execute training locally during Phase 8B.
"""

import os
import sys
import json
import time
import hashlib
import platform
import argparse
import pandas as pd
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, confusion_matrix

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

class RoadDefectCropDataset(Dataset):
    def __init__(self, manifest_df, base_data_dir, transform=None):
        self.df = manifest_df.reset_index(drop=True)
        self.base_data_dir = base_data_dir
        self.transform = transform
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # Resolve path relative to base_data_dir
        # crop_path format: data/derived/p23_rdd2022_classification_v1/{split}/{cname}/{filename}
        rel_parts = row['crop_path'].split('/')
        # rel_parts: ['data', 'derived', 'p23_rdd2022_classification_v1', split, cname, filename]
        # or inside kaggle package: 'data/{split}/{cname}/{filename}'
        if 'p23_rdd2022_classification_v1' in rel_parts:
            sub = rel_parts[rel_parts.index('p23_rdd2022_classification_v1') + 1:]
            local_p = os.path.join(self.base_data_dir, *sub)
        else:
            local_p = os.path.join(self.base_data_dir, *rel_parts)
            
        if not os.path.exists(local_p):
            # Fallback direct search inside base_data_dir
            local_p = os.path.join(self.base_data_dir, row['split'], row['class_name'], os.path.basename(row['crop_path']))
            
        image = Image.open(local_p).convert('RGB')
        label = int(row['class_id'])
        
        if self.transform:
            image = self.transform(image)
            
        return image, label, row['sample_id']

def get_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_test_transform

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []
    
    for images, labels, _ in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        
    epoch_loss = running_loss / len(loader.dataset)
    epoch_macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    epoch_acc = accuracy_score(all_labels, all_preds)
    return epoch_loss, epoch_macro_f1, epoch_acc

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for images, labels, _ in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    val_loss = running_loss / len(loader.dataset)
    val_macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    val_acc = accuracy_score(all_labels, all_preds)
    val_prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    val_rec = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    per_class_f1 = f1_score(all_labels, all_preds, average=None, zero_division=0).tolist()
    cm = confusion_matrix(all_labels, all_preds).tolist()
    
    metrics = {
        "loss": val_loss,
        "macro_f1": val_macro_f1,
        "accuracy": val_acc,
        "macro_precision": val_prec,
        "macro_recall": val_rec,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm
    }
    return metrics

def main():
    parser = argparse.ArgumentParser(description="P23 Classification Training Script")
    parser.add_argument("--config", type=str, default="P23-CLS-01_CONFIG.json", help="Path to config JSON")
    parser.add_argument("--data_dir", type=str, default="data", help="Root of data directory")
    parser.add_argument("--manifest", type=str, default="P23_CLS_V1_FROZEN_MANIFEST.csv", help="Path to frozen manifest CSV")
    parser.add_argument("--output_dir", type=str, default="outputs/p23_cls", help="Output directory for checkpoints and metrics")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=================================================================")
    print(" Project 23 — Urban Pothole and Road Damage Assessment System")
    print(" Vision Classification Training Runner (Phase 8C Ready)")
    print("=================================================================")
    
    # 1. Load and verify config
    with open(args.config, 'r') as f:
        config = json.load(f)
    print(f"Loaded config: {config['experiment_id']} (Arch: {config['architecture']})")
    
    # 2. Verify frozen manifest hash
    expected_manifest_hash = config['manifest_sha256']
    actual_manifest_hash = compute_sha256(args.manifest)
    print(f"Manifest: {args.manifest}")
    print(f"Expected SHA256: {expected_manifest_hash}")
    print(f"Actual SHA256:   {actual_manifest_hash}")
    assert expected_manifest_hash == actual_manifest_hash, "CRITICAL ERROR: Manifest SHA256 mismatch!"
    print("Manifest integrity: VERIFIED PASS")
    
    # 3. Environment Metadata
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"Platform: {platform.platform()}")
    
    # Set deterministic seed
    torch.manual_seed(config['random_seed'])
    np.random.seed(config['random_seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['random_seed'])
        
    # 4. Load Dataset Splits
    df = pd.read_csv(args.manifest)
    train_df = df[df['split'] == 'train'].copy()
    val_df = df[df['split'] == 'val'].copy()
    test_df = df[df['split'] == 'test'].copy()
    
    print(f"Dataset partitions loaded: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
    
    train_tf, val_tf = get_transforms()
    train_ds = RoadDefectCropDataset(train_df, args.data_dir, transform=train_tf)
    val_ds = RoadDefectCropDataset(val_df, args.data_dir, transform=val_tf)
    test_ds = RoadDefectCropDataset(test_df, args.data_dir, transform=val_tf)
    
    batch_size = config['training_hyperparameters']['batch_size']
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    # Compute class weights for inverse-frequency loss
    class_counts = train_df['class_id'].value_counts().sort_index().values
    total_samples = len(train_df)
    class_weights = total_samples / (len(class_counts) * class_counts)
    class_weights_t = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"Calculated class weights: {class_weights_t.cpu().numpy().tolist()}")
    criterion = nn.CrossEntropyLoss(weight=class_weights_t)
    
    # 5. Initialize Model
    if config['architecture'] == 'ResNet18':
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if config['pretrained'] else None)
        model.fc = nn.Linear(model.fc.in_features, config['num_classes'])
    elif config['architecture'] == 'GoogLeNet':
        model = models.googlenet(weights=models.GoogLeNet_Weights.IMAGENET1K_V1 if config['pretrained'] else None, aux_logits=False)
        model.fc = nn.Linear(model.fc.in_features, config['num_classes'])
    else:
        raise ValueError(f"Unsupported architecture: {config['architecture']}")
        
    model = model.to(device)
    
    # 6. Optimizer and Scheduler
    lr = config['optimizer']['lr']
    weight_decay = config['optimizer']['weight_decay']
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['optimizer']['t_max'], eta_min=config['optimizer']['min_lr'])
    
    # 7. Training Loop with Strict Early Stopping on Validation Macro F1
    epochs = config['training_hyperparameters']['num_epochs']
    patience = config['training_hyperparameters']['early_stopping_patience']
    
    best_val_f1 = -1.0
    patience_counter = 0
    history = []
    
    print("\nStarting Training (Optimization tracked on Validation Macro F1)...")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_f1, tr_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0
        
        record = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_macro_f1": tr_f1,
            "train_acc": tr_acc,
            "val_loss": val_metrics['loss'],
            "val_macro_f1": val_metrics['macro_f1'],
            "val_acc": val_metrics['accuracy'],
            "val_macro_precision": val_metrics['macro_precision'],
            "val_macro_recall": val_metrics['macro_recall'],
            "epoch_time_seconds": elapsed
        }
        history.append(record)
        
        print(f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] - Train Loss: {tr_loss:.4f}, Train F1: {tr_f1:.4f} | Val Loss: {val_metrics['loss']:.4f}, Val Macro F1: {val_metrics['macro_f1']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
        
        # Check early stopping
        if val_metrics['macro_f1'] > best_val_f1:
            best_val_f1 = val_metrics['macro_f1']
            patience_counter = 0
            best_ckpt_p = os.path.join(args.output_dir, f"{config['experiment_id']}_best.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "config": config
            }, best_ckpt_p)
            print(f"  -> Best model checkpoint saved to: {best_ckpt_p} (Val F1: {best_val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch} (Patience: {patience}).")
                break
                
    # Save Last Checkpoint
    last_ckpt_p = os.path.join(args.output_dir, f"{config['experiment_id']}_last.pt")
    torch.save({
        "epoch": len(history),
        "model_state_dict": model.state_dict(),
        "history": history,
        "config": config
    }, last_ckpt_p)
    
    # 8. Locked-Test Final Evaluation (REPORTING ONLY)
    print("\n--- Final Locked-Test Evaluation (Reporting Only) ---")
    best_checkpoint = torch.load(best_ckpt_p)
    model.load_state_dict(best_checkpoint['model_state_dict'])
    test_metrics = evaluate(model, test_loader, criterion, device)
    
    print(f"Locked Test Accuracy:         {test_metrics['accuracy']:.4f}")
    print(f"Locked Test Macro F1:         {test_metrics['macro_f1']:.4f}")
    print(f"Locked Test Macro Precision:  {test_metrics['macro_precision']:.4f}")
    print(f"Locked Test Macro Recall:     {test_metrics['macro_recall']:.4f}")
    print(f"Per-Class F1 (D00,D10,D20,D40): {test_metrics['per_class_f1']}")
    
    # 9. Save Execution Artifacts & Persistence Recovery Bundle
    results_summary = {
        "experiment_id": config['experiment_id'],
        "architecture": config['architecture'],
        "manifest_sha256": config['manifest_sha256'],
        "best_epoch": best_checkpoint['epoch'],
        "best_val_macro_f1": best_val_f1,
        "test_metrics": test_metrics,
        "best_checkpoint_sha256": compute_sha256(best_ckpt_p),
        "last_checkpoint_sha256": compute_sha256(last_ckpt_p),
        "history": history
    }
    
    results_path = os.path.join(args.output_dir, f"{config['experiment_id']}_RESULTS.json")
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results_summary, f, indent=2)
        
    print(f"\nExecution complete. All artifacts saved to: {args.output_dir}")
    print("NOTE: Per Project 23 Kaggle Checkpoint Policy, copy this output bundle")
    print("to a persistent private Kaggle dataset immediately.")

if __name__ == '__main__':
    main()
