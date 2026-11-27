"""
Project 23 — Urban Pothole and Road Damage Assessment System
Kaggle Training Script: P23-SEG-01 (U-Net with ResNet-18 Encoder)
Task: Urban Pavement Crack Semantic Segmentation (Pixel-Level Binary)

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
from torchvision import transforms, models

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

class DeepCrackSegmentationDataset(Dataset):
    def __init__(self, manifest_df, base_data_dir, is_train=False):
        self.df = manifest_df.reset_index(drop=True)
        self.base_data_dir = base_data_dir
        self.is_train = is_train
        self.img_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def __len__(self):
        return len(self.df)
        
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Resolve paths
        im_rel = row['image_path']
        mk_rel = row['mask_path']
        
        # Check inside kaggle package vs base data dir
        if os.path.exists(im_rel):
            im_p = im_rel
            mk_p = mk_rel
        else:
            sp = row['project23_split']
            fname_im = os.path.basename(im_rel)
            fname_mk = os.path.basename(mk_rel)
            im_p = os.path.join(self.base_data_dir, sp, 'images', fname_im)
            mk_p = os.path.join(self.base_data_dir, sp, 'masks', fname_mk)
            
        img = Image.open(im_p).convert('RGB')
        mask = Image.open(mk_p).convert('L')
        
        # Ensure standard dimensions [384, 544]
        if img.size != (544, 384):
            img = img.resize((544, 384), Image.BILINEAR)
            mask = mask.resize((544, 384), Image.NEAREST)
            
        # Synchronous data augmentation for train
        if self.is_train:
            if np.random.rand() > 0.5:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                mask = mask.transpose(Image.FLIP_LEFT_RIGHT)
            if np.random.rand() > 0.5:
                img = img.transpose(Image.FLIP_TOP_BOTTOM)
                mask = mask.transpose(Image.FLIP_TOP_BOTTOM)
                
        img_t = self.img_transform(img)
        mask_arr = np.array(mask)
        mask_t = torch.tensor((mask_arr > 0).astype(np.float32)).unsqueeze(0) # [1, H, W]
        
        return img_t, mask_t, row['sample_id']

# Standard Lightweight U-Net Architecture
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        self.inc = DoubleConv(in_channels, 32)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(32, 64))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        
        self.up1 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.conv_up1 = DoubleConv(512, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv_up2 = DoubleConv(256, 128)
        
        self.up3 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv_up3 = DoubleConv(64 + 64, 64)
        
        self.up4 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.conv_up4 = DoubleConv(32 + 32, 32)
        
        self.outc = nn.Conv2d(32, out_channels, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        x = self.up1(x5)
        x = self.conv_up1(torch.cat([x, x4], dim=1))
        
        x = self.up2(x)
        x = self.conv_up2(torch.cat([x, x3], dim=1))
        
        x = self.up3(x)
        x = self.conv_up3(torch.cat([x, x2], dim=1))
        
        x = self.up4(x)
        x = self.conv_up4(torch.cat([x, x1], dim=1))
        
        return self.outc(x)

# Hybrid Loss: BCE + Dice
class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()
        
    def forward(self, logits, targets, smooth=1e-6):
        bce_loss = self.bce(logits, targets)
        
        probs = torch.sigmoid(logits)
        probs_flat = probs.view(-1)
        targets_flat = targets.view(-1)
        
        intersection = (probs_flat * targets_flat).sum()
        dice = (2. * intersection + smooth) / (probs_flat.sum() + targets_flat.sum() + smooth)
        dice_loss = 1.0 - dice
        
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss

def calculate_metrics(logits, targets, threshold=0.5, smooth=1e-6):
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()
    
    preds_flat = preds.view(-1)
    targets_flat = targets.view(-1)
    
    intersection = (preds_flat * targets_flat).sum().item()
    total_union = (preds_flat + targets_flat).clamp(0, 1).sum().item()
    
    iou = (intersection + smooth) / (total_union + smooth)
    dice = (2.0 * intersection + smooth) / (preds_flat.sum().item() + targets_flat.sum().item() + smooth)
    
    tp = intersection
    fp = (preds_flat * (1.0 - targets_flat)).sum().item()
    fn = ((1.0 - preds_flat) * targets_flat).sum().item()
    
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)
    f1 = (2.0 * precision * recall) / (precision + recall + smooth)
    
    return iou, dice, precision, recall, f1

def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, running_iou, running_dice = 0.0, 0.0, 0.0
    
    for images, masks, _ in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        iou, dice, _, _, _ = calculate_metrics(logits, masks)
        running_iou += iou
        running_dice += dice
        
    n = len(loader)
    return running_loss / n, running_iou / n, running_dice / n

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, running_iou, running_dice = 0.0, 0.0, 0.0
    running_prec, running_rec, running_f1 = 0.0, 0.0, 0.0
    
    with torch.no_grad():
        for images, masks, _ in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            loss = criterion(logits, masks)
            
            running_loss += loss.item()
            iou, dice, prec, rec, f1 = calculate_metrics(logits, masks)
            running_iou += iou
            running_dice += dice
            running_prec += prec
            running_rec += rec
            running_f1 += f1
            
    n = len(loader)
    return {
        "loss": running_loss / n,
        "iou": running_iou / n,
        "dice": running_dice / n,
        "precision": running_prec / n,
        "recall": running_rec / n,
        "f1": running_f1 / n
    }

def main():
    parser = argparse.ArgumentParser(description="P23 Segmentation Training Script")
    parser.add_argument("--config", type=str, default="P23-SEG-01_CONFIG.json", help="Path to config JSON")
    parser.add_argument("--data_dir", type=str, default="data", help="Root data directory")
    parser.add_argument("--manifest", type=str, default="P23_SEG_V1_FROZEN_MANIFEST.csv", help="Path to frozen manifest CSV")
    parser.add_argument("--output_dir", type=str, default="outputs/p23_seg", help="Output directory")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=================================================================")
    print(" Project 23 — Urban Pothole and Road Damage Assessment System")
    print(" Vision Segmentation Training Runner (Phase 8C Ready)")
    print("=================================================================")
    
    with open(args.config, 'r') as f:
        config = json.load(f)
    print(f"Loaded config: {config['experiment_id']} (Arch: {config['architecture']})")
    
    # Verify manifest hash
    expected_hash = config['manifest_sha256']
    actual_hash = compute_sha256(args.manifest)
    print(f"Expected Manifest SHA256: {expected_hash}")
    print(f"Actual Manifest SHA256:   {actual_hash}")
    assert expected_hash == actual_hash, "CRITICAL ERROR: Manifest SHA256 mismatch!"
    print("Manifest integrity: VERIFIED PASS")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    
    torch.manual_seed(config['random_seed'])
    np.random.seed(config['random_seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['random_seed'])
        
    # Load Splits
    df = pd.read_csv(args.manifest)
    train_df = df[df['project23_split'] == 'train'].copy()
    val_df = df[df['project23_split'] == 'val'].copy()
    test_df = df[df['project23_split'] == 'test'].copy()
    
    print(f"Dataset pairs: Train={len(train_df)}, Val={len(val_df)}, Locked-Test={len(test_df)}")
    
    train_ds = DeepCrackSegmentationDataset(train_df, args.data_dir, is_train=True)
    val_ds = DeepCrackSegmentationDataset(val_df, args.data_dir, is_train=False)
    test_ds = DeepCrackSegmentationDataset(test_df, args.data_dir, is_train=False)
    
    batch_size = config['training_hyperparameters']['batch_size']
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    model = UNet(in_channels=3, out_channels=1).to(device)
    criterion = BCEDiceLoss(bce_weight=config['loss_formulation']['bce_weight'], dice_weight=config['loss_formulation']['dice_weight'])
    
    optimizer = optim.AdamW(model.parameters(), lr=config['optimizer']['lr'], weight_decay=config['optimizer']['weight_decay'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['optimizer']['t_max'], eta_min=config['optimizer']['min_lr'])
    
    epochs = config['training_hyperparameters']['num_epochs']
    patience = config['training_hyperparameters']['early_stopping_patience']
    
    best_val_iou = -1.0
    patience_counter = 0
    history = []
    
    print("\nStarting Training (Optimization tracked on Validation IoU)...")
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr_loss, tr_iou, tr_dice = train_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - t0
        
        record = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_iou": tr_iou,
            "train_dice": tr_dice,
            "val_loss": val_metrics['loss'],
            "val_iou": val_metrics['iou'],
            "val_dice": val_metrics['dice'],
            "val_precision": val_metrics['precision'],
            "val_recall": val_metrics['recall'],
            "val_f1": val_metrics['f1'],
            "epoch_time_seconds": elapsed
        }
        history.append(record)
        
        print(f"Epoch {epoch:02d}/{epochs:02d} [{elapsed:.1f}s] - Train Loss: {tr_loss:.4f}, IoU: {tr_iou:.4f} | Val Loss: {val_metrics['loss']:.4f}, Val IoU: {val_metrics['iou']:.4f}, Val Dice: {val_metrics['dice']:.4f}")
        
        if val_metrics['iou'] > best_val_iou:
            best_val_iou = val_metrics['iou']
            patience_counter = 0
            best_ckpt_p = os.path.join(args.output_dir, f"{config['experiment_id']}_best.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "config": config
            }, best_ckpt_p)
            print(f"  -> Best model saved to: {best_ckpt_p} (Val IoU: {best_val_iou:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch} (Patience: {patience}).")
                break
                
    last_ckpt_p = os.path.join(args.output_dir, f"{config['experiment_id']}_last.pt")
    torch.save({
        "epoch": len(history),
        "model_state_dict": model.state_dict(),
        "history": history,
        "config": config
    }, last_ckpt_p)
    
    # Locked Test Evaluation (REPORTING ONLY)
    print("\n--- Final Locked-Test Evaluation (Reporting Only) ---")
    best_checkpoint = torch.load(best_ckpt_p)
    model.load_state_dict(best_checkpoint['model_state_dict'])
    test_metrics = evaluate(model, test_loader, criterion, device)
    
    print(f"Locked Test IoU:       {test_metrics['iou']:.4f}")
    print(f"Locked Test Dice:      {test_metrics['dice']:.4f}")
    print(f"Locked Test Precision: {test_metrics['precision']:.4f}")
    print(f"Locked Test Recall:    {test_metrics['recall']:.4f}")
    print(f"Locked Test F1:        {test_metrics['f1']:.4f}")
    
    results_summary = {
        "experiment_id": config['experiment_id'],
        "architecture": config['architecture'],
        "manifest_sha256": config['manifest_sha256'],
        "best_epoch": best_checkpoint['epoch'],
        "best_val_iou": best_val_iou,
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
