import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
import onnx
import onnxruntime as ort

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()

# -----------------------------------------------------------------------------
# U-Net Architecture matching frozen P23-SEG-01
# -----------------------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.block(x)

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = ConvBlock(in_ch, out_ch)
    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)

class UNetResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        res = models.resnet18(weights=None)
        self.stem = nn.Sequential(res.conv1, res.bn1)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.enc1 = res.layer1
        self.enc2 = res.layer2
        self.enc3 = res.layer3
        self.enc4 = res.layer4
        
        self.dec4 = DecoderBlock(512 + 256, 256)
        self.dec3 = DecoderBlock(256 + 128, 128)
        self.dec2 = DecoderBlock(128 + 64, 64)
        self.dec1 = DecoderBlock(64 + 64, 64)
        
        self.final = nn.Sequential(
            ConvBlock(64, 32),
            nn.Conv2d(32, 1, kernel_size=1)
        )
        
    def forward(self, x):
        x0 = self.relu(self.stem(x))      # [B, 64, H/2, W/2]
        x1 = self.enc1(self.maxpool(x0))   # [B, 64, H/4, W/4]
        x2 = self.enc2(x1)                 # [B, 128, H/8, W/8]
        x3 = self.enc3(x2)                 # [B, 256, H/16, W/16]
        x4 = self.enc4(x3)                 # [B, 512, H/32, W/32]
        
        d4 = self.dec4(x4, x3)
        d3 = self.dec3(d4, x2)
        d2 = self.dec2(d3, x1)
        d1 = self.dec1(d2, x0)
        
        out = F.interpolate(d1, size=x.shape[2:], mode='bilinear', align_corners=False)
        return self.final(out)

def export_googlenet():
    print("\n==========================================")
    print("1. Exporting P23-CLS-02 GoogLeNet to ONNX")
    print("==========================================")
    src_pt = "models/source_frozen/classification/p23_cls_02_googlenet_best.pt"
    dst_onnx = "models/deployment/classification/p23_cls_02_googlenet.onnx"
    os.makedirs(os.path.dirname(dst_onnx), exist_ok=True)
    
    expected_pt_sha = "e83eaa39772a34dd3c753580610a547bb280334fd89a90281a8925e262edeccf"
    actual_pt_sha = compute_sha256(src_pt)
    assert actual_pt_sha == expected_pt_sha, f"GoogLeNet SHA mismatch: {actual_pt_sha} vs {expected_pt_sha}"
    print(f"GoogLeNet source .pt verified: {actual_pt_sha}")
    
    ckpt = torch.load(src_pt, map_location='cpu', weights_only=False)
    model = models.googlenet(weights=None, num_classes=4, aux_logits=True)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()
    
    dummy_input = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        dst_onnx,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['images'],
        output_names=['logits'],
        dynamic_axes={
            'images': {0: 'batch_size'},
            'logits': {0: 'batch_size'}
        },
        dynamo=False
    )
    
    onnx_model = onnx.load(dst_onnx)
    onnx.checker.check_model(onnx_model)
    onnx_sha = compute_sha256(dst_onnx)
    print(f"GoogLeNet exported to {dst_onnx}")
    print(f"GoogLeNet ONNX SHA-256: {onnx_sha}")
    return actual_pt_sha, onnx_sha

def export_unet():
    print("\n==========================================")
    print("2. Exporting P23-SEG-01 U-Net to ONNX")
    print("==========================================")
    src_pt = "models/source_frozen/segmentation/p23_seg_01_unet_best.pt"
    dst_onnx = "models/deployment/segmentation/p23_seg_01_unet.onnx"
    os.makedirs(os.path.dirname(dst_onnx), exist_ok=True)
    
    expected_pt_sha = "f3aae16de3d188f9e47568120d4b31d585f0c4b1220a445ff58c2adcce43ec84"
    actual_pt_sha = compute_sha256(src_pt)
    assert actual_pt_sha == expected_pt_sha, f"U-Net SHA mismatch: {actual_pt_sha} vs {expected_pt_sha}"
    print(f"U-Net source .pt verified: {actual_pt_sha}")
    
    ckpt = torch.load(src_pt, map_location='cpu', weights_only=False)
    model = UNetResNet18()
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()
    
    dummy_input = torch.randn(1, 3, 384, 544, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy_input,
        dst_onnx,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=['images'],
        output_names=['logits'],
        dynamic_axes={
            'images': {0: 'batch_size'},
            'logits': {0: 'batch_size'}
        },
        dynamo=False
    )
    
    onnx_model = onnx.load(dst_onnx)
    onnx.checker.check_model(onnx_model)
    onnx_sha = compute_sha256(dst_onnx)
    print(f"U-Net exported to {dst_onnx}")
    print(f"U-Net ONNX SHA-256: {onnx_sha}")
    return actual_pt_sha, onnx_sha

def verify_googlenet_parity():
    print("\n==========================================")
    print("3. Verifying GoogLeNet ONNX Numerical Parity (NON-LOCKED VALIDATION ONLY)")
    print("==========================================")
    src_pt = "models/source_frozen/classification/p23_cls_02_googlenet_best.pt"
    dst_onnx = "models/deployment/classification/p23_cls_02_googlenet.onnx"
    
    ckpt = torch.load(src_pt, map_location='cpu', weights_only=False)
    model = models.googlenet(weights=None, num_classes=4, aux_logits=True)
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()
    
    session = ort.InferenceSession(dst_onnx, providers=['CPUExecutionProvider'])
    
    manifest_p = "data/manifests/P23_CLS_V1_FROZEN_MANIFEST.csv"
    df = pd.read_csv(manifest_p)
    val_df = df[df['split'] == 'val'].copy()
    print(f"Total non-locked validation crops: {len(val_df)}")
    
    # Preprocessing transform
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Select sample crops covering all classes
    samples_per_class = 10
    selected_indices = []
    for cid in [0, 1, 2, 3]:
        c_rows = val_df[val_df['class_id'] == cid]
        n_take = min(len(c_rows), samples_per_class)
        selected_indices.extend(c_rows.index[:n_take].tolist())
        
    print(f"Testing parity across {len(selected_indices)} non-locked validation samples...")
    
    max_logit_diff = 0.0
    max_prob_diff = 0.0
    class_agreement = 0
    total_tested = 0
    
    for idx in selected_indices:
        row = val_df.loc[idx]
        crop_path = row['crop_path']
        if not os.path.exists(crop_path):
            continue
            
        img = Image.open(crop_path).convert('RGB')
        tensor_in = val_transform(img).unsqueeze(0) # [1, 3, 224, 224]
        
        # PyTorch inference
        with torch.no_grad():
            pt_logits = model(tensor_in).numpy()
            pt_probs = torch.softmax(torch.tensor(pt_logits), dim=1).numpy()
            pt_pred = int(np.argmax(pt_logits, axis=1)[0])
            
        # ONNX Runtime inference
        ort_inputs = {session.get_inputs()[0].name: tensor_in.numpy()}
        ort_logits = session.run(None, ort_inputs)[0]
        exp_l = np.exp(ort_logits - np.max(ort_logits, axis=1, keepdims=True))
        ort_probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        ort_pred = int(np.argmax(ort_logits, axis=1)[0])
        
        logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))
        prob_diff = float(np.max(np.abs(pt_probs - ort_probs)))
        
        if logit_diff > max_logit_diff:
            max_logit_diff = logit_diff
        if prob_diff > max_prob_diff:
            max_prob_diff = prob_diff
            
        if pt_pred == ort_pred:
            class_agreement += 1
        total_tested += 1
        
    print(f"Tested: {total_tested} crops")
    print(f"Max Absolute Logit Difference: {max_logit_diff:.8f}")
    print(f"Max Softmax Probability Difference: {max_prob_diff:.8f}")
    print(f"Class Agreement: {class_agreement}/{total_tested} ({100.0 * class_agreement / total_tested:.2f}%)")
    
    assert max_logit_diff < 1e-4, f"GoogLeNet logit difference too large: {max_logit_diff}"
    assert max_prob_diff < 1e-4, f"GoogLeNet prob difference too large: {max_prob_diff}"
    assert class_agreement == total_tested, "GoogLeNet class disagreement!"
    print("GoogLeNet ONNX Numerical Parity: PASS")
    return {
        "samples_tested": total_tested,
        "max_logit_diff": max_logit_diff,
        "max_prob_diff": max_prob_diff,
        "class_agreement_pct": 100.0 * class_agreement / total_tested
    }

def verify_unet_parity():
    print("\n==========================================")
    print("4. Verifying U-Net ONNX Numerical Parity (NON-LOCKED VALIDATION ONLY)")
    print("==========================================")
    src_pt = "models/source_frozen/segmentation/p23_seg_01_unet_best.pt"
    dst_onnx = "models/deployment/segmentation/p23_seg_01_unet.onnx"
    
    ckpt = torch.load(src_pt, map_location='cpu', weights_only=False)
    model = UNetResNet18()
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    model.eval()
    
    session = ort.InferenceSession(dst_onnx, providers=['CPUExecutionProvider'])
    
    manifest_p = "data/manifests/P23_SEG_V1_FROZEN_MANIFEST.csv"
    df = pd.read_csv(manifest_p)
    val_df = df[df['project23_split'] == 'val'].copy()
    print(f"Total non-locked validation image pairs: {len(val_df)}")
    
    img_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    max_logit_diff = 0.0
    max_prob_diff = 0.0
    total_pixels = 0
    differing_pixels = 0
    total_tested = 0
    
    # Test all 60 validation images
    for idx, row in val_df.iterrows():
        im_p = row['image_path']
        if not os.path.exists(im_p):
            continue
            
        img = Image.open(im_p).convert('RGB')
        if img.size != (544, 384):
            img = img.resize((544, 384), Image.BILINEAR)
            
        tensor_in = img_transform(img).unsqueeze(0) # [1, 3, 384, 544]
        
        # PyTorch inference
        with torch.no_grad():
            pt_logits = model(tensor_in).numpy()
            pt_probs = 1.0 / (1.0 + np.exp(-pt_logits))
            pt_mask = (pt_probs > 0.5).astype(np.uint8)
            
        # ONNX Runtime inference
        ort_inputs = {session.get_inputs()[0].name: tensor_in.numpy()}
        ort_logits = session.run(None, ort_inputs)[0]
        ort_probs = 1.0 / (1.0 + np.exp(-ort_logits))
        ort_mask = (ort_probs > 0.5).astype(np.uint8)
        
        logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))
        prob_diff = float(np.max(np.abs(pt_probs - ort_probs)))
        
        if logit_diff > max_logit_diff:
            max_logit_diff = logit_diff
        if prob_diff > max_prob_diff:
            max_prob_diff = prob_diff
            
        diff_pix = int(np.sum(pt_mask != ort_mask))
        differing_pixels += diff_pix
        total_pixels += pt_mask.size
        total_tested += 1
        
    mask_agreement_pct = 100.0 * (1.0 - differing_pixels / total_pixels)
    print(f"Tested: {total_tested} non-locked validation images")
    print(f"Max Absolute Logit Difference: {max_logit_diff:.8f}")
    print(f"Max Sigmoid Probability Difference: {max_prob_diff:.8f}")
    print(f"Total Pixels Compared: {total_pixels}")
    print(f"Differing Pixels at Tau=0.5: {differing_pixels}")
    print(f"Binary Mask Agreement: {mask_agreement_pct:.6f}%")
    
    assert max_logit_diff < 1e-3, f"U-Net logit difference too large: {max_logit_diff}"
    assert max_prob_diff < 1e-4, f"U-Net prob difference too large: {max_prob_diff}"
    assert differing_pixels == 0, f"U-Net mask pixel mismatch: {differing_pixels}"
    print("U-Net ONNX Numerical Parity: PASS")
    return {
        "samples_tested": total_tested,
        "max_logit_diff": max_logit_diff,
        "max_prob_diff": max_prob_diff,
        "differing_pixels": differing_pixels,
        "mask_agreement_pct": mask_agreement_pct
    }

def main():
    cls_pt_sha, cls_onnx_sha = export_googlenet()
    seg_pt_sha, seg_onnx_sha = export_unet()
    cls_metrics = verify_googlenet_parity()
    seg_metrics = verify_unet_parity()
    
    report = {
        "classification": {
            "model_id": "P23-CLS-02",
            "architecture": "GoogLeNet",
            "source_pt": "models/source_frozen/classification/p23_cls_02_googlenet_best.pt",
            "source_pt_sha256": cls_pt_sha,
            "deployment_onnx": "models/deployment/classification/p23_cls_02_googlenet.onnx",
            "deployment_onnx_sha256": cls_onnx_sha,
            "opset": 17,
            "input_name": "images",
            "input_shape": ["batch_size", 3, 224, 224],
            "output_name": "logits",
            "output_shape": ["batch_size", 4],
            "parity_metrics": cls_metrics
        },
        "segmentation": {
            "model_id": "P23-SEG-01",
            "architecture": "UNet-ResNet18",
            "source_pt": "models/source_frozen/segmentation/p23_seg_01_unet_best.pt",
            "source_pt_sha256": seg_pt_sha,
            "deployment_onnx": "models/deployment/segmentation/p23_seg_01_unet.onnx",
            "deployment_onnx_sha256": seg_onnx_sha,
            "opset": 17,
            "input_name": "images",
            "input_shape": ["batch_size", 3, 384, 544],
            "output_name": "logits",
            "output_shape": ["batch_size", 1, 384, 544],
            "threshold": 0.5,
            "parity_metrics": seg_metrics
        }
    }
    
    with open("models/deployment/conversion_and_parity_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved report to models/deployment/conversion_and_parity_report.json")

if __name__ == '__main__':
    main()
