"""
visualize_phase8.py - Generates companion high-resolution PNG plots for Phase 8
from C++-produced CSV metric files.
"""

import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def main():
    base_dir = "outputs/phase8"
    print("Generating Phase 8 companion PNG plots...")

    # 1. Instance Features Plot
    inst_csv = os.path.join(base_dir, "instance_analysis", "instance_features.csv")
    if os.path.exists(inst_csv):
        df = pd.read_csv(inst_csv)
        plt.figure(figsize=(9, 5))
        bars = plt.bar(df['class_name'], df['area_px'], color=['#f38ba8', '#fab387', '#f9e2af', '#a6e3a1'], width=0.5)
        plt.title('Phase 8: Instance-Level Bounding Box Area by Class (Pixels)', fontsize=14, fontweight='bold')
        plt.xlabel('Damage Class Taxonomy', fontsize=12)
        plt.ylabel('BBox Area (px²)', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.6, axis='y')

        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2.0, yval + 500, f'{int(yval):,} px²', ha='center', va='bottom', fontsize=10, fontweight='bold')

        plt.tight_layout()
        out_path = os.path.join(base_dir, "instance_analysis", "instance_area_comparison.png")
        plt.savefig(out_path, dpi=200)
        plt.close()
        print("  Saved:", out_path)

    # 2. 2D Convolution Heatmap Plot
    conv2d_csv = os.path.join(base_dir, "convolution", "2d_convolution_steps.csv")
    if os.path.exists(conv2d_csv):
        df_conv = pd.read_csv(conv2d_csv)
        grid = np.zeros((3, 3))
        for _, row in df_conv.iterrows():
            grid[int(row['out_row']), int(row['out_col'])] = row['mac_sum']

        plt.figure(figsize=(6, 5))
        plt.imshow(grid, cmap='viridis', interpolation='nearest')
        plt.colorbar(label='MAC Sum')
        plt.title('Phase 8: 2D Convolution Output Feature Map (3x3)', fontsize=13, fontweight='bold')
        for r in range(3):
            for c in range(3):
                plt.text(c, r, f'{int(grid[r, c])}', ha='center', va='center', color='white' if grid[r, c] < 200 else 'black', fontweight='bold')
        plt.tight_layout()
        out_path = os.path.join(base_dir, "convolution", "2d_convolution_map.png")
        plt.savefig(out_path, dpi=200)
        plt.close()
        print("  Saved:", out_path)

    print("Phase 8 companion PNG plots completed.")

if __name__ == "__main__":
    main()
