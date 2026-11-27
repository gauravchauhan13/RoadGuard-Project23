#!/usr/bin/env python3
"""
Project 23 — Phase 4 Math Sandbox Companion Plotting Script
Reads structured CSV evidence produced by roadguard_math_demo and renders
publication-quality figures (if matplotlib is available).

NOTE: This script is purely an evidence-rendering utility. The authoritative
mathematical implementation resides 100% in native C++20 (src/fundamentals/).
"""

import sys
import os
from pathlib import Path

def main():
    phase4_dir = Path("outputs/phase4")
    if not phase4_dir.exists():
        print(f"Error: {phase4_dir} does not exist. Run 'roadguard_math_demo all' first.")
        return 1

    print("=== Scanning Phase 4 Math Demo Outputs ===")
    artifacts = list(phase4_dir.rglob("*"))
    csv_files = [f for f in artifacts if f.suffix == ".csv"]
    svg_files = [f for f in artifacts if f.suffix == ".svg"]
    json_files = [f for f in artifacts if f.suffix == ".json"]
    txt_files = [f for f in artifacts if f.suffix == ".txt"]

    print(f"Found {len(csv_files)} CSV data files:")
    for f in csv_files:
        print(f"  - {f}")

    print(f"Found {len(svg_files)} C++ generated standalone SVG diagrams:")
    for f in svg_files:
        print(f"  - {f}")

    print(f"Found {len(json_files)} metric JSON descriptors:")
    for f in json_files:
        print(f"  - {f}")

    print(f"Found {len(txt_files)} text logs:")
    for f in txt_files:
        print(f"  - {f}")

    # Check matplotlib
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd

        print("\nMatplotlib detected. Generating companion PNG figures...")

        # 1. Gradient check plot
        grad_csv = phase4_dir / "gradient_check" / "gradient_check.csv"
        if grad_csv.exists():
            df_grad = pd.read_csv(grad_csv)
            plt.figure(figsize=(8, 5))
            plt.plot(df_grad["x"], df_grad["analytical_grad"], label="Analytical f'(x)=2x", color="#1f77b4", linewidth=2.5)
            plt.plot(df_grad["x"], df_grad["numerical_grad"], "o", label="Numerical Central Diff (eps=1e-6)", color="#d62728", markersize=6)
            plt.title("Project 23: Finite Difference Gradient Check", fontsize=14, fontweight="bold")
            plt.xlabel("Parameter x", fontsize=12)
            plt.ylabel("Gradient df/dx", fontsize=12)
            plt.grid(True, linestyle="--", alpha=0.6)
            plt.legend(fontsize=11)
            png_out = phase4_dir / "gradient_check" / "gradient_comparison.png"
            plt.savefig(png_out, dpi=200, bbox_inches="tight")
            plt.close()
            print(f"  Generated: {png_out}")

        # 2. SVD singular values plot
        svd_csv = phase4_dir / "svd" / "svd_singular_values.csv"
        if svd_csv.exists():
            with open(svd_csv) as f:
                vals = [float(line.strip()) for line in f if line.strip()]
            plt.figure(figsize=(7, 4.5))
            bars = plt.bar(range(1, len(vals) + 1), vals, color="#2ca02c", edgecolor="#1b611b", width=0.5)
            plt.title("Project 23: SVD Singular Value Spectrum", fontsize=14, fontweight="bold")
            plt.xlabel("Index i", fontsize=12)
            plt.ylabel(r"Singular Value $\sigma_i$", fontsize=12)
            plt.xticks(range(1, len(vals) + 1), [rf"$\sigma_{{{i}}}$" for i in range(1, len(vals) + 1)])
            plt.grid(axis="y", linestyle="--", alpha=0.6)
            for bar in bars:
                yval = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2.0, yval + 1.0, f"{yval:.2f}", ha="center", va="bottom", fontweight="bold")
            png_out = phase4_dir / "svd" / "svd_spectrum.png"
            plt.savefig(png_out, dpi=200, bbox_inches="tight")
            plt.close()
            print(f"  Generated: {png_out}")

    except ImportError as e:
        print(f"\nNote: Matplotlib or pandas not installed ({e}).")
        print("C++ native standalone SVG outputs provide primary visual evidence.")

    print("\nPhase 4 Math Demo verification scan complete.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
