#!/usr/bin/env python3
"""
Project 23 — Phase 5 Neural Network Fundamentals Companion Plotting Script
Reads structured CSV evidence produced by roadguard_nn_demo and renders
optional PNG figures (if matplotlib is available).

NOTE: The authoritative neural computations and standalone SVG vector graphics
are implemented 100% in native C++20 (src/fundamentals/).
"""

import sys
from pathlib import Path

def main():
    phase5_dir = Path("outputs/phase5")
    if not phase5_dir.exists():
        print(f"Error: {phase5_dir} does not exist. Run 'roadguard_nn_demo all' first.")
        return 1

    print("=== Scanning Phase 5 Neural Network Demo Outputs ===")
    artifacts = list(phase5_dir.rglob("*"))
    csv_files = [f for f in artifacts if f.suffix == ".csv"]
    svg_files = [f for f in artifacts if f.suffix == ".svg"]
    json_files = [f for f in artifacts if f.suffix == ".json"]

    print(f"Found {len(csv_files)} CSV data files:")
    for f in csv_files:
        print(f"  - {f}")

    print(f"Found {len(svg_files)} C++ generated standalone SVG diagrams:")
    for f in svg_files:
        print(f"  - {f}")

    print(f"Found {len(json_files)} metric JSON descriptors:")
    for f in json_files:
        print(f"  - {f}")

    # Check matplotlib
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd

        print("\nMatplotlib detected. Generating companion PNG figures...")

        # 1. XOR Training Curve
        xor_csv = phase5_dir / "xor" / "xor_training_curve.csv"
        if xor_csv.exists():
            df_xor = pd.read_csv(xor_csv)
            plt.figure(figsize=(8, 4.5))
            plt.plot(df_xor["epoch"], df_xor["loss"], color="#2ca02c", linewidth=2.5, label="MSE Loss")
            plt.title("Project 23: XOR Nonlinear Learning Convergence", fontsize=14, fontweight="bold")
            plt.xlabel("Training Epoch", fontsize=12)
            plt.ylabel("Mean Squared Error", fontsize=12)
            plt.grid(True, linestyle="--", alpha=0.6)
            plt.legend(fontsize=11)
            png_out = phase5_dir / "xor" / "xor_learning_curve.png"
            plt.savefig(png_out, dpi=200, bbox_inches="tight")
            plt.close()
            print(f"  Generated: {png_out}")

        # 2. Sigmoid Activation Plot
        sig_csv = phase5_dir / "sigmoid" / "sigmoid_values.csv"
        if sig_csv.exists():
            df_sig = pd.read_csv(sig_csv)
            plt.figure(figsize=(8, 4.5))
            plt.plot(df_sig["z"], df_sig["sigmoid"], color="#1f77b4", linewidth=2.5, label=r"$\sigma(z)$")
            plt.plot(df_sig["z"], df_sig["sigmoid_derivative"], "--", color="#ff7f0e", linewidth=2.0, label=r"$\sigma'(z)$")
            plt.title("Project 23: Logistic Sigmoid and Exact Derivative", fontsize=14, fontweight="bold")
            plt.xlabel("Input z", fontsize=12)
            plt.ylabel("Activation", fontsize=12)
            plt.grid(True, linestyle="--", alpha=0.6)
            plt.legend(fontsize=11)
            png_out = phase5_dir / "sigmoid" / "sigmoid_activation.png"
            plt.savefig(png_out, dpi=200, bbox_inches="tight")
            plt.close()
            print(f"  Generated: {png_out}")

    except ImportError as e:
        print(f"\nNote: Matplotlib or pandas not installed ({e}).")
        print("C++ native standalone SVG outputs provide primary visual evidence.")

    print("\nPhase 5 Neural Network Demo verification scan complete.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
