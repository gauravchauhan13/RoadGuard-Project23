"""
visualize_phase6.py - Generates high-resolution PNG plots for Phase 6 experiments
from C++-produced CSV metric files.
"""

import os
import matplotlib.pyplot as plt
import pandas as pd

def main():
    base_dir = "outputs/phase6"
    print("Generating Phase 6 PNG plots...")

    # 1. Optimizer convergence plot
    opt_dir = os.path.join(base_dir, "optimizer_comparison")
    bgd_file = os.path.join(opt_dir, "batch_gd_history.csv")
    sgd_file = os.path.join(opt_dir, "sgd_history.csv")
    mom_file = os.path.join(opt_dir, "momentum_history.csv")
    nag_file = os.path.join(opt_dir, "nesterov_history.csv")

    if all(os.path.exists(f) for f in [bgd_file, sgd_file, mom_file, nag_file]):
        df_bgd = pd.read_csv(bgd_file)
        df_sgd = pd.read_csv(sgd_file)
        df_mom = pd.read_csv(mom_file)
        df_nag = pd.read_csv(nag_file)

        plt.figure(figsize=(10, 6))
        plt.plot(df_bgd['epoch'], df_bgd['train_loss'], label='Batch GD (lr=0.5)', color='#f38ba8', lw=2)
        plt.plot(df_sgd['epoch'], df_sgd['train_loss'], label='SGD (lr=0.05)', color='#89b4fa', lw=2)
        plt.plot(df_mom['epoch'], df_mom['train_loss'], label='Momentum (lr=0.02, mu=0.9)', color='#a6e3a1', lw=2)
        plt.plot(df_nag['epoch'], df_nag['train_loss'], label='Nesterov (lr=0.02, mu=0.9)', color='#fab387', lw=2)
        plt.title('Phase 6: Optimizer Convergence Comparison (Two-Moons Dataset)', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Training Loss (MSE)', fontsize=12)
        plt.yscale('log')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(opt_dir, "optimizer_convergence.png"), dpi=200)
        plt.close()
        print("  Saved:", os.path.join(opt_dir, "optimizer_convergence.png"))

    # 2. Overfitting divergence plot
    overfit_dir = os.path.join(base_dir, "overfitting")
    overfit_csv = os.path.join(overfit_dir, "overfitting_curves.csv")
    if os.path.exists(overfit_csv):
        df_of = pd.read_csv(overfit_csv)
        plt.figure(figsize=(10, 6))
        plt.plot(df_of['epoch'], df_of['train_loss'], label='Train Loss (20 samples, 641 params)', color='#89b4fa', lw=2)
        plt.plot(df_of['epoch'], df_of['val_loss'], label='Validation Loss (Divergence)', color='#f38ba8', lw=2)
        plt.title('Phase 6: Controlled Overfitting Study (Generalization Gap)', fontsize=14, fontweight='bold')
        plt.xlabel('Epoch', fontsize=12)
        plt.ylabel('Loss (MSE)', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(fontsize=11)
        plt.tight_layout()
        plt.savefig(os.path.join(overfit_dir, "overfitting_curves.png"), dpi=200)
        plt.close()
        print("  Saved:", os.path.join(overfit_dir, "overfitting_curves.png"))

    print("Phase 6 PNG visual evidence generated successfully.")

if __name__ == "__main__":
    main()
