"""
visualize_phase7.py - Generates companion high-resolution PNG plots for Phase 7
from C++-produced CSV metric files.
"""

import os
import matplotlib.pyplot as plt
import pandas as pd

def main():
    base_dir = "outputs/phase7"
    print("Generating Phase 7 companion PNG plots...")

    # 1. Hebbian vs Oja Plot
    mod_heb_csv = os.path.join(base_dir, "modified_hebbian", "modified_hebbian_history.csv")
    if os.path.exists(mod_heb_csv):
        df = pd.read_csv(mod_heb_csv)
        plt.figure(figsize=(10, 6))
        plt.plot(df['step'], df['basic_norm'], label='Classical Hebbian (Divergent)', color='#f38ba8', lw=2)
        plt.plot(df['step'], df['oja_norm'], label="Oja's Rule (Stabilized to ||w|| -> 1.0)", color='#a6e3a1', lw=2)
        plt.title('Phase 7: Classical Hebbian vs Oja Modified Hebbian Weight Norm', fontsize=14, fontweight='bold')
        plt.xlabel('Step', fontsize=12)
        plt.ylabel('Weight Norm ||w|| (Log Scale)', fontsize=12)
        plt.yscale('log')
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(fontsize=11)
        plt.tight_layout()
        out_path = os.path.join(base_dir, "modified_hebbian", "hebbian_vs_oja.png")
        plt.savefig(out_path, dpi=200)
        plt.close()
        print("  Saved:", out_path)

    # 2. Competitive Clustering Plot
    comp_assign_csv = os.path.join(base_dir, "competitive", "competitive_assignments.csv")
    comp_history_csv = os.path.join(base_dir, "competitive", "competitive_history.csv")
    if os.path.exists(comp_assign_csv) and os.path.exists(comp_history_csv):
        df_pts = pd.read_csv(comp_assign_csv)
        df_hist = pd.read_csv(comp_history_csv)

        plt.figure(figsize=(9, 8))
        colors = ['#89b4fa', '#a6e3a1', '#fab387']
        for c in range(3):
            sub = df_pts[df_pts['assigned_cluster'] == c]
            plt.scatter(sub['x0'], sub['x1'], c=colors[c], label=f'Cluster {c+1}', alpha=0.7, s=40)

        # Plot final prototype positions
        last_row = df_hist.iloc[-1]
        for k in range(3):
            m0 = last_row[f'm{k}_0']
            m1 = last_row[f'm{k}_1']
            plt.scatter(m0, m1, c='#f9e2af', marker='D', s=120, edgecolors='black', lw=1.5,
                        label=f'Prototype {k+1}' if k == 0 else "")
            plt.text(m0 + 0.1, m1 + 0.1, f'P{k+1}', fontsize=12, fontweight='bold', color='#1e1e2e')

        plt.title('Phase 7: Winner-Take-All Competitive Learning Prototypes & Clusters', fontsize=14, fontweight='bold')
        plt.xlabel('Feature 0', fontsize=12)
        plt.ylabel('Feature 1', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.legend(fontsize=11)
        plt.tight_layout()
        out_path = os.path.join(base_dir, "competitive", "competitive_clusters.png")
        plt.savefig(out_path, dpi=200)
        plt.close()
        print("  Saved:", out_path)

    # 3. Energy Trajectory Plot
    energy_csv = os.path.join(base_dir, "energy", "energy_trajectory.csv")
    if os.path.exists(energy_csv):
        df_e = pd.read_csv(energy_csv)
        plt.figure(figsize=(9, 5))
        plt.plot(df_e['step'], df_e['energy'], marker='o', color='#fab387', lw=2, markersize=6)
        plt.title('Phase 7: Discrete Hopfield Model Lyapunov Energy Minimization', fontsize=14, fontweight='bold')
        plt.xlabel('Asynchronous State Update Step', fontsize=12)
        plt.ylabel('Energy E(s)', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        out_path = os.path.join(base_dir, "energy", "energy_trajectory.png")
        plt.savefig(out_path, dpi=200)
        plt.close()
        print("  Saved:", out_path)

    print("Phase 7 companion PNG plots completed.")

if __name__ == "__main__":
    main()
