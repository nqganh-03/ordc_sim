"""
simulation/run_experiments.py
==============================
Full experiment sweep matching paper Section V-C (Figures 4 and 5).

Sweeps:
  α  ∈ {0.1, 0.5, 1, 2, 4, 6}       (paper Figure 4 / 5 x-axis)
  β  ∈ {0.5, 1.0, 1.5}               (paper: three sub-figures per figure)
  user_scale ∈ {10, 20}              (paper: Figure 4 = 10×, Figure 5 = 20×)

Outputs:
  results/raw_results.csv            — one row per (algorithm, α, β, scale)
  results/figures/fig4_*.png         — Figure 4 equivalents (10× users)
  results/figures/fig5_*.png         — Figure 5 equivalents (20× users)

Usage:
  python simulation/run_experiments.py
"""

import sys
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import product

sys.path.insert(0, str(Path(__file__).parent.parent))

from simulation.azure_loader import load_azure_trace
from simulation.engine import run_simulation
from analysis.plot_extras import (
    plot_breakdown, plot_heatmap, plot_beta_lines, plot_coldstart,
)


# ── Experiment parameters (paper Section V-C) ────────────────────────────────
ALPHA_VALUES  = [0.1, 0.5, 1.0, 2.0, 4.0, 6.0]
BETA_VALUES   = [0.5, 1.0, 1.5]
USER_SCALES   = [10.0, 20.0]
T             = 1000
BASE_LOAD     = 20     # base requests per slot before user_scale and azure mult
# Note: paper does not specify exact request rate. BASE_LOAD=20 gives realistic
# per-service inter-arrival times that produce meaningful cold-start frequencies
# across all alpha values. With user_scale=10: 200 req/slot total, ~13/zone,
# inter-arrival ~17 slots for the least popular service at beta=1.0 — ensuring
# containers expire naturally when alpha*r_nk grows (x_star shrinks).

PROC_DIR      = Path(__file__).parent.parent / "data" / "processed"
RESULTS_DIR   = Path(__file__).parent.parent / "results"
FIGURES_DIR   = RESULTS_DIR / "figures"


def load_processed_data():
    nodes_df    = pd.read_csv(PROC_DIR / "nodes.csv")
    costs_df    = pd.read_csv(PROC_DIR / "costs.csv")
    latency_df  = pd.read_csv(PROC_DIR / "latency.csv")
    services_df = pd.read_csv(PROC_DIR / "services.csv")
    return nodes_df, costs_df, latency_df, services_df


def run_all(verbose: bool = False) -> pd.DataFrame:
    """Run the full experiment grid. Returns results DataFrame."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Loading processed data...")
    nodes_df, costs_df, latency_df, services_df = load_processed_data()

    print("[2/3] Loading Azure trace...")
    azure_mults = load_azure_trace(n_slots=T)

    print(f"[3/3] Running {len(ALPHA_VALUES) * len(BETA_VALUES) * len(USER_SCALES)} "
          f"configurations × 2 algorithms = "
          f"{len(ALPHA_VALUES) * len(BETA_VALUES) * len(USER_SCALES) * 2} simulations...")
    print(f"      Each simulation: T={T} slots\n")

    all_results = []
    total_configs = len(ALPHA_VALUES) * len(BETA_VALUES) * len(USER_SCALES)
    done = 0

    for user_scale, beta in product(USER_SCALES, BETA_VALUES):
        for alpha in ALPHA_VALUES:
            done += 1
            start = time.time()
            print(f"  [{done:2d}/{total_configs}] α={alpha:.1f}  β={beta}  "
                  f"scale={int(user_scale)}×  ...", end="", flush=True)

            sim_results = run_simulation(
                nodes_df      = nodes_df,
                costs_df      = costs_df,
                latency_df    = latency_df,
                services_df   = services_df,
                azure_mults   = azure_mults,
                alpha         = alpha,
                beta          = beta,
                user_scale    = user_scale,
                T             = T,
                base_load     = BASE_LOAD,
                verbose       = verbose,
            )

            elapsed = time.time() - start
            for r in sim_results:
                all_results.append({
                    "algorithm":      r.algorithm,
                    "alpha":          r.alpha,
                    "beta":           r.beta,
                    "user_scale":     r.user_scale,
                    "total_cost":     r.total_cost,
                    "instantiation":  r.instantiation,
                    "retention":      r.retention,
                    "network":        r.network,
                    "cold_start_freq": r.cold_start_frequency,
                })

            ordc_cost = sim_results[0].total_cost
            fc_cost   = sim_results[1].total_cost
            hist_cost = sim_results[2].total_cost
            wq_cost   = sim_results[3].total_cost
            pct_fc   = (1 - ordc_cost / fc_cost)   * 100 if fc_cost   > 0 else 0
            pct_hist = (1 - ordc_cost / hist_cost) * 100 if hist_cost > 0 else 0
            pct_wq   = (1 - ordc_cost / wq_cost)   * 100 if wq_cost   > 0 else 0
            print(f" O-RDC={ordc_cost:.0f}  FC={fc_cost:.0f}  HIST={hist_cost:.0f}  WQ={wq_cost:.0f}  "
                  f"vs FC:{pct_fc:.1f}%  vs HIST:{pct_hist:.1f}%  vs WQ:{pct_wq:.1f}%  ({elapsed:.1f}s)")

    df = pd.DataFrame(all_results)
    csv_path = RESULTS_DIR / "raw_results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n[✓] Results saved to {csv_path}")
    return df


def plot_results(df: pd.DataFrame):
    """
    Reproduce Figures 4 and 5 from the paper.
    Figure 4: 10× users, three sub-figures for β = 0.5 / 1.0 / 1.5
    Figure 5: 20× users, three sub-figures for β = 0.5 / 1.0 / 1.5
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    alpha_labels = [str(a) + "x" for a in ALPHA_VALUES]
    colors = {"O-RDC": "#2196F3", "HIST": "#4CAF50", "FC": "#FF9800", "WQ": "#9C27B0"}

    for scale in USER_SCALES:
        scale_df = df[df["user_scale"] == scale]

        # Normalise total cost: divide by the max cost across all algorithms
        # for this (scale) configuration so bars sit in [0, 1]
        max_cost = scale_df["total_cost"].max()
        if max_cost <= 0:
            continue
        scale_df = scale_df.copy()
        scale_df["norm_cost"] = scale_df["total_cost"] / max_cost

        fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
        fig_num = 4 if scale == 10.0 else 5

        for ax_idx, beta in enumerate(BETA_VALUES):
            ax     = axes[ax_idx]
            sub_df = scale_df[scale_df["beta"] == beta]

            x       = np.arange(len(ALPHA_VALUES))
            bar_w   = 0.20                    # narrower to fit 4 bars per group
            algos   = ["O-RDC", "HIST", "FC", "WQ"]
            offsets = [-1.5*bar_w, -0.5*bar_w, 0.5*bar_w, 1.5*bar_w]

            for i, algo in enumerate(algos):
                algo_df = sub_df[sub_df["algorithm"] == algo].sort_values("alpha")
                costs   = algo_df["norm_cost"].values
                ax.bar(
                    x + offsets[i],
                    costs,
                    width    = bar_w,
                    label    = algo,
                    color    = colors[algo],
                    alpha    = 0.85,
                    edgecolor= "white",
                    linewidth= 0.5,
                )

            ax.set_xticks(x)   # centred on each α group
            ax.set_xticklabels(alpha_labels, fontsize=9)
            ax.set_xlabel("Weight on α", fontsize=10)
            ax.set_title(f"Zipf-β = {beta}", fontsize=10)
            if ax_idx == 0:
                ax.set_ylabel("Normalised Total Cost", fontsize=10)
            ax.set_ylim(0, 1.15)
            ax.legend(fontsize=8, loc="upper left")
            ax.grid(axis="y", linewidth=0.4, alpha=0.6)

        fig.suptitle(
            f"Fig. {fig_num}  Total cost with {int(scale)}× users",
            fontsize=11, fontweight="bold"
        )
        plt.tight_layout()
        out = FIGURES_DIR / f"fig{fig_num}_scale{int(scale)}x.png"
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[✓] Saved {out}")


if __name__ == "__main__":
    df = run_all(verbose=False)
    print("\nPlotting Figures 4 & 5...")
    plot_results(df)
    print("\nPlotting additional figures...")
    plot_breakdown(df, user_scale=10.0)
    plot_breakdown(df, user_scale=20.0)
    plot_heatmap(df)
    plot_beta_lines(df)
    plot_coldstart(df)
    print("\nDone. Check results/figures/")