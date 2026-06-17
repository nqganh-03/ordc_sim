"""
analysis/plot_extras.py
========================
Additional visualisations beyond Figures 4 and 5.

Produces:
  results/figures/fig_breakdown_10x.png  — stacked cost breakdown (10× users)
  results/figures/fig_breakdown_20x.png  — stacked cost breakdown (20× users)
  results/figures/fig_heatmap.png        — O-RDC improvement % heatmap
  results/figures/fig_beta_lines.png     — cost vs β line chart
  results/figures/fig_coldstart.png      — cold-start frequency vs α (if data present)

Usage:
  python analysis/plot_extras.py
  python analysis/plot_extras.py --csv results/raw_results.csv
"""

import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from pathlib import Path

RESULTS_DIR = Path(__file__).parent.parent / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

ALPHA_VALUES = [0.1, 0.5, 1.0, 2.0, 4.0, 6.0]
BETA_VALUES  = [0.5, 1.0, 1.5]
ALPHA_LABELS = ["0.1x", "0.5x", "1.0x", "2.0x", "4.0x", "6.0x"]

ORDC_COLOR = "#2196F3"
FC_COLOR   = "#FF9800"
HIST_COLOR = "#4CAF50"
WQ_COLOR   = "#9C27B0"
INST_COLOR = "#E53935"
RET_COLOR  = "#43A047"
NET_COLOR  = "#7E57C2"


# ── Helper ────────────────────────────────────────────────────────────────────

def load(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df["alpha"] = df["alpha"].round(1)
    df["beta"]  = df["beta"].round(1)
    return df


# ── Figure A: Cost breakdown (stacked bars) ───────────────────────────────────

def plot_breakdown(df: pd.DataFrame, user_scale: float):
    """
    Stacked bar chart: instantiation + retention + network per algorithm per α.
    One sub-figure per β value.  Fixed user_scale.
    Shows WHY O-RDC wins: it balances instantiation vs retention better than FC.
    """
    sub = df[df["user_scale"] == user_scale].copy()
    max_cost = sub["total_cost"].max()
    for col in ["instantiation", "retention", "network"]:
        sub[f"{col}_norm"] = sub[col] / max_cost

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    fig_num = 4 if user_scale == 10.0 else 5
    fig.suptitle(
        f"Cost Breakdown — {int(user_scale)}× users\n"
        "(Normalised, stacked: Instantiation + Retention + Network)",
        fontsize=11, fontweight="bold"
    )

    for ax_idx, beta in enumerate(BETA_VALUES):
        ax    = axes[ax_idx]
        b_sub = sub[sub["beta"] == beta].sort_values("alpha")
        x     = np.arange(len(ALPHA_VALUES))
        bar_w = 0.20

        algo_styles = [
            ("O-RDC", -1.5*bar_w, INST_COLOR,  RET_COLOR,  NET_COLOR),
            ("FC",    -0.5*bar_w, "#EF9A9A",   "#A5D6A7",  "#CE93D8"),
            ("HIST",   0.5*bar_w, "#FF7043",   "#66BB6A",  "#AB47BC"),
            ("WQ",     1.5*bar_w, "#CE93D8",   "#B39DDB",  "#80CBC4"),
        ]
        for algo, offset, ic, rc, nc in algo_styles:
            a_df  = b_sub[b_sub["algorithm"] == algo]
            inst  = a_df["instantiation_norm"].values
            ret   = a_df["retention_norm"].values
            net   = a_df["network_norm"].values
            xpos  = x + offset

            ax.bar(xpos, inst, bar_w, label=f"{algo} Instantiation" if ax_idx == 0 else "",
                   color=ic, alpha=0.9)
            ax.bar(xpos, ret,  bar_w, bottom=inst,
                   label=f"{algo} Retention" if ax_idx == 0 else "",
                   color=rc, alpha=0.9)
            ax.bar(xpos, net,  bar_w, bottom=inst + ret,
                   label=f"{algo} Network" if ax_idx == 0 else "",
                   color=nc, alpha=0.9)

            for j, xp in enumerate(xpos):
                total = inst[j] + ret[j] + net[j]
                ax.text(xp, total + 0.01, algo[0], ha="center", va="bottom",
                        fontsize=7, color="grey")

        ax.set_xticks(x)
        ax.set_xticklabels(ALPHA_LABELS, fontsize=9)
        ax.set_xlabel("Weight on α", fontsize=10)
        ax.set_title(f"Zipf-β = {beta}", fontsize=10)
        if ax_idx == 0:
            ax.set_ylabel("Normalised Total Cost", fontsize=10)
        ax.set_ylim(0, 1.2)
        ax.grid(axis="y", linewidth=0.4, alpha=0.5)

    # Shared legend
    handles = [
        plt.Rectangle((0,0),1,1, color=INST_COLOR, alpha=0.9, label="O-RDC Instantiation"),
        plt.Rectangle((0,0),1,1, color="#EF9A9A",   alpha=0.9, label="FC Instantiation"),
        plt.Rectangle((0,0),1,1, color="#FF7043",   alpha=0.9, label="HIST Instantiation"),
        plt.Rectangle((0,0),1,1, color=RET_COLOR,   alpha=0.9, label="O-RDC Retention"),
        plt.Rectangle((0,0),1,1, color="#A5D6A7",   alpha=0.9, label="FC Retention"),
        plt.Rectangle((0,0),1,1, color="#66BB6A",   alpha=0.9, label="HIST Retention"),
        plt.Rectangle((0,0),1,1, color=NET_COLOR,   alpha=0.9, label="O-RDC Network"),
        plt.Rectangle((0,0),1,1, color="#CE93D8",   alpha=0.9, label="WQ Instantiation"),
        plt.Rectangle((0,0),1,1, color="#B39DDB",   alpha=0.9, label="WQ Retention"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.5, -0.05))
    plt.tight_layout()

    out = FIGURES_DIR / f"fig_breakdown_{int(user_scale)}x.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved {out}")


# ── Figure B: Improvement heatmap ─────────────────────────────────────────────

def plot_heatmap(df: pd.DataFrame):
    """
    Four heatmaps (2 user scales × 2 baselines).
    Each cell = O-RDC improvement % over FC (top row) and over HIST (bottom row).
    """
    fig, axes = plt.subplots(3, 2, figsize=(14, 12))
    fig.suptitle("O-RDC improvement (%) over baselines", fontsize=12, fontweight="bold")

    comparisons = [("FC", "vs FC"), ("HIST", "vs HIST"), ("WQ", "vs WQ")]

    for row_idx, (baseline, row_label) in enumerate(comparisons):
        for col_idx, scale in enumerate([10.0, 20.0]):
            ax   = axes[row_idx][col_idx]
            sub  = df[df["user_scale"] == scale]
            ordc = sub[sub["algorithm"] == "O-RDC"].sort_values(["beta", "alpha"])
            base = sub[sub["algorithm"] == baseline].sort_values(["beta", "alpha"])

            matrix = np.zeros((len(BETA_VALUES), len(ALPHA_VALUES)))
            for bi, beta in enumerate(BETA_VALUES):
                for ai, alpha in enumerate(ALPHA_VALUES):
                    o = ordc[(ordc["beta"] == beta) & (ordc["alpha"] == alpha)]["total_cost"].values
                    b = base[(base["beta"] == beta) & (base["alpha"] == alpha)]["total_cost"].values
                    if len(o) > 0 and len(b) > 0 and b[0] > 0:
                        matrix[bi, ai] = (1 - o[0] / b[0]) * 100

            im = ax.imshow(matrix, cmap="YlGn", vmin=-20, vmax=70, aspect="auto")
            ax.set_xticks(range(len(ALPHA_VALUES)))
            ax.set_xticklabels(ALPHA_LABELS, fontsize=9)
            ax.set_yticks(range(len(BETA_VALUES)))
            ax.set_yticklabels([f"β={b}" for b in BETA_VALUES], fontsize=9)
            ax.set_title(f"{row_label} — {int(scale)}× users", fontsize=10)
            ax.set_xlabel("Weight on α", fontsize=9)

            for bi in range(len(BETA_VALUES)):
                for ai in range(len(ALPHA_VALUES)):
                    ax.text(ai, bi, f"{matrix[bi, ai]:.1f}%",
                            ha="center", va="center", fontsize=8,
                            color="black" if matrix[bi, ai] < 40 else "white")

            plt.colorbar(im, ax=ax, label="% improvement", shrink=0.8)

    plt.tight_layout()
    out = FIGURES_DIR / "fig_heatmap.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved {out}")


# ── Figure C: β effect line chart ─────────────────────────────────────────────

def plot_beta_lines(df: pd.DataFrame):
    """
    Line chart: total cost vs β for each algorithm and user scale.
    One line per (algorithm, user_scale) combination, averaged across α.
    Shows how Zipf skewness affects each algorithm.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    fig.suptitle("Effect of Zipf-β on Total Cost\n(averaged across all α values)",
                 fontsize=11, fontweight="bold")

    for ax_idx, scale in enumerate([10.0, 20.0]):
        ax  = axes[ax_idx]
        sub = df[df["user_scale"] == scale]

        for algo, color, ls in [("O-RDC", ORDC_COLOR, "-o"), ("FC", FC_COLOR, "-s"), ("HIST", HIST_COLOR, "-^"), ("WQ", WQ_COLOR, "-D")]:
            a_df = sub[sub["algorithm"] == algo]
            means = a_df.groupby("beta")["total_cost"].mean()
            ax.plot(means.index, means.values, ls, color=color,
                    label=algo, linewidth=2, markersize=7)

            # Also show min/max band
            lo = a_df.groupby("beta")["total_cost"].min()
            hi = a_df.groupby("beta")["total_cost"].max()
            ax.fill_between(lo.index, lo.values, hi.values,
                            color=color, alpha=0.12)

        ax.set_xticks(BETA_VALUES)
        ax.set_xticklabels([f"β={b}" for b in BETA_VALUES], fontsize=10)
        ax.set_xlabel("Zipf-β", fontsize=10)
        ax.set_ylabel("Total Cost (ms, averaged over α)", fontsize=9)
        ax.set_title(f"{int(scale)}× users", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(linewidth=0.4, alpha=0.5)
        ax.yaxis.set_major_formatter(
            mtick.FuncFormatter(lambda x, _: f"{x/1e3:.0f}k")
        )

    plt.tight_layout()
    out = FIGURES_DIR / "fig_beta_lines.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved {out}")


# ── Figure D: Cold-start frequency vs α ───────────────────────────────────────

def plot_coldstart(df: pd.DataFrame):
    """
    Reproduces Figure 7 from the paper (cold-start frequency part).
    Paper: 'cold-start frequency of O-RDC increases from 32.4% to 96.5%
             as α grows. Cold-start frequency of all baselines < 40%.'

    Requires cold_start_freq column in the CSV (added by updated engine).
    """
    if "cold_start_freq" not in df.columns:
        print("  [!] cold_start_freq column not found — skipping Figure 7")
        print("      Update engine.py and re-run experiments to generate this data.")
        return

    # Average across β values (paper Figure 7 shows one line per algorithm)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    fig.suptitle("Cold-Start Frequency vs α\n(averaged across β values)",
                 fontsize=11, fontweight="bold")

    for ax_idx, scale in enumerate([10.0, 20.0]):
        ax  = axes[ax_idx]
        sub = df[df["user_scale"] == scale]

        for algo, color, ls in [("O-RDC", ORDC_COLOR, "-o"), ("FC", FC_COLOR, "-s"), ("HIST", HIST_COLOR, "-^"), ("WQ", WQ_COLOR, "-D")]:
            a_df  = sub[sub["algorithm"] == algo]
            means = a_df.groupby("alpha")["cold_start_freq"].mean()
            ax.plot(means.index, means.values * 100, ls, color=color,
                    label=algo, linewidth=2, markersize=7)

        ax.set_xticks(ALPHA_VALUES)
        ax.set_xticklabels(ALPHA_LABELS, fontsize=9)
        ax.set_xlabel("Weight on α", fontsize=10)
        ax.set_ylabel("Cold-Start Frequency (%)", fontsize=10)
        ax.set_title(f"{int(scale)}× users", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(linewidth=0.4, alpha=0.5)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())

    plt.tight_layout()
    out = FIGURES_DIR / "fig_coldstart.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[✓] Saved {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(RESULTS_DIR / "raw_results.csv"))
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"[!] CSV not found at {csv_path}")
        print("    Run: python simulation/run_experiments.py first")
        sys.exit(1)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load(csv_path)

    print("Generating additional visualisations...")
    plot_breakdown(df, user_scale=10.0)
    plot_breakdown(df, user_scale=20.0)
    plot_heatmap(df)
    plot_beta_lines(df)
    plot_coldstart(df)   # skips gracefully if cold_start_freq column absent
    print("\nDone. Check results/figures/")