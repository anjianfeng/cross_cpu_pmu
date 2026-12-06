#!/usr/bin/env python3
"""Regenerate revision figures from the archived per-program CSV files."""
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

EXPERIMENT_DIR = Path(__file__).resolve().parent
REVISION_DIR = EXPERIMENT_DIR.parent
INPUT_DIR = REVISION_DIR / "inputs"
OUT = REVISION_DIR / "figures"
OUT.mkdir(parents=True, exist_ok=True)
RED = "#dc2626"
ORANGE = "#ea580c"
GREEN = "#15803d"
BLUE = "#1d4ed8"
SLATE = "#334155"


def card(ax, x, y, w, h, title, lines, edge, face):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.4,rounding_size=1.5",
                                linewidth=1.5, edgecolor=edge,
                                facecolor=face, zorder=2))
    ax.text(x + 1.6, y + h - 2.2, title, ha="left", va="top",
            fontsize=9.2, fontweight="bold", color=edge, zorder=3)
    ax.plot([x + 1.4, x + w - 1.4], [y + h - 6.4, y + h - 6.4],
            color=edge, linewidth=0.9, alpha=0.5, zorder=3)
    ty = y + h - 9.0
    for text, color, weight in lines:
        ax.text(x + 1.6, ty, text, ha="left", va="top", fontsize=8.0,
                color=color, fontweight=weight, zorder=3, linespacing=1.35)
        ty -= 6.4


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="-|>", mutation_scale=13,
                                 linewidth=1.5, color=SLATE,
                                 shrinkA=1, shrinkB=1, zorder=1))


def main():
    os.makedirs(OUT, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    CW, CH = 46.0, 37.0
    CX = [2.5, 51.5]
    CY = [50.0, 8.0]

    card(ax, CX[0], CY[0], CW, CH,
         "H1  Monotonic Linearity",
         [("Observed ratio range: 0.84x-9.99x", RED, "bold"),
          ("Severe collinearity: condition 3.72e12", SLATE, "normal"),
          ("Coefficient signs are not a valid test", ORANGE, "bold"),
          ("Formal monotonicity test not performed", GREEN, "bold")],
         BLUE, "#eff6ff")
    card(ax, CX[1], CY[0], CW, CH,
         "H2  Homogeneous Training Set",
         [("Rich159 ratio CV = 51.7% (ddof=1)", RED, "bold"),
          ("Five heterogeneous benchmark suites", SLATE, "normal"),
          ("Full-LOPO constant baseline: 29.62%", ORANGE, "bold"),
          ("Pool size and suite mix are confounded", GREEN, "bold")],
         BLUE, "#eff6ff")
    card(ax, CX[0], CY[1], CW, CH,
         "H3  Dense Local Neighborhoods",
         [("H3 remains inconclusive", GREEN, "bold"),
          ("1st/kth distance: 1.46/3.15 vs 1.70/3.35", SLATE, "normal"),
          ("Same-suite neighbours: 16.65% vs 0%", ORANGE, "bold"),
          ("No target-response stability test", GREEN, "bold")],
         BLUE, "#eff6ff")
    card(ax, CX[1], CY[1], CW, CH,
         "Same-source held-out effect",
         [("Base 18 features: 20.37% MAPE", ORANGE, "bold"),
          ("Rich 33 features: 14.51% MAPE", GREEN, "bold"),
          ("Paired gain: 5.87 pp [2.04, 10.72]", GREEN, "bold"),
          ("Base18+top-down8: +0.23 pp [-2.52, 3.16]", SLATE, "normal")],
         "#475569", "#f8fafc")
    ax.text(50, 2.2,
            "H1/H3 remain unresolved; H2 dispersion and the fixed-split combined-feature "
            "difference are descriptive and tuning-conditional.",
            ha="center", va="center", fontsize=7.2, color=SLATE,
            style="italic")
    path = os.path.join(OUT, "fig1_why_lacross_fails.png")
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(path)

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((2, 80), 96, 11,
                                boxstyle="round,pad=0.3,rounding_size=1.0",
                                linewidth=1.2, edgecolor="#2563eb",
                                facecolor="#eff6ff", zorder=1))
    ax.text(50, 85.5,
            "HOST  (x86 Golden Cove, bare-metal)  —  host trace collected once per run",
            ha="center", va="center", fontsize=8.4,
            fontweight="bold", color=BLUE)
    BW, BH = 27.0, 21.0
    XS = [17.0, 50.0, 83.0]
    Y_TOP, Y_BOT = 60.0, 29.0
    steps = [
        (XS[0], Y_TOP, "1. Collect", "PMU counters +\nIR phase profile"),
        (XS[1], Y_TOP, "2. Resample", "5000-BB phases\n→ 100 progress bins"),
        (XS[2], Y_TOP, "3. Features", "8 base + 10 structural\n+ 15 top-down/cache = 33"),
        (XS[2], Y_BOT, "4. Label", "y = log10\n(ARM / x86 cycles)"),
        (XS[1], Y_BOT, "5. Model", "GBDT\n300 trees, depth 4"),
        (XS[0], Y_BOT, "6. Predict", "ARM cycle estimate\n(execution-time proxy)"),
    ]
    colors = [("#f1f5f9", "#64748b"), ("#f1f5f9", "#64748b"),
              ("#f1f5f9", "#64748b"), ("#fef3c7", "#d97706"),
              ("#ede9fe", "#7c3aed"), ("#dcfce7", "#16a34a")]
    for (x, y, title, body), (fc, ec) in zip(steps, colors):
        ax.add_patch(FancyBboxPatch((x - BW / 2, y - BH / 2), BW, BH,
                                    boxstyle="round,pad=0.4,rounding_size=1.4",
                                    linewidth=1.4, edgecolor=ec,
                                    facecolor=fc, zorder=2))
        ax.text(x, y + BH / 2 - 2.6, title, ha="center", va="top",
                fontsize=9.6, fontweight="bold", color=ec, zorder=3)
        ax.text(x, y - 2.0, body, ha="center", va="center",
                fontsize=8.2, color="#1f2937", zorder=3, linespacing=1.4)
    arrow(ax, XS[0] + BW / 2 + 0.6, Y_TOP, XS[1] - BW / 2 - 0.6, Y_TOP)
    arrow(ax, XS[1] + BW / 2 + 0.6, Y_TOP, XS[2] - BW / 2 - 0.6, Y_TOP)
    arrow(ax, XS[2], Y_TOP - BH / 2 - 0.6, XS[2], Y_BOT + BH / 2 + 0.6)
    arrow(ax, XS[2] - BW / 2 - 0.6, Y_BOT, XS[1] + BW / 2 + 0.6, Y_BOT)
    arrow(ax, XS[1] - BW / 2 - 0.6, Y_BOT, XS[0] + BW / 2 + 0.6, Y_BOT)
    ax.text(50, 13.5,
            "Training: one FTC663 trace supplies the labels y = log10(ARM / x86).   "
            "Deployment: no target trace — host-side features (steps 1–3) suffice.",
            ha="center", va="center", fontsize=7.8, color=SLATE,
            style="italic", linespacing=1.5)
    overview = os.path.join(OUT, "fig2_approach_overview.png")
    fig.savefig(overview, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(overview)

    # Figure 5: held-out models supported by the same per-program archive.
    with open(INPUT_DIR / "holdout_per_program.csv", newline="") as f:
        heldout_rows = list(csv.DictReader(f))
    heldout_configs = ["const", "ridge_base18", "ridge_rich33",
                       "lasso_base18", "lasso_rich33", "gbdt_base18",
                       "gbdt_rich33"]
    heldout_labels = ["Constant", "Ridge 18", "Ridge 33", "Lasso 18",
                      "Lasso 33", "GBDT 18", "GBDT 33"]
    heldout_values = [np.mean([float(r["ape"]) for r in heldout_rows
                               if r["config"] == cfg])
                      for cfg in heldout_configs]
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    bars = ax.bar(np.arange(len(heldout_configs)), heldout_values, 0.62,
                  color="#4c72b0")
    ax.set_xticks(np.arange(len(heldout_configs)))
    ax.set_xticklabels(heldout_labels, rotation=30, ha="right", fontsize=7.5)
    ax.set_ylabel("MAPE (%)", fontsize=9)
    ax.set_ylim(0, 34)
    ax.tick_params(axis="y", labelsize=8)
    for bar, value in zip(bars, heldout_values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.3, f"{value:.1f}",
                ha="center", va="bottom", fontsize=6.5)
    fig.tight_layout()
    heldout_figure = OUT / "fig4b_heldout.png"
    fig.savefig(heldout_figure, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(heldout_figure)

    # Figure 6: correlation-only diagnostic; do not use the incompatible MAPE columns.
    with open(INPUT_DIR / "dtw_per_program_rich.csv", newline="") as f:
        dtw_rows = list(csv.DictReader(f))
    cr = np.array([float(r["corr_ratio"]) for r in dtw_rows])
    cd = np.array([float(r["corr_dtw"]) for r in dtw_rows])
    shape_up = cd > cr
    n_up = int(shape_up.sum())
    n_not_up = len(dtw_rows) - n_up
    assert (len(dtw_rows), n_up, n_not_up) == (159, 83, 76)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.scatter(cr[shape_up], cd[shape_up], c="#15803d", alpha=0.75, s=34,
               label=f"correlation improved ({n_up})")
    ax.scatter(cr[~shape_up], cd[~shape_up], c="#64748b", alpha=0.55, s=30,
               label=f"correlation not improved ({n_not_up})")
    ax.plot([-1, 1], [-1, 1], "k--", alpha=0.5, label="y = x")
    ax.set(xlim=(-1, 1), ylim=(-1, 1),
           xlabel="Ratio-alignment shape correlation",
           ylabel="DTW-alignment shape correlation")
    ax.set_title(f"DTW trajectory-shape diagnostic ({len(dtw_rows)} programs)",
                 fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    dtw_figure = OUT / "fig5_dtw_scatter.png"
    fig.savefig(dtw_figure, dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(dtw_figure)

    # Figure 8: geometry and diversity only; no mechanical effective-neighbor panel.
    with open(EXPERIMENT_DIR / "density_per_program.csv", newline="") as f:
        density_rows = list(csv.DictReader(f))
    density_metrics = [("median_nn1_distance", "1st-NN distance"),
                       ("median_knn_distance", "kth-NN distance"),
                       ("median_distinct_programs", "Distinct programs")]
    protocols = ["matched-LOPO", "held-out"]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3))
    for ax, (metric, ylabel) in zip(axes, density_metrics):
        data = [[float(r[metric]) for r in density_rows if r["protocol"] == p]
                for p in protocols]
        ax.boxplot(data, tick_labels=["Matched\nLOPO", "Held-out"], showmeans=True)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle("Local-neighborhood diagnostics (18 features, k=1000)")
    fig.tight_layout()
    density_figure = OUT / "fig7_density.png"
    fig.savefig(density_figure, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(density_figure)


if __name__ == "__main__":
    main()
