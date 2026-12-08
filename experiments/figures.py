"""Report figure: out-of-fold predicted vs TA grade, Approach 1A and Approach 6.

Reads results/report/oof_predictions.csv (report_tables.py) and writes
results/report/fig_pred_vs_true.png.

Usage: .part2-venv/bin/python experiments/figures.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path(__file__).resolve().parent / "results" / "report"
SERIES, TEXT, TEXT2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"
PANELS = [("1A: AST edit distance", "(a) Approach 1A: AST edit distance"),
          ("6: Random forest (open)", "(b) Approach 6: random forest")]


def main():
    d = pd.read_csv(OUT / "oof_predictions.csv")
    plt.rcParams.update({"font.family": "Arial", "font.size": 9, "text.color": TEXT,
                         "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.0), sharey=True)
    for ax, (col, title) in zip(axes, PANELS):
        y, p = d["grade"].to_numpy(), d[col].to_numpy()
        ax.plot([0, 100], [0, 100], color=TEXT2, lw=1, ls="--", zorder=1)
        ax.scatter(y, p, s=22, color=SERIES, alpha=0.75, edgecolors="white", linewidths=0.8, zorder=2)
        rmse = np.sqrt(np.mean((p - y) ** 2))
        ax.text(3, 96, f"pooled RMSE {rmse:.1f}   r = {np.corrcoef(y, p)[0, 1]:.2f}", va="top", fontsize=8.5)
        ax.text(100, 2, "dashed: prediction = grade", color=TEXT2, fontsize=7.5, ha="right")
        ax.set_title(title, fontsize=9.5, loc="left", color=TEXT)
        ax.set_xlim(-3, 103)
        ax.set_ylim(-3, 103)
        ax.set_xlabel("TA grade")
        ax.set_xticks(range(0, 101, 25))
        ax.set_yticks(range(0, 101, 25))
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
    axes[0].set_ylabel("Predicted grade (out of fold)")
    fig.tight_layout()
    fig.savefig(OUT / "fig_pred_vs_true.png", dpi=300)
    print("wrote", OUT / "fig_pred_vs_true.png")


if __name__ == "__main__":
    main()
