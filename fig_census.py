#!/usr/bin/env python3
"""Fig. 1: text-missing rate by in-benchmark popularity decile, three catalogs (from precomputed census outputs).

  python fig_census.py            -> results/figures/fig1_census.pdf and .png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from mmx.common import REPO  # noqa: E402

SERIES = [  # (census folder, label, color slot, marker, end-label vertical offset in points)
    ("census_Baby_2014", "Baby 2014", "#2a78d6", "o", 4),
    ("census_Sports_2014", "Sports 2014", "#eb6834", "s", -4),
    ("census_Baby_2023", "Baby 2023", "#1baf7a", "^", 0),
]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def main():
    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(3.4, 2.1))  # one LNCS column
    for folder, label, color, marker, dy in SERIES:
        d = pd.read_csv(os.path.join(REPO, "precomputed", folder, "deciles_after_5core.csv"))
        x, y = d["pop_decile"].astype(int), d["text_missing_pct"]
        ax.plot(x, y, color=color, lw=1.6, marker=marker, ms=4, label=label, zorder=3)
        ax.annotate(label, (x.iloc[-1], y.iloc[-1]), xytext=(5, dy), textcoords="offset points",
                    va="center", fontsize=7, color=INK)
    ax.set_xlabel("Popularity decile in the benchmark (1 = least popular)")
    ax.set_ylabel("Items missing text (%)")
    ax.set_xticks(range(1, 11))
    ax.set_xlim(0.6, 12.4)
    ax.set_ylim(0, 19)
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3,
              handlelength=1.6, columnspacing=1.0)
    fig.tight_layout()
    out = os.path.join(REPO, "results", "figures")
    os.makedirs(out, exist_ok=True)
    for ext in ["pdf", "png"]:
        fig.savefig(os.path.join(out, f"fig1_census.{ext}"), dpi=300, metadata={"CreationDate": None} if ext == "pdf" else None)
    print("wrote", os.path.join(out, "fig1_census.pdf"))


if __name__ == "__main__":
    main()
