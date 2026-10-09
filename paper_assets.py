#!/usr/bin/env python3
"""Build the paper's Fig. 2, Table 1 and the statistics cited in the text from a results folder.

  python paper_assets.py --results results --out paper
writes paper/fig2_exposure.pdf, paper/table1.tex, paper/stats.json
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SERIES = [  # key, label, color (categorical slots 1-3), marker
    ("lgcn_raw", "LightGCN (text-blind), raw", "#2a78d6", "o"),
    ("lgm_raw", "LGMRec, raw", "#eb6834", "s"),
    ("lgm_cf", "LGMRec, vs. unmasked LGMRec", "#1baf7a", "^"),
]
CONDS = [("random", "0.2"), ("random", "0.4"), ("random", "0.6"),
         ("realistic", "0.2"), ("realistic", "0.4"), ("realistic", "0.6"), ("natural", "nat")]
DS_LABEL = {"baby": "Baby", "sports": "Sports"}


def degenerate(df):
    return (df.model == "FREEDOM") & (df.imputer == "zeros")  # zero vectors break FREEDOM's cosine kNN graph


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper")
    args = ap.parse_args()
    R, O = args.results, args.out
    os.makedirs(O, exist_ok=True)
    cells = pd.read_csv(os.path.join(R, "analysis", "cells.csv"))
    exm = pd.read_csv(os.path.join(R, "analysis", "exposure.csv"))
    exr = pd.read_csv(os.path.join(R, "exposure_reference.csv"))
    mc = pd.read_csv(os.path.join(R, "analysis", "maskcompare.csv"))
    um = pd.read_csv(os.path.join(R, "unmasked_metrics.csv"))
    pw = pd.read_csv(os.path.join(R, "analysis", "pairwise.csv"))
    rk = pd.read_csv(os.path.join(R, "analysis", "rankings.csv"))
    for d in (cells, exm, exr, mc):
        d["rate"] = d["rate"].astype(str)
    stats = {}

    # ---------------- Fig. 2: exposure of masked items -------------------------------------------------
    lg = exr[(exr.model == "LightGCN") & (exr.modality == "text")]
    lgm = exm[(exm.model == "LGMRec") & (exm.modality == "text")]
    vals = {}
    for ds in ["baby", "sports"]:
        for mt, rate in CONDS:
            a = lg[(lg.dataset == ds) & (lg.mask_type == mt) & (lg.rate == rate)]
            b = lgm[(lgm.dataset == ds) & (lgm.mask_type == mt) & (lgm.rate == rate)]
            vals[(ds, mt, rate)] = {"lgcn_raw": a["ER@20"].mean(), "lgcn_F": a["F@20"].mean(),
                                    "lgcn_F_min": a.groupby("train_seed")["F@20"].mean().min(),
                                    "lgcn_F_max": a.groupby("train_seed")["F@20"].mean().max(),
                                    "lgcn_pop": a["ER_pop@20"].mean(), "lgcn_cat": a.get("ER_cat@20", pd.Series([np.nan])).mean(),
                                    "lgm_raw": b["ER@20"].mean(), "lgm_cf": b["ER_rel_unmasked@20"].mean()}
    plt.rcParams.update({"font.size": 7.5, "font.family": "sans-serif", "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.85), sharey=True)
    xpos = [0, 1, 2, 3.6, 4.6, 5.6, 7.2]
    for ax, ds in zip(axes, ["baby", "sports"]):
        ax.axhline(1.0, color=INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
        for key, label, color, marker in SERIES:
            y = [vals[(ds, mt, r)][key] for mt, r in CONDS]
            for seg in [(0, 3), (3, 6)]:
                ax.plot(xpos[seg[0]:seg[1]], y[seg[0]:seg[1]], color=color, lw=1.4, zorder=3)
            ax.plot(xpos, y, ls="none", marker=marker, ms=4, color=color, label=label, zorder=4,
                    markeredgecolor="white", markeredgewidth=0.5)
        ax.set_xticks(xpos)
        ax.set_xticklabels(["20", "40", "60", "20", "40", "60", ""])
        for xc, txt in [(1, "Random"), (4.6, "Realistic")]:
            ax.text(xc, -0.2, txt, transform=ax.get_xaxis_transform(), ha="center", va="top", color=INK, fontsize=7)
        ax.text(7.2, -0.2, "Real", transform=ax.get_xaxis_transform(), ha="center", va="top", color=INK, fontsize=7)
        ax.set_title(DS_LABEL[ds], fontsize=8, color=INK, pad=3)
        ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.set_xlim(-0.5, 7.7)
    axes[0].set_ylabel("Exposure ratio ER@20\nof masked items")
    axes[0].set_ylim(0.8, 2.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.53, 1.0),
               handlelength=1.0, columnspacing=0.8, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0.0, 1, 0.9), w_pad=0.6)
    fig.savefig(os.path.join(O, "fig2_exposure.pdf"), metadata={"CreationDate": None})
    fig.savefig(os.path.join(O, "fig2_exposure.png"), dpi=300)
    stats["fig2"] = {f"{ds}|{mt}|{r}": {k: round(float(v), 3) for k, v in d.items()} for (ds, mt, r), d in vals.items()}

    # ---------------- Table 1: Recall@20 loss relative to unmasked ------------------------------------------
    cv = cells[(cells.modality == "text") & ~degenerate(cells)]
    loss = cv.groupby(["dataset", "model", "mask_type", "rate"])["rel_degradation_%"].mean()
    base = um.groupby(["dataset", "model"])["Recall@20"].agg(["mean", "std"])
    sig = mc[~degenerate(mc)]
    rows = []
    for ds in ["baby", "sports"]:
        for mo in ["FREEDOM", "LGMRec"]:
            cellsv = []
            for rate in ["0.2", "0.4", "0.6"]:
                rnd, rea = loss[(ds, mo, "random", rate)], loss[(ds, mo, "realistic", rate)]
                s = sig[(sig.dataset == ds) & (sig.model == mo) & (sig.rate == rate) &
                        (sig.comparison == "realistic - random")]
                star = "$^{*}$" if (s.ci_hi < 0).any() and not (s.ci_lo > 0).any() else ""
                cellsv += [f"{rnd:.1f}", f"{rea:.1f}{star}"]
            nat, nr = loss[(ds, mo, "natural", "nat")], loss[(ds, mo, "random_natrate", "nat")]
            cellsv += [f"{nr:.1f}", f"{nat:.1f}"]
            b = base.loc[(ds, mo)]
            rows.append(f"{DS_LABEL[ds]} & {mo} & {b['mean']:.4f} & " + " & ".join(cellsv) + r" \\")
        if ds == "baby":
            rows.append(r"\midrule")
    nat_rate = {ds: float(cells[(cells.dataset == ds) & (cells.mask_type == "natural")]["Pr@20_mean"].count())
                for ds in ["baby", "sports"]}
    table = r"""\begin{table}[t]
\caption{Recall@20 loss (\%) relative to the unmasked model when item text is masked, averaged over imputers and
5 masks per cell. Rnd = random mask, Rea = realistic mask at the same rate; Real = the items that truly lack a
description (9.4\% of Baby, 14.5\% of Sports) vs.\ random masks of the same size. $^{*}$: the realistic mask costs
more than the random one for at least one imputer (paired 95\% user-bootstrap CI below zero) and less for none.
Zero imputation is excluded for FREEDOM because it breaks the model's feature graph (Sect.~5.3).}
\label{tab:loss}
\centering
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{llc cc cc cc cc}
\toprule
& & Unmasked & \multicolumn{2}{c}{20\%} & \multicolumn{2}{c}{40\%} & \multicolumn{2}{c}{60\%} & \multicolumn{2}{c}{Real} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}
Data & Model & R@20 & Rnd & Rea & Rnd & Rea & Rnd & Rea & Rnd & Real \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    with open(os.path.join(O, "table1.tex"), "w") as f:
        f.write(table)

    # ---------------- statistics cited in the text ----------------------------------------------------------
    for comp in ["realistic - random", "natural - random_natrate"]:
        for ds in ["baby", "sports"]:
            s = sig[(sig.comparison == comp) & (sig.dataset == ds)]
            neg = int((s.recall20_diff < 0).sum())
            stats[f"signtest|{comp}|{ds}"] = {"negative": neg, "n": len(s),
                                              "p": float(binomtest(neg, len(s), 0.5).pvalue),
                                              "mean_diff_pct": float(s.diff_pct_of_unmasked.mean())}
    stats["unmasked"] = {f"{ds}|{mo}": {"mean": float(r["mean"]), "std": float(r["std"])} for (ds, mo), r in base.iterrows()}
    stats["flips"] = {"significant": int(pw.significant_flip.sum()), "pairs": len(pw)}
    stats["gap_change_significant"] = {"n": int(pw.gap_change_significant.sum()),
                                       "of": int(pw.gap_change.notna().sum())}
    stats["kendall_tau_eq_1"] = {"n": int((rk.kendall_tau == 1).sum()), "of": len(rk)}
    best = cells[cells.modality == "text"].loc[
        lambda d: d.groupby(["dataset", "model", "mask_type", "rate"])["Recall@20_mean"].idxmax()]
    stats["best_imputer_counts"] = best.groupby("imputer").size().to_dict()
    ci = cells[cells.modality == "image"].groupby(["dataset", "model", "rate"])["rel_degradation_%"].mean()
    stats["image_loss"] = {f"{a}|{b}|{c}": round(float(v), 2) for (a, b, c), v in ci.items()}
    fz = cells[(cells.model == "FREEDOM") & (cells.imputer == "zeros") & (cells.modality == "text")]
    stats["freedom_zeros_loss_range"] = [round(float(fz["rel_degradation_%"].min()), 1),
                                         round(float(fz["rel_degradation_%"].max()), 1)]
    cf = exm[exm.modality == "text"].groupby(["dataset", "model", "mask_type", "rate"])["ER_rel_unmasked@20"].mean()
    stats["counterfactual_ER"] = {f"{a}|{b}|{c}|{d}": round(float(v), 3) for (a, b, c, d), v in cf.items()}
    with open(os.path.join(O, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "fig2"}, indent=1)[:4000])
    print("wrote", O)


if __name__ == "__main__":
    main()
