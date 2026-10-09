#!/usr/bin/env python3
"""Step 7. Turn results/metrics.csv into the paper's tables and tests. Writes results/analysis/.

  cells.csv        mean and sd over the 5 masks for every dataset x model x modality x mask type x rate x imputer,
                   with relative degradation vs. the unmasked model
  rankings.csv     imputer ranking under random vs. realistic masks, with Kendall's tau (RQ2)
  pairwise.csv     every imputer pair: Recall@20 gap under random and realistic masks, user-bootstrap 95% CIs,
                   the change in gap, and whether the ordering flips significantly (RQ2 + mechanism)
  exposure.csv     ER, F, stratified ER and ER relative to LightGCN / the unmasked model (RQ3)
  natural.csv      real missing-description mask vs. random masks at the same rate
  maskcompare.csv  Recall@20 difference realistic - random (same rate) and natural - random, with bootstrap CIs
  noise.csv        training-seed noise of unmasked runs (the noise floor for every comparison)
  summary.md       the headline numbers in plain text
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from mmx.common import load_cfg

KEYS = ["dataset", "model", "modality", "mask_type", "rate", "imputer"]


def per_user_mean(R, job_ids):
    """Average per-user Recall@20 over several runs (the 5 masks); users aligned by id."""
    acc = None
    for j in job_ids:
        z = np.load(os.path.join(R, "peruser", f"{j}.npz"))
        s = pd.Series(z["recall20"], index=z["users"])
        acc = s if acc is None else acc.add(s, fill_value=0)
    return acc / len(job_ids)


def boot_ci(x, B=1000, seed=0):
    x = np.asarray(x)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    means = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return float(x.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--B", type=int, default=1000, help="bootstrap resamples")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    R = cfg["results_dir"]
    A = os.path.join(R, "analysis")
    os.makedirs(A, exist_ok=True)
    m = pd.read_csv(os.path.join(R, "metrics.csv"))
    m["rate"] = m["rate"].astype(str)
    um = pd.read_csv(os.path.join(R, "unmasked_metrics.csv"))
    ex = pd.read_csv(os.path.join(R, "exposure_reference.csv"))
    ex["rate"] = ex["rate"].astype(str)
    lines = ["# Results summary", ""]

    # noise floor from unmasked runs over training seeds
    noise = um.groupby(["dataset", "model"])["Recall@20"].agg(["mean", "std", "count"]).reset_index()
    noise.to_csv(os.path.join(A, "noise.csv"), index=False)
    base = um[um.train_seed == cfg["train_seed"]].set_index(["dataset", "model"])["Recall@20"]

    # cells
    metric_cols = [c for c in m.columns if "@" in c and not c.startswith("mmrec") and not c.startswith("n_users")]
    cells = m.groupby(KEYS)[metric_cols].agg(["mean", "std"])
    cells.columns = [f"{a}_{b}" for a, b in cells.columns]
    cells = cells.reset_index()
    cells["n_masks"] = m.groupby(KEYS).size().values
    cells["rel_degradation_%"] = [100 * (1 - r["Recall@20_mean"] / base.get((r.dataset, r.model), np.nan))
                                  for _, r in cells.iterrows()]
    cells.to_csv(os.path.join(A, "cells.csv"), index=False)

    # rankings and Kendall tau (random vs realistic), per dataset x model x modality x rate
    rk = []
    for (ds, mo, mod, rate), g in cells[cells.mask_type.isin(["random", "realistic"])].groupby(
            ["dataset", "model", "modality", "rate"]):
        piv = g.pivot(index="imputer", columns="mask_type", values="Recall@20_mean")
        if piv.shape[1] < 2 or piv.isna().any().any():
            continue
        tau = kendalltau(piv["random"], piv["realistic"])[0]
        rk.append({"dataset": ds, "model": mo, "modality": mod, "rate": rate, "kendall_tau": tau,
                   "rank_random": " > ".join(piv["random"].sort_values(ascending=False).index),
                   "rank_realistic": " > ".join(piv["realistic"].sort_values(ascending=False).index)})
    rk = pd.DataFrame(rk)
    rk.to_csv(os.path.join(A, "rankings.csv"), index=False)

    # pairwise gaps with user-bootstrap CIs, and flips
    pw = []
    for (ds, mo, mod, rate), g in m[m.mask_type.isin(["random", "realistic"])].groupby(
            ["dataset", "model", "modality", "rate"]):
        imps = sorted(g.imputer.unique())
        pu = {}
        for (mt, imp), gg in g.groupby(["mask_type", "imputer"]):
            pu[(mt, imp)] = per_user_mean(R, gg.job_id.tolist())
        for a, b in itertools.combinations(imps, 2):
            row = {"dataset": ds, "model": mo, "modality": mod, "rate": rate, "pair": f"{a} - {b}"}
            diffs = {}
            for mt in ["random", "realistic"]:
                if (mt, a) in pu and (mt, b) in pu:
                    d = (pu[(mt, a)] - pu[(mt, b)]).dropna()
                    diffs[mt] = d
                    mean, lo, hi = boot_ci(d.values, args.B)
                    row.update({f"gap_{mt}": mean, f"gap_{mt}_lo": lo, f"gap_{mt}_hi": hi})
            if len(diffs) == 2:
                dd = (diffs["realistic"] - diffs["random"]).dropna()
                mean, lo, hi = boot_ci(dd.values, args.B)
                row.update(gap_change=mean, gap_change_lo=lo, gap_change_hi=hi)
                sig_r = np.sign(row["gap_random_lo"]) == np.sign(row["gap_random_hi"])
                sig_m = np.sign(row["gap_realistic_lo"]) == np.sign(row["gap_realistic_hi"])
                row["significant_flip"] = bool(sig_r and sig_m and np.sign(row["gap_random"]) != np.sign(
                    row["gap_realistic"]))
                row["gap_change_significant"] = bool(np.sign(lo) == np.sign(hi))
            pw.append(row)
    pw = pd.DataFrame(pw)
    for c in ["significant_flip", "gap_change_significant"]:
        if c in pw:
            pw[c] = pw[c].fillna(False).astype(bool)
    pw.to_csv(os.path.join(A, "pairwise.csv"), index=False)

    # exposure (RQ3)
    ecols = [c for c in m.columns if c.startswith(("ER", "F@", "Pr@"))]
    exm = m.groupby(KEYS)[ecols].mean().reset_index()
    ref = ex[ex.stage.isin(["tune"])].groupby(["dataset", "model", "modality", "mask_type", "rate"])[
        [c for c in ex.columns if c.startswith(("ER", "F@"))]].mean().reset_index()
    lgcn = ref[ref.model == cfg["reference_model"]].drop(columns="model").add_prefix("lightgcn_")
    lgcn = lgcn.rename(columns={f"lightgcn_{k}": k for k in ["dataset", "modality", "mask_type", "rate"]})
    unm = ref[ref.model != cfg["reference_model"]].add_prefix("unmasked_")
    unm = unm.rename(columns={f"unmasked_{k}": k for k in ["dataset", "model", "modality", "mask_type", "rate"]})
    exm = exm.merge(lgcn, on=["dataset", "modality", "mask_type", "rate"], how="left")
    exm = exm.merge(unm, on=["dataset", "model", "modality", "mask_type", "rate"], how="left")
    for K in cfg["eval_k"]:
        exm[f"ER_rel_lightgcn@{K}"] = exm[f"ER@{K}"] / exm[f"lightgcn_ER@{K}"]
        exm[f"ER_rel_unmasked@{K}"] = exm[f"ER@{K}"] / exm[f"unmasked_ER@{K}"]
    exm.to_csv(os.path.join(A, "exposure.csv"), index=False)

    # natural anchor
    nat = cells[cells.mask_type.isin(["natural", "random_natrate"])]
    if len(nat):
        nat.pivot_table(index=["dataset", "model", "imputer"], columns="mask_type",
                        values=["Recall@20_mean", "MaskedRecall@20_mean", "ER@20_mean"]).to_csv(
            os.path.join(A, "natural.csv"))

    # mask regime comparison: realistic vs random at the same rate, natural vs random at the natural rate
    mc = []
    pairs = [("realistic", "random", r) for r in m[m.mask_type == "realistic"].rate.unique()]
    if (m.mask_type == "natural").any():
        pairs.append(("natural", "random_natrate", "nat"))
    for (ds, mo, mod, imp), g in m.groupby(["dataset", "model", "modality", "imputer"]):
        for a, b, rate in pairs:
            ga, gb = g[(g.mask_type == a) & (g.rate == rate)], g[(g.mask_type == b) & (g.rate == rate)]
            if not len(ga) or not len(gb):
                continue
            d = (per_user_mean(R, ga.job_id.tolist()) - per_user_mean(R, gb.job_id.tolist())).dropna()
            mean, lo, hi = boot_ci(d.values, args.B)
            ref = base.get((ds, mo), np.nan)
            mc.append({"dataset": ds, "model": mo, "modality": mod, "imputer": imp, "comparison": f"{a} - {b}",
                       "rate": rate, "recall20_diff": mean, "ci_lo": lo, "ci_hi": hi,
                       "diff_pct_of_unmasked": 100 * mean / ref, "significant": bool(np.sign(lo) == np.sign(hi))})
    mc = pd.DataFrame(mc)
    mc.to_csv(os.path.join(A, "maskcompare.csv"), index=False)

    # sanity check: a multimodal model that does not react to heavy masking points to a pipeline problem
    warn = []
    for (ds, mo), g in cells[cells.mask_type == "random"].groupby(["dataset", "model"]):
        top = g[g.rate.astype(float) == g.rate.astype(float).max()]
        worst = top["rel_degradation_%"].max()
        if worst < 1.0:
            warn.append(f"WARNING: {ds}/{mo} loses at most {worst:.2f}% Recall@20 with {float(top.rate.iloc[0]):.0%} "
                        "of a modality masked; check that masked features reach the model")

    # summary
    lines += warn + ([""] if warn else [])
    lines.append("## Noise floor (unmasked Recall@20 over training seeds)")
    lines.append(noise.round(4).to_string(index=False))
    if len(rk):
        lines += ["", "## Imputer rankings, random vs. realistic (Recall@20)", rk.round(3).to_string(index=False)]
    if len(pw) and "significant_flip" in pw:
        f = pw[pw.significant_flip]
        lines += ["", f"## Significant ordering flips: {len(f)} of {len(pw)} imputer pairs",
                  f[["dataset", "model", "modality", "rate", "pair", "gap_random", "gap_realistic"]].round(4)
                  .to_string(index=False) if len(f) else "(none)"]
        gm = pw[pw.pair.str.contains("multihop") & pw.gap_change.notna()]
        lines += ["", "## Graph-imputer advantage: gap under random vs. realistic masks (mechanism test)",
                  gm[["dataset", "model", "modality", "rate", "pair", "gap_random", "gap_realistic",
                      "gap_change", "gap_change_significant"]].round(4).to_string(index=False)]
    if len(mc):
        lines += ["", "## Realistic vs. random masks at the same rate (Recall@20 difference, user-bootstrap 95% CI)",
                  mc[["dataset", "model", "modality", "imputer", "comparison", "rate", "recall20_diff", "ci_lo", "ci_hi",
                      "diff_pct_of_unmasked", "significant"]].round(4).to_string(index=False)]
    ecols_s = ["ER@20", "ER_pop@20", "lightgcn_ER@20", "ER_rel_unmasked@20"]
    lines += ["", "## Exposure of masked items in the multimodal models (ER_rel_unmasked = vs. same items unmasked)",
              exm.groupby(["dataset", "model", "modality", "mask_type", "rate"])[ecols_s].mean().round(3).to_string()]
    lt = ex[(ex.model == cfg["reference_model"]) & ex.mask_type.isin(["random", "realistic", "natural"])]
    if len(lt):
        lines += ["", "## LightGCN (never sees modalities): exposure of masked items, by mask type (RQ3)",
                  lt.groupby(["dataset", "modality", "mask_type", "rate"])[["ER@20", "F@20", "ER_pop@20"]]
                  .mean().round(3).to_string()]
    with open(os.path.join(A, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote tables to {A}")


if __name__ == "__main__":
    main()
