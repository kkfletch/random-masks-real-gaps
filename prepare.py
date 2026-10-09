#!/usr/bin/env python3
"""Step 1. Build the item table, fit the missingness mechanism, build the imputation graph and write all masks.

Needs MMRec's dataset folder (<mmrec_root>/data/<dataset>/ with the .inter file and features). No GPU, no torch.

  python prepare.py --dataset baby
  python prepare.py --dataset sports

Outputs in work/<dataset>/: items_meta.csv, prepare_report.json, graph.npz, masks/*.npy, mask_diagnostics.csv
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

from mmx.common import load_cfg, load_inter, items_meta_path, mask_path, work
from mmx.items import build_items
from mmx.impute import build_item_graph, neighbor_missing_share
from mmx.masks import fit_mechanism, random_mask, realistic_mask, rng_for, mask_diagnostics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    ds = args.dataset

    items, report = build_items(cfg, ds)
    items.to_csv(items_meta_path(cfg, ds), index=False)
    print(json.dumps(report, indent=2))
    if report["share_items_count_agrees"] < 0.99 or report["items_missing_from_census"] > 0:
        raise SystemExit("STOP: MMRec items and the census disagree. Check that the MMRec data is the 2014 Amazon "
                         "5-core version and that i_id_mapping.csv matches (details in work/<dataset>/prepare_report.json).")

    inter = load_inter(cfg, ds)
    n = len(items)
    A, A_norm = build_item_graph(inter[inter.x_label == 0], n, cfg["imputer_params"]["top_k"])
    sp.save_npz(work(cfg, ds, "graph_A.npz"), A)
    sp.save_npz(work(cfg, ds, "graph_Anorm.npz"), A_norm)

    mcfg = cfg["mask_mechanism"]
    eta, mech = fit_mechanism(items, mcfg["target"], mcfg["covariates"], mcfg["top_categories"])
    np.save(work(cfg, ds, "propensity_eta.npy"), eta)
    report["mechanism"] = mech
    print(f"\nmechanism fit: AUC {mech['cv_auc_mean']:.3f} +/- {mech['cv_auc_std']:.3f}, "
          f"natural rate {mech['natural_rate']:.3f}")

    diags = []

    def save(mask, modality, mtype, rate, seed):
        np.save(mask_path(cfg, ds, modality, mtype, rate, seed), mask)
        d = mask_diagnostics(mask, items, A, neighbor_missing_share)
        d.update(modality=modality, mask_type=mtype, rate=rate, seed=seed)
        diags.append(d)

    mech_types = {"text": cfg["modalities"]["text"], "image": list(cfg["modalities"]["image"])}
    if cfg.get("image_realistic_whatif") and "realistic" not in mech_types["image"]:
        mech_types["image"].append("realistic")
    for modality, types in mech_types.items():
        for rate in cfg["rates"]:
            k = int(round(rate * n))
            for seed in cfg["mask_seeds"]:
                for mtype in types:
                    rng = rng_for(ds, modality, mtype, rate, seed)
                    if mtype == "random":
                        m = random_mask(n, k, rng)
                    elif mtype == "realistic":
                        m, _ = realistic_mask(eta, k, rng)
                    else:
                        raise ValueError(mtype)
                    save(m, modality, mtype, rate, seed)

    if cfg.get("natural_anchor"):
        nat = items[mcfg["target"]].values.astype(bool)
        save(nat, "text", "natural", "nat", 0)
        for seed in cfg["mask_seeds"]:
            save(random_mask(n, int(nat.sum()), rng_for(ds, "text", "random_natrate", seed)),
                 "text", "random_natrate", "nat", seed)

    dg = pd.DataFrame(diags)
    dg.to_csv(work(cfg, ds, "mask_diagnostics.csv"), index=False)
    with open(work(cfg, ds, "prepare_report.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)

    summ = dg.groupby(["modality", "mask_type", "rate"])[
        ["item_rate", "interaction_weighted_rate", "rate_tail", "rate_mid", "rate_head", "neighbor_masked_share",
         "share_masked_naturally_missing"]].mean().round(3)
    pd.set_option("display.width", 200)
    print("\nMask diagnostics (mean over seeds):")
    print(summ.to_string())
    print(f"\nwrote {len(dg)} masks to {os.path.dirname(mask_path(cfg, ds, 'text', 'random', 0.2, 1))}")


if __name__ == "__main__":
    main()
