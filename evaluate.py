#!/usr/bin/env python3
"""Step 6. Compute all metrics from the saved top-K lists of every finished run.

Writes to results/:
  metrics.csv              one row per masked run (main stage): ranking, masked-item, head/tail and exposure metrics
  unmasked_metrics.csv     tuned tune-stage runs and ref runs (no mask)
  exposure_reference.csv   exposure of every mask's items in each UNMASKED model's lists (incl. LightGCN)
  peruser/<job_id>.npz     per-user Recall@20 (for bootstrap tests in analyze.py)
Re-running only processes runs that are new since the last call (use --force to redo all).
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import yaml

from mmx.common import load_cfg, load_inter, items_meta_path, mask_path
from mmx.metrics import exposure_metrics, popularity_bins, ranking_metrics, test_positives


class DatasetCache:
    def __init__(self, cfg, ds):
        self.inter = load_inter(cfg, ds)
        self.items = pd.read_csv(items_meta_path(cfg, ds))
        self.pos = test_positives(self.inter)
        tc = self.items["train_count"].values
        self.head = tc >= np.quantile(tc, 0.8)  # top 20% of items by train interactions
        self.pop_bin = popularity_bins(tc, 5)
        self.category = self.items["category"].fillna("unknown").values
        self._masks = {}
        self.cfg, self.ds = cfg, ds

    def mask(self, modality, mtype, rate, seed):
        key = (modality, mtype, rate, seed)
        if key not in self._masks:
            r = "nat" if rate == "nat" else float(rate)
            self._masks[key] = np.load(mask_path(self.cfg, self.ds, modality, mtype, r, int(seed)))
        return self._masks[key]

    def all_mask_keys(self):
        d = pd.read_csv(os.path.join(self.cfg["work_dir"], self.ds, "mask_diagnostics.csv"))
        return [(r.modality, r.mask_type, r.rate, int(r.seed)) for _, r in d.iterrows()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    R = cfg["results_dir"]
    os.makedirs(os.path.join(R, "peruser"), exist_ok=True)
    tuned_p = os.path.join(R, "tuned_hparams.yaml")
    tuned = yaml.safe_load(open(tuned_p)) if os.path.exists(tuned_p) else {}
    Ks = cfg["eval_k"]

    outs = {"metrics": os.path.join(R, "metrics.csv"), "unmasked": os.path.join(R, "unmasked_metrics.csv"),
            "exposure": os.path.join(R, "exposure_reference.csv")}
    old = {k: (pd.read_csv(p) if os.path.exists(p) and not args.force else pd.DataFrame()) for k, p in outs.items()}
    done = set(old["metrics"].get("job_id", [])) | set(old["unmasked"].get("job_id", []))
    new = {k: [] for k in outs}
    caches = {}

    runs = sorted(glob.glob(os.path.join(R, "runs", "*", "result.json")))
    for p in runs:
        res = json.load(open(p))
        job = res["job"]
        jid = job["job_id"]
        if jid in done or jid.endswith("_smoke"):
            continue
        if job["stage"] == "tune" and tuned.get(job["dataset"], {}).get(job["model"]) != job["hparams"]:
            continue  # only the selected configuration counts as the unmasked reference
        ds = job["dataset"]
        c = caches.setdefault(ds, DatasetCache(cfg, ds))
        z = np.load(os.path.join(os.path.dirname(p), "topk.npz"))
        users, topk = z["users"], z["topk"]
        masked = None
        if job["modality"] not in ("none", "", None) and isinstance(job["modality"], str):
            masked = c.mask(job["modality"], job["mask_type"], job["rate"], job["mask_seed"])
        row = {k: job[k] for k in ["job_id", "stage", "dataset", "model", "modality", "mask_type", "rate",
                                   "mask_seed", "imputer", "train_seed"]}
        row.update(minutes=res["train_seconds"] / 60, epochs=res["epochs_run"], best_epoch=res["best_epoch"])
        for K in Ks:
            m, rec_u = ranking_metrics(users, topk, c.pos, K, masked=masked, head=c.head)
            row.update(m)
            if K == 20:
                np.savez_compressed(os.path.join(R, "peruser", f"{jid}.npz"), users=users, recall20=rec_u)
            if masked is not None:
                row.update(exposure_metrics(topk, K, masked, c.pop_bin, c.category))
        row["mmrec_recall@20"] = res["best_test"].get("recall@20")  # sanity check against our recomputation
        if masked is not None:
            new["metrics"].append(row)
        else:
            new["unmasked"].append(row)
            for key in c.all_mask_keys():  # how would this unmasked model expose each mask's items?
                e = {"dataset": ds, "model": job["model"], "train_seed": job["train_seed"], "stage": job["stage"],
                     "modality": key[0], "mask_type": key[1], "rate": key[2], "mask_seed": key[3]}
                for K in Ks:
                    e.update(exposure_metrics(topk, K, c.mask(*key), c.pop_bin, c.category))
                new["exposure"].append(e)
        print("evaluated", jid)

    for k, p in outs.items():
        df = pd.concat([old[k], pd.DataFrame(new[k])], ignore_index=True)
        if len(df):
            df.to_csv(p, index=False)
    n = {k: len(v) for k, v in new.items()}
    print(f"new rows: {n}")
    m = pd.concat([old["metrics"], pd.DataFrame(new["metrics"])], ignore_index=True)
    if len(m) and "mmrec_recall@20" in m:
        diff = (m["Recall@20"] - m["mmrec_recall@20"]).abs().max()
        print(f"max |our Recall@20 - MMRec's| over masked runs: {diff:.5f} (should be ~0)")


if __name__ == "__main__":
    main()
