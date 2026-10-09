#!/usr/bin/env python3
"""Step 4. Pick the best unmasked hyperparameters per dataset x model (validation Recall@20) and report the
reproduction check against published numbers. Writes results/tuned_hparams.yaml and results/reproduction.csv.
"""
import argparse
import glob
import json
import os

import pandas as pd
import yaml

from mmx.common import load_cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    rows = []
    for p in glob.glob(os.path.join(cfg["results_dir"], "runs", "tune__*", "result.json")):
        r = json.load(open(p))
        j = r["job"]
        rows.append({"dataset": j["dataset"], "model": j["model"], "hparams": json.dumps(j["hparams"]),
                     "valid_recall@20": r["best_valid"]["recall@20"], "test_recall@20": r["best_test"]["recall@20"],
                     "test_ndcg@20": r["best_test"]["ndcg@20"], "minutes": r["train_seconds"] / 60,
                     "epochs": r["epochs_run"]})
    if not rows:
        raise SystemExit("no finished tune runs found")
    df = pd.DataFrame(rows)
    best = df.loc[df.groupby(["dataset", "model"])["valid_recall@20"].idxmax()]
    tuned = {}
    for _, r in best.iterrows():
        tuned.setdefault(r.dataset, {})[r.model] = json.loads(r.hparams)
    with open(os.path.join(cfg["results_dir"], "tuned_hparams.yaml"), "w") as f:
        yaml.safe_dump(tuned, f)

    rep = []
    for _, r in best.iterrows():
        tgt = cfg["published_targets"].get(r.dataset, {}).get(r.model, {})
        row = {"dataset": r.dataset, "model": r.model, "hparams": r.hparams,
               "Recall@20": round(r["test_recall@20"], 4), "NDCG@20": round(r["test_ndcg@20"], 4),
               "minutes_per_run": round(r.minutes, 1), "epochs": r.epochs}
        if tgt:
            row["published_Recall@20"] = tgt["Recall@20"]
            row["rel_diff_%"] = round(100 * (r["test_recall@20"] / tgt["Recall@20"] - 1), 1)
            row["within_3%"] = abs(row["rel_diff_%"]) <= 3
        rep.append(row)
    rep = pd.DataFrame(rep)
    rep.to_csv(os.path.join(cfg["results_dir"], "reproduction.csv"), index=False)
    pd.set_option("display.width", 200)
    print(rep.to_string(index=False))
    print(f"\nall tune runs: {len(df)}; mean minutes per run by model:")
    print(df.groupby(["dataset", "model"]).minutes.mean().round(1).to_string())
    print("\nwrote results/tuned_hparams.yaml and results/reproduction.csv")


if __name__ == "__main__":
    main()
