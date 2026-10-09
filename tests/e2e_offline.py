#!/usr/bin/env python3
"""Offline end-to-end test of everything except MMRec training (no torch, no GPU, no real data).

Builds a fake MMRec folder with a synthetic dataset, runs prepare -> make_jobs -> (simulated) runs -> select_hparams
-> evaluate -> analyze, and checks the key invariants. Training is simulated by scoring items with the (imputed)
features, so imputer and mask choices really change the recommendation lists.

  python tests/e2e_offline.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def sh(*args):
    r = subprocess.run([sys.executable, *args], cwd=REPO, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"FAILED: {args}")
    return r.stdout


def make_fake(root, n_users=600, n_items=400, seed=0):
    rng = np.random.default_rng(seed)
    ds_dir = os.path.join(root, "MMRec", "data", "toy")
    cfg_dir = os.path.join(root, "MMRec", "src", "configs", "dataset")
    os.makedirs(ds_dir), os.makedirs(cfg_dir)
    pop = rng.zipf(1.5, n_items).clip(1, 200).astype(float)
    rows = []
    for u in range(n_users):
        k = rng.integers(5, 15)
        items = rng.choice(n_items, size=k, replace=False, p=pop / pop.sum())
        labels = [0] * (k - 2) + [1, 2]
        rows += [(u, int(i), l) for i, l in zip(items, labels)]
    inter = pd.DataFrame(rows, columns=["userID", "itemID", "x_label"])
    inter.to_csv(os.path.join(ds_dir, "toy.inter"), sep="\t", index=False)
    np.save(os.path.join(ds_dir, "image_feat.npy"), rng.normal(size=(n_items, 32)).astype(np.float32))
    np.save(os.path.join(ds_dir, "text_feat.npy"), rng.normal(size=(n_items, 16)).astype(np.float32))
    open(os.path.join(ds_dir, "mm_adj_freedomdsp_10_1.pt"), "w").write("stale cache")  # must never be used
    with open(os.path.join(cfg_dir, "toy.yaml"), "w") as f:
        yaml.safe_dump({"USER_ID_FIELD": "userID", "ITEM_ID_FIELD": "itemID", "inter_file_name": "toy.inter",
                        "vision_feature_file": "image_feat.npy", "text_feature_file": "text_feat.npy"}, f)
    asins = [f"A{i:05d}" for i in range(n_items)]
    pd.DataFrame({"asin": asins, "itemID": range(n_items)}).to_csv(os.path.join(ds_dir, "i_id_mapping.csv"),
                                                                    sep="\t", index=False)
    cnt = inter.groupby("itemID").size().reindex(range(n_items), fill_value=0).values
    lp = np.log1p(cnt)
    desc_missing = rng.random(n_items) < 1 / (1 + np.exp(-(-3 + 0.9 * lp)))  # head-heavy, like Baby 2014
    census = pd.DataFrame({"item": asins, "n_inter": cnt * 3, "n_inter_core": cnt, "age_days": rng.uniform(100, 3000, n_items),
                           "price": np.where(rng.random(n_items) < .1, np.nan, rng.uniform(5, 50, n_items)),
                           "category": rng.choice(["A", "B", "C"], n_items), "avg_rating": rng.uniform(3, 5, n_items),
                           "desc_missing": desc_missing, "text_missing": desc_missing,
                           "image_missing": False, "desc_len": 100, "in_core": True})
    census_p = os.path.join(root, "toy_census.csv.gz")
    census.to_csv(census_p, index=False)
    cfg = yaml.safe_load(open(os.path.join(REPO, "config.yaml")))
    cfg.update(mmrec_root=os.path.join(root, "MMRec"), work_dir=os.path.join(root, "work"),
               results_dir=os.path.join(root, "results"),
               datasets={"toy": {"census": census_p, "mapping_fallback": census_p}},
               mask_seeds=[1, 2], rates=[0.2, 0.4], ref_seeds=[1000])
    cfg["hparam_grids"] = {"FREEDOM": {"reg_weight": [0.0, 1e-4]}, "LGMRec": {"toy": {"alpha": [0.3]}},
                           "LightGCN": {"n_layers": [2]}}
    cfg_p = os.path.join(root, "config.yaml")
    yaml.safe_dump(cfg, open(cfg_p, "w"))
    return cfg_p, inter, pop


def fake_train(cfg, job, inter, pop, rng):
    """Stand-in for MMRec: score = popularity + similarity of (imputed) item features to the user's train items."""
    import run_one
    overrides, info, root = run_one.prepare_features(cfg, job, job["job_id"])
    from mmx.common import load_features
    img, txt, vfile, tfile = load_features(cfg, job["dataset"])
    d = os.path.join(overrides["data_path"], job["dataset"])
    assert not any(f.endswith(".pt") for f in os.listdir(d)), "cached feature graph leaked into a run folder"
    if job["modality"] not in ("none", "", None):
        arr = np.load(os.path.join(d, tfile if job["modality"] == "text" else vfile))
        orig = txt if job["modality"] == "text" else img
        assert not np.array_equal(arr, orig), "masked features were not written to the run folder"
        if job["modality"] == "text":
            txt = arr
        else:
            img = arr
    shutil.rmtree(root)
    F = np.hstack([img, txt]) if job["model"] != "LightGCN" else np.zeros((len(pop), 1))
    train = inter[inter.x_label == 0]
    users = np.sort(inter[inter.x_label == 2].userID.unique())
    item_pop = np.log1p(train.groupby("itemID").size().reindex(range(len(pop)), fill_value=0).values)
    topk = []
    for u in users:
        seen = train[train.userID == u].itemID.values
        prof = F[seen].mean(0)
        s = item_pop + 0.3 * (F @ prof) + rng.normal(0, 0.1, len(pop))
        s[seen] = -1e9
        topk.append(np.argsort(-s)[:50])
    return users, np.array(topk)


def main():
    root = tempfile.mkdtemp(prefix="mmx_e2e_")
    cfg_p, inter, pop = make_fake(root)
    from mmx.common import load_cfg, run_dir
    cfg = load_cfg(cfg_p)
    out = sh("prepare.py", "--dataset", "toy", "--config", cfg_p)
    assert "Mask diagnostics" in out
    diag = pd.read_csv(os.path.join(cfg["work_dir"], "toy", "mask_diagnostics.csv"))
    n = inter.itemID.max() + 1
    for _, r in diag[diag.mask_type.isin(["random", "realistic"])].iterrows():
        assert r.n_masked == round(float(r.rate) * n), "rate matching failed"
    real = diag[(diag.mask_type == "realistic") & (diag.modality == "text")]
    rand = diag[(diag.mask_type == "random") & (diag.modality == "text")]
    assert real.rate_head.mean() > rand.rate_head.mean(), "realistic mask should follow the planted head-heavy mechanism"
    print("prepare OK: exact rate matching; realistic masks are head-heavy as planted "
          f"(head rate {real.rate_head.mean():.2f} vs random {rand.rate_head.mean():.2f})")

    rng = np.random.default_rng(1)
    for stage in ["tune", "ref", "main"]:
        if stage == "ref":
            print(sh("select_hparams.py", "--config", cfg_p).splitlines()[0])
        sh("make_jobs.py", "--stage", stage, "--config", cfg_p)
        jobs = pd.read_csv(os.path.join(cfg["results_dir"], "jobs", f"{stage}.csv"))
        for _, r in jobs.iterrows():
            job = json.load(open(r.json))
            users, topk = fake_train(cfg, job, inter, pop, rng)
            d = run_dir(cfg, job["job_id"])
            os.makedirs(d, exist_ok=True)
            np.savez_compressed(os.path.join(d, "topk.npz"), users=users, topk=topk)
            fake_valid = {"recall@20": float(rng.uniform(.05, .1))}
            json.dump({"job": job, "best_valid": fake_valid, "best_test": {"recall@20": 0.0, "ndcg@20": 0.0},
                       "train_seconds": 60, "epochs_run": 10, "best_epoch": 5, "status": "done"},
                      open(os.path.join(d, "result.json"), "w"))
        print(f"stage {stage}: simulated {len(jobs)} runs")
        # imputed features must leave observed rows untouched: checked inside impute(); tmp dirs cleaned
        tmp = os.path.join(cfg["mmrec_root"], "data", "_mmx_tmp")
    assert not os.path.exists(tmp) or not os.listdir(tmp), "per-run folders were not cleaned up"
    sh("evaluate.py", "--config", cfg_p)
    m = pd.read_csv(os.path.join(cfg["results_dir"], "metrics.csv"))
    assert len(m) == len(pd.read_csv(os.path.join(cfg["results_dir"], "jobs", "main.csv")))
    assert m["Recall@20"].between(0, 1).all() and m["ER@20"].gt(0).all()
    out = sh("analyze.py", "--B", "200", "--config", cfg_p)
    for f in ["cells.csv", "rankings.csv", "pairwise.csv", "exposure.csv", "natural.csv", "summary.md"]:
        assert os.path.exists(os.path.join(cfg["results_dir"], "analysis", f)), f
    print("evaluate + analyze OK:", len(m), "masked runs evaluated")
    print(out[:2500])
    shutil.rmtree(root)
    print("\nALL OFFLINE CHECKS PASSED")


if __name__ == "__main__":
    main()
