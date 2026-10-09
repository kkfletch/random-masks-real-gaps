#!/usr/bin/env python3
"""Step 2/4/5. Write the job list for one stage to results/jobs/<stage>.csv (+ one json per job).

  python make_jobs.py --stage tune     # unmasked hyperparameter search (also the reproduction check)
  python make_jobs.py --stage ref      # extra unmasked seeds (needs results/tuned_hparams.yaml)
  python make_jobs.py --stage main     # the masked grid      (needs results/tuned_hparams.yaml)
"""
import argparse
import itertools
import json
import os

import pandas as pd
import yaml

from mmx.common import job_id, load_cfg


def grid_for(cfg, model, dataset):
    g = cfg["hparam_grids"].get(model, {})
    if dataset in g:
        g = g[dataset]
    names = list(g)
    return [dict(zip(names, vals)) for vals in itertools.product(*[g[n] for n in names])] or [{}]


def load_tuned(cfg):
    p = os.path.join(cfg["results_dir"], "tuned_hparams.yaml")
    if not os.path.exists(p):
        raise SystemExit("results/tuned_hparams.yaml not found: run the tune stage and select_hparams.py first")
    with open(p) as f:
        return yaml.safe_load(f)


def base(stage, ds, model, seed, hp, prio):
    return {"stage": stage, "dataset": ds, "model": model, "modality": "none", "mask_type": "", "rate": "",
            "mask_seed": "", "imputer": "", "train_seed": seed, "hparams": hp, "priority": prio}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["tune", "ref", "main"], required=True)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--untuned", action="store_true",
                    help="use the first value of each hyperparameter grid (ONLY for smoke tests before tuning)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    datasets = args.datasets or list(cfg["datasets"])
    models = cfg["backbones"] + [cfg["reference_model"]]
    jobs = []

    if args.stage == "tune":
        for ds, m in itertools.product(datasets, models):
            for hp in grid_for(cfg, m, ds):
                jobs.append(base("tune", ds, m, cfg["train_seed"], hp, 0))
    else:
        if args.untuned:
            tuned = {ds: {m: grid_for(cfg, m, ds)[0] for m in models} for ds in datasets}
        else:
            tuned = load_tuned(cfg)
        if args.stage == "ref":
            for ds, m, s in itertools.product(datasets, models, cfg["ref_seeds"]):
                jobs.append(base("ref", ds, m, s, tuned[ds][m], 0))
        else:
            pr = cfg["priorities"]
            for ds, m in itertools.product(datasets, cfg["backbones"]):
                hp = tuned[ds][m]
                for modality, types in cfg["modalities"].items():
                    types = list(types)
                    if modality == "image" and cfg.get("image_realistic_whatif"):
                        types.append("realistic")
                    for mtype, rate, seed, imp in itertools.product(types, cfg["rates"], cfg["mask_seeds"],
                                                                    cfg["imputers"]):
                        if modality == "text":
                            prio = pr["text_rate_0.4"] if abs(rate - 0.4) < 1e-9 else pr["text_other_rates"]
                        else:
                            prio = pr["image"]
                        j = base("main", ds, m, cfg["train_seed"], hp, prio)
                        j.update(modality=modality, mask_type=mtype, rate=rate, mask_seed=seed, imputer=imp)
                        jobs.append(j)
                if cfg.get("natural_anchor"):
                    for imp in cfg["imputers"]:
                        j = base("main", ds, m, cfg["train_seed"], hp, pr["natural_anchor"])
                        j.update(modality="text", mask_type="natural", rate="nat", mask_seed=0, imputer=imp)
                        jobs.append(j)
                        for seed in cfg["mask_seeds"]:
                            j = base("main", ds, m, cfg["train_seed"], hp, pr["natural_anchor"])
                            j.update(modality="text", mask_type="random_natrate", rate="nat", mask_seed=seed,
                                     imputer=imp)
                            jobs.append(j)

    jdir = os.path.join(cfg["results_dir"], "jobs", "json")
    os.makedirs(jdir, exist_ok=True)
    rows = []
    for j in jobs:
        j["job_id"] = job_id(j)
        path = os.path.join(jdir, j["job_id"] + ".json")
        with open(path, "w") as f:
            json.dump(j, f, indent=2)
        rows.append({**{k: v for k, v in j.items() if k != "hparams"}, "hparams": json.dumps(j["hparams"]),
                     "json": path})
    df = pd.DataFrame(rows).sort_values(["priority", "dataset", "job_id"])
    out = os.path.join(cfg["results_dir"], "jobs", f"{args.stage}.csv")
    df.to_csv(out, index=False)
    print(f"{len(df)} jobs -> {out}")
    print(df.groupby(["priority", "dataset", "model"]).size().to_string())


if __name__ == "__main__":
    main()
