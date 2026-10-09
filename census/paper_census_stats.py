#!/usr/bin/env python3
"""Every Sect. 3 statistic of the paper, recomputed from the benchmark item tables in precomputed/.

  python census/paper_census_stats.py            # prints and writes precomputed/census_stats.json

Missing rates, image rates, the cross-validated AUC of the missingness model (catalog and in-benchmark popularity,
listing age, price, rating, category), rates by popularity tercile, newest-head vs. oldest-tail items and the Sports
category rates. The neighbor statistics need the raw ratings: see census/neighbor_missingness.py and the logs in
precomputed/census_logs/.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from census import covariates  # noqa: E402

PRE = os.path.join(HERE, "..", "precomputed")
TABLES = {"Baby_2014": "baby_census_items.csv.gz", "Sports_2014": "sports_census_items.csv.gz",
          "Baby_2023": "baby2023_census_items.csv.gz"}


def terciles(x, labels):
    return pd.qcut(x.rank(method="first"), 3, labels=labels)


def main():
    out = {}
    for name, f in TABLES.items():
        t = pd.read_csv(os.path.join(PRE, f)).reset_index(drop=True)
        y = t["text_missing"].astype(int).values
        X = covariates(t)
        X["log_pop_core"] = np.log1p(t["n_inter_core"])
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        auc = cross_val_score(model, X.values, y, cv=cv, scoring="roc_auc").mean()
        null = cross_val_score(model, X.values, np.random.default_rng(0).permutation(y), cv=cv, scoring="roc_auc").mean()
        pop = terciles(t["n_inter_core"], ["tail", "mid", "head"])
        age = terciles(t["age_days"], ["newest", "mid", "oldest"])
        cell = t["text_missing"].groupby([pop, age], observed=False).mean()
        r = {"n_items": len(t),
             "text_missing_%": round(100 * t["text_missing"].mean(), 1),
             "description_missing_%": round(100 * t["desc_missing"].mean(), 1),
             "image_missing_%": round(100 * t["image_missing"].mean(), 2),
             "cv_auc": round(float(auc), 3), "cv_auc_shuffled_labels": round(float(null), 3),
             "text_missing_%_by_popularity_tercile": (100 * t["text_missing"].groupby(pop, observed=False).mean()).round(1).to_dict(),
             "text_missing_%_newest_head": round(100 * cell[("head", "newest")], 1),
             "text_missing_%_oldest_tail": round(100 * cell[("tail", "oldest")], 1)}
        if name == "Sports_2014":
            c = t.groupby("category")["text_missing"].agg(["mean", "size"])
            r["text_missing_%_by_category"] = (100 * c[c["size"] >= 200]["mean"]).round(1).sort_values().to_dict()
        out[name] = r
    print(json.dumps(out, indent=1))
    with open(os.path.join(PRE, "census_stats.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
