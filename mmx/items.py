"""Join the census (why items miss modalities) with MMRec item ids, and verify they describe the same items."""
import os

import numpy as np
import pandas as pd

from .common import load_inter, mmrec_dataset_dir


def load_mapping(cfg, dataset):
    """asin -> itemID. Prefer MMRec's own i_id_mapping.csv; fall back to our reconstruction."""
    official = os.path.join(mmrec_dataset_dir(cfg, dataset), "i_id_mapping.csv")
    if os.path.exists(official):
        m = pd.read_csv(official, sep="\t")
        source = "official i_id_mapping.csv"
    else:
        m = pd.read_csv(cfg["datasets"][dataset]["mapping_fallback"], sep="\t")
        source = "reconstructed mapping (official i_id_mapping.csv not found)"
    m.columns = ["asin", "itemID"]
    return m, source


def build_items(cfg, dataset):
    inter = load_inter(cfg, dataset)
    n_items = int(inter["itemID"].max()) + 1
    mapping, source = load_mapping(cfg, dataset)
    census = pd.read_csv(cfg["datasets"][dataset]["census"]).rename(columns={"item": "asin"})

    t = mapping.merge(census, on="asin", how="left")
    report = {"mapping_source": source, "n_items_inter": n_items, "n_items_mapping": len(mapping),
              "items_missing_from_census": int(t["n_inter"].isna().sum())}

    # interaction counts per item in MMRec's file must equal the census 5-core counts
    counts = inter.groupby("itemID").size()
    t["n_inter_mmrec"] = t["itemID"].map(counts).fillna(0).astype(int)
    agree = (t["n_inter_mmrec"] == t["n_inter_core"]).mean()
    report["share_items_count_agrees"] = round(float(agree), 4)

    train_counts = inter[inter.x_label == 0].groupby("itemID").size()
    t["train_count"] = t["itemID"].map(train_counts).fillna(0).astype(int)
    t = t.sort_values("itemID").reset_index(drop=True)
    assert (t["itemID"].values == np.arange(n_items)).all(), "itemIDs are not 0..n-1 after the join"

    for c in ["desc_missing", "text_missing", "image_missing"]:
        t[c] = t[c].fillna(False).astype(bool)
        report[f"natural_{c}_rate"] = round(float(t[c].mean()), 4)
    keep = ["itemID", "asin", "n_inter", "n_inter_core", "n_inter_mmrec", "train_count", "age_days", "price",
            "category", "avg_rating", "desc_missing", "text_missing", "image_missing", "desc_len"]
    return t[[c for c in keep if c in t.columns]], report
