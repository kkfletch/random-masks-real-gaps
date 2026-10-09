#!/usr/bin/env python3
"""
Day-1 modality-missingness census for Amazon review data (2014 or 2023 release).

What it does
  1. Builds a per-item table: which modalities are missing, popularity, listing age,
     price, rating, category, and whether the item survives 5-core filtering.
  2. Reports missing rates before vs. after 5-core filtering.
  3. Reports missing rates by popularity decile (Fig. 1 of the paper).
  4. Quick "is it random?" test: 5-fold CV AUC of a logistic model predicting each
     missingness indicator from observable item covariates, against a shuffled-label null.

Inputs (download these yourself; nothing is fetched by this script)
  --version 2014  (the release used by MMRec and the TKDE imputation code)
      --meta     meta_Baby.json.gz          (python-dict lines, parsed with ast.literal_eval)
      --ratings  ratings_Baby.csv           (user,item,rating,timestamp; NO k-core filtering)
  --version 2023  (Amazon Reviews 2023, McAuley Lab)
      --meta     meta_Baby_Products.jsonl(.gz)
      --ratings  Baby_Products.csv from the "0core" rating_only benchmark files
                 (user_id,parent_asin,rating,timestamp) or the raw review .jsonl(.gz)

Missingness definitions (all reported; pick the primary one in the paper)
  image_missing   2014: imUrl absent/empty/null token.  2023: no image URL in `images`.
  desc_missing    description absent, empty, or exactly a null token ("nan", "n/a", "null", ...).
  desc_missing_tkde  the regex used in the TKDE prepare_datasets.py. It is NOT anchored on both
                  ends, so it also flags real descriptions that merely contain "Nan", "N/A" or
                  "null" (e.g. "Nantucket", "Nancy", "annulled"). Reported only to reconcile
                  counts with TKDE Table I.
  feat_missing    2023 only: `features` list empty.
  text_missing    2014: desc_missing.  2023: desc_missing AND feat_missing.
  title_missing   title absent/empty.
  any_missing     image_missing OR text_missing.
  Dead/placeholder image URLs are a separate check (check_image_urls.py).

Example
  python census.py --version 2014 --meta data/meta_Baby.json.gz \
      --ratings data/ratings_Baby.csv --out out/Baby_2014
"""
import argparse
import ast
import gzip
import json
import os
import re
import sys

import numpy as np
import pandas as pd

NULL_TOKENS = {"", "nan", "none", "null", "n/a", "na", "-", "."}
TKDE_REGEX = r'^nan|Nan|NaN|naN|n\/a|N\/A|null|Null$'  # copied verbatim from TKDE prepare_datasets.py


# ----------------------------------------------------------------------------- IO
def open_any(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def iter_records(path, version):
    with open_any(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if version == "2014":
                try:
                    yield ast.literal_eval(line)
                except (ValueError, SyntaxError):
                    yield json.loads(line)
            else:
                yield json.loads(line)


def to_text(x):
    """Flatten str / list / None into one string."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if isinstance(x, (list, tuple)):
        return " ".join(to_text(v) for v in x).strip()
    return str(x).strip()


def is_null_text(s):
    return s.strip().lower() in NULL_TOKENS


def first_image_url(images):
    if not isinstance(images, list):
        return ""
    for im in images:
        if isinstance(im, dict):
            for key in ("large", "hi_res", "thumb"):
                if im.get(key):
                    return im[key]
        elif isinstance(im, str) and im:
            return im
    return ""


def parse_price(p):
    if p is None:
        return np.nan
    if isinstance(p, (int, float)):
        return float(p)
    m = re.search(r"[\d,]+\.?\d*", str(p))
    return float(m.group().replace(",", "")) if m else np.nan


def load_meta(path, version):
    rows = []
    for d in iter_records(path, version):
        if version == "2014":
            item = d.get("asin")
            url = to_text(d.get("imUrl"))
            desc = to_text(d.get("description"))
            feats = ""
            cats = d.get("categories") or [[]]
            cat = cats[0][1] if cats and len(cats[0]) > 1 else (cats[0][0] if cats and cats[0] else "")
            listed = np.nan
            avg_rating = np.nan
        else:
            item = d.get("parent_asin")
            url = first_image_url(d.get("images"))
            desc = to_text(d.get("description"))
            feats = to_text(d.get("features"))
            cats = d.get("categories") or []
            cat = cats[1] if len(cats) > 1 else (cats[0] if cats else "")
            listed = (d.get("details") or {}).get("Date First Available")  # parsed below, vectorized
            avg_rating = d.get("average_rating", np.nan)
        rows.append(dict(item=item, image_url=url, desc=desc, feats=feats,
                         title=to_text(d.get("title")), price=parse_price(d.get("price")),
                         category=cat or "unknown", listed_ts=listed, meta_avg_rating=avg_rating))
    meta = pd.DataFrame(rows).dropna(subset=["item"]).drop_duplicates("item")
    if version == "2023":
        dt = pd.to_datetime(meta["listed_ts"], errors="coerce", format="mixed")
        meta["listed_ts"] = dt.astype("int64").where(dt.notna()) / 1e9
    return meta


def load_ratings(path, version):
    """Return DataFrame[user, item, rating, ts] with ts in seconds."""
    if path.endswith((".csv", ".csv.gz")):
        head = pd.read_csv(path, nrows=1, header=None)
        has_header = not str(head.iloc[0, -1]).replace(".", "").isdigit()
        df = pd.read_csv(path, header=0 if has_header else None)
        df = df.iloc[:, :4]
        df.columns = ["user", "item", "rating", "ts"]
    else:
        recs = []
        for d in iter_records(path, version):
            if version == "2014":
                recs.append((d.get("reviewerID"), d.get("asin"), d.get("overall"), d.get("unixReviewTime")))
            else:
                recs.append((d.get("user_id"), d.get("parent_asin"), d.get("rating"), d.get("timestamp")))
        df = pd.DataFrame(recs, columns=["user", "item", "rating", "ts"])
    df = df.dropna(subset=["user", "item"]).drop_duplicates(["user", "item"])
    df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
    if df["ts"].median() > 1e11:  # 2023 timestamps are in milliseconds
        df["ts"] = df["ts"] / 1000.0
    return df


def k_core(df, k=5):
    """Iteratively keep users and items with >= k interactions."""
    while True:
        ic = df["item"].map(df["item"].value_counts())
        uc = df["user"].map(df["user"].value_counts())
        keep = (ic >= k) & (uc >= k)
        if keep.all():
            return df
        df = df[keep]


# ----------------------------------------------------------------------------- analysis
MISSING_COLS = ["image_missing", "desc_missing", "desc_missing_tkde", "feat_missing",
                "text_missing", "title_missing", "any_missing"]


def build_item_table(meta, ratings, version, k):
    pop = ratings.groupby("item").agg(n_inter=("user", "size"), first_ts=("ts", "min"),
                                      avg_rating=("rating", "mean"))
    core = k_core(ratings, k)
    core_pop = core.groupby("item").size().rename("n_inter_core")

    t = meta.merge(pop, left_on="item", right_index=True, how="inner")  # items with >=1 interaction
    t = t.merge(core_pop, left_on="item", right_index=True, how="left")
    t["n_inter_core"] = t["n_inter_core"].fillna(0).astype(int)
    t["in_core"] = t["n_inter_core"] > 0

    t["image_missing"] = t["image_url"].map(lambda s: is_null_text(s))
    t["desc_missing"] = t["desc"].map(is_null_text)
    t["desc_missing_tkde"] = t["desc_missing"] | t["desc"].str.contains(TKDE_REGEX, regex=True)
    t["feat_missing"] = t["feats"].map(is_null_text) if version == "2023" else np.nan
    t["text_missing"] = (t["desc_missing"] & t["feat_missing"].astype(bool)) if version == "2023" else t["desc_missing"]
    t["title_missing"] = t["title"].map(is_null_text)
    t["any_missing"] = t["image_missing"] | t["text_missing"]

    ref_ts = ratings["ts"].max()
    start = t["listed_ts"].where(t["listed_ts"].notna(), t["first_ts"])
    t["age_days"] = (ref_ts - start) / 86400.0
    t["desc_len"] = t["desc"].str.len()
    return t, core


def summary_table(t):
    rows = []
    for name, sub in [("before 5-core", t), ("after 5-core", t[t["in_core"]])]:
        r = {"subset": name, "n_items": len(sub)}
        for c in MISSING_COLS:
            if sub[c].isna().all():
                continue
            r[f"{c} (n)"] = int(sub[c].astype(bool).sum())
            r[f"{c} (%)"] = round(100 * sub[c].astype(bool).mean(), 2)
        rows.append(r)
    s = pd.DataFrame(rows).set_index("subset").T
    # share of all missing items that 5-core filtering removes
    for c in ["image_missing", "text_missing", "any_missing"]:
        tot = t[c].astype(bool).sum()
        kept = t.loc[t["in_core"], c].astype(bool).sum()
        s.loc[f"{c}: share removed by 5-core (%)", "before 5-core"] = round(100 * (1 - kept / tot), 2) if tot else np.nan
    return s


def decile_table(t, pop_col):
    sub = t[t[pop_col] > 0].copy()
    # rank first so ties (many items with 1 interaction) don't collapse the bins
    sub["pop_decile"] = pd.qcut(sub[pop_col].rank(method="first"), 10, labels=list(range(1, 11)))
    out = sub.groupby("pop_decile", observed=True).agg(
        n_items=("item", "size"), median_interactions=(pop_col, "median"),
        image_missing_pct=("image_missing", lambda x: 100 * x.astype(bool).mean()),
        text_missing_pct=("text_missing", lambda x: 100 * x.astype(bool).mean()),
        any_missing_pct=("any_missing", lambda x: 100 * x.astype(bool).mean()))
    return out.round(2)


def covariates(t, top_cats=20):
    X = pd.DataFrame(index=t.index)
    X["log_pop"] = np.log1p(t["n_inter"])
    X["log_age"] = np.log1p(t["age_days"].clip(lower=0).fillna(t["age_days"].median()))
    X["price_missing"] = t["price"].isna().astype(float)
    X["log_price"] = np.log1p(t["price"].fillna(t["price"].median() if t["price"].notna().any() else 0))
    X["avg_rating"] = t["avg_rating"].fillna(t["avg_rating"].mean())
    top = t["category"].value_counts().index[:top_cats]
    cats = t["category"].where(t["category"].isin(top), "other")
    X = pd.concat([X, pd.get_dummies(cats, prefix="cat", drop_first=True, dtype=float)], axis=1)
    return X


def mechanism_test(t, targets, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = covariates(t)
    rng = np.random.default_rng(seed)
    res = {}
    for y_col in targets:
        y = t[y_col].astype(bool).astype(int).values
        n_pos = int(y.sum())
        if n_pos < 10 or n_pos > len(y) - 10:
            res[y_col] = {"note": f"too few positives/negatives ({n_pos}/{len(y)}) for a CV AUC"}
            continue
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        cv = StratifiedKFold(5, shuffle=True, random_state=seed)
        auc = cross_val_score(model, X.values, y, cv=cv, scoring="roc_auc")
        null = cross_val_score(model, X.values, rng.permutation(y), cv=cv, scoring="roc_auc")
        model.fit(X.values, y)
        coefs = dict(zip(X.columns, model[-1].coef_[0].round(3)))
        main = {k: coefs[k] for k in ["log_pop", "log_age", "price_missing", "log_price", "avg_rating"]}
        res[y_col] = {"n_positive": n_pos, "auc_mean": round(auc.mean(), 3), "auc_std": round(auc.std(), 3),
                      "null_auc_mean": round(null.mean(), 3),
                      "standardized_coefs": main,
                      "verdict": ("underpowered (<50 missing items); read the decile table instead" if n_pos < 50
                                  else "NOT MCAR (predictable)" if auc.mean() - 2 * auc.std() > 0.55
                                  else "consistent with MCAR")}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", choices=["2014", "2023"], required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--ratings", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print("loading metadata ...", file=sys.stderr)
    meta = load_meta(args.meta, args.version)
    print(f"  {len(meta):,} items in metadata", file=sys.stderr)
    print("loading ratings ...", file=sys.stderr)
    ratings = load_ratings(args.ratings, args.version)
    print(f"  {len(ratings):,} interactions, {ratings['user'].nunique():,} users", file=sys.stderr)
    n_rated = ratings["item"].nunique()
    n_no_meta = len(set(ratings["item"]) - set(meta["item"]))

    t, core = build_item_table(meta, ratings, args.version, args.k)
    t.drop(columns=["desc", "feats"]).to_csv(os.path.join(args.out, "items.csv.gz"), index=False)

    summ = summary_table(t)
    summ.to_csv(os.path.join(args.out, "summary.csv"))
    dec_all = decile_table(t, "n_inter")
    dec_core = decile_table(t[t["in_core"]], "n_inter_core")
    dec_all.to_csv(os.path.join(args.out, "deciles_before_5core.csv"))
    dec_core.to_csv(os.path.join(args.out, "deciles_after_5core.csv"))

    targets = ["image_missing", "text_missing", "any_missing"]
    mech_all = mechanism_test(t, targets)
    mech_core = mechanism_test(t[t["in_core"]].copy(), targets)
    with open(os.path.join(args.out, "mechanism.json"), "w") as f:
        json.dump({"before_5core": mech_all, "after_5core": mech_core,
                   "items_rated_without_metadata": n_no_meta, "items_rated": n_rated,
                   "core_users": int(core["user"].nunique()), "core_items": int(core["item"].nunique()),
                   "core_interactions": int(len(core))}, f, indent=2, default=float)

    pd.set_option("display.width", 160)
    print("\n=== Missing modalities, before vs after 5-core ===")
    print(summ.to_string())
    print(f"\nItems with ratings but no metadata row at all: {n_no_meta:,} of {n_rated:,}")
    print("\n=== Missing rate (%) by popularity decile, before 5-core (1 = least popular) ===")
    print(dec_all.to_string())
    print("\n=== Missing rate (%) by popularity decile, after 5-core ===")
    print(dec_core.to_string())
    print("\n=== Is missingness predictable from observable item covariates? (5-fold CV AUC) ===")
    print(json.dumps({"before_5core": mech_all, "after_5core": mech_core}, indent=2, default=float))
    print(f"\nWrote {args.out}/items.csv.gz, summary.csv, deciles_*.csv, mechanism.json")


if __name__ == "__main__":
    main()
