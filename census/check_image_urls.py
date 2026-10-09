#!/usr/bin/env python3
"""
Day-1 dead-image-URL check on a popularity-stratified sample.

A metadata row can list an image URL that no longer resolves (dead link) or that resolves
to Amazon's generic "no image" placeholder. Both count as missing images in practice,
and both may be structured (older listings decay first). This script estimates
those rates by popularity decile from a sample; it does not download the whole catalog.

Input : items.csv.gz written by census.py (needs columns item, image_url, n_inter, in_core).
Output: url_check.csv (one row per sampled item) and url_check_by_decile.csv.

Politeness: default 4 requests/second, one retry, 15 s timeout. Keep the sample small
(default 200 items per decile = 2,000 requests, about 10 minutes).

Example
  python check_image_urls.py --items out/Baby_2014/items.csv.gz --out out/Baby_2014 --per_decile 200
"""
import argparse
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

HEADERS = {"User-Agent": "academic-research-missing-modality-census/0.1 (contact: your-email)"}


def fetch(url, timeout=15, retries=1):
    last = None
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout, stream=True, allow_redirects=True)
            body = r.content if r.status_code == 200 else b""
            return {"status": r.status_code, "final_url": r.url, "content_type": r.headers.get("Content-Type", ""),
                    "n_bytes": len(body), "sha1": hashlib.sha1(body).hexdigest() if body else ""}
        except requests.RequestException as e:
            last = type(e).__name__
            time.sleep(1.0 + attempt)
    return {"status": -1, "final_url": "", "content_type": "", "n_bytes": 0, "sha1": "", "error": last}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--items", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per_decile", type=int, default=200)
    ap.add_argument("--subset", choices=["all", "core"], default="all",
                    help="sample from all rated items or only 5-core survivors")
    ap.add_argument("--rps", type=float, default=4.0, help="max requests per second")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--placeholder_min_share", type=float, default=0.01,
                    help="an image hash shared by at least this share of sampled items is treated as a placeholder")
    args = ap.parse_args()

    t = pd.read_csv(args.items)
    if args.subset == "core":
        t = t[t["in_core"]]
    t = t[t["image_url"].notna() & (t["image_url"].astype(str).str.len() > 0)]
    t["pop_decile"] = pd.qcut(t["n_inter"].rank(method="first"), 10, labels=list(range(1, 11)))
    t = t.sample(frac=1.0, random_state=args.seed)  # shuffle, then take the first n per decile
    sample = t.groupby("pop_decile", observed=True).head(args.per_decile)
    urls = sample["image_url"].tolist()
    print(f"checking {len(urls):,} URLs at <= {args.rps} req/s ...")

    results = [None] * len(urls)
    interval = 1.0 / args.rps
    with ThreadPoolExecutor(args.workers) as ex:
        futures = []
        for i, u in enumerate(urls):
            futures.append((i, ex.submit(fetch, u)))
            time.sleep(interval)
        for i, f in futures:
            results[i] = f.result()

    res = pd.concat([sample.reset_index(drop=True), pd.DataFrame(results)], axis=1)
    hash_share = res.loc[res["sha1"] != "", "sha1"].value_counts() / len(res)
    placeholder_hashes = set(hash_share[hash_share >= args.placeholder_min_share].index)
    res["dead"] = res["status"] != 200
    res["placeholder"] = res["sha1"].isin(placeholder_hashes) | (res["n_bytes"].between(1, 1500))
    res["effectively_missing"] = res["dead"] | res["placeholder"]
    res.drop(columns=[c for c in ["desc", "feats"] if c in res]).to_csv(os.path.join(args.out, "url_check.csv"), index=False)

    by = res.groupby("pop_decile", observed=True).agg(
        n=("item", "size"), median_interactions=("n_inter", "median"),
        dead_pct=("dead", lambda x: 100 * x.mean()),
        placeholder_pct=("placeholder", lambda x: 100 * x.mean()),
        effectively_missing_pct=("effectively_missing", lambda x: 100 * x.mean())).round(2)
    by.to_csv(os.path.join(args.out, "url_check_by_decile.csv"))

    print("\nHTTP status counts:\n", res["status"].value_counts().to_string())
    print(f"\nplaceholder hashes found: {len(placeholder_hashes)}")
    print("\n=== Dead / placeholder image URLs by popularity decile (1 = least popular) ===")
    print(by.to_string())
    overall = 100 * res["effectively_missing"].mean()
    lo, hi = by["effectively_missing_pct"].iloc[:3].mean(), by["effectively_missing_pct"].iloc[-3:].mean()
    print(f"\noverall effectively-missing: {overall:.1f}%  |  bottom 3 deciles {lo:.1f}% vs top 3 deciles {hi:.1f}%")


if __name__ == "__main__":
    main()
