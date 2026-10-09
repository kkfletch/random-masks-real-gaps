"""Ranking, masked-item and exposure metrics computed from saved top-K lists.

Definitions (K = cut-off):
  Recall@K, NDCG@K       as in MMRec (per user, averaged over test users).
  MaskedRecall@K         recall over test positives that are masked items, averaged over users who have at least one.
  UnmaskedRecall@K       same over unmasked test positives.
  HeadRecall@K / TailRecall@K   recall over test positives in head (top 20% of items by train count) / tail items.
  APLT@K                 average share of tail items in the top-K lists.
  Exposure of masked items (the modality-incomplete items):
    Pr@K  = mean over users of (#masked items in top-K) / K
    Pd    = share of masked items in the catalog
    ER@K  = Pr@K / Pd                    signed exposure ratio (1 = parity, <1 under-exposed)
    F@K   = 1 - |Pr@K - Pd| / Pd         MoDiCF's visibility-fairness metric (WWW 2025, Eq. 19)
    ER_pop@K  popularity-stratified ER: within each train-popularity quintile b,
              ER_b = (masked share of recommendations in b) / (masked share of catalog items in b),
              averaged with weights = share of recommendations falling in b.
    ER_rel@K  = ER@K(model) / ER@K(LightGCN) on the same mask (LightGCN never sees modalities).
    ER_cat@K  like ER_pop but stratified by category (only if categories vary).
"""
import numpy as np
import pandas as pd


def test_positives(inter, split=2):
    t = inter[inter.x_label == split]
    return t.groupby("userID")["itemID"].apply(lambda s: set(s.values)).to_dict()


def popularity_bins(train_count, n_bins=5):
    ranks = pd.Series(train_count).rank(method="first").values
    return pd.qcut(ranks, n_bins, labels=False)


def ranking_metrics(users, topk, pos, K, masked=None, head=None):
    """Returns aggregate dict and per-user recall array (aligned with `users`)."""
    topk = np.asarray(topk, dtype=np.int64)
    rec_u = np.full(len(users), np.nan)
    ndcg_u = np.full(len(users), np.nan)
    mrec, urec, hrec, trec = [], [], [], []
    discounts = 1.0 / np.log2(np.arange(2, K + 2))
    for i, u in enumerate(users):
        p = pos.get(int(u))
        if not p:
            continue
        lst = topk[i, :K]
        hit = np.isin(lst, list(p))
        rec_u[i] = hit.sum() / len(p)
        idcg = discounts[:min(len(p), K)].sum()
        ndcg_u[i] = (hit * discounts).sum() / idcg
        if masked is not None:
            pm = [x for x in p if masked[x]]
            pu = [x for x in p if not masked[x]]
            if pm:
                mrec.append(np.isin(lst, pm).sum() / len(pm))
            if pu:
                urec.append(np.isin(lst, pu).sum() / len(pu))
        if head is not None:
            ph = [x for x in p if head[x]]
            pt = [x for x in p if not head[x]]
            if ph:
                hrec.append(np.isin(lst, ph).sum() / len(ph))
            if pt:
                trec.append(np.isin(lst, pt).sum() / len(pt))
    out = {f"Recall@{K}": float(np.nanmean(rec_u)), f"NDCG@{K}": float(np.nanmean(ndcg_u))}
    if masked is not None:
        out[f"MaskedRecall@{K}"] = float(np.mean(mrec)) if mrec else float("nan")
        out[f"UnmaskedRecall@{K}"] = float(np.mean(urec)) if urec else float("nan")
        out[f"n_users_masked_pos@{K}"] = len(mrec)
    if head is not None:
        out[f"HeadRecall@{K}"] = float(np.mean(hrec)) if hrec else float("nan")
        out[f"TailRecall@{K}"] = float(np.mean(trec)) if trec else float("nan")
        out[f"APLT@{K}"] = float((~head[topk[:, :K]]).mean())
    return out, rec_u


def exposure_metrics(topk, K, masked, pop_bin, category=None):
    lst = np.asarray(topk[:, :K], dtype=np.int64)
    in_mask = masked[lst]
    pd_ = masked.mean()
    pr = in_mask.mean()
    out = {f"Pr@{K}": float(pr), "Pd": float(pd_), f"ER@{K}": float(pr / pd_),
           f"F@{K}": float(1 - abs(pr - pd_) / pd_)}
    out[f"ER_pop@{K}"] = _stratified_er(lst, in_mask, masked, pop_bin)
    if category is not None and len(np.unique(category)) > 1:
        codes = pd.factorize(category)[0]
        out[f"ER_cat@{K}"] = _stratified_er(lst, in_mask, masked, codes)
    return out


def _stratified_er(lst, in_mask, masked, strata):
    rec_strata = strata[lst].ravel()
    rec_masked = in_mask.ravel()
    num, wsum = 0.0, 0.0
    for b in np.unique(strata):
        cat_share = masked[strata == b].mean()
        sel = rec_strata == b
        if cat_share == 0 or not sel.any():
            continue
        w = sel.mean()
        num += w * rec_masked[sel].mean() / cat_share
        wsum += w
    return float(num / wsum) if wsum else float("nan")
