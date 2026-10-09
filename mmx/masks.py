"""Rate-matched masks: random (MCAR), realistic (fitted to the catalog's observed missingness), natural.

Realistic mask, per dataset:
  1. Fit a logistic model of the natural missing-description indicator on observable item covariates
     (catalog popularity, in-benchmark popularity, listing age, price, rating, category).
  2. Keep its linear predictor eta_i (no intercept) as each item's missingness propensity score.
  3. For a target rate rho, set k = round(rho * N) and choose the intercept a so that sum_i sigmoid(a + eta_i) = k.
  4. Draw exactly k items without replacement with probability proportional to sigmoid(a + eta_i).
The random mask draws exactly k items uniformly, so both mask types remove the same number of items.
"""
import zlib

import numpy as np
import pandas as pd
from scipy.special import expit


def covariate_matrix(items, covariates, top_categories=20):
    X = pd.DataFrame(index=items.index)
    if "log_pop" in covariates:
        X["log_pop"] = np.log1p(items["n_inter"].fillna(items["n_inter_core"]))
    if "log_pop_core" in covariates:
        X["log_pop_core"] = np.log1p(items["n_inter_core"])
    if "log_age" in covariates:
        age = items["age_days"].clip(lower=0)
        X["log_age"] = np.log1p(age.fillna(age.median()))
    if "price_missing" in covariates:
        X["price_missing"] = items["price"].isna().astype(float)
    if "log_price" in covariates:
        X["log_price"] = np.log1p(items["price"].fillna(items["price"].median()))
    if "avg_rating" in covariates:
        X["avg_rating"] = items["avg_rating"].fillna(items["avg_rating"].mean())
    if "category" in covariates and items["category"].nunique() > 1:
        top = items["category"].value_counts().index[:top_categories]
        cats = items["category"].where(items["category"].isin(top), "other")
        X = pd.concat([X, pd.get_dummies(cats, prefix="cat", drop_first=True, dtype=float)], axis=1)
    return X.fillna(0.0)


def fit_mechanism(items, target, covariates, top_categories=20, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    X = covariate_matrix(items, covariates, top_categories)
    y = items[target].astype(int).values
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    auc = cross_val_score(model, X.values, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), scoring="roc_auc")
    model.fit(X.values, y)
    lr = model[-1]
    eta = model[:-1].transform(X.values) @ lr.coef_[0]  # linear predictor without intercept
    report = {"target": target, "n_items": len(y), "natural_rate": float(y.mean()),
              "cv_auc_mean": float(auc.mean()), "cv_auc_std": float(auc.std()),
              "coefficients": {c: round(float(v), 4) for c, v in zip(X.columns, lr.coef_[0])}}
    return eta, report


def calibrate_intercept(eta, k, tol=1e-6):
    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        s = expit(mid + eta).sum()
        if abs(s - k) < tol:
            break
        lo, hi = (mid, hi) if s < k else (lo, mid)
    return mid


def rng_for(*parts):
    return np.random.default_rng([zlib.crc32(str(p).encode()) for p in parts])


def random_mask(n, k, rng):
    m = np.zeros(n, dtype=bool)
    m[rng.choice(n, size=k, replace=False)] = True
    return m


def realistic_mask(eta, k, rng):
    a = calibrate_intercept(eta, k)
    p = expit(a + eta)
    m = np.zeros(len(eta), dtype=bool)
    m[rng.choice(len(eta), size=k, replace=False, p=p / p.sum())] = True
    return m, p


def mask_diagnostics(mask, items, A=None, neighbor_fn=None):
    pop = items["train_count"].values
    terc = pd.qcut(pd.Series(pop).rank(method="first"), 3, labels=["tail", "mid", "head"]).values
    d = {"n_masked": int(mask.sum()), "item_rate": float(mask.mean()),
         "interaction_weighted_rate": float((pop * mask).sum() / max(pop.sum(), 1))}
    for t in ["tail", "mid", "head"]:
        d[f"rate_{t}"] = float(mask[terc == t].mean())
    if "desc_missing" in items:
        nat = items["desc_missing"].values.astype(bool)
        d["share_masked_naturally_missing"] = float(nat[mask].mean()) if mask.any() else float("nan")
    if A is not None and neighbor_fn is not None:
        d["neighbor_masked_share"] = neighbor_fn(A, mask)
    return d
