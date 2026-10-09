"""Which observable covariates predict text missingness? Single-group AUCs + age x popularity table."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, ".")
from census import covariates

for d in sys.argv[1:]:
    t = pd.read_csv(f"out/{d}/items.csv.gz")
    for subset, sub in [("before 5-core", t), ("after 5-core", t[t.in_core])]:
        sub = sub.reset_index(drop=True)
        X = covariates(sub); y = sub["text_missing"].astype(int).values
        groups = {"popularity": ["log_pop"], "age": ["log_age"], "price": ["price_missing", "log_price"],
                  "rating": ["avg_rating"], "category": [c for c in X if c.startswith("cat_")]}
        groups["all"] = list(X.columns)
        groups["all but category"] = [c for c in X if not c.startswith("cat_")]
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        out = {}
        for g, cols in groups.items():
            if not cols: continue
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            out[g] = cross_val_score(m, X[cols].values, y, cv=cv, scoring="roc_auc").mean().round(3)
        print(f"\n## {d}, {subset}: text-missing AUC by covariate group"); print(out)
    c = t[t.in_core].copy()
    c["age_tercile"] = pd.qcut(c["age_days"].rank(method="first"), 3, labels=["newest", "middle", "oldest"])
    c["pop_tercile"] = pd.qcut(c["n_inter"].rank(method="first"), 3, labels=["tail", "mid", "head"])
    print(f"\n## {d}, after 5-core: text missing % by listing age x popularity")
    print(c.pivot_table(index="age_tercile", columns="pop_tercile", values="text_missing", aggfunc="mean", observed=True).mul(100).round(1).to_string())
    print(f"\n## {d}, after 5-core: top categories by text-missing rate (n>=100)")
    g = c.groupby("category").agg(n=("item", "size"), text_missing_pct=("text_missing", lambda x: 100 * x.mean()))
    print(g[g.n >= 100].sort_values("text_missing_pct", ascending=False).round(1).head(8).to_string())
    print(g[g.n >= 100].sort_values("text_missing_pct").round(1).head(4).to_string())
