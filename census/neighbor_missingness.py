"""Do items missing text have neighbors (in the co-interaction graph used by graph imputers) that also miss text?
Mirrors the TKDE imputation graph: item-item co-interaction counts on the 5-core data, top-k neighbors per item."""
import sys, numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, "."); from census import load_ratings, k_core
data, ratings_path, k = sys.argv[1], sys.argv[2], 20
t = pd.read_csv(f"out/{data}/items.csv.gz").set_index("item")
core = k_core(load_ratings(ratings_path, "2014"), 5)
u = core.user.astype("category"); i = core.item.astype("category")
R = sp.csr_matrix((np.ones(len(core), dtype=np.float32), (u.cat.codes, i.cat.codes)))
C = (R.T @ R).tocsr(); C.setdiag(0); C.eliminate_zeros()
items = i.cat.categories
miss = t.loc[items, "text_missing"].astype(bool).values
share = np.full(len(items), np.nan)
for r in range(C.shape[0]):
    s, e = C.indptr[r], C.indptr[r + 1]
    if e == s: continue
    cols, vals = C.indices[s:e], C.data[s:e]
    top = cols[np.argsort(-vals)[:k]]
    share[r] = miss[top].mean()
rng = np.random.default_rng(0)
base = miss.mean()
print(f"{data}: overall text-missing rate {100*base:.1f}%")
print(f"  share of top-{k} neighbors missing text | item missing text:     {100*np.nanmean(share[miss]):.1f}%")
print(f"  share of top-{k} neighbors missing text | item NOT missing text: {100*np.nanmean(share[~miss]):.1f}%")
# same statistic under random (MCAR) masking at the same rate, 5 draws
mc = []
for _ in range(5):
    m = rng.permutation(miss); sh = []
    for r in np.where(m)[0]:
        s, e = C.indptr[r], C.indptr[r + 1]
        if e == s: continue
        top = C.indices[s:e][np.argsort(-C.data[s:e])[:k]]; sh.append(m[top].mean())
    mc.append(np.mean(sh))
print(f"  same statistic under random masking at the same rate:           {100*np.mean(mc):.1f}% (5 draws)")
print(f"  items missing text whose top-{k} neighbors are ALL missing: {100*np.nanmean(share[miss]==1):.1f}%")
