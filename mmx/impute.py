"""Imputers for masked item features: zeros, global mean, 1-hop neighbor mean, multi-hop feature propagation.

The graph is the item-item co-interaction graph built from TRAINING interactions only (no leakage), keeping each
item's top_k most co-interacted items, normalized as D^-1/2 A D^-1/2 with row degrees. This follows the MultiHop
imputer of Malitesta et al. (TKDE 2026), with one deliberate difference: we keep only items that were actually
co-interacted, whereas their dense top-k can also pick zero-count items when an item has fewer than top_k partners.
"""
import numpy as np
import scipy.sparse as sp


def build_item_graph(train_df, n_items, top_k=20):
    users = train_df["userID"].values
    items = train_df["itemID"].values
    n_users = int(users.max()) + 1
    R = sp.csr_matrix((np.ones(len(users), dtype=np.float32), (users, items)), shape=(n_users, n_items))
    C = (R.T @ R).tocsr()
    C.setdiag(0)
    C.eliminate_zeros()
    rows, cols = [], []
    for r in range(n_items):
        s, e = C.indptr[r], C.indptr[r + 1]
        if e == s:
            continue
        idx, val = C.indices[s:e], C.data[s:e]
        order = np.lexsort((idx, -val))[:top_k]  # highest count first, ties broken by item id
        rows.append(np.full(len(order), r))
        cols.append(idx[order])
    rows = np.concatenate(rows) if rows else np.array([], dtype=int)
    cols = np.concatenate(cols) if cols else np.array([], dtype=int)
    A = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_items, n_items))
    deg = np.asarray(A.sum(axis=1)).ravel()
    dinv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0).astype(np.float32)
    A_norm = sp.diags(dinv) @ A @ sp.diags(dinv)
    return A.tocsr(), A_norm.tocsr()


def impute(X, mask, method, graph=None, layers=20):
    """Return a float32 copy of X with rows where mask is True replaced. Observed rows are never changed."""
    X = np.asarray(X, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    Y = X.copy()
    info = {"method": method, "n_masked": int(mask.sum())}
    if not mask.any():
        return Y, info
    observed = ~mask
    if method == "zeros":
        Y[mask] = 0.0
    elif method == "mean":
        Y[mask] = X[observed].mean(axis=0)
    elif method == "neigh_mean":
        A, _ = graph
        A_obs = A @ sp.diags(observed.astype(np.float32))
        cnt = np.asarray(A_obs.sum(axis=1)).ravel()
        agg = A_obs @ np.where(observed[:, None], X, 0.0)
        gmean = X[observed].mean(axis=0)
        filled = np.where(cnt[:, None] > 0, agg / np.maximum(cnt, 1)[:, None], gmean)
        Y[mask] = filled[mask]
        info["no_observed_neighbor"] = int(((cnt == 0) & mask).sum())
    elif method == "multihop":
        _, A_norm = graph
        Y[mask] = 0.0
        for _ in range(layers):
            Y = np.asarray(A_norm @ Y, dtype=np.float32)
            Y[observed] = X[observed]
        info["still_zero_after_propagation"] = int((np.abs(Y[mask]).sum(axis=1) == 0).sum())
    else:
        raise ValueError(f"unknown imputer {method}")
    assert np.array_equal(Y[observed], X[observed])
    return Y.astype(np.float32), info


def neighbor_missing_share(A, mask):
    """Mean share of each masked item's graph neighbors that are also masked (the clustering statistic)."""
    mask = np.asarray(mask, dtype=bool)
    deg = np.asarray(A.sum(axis=1)).ravel()
    nb_masked = np.asarray(A @ mask.astype(np.float32)).ravel()
    ok = mask & (deg > 0)
    return float((nb_masked[ok] / deg[ok]).mean()) if ok.any() else float("nan")
