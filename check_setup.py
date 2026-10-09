#!/usr/bin/env python3
"""Step 0. Check the environment and data before running anything. Prints OK / PROBLEM lines.

  python check_setup.py
"""
import os
import sys

import numpy as np

from mmx.common import load_cfg, mmrec_src, mmrec_dataset_dir, mmrec_dataset_yaml

problems = []


def ok(msg):
    print("OK      ", msg)


def bad(msg):
    print("PROBLEM ", msg)
    problems.append(msg)


def main():
    cfg = load_cfg(sys.argv[1] if len(sys.argv) > 1 else None)
    # versions MMRec needs (it uses np.float and scipy dok_matrix._update)
    if tuple(int(x) for x in np.__version__.split(".")[:2]) >= (1, 24):
        bad(f"numpy {np.__version__}: MMRec needs numpy<1.24 (uses np.float). pip install 'numpy==1.23.5'")
    else:
        ok(f"numpy {np.__version__}")
    import scipy
    import scipy.sparse as sp
    if not hasattr(sp.dok_matrix((2, 2)), "_update"):
        bad(f"scipy {scipy.__version__}: MMRec needs dok_matrix._update. pip install 'scipy==1.10.1'")
    else:
        ok(f"scipy {scipy.__version__}")
    try:
        import torch
        ok(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}"
           + (f", {torch.cuda.device_count()} GPU(s): {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
        if not torch.cuda.is_available():
            print("         (no GPU: runs will work but be slow; see README 'Compute')")
    except ImportError:
        bad("torch not installed")
    for mod in ["sklearn", "pandas", "yaml", "matplotlib"]:
        try:
            __import__(mod)
            ok(f"{mod} installed")
        except ImportError:
            bad(f"{mod} not installed")

    src = mmrec_src(cfg)
    if os.path.isdir(os.path.join(src, "models")):
        ok(f"MMRec found at {cfg['mmrec_root']}")
        for m in cfg["backbones"] + [cfg["reference_model"]]:
            if not os.path.exists(os.path.join(src, "models", m.lower() + ".py")):
                bad(f"MMRec has no model {m}")
    else:
        bad(f"MMRec not found at {cfg['mmrec_root']} (set mmrec_root in config.yaml)")
        return finish()

    for ds, dcfg in cfg["datasets"].items():
        d = mmrec_dataset_dir(cfg, ds)
        try:
            y = mmrec_dataset_yaml(cfg, ds)
        except FileNotFoundError:
            bad(f"{ds}: no MMRec dataset yaml")
            continue
        inter_p = os.path.join(d, y["inter_file_name"])
        if not os.path.exists(inter_p):
            bad(f"{ds}: {inter_p} missing. Download MMRec's data (see README) into {d}")
            continue
        import pandas as pd
        inter = pd.read_csv(inter_p, sep="\t")
        n_items = inter[y["ITEM_ID_FIELD"]].max() + 1
        ok(f"{ds}: {inter[y['USER_ID_FIELD']].nunique():,} users, {n_items:,} items, {len(inter):,} interactions")
        for key in ["vision_feature_file", "text_feature_file"]:
            p = os.path.join(d, y[key])
            if not os.path.exists(p):
                bad(f"{ds}: {p} missing")
                continue
            shape = np.load(p, mmap_mode="r", allow_pickle=True).shape
            (ok if shape[0] == n_items else bad)(f"{ds}: {y[key]} shape {shape}")
        mp = os.path.join(d, "i_id_mapping.csv")
        print("OK      " if os.path.exists(mp) else "NOTE    ",
              f"{ds}: i_id_mapping.csv {'found' if os.path.exists(mp) else 'not found; the reconstructed mapping will be used'}")
        for k in ["census", "mapping_fallback"]:
            if not os.path.exists(dcfg[k]):
                bad(f"{ds}: {dcfg[k]} missing")
    finish()


def finish():
    print("\n" + ("ALL CHECKS PASSED" if not problems else f"{len(problems)} PROBLEM(S): fix these first"))
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
