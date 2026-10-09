"""Paths, config and MMRec data loading shared by all scripts."""
import hashlib
import json
import os

import numpy as np
import pandas as pd
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_cfg(path=None):
    path = path or os.path.join(REPO, "config.yaml")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for key in ("mmrec_root", "work_dir", "results_dir"):
        if not os.path.isabs(cfg[key]):
            cfg[key] = os.path.abspath(os.path.join(REPO, cfg[key]))
    for ds in cfg["datasets"].values():
        for k, v in ds.items():
            if isinstance(v, str) and not os.path.isabs(v):
                ds[k] = os.path.join(REPO, v)
    return cfg


def mmrec_src(cfg):
    return os.path.join(cfg["mmrec_root"], "src")


def mmrec_dataset_dir(cfg, dataset):
    return os.path.join(cfg["mmrec_root"], "data", dataset)


def mmrec_dataset_yaml(cfg, dataset):
    with open(os.path.join(mmrec_src(cfg), "configs", "dataset", f"{dataset}.yaml")) as f:
        return yaml.safe_load(f)


def load_inter(cfg, dataset):
    """MMRec interactions with split label: columns userID, itemID, x_label (0 train, 1 valid, 2 test)."""
    y = mmrec_dataset_yaml(cfg, dataset)
    df = pd.read_csv(os.path.join(mmrec_dataset_dir(cfg, dataset), y["inter_file_name"]), sep="\t")
    return df[[y["USER_ID_FIELD"], y["ITEM_ID_FIELD"], "x_label"]].rename(
        columns={y["USER_ID_FIELD"]: "userID", y["ITEM_ID_FIELD"]: "itemID"})


def load_features(cfg, dataset):
    y = mmrec_dataset_yaml(cfg, dataset)
    d = mmrec_dataset_dir(cfg, dataset)
    img = np.load(os.path.join(d, y["vision_feature_file"]), allow_pickle=True).astype(np.float32)
    txt = np.load(os.path.join(d, y["text_feature_file"]), allow_pickle=True).astype(np.float32)
    return img, txt, y["vision_feature_file"], y["text_feature_file"]


def work(cfg, *parts):
    p = os.path.join(cfg["work_dir"], *parts)
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p


def items_meta_path(cfg, dataset):
    return work(cfg, dataset, "items_meta.csv")


def mask_path(cfg, dataset, modality, mask_type, rate, seed):
    rate_s = "nat" if rate == "nat" else f"{float(rate):.2f}"
    return work(cfg, dataset, "masks", f"{modality}_{mask_type}_r{rate_s}_s{seed}.npy")


def job_id(job):
    """Stable, readable id for a run."""
    keys = ["stage", "dataset", "model", "modality", "mask_type", "rate", "mask_seed", "imputer", "train_seed"]
    parts = [str(job.get(k, "")) for k in keys]
    h = hashlib.md5(json.dumps(job.get("hparams", {}), sort_keys=True).encode()).hexdigest()[:6]
    return "__".join(p for p in parts if p not in ("", "nan", "None")) + f"__h{h}"


def run_dir(cfg, jid):
    return os.path.join(cfg["results_dir"], "runs", jid)
