#!/usr/bin/env python3
"""Train and evaluate ONE configuration with MMRec (called by run_grid.py; can also be run by hand).

What it does
  1. (multimodal models) loads MMRec's image/text features, applies the job's mask and imputer to one modality,
     and writes the imputed matrix into a private per-run copy of the dataset folder
     (<mmrec_root>/data/_mmx_tmp/<job_id>/<dataset>/, deleted afterwards), so no model can reuse a feature
     graph cached by another run.
  2. trains the model with MMRec's own trainer and early stopping (validation Recall@20, patience 20),
     with hyperparameters fixed to the job's values.
  3. saves the test top-K lists of the best-validation epoch, plus MMRec's own metrics, to results/runs/<job_id>/.

MMRec itself is not modified. The top-K lists are captured by wrapping the trainer's evaluator.

  python run_one.py --job results/jobs/some_job.json [--gpu 0] [--smoke]
"""
import argparse
import json
import os
import shutil
import sys
import time
import traceback

import numpy as np
import scipy.sparse as sp

from mmx.common import load_cfg, load_features, mask_path, mmrec_dataset_dir, mmrec_src, run_dir, work
from mmx.impute import impute


def make_run_dataset(cfg, ds, jid):
    """Private per-run copy (symlinks) of the MMRec dataset folder, WITHOUT cached feature graphs.

    Some MMRec models (e.g. FREEDOM) build an item-item graph from the features once and cache it as a .pt file in
    the dataset folder; later runs silently reload that cache instead of using their own (masked) features.
    Giving every run its own folder makes each run build its graph from its own features.
    """
    src_dir = mmrec_dataset_dir(cfg, ds)
    root = os.path.join(cfg["mmrec_root"], "data", "_mmx_tmp", jid)
    shutil.rmtree(root, ignore_errors=True)
    d = os.path.join(root, ds)
    os.makedirs(d)
    for f in os.listdir(src_dir):
        p = os.path.join(src_dir, f)
        if os.path.isfile(p) and not f.endswith(".pt"):
            os.symlink(os.path.abspath(p), os.path.join(d, f))
    return root, d


def prepare_features(cfg, job, jid):
    """Returns (config overrides, imputation info, per-run data root to delete afterwards)."""
    ds = job["dataset"]
    root, d = make_run_dataset(cfg, ds, jid)
    overrides = {"data_path": root + os.sep}
    if job["modality"] in ("", "none", None):
        return overrides, {}, root
    img, txt, vfile, tfile = load_features(cfg, ds)
    rate = "nat" if job["rate"] == "nat" else float(job["rate"])
    mask = np.load(mask_path(cfg, ds, job["modality"], job["mask_type"], rate, int(job["mask_seed"])))
    graph = None
    if job["imputer"] in ("multihop", "neigh_mean"):
        graph = (sp.load_npz(work(cfg, ds, "graph_A.npz")), sp.load_npz(work(cfg, ds, "graph_Anorm.npz")))
    X = txt if job["modality"] == "text" else img
    Y, info = impute(X, mask, job["imputer"], graph, cfg["imputer_params"]["layers"])
    fname = tfile if job["modality"] == "text" else vfile
    os.remove(os.path.join(d, fname))  # replace the symlink to the original features with the imputed matrix
    np.save(os.path.join(d, fname), Y)
    info["mask_rate"] = float(mask.mean())
    info["feature_checksum"] = float(np.abs(Y).sum())
    return overrides, info, root


def train(cfg, job, overrides, gpu, smoke):
    src = mmrec_src(cfg)
    os.chdir(src)
    sys.path.insert(0, src)
    import torch  # noqa: F401
    from utils.configurator import Config
    from utils.dataset import RecDataset
    from utils.dataloader import TrainDataLoader, EvalDataLoader
    from utils.logger import init_logger
    from utils.utils import init_seed, get_model
    from common.trainer import Trainer

    config_dict = {"gpu_id": gpu, "seed": int(job["train_seed"]), "save_recommended_topk": False,
                   "topk": sorted(set([5, 10, 20, int(cfg["topk_save"])]))}
    config_dict.update(job.get("hparams", {}))
    config_dict.update(overrides)
    if smoke:
        config_dict["epochs"] = 2
    config = Config(job["model"], job["dataset"], config_dict)
    for name in config["hyper_parameters"]:  # MMRec treats these as grids; force single values
        v = config[name]
        if isinstance(v, list):
            if len(v) != 1:
                raise ValueError(f"hyperparameter {name} has several values {v}; tuned values are missing for this job")
            config[name] = v[0]
    init_logger(config)

    dataset = RecDataset(config)
    train_ds, valid_ds, test_ds = dataset.split()
    train_data = TrainDataLoader(config, train_ds, batch_size=config["train_batch_size"], shuffle=True)
    valid_data = EvalDataLoader(config, valid_ds, additional_dataset=train_ds, batch_size=config["eval_batch_size"])
    test_data = EvalDataLoader(config, test_ds, additional_dataset=train_ds, batch_size=config["eval_batch_size"])

    init_seed(config["seed"])
    train_data.pretrain_setup()
    model = get_model(config["model"])(config, train_data).to(config["device"])

    class CaptureTrainer(Trainer):
        """Keeps the test top-K lists of the epoch with the best validation score."""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.best_topk, self.n_epochs, self.best_epoch = None, 0, -1
            orig = self.evaluator.evaluate

            def capture(batch_matrix_list, eval_data, is_test=False, idx=0):
                self._last = torch.cat(batch_matrix_list, dim=0).cpu().numpy()
                return orig(batch_matrix_list, eval_data, is_test=is_test, idx=idx)
            self.evaluator.evaluate = capture

        def _valid_epoch(self, eval_data):
            score, result = super()._valid_epoch(eval_data)
            if eval_data is test_data:
                self.n_epochs += 1
                if self.cur_step == 0:  # this epoch just set a new best validation score
                    self.best_topk = self._last.copy()
                    self.best_epoch = self.n_epochs
            return score, result

    trainer = CaptureTrainer(config, model)
    t0 = time.time()
    best_valid_score, best_valid, best_test = trainer.fit(train_data, valid_data=valid_data, test_data=test_data,
                                                          saved=False)
    users = test_data.get_eval_users().numpy()
    return {"best_valid": best_valid, "best_test": best_test, "train_seconds": time.time() - t0,
            "epochs_run": trainer.n_epochs, "best_epoch": trainer.best_epoch,
            "device": str(config["device"])}, users, trainer.best_topk


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", required=True, help="json file with one job (written by make_jobs.py)")
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--smoke", action="store_true", help="2 epochs only, to test the pipeline")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    with open(args.job) as f:
        job = json.load(f)
    jid = job["job_id"]
    out = run_dir(cfg, jid) + ("_smoke" if args.smoke else "")
    os.makedirs(out, exist_ok=True)
    tmp = None
    try:
        overrides, info, tmp = prepare_features(cfg, job, jid)
        res, users, topk = train(cfg, job, overrides, args.gpu, args.smoke)
        if topk is None:
            raise RuntimeError("no best epoch captured (training produced no valid evaluation)")
        keep = topk[:, :int(cfg["topk_save"])]
        keep = keep.astype(np.uint16 if keep.max() < 65535 else np.int32)  # compact: hundreds of runs add up
        np.savez_compressed(os.path.join(out, "topk.npz"), users=users.astype(np.int32), topk=keep)
        res.update(job=job, impute_info=info, status="done")
        with open(os.path.join(out, "result.json"), "w") as f:
            json.dump(res, f, indent=2, default=float)
        print(f"DONE {jid}: test {res['best_test']}  ({res['train_seconds']:.0f}s, {res['epochs_run']} epochs)")
    except Exception:
        with open(os.path.join(out, "error.txt"), "w") as f:
            f.write(traceback.format_exc())
        print(f"FAILED {jid}; see {out}/error.txt")
        raise
    finally:
        if tmp and os.path.isdir(tmp):
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
