#!/usr/bin/env python3
"""Step 3/5. Run all jobs of a stage, resumably. Each job runs in its own process (run_one.py).

Split the work across GPUs with shards; run each shard in its own terminal / tmux window / cluster job:
  python run_grid.py --stage main --shard 0 --num_shards 4 --gpu 0
  python run_grid.py --stage main --shard 1 --num_shards 4 --gpu 1   ... etc.
Two shards can share one GPU if memory allows (these models are small).

Finished jobs (results/runs/<job_id>/result.json exists) are skipped, so the same command can be re-run after a
crash or to retry failures. --smoke runs 2 epochs of the first N jobs to test the whole pipeline.
"""
import argparse
import os
import subprocess
import sys
import time

import pandas as pd

from mmx.common import REPO, load_cfg, run_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["tune", "ref", "main"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--max_priority", type=int, default=99, help="only run jobs with priority <= this")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--smoke", type=int, default=0, help="run the first N jobs for 2 epochs each, then stop")
    ap.add_argument("--timeout_hours", type=float, default=12)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_cfg(args.config)

    jobs = pd.read_csv(os.path.join(cfg["results_dir"], "jobs", f"{args.stage}.csv"))
    jobs = jobs[jobs.priority <= args.max_priority]
    if args.datasets:
        jobs = jobs[jobs.dataset.isin(args.datasets)]
    if args.models:
        jobs = jobs[jobs.model.isin(args.models)]
    jobs = jobs.reset_index(drop=True)
    mine = jobs[jobs.index % args.num_shards == args.shard]
    if args.smoke:
        mine = mine.head(args.smoke)
    todo = [r for _, r in mine.iterrows()
            if args.smoke or not os.path.exists(os.path.join(run_dir(cfg, r.job_id), "result.json"))]
    print(f"stage {args.stage}: {len(jobs)} jobs, shard {args.shard}/{args.num_shards} has {len(mine)}, "
          f"{len(todo)} to run on GPU {args.gpu}")
    if args.dry_run:
        for r in todo[:20]:
            print("  ", r.job_id)
        return

    durations, failures = [], []
    for i, r in enumerate(todo):
        out = run_dir(cfg, r.job_id) + ("_smoke" if args.smoke else "")
        os.makedirs(out, exist_ok=True)
        cmd = [sys.executable, os.path.join(REPO, "run_one.py"), "--job", r.json, "--gpu", str(args.gpu)]
        if args.smoke:
            cmd.append("--smoke")
        if args.config:
            cmd += ["--config", args.config]
        t0 = time.time()
        with open(os.path.join(out, "log.txt"), "w") as log:
            try:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO,
                                    timeout=args.timeout_hours * 3600).returncode
            except subprocess.TimeoutExpired:
                rc = -9
        dt = time.time() - t0
        durations.append(dt)
        if rc != 0:
            failures.append(r.job_id)
        eta_h = (sum(durations) / len(durations)) * (len(todo) - i - 1) / 3600
        print(f"[{i + 1}/{len(todo)}] {'OK  ' if rc == 0 else 'FAIL'} {r.job_id}  {dt / 60:.1f} min  "
              f"(ETA for this shard: {eta_h:.1f} h)", flush=True)
    print(f"\nfinished: {len(todo) - len(failures)} ok, {len(failures)} failed")
    for f in failures:
        print("  failed:", f, "->", os.path.join(run_dir(cfg, f), "log.txt"))


if __name__ == "__main__":
    main()
