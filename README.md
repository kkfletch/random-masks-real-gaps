# Random Masks, Real Gaps

Code, census outputs, masks and results for the ECIR 2027 short paper *Random Masks, Real Gaps: Re-evaluating
Missing-Modality Recommendation under Real Missingness* (Nirmit Raj Dholakia, Navkar Uttamchand Jain, Esi Adeborna, Jehoshaphat Abaya and Kenneth Fletcher). Citation at the end.

Missing-modality recommenders are usually evaluated by deleting item text or images uniformly at random. This
repository:

* measures which items lack text in three Amazon catalogs, and what predicts it (the census);
* builds **realistic** masks fitted to that mechanism, rate-matched to **random** masks, plus the **real** mask (the
items that truly lack a description);
* re-runs FREEDOM, LGMRec and LightGCN under all of them with three imputers (612 masked runs), using the unmodified
[MMRec](https://github.com/enoche/MMRec) toolbox.

## Check the paper's numbers in one minute (no GPU, no data download)

Every number, table and figure in the paper is computed from the files in `results/` and `precomputed/`.

```bash
pip install -r requirements.txt
python census/paper\_census\_stats.py                             # Sect. 3 statistics -> precomputed/census\_stats.json
python fig\_census.py                                            # Fig. 1, from precomputed/census\_\*
python paper\_assets.py --results results --out results/paper   # Fig. 2, Table 1, every statistic cited in Sect. 5
```

The Sect. 3 neighbor statistics need the raw Amazon ratings. Their outputs are in `precomputed/census\_logs/`, and
`census/neighbor\_missingness.py` reproduces them from the raw ratings.

`results/paper/stats.json` holds every statistic cited in Sect. 5, including the sign tests, the counterfactual
exposure ratios and the zero-imputation artifact.

## What is in the repository

|Path|Contents|Paper|
|-|-|-|
|`census/`|Census scripts: item tables from raw Amazon metadata (`census.py`), Sect. 3 statistics, image-URL check, neighbor missingness|Sect. 3|
|`precomputed/census\_\*`|Census outputs for 2014 Baby, 2014 Sports and 2023 Baby|Sect. 3, Fig. 1|
|`precomputed/\*\_census\_items.csv.gz`|Per-item covariates and missing-text indicators for the benchmark items (2014 Baby and Sports: MMRec items; 2023 Baby: our 5-core)|Sect. 3-4|
|`precomputed/census\_stats.json`, `precomputed/census\_logs/`|Sect. 3 statistics (from `census/paper\_census\_stats.py`) and neighbor-missingness logs|Sect. 3|
|`precomputed/\*\_i\_id\_mapping\_reconstructed.csv`|ASIN to MMRec item-id mapping|Sect. 4|
|`work/<dataset>/masks/`|All 102 masks (51 per dataset), one boolean `.npy` per mask, indexed by MMRec item id|Sect. 4|
|`work/<dataset>/mask\_diagnostics.csv`|Size and head/tail composition of every mask|Sect. 4|
|`results/metrics.csv`|Accuracy and exposure metrics of all 612 masked runs|Sect. 5|
|`results/unmasked\_metrics.csv`, `results/exposure\_reference.csv`|Unmasked runs (3 training seeds) and LightGCN exposure of each mask|Sect. 5|
|`results/reproduction.csv`, `results/tuned\_hparams.yaml`|Reproduction check against published numbers; tuned hyperparameters|Sect. 4|
|`results/analysis/`|Aggregated cells, rankings, pairwise flips, exposure, mask comparisons (output of `analyze.py`)|Sect. 5|
|`mmx/`|Library: masks, imputers, metrics (definitions in `mmx/metrics.py`)|Sect. 4|
|`prepare.py`, `make\_jobs.py`, `run\_grid.py`, `run\_one.py`, `select\_hparams.py`, `evaluate.py`, `analyze.py`|The pipeline, in order|-|
|`slurm/grid.sbatch`|SLURM array script (one task per GPU)|-|
|`tests/e2e\_offline.py`|End-to-end test of everything except MMRec training, on synthetic data|-|

Mask files are named `<modality>\_<type>\_r<rate>\_s<seed>.npy`. The types are:

* `random`: uniform, at rates 0.2, 0.4 and 0.6.
* `realistic`: drawn from the fitted propensity, rate-matched to `random`.
* `natural`: the real missing-description items, saved as `text\_natural\_rnat\_s0.npy`.
* `random\_natrate`: random masks of the same size as `natural`.

`True` means the modality is removed for that item in training, validation and test.

Per-run top-K lists (`results/runs/`) are not included because of their size; `evaluate.py` recomputes
`results/metrics.csv` from them.

## Full re-run

**1. Setup.**

```bash
conda create -n mmx python=3.10 -y \&\& conda activate mmx
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu121      # match your CUDA version
git clone https://github.com/enoche/MMRec ../MMRec \&\& (cd ../MMRec \&\& git checkout c68ee7c)
# Download MMRec's preprocessed Baby and Sports data (link in ../MMRec/data/README.md) into ../MMRec/data/{baby,sports}/
python check\_setup.py
```

MMRec needs `numpy<1.24` and `scipy<=1.10`; `requirements.txt` pins them.

**2. Masks and imputation graph** (CPU, about 1 minute per dataset). Seeds are fixed, so this regenerates the released masks.

```bash
python prepare.py --dataset baby \&\& python prepare.py --dataset sports
```

**3. Tuning and reproduction check** (30 unmasked runs).

```bash
python make\_jobs.py --stage tune \&\& python run\_grid.py --stage tune --gpu 0
python select\_hparams.py          # -> results/tuned\_hparams.yaml, results/reproduction.csv
```

**4. Main grid and noise floor** (612 + 12 runs; about 8 minutes per run on an A100).

```bash
python make\_jobs.py --stage main \&\& python make\_jobs.py --stage ref
python run\_grid.py --stage main --shard 0 --num\_shards 4 --gpu 0     # one command per GPU; resumable
python run\_grid.py --stage ref --gpu 0
```

On SLURM, use `sbatch --array=0-7 --export=ALL,STAGE=main slurm/grid.sbatch`. Edit the `#SBATCH` lines for your
cluster first.

**5. Metrics and analysis** (CPU, minutes).

```bash
python evaluate.py \&\& python analyze.py \&\& python paper\_assets.py --results results --out results/paper
```

## Design notes

* **Data.** MMRec's Amazon Baby and Sports (2014 release, 5-core, per-user random 80/10/10 split; 4,096-d image and
384-d text features, the text features encoding each item's title, description, categories and brand). 2023 Baby
is used for the census only. Raw Amazon data and MMRec features are not redistributed; `precomputed/` holds
only per-item indicators and covariates derived from the public metadata.
* **Realistic masks.** We fit a logistic model of the real missing-description indicator on these item properties:

  * popularity: number of ratings in the full catalog and number of interactions in the 5-core benchmark;
  * listing age;
  * price and whether the price is missing;
  * average rating;
  * category.

  Its intercept is calibrated so the propensities sum to the target count. Items are then drawn without
replacement in proportion to the propensity.

* **What a mask removes.** A mask deletes an item's whole feature vector for the modality, so a text-masked item has
no title, description, categories or brand either. The real mask therefore simulates the items that lack a
description having no text at all.
* **Imputers.** Zeros, the global mean, and multi-hop feature propagation (Malitesta et al., TKDE 2026). Propagation
runs over the top-20 co-interaction graph of the training split for 20 iterations, and observed rows are reset
after each iteration.
* **Training.** Hyperparameters are tuned once per dataset and model on unmasked data (validation Recall@20), then
fixed. Everything else uses MMRec defaults: seed 999, early stopping on validation Recall@20, patience 20.
* **Per-run data folders.** MMRec's FREEDOM caches its item-feature graph (`mm\_adj\_freedomdsp\_\*.pt`) in the dataset
folder. Without isolation, masked runs would silently reuse the unmasked graph. `run\_one.py` therefore gives each
run a private copy of the data folder without cached `.pt` files.
* **Zero imputation and FREEDOM.** All-zero vectors make cosine similarity NaN, and `torch.topk` ranks NaN first. As a
result, FREEDOM with zero imputation links every item to masked items (Sect. 5.2), so we exclude this combination
from Table 1.

## License

MIT for the code. The Amazon review data and MMRec features are subject to their original terms.

## Citation

```bibtex
@inproceedings{dholakia2027randommasks,
  author    = {Dholakia, Nirmit Raj and Jain, Navkar Uttamchand and Adeborna, Esi and Abaya, Jehoshaphat and Fletcher, Kenneth},
  title     = {Random Masks, Real Gaps: Re-evaluating Missing-Modality Recommendation under Real Missingness},
  booktitle = {Advances in Information Retrieval: 49th European Conference on Information Retrieval, ECIR 2027},
  series    = {Lecture Notes in Computer Science},
  publisher = {Springer},
  year      = {2027}
}
```

