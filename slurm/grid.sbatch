#!/bin/bash
# Run one stage of the grid on SLURM: one array task per GPU, PER_GPU jobs sharing each GPU.
#
#   mkdir -p slurm_logs
#   sbatch --array=0-7 --export=ALL,STAGE=tune slurm/grid.sbatch                   # Step 3 (30 runs)
#   sbatch --array=0-7 --export=ALL,STAGE=main,DATASETS=baby,MAX_PRIORITY=1 slurm/grid.sbatch   # go/no-go set
#   sbatch --array=0-7 --export=ALL,STAGE=main slurm/grid.sbatch                   # everything else
#   sbatch --array=0-1 --export=ALL,STAGE=ref slurm/grid.sbatch
#
# Finished jobs are skipped, so resubmitting the same command resumes. Do not run two submissions of the
# SAME stage at the same time (they could pick the same job). Edit the #SBATCH lines to match your cluster.
#SBATCH --job-name=mmx
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out

set -euo pipefail
STAGE=${STAGE:?set STAGE=tune|ref|main}
PER_GPU=${PER_GPU:-3}                    # concurrent jobs per A100 (the models use a few GB each)
N_TASKS=${N_TASKS:-$SLURM_ARRAY_TASK_COUNT}
FILTERS=""
[ -n "${DATASETS:-}" ] && FILTERS="$FILTERS --datasets $DATASETS"
[ -n "${MAX_PRIORITY:-}" ] && FILTERS="$FILTERS --max_priority $MAX_PRIORITY"

# activate the environment (edit to match your setup)
source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate mmx
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2   # avoid CPU oversubscription with several jobs per GPU

TOTAL=$((N_TASKS * PER_GPU))
for j in $(seq 0 $((PER_GPU - 1))); do
  SHARD=$((SLURM_ARRAY_TASK_ID * PER_GPU + j))
  python run_grid.py --stage "$STAGE" --shard "$SHARD" --num_shards "$TOTAL" --gpu 0 $FILTERS \
      > "slurm_logs/${STAGE}_shard${SHARD}.log" 2>&1 &
done
wait
echo "array task $SLURM_ARRAY_TASK_ID done"
