#!/bin/bash
# cma-es tuning on natural (frozen pick), then random, cma and tuned cma, 20 seeds.
# extra args go to run_baselines.py (e.g. --budget 100: the first 100 calls are
# the same as in a 500-call run, since budget only stops the search).
#SBATCH --job-name=sp_base
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --exclude=gnode042,gnode053
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.out
set -uo pipefail
source /home2/arun0786/envs/research/bin/activate
export PYTHONPATH=src PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname), $(date), code $(cat CODE_COMMIT 2>/dev/null)"
w=${SLURM_CPUS_PER_TASK:-4}
# the tuning pick is frozen once made: reuse it if it exists
[ -f results/cma_tune.json ] || python scripts/tune_cma.py --workers $w --out results/cma_tune.json
python scripts/run_baselines.py --seeds 20 --budget 500 --workers $w --tuned results/cma_tune.json \
  --out results/baselines_20seeds.json "$@"
echo "exit $? done $(date)"
