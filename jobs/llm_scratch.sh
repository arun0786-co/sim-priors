#!/bin/bash
# llm arms with the model downloaded to node-local /scratch (home is too full
# for the 7B). first arg: model repo; the rest go to run_llm.py. runs the fp16
# smoke check first, removes its own scratch folder at the end. GEN_BATCH (default 4)
# sets prompts per generate call: at 16 the 7B prefill ran out of memory (job 118107).
#SBATCH --job-name=sp_llm7
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH --exclude=gnode042,gnode053
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.out
set -uo pipefail
model=$1; shift
source /home2/arun0786/envs/research/bin/activate
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 PYTHONPATH=src PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gb=${GEN_BATCH:-4}
export HF_HOME=/scratch/arun0786/hf_$SLURM_JOB_ID
mkdir -p "$HF_HOME"
trap 'rm -rf "$HF_HOME"' EXIT
echo "job $SLURM_JOB_ID on $(hostname), $(date), code $(cat CODE_COMMIT 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /scratch | tail -1
python -c "
import time; from huggingface_hub import snapshot_download
t = time.time(); print(snapshot_download('$model', token=False), f'{time.time() - t:.0f}s', flush=True)" || exit 1
export HF_HUB_OFFLINE=1
python scripts/smoke_hf.py --model "$model" --gen-batch $gb --n $((gb * 4)) || exit 1
python scripts/run_llm.py --backend hf --model "$model" --gen-batch $gb --resume "$@"
echo "exit $? done $(date)"
