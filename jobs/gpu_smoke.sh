#!/bin/bash
# fp16 finiteness, parse rate and round timing for both llms on one 2080 ti.
#SBATCH --job-name=sp_smoke
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH --exclude=gnode042,gnode053
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.out
set -uo pipefail
source /home2/arun0786/envs/research/bin/activate
export HF_HOME=/home2/arun0786/.cache/huggingface HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1
export PYTHONPATH=src PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname), $(date), code $(cat CODE_COMMIT 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python scripts/smoke_hf.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct
python scripts/smoke_hf.py --model unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit
echo "done $(date)"
