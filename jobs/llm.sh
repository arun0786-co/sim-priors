#!/bin/bash
# llm arms on one 2080 ti (mujoco on the job's cpus). args go to run_llm.py.
# resumable: the same command again continues from <out>.state.json.
#SBATCH --job-name=sp_llm
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH --exclude=gnode042,gnode053
#SBATCH -c 4
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.out
set -uo pipefail
source /home2/arun0786/envs/research/bin/activate
export HF_HOME=/home2/arun0786/.cache/huggingface HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_OFFLINE=1
export PYTHONPATH=src PYTHONUNBUFFERED=1
echo "job $SLURM_JOB_ID on $(hostname), $(date), code $(cat CODE_COMMIT 2>/dev/null)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python scripts/run_llm.py --backend hf --resume "$@"
echo "exit $? done $(date)"
