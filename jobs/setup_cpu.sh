#!/bin/bash
# one-off: add bitsandbytes to the shared env and download the two llms (cpu job).
#SBATCH --job-name=sp_setup
#SBATCH --account=research
#SBATCH --partition=u22
#SBATCH --exclude=gnode042,gnode053
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.out
set -uo pipefail
source /home2/arun0786/envs/research/bin/activate
export HF_HOME=/home2/arun0786/.cache/huggingface
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
echo "job $SLURM_JOB_ID on $(hostname), $(date)"
df -h /home2/arun0786 | tail -1
python -c "import bitsandbytes" 2>/dev/null && echo "bitsandbytes present" || \
  ~/bin/uv pip install --python /home2/arun0786/envs/research/bin/python \
    -c /home2/arun0786/envs/research/torch-constraints.txt bitsandbytes
python -c "import bitsandbytes, torch; print('bnb', bitsandbytes.__version__, 'torch', torch.__version__)"
python - <<'PY'
import time
from huggingface_hub import snapshot_download
for r in ["Qwen/Qwen2.5-Coder-1.5B-Instruct", "unsloth/Qwen2.5-Coder-7B-Instruct-bnb-4bit"]:
    t = time.time()
    p = snapshot_download(r, token=False)
    print(r, p, f"{time.time() - t:.0f}s", flush=True)
PY
du -sh $HF_HOME/hub/models--Qwen--Qwen2.5-Coder-1.5B-Instruct $HF_HOME/hub/models--unsloth--Qwen2.5-Coder-7B-Instruct-bnb-4bit
df -h /home2/arun0786 | tail -1
echo "done $(date)"
