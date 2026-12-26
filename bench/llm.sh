#!/bin/bash
#SBATCH --job-name=dfp-llm
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=bench/llm_%j.log
set -e
cd "$SLURM_SUBMIT_DIR"
PY=/data/isip/tools/linux_x64/common/anaconda3/conda/envs/nedc_03.11_pyt_2.8/bin/python3
export OMP_NUM_THREADS=8
# Compute nodes have no outbound network; the backend resolves repo ids to
# cached snapshot directories, and these make transformers refuse to try.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "node=$(hostname) gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
$PY bench/run_llm.py "$@"
