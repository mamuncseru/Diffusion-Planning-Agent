#!/bin/bash
#SBATCH --job-name=dfp-ar
#SBATCH --partition=gpu
#SBATCH --nodelist=nedc_012
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=bench/ar_%j.log
set -e
cd "$SLURM_SUBMIT_DIR"
PY=/data/isip/tools/linux_x64/common/anaconda3/conda/envs/nedc_03.11_pyt_2.8/bin/python3
export OMP_NUM_THREADS=8
echo "node=$(hostname) date=$(date)"
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
$PY bench/train_ar.py "$@"
