#!/bin/bash
#SBATCH --job-name=dfp-diag
#SBATCH --partition=gpu
# nedc_012's A40s are usually busy with the sibling projects' jobs. This model
# is 825K parameters; an RTX 2080 runs it comfortably and leaves the A40s free.
#SBATCH --nodelist=nedc_011
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --output=bench/diag_%j.log
set -e
cd "$SLURM_SUBMIT_DIR"
PY=/data/isip/tools/linux_x64/common/anaconda3/conda/envs/nedc_03.11_pyt_2.8/bin/python3
export OMP_NUM_THREADS=8
echo "node=$(hostname) date=$(date)"
$PY -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
$PY bench/diagnose_diffusion.py "$@"
