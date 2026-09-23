#!/bin/bash
# Environment for training runs.
#
# The cluster default (nedc_03.11) carries torch 2.2 compiled against NumPy 1.x
# alongside NumPy 2.4. Pure torch and pure NumPy both work there; the bridge
# between them does not, so `torch.from_numpy` raises "Numpy is not available".
# The test suite is written to run there anyway -- conversions fall back to
# Python lists -- but training runs use the environment below, which has a
# matched pair and a CUDA 12.8 build for the A40s.
#
#   source scripts/env.sh
#   python3 bench/benchmark.py --help
export DFP_PYTHON=/data/isip/tools/linux_x64/common/anaconda3/conda/envs/nedc_03.11_pyt_2.8/bin/python3
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/src:$PYTHONPATH"
alias dfp-python="$DFP_PYTHON"
"$DFP_PYTHON" -c "import torch, numpy; print('torch', torch.__version__, '| numpy', numpy.__version__, '| cuda', torch.cuda.is_available())"
