# Running on a GPU cluster

The planners are small enough to train on a CPU, but a single GPU cuts
`benchmark.py` to about 10 minutes, and the real LLM arm needs one. The `bench/`
directory ships Slurm wrappers for every stage.

## The wrappers

| Wrapper | Runs | Log |
| --- | --- | --- |
| `bench/train_ar.sh` | `train_ar.py` | `bench/ar_<jobid>.log` |
| `bench/benchmark.sh` | `benchmark.py` | `bench/bench_<jobid>.log` |
| `bench/sweep_decode.sh` | `sweep_decode.py` | `bench/sweep_<jobid>.log` |
| `bench/diagnose.sh` | `diagnose_diffusion.py` | `bench/diag_<jobid>.log` |
| `bench/ablate.sh` | `ablate_order.py` | `bench/ablate_<jobid>.log` |
| `bench/llm.sh` | `run_llm.py` | `bench/llm_<jobid>.log` |

Each one forwards its arguments to the Python script:

```bash
sbatch bench/benchmark.sh --steps 20000
sbatch bench/llm.sh --backend hf --model Qwen/Qwen2.5-7B-Instruct
```

## Adapting them to your cluster

The wrappers were written for the cluster this project was developed on. Before
submitting, edit three things in each:

1. **`#SBATCH --partition` and `--nodelist`.** Use your own partition names, and
   remove `--nodelist` unless you need a specific node.
2. **`PY=`.** Each wrapper points at an absolute Python path. Replace it with your
   environment's interpreter, or with `python3` if the job inherits your
   activated environment.
3. **Offline flags.** `llm.sh` sets `HF_HUB_OFFLINE=1` because the original
   compute nodes have no outbound network. The `hf` backend resolves model ids to
   locally cached snapshots, so download the model on a login node first:

    ```bash
    huggingface-cli download Qwen/Qwen2.5-7B-Instruct
    ```

## `scripts/env.sh`

```bash
source scripts/env.sh
```

It sets `PYTHONPATH` to `src/`, points `DFP_PYTHON` at a torch build with a
matching NumPy, and prints the torch, NumPy and CUDA versions. The interpreter
path is site-specific; change `DFP_PYTHON` to yours.

## Device selection

Every training and evaluation script accepts `--device` (default `auto`: CUDA if
available, otherwise CPU). Results are seeded, so CPU and GPU runs agree up to
floating-point nondeterminism in the GPU kernels.
