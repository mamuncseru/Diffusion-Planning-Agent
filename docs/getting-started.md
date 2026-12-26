# Getting Started

This page takes you from a fresh clone to a scored table of baselines in a few
minutes. Nothing here needs a GPU or a model download.

!!! warning "Work in progress"
    Phases 0–4 are done and their results are published. The LLM planner
    (Phase 5) is built and tested against an offline mock, but the real
    `Qwen2.5` run, the final benchmark (Phase 6) and the out-of-domain check
    (Phase 7) are still to come. See the [roadmap](roadmap.md).

---

## Requirements

- **Python 3.10 or later** (developed on 3.11).
- `numpy`, `pyyaml`, `matplotlib`, and `torch >= 2.2`. A CPU build of torch is
  enough: both learned planners have 824,724 parameters.
- `transformers` and `huggingface_hub` only if you want the real LLM arm.

## Install

```bash
git clone https://github.com/mamuncseru/Diffusion-Planning-Agent.git
cd Diffusion-Planning-Agent

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

!!! note "NumPy pin"
    `requirements.txt` pins `numpy<2` because some torch builds are compiled
    against NumPy 1.x, and then `torch.from_numpy` fails at runtime. If your
    torch was built against NumPy 2 you can relax the pin.

There is no package to install. The bench scripts and the tests put `src/` on
the path themselves. For your own scripts, set it once:

```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

---

## Step 1: Run the test suite

```bash
pytest
```

You should see **137 passed**. Two kinds of test matter more than the rest:

- `tests/test_contracts.py` parses the import graph of `src/dfp` and fails if any
  planner other than the oracle imports the solver. This is the
  [isolation contract](concepts.md#the-three-contracts).
- `tests/test_generator.py` checks that the three tiers really are the same
  task at three tightnesses, and that feasibility is nested between them.

## Step 2: Score the floors and the ceiling

```bash
python bench/run_baselines.py
```

This runs the random, myopic and oracle planners on 120 held-out test families,
4 samples per instance, and prints:

```text
tier     arm           valid   goal viol/plan    0-4    5-9  10-19    20+  excess
---------------------------------------------------------------------------------
easy     random         0.00   0.00     28.42   4.10   4.16   7.47  12.68       -
easy     myopic         0.70   0.98      0.89   0.26   0.22   0.26   0.15    2.76
easy     oracle*        1.00   1.00      0.00   0.00   0.00   0.00   0.00    0.00

medium   random         0.00   0.00     28.61   4.10   4.17   7.49  12.85       -
medium   myopic         0.13   0.44      6.34   0.60   1.30   3.10   1.34    0.85
medium   oracle*        1.00   1.00      0.00   0.00   0.00   0.00   0.00    0.00

hard     random         0.00   0.00     30.05   4.15   4.26   7.92  13.71       -
hard     myopic         0.01   0.04     17.68   2.15   3.95   7.16   4.42    0.00
hard     oracle*        1.00   1.00      0.00   0.00   0.00   0.00   0.00    0.00
```

How to read the columns:

| Column | Meaning |
| --- | --- |
| `valid` | The plan is feasible from start to end **and** meets the goal |
| `goal` | The goal is met, ignoring any infeasible actions along the way |
| `viol/plan` | Violations per plan. The walk skips an infeasible action and keeps going, so one early mistake does not hide later ones |
| `0-4` … `20+` | Violations per plan, split by **dependency span**: how far back the action that caused each violation sits |
| `excess` | Extra actions over the forced optimal length, valid plans only |

The oracle is marked `*` because it reads the true rules. It sets the ceiling
and never appears in a headline claim.

## Step 3: Check the environment's own evidence

```bash
python bench/validate_env.py
```

This is the Phase 0 check, written to `runs/env_validation.json`: the oracle
solves every instance, the myopic planner degrades as capacity tightens, and
first-violation spans reach out to 27–33 steps on a 40-step horizon, so the
span instrument has range to read.

---

## What next

- Walk through the whole pipeline in the [End-to-End Guide](end-to-end.md).
- Read [Concepts](concepts.md) for the domain, the contracts and the span metric.
- Jump straight to the [Results](results.md).
