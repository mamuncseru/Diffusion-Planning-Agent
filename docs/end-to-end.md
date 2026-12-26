# End-to-End Guide

The experiment runs as a pipeline. Each stage writes a JSON report to `runs/`,
and every number on the [results page](results.md) comes from one of those
files. The reports are committed, so you can check every quoted number without
rerunning anything.

```mermaid
flowchart LR
  A["validate_env.py<br/>Phase 0"] --> B["run_baselines.py<br/>Phase 1 floors"]
  B --> C["train_ar.py<br/>Phase 2 baseline"]
  C --> D["benchmark.py<br/>Phases 3–4, both arms"]
  D --> E["sweep_decode.py<br/>tuning on val"]
  E --> F["diagnose_diffusion.py<br/>Phase 3b"]
  E --> G["ablate_order.py<br/>Phase 3b"]
  D -.-> H["run_llm.py<br/>Phase 5, WIP"]
```

| Stage | Script | Output | Needs |
| --- | --- | --- | --- |
| Environment check | `bench/validate_env.py` | `runs/env_validation.json` | CPU, seconds |
| Floors and ceiling | `bench/run_baselines.py` | `runs/baselines.json` | CPU, seconds |
| Autoregressive baseline | `bench/train_ar.py` | `runs/ar.json`, `runs/ar.pt` | CPU ok, GPU faster |
| Both arms, open and closed loop | `bench/benchmark.py` | `runs/benchmark.json`, `runs/{ar,diffusion}.pt` | about 10 min on one GPU |
| Decoding sweep | `bench/sweep_decode.py` | `runs/sweep_decode.json`, `runs/sweep_budget.json` | checkpoints |
| Denoiser diagnostic | `bench/diagnose_diffusion.py` | `runs/diagnose.json` | checkpoints |
| Decode-order ablation | `bench/ablate_order.py` | `runs/ablate_order*.json` | checkpoints |
| LLM arm | `bench/run_llm.py` | `runs/llm.json` | mock: CPU; `hf`: GPU |

Checkpoints (`*.pt`) are not committed. Re-create them with `benchmark.py`.

---

## 1. Validate the environment

An environment built to measure long-range coherence has to be shown to contain
some before anything is trained on it.

```bash
python bench/validate_env.py --n 200 --samples 5
```

It checks three things: the oracle solves 1.00 at every tier, the myopic planner
falls as capacity tightens (0.75 → 0.17 → 0.01), and first-violation spans have
range rather than always being 1.

## 2. Fix the floors before any model exists

```bash
python bench/run_baselines.py --n 120 --samples 4
```

A baseline chosen after seeing the model's numbers is not a baseline, so these
are fixed first.

## 3. Train the baseline first

```bash
python bench/train_ar.py --steps 6000
```

The autoregressive arm is trained *before* the diffusion arm, deliberately. That
removes the temptation to tune diffusion against a weak control. It came out
strong: 0.96–0.98 validity once tuned.

## 4. Train and evaluate both arms at a matched budget

```bash
python bench/benchmark.py \
  --steps 20000 --d-model 128 --n-layers 4 \
  --diffusion-steps 5 10 20 40 \
  --p-fail 0.05 --deposit-bonus 3 --max-replans 8 --closed-loop-T 20
```

One script, one corpus, one optimiser configuration, two loss functions. The
arms cannot drift apart on data, capacity or schedule because there is nowhere
for them to drift. It runs two evaluations:

- **Open loop** on deterministic test families: is the plan valid exactly as
  emitted? This is where global coherence is measured, with no replanning and
  no dice.
- **Closed loop** on stochastic families (`p_fail = 0.05`), with and without
  replanning. Crafts can fail, consuming their inputs and producing nothing.

On a Slurm cluster, `bench/benchmark.sh` wraps the same command. See the
[cluster guide](guides/cluster.md).

## 5. Tune decoding on validation, for both arms

```bash
python bench/sweep_decode.py
```

A comparison where one arm's decoding is tuned and the other's is left at a
default is not a comparison. Both arms are swept over temperature on the
**validation** families, and the diffusion arm also over the Gumbel noise on its
confidence ordering. Then `T` is swept and reported as a curve, not collapsed to
its best value.

## 6. Find out why the diffusion arm loses

```bash
python bench/diagnose_diffusion.py      # undertrained, or a hard task?
python bench/ablate_order.py            # the model, or the decode order?
python bench/ablate_order.py --ar-temperature 1.0 \
  --diffusion-temperature 1.0 --gumbel 0.5 --out runs/ablate_order_tuned.json
```

[Tutorial 04](tutorials/decode-order.md) walks through both and how to read them.

## 7. The LLM arm (in progress)

```bash
python bench/run_llm.py --backend mock               # offline, CPU
python bench/run_llm.py --backend hf \
  --model Qwen/Qwen2.5-7B-Instruct --test-families 60  # GPU
```

The LLM is given the domain rules in its prompt, which the learned arms had to
infer from plans, so this arm is reported separately and is not part of the
controlled comparison. The script also reports parse statistics, so "the model
planned badly" and "the parser found nothing" are not the same number.
