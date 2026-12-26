# Diffusion Planning Agent

[![Docs](https://img.shields.io/badge/docs-mamuncseru.github.io-6366f1)](https://mamuncseru.github.io/Diffusion-Planning-Agent/)
![Status](https://img.shields.io/badge/status-work%20in%20progress-f59e0b)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)

A discrete diffusion model that generates a whole action plan at once, compared
against left-to-right transformer and LLM planners **at matched backbone, data,
optimiser budget and compute**, to test whether denoising really buys long-range
coherence.

📖 **Documentation:** <https://mamuncseru.github.io/Diffusion-Planning-Agent/>

## The question

> Does whole-sequence denoising buy *global coherence* that left-to-right
> decoding cannot, or is the usual diffusion-planner advantage just more
> compute, the freedom to revise, and a stronger model?

If the advantage is real, it is **span-dependent**: violation rate should stay
flat for the diffusion planner as the distance between a failure and its cause
grows, and rise for the autoregressive one. This repo builds its own domain,
`forge`, because no stock benchmark can report which earlier action caused a
later failure.

## Headline result

**The prediction is falsified.** On 120 held-out families:

| Arm (same 824,724-param backbone) | Forward passes / plan | Plan validity |
| --- | --- | --- |
| Autoregressive, tuned | 40 | **0.96 – 0.98** |
| Diffusion, `T = 40`, best decode order | 41 | 0.44 – 0.60 |
| Diffusion, `T = 20` | 21 | 0.03 – 0.08 |

The diffusion arm has *more* violations than the autoregressive arm in every
span bucket at every tier. Two follow-up experiments locate the cause:

- **Not undertraining.** The denoiser fills 1 masked slot of 40 correctly 94.1%
  of the time, but only 58.4% from a fully masked plan, which is where its first
  commitments are made.
- **Not decode order.** Running the same model left-to-right, confidence-first
  and in random order at equal compute moves it by tenths. The rest of the gap
  is the training objective.

In `forge` the state is a deterministic function of the plan prefix, so
bidirectionality has nothing to add. The sharper claim this supports: denoising
should pay where constraints are *not* recoverable from the prefix. See
[Results](https://mamuncseru.github.io/Diffusion-Planning-Agent/results/) for
every table.

## Quick start

```bash
git clone https://github.com/mamuncseru/Diffusion-Planning-Agent.git
cd Diffusion-Planning-Agent
pip install -r requirements.txt

pytest                              # 137 tests, CPU only
python bench/run_baselines.py       # random / myopic / oracle floors
python bench/benchmark.py           # train both arms + open/closed loop (GPU helps)
```

## How the comparison is kept honest

| Contract | Enforced by |
| --- | --- |
| **Isolation:** no planner may import the exact solver | `tests/test_contracts.py` reads the import graph |
| **Matched model:** same backbone, parameters within 1%, same data, same optimiser steps | One training script, two loss functions |
| **Matched compute:** every forward pass billed to a shared ledger; a best-of-N AR arm gets the diffusion budget | `CallLedger` |
| **Exact attribution:** every violation traced to the earlier action that caused it | `ForgeEnv.validate` → `Attribution.span` |

## Status

| Phase | State |
| --- | --- |
| 0–2: environment, floors, autoregressive baseline | ✅ Done |
| 3–4: diffusion arm, diagnostic, ablation, closed-loop replanning | ✅ Done |
| 5: LLM planner (`Qwen2.5`) | 🚧 Built and tested on an offline mock; real run pending |
| 6–7: full benchmark with CIs, PDDL out-of-domain check | ⏳ Not started |

The full plan, decisions and limitations are in [ROADMAP.md](ROADMAP.md).

## Layout

```
src/dfp/
  envs/       forge dynamics, exact solver, tier-matched generator
  data/       shared encoder, plan corpus, splits
  models/     shared backbone, autoregressive + masked-diffusion planners, trainer
  planners/   Planner interface, CallLedger, random / myopic / oracle / LLM arms
  backends/   mock + Hugging Face LLM backends
  eval/       span-bucketed metrics, paired harness, closed-loop executor
bench/        one script per experiment (+ Slurm wrappers)
runs/         committed JSON reports behind every published number
docs/         this project's documentation site
```

## Documentation site

```bash
pip install -r requirements-docs.txt
mkdocs serve
```

It deploys to GitHub Pages automatically on every push to `main`.
