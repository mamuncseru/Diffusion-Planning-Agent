# 04 · Is it the model or the order?

**Goal:** separate the two explanations for the diffusion arm losing, using two
experiments that each rule one out.

Requires `runs/ar.pt` and `runs/diffusion.pt` from
[Tutorial 03](train-both-arms.md).

---

## Hypothesis A: the denoiser is undertrained

Bad samples could mean a model that never learned the domain, or a model that
knows it but faces a hard generative task. The two need opposite fixes, so the
denoiser is measured directly: mask a held-out optimal plan at a known ratio,
fill the gaps in one shot, and score the filled positions.

```bash
python bench/diagnose_diffusion.py
```

| Mask ratio | One-shot fill accuracy |
| --- | --- |
| 0.025 | **0.941** |
| 0.100 | 0.858 |
| 0.250 | 0.753 |
| 0.500 | 0.673 |
| 0.750 | 0.625 |
| 0.900 | 0.603 |
| 1.000 | **0.584** |

Given 39 of 40 actions, the model recovers the missing one 94% of the time. It
knows the recipes, the furnace and the capacity. Both arms are also converged:
validation loss moved by +0.0002 and −0.006 over the last four evaluations.
**Hypothesis A is ruled out.**

What the table does show: accuracy falls to 0.584 when everything is masked,
which is exactly what the *first* denoising round faces. Early commitments are
made at roughly that accuracy, and every later round fills the rest
**consistently with them**. The result is a coherent elaboration of a plan that
was wrong from its first move.

## Hypothesis B: the decode order is wrong

At `T = H` the denoiser commits about one slot per round, so it is already as
sequential as the autoregressive arm. It differs only in *which* slot it fills
next. Running the same bidirectional model in three orders at identical compute
separates the model from the order:

```bash
python bench/ablate_order.py                                   # temp 0.2
python bench/ablate_order.py --ar-temperature 1.0 \
  --diffusion-temperature 1.0 --gumbel 0.5 \
  --out runs/ablate_order_tuned.json                           # tuned
```

| Order (temp 0.2) | easy | medium | hard |
| --- | --- | --- | --- |
| *causal model, left-to-right* (`ar`) | 0.98 | 0.97 | 0.96 |
| left-to-right | 0.29 | 0.28 | 0.13 |
| most-confident-first | **0.57** | **0.60** | **0.44** |
| random | 0.44 | 0.44 | 0.24 |

The expectation was that left-to-right would close most of the gap. In `forge`,
an action's legality depends on the state its prefix built up. Instead it is the
**worst** order, at both decoding settings.

The reason is a training/inference mismatch: the denoiser was trained on
*uniformly random* masks, and "prefix committed, suffix masked" is a tiny corner
of that distribution. Confidence ordering scatters committed positions, which
looks like what the model was trained on.

**And order is not the gap.** At its best order the diffusion arm reaches
0.44–0.60 against 0.96–0.98. Order moves it by tenths; the rest is the objective.
**Hypothesis B is ruled out as the main cause.**

## What is left

!!! success "The supported statement"
    At matched capacity, data, optimiser budget and forward passes, the **causal
    objective** produces a far better planner in `forge` than the masked-denoising
    objective, and the difference is not explained by decode order.

The mechanism: the denoiser is excellent at *completion* and weak at
*generation from nothing*, and its first commitments are always made under
the second condition. In `forge` the state is a deterministic function of the
prefix, so the prefix carries all the information, and bidirectionality has
nothing to add.

That gives a sharper prediction for future work: denoising should pay where
constraints are **not** recoverable from the prefix. Building such a domain is
the natural follow-up. See [Roadmap](../roadmap.md).
