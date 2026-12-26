# Results

Every number below is read from a JSON report committed in `runs/`. Test split
is 120 held-out families × 4 samples per instance unless stated otherwise.

<div class="ag-verdict" markdown>

**Verdict.** The central prediction is **falsified**, and not narrowly. The
diffusion arm has *more* violations than the autoregressive arm in every span
bucket at every tier, so there is no long-range advantage to find. At matched
capacity, data, optimiser budget and forward passes, the causal objective simply
produces a better planner in this domain.

</div>

---

## Open loop: is the plan valid as emitted?

From `runs/benchmark.json`. Both learned arms at temperature 1.0, untuned. The
tuned autoregressive arm reaches 0.96–0.98 (see the
[ablation](#decode-order-ablation)).

| Tier | Arm | Passes | Valid | Viol/plan | 0–4 | 5–9 | 10–19 | 20+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `easy` | myopic | 0 | 0.70 | 0.89 | 0.26 | 0.22 | 0.26 | 0.15 |
| `easy` | `ar` | 40 | 0.95 | 0.15 | 0.03 | 0.04 | 0.05 | 0.03 |
| `easy` | `ar_bo4` | 160 | **0.97** | 0.07 | 0.01 | 0.03 | 0.02 | 0.01 |
| `easy` | `diff_T20` | 21 | 0.08 | 3.00 | 0.58 | 0.71 | 1.12 | 0.59 |
| `easy` | `diff_T40` | 41 | 0.33 | 1.64 | 0.26 | 0.34 | 0.64 | 0.39 |
| `medium` | myopic | 0 | 0.13 | 6.34 | 0.60 | 1.30 | 3.10 | 1.34 |
| `medium` | `ar` | 40 | 0.92 | 0.25 | 0.04 | 0.07 | 0.10 | 0.04 |
| `medium` | `ar_bo4` | 160 | **0.95** | 0.14 | 0.03 | 0.04 | 0.06 | 0.02 |
| `medium` | `diff_T20` | 21 | 0.08 | 3.15 | 0.65 | 0.72 | 1.16 | 0.62 |
| `medium` | `diff_T40` | 41 | 0.33 | 1.92 | 0.33 | 0.45 | 0.69 | 0.45 |
| `hard` | myopic | 0 | 0.01 | 17.68 | 2.15 | 3.95 | 7.16 | 4.42 |
| `hard` | `ar` | 40 | 0.79 | 1.60 | 0.12 | 0.33 | 0.73 | 0.42 |
| `hard` | `ar_bo4` | 160 | **0.89** | 1.04 | 0.04 | 0.18 | 0.48 | 0.34 |
| `hard` | `diff_T20` | 21 | 0.03 | 6.24 | 0.80 | 1.36 | 2.71 | 1.38 |
| `hard` | `diff_T40` | 41 | 0.15 | 4.79 | 0.63 | 1.08 | 2.01 | 1.07 |

Random scores 0.00 and the oracle 1.00 at every tier (not shown).

## Span profile

The headline measure is the per-bucket ratio of `ar` violations to diffusion
violations. Below 1 means the diffusion arm has *more* violations in that bucket.
The prediction was a ratio that rises with span.

| Tier | Arm | 0–4 | 5–9 | 10–19 | 20+ |
| --- | --- | --- | --- | --- | --- |
| `easy` | `diff_T40` | 0.110 | 0.129 | 0.078 | 0.064 |
| `medium` | `diff_T40` | 0.120 | 0.166 | 0.139 | 0.094 |
| `hard` | `diff_T40` | 0.195 | 0.305 | 0.361 | 0.396 |

Every entry is far below 1. The autoregressive arm's own violations do not rise
with span either, which was the half of the prediction about the baseline.

## The compute curve

From `runs/sweep_budget.json`, validation families, each arm at the decoding it
won with.

| `T` | Forward passes | easy | medium | hard | mean |
| --- | --- | --- | --- | --- | --- |
| 5 | 6 | 0.000 | 0.000 | 0.000 | 0.000 |
| 10 | 11 | 0.000 | 0.000 | 0.013 | 0.004 |
| 20 | 21 | 0.025 | 0.037 | 0.013 | 0.025 |
| 30 | 31 | 0.200 | 0.175 | 0.050 | 0.142 |
| 40 | 41 | 0.575 | 0.562 | 0.350 | 0.496 |

Nothing valid comes out until `T` approaches the horizon, where denoising
commits about one slot per round. In other words, it only works once it stops
being whole-sequence.

## Denoiser diagnostic

From `runs/diagnose.json`, 720 held-out plans.

| Mask ratio | 0.025 | 0.10 | 0.25 | 0.50 | 0.75 | 0.90 | 1.00 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| One-shot fill accuracy | **0.941** | 0.858 | 0.753 | 0.673 | 0.625 | 0.603 | **0.584** |

The model is not undertrained; it is weak at generating from nothing.

## Decode-order ablation

From `runs/ablate_order.json` and `runs/ablate_order_tuned.json`. The same
bidirectional model, `T = 40`, in three orders at identical compute.

=== "temp 0.2, gumbel 0.0"

    | Order | easy | medium | hard |
    | --- | --- | --- | --- |
    | *causal model, left-to-right* (`ar`) | 0.98 | 0.97 | 0.96 |
    | left-to-right | 0.29 | 0.28 | 0.13 |
    | most-confident-first | 0.57 | 0.60 | 0.44 |
    | random | 0.44 | 0.44 | 0.24 |

=== "temp 1.0, gumbel 0.5 (tuned)"

    | Order | easy | medium | hard |
    | --- | --- | --- | --- |
    | *causal model, left-to-right* (`ar`) | 0.98 | 0.97 | 0.96 |
    | left-to-right | 0.06 | 0.07 | 0.03 |
    | most-confident-first | 0.47 | 0.48 | 0.31 |
    | random | 0.15 | 0.14 | 0.04 |

Order moves the diffusion arm by a few tenths. The remaining gap is the
objective. [Tutorial 04](tutorials/decode-order.md) explains the reading.

## Closed loop: execution under failure

From `runs/benchmark.json`. Crafts fail with `p_fail = 0.05`, deposits get a
`+3` recovery buffer, up to 8 replans, diffusion at `T = 20`.

| Tier | Arm | Open loop | With replanning | Replans / episode | Passes / episode |
| --- | --- | --- | --- | --- | --- |
| `easy` | `ar` | 0.60 | **0.87** | 1.05 | 82.0 |
| `easy` | `ar_bo4` | 0.62 | 0.85 | 1.05 | 328.0 |
| `easy` | `diff_T20` | 0.03 | 0.76 | 3.59 | 96.4 |
| `easy` | *oracle* | *0.64* | *0.92* | *0.66* | — |
| `medium` | `ar` | 0.57 | **0.88** | 0.95 | 78.0 |
| `medium` | `ar_bo4` | 0.61 | 0.87 | 0.89 | 302.7 |
| `medium` | `diff_T20` | 0.03 | 0.78 | 3.48 | 94.0 |
| `medium` | *oracle* | *0.64* | *0.92* | *0.70* | — |
| `hard` | `ar` | 0.53 | **0.86** | 1.16 | 86.3 |
| `hard` | `ar_bo4` | 0.54 | 0.82 | 1.27 | 364.0 |
| `hard` | `diff_T20` | 0.03 | 0.57 | 5.45 | 135.4 |
| `hard` | *oracle* | *0.64* | *0.92* | *0.70* | — |

Replanning rescues a lot of the diffusion arm's open-loop failures, but it needs
3–5× as many replans to get there and still finishes below the autoregressive
arm.

---

## Known limitations

- **The result is about this domain.** `forge`'s state is a deterministic
  function of the plan prefix, which is exactly where bidirectionality has
  nothing to add. Do not read it as "diffusion planners do not work". Read it as
  a prediction: denoising should pay where constraints are not recoverable from
  the prefix.
- **One masking curriculum.** Uniformly random masks. A curriculum weighted
  toward prefix-shaped masks would likely close part of the left-to-right gap.
- **One model size.** 824K parameters for both arms.
- **`T` cannot exceed the horizon** without a re-masking sampler, which is
  untested.
- **`hard` cannot carry the span analysis.** Capacity binds so early that the
  median first-violation span is 4. Read spans at `medium`.
- **One recipe DAG** (`FORGE_V1`). Out-of-domain generalisation waits for the
  Phase 7 PDDL adapter.
