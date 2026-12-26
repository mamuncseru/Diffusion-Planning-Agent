# 03 · Train both arms at matched budget

**Goal:** train the autoregressive and diffusion planners with the same script,
corpus and optimiser budget, then read the compute curve.

---

## One script, two loss functions

```bash
python bench/benchmark.py --steps 20000 --diffusion-steps 5 10 20 40
```

```text
building corpora ...
  train 38386 (19193 resumed) | val 3840
training ar: 824,724 params, 20000 steps ...
  ar done in 253s  train 0.4266  val 0.4149
training diffusion: 824,724 params, 20000 steps ...
  diffusion done in 268s  train 0.6477  val 0.6098
open-loop evaluation ...
closed-loop evaluation ...
```

Times are from a single RTX 2080. On a CPU, expect tens of minutes. For a quick
smoke run, try `--steps 2000 --train-families 200`.

What the script holds fixed between the two arms:

| Held fixed | Value |
| --- | --- |
| Backbone | `PlanTransformer`, `d_model=128`, 4 layers |
| Parameters | 824,724 each |
| Corpus | 800 train families × 8 valid orderings, plus resumption examples |
| Optimiser | 20,000 steps, batch 128, lr 3e-4 |
| Evaluation | the same 120 test families, the same sample seeds |

**Resumption examples** are partial plans, restated as a residual instance from
the point they stopped. They teach both arms the skill that replanning actually
needs, and they make the furnace-fuel slot of the conditioning vector mean
something, since a fresh instance always starts cold.

## Read the compute curve

`T` (denoising rounds) is the diffusion arm's compute knob. The autoregressive
arm is fixed at 40 passes per plan. At `medium`:

| Arm | Forward passes / plan | Valid |
| --- | --- | --- |
| `diff_T5` | 6 | 0.00 |
| `diff_T10` | 11 | 0.02 |
| `diff_T20` | 21 | 0.08 |
| `diff_T40` | 41 | 0.33 |
| `ar` | 40 | 0.92 |
| `ar_bo4` | 160 | 0.95 |

Nothing valid comes out until `T` approaches the horizon `H = 40`, the point at
which the schedule commits **about one slot per round**. So the regime where
denoising works here is the one where it is no longer generating the whole
sequence at once, and even there it is far behind.

!!! info "Why `T` stops at 40"
    Without re-masking, a round cannot commit more than one new position once the
    schedule is that fine, so `T` is clamped at `H`. An earlier version showed
    `T = 80` and `T = 160` doing *worse* than 40. That was a bug: a "make progress
    every round" floor silently turned the cosine schedule linear, while the
    ledger still billed rounds that were skipped. Both are fixed and covered by
    tests.

## Tune decoding fairly

Raw numbers above use temperature 1.0 for both arms. Before any test number is
quoted, both arms are tuned on **validation**:

```bash
python bench/sweep_decode.py
```

Tuned, the autoregressive arm reaches 0.96–0.98 validity across tiers.

**Next:** [04 · Is it the model or the order?](decode-order.md)
