# 02 · Reading the span instrument

**Goal:** score plans the way the harness does, read the span buckets, and see
why a big long-span count is not evidence on its own.

---

## Score one plan

```python
import random
from dfp.envs import families
from dfp.planners import myopic_plan
from dfp.eval.metrics import score_plan, aggregate

fams = families(40, seed0=1_000_000)          # validation split
rng = random.Random(0)
scores = [score_plan(f["medium"], myopic_plan(f["medium"], rng)) for f in fams]

s = scores[0]
print(s.valid, s.first_span)
print(s.spans)
print(s.kinds)
```

```text
False 12
[12, 13, 14, 15, 16, 4, 5, 6, 26, 27, 11, 11, 12, 31]
['_capacity', '_capacity', '_capacity', '_capacity', '_capacity', 'coal', 'coal',
 'coal', 'steel', 'steel', 'coal', '_fuel', '_fuel', 'gear']
```

One plan, fourteen violations. The validator does **not** stop at the first
one: it skips the offending action and keeps walking. Otherwise every plan would
report exactly one violation, and the span distribution would be unreadable.

The `kinds` tell the story: the planner over-filled its bag (`_capacity`), then
spent coal it later needed for `steel`, then ran the furnace dry (`_fuel`).
Those last failures are 26–31 steps from their cause.

## Aggregate across instances

```python
agg = aggregate(scores)
print(agg["valid_rate"], agg["violations_per_plan"])
print(agg["violations_per_plan_by_span"])
```

```text
0.125 6.275
{'0-4': 0.425, '5-9': 1.175, '10-19': 3.1, '20+': 1.575}
```

## The trap: long-span counts mean little by themselves

On the test split, a **random** planner has 12.7 of its 28.4 violations per plan
in the `20+` bucket. A plan of noise fails at long range constantly. So "arm X
has many long-span violations" is not evidence of anything on its own.

What carries the claim is the **ratio between two arms, bucket by bucket**:

```python
import json
from dfp.eval.metrics import span_advantage

arms = json.load(open("runs/benchmark.json"))["tiers"]["medium"]["arms"]
# baseline / arm, per bucket: violations of `ar` divided by violations of `diff_T40`.
print(span_advantage(arms["ar"], arms["diff_T40"]))
```

```text
{'0-4': 0.12, '5-9': 0.166, '10-19': 0.139, '20+': 0.094}
```

Every ratio is below 1, so the diffusion arm has more violations than the
autoregressive arm in every bucket. The ratio also does not rise with span.

- **Flat profile:** the arm is simply better (or worse) everywhere. That is a
  quality result, not a coherence result.
- **Profile rising with span:** the arm's advantage grows with the distance
  between cause and failure. That is the coherence effect the project tests for.

In the published benchmark, the reported ratio is `ar / diffusion`, and it is
below 1 in every bucket at every tier: the diffusion arm has *more* violations
everywhere. See [Results](../results.md#span-profile).

## Which tier to read spans on

Read spans at **`medium`**. At `hard`, capacity binds so early that the median
first-violation span is 4 and only 1% land beyond 15, against 17% at `medium`.
`hard` is the right tier for success rate and the wrong one for span analysis,
so spans are always reported per tier, never pooled.

**Next:** [03 · Train both arms at matched budget](train-both-arms.md)
