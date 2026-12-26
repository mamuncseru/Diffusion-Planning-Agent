# 01 · Meet the forge domain

**Goal:** generate a matched family of instances, solve one exactly, and watch
a myopic planner break, with the violation traced back to its cause.

---

## A family is one task at three tightnesses

```python
from dfp.envs import families, TIER_NAMES

fam = families(1, seed0=2_000_000)[0]     # 2_000_000.. is the test split
for tier in TIER_NAMES:
    inst = fam[tier]
    print(tier, dict(inst.goal), "capacity", inst.capacity,
          "optimal_len", inst.optimal_len)
```

```text
easy   {'scope': 1} capacity 24 optimal_len 19
medium {'scope': 1} capacity 16 optimal_len 19
hard   {'scope': 1} capacity 8  optimal_len 19
```

Same goal, same optimal length, shrinking capacity. That is the tier axis:
tiers vary how tightly a plan must be organised, not how long it is.

!!! tip "Seed ranges are the splits"
    Train families start at seed `0`, validation at `1_000_000`, test at
    `2_000_000`. Nothing evaluated on is ever trained on.

## Solve it exactly

```python
from dfp.envs import ForgeEnv, solve

inst = fam["medium"]
plan = solve(inst)
report = ForgeEnv(inst).validate(plan)
print(report.valid, report.length, plan[:6])
```

```text
True 19 ['STOKE', 'MAKE:glass', 'GATHER:sand', 'GATHER:sand', 'MAKE:glass', 'MAKE:lens']
```

`validate` replays a whole plan deterministically, with no dice, and returns a
`PlanReport`. The solver is closed-form, so it cannot time out and the ceiling
is real.

!!! warning "Only the oracle may do this"
    Importing `dfp.envs.solver` from a planner violates the
    [isolation contract](../concepts.md#the-three-contracts), and
    `tests/test_contracts.py` will fail. Scripts and tests may use it; planners
    may not.

## Break it with a myopic planner

The myopic planner stands in for the classic left-to-right failure mode. It is
locally fluent, batches its gathering (`GATHER:iron GATHER:iron …`) and keeps no
plan-wide resource account.

```python
import random
from dfp.planners import myopic_plan

for s in range(5):
    mp = myopic_plan(inst, random.Random(s))
    r = ForgeEnv(inst).validate(mp)
    if not r.valid:
        print(r.first_violation)
        break
```

```text
Attribution(index=8, action='GATHER:coal', resource='_dep:coal', shortfall=1,
            cause_index=None, span=8, never_acquired=True)
```

Reading it: at step 8 the plan tried to gather coal from a deposit that was
already empty (`_dep:coal`). `never_acquired=True` means no earlier action in
the plan put that unit there, so the span is measured from the start of the
plan.

Resources prefixed with `_` are internal: `_dep:<raw>` is a deposit, `_fuel` is
furnace fuel and `_capacity` is the carrying limit.

## Why this domain and not a stock benchmark

No stock benchmark reports *which earlier action* made a later one impossible.
`forge` can, because every precondition has the same shape: "hold at least *k*
of *r*". Mistakes are also **permanent**: a consumed resource does not come
back, unlike Blocksworld, where a wrong move is undone by its inverse.

**Next:** [02 · Reading the span instrument](span-instrument.md)
