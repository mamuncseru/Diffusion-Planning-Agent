# Adding a planner arm

Every arm, from the random floor to the diffusion model, implements one
interface and is scored by one path. A new arm gets the span metrics, paired
comparisons, and compute accounting for free.

## The interface

```python
from dfp.planners import Planner, CallLedger
from dfp.envs import Instance, NOOP, pad

class MyPlanner(Planner):
    name = "mine"
    is_oracle = False      # True only if the arm reads the true rules

    def plan(self, inst: Instance, rng=None, ledger: CallLedger = None, prefix=()):
        actions = [...]                    # your plan, at most inst.horizon long
        if ledger is not None:
            ledger.charge(self.name, forward_passes=0, tokens=0, plans=1)
        return pad(list(prefix) + actions, inst.horizon)
```

Rules every arm follows:

- **Return exactly `inst.horizon` actions**, padded with `NOOP`. Use `pad()`.
- **Honour `prefix`.** It is what has already been executed. An arm that ignores
  it will score badly under replanning, but will not crash.
- **Charge the ledger** for every forward pass and token. A planner that reports
  its own cost can flatter itself; the harness owns the ledger.
- **Do not import `dfp.envs.solver`.** That is the isolation contract, and
  `tests/test_contracts.py` will fail. Use `ForgeEnv` and the instance's
  `domain` (recipes, deposits, capacity) like every other arm.

## Score it

```python
from dfp.envs import families, TIER_NAMES
from dfp.planners import MyopicPlanner, CallLedger
from dfp.eval.harness import evaluate, format_table

arms = {"myopic": MyopicPlanner(), "mine": MyPlanner()}
fams = families(120, seed0=2_000_000)          # test split
report = evaluate(arms, fams, TIER_NAMES, samples=4, seed=2_000_000,
                  baseline="myopic")
print(format_table(report, TIER_NAMES))
```

`evaluate` pairs arms draw for draw: the sampling seed depends on the instance
and the sample index, never on the arm. So differences between arms are
within-instance.

## Score it closed-loop

```python
from dfp.eval.executor import run_episode, aggregate_episodes
```

`run_episode` executes a plan step by step under `p_fail`, and on a failed or
infeasible step restates the task from the current state with
`residual_instance` and asks the arm for a fresh plan. See `bench/benchmark.py`
for the exact configuration the published numbers use.
