# Concepts

## The claim under test

Diffusion planners are usually shown beating autoregressive ones. The usual
comparison also hands the diffusion planner a hundred forward passes, the
freedom to revise its own draft, and often a different backbone, then reports
the sum of those advantages as a property of diffusion. This project asks the
narrower question:

> **Does whole-sequence denoising buy *global coherence* that left-to-right
> decoding cannot, or is the apparent advantage just more compute, the ability
> to revise, and a stronger model?**

If the advantage is real it has a signature. A plan fails when an early action
commits a resource that a much later action needed. The distance between the
cause and the failure is exactly what a left-to-right sampler cannot hold in
view. So:

!!! abstract "Prediction"
    Violation rate as a function of dependency span should stay roughly flat for
    the diffusion planner and rise for the autoregressive one. If both rise
    together, whole-sequence denoising is not buying coherence.

---

## The `forge` domain

A deterministic crafting domain with no geometry. Navigation was left out on
purpose: it adds plan length that both planners handle identically, which
dilutes the only signal the project is after.

Every transition has one shape: **consume a multiset, produce a multiset**.
`GATHER`, `STOKE`, `MAKE` and `NOOP` are all instances of it. That uniformity is
what makes failure attribution exact.

Three couplings reach across a plan:

1. **A dual-purpose resource.** `coal` is both furnace fuel and a direct input to
   `steel`. Coal spent one way early is missing the other way late, and nothing
   local flags the mistake.
2. **A carrying capacity.** You cannot gather everything up front, so the
   *order* of a plan is constrained, not just its contents.
3. **Finite deposits.** Over-gathering is not free.

**Optimal length is forced.** Every unit gathered, stoked or produced costs one
action, so all optimal plans have the same length and differ only in order. Two
things follow. Plan quality splits cleanly into feasibility and length. And the
target is **multimodal**: hundreds of valid optimal orderings per instance (400+
at `easy` and `medium`, a median of 386 at `hard`). Multimodality is exactly
where whole-sequence generation is claimed to beat left-to-right sampling.

### Tiers

Tiers vary how tightly a plan must be organised, and deliberately **not** how
long it is: median optimal length is 23 at every tier.

| Tier | Deposit slack | Capacity | Expectation |
| --- | --- | --- | --- |
| `easy` | +6 per raw | `batch + 3`, stocking up fits | Coherence should **not** pay |
| `medium` | +2 per raw | midway between `jit` and `batch` | Coherence should pay most legibly |
| `hard` | +1 per raw | `jit + 1`, only near-optimal ordering fits | Coherence should pay most, if anything can |

`jit` is the peak holding of a just-in-time plan; `batch` is the peak of stocking
up for one whole target before crafting. Two invariants, both tested:

- **Tiers are matched instance by instance.** One seed produces a *family*: the
  same goal, starting stock and optimal plan at three tightnesses.
- **Feasibility is nested.** A plan valid at `hard` is valid at `medium`, and one
  valid at `medium` is valid at `easy`.

---

## Dependency span

When `ForgeEnv.validate(plan)` finds an infeasible action, it returns an
`Attribution`:

```python
@dataclass(frozen=True)
class Attribution:
    index: int                 # where the plan broke
    action: str
    resource: str              # what was short
    shortfall: int
    cause_index: Optional[int] # earliest earlier action that consumed it
    span: int                  # index - cause_index, or index if never acquired
    never_acquired: bool
```

Because every precondition is "hold at least *k* of *r*", the cause is whichever
earlier action decremented *r*. Violations are then counted per plan in four
buckets: `0-4`, `5-9`, `10-19` and `20+`. The buckets were chosen from the
Phase 0 span distribution so every bucket is populated.

The headline is the **per-bucket ratio between two arms** (`span_advantage`).
A flat ratio means one arm is simply better everywhere. A ratio that grows with
span is the coherence effect.

---

## The two arms

Both arms are a `PlanTransformer` over the same encoder, with 824,724 parameters
each, trained on the same corpus for 20,000 steps.

=== "Autoregressive"

    Causal attention, next-action loss, decodes left to right: one forward pass
    per action, so **40 passes** per 40-slot plan. Its first action is
    conditioned on a fully known initial state, and every later one on a fully
    determined prefix.

=== "Masked discrete diffusion"

    Absorbing-state (D3PM / MaskGIT-style) diffusion. At corruption level
    \(t \in (0, 1]\) each position is independently replaced by `[MASK]` with
    probability \(t\); the model predicts the originals. Sampling starts from an
    all-masked plan and unmasks over \(T\) rounds on a cosine schedule, keeping
    the most confident positions each round. **\(T + 1\) passes** per plan.

Discrete, not continuous, on purpose: embedding actions in a continuous space
and rounding back would put a decoding step inside the comparison.

---

## The three contracts

1. **Isolation.** No planner may import the exact solver. The oracle arm is the
   only sanctioned exception and is excluded from headlines. Enforced by
   `tests/test_contracts.py`, which reads the import graph.
2. **Matched model.** Same backbone class, parameters within 1%, the same oracle
   plans, the same optimiser step budget. Only the objective and decode order
   differ.
3. **Matched compute.** Every forward pass and token is charged to a shared
   `CallLedger`. Results are reported per plan *and* per forward pass, beside an
   autoregressive arm given the diffusion arm's budget as best-of-N with
   reranking (`ar_bo4`).

---

## Replanning is not inpainting

Replanning was planned as prefix inpainting: clamp the executed actions and
re-denoise the rest, which only a whole-sequence model can do. It does not
survive contact with the environment. A failed `MAKE:steel` and a successful one
leave **the same action** in the history and different inventories, so a
planner given only the prefix would replan against a world that does not exist.

So replanning restates the task from the current state (what is in hand, what is
left in the deposits, the same goal) and asks both arms for a fresh plan. That
costs the diffusion arm a structural advantage it was going to be given, which
is the right direction for a control to err in. Inpainting is still implemented
and tested, but no published number rests on it.
