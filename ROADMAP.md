# Roadmap — Diffusion Planning Agent

Living plan. Updated as phases land.

**Goal.** Train a small **discrete diffusion model** to generate an entire
action-sequence plan at once, conditioned on a goal, denoising a corrupted
sequence toward a feasible one. Execute the plan, replan when execution
diverges, and compare against an **autoregressive planner** — both a matched
transformer and an LLM — on plan quality, global coherence, and success rate.

The question is not "does diffusion beat autoregression." Asked that way it is
unfalsifiable in practice, because the usual comparison hands the diffusion
planner a hundred forward passes, the freedom to revise its own draft, and often
a different backbone, and then reports the sum of those advantages as a property
of diffusion. The real question is narrower:

> **Does whole-sequence denoising buy *global coherence* that left-to-right
> decoding cannot buy — or is the apparent advantage just more compute, the
> ability to revise, and a stronger model?**

That has a falsifiable form, and it is the reason this repo builds its own
environment. If the advantage is real, it is **span-dependent**: a plan fails
because some action commits a resource that an action much later needed, and
the distance between cause and failure is the thing left-to-right decoding
cannot hold in view. So:

> **Prediction.** Violation rate as a function of dependency span should stay
> roughly flat for the diffusion planner and rise for the autoregressive one.
> If both rise together, whole-sequence denoising is not buying coherence, and
> that is the result.

A headline success-rate win with no span structure underneath it would mean the
diffusion planner is winning for some other reason, and the project would report
that instead.

> **Verdict (Phase 3).** The prediction is **falsified**, and not narrowly. The
> diffusion arm has *more* violations than the autoregressive arm in every span
> bucket at every tier, so there is no long-range advantage to find — and the
> autoregressive arm's own violations do not rise with span either, which is the
> half of the prediction that was about the baseline. At matched capacity, data,
> optimiser budget and forward passes, the causal objective simply produces a
> better planner in this domain. Phase 3b establishes that this is not an
> undertrained model and not an artifact of the order slots are filled in, and
> identifies what it is instead. The remaining sections are written from those
> numbers.

## Decisions locked in

| Decision | Choice | Why |
| --- | --- | --- |
| Compute | Slurm `gpu` partition, `nedc_[006-008,011-012]` — 4× A40 48GB, idle | Same cluster as the sibling projects. The planners are small enough to train on CPU; the GPU is for the LLM arm |
| Domain | **Custom crafting domain (`forge`)**, not a stock planning benchmark | Only a purpose-built domain can report *which earlier action caused a late failure*. Without that, global coherence can be asserted but not measured. See "Why not a stock benchmark" |
| Diffusion | **Discrete** (masked / D3PM-style) over action tokens | Actions are categorical. Embedding them in a continuous space and rounding back adds a decoding step that would sit inside the comparison and confound it |
| Headline control | An **autoregressive transformer sharing the backbone**, parameter count, training data and optimiser budget — differing *only* in objective and decode order | This is the arm that makes the question answerable. Beating an LLM of a different size proves nothing about decoding order |
| LLM arm | `Qwen2.5-*-Instruct` (cached on this host), mock-first backend behind one interface | The practical comparison the project was commissioned to make, kept separate from the controlled one |
| Accounting | Every forward pass and token charged to a shared `CallLedger` | A planner that self-reports its own cost can flatter itself. Same contract as the sibling projects |
| Plan representation | Fixed horizon **H = 40**, `NOOP`-padded, `NOOP` at vocab index 0 | Diffusion needs a fixed-width tensor; padding must not be a token the model has to learn to place |
| Determinism | Environment fully deterministic; `p_fail` on crafts is the only randomness, and it is seeded | Otherwise "the plan was incoherent" and "the world rolled badly" are the same number |
| Oracle | Exact, closed-form, excluded from every headline comparison | A ceiling that can time out is not a ceiling |

## The three contracts

A comparison between decoding strategies is only as honest as its controls.
These are enforced in code, not by convention.

### 1. The isolation contract — no planner may consult the oracle

The oracle computes exact requirements from the instance's rules. It generates
training data and defines the ceiling. **No planner may import it.** A planner
that can call the solver is not a planner; it is the solver wearing a hat. The
one sanctioned exception is the `oracle` arm itself, which exists to measure the
ceiling and is excluded from headline numbers.

### 2. The matched-model contract — same backbone, same data, same budget

The diffusion planner and the autoregressive transformer must share the
backbone class, sit within 1% of each other on parameter count, train on the
*same* set of oracle plans, and get the same optimiser step budget. The only
permitted differences are the training objective and the decode order. Anything
else and a win is a capacity result, not a coherence result.

### 3. The compute contract — compare at matched budget

A diffusion planner running T denoising steps over a 40-slot plan spends T
forward passes. The autoregressive transformer spends 40. Reporting a diffusion
win against that is not a finding, it is a budget difference.

So every comparison is reported twice: **per plan**, the natural unit; and
**per forward pass and per token**, with a compute-matched autoregressive arm
handed the diffusion planner's measured budget and allowed to spend it the way
a left-to-right sampler naturally would — best-of-N drafts with reranking, and
more retries after a failed execution. If diffusion cannot beat
autoregression-at-equal-spend, that is the result and it gets reported as one.

## Why not a stock benchmark

Maze2D and the D4RL locomotion tasks (where diffusion planners are usually
shown), and ALFWorld, BabyAI and PDDL/Blocksworld (where LLM planners are
usually shown), were all considered and rejected for v1:

- **The span instrument does not exist off the shelf.** The claim under test is
  about *distance between cause and failure*. No stock benchmark reports which
  earlier action made a later one impossible, so the central quantity would have
  to be estimated rather than measured. `forge` computes it exactly, because
  every precondition in the domain has the same shape — "do I hold at least k of
  r" — and the cause is whichever earlier action decremented r.
- **Continuous control makes the autoregressive control arm unnatural.** On
  Maze2D the honest comparison to a trajectory diffuser is not an obvious one,
  and the usual baselines differ in far more than decode order. Discrete actions
  make the two arms differ in exactly one thing.
- **Blocksworld-style domains have reversible mistakes.** If a wrong action costs
  one step and is undone by its inverse, coherence is not worth much and any
  planner win is noise. `forge` consumes resources: a wrong commitment is
  permanent, silent, and only bites later.

A PDDL adapter behind the same interface is planned for Phase 7 as an
external-validity check, once the effect has been shown to exist here.

## The environment: `forge`

A deterministic crafting domain with no geometry. Navigation was deliberately
left out: it would add plan length that both planners handle identically,
diluting the only signal the project is after.

Everything in the domain is one shape of transition — *consume a multiset,
produce a multiset*. `GATHER`, `STOKE`, `MAKE` and `NOOP` are all instances of
it. That uniformity is not tidiness; it is what makes failure attribution exact.

Three couplings, each reaching across a plan:

1. **A dual-purpose resource.** `coal` is both the furnace's fuel and a direct
   input to `steel`. Coal spent one way early is coal missing the other way
   late, and nothing local flags the mistake.
2. **A carrying capacity.** You cannot gather everything up front, so the
   *order* of a plan is constrained and not just its contents.
3. **Finite deposits.** Over-gathering is not free.

**Optimal length is forced** — one action per unit gathered, stoked or produced
— so all optimal plans have the same length and differ only in order. Two
things follow. Plan quality separates cleanly into feasibility and length. And
the target distribution is genuinely **multimodal**: many correct orderings, no
canonical answer. Multimodality is exactly the setting where whole-sequence
generation is claimed to beat left-to-right sampling, so the domain puts that
claim where it can be tested.

### Tiers

Tiers vary how tightly a plan must be organised and deliberately **not** how
long it must be. Capacity is set between two structural quantities: `jit`, the
peak holding of a just-in-time plan, and `batch`, the peak of stocking up for
one whole target before crafting.

| Tier | Deposit slack | Capacity | Expectation |
| --- | --- | --- | --- |
| `easy` | +6 per raw | `batch + 3` — stocking up fits | Coherence should **not** pay. A planner that wins here is measuring something else |
| `medium` | +2 per raw | midway between `jit` and `batch` | Coherence should pay most legibly |
| `hard` | +1 per raw | `jit + 1` — only near-optimal ordering fits | Coherence should pay most, if anything can |

Two invariants make this a difficulty *axis* rather than three unrelated
conditions, and both are enforced in `tests/test_generator.py`:

- **Tiers are matched instance by instance.** A seed produces a *family*: the
  same goal, the same starting stock, the same optimal plan, at three
  tightnesses. If any variant is unsolvable the whole seed is dropped. So the
  tiers are the same tasks, not merely the same distribution.
- **Feasibility is nested.** Deposits and capacity only ever shrink, so any plan
  valid at `hard` is valid at `medium`, and any valid at `medium` is valid at
  `easy`.

## Phases

- [x] **Phase 0 — Scaffold, environment, oracle, span instrument.** The `forge`
      domain, its generator, the exact solver, and `validate()` with failure
      attribution. **Done — validated below.**
- [x] **Phase 1 — Dataset, floors, and the scoring harness.** Shared encoder,
      the plan corpus with many distinct optimal orderings per instance, fixed
      splits, the random / myopic / oracle arms, the `CallLedger`, and the
      span-bucketed metrics. **Done — and it found two solver bugs; see below.**
- [x] **Phase 2 — The autoregressive transformer.** Trained *first*, and
      deliberately so: fixing the baseline before the diffusion model exists
      removes the temptation to tune diffusion against a weak control.
      **Done — and it is strong.**
- [x] **Phase 3 — The diffusion planner.** Masked discrete diffusion over the
      same backbone, same data, same step budget. `T`, the number of denoising
      steps, is the compute knob and is swept. **Done — it loses, and a sampler
      bug had to be cleared out of the way first.**
- [x] **Phase 3b — Why it loses.** A denoiser diagnostic (fill accuracy against
      mask ratio) to separate an undertrained model from a hard generative task,
      and a decode-order ablation running the *same bidirectional model* in
      left-to-right, confidence and random order at identical compute.
      **Done — and together they identify the mechanism.**
- [x] **Phase 4 — Execution and replanning.** Closed-loop runner under
      `p_fail > 0`, with replanning on and off so the value of replanning is
      separated from the value of the plan. **Replanning is receding-horizon on
      a residual instance, identical for both arms** — see the correction below.
      **Done.**
- [ ] **Phase 5 — The LLM planner.** `mock` and `hf` backends behind one
      interface, `CallLedger`, prompt-based whole-plan generation, plus the
      compute-matched best-of-N variant. *Scaffolding built and tested against
      the offline mock; the real `Qwen2.5` run is still to come.*
- [ ] **Phase 6 — Benchmark.** Held-out families, all arms, all tiers.
      Success rate, plan validity at first emission, **violation rate resolved
      by dependency span**, plan length, replans per episode, forward passes and
      tokens, paired bootstrap confidence intervals.
- [ ] **Phase 7 — Report and external validity.** Findings derived from the
      numbers; a PDDL adapter as an out-of-domain check.

## Phase 0 validation

200 families × 3 tiers generated, solved exactly, and every oracle plan replayed
through the real `transition` — so the solver agrees with the world rather than
with a second implementation of it. Against that, a **myopic planner** stands in
for the left-to-right failure mode: it is locally fluent and batches its
gathering (`GATHER:iron GATHER:iron …`), which is the natural token pattern for
a sampler that has just emitted `GATHER:iron`, and it keeps no plan-wide
resource account.

| Tier | Median capacity | Median optimal len | Oracle valid | Myopic valid | First-violation span (med / p90 / max) | Frac span > 15 |
| --- | --- | --- | --- | --- | --- | --- |
| `easy` | 19 | 23 | 1.00 | 0.75 | 8 / 15 / 33 | 0.09 |
| `medium` | 14 | 23 | 1.00 | 0.17 | 11 / 19 / 33 | 0.17 |
| `hard` | 8 | 23 | 1.00 | 0.01 | 4 / 10 / 27 | 0.01 |

*(Numbers regenerated after the Phase 1 solver fixes, which admitted instances
the buggy oracle had been rejecting. The conclusions below were unchanged by
that; the span structure at `medium` got stronger.)*

Four things this establishes, and one it warns about.

**The ceiling is real.** The oracle solves 1.00 at every tier, so any shortfall
below it belongs to the planner and not to an unsolvable instance.

**The tiers measure coupling, not distance.** Median optimal length is **23 at
every tier** — identical by construction, since the three variants of a seed
share a goal and a plan. Had `hard` also been longer, every result would have
been confounded and the confound would not have shown up in the headline table.

**The coupling bites, monotonically.** Myopia costs 0.75 → 0.17 → 0.01 as
capacity tightens. The failure *kinds* shift with it, which is the mechanism
made visible: at `easy` essentially every violation is deposit exhaustion from
over-gathering, while at `hard` capacity overflow dominates (7984 violations,
roughly half the total) with fuel and coal shortfalls behind it.

**The span instrument has range.** First-violation spans run out to 27–33 on a
horizon of 40. The quantity the central prediction is stated in terms of is
therefore readable, rather than pinned at 1.

**The warning: `hard` is not the tier to read spans on.** Capacity binds so
early there that the *first* violation lands shallow — median span 4, only 1% of
first violations beyond span 15, against 17% at `medium`. `hard` is the right
tier for success rate and the wrong one for the span analysis; `medium` carries
that. This is worth knowing before Phase 6 rather than after, and it is why the
span curve will be reported per tier instead of pooled.

## Phase 1 results

### The target is massively multimodal

Optimal length is forced, so every valid ordering of the oracle's action
multiset is itself an optimal plan. Sampling those orderings directly — rather
than re-running the solver, which is always just-in-time and therefore always
produces a plan tight enough for any capacity — gives the real count:

| Tier | Distinct valid optimal orderings per instance (cap 400) | Min |
| --- | --- | --- |
| `easy` | 400 (saturated) | 400 |
| `medium` | 400 (saturated) | 400 |
| `hard` | 386 | 54 |

Two consequences, both binding on later phases.

**Exact match against a reference plan is meaningless here** and is not
implemented. With hundreds of correct answers per instance, agreement with any
one of them mostly measures which the model happened to pick. Every arm is
scored by replaying its plan through the environment.

**The tiers are tolerance levels, not different target distributions.** Valid
orderings remain abundant at every tightness, so capacity does not much change
*what* a good plan looks like — it changes how much incoherence a plan can carry
and still survive. That is the honest reading of the tier axis and it is how
Phase 6 will describe it.

### Floors and ceiling, test split (120 families × 4 samples)

Fixed now, before either learned arm exists. A baseline chosen after seeing the
model's numbers is not a baseline.

| Tier | Arm | Valid | Goal met | Viol/plan | 0–4 | 5–9 | 10–19 | 20+ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `easy` | random | 0.00 | 0.00 | 28.42 | 4.10 | 4.16 | 7.47 | 12.68 |
| `easy` | myopic | 0.70 | 0.98 | 0.89 | 0.26 | 0.22 | 0.26 | 0.15 |
| `easy` | *oracle* | *1.00* | *1.00* | *0.00* | — | — | — | — |
| `medium` | random | 0.00 | 0.00 | 28.61 | 4.10 | 4.17 | 7.49 | 12.85 |
| `medium` | myopic | 0.13 | 0.44 | 6.34 | 0.60 | 1.30 | 3.10 | 1.34 |
| `medium` | *oracle* | *1.00* | *1.00* | *0.00* | — | — | — | — |
| `hard` | random | 0.00 | 0.00 | 30.05 | 4.15 | 4.26 | 7.92 | 13.71 |
| `hard` | myopic | 0.01 | 0.04 | 17.68 | 2.15 | 3.95 | 7.16 | 4.42 |
| `hard` | *oracle* | *1.00* | *1.00* | *0.00* | — | — | — | — |

The scale is now pinned at both ends: chance is 0.00 everywhere, the ceiling is
1.00 everywhere, and the myopic arm falls 0.70 → 0.13 → 0.01 in between.

One property of the metric worth noting from these numbers: `random`'s
violations concentrate in the **20+** bucket (12.7 of 28.4 per plan), because a
plan of noise fails at long range constantly. So a high long-span violation count
is *not* by itself evidence of anything — what matters in Phase 6 is how an
arm's per-bucket profile compares to another arm's at matched compute. The
`random → myopic` advantage profile is roughly flat, which is the correct read:
myopia is uniformly better than noise, not specifically better at long range.

### Two oracle bugs, found by the arm scoring 0.78

The oracle arm was expected to score 1.00 by construction and scored 0.78. Both
causes were in plan *construction* — `requirements()` was right throughout,
which is why the closed-form length checks never fired — and both were hidden
because canonical, unshuffled solving happened to dodge them:

1. **Shared intermediates were double-spent.** `gear` needs a `steel` and an
   `ingot_iron`, and making the `steel` itself burns an `ingot_iron`. Satisfying
   recipe inputs one at a time without re-checking spent the same unit twice.
   The same shape of error let stoking the furnace consume the coal a `steel`
   needed as a direct input.
2. **Goal targets ate each other.** A goal of `{scope, wire}` needs *two* wires,
   because `scope` consumes one and the other must still be in hand at the end.
   Building targets independently let the second consume the first's output and
   "achieve" the goal by double-counting.

Both are now regression-tested, and the test that catches them is a structural
one rather than a case list: **optimal length is forced, so any plan shorter
than `optimal_len` has spent something twice.** That check runs across the whole
corpus and would have caught both on the day they were written.

This is also the reason the Phase 0 table above was regenerated: the buggy
oracle had been rejecting instances at generation time that are in fact solvable.

## A correction: replanning is not inpainting

Phase 4 was planned around prefix inpainting — clamp the executed actions,
re-denoise the rest — on the grounds that this is something a whole-sequence
denoiser can do and a left-to-right sampler structurally cannot. Building the
executor showed the argument does not survive contact with the environment.

**A prefix cannot express what went wrong.** Crafts fail stochastically,
consuming their inputs and producing nothing. A failed `MAKE:steel` and a
successful one leave *the same action* in the history and completely different
inventories. A planner handed only the executed prefix would therefore replan
against a world it believes exists and does not, and the belief would be wrong
in precisely the cases where replanning is needed.

So replanning restates the task from the current state — what is in hand, what
is left in the deposits, the same goal — and asks for a fresh plan. Both arms
get exactly the same mechanism. That is the more conservative choice and it
costs the diffusion arm a structural advantage it was going to be given, which
is the right direction for a control to err in.

Inpainting is still implemented and tested (`prefix=` is honoured by both arms,
and the diffusion arm clamps those slots through denoising), and it is available
for a future phase where the executed prefix *is* sufficient — deterministic
runs, or an environment that reports failures explicitly. It is simply not what
the closed-loop numbers rest on.

This also forced a change in the conditioning vector and the corpus. Remaining
furnace fuel is now part of the conditioning, because a plan resumed
mid-episode may start with the furnace already lit. And since every *fresh*
instance starts cold, a model trained only on fresh instances would see a
constant in that slot and learn to ignore it — so the corpus now also contains
**resumption examples**: execute a prefix of a known-good plan, restate the task
from there, and pair that residual instance with the rest of the plan. Both arms
get them. They make the fuel slot mean something and they are the skill
replanning actually needs, which nothing in a corpus of from-scratch plans
teaches.

## Phase 3b — why the diffusion arm loses

The arm losing has two explanations with the same symptom and opposite fixes,
so the denoiser was measured directly rather than judged by its samples. Mask a
held-out optimal plan at a known ratio, fill the gaps in one shot, score the
filled positions (720 held-out plans):

| Mask ratio | One-shot fill accuracy |
| --- | --- |
| 0.025 | 0.941 |
| 0.100 | 0.858 |
| 0.250 | 0.753 |
| 0.500 | 0.673 |
| 0.750 | 0.625 |
| 0.900 | 0.603 |
| 1.000 | 0.584 |

**The model is not undertrained.** Given 39 of 40 actions it recovers the
missing one **94.1%** of the time, which
is a model that knows the recipes, the furnace and the carrying capacity. Both
arms are converged at 20k steps as well — validation loss moved by +0.0002 and
−0.006 over the last four evaluations — so matched steps is also matched
convergence, and the matched-model contract is not quietly being violated by one
arm needing longer.

(The autoregressive arm's teacher-forced next-action accuracy on the same plans
is 0.659, which looks lower but is not
comparable: it predicts an action from its prefix alone, where several actions
are genuinely valid, so it is near the ceiling the multimodal target allows.)

**So the failure is in generation, not in knowledge.** Accuracy falls smoothly
to 0.584 when everything is masked,
which is the condition the *first* denoising round faces. Early commitments are
therefore made at close to that accuracy, and every later round fills the
remainder **consistently with** them. The arm ends up producing a coherent
elaboration of a plan that was wrong from its first move.

### The compute curve — the arm only works once it stops being whole-sequence

Denoising steps `T` is the diffusion arm's compute knob; the autoregressive arm
is fixed at one forward pass per action (40). Validation families, at the
decoding each arm won with.

| `T` | Forward passes | easy | medium | hard | mean |
| --- | --- | --- | --- | --- | --- |
| 5 | 6 | 0.000 | 0.000 | 0.000 | 0.000 |
| 10 | 11 | 0.000 | 0.000 | 0.013 | 0.004 |
| 20 | 21 | 0.025 | 0.037 | 0.013 | 0.025 |
| 30 | 31 | 0.200 | 0.175 | 0.050 | 0.142 |
| 40 | 41 | 0.575 | 0.562 | 0.350 | 0.496 |

Nothing valid comes out until `T` approaches `H = 40`, which is the point at
which the schedule commits **about one position per round**. At half that
budget the arm is at 0.025. So the regime where whole-sequence denoising works
here is the regime where it is no longer generating the whole sequence at once
— it is filling one slot at a time, exactly as many passes as the
autoregressive arm spends, and still reaching 0.50 against that arm's 0.96
(tuned; the `ar` row in this particular rerun was pinned at temperature 1.0 and
so reads 0.82).

`T` is clamped at `H`, because without re-masking a round cannot commit more
than one new position once the schedule is that fine. An earlier version of
this table appeared to show extra budget *hurting* — T=80 and T=160 below T=40.
That was an artifact: a "make progress every round" floor overrode the cosine
schedule once `T` exceeded `H`, silently replacing it with a linear one, while
the ledger still billed `T + 1` passes for rounds that were skipped. Both are
fixed and regression-tested; the corrected curve is monotone.

### The decode-order ablation — and what it rules out

At `T = H` the denoiser commits about one position per round, so it is already
as sequential as the autoregressive arm and differs only in *which* slot it
fills next. Running the same bidirectional model in three orders, at identical
compute, capacity and data, separates the model from the order. 120 held-out
families × 4 samples.

**Decoding: temp 0.2, gumbel 0.0**

| Order the slots are filled in | easy | medium | hard |
| --- | --- | --- | --- |
| *(causal model, left-to-right)* — `ar` | 0.98 | 0.97 | 0.96 |
| left-to-right | 0.29 | 0.28 | 0.13 |
| most-confident-first | 0.57 | 0.60 | 0.44 |
| random | 0.44 | 0.44 | 0.24 |

**Decoding: temp 1.0, gumbel 0.5 (tuned)**

| Order the slots are filled in | easy | medium | hard |
| --- | --- | --- | --- |
| *(causal model, left-to-right)* — `ar` | 0.98 | 0.97 | 0.96 |
| left-to-right | 0.06 | 0.07 | 0.03 |
| most-confident-first | 0.47 | 0.48 | 0.31 |
| random | 0.15 | 0.14 | 0.04 |

**The prediction was wrong, and informatively so.** The expectation was that
left-to-right would recover most of the gap: an action's legality in `forge`
depends on the resource state its prefix built up, so filling slots in prefix
order should mean never deciding under uncertainty about one's own context.
Instead left-to-right is the **worst** order for this model, at both decoding
settings, and by a wide margin.

The reason is a training/inference mismatch, not a fact about planning. The
denoiser was trained on *uniformly random* masking. "Prefix committed, suffix
masked" is a vanishingly small corner of that distribution, so asking it to
decode left-to-right asks it to work out of distribution. Confidence ordering
produces scattered committed positions, which is exactly what random masking
looks like — it plays to the training distribution rather than against it.

**And the gap is not about ordering at all.** At its *best* order the diffusion
arm reaches 0.44–0.60 against the autoregressive arm's 0.96–0.98. Decode order
moves it by a few tenths; the remaining distance is the objective. So the
honest statement is the one that survives the ablation:

> At matched capacity, data, optimiser budget and forward passes, the **causal
> objective** produces a far better planner here than the masked-denoising
> objective. The difference is not explained by the order slots are filled in.

Put together with the diagnostic, the mechanism is specific. The denoiser is
excellent at *completion* (0.94 with one slot missing) and weak at *generation
from nothing* (0.58 per token). Its first commitments are necessarily made in
the second condition, and the rest of the plan is then made consistent with
them. The causal arm never enters that condition: its first action is
conditioned on a fully known initial state and every later one on a fully
determined prefix state.

Which finally says something about *when* whole-sequence denoising should be
expected to pay. Its advantage has to come from the whole-sequence view carrying
information the prefix does not. In `forge` the state is a deterministic
function of the prefix, so the prefix carries **all** of it, and there is
nothing left for bidirectionality to contribute — while the cost of starting
from nothing remains. That is a claim about the domain, and it is the one this
project can actually support.

## What gets measured

| Metric | What it isolates | Where it comes from |
| --- | --- | --- |
| **Success rate** | End-to-end task completion under execution | Closed-loop runner (Phase 4) |
| **Plan validity at first emission** | Global coherence with no replanning safety net | `validate()`, open-loop, no dice |
| **Violation rate by dependency span** | *The* headline. Does the advantage grow with the distance between cause and failure? | `Attribution.span` |
| **Violation kind mix** | Which coupling each arm fails on | `Attribution.resource` |
| **Plan length vs optimal** | Efficiency, given that optimal length is forced | `requirements()["_len"]` |
| **Replans per episode** | How much the executor had to bail out the planner | Closed-loop runner |
| **Forward passes / tokens per plan** | The compute contract | `CallLedger` |
| **Distinct valid plans per instance** | Whether the arm covers the multimodal target or collapses to one mode | Repeated sampling |

## Evaluation protocol

- **Splits by seed range**, disjoint: train `0..`, val `1_000_000..`, test
  `2_000_000..`. Nothing evaluated on was ever trained on.
- **Paired** comparisons: every arm sees the same families in the same order, so
  differences are within-instance.
- **Bootstrap confidence intervals** over families, paired.
- **Matched compute** reported alongside every per-plan number.
- The **oracle** arm appears in every table and in no headline claim.

## Known limitations

Written from Phase 0 results, not from hopes. Expanded as later phases land.

- **`hard` cannot carry the span analysis.** Measured, not suspected: median
  first-violation span 4 and 1% beyond span 15, because capacity binds almost
  immediately. `medium` is the tier with span structure to read (17% beyond 15).
- **The tiers are tolerance levels, not distinct target distributions.** Valid
  orderings stay abundant at every tightness, so capacity changes how much
  incoherence survives rather than what a good plan looks like. This is a
  weaker form of the tier axis than originally intended, and it is measured.
- **One recipe DAG.** All instances share `FORGE_V1`. Diversity comes from goals
  and starting stock — 40 families gave 40 distinct (goal, stock) signatures —
  but generalisation to an unseen domain is untested until the Phase 7 adapter.
- **Stochasticity is a single knob.** `p_fail` on crafts is the only randomness.
  It is enough to make replanning meaningful and not enough to model a
  genuinely uncertain world.
- **The myopic planner is a stand-in, not a result.** It models the batched,
  left-to-right failure mode; it does not establish that a trained
  autoregressive model shares it. Phase 2 tested that, and it does not: the
  trained autoregressive arm reaches 0.96–0.98 where myopia reaches 0.70/0.13/
  0.01. The stand-in was a good guide to the *environment* and a bad guide to
  the arm.

### Written from the Phase 3 results

- **The headline result is about this domain, and says so.** `forge`'s state is
  a deterministic function of the plan prefix. That is exactly the condition
  under which bidirectionality has nothing to add, so the finding should not be
  read as "diffusion planners do not work". It should be read as a prediction:
  whole-sequence denoising should pay where constraints are *not* recoverable
  from the prefix — global structure a prefix underdetermines — and this
  project has not built such a domain. Doing so is the sharpest follow-up
  available and it would be the real test of the idea.
- **One masking curriculum was tried.** The denoiser trains on uniformly random
  masking, which the ablation showed is why it decodes poorly left to right.
  A curriculum weighted toward prefix-shaped masks would likely close part of
  that particular gap. It was not tried, so "the causal objective wins" is
  established against *this* denoising recipe and not against all of them.
- **One model size.** 824K parameters for both arms. The gap could narrow or
  widen with scale, and nothing here speaks to which.
- **`T` cannot exceed the horizon.** Without re-masking, a round cannot commit
  more than one new position once the schedule is that fine, so the compute
  curve stops at `T = H = 40`. A sampler that re-masks low-confidence
  commitments could spend more, and is untested.
- **Replanning is not inpainting.** The closed-loop numbers use receding-horizon
  replanning on a residual instance for both arms, for the reason given above.
  The inpainting path exists and is tested but carries none of the results.

## Layout

```
src/dfp/
  envs/      base.py (types, the consume/produce shape, Attribution, pad)
             forge.py (dynamics, validate + span attribution)
             solver.py (exact oracle, closed-form requirements)
             generator.py (matched tier families)
  data/      encoding.py (the one encoder both arms share)
             dataset.py (plan corpus, valid-ordering sampler, splits)
  planners/  base.py (Planner interface, CallLedger, random + myopic floors)
             myopic.py (the left-to-right failure mode)
             oracle.py (the ceiling; the only file allowed to import solver)
  eval/      metrics.py (scoring, span buckets, paired bootstrap)
             harness.py (paired arm x tier evaluation)
bench/       validate_env.py (Phase 0 evidence)
             run_baselines.py (Phase 1 floors and ceiling)
tests/       76 tests, including test_contracts.py which reads the import
             graph to enforce the isolation contract
runs/        JSON results
```
