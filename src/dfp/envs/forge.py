"""The `forge` environment: a resource-crafting task built so that a plan can
be locally sensible everywhere and globally infeasible.

Why this domain and not a gridworld: navigation would add plan length that both
planners handle identically, diluting the only signal this project is after.
`forge` has no geometry. What it has is three couplings that reach across a
plan:

1. **A dual-purpose resource.** `coal` is both the furnace's fuel and a direct
   input to some late recipes. Spending it one way early starves the other way
   late, and nothing local flags the mistake.
2. **A carrying capacity.** You cannot gather everything up front, so the order
   of the plan is constrained, not just its contents.
3. **Finite deposits.** Over-gathering is not free.

Each one makes the cause of a failure sit arbitrarily far from where it bites,
and `validate` reports exactly how far.
"""

from __future__ import annotations

import dataclasses
import random
from typing import Dict, List, Mapping, Optional, Sequence

from .base import (
    FUEL,
    NOOP,
    STOKE,
    Attribution,
    Instance,
    PlanReport,
    StepResult,
    dep,
)

CAPACITY = "_capacity"


def held(inv: Mapping[str, int]) -> int:
    """Units counting against carrying capacity: real items only."""
    return sum(v for k, v in inv.items() if not k.startswith("_") and v > 0)


class ForgeEnv:
    """Dynamics for one `Instance`.

    Two entry points, deliberately separate:

    - `validate(plan)` -- deterministic, open-loop. Does this whole plan hold
      together? This is what measures *global coherence*, and it never rolls
      dice, because a plan should not be scored on luck.
    - `step(action)` -- stateful, stochastic. This is execution, where crafts
      can fail and replanning earns its keep.
    """

    def __init__(self, instance: Instance, rng: Optional[random.Random] = None):
        self.inst = instance
        self.domain = instance.domain
        self.rng = rng or random.Random(instance.seed)
        self.reset()

    # -- execution ---------------------------------------------------------

    def reset(self) -> Dict[str, int]:
        self.inv: Dict[str, int] = self.inst.initial()
        self.t = 0
        self.craft_failures = 0
        self.history: List[str] = []
        return dict(self.inv)

    def goal_met(self, inv: Optional[Mapping[str, int]] = None) -> bool:
        inv = self.inv if inv is None else inv
        return all(inv.get(k, 0) >= n for k, n in self.inst.goal.items())

    def done(self) -> bool:
        return self.goal_met() or self.t >= self.inst.horizon

    def step(self, action: str) -> StepResult:
        """Apply one action to the live state. Crafts may fail stochastically."""
        consumes, produces = self.domain.effect(action)
        short = _shortfall(self.inv, consumes)
        if short is not None:
            r, k = short
            return StepResult(False, f"short {k}x {r}")
        if held(self.inv) + _net_held(consumes, produces) > self.inst.capacity:
            return StepResult(False, "over capacity")

        for r, k in consumes.items():
            self.inv[r] = self.inv.get(r, 0) - k
        failed = False
        if action.startswith("MAKE:") and self.rng.random() < self.inst.p_fail:
            # Inputs and the furnace charge are spent; the output is not made.
            # This is the only source of randomness, and it is what makes
            # replanning something other than decoration.
            failed = True
            self.craft_failures += 1
        else:
            for r, k in produces.items():
                self.inv[r] = self.inv.get(r, 0) + k
        self.t += 1
        self.history.append(action)
        return StepResult(True, "craft failed" if failed else "", craft_failed=failed)

    # -- open-loop validation ---------------------------------------------

    def validate(
        self, plan: Sequence[str], inv: Optional[Mapping[str, int]] = None
    ) -> PlanReport:
        """Replay `plan` deterministically and attribute every violation.

        Violations do not stop the walk. After a violation the offending action
        is skipped and the walk continues, so a single early mistake does not
        mask everything downstream -- otherwise every plan would report exactly
        one violation and the span distribution would be unreadable.
        """
        state: Dict[str, int] = dict(self.inst.initial() if inv is None else inv)
        # Provenance: which action indices took units out of / put units into r.
        consumers: Dict[str, List[int]] = {}
        producers: Dict[str, List[int]] = {}
        violations: List[Attribution] = []
        prefix_ok = 0
        clean_prefix = True

        for i, action in enumerate(plan):
            if action == NOOP:
                if clean_prefix:
                    prefix_ok += 1
                continue
            try:
                consumes, produces = self.domain.effect(action)
            except (ValueError, KeyError):
                a = Attribution(i, action, "_unknown_action", 1, None, 0, True)
                violations.append(a)
                clean_prefix = False
                continue

            short = _shortfall(state, consumes)
            if short is not None:
                r, k = short
                violations.append(
                    _attribute(i, action, r, k, consumers.get(r, []))
                )
                clean_prefix = False
                continue
            if held(state) + _net_held(consumes, produces) > self.inst.capacity:
                over = held(state) + _net_held(consumes, produces) - self.inst.capacity
                earliest = [
                    producers[r][0]
                    for r in state
                    if state.get(r, 0) > 0 and not r.startswith("_") and producers.get(r)
                ]
                cause = min(earliest) if earliest else None
                violations.append(
                    Attribution(
                        i, action, CAPACITY, over, cause,
                        i - cause if cause is not None else i, cause is None,
                    )
                )
                clean_prefix = False
                continue

            for r, k in consumes.items():
                state[r] = state.get(r, 0) - k
                consumers.setdefault(r, []).append(i)
            for r, k in produces.items():
                state[r] = state.get(r, 0) + k
                producers.setdefault(r, []).append(i)
            if clean_prefix:
                prefix_ok += 1

        goal = all(state.get(k, 0) >= n for k, n in self.inst.goal.items())
        return PlanReport(
            feasible=not violations,
            length=sum(1 for a in plan if a != NOOP),
            goal_met=goal,
            first_violation=violations[0] if violations else None,
            violations=violations,
            final_inventory={k: v for k, v in state.items() if v},
            prefix_ok=prefix_ok,
        )


def _shortfall(inv: Mapping[str, int], consumes: Mapping[str, int]):
    """First resource the state cannot cover, in a deterministic order."""
    for r in sorted(consumes):
        k = consumes[r]
        if inv.get(r, 0) < k:
            return r, k - inv.get(r, 0)
    return None


def _net_held(consumes: Mapping[str, int], produces: Mapping[str, int]) -> int:
    gain = sum(v for k, v in produces.items() if not k.startswith("_"))
    loss = sum(v for k, v in consumes.items() if not k.startswith("_"))
    return gain - loss


def _attribute(
    index: int, action: str, resource: str, shortfall: int, consumers: Sequence[int]
) -> Attribution:
    """Blame the *earliest* prior consumer of the missing resource.

    Earliest, not latest, because span should measure how far back a fix has to
    reach. If three actions each took a unit of coal, correcting any one of them
    would do -- but the honest statement of the difficulty is the distance to
    the furthest-back option, since that is the width of the window a planner
    must hold in view. Where the resource was never acquired at all, the fix can
    go anywhere in the prefix, so the span is the whole prefix.
    """
    if consumers:
        cause = consumers[0]
        return Attribution(index, action, resource, shortfall, cause, index - cause, False)
    return Attribution(index, action, resource, shortfall, None, index, True)


def residual_instance(inst: Instance, env: "ForgeEnv") -> Instance:
    """The same task, restated from where the agent now stands.

    Used for two things that are really one thing: replanning after execution
    diverges, and generating training examples that start mid-episode. Both need
    a task description of the *current* state expressible through the ordinary
    conditioning vector.

    `optimal_len` is dropped rather than recomputed. It is an oracle quantity,
    no planner ever receives it, and a stale one would be worse than none.
    """
    start: Dict[str, int] = {
        k: v for k, v in env.inv.items() if v > 0 and not k.startswith("_dep:")
    }
    deposits = {r: max(0, env.inv.get(dep(r), 0)) for r in inst.domain.raws}
    return dataclasses.replace(
        inst, deposits=deposits, start_inventory=start, optimal_len=None
    )
