"""Core types for the `forge` planning domain.

Everything in this domain is one shape of transition:

    consume a multiset of resources, produce a multiset of resources

`GATHER`, `STOKE`, `MAKE` and `NOOP` are all instances of it. Keeping the
single shape is not tidiness for its own sake -- it is what makes failure
attribution exact. Every precondition is "do I hold at least k of r", so every
infeasible action fails for a reason of exactly one kind, and the action that
caused it is whichever earlier action decremented r. That is the quantity this
whole project is built to measure (see `Attribution` below).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

# Pseudo-resources. They live in the same counter as real items so that the
# consume/produce shape -- and therefore the attribution rule -- covers fuel
# and deposit depletion without a special case.
FUEL = "_fuel"


def dep(resource: str) -> str:
    """Key for the remaining yield of `resource`'s deposit."""
    return f"_dep:{resource}"


# --------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------

NOOP = "NOOP"
STOKE = "STOKE"


def gather(resource: str) -> str:
    return f"GATHER:{resource}"


def make(item: str) -> str:
    return f"MAKE:{item}"


@dataclass(frozen=True)
class Recipe:
    """One way -- the only way -- to produce `item`.

    Exactly one recipe per craftable item is a deliberate restriction: it makes
    the total resource requirement of a goal computable in closed form, which is
    what lets the oracle be exact rather than a search that might time out.
    """

    item: str
    inputs: Mapping[str, int]
    furnace: bool = False

    def cost(self) -> Dict[str, int]:
        c = dict(self.inputs)
        if self.furnace:
            c[FUEL] = c.get(FUEL, 0) + 1
        return c


@dataclass(frozen=True)
class Domain:
    """The static rules shared by a family of instances."""

    raws: Tuple[str, ...]
    recipes: Mapping[str, Recipe]
    fuel_per_coal: int = 2
    fuel_source: str = "coal"

    @property
    def items(self) -> Tuple[str, ...]:
        return tuple(self.recipes)

    def vocab(self) -> List[str]:
        """The action vocabulary, in a fixed canonical order.

        Index 0 is NOOP so that a zero-filled plan tensor is a legal (if empty)
        plan, and so padding never has to be a special token the models must
        learn to place.
        """
        v = [NOOP, STOKE]
        v += [gather(r) for r in self.raws]
        v += [make(i) for i in self.recipes]
        return v

    def effect(self, action: str) -> Tuple[Dict[str, int], Dict[str, int]]:
        """(consumes, produces) for `action`. Pure function of the domain."""
        if action == NOOP:
            return {}, {}
        if action == STOKE:
            return {self.fuel_source: 1}, {FUEL: self.fuel_per_coal}
        verb, _, arg = action.partition(":")
        if verb == "GATHER":
            return {dep(arg): 1}, {arg: 1}
        if verb == "MAKE":
            return dict(self.recipes[arg].cost()), {arg: 1}
        raise ValueError(f"unknown action: {action!r}")


# --------------------------------------------------------------------------
# Instances
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Instance:
    """A single task: what is stocked, what is wanted, how long you have."""

    instance_id: str
    tier: str
    domain: Domain
    deposits: Mapping[str, int]
    start_inventory: Mapping[str, int]
    goal: Mapping[str, int]
    horizon: int
    capacity: int
    p_fail: float = 0.0
    seed: int = 0
    optimal_len: Optional[int] = None

    def initial(self) -> Dict[str, int]:
        s: Dict[str, int] = {dep(r): int(n) for r, n in self.deposits.items()}
        for r, n in self.start_inventory.items():
            s[r] = s.get(r, 0) + int(n)
        return s


# --------------------------------------------------------------------------
# Failure attribution -- the instrument this project exists to read
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Attribution:
    """Why an action was infeasible, and how far away the cause was.

    `span` is the headline. An autoregressive sampler commits to a prefix and
    cannot revise it; a whole-sequence denoiser can. If that difference is real,
    it shows up as a violation rate that grows with `span` for one and stays
    flat for the other. If both grow, the premise of the project is wrong, and
    that is the finding.
    """

    index: int          # where the plan broke
    action: str
    resource: str       # what was short
    shortfall: int
    cause_index: Optional[int]   # earliest earlier action that consumed it
    span: int           # index - cause_index, or index when never acquired
    never_acquired: bool


@dataclass
class PlanReport:
    """Result of validating a whole plan open-loop, without executing it."""

    feasible: bool
    length: int                  # non-NOOP actions
    goal_met: bool
    first_violation: Optional[Attribution]
    violations: List[Attribution] = field(default_factory=list)
    final_inventory: Dict[str, int] = field(default_factory=dict)
    prefix_ok: int = 0           # actions executed before the first violation

    @property
    def valid(self) -> bool:
        return self.feasible and self.goal_met


@dataclass
class StepResult:
    ok: bool
    reason: str = ""
    attribution: Optional[Attribution] = None
    craft_failed: bool = False   # stochastic loss: inputs consumed, no output


def counts_to_str(c: Mapping[str, int], hide_internal: bool = True) -> str:
    parts = [
        f"{k}x{v}"
        for k, v in sorted(c.items())
        if v and not (hide_internal and k.startswith("_dep:"))
    ]
    return " ".join(parts) if parts else "(empty)"


def plan_length(plan: Sequence[str]) -> int:
    return sum(1 for a in plan if a != NOOP)


class Unsolvable(Exception):
    """Raised when an instance admits no plan, or a plan will not fit."""


def pad(plan: Sequence[str], horizon: int) -> List[str]:
    """Pad to the fixed horizon with NOOP.

    Lives here rather than beside the solver so that planners can shape their
    output without importing the oracle. That is not a stylistic preference:
    `tests/test_contracts.py` reads the import graph, and a planner that reaches
    into `solver` for any reason fails the isolation contract.
    """
    p = list(plan)
    if len(p) > horizon:
        raise Unsolvable(f"plan of {len(p)} exceeds horizon {horizon}")
    return p + [NOOP] * (horizon - len(p))
