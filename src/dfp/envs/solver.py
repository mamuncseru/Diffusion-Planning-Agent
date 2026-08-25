"""Exact oracle for `forge`.

Two jobs, and it is important they are the same code:

1. **Ceiling.** The best any planner could do. Reported, but excluded from every
   headline comparison -- it reads the instance's rules directly, which no
   planner is allowed to do.
2. **Training data.** The plans the diffusion model and the autoregressive
   transformer both learn from. Both arms get the *same* generator output, so a
   win cannot be a data advantage.

Because every craftable item has exactly one recipe, the resource requirement of
a goal unrolls in closed form rather than needing search. That matters: an oracle
that is a search is an oracle that can time out, and a ceiling that sometimes
fails to be computed is not a ceiling.

The optimal *length* is forced -- one action per unit produced, gathered, or
stoked -- so every optimal plan has the same length and they differ only in
order. That is the useful part. It means "plan quality" separates cleanly into
feasibility and length, and it means the target distribution is genuinely
multimodal: many correct orderings, no single right answer. Multimodality is
exactly the setting where whole-sequence generation is claimed to beat
left-to-right sampling, so the domain puts that claim where it can be tested.
"""

from __future__ import annotations

import random
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .base import (
    FUEL, NOOP, STOKE, Domain, Instance, Unsolvable, dep, gather, make, pad,
)
from .forge import ForgeEnv, held


def topo_order(domain: Domain) -> List[str]:
    """Craftable items, dependencies first."""
    order: List[str] = []
    seen: Dict[str, int] = {}

    def visit(x: str) -> None:
        if seen.get(x) == 2:
            return
        if seen.get(x) == 1:
            raise Unsolvable(f"recipe cycle at {x}")
        seen[x] = 1
        for r in domain.recipes[x].inputs:
            if r in domain.recipes:
                visit(r)
        seen[x] = 2
        order.append(x)

    for x in domain.recipes:
        visit(x)
    return order


def requirements(inst: Instance) -> Dict[str, int]:
    """How many of each item must be *crafted*, and how many raws gathered.

    Returns a dict over craftable items plus raws plus the special keys
    `STOKE` (number of stoking actions) and `_len` (optimal plan length).
    """
    d = inst.domain
    order = topo_order(d)
    start = dict(inst.start_inventory)

    required: Dict[str, int] = {k: int(v) for k, v in inst.goal.items()}
    to_make: Dict[str, int] = {}

    # Walk consumers before producers so a required count is final when used.
    for x in reversed(order):
        n = max(0, required.get(x, 0) - start.get(x, 0))
        to_make[x] = n
        if not n:
            continue
        rec = d.recipes[x]
        for r, k in rec.inputs.items():
            required[r] = required.get(r, 0) + n * k

    furnace_makes = sum(n for x, n in to_make.items() if d.recipes[x].furnace)
    fuel_have = start.get(FUEL, 0)
    stokes = max(0, -(-(furnace_makes - fuel_have) // d.fuel_per_coal))
    required[d.fuel_source] = required.get(d.fuel_source, 0) + stokes

    gathers: Dict[str, int] = {}
    for r in d.raws:
        n = max(0, required.get(r, 0) - start.get(r, 0))
        if n > inst.deposits.get(r, 0):
            raise Unsolvable(f"deposit of {r} short by {n - inst.deposits.get(r, 0)}")
        gathers[r] = n

    out: Dict[str, int] = {f"make:{k}": v for k, v in to_make.items() if v}
    out.update({f"gather:{k}": v for k, v in gathers.items() if v})
    out["STOKE"] = stokes
    out["_len"] = sum(gathers.values()) + stokes + sum(to_make.values())
    return out


def solve(inst: Instance, rng: Optional[random.Random] = None, shuffle: bool = False) -> List[str]:
    """A just-in-time optimal plan, padded with NOOP to the horizon.

    Just-in-time -- gather a resource only when the next craft needs it -- is
    what keeps peak holdings low enough to fit under the carrying capacity. With
    `shuffle`, ties in the crafting order are broken randomly, which is how the
    training set gets several different optimal plans for the same instance
    instead of one canonical answer the models could memorise.
    """
    d = inst.domain
    rng = rng or random.Random(inst.seed)
    req = requirements(inst)
    if req["_len"] > inst.horizon:
        raise Unsolvable(f"optimal length {req['_len']} exceeds horizon {inst.horizon}")

    inv: Dict[str, int] = inst.initial()
    plan: List[str] = []
    # Units already delivered toward the goal. They are in inventory but must
    # not be spent again: a goal of {scope, wire} needs two wires, because
    # `scope` consumes one and the other has to still be in hand at the end.
    # Without this, a later target quietly eats an earlier target's output and
    # the plan comes out several actions short of optimal, having "achieved"
    # the goal by double-counting.
    reserved: Dict[str, int] = {}

    def avail(r: str) -> int:
        return inv.get(r, 0) - reserved.get(r, 0)

    def acquire(r: str, k: int) -> None:
        """Get available `r` up to at least k, crafting or gathering as needed."""
        while avail(r) < k:
            if r == FUEL:
                acquire(d.fuel_source, 1)
                inv[d.fuel_source] -= 1
                inv[FUEL] = inv.get(FUEL, 0) + d.fuel_per_coal
                plan.append(STOKE)
            elif r in d.recipes:
                build(r)
            else:
                if inv.get(dep(r), 0) <= 0:
                    raise Unsolvable(f"deposit of {r} exhausted")
                inv[dep(r)] -= 1
                inv[r] = inv.get(r, 0) + 1
                plan.append(gather(r))

    def build(x: str) -> None:
        """Acquire this recipe's costs, re-checking after every acquisition.

        Acquiring each input once is not enough, because inputs can consume each
        other. `gear` needs a `steel` and an `ingot_iron`, and making the `steel`
        itself burns an `ingot_iron`; so does stoking the furnace burn the coal a
        recipe wanted as a direct input. Satisfying inputs one at a time and
        never looking back double-spends exactly those shared resources, which
        silently produces a plan several actions short of optimal that fails
        much later at the shared item. Re-checking closes it.
        """
        rec = d.recipes[x]
        cost = rec.cost()
        for _ in range(2 * sum(cost.values()) + 8):
            missing = [(r, k) for r, k in cost.items() if avail(r) < k]
            if not missing:
                break
            if shuffle and len(missing) > 1:
                rng.shuffle(missing)
            r, k = missing[0]
            acquire(r, k)
        else:
            raise Unsolvable(f"could not satisfy inputs for {x}")
        for r, k in cost.items():
            inv[r] = inv.get(r, 0) - k
        inv[x] = inv.get(x, 0) + 1
        plan.append(make(x))

    targets: List[str] = []
    for x, n in inst.goal.items():
        targets += [x] * max(0, n - inst.start_inventory.get(x, 0))
    if shuffle:
        rng.shuffle(targets)
    for x in targets:
        if x in d.recipes:
            build(x)
        else:
            acquire(x, 1)
        reserved[x] = reserved.get(x, 0) + 1

    return pad(plan, inst.horizon)


def peak_held(inst: Instance, plan: Sequence[str]) -> int:
    """Largest number of items carried at once while replaying `plan`."""
    inv = inst.initial()
    peak = held(inv)
    for a in plan:
        if a == NOOP:
            continue
        consumes, produces = inst.domain.effect(a)
        for r, k in consumes.items():
            inv[r] = inv.get(r, 0) - k
        for r, k in produces.items():
            inv[r] = inv.get(r, 0) + k
        peak = max(peak, held(inv))
    return peak


def verify(inst: Instance, plan: Sequence[str]) -> bool:
    """Replay through the real dynamics, not a second copy of the rules."""
    report = ForgeEnv(inst).validate(plan)
    return report.valid


def batch_peak(inst: Instance) -> int:
    """Units held at once by stocking up for one goal target before crafting.

    A structural property of the recipe DAG, not of any particular agent: it is
    simply how much a plan carries if it gathers everything one target needs
    before it starts building. The carrying capacity of a tier is set by
    interpolating between this and `peak_held` of the just-in-time plan, so
    difficulty is expressed in the domain's own terms rather than as a slack
    constant nobody can interpret.
    """
    d = inst.domain
    worst = 0
    for target, n in inst.goal.items():
        if target not in d.recipes:
            worst = max(worst, n)
            continue
        need: Dict[str, int] = {}
        furnace_makes = 0
        stack: List[Tuple[str, int]] = [(target, 1)]
        while stack:
            x, k = stack.pop()
            if x not in d.recipes:
                need[x] = need.get(x, 0) + k
                continue
            rec = d.recipes[x]
            if rec.furnace:
                furnace_makes += k
            for r, c in rec.inputs.items():
                stack.append((r, c * k))
        if furnace_makes:
            f = d.fuel_source
            need[f] = need.get(f, 0) + -(-furnace_makes // d.fuel_per_coal)
        worst = max(worst, sum(need.values()))
    return worst
