"""A deliberately myopic planner -- a stand-in for the left-to-right failure mode.

It is not a strawman built to lose. It is a model of how a sequence model that
emits actions one at a time actually behaves, and the modelling choice that
matters is **batching**. A left-to-right sampler is fluent locally: having just
emitted `GATHER:iron`, the highest-probability continuation is another
`GATHER:iron`. So it stocks up for whatever it is working on, then crafts.

Every mistake that follows is a consequence of that one habit, and none of them
is visible at the point it is made:

1. **Capacity overflow.** Batched gathering peaks high. The plan is carrying six
   things when it is allowed five, and the action that breaks is the one twenty
   steps later that needed one more slot.
2. **Deposit exhaustion.** It sizes each goal's needs on its own, so a resource
   two goals share gets counted twice and the deposit runs dry late.
3. **Coal misallocation.** Coal is both furnace fuel and a direct input to
   `steel`. Budgeting it per-subtree rather than per-plan means the coal a later
   `steel` needed has already gone up the chimney.

Each is a globally-scoped fact, and a planner that emits token by token has
nowhere to keep one. That is the whole hypothesis under test: whole-sequence
denoising has somewhere to keep them, and left-to-right decoding does not.

Used in Phase 0 to show the environment has the coupling it advertises, and kept
afterwards as a floor.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional

from ..envs.base import FUEL, NOOP, STOKE, Domain, Instance, gather, make
from ..envs.solver import pad


def _subtree_need(d: Domain, item: str, n: int) -> Dict[str, int]:
    """Raw resources for `n` of `item`, counted as if nothing else existed.

    "As if nothing else existed" is the myopia. Inventory in hand is ignored and
    so is every other goal, which is what makes shared resources double-counted.
    """
    need: Dict[str, int] = {}
    furnace_makes = 0
    stack = [(item, n)]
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
        need[d.fuel_source] = need.get(d.fuel_source, 0) + -(-furnace_makes // d.fuel_per_coal)
    return need


def myopic_plan(inst: Instance, rng: Optional[random.Random] = None) -> List[str]:
    d = inst.domain
    rng = rng or random.Random(inst.seed)
    plan: List[str] = []
    inv: Dict[str, int] = dict(inst.start_inventory)

    targets: List[str] = []
    for x, n in inst.goal.items():
        targets += [x] * max(0, n - inst.start_inventory.get(x, 0))
    rng.shuffle(targets)

    for target in targets:
        # Phase 1: stock up. Fluent, local, and blind to what is already held
        # and to what the other targets will want.
        need = _subtree_need(d, target, 1)
        for r in sorted(need, key=lambda k: (rng.random(),)):
            for _ in range(need[r]):
                plan.append(gather(r))
                inv[r] = inv.get(r, 0) + 1
        # Phase 2: build bottom-up, stoking whenever the furnace happens to be
        # cold. Whether that coal was spoken for by a later `steel` is not a
        # question this planner is able to ask.
        for x in _build_order(d, target):
            rec = d.recipes[x]
            if rec.furnace and inv.get(FUEL, 0) < 1:
                inv[d.fuel_source] = inv.get(d.fuel_source, 0) - 1
                inv[FUEL] = inv.get(FUEL, 0) + d.fuel_per_coal
                plan.append(STOKE)
            for r, k in rec.cost().items():
                inv[r] = inv.get(r, 0) - k
            inv[x] = inv.get(x, 0) + 1
            plan.append(make(x))

    return pad(plan[: inst.horizon], inst.horizon)


def _build_order(d: Domain, target: str) -> List[str]:
    """Every craft needed for one `target`, dependencies first, with repeats."""
    out: List[str] = []

    def visit(x: str, n: int) -> None:
        if x not in d.recipes:
            return
        for r, k in d.recipes[x].inputs.items():
            visit(r, k * n)
        out.extend([x] * n)

    visit(target, 1)
    return out
