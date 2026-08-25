"""The ceiling arm.

This is the one file under `dfp.planners` permitted to import the solver, and it
does so precisely because its job is to read the true rules. It appears in every
table and in no headline claim: comparing a learned planner to it says how much
room is left, not whether one decoding order beats another.
"""

from __future__ import annotations

import random
from typing import List, Optional, Sequence

from ..envs.base import NOOP, Instance, Unsolvable
from ..envs.forge import ForgeEnv
from ..envs.solver import solve
from .base import CallLedger, Planner


class OraclePlanner(Planner):
    """The ceiling. Emits a *verified* plan, or the best it can do.

    Shuffled solving proposes an ordering; the environment decides whether it
    survives. The just-in-time solver does not model carrying capacity, so at
    tight tiers a minority of orderings overflow it. A ceiling that sometimes
    emits an infeasible plan understates the ceiling, so this retries and falls
    back to the canonical just-in-time ordering, which is the one construction
    guaranteed to fit.
    """

    name = "oracle"
    is_oracle = True

    def __init__(self, shuffle: bool = False, tries: int = 8):
        self.shuffle = shuffle
        self.tries = tries

    def plan(self, inst, rng=None, ledger=None, prefix=()):
        rng = rng or random.Random(inst.seed)
        env = ForgeEnv(inst)
        plan = None
        if self.shuffle:
            for _ in range(self.tries):
                try:
                    cand = solve(inst, rng, shuffle=True)
                except Unsolvable:
                    continue
                if env.validate(cand).valid:
                    plan = cand
                    break
        if plan is None:
            try:
                plan = solve(inst)
            except Unsolvable:
                plan = [NOOP] * inst.horizon
        if prefix:
            plan = (list(prefix) + plan)[: inst.horizon]
            plan += [NOOP] * (inst.horizon - len(plan))
        if ledger:
            ledger.charge(self.name, plans=1)
        return plan
