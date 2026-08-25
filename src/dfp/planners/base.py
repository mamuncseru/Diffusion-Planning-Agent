"""The planner interface, and the compute ledger every arm is charged against.

Two rules hold for everything in this package:

**No planner may import the oracle.** `dfp.envs.solver` is off limits to
everything under `dfp.planners` except the sanctioned `oracle` arm, which exists
to measure the ceiling and is excluded from headline numbers. A planner that can
call the solver is not a planner. `tests/test_contracts.py` enforces this by
reading the imports rather than by trusting the comment.

**No planner reports its own cost.** Forward passes and tokens are recorded by
the `CallLedger` the harness owns, not by the arm being measured. An arm that
totals up its own compute can flatter itself, and the whole comparison here
turns on compute being matched.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from ..envs.base import NOOP, Instance


@dataclass
class CallLedger:
    """Compute accounting, owned by the harness and shared across arms."""

    forward_passes: int = 0
    tokens: int = 0
    plans_emitted: int = 0
    seconds: float = 0.0
    by_arm: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def charge(
        self, arm: str, forward_passes: int = 0, tokens: int = 0,
        plans: int = 0, seconds: float = 0.0,
    ) -> None:
        self.forward_passes += forward_passes
        self.tokens += tokens
        self.plans_emitted += plans
        self.seconds += seconds
        d = self.by_arm.setdefault(
            arm, {"forward_passes": 0, "tokens": 0, "plans": 0, "seconds": 0.0}
        )
        d["forward_passes"] += forward_passes
        d["tokens"] += tokens
        d["plans"] += plans
        d["seconds"] += seconds

    def per_plan(self, arm: str) -> Dict[str, float]:
        d = self.by_arm.get(arm)
        if not d or not d["plans"]:
            return {"forward_passes": 0.0, "tokens": 0.0, "seconds": 0.0}
        n = d["plans"]
        return {
            "forward_passes": round(d["forward_passes"] / n, 2),
            "tokens": round(d["tokens"] / n, 2),
            "seconds": round(d["seconds"] / n, 5),
        }

    def reset(self) -> None:
        self.__init__()


class Planner:
    """One arm of the comparison.

    `plan` returns a full horizon-length action sequence. Every arm emits a
    whole plan -- including the autoregressive ones, which build it left to
    right internally. Keeping the output shape identical is what lets one
    scoring path serve all of them.
    """

    name: str = "planner"
    #: Whether this arm reads the instance's true rules. Excluded from headlines.
    is_oracle: bool = False

    def plan(
        self,
        inst: Instance,
        rng: Optional[random.Random] = None,
        ledger: Optional[CallLedger] = None,
        prefix: Sequence[str] = (),
    ) -> List[str]:
        """Emit a plan of exactly `inst.horizon` actions.

        `prefix` is what has already been executed and cannot be changed. It is
        how replanning enters: the diffusion arm clamps those slots and
        re-denoises the rest, the autoregressive arm conditions on them and
        continues. An arm that ignores `prefix` will simply score badly under
        replanning rather than crash.
        """
        raise NotImplementedError


class RandomPlanner(Planner):
    """Uniform sampling over the action vocabulary -- the true floor.

    Worth running even though it will score near zero: it is what "chance" looks
    like on these metrics, and it fixes the bottom of the scale that every other
    number is read against.
    """

    name = "random"

    def __init__(self, p_noop: float = 0.0):
        self.p_noop = p_noop

    def plan(self, inst, rng=None, ledger=None, prefix=()):
        rng = rng or random.Random(inst.seed)
        vocab = inst.domain.vocab()
        plan = list(prefix)[: inst.horizon]
        while len(plan) < inst.horizon:
            plan.append(NOOP if rng.random() < self.p_noop else rng.choice(vocab))
        if ledger:
            ledger.charge(self.name, plans=1)
        return plan


class MyopicPlanner(Planner):
    """The batching, locally-fluent planner from Phase 0, as a first-class arm."""

    name = "myopic"

    def plan(self, inst, rng=None, ledger=None, prefix=()):
        from .myopic import myopic_plan
        rng = rng or random.Random(inst.seed)
        plan = myopic_plan(inst, rng)
        if prefix:
            plan = (list(prefix) + plan)[: inst.horizon]
            plan += [NOOP] * (inst.horizon - len(plan))
        if ledger:
            ledger.charge(self.name, plans=1)
        return plan
