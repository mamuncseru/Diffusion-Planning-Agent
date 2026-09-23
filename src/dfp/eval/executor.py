"""Closed-loop execution with replanning.

Open-loop validation asks whether a plan holds together. This asks whether an
agent finishes the job when the world does not cooperate: crafts fail with
probability `p_fail`, consuming their inputs and producing nothing, and the plan
from that point on is describing a world that no longer exists.

**Replanning is receding-horizon on a residual instance.** When execution
diverges, the harness builds an `Instance` describing the state *now* -- what is
in hand, what is left in the deposits, the same goal -- and asks the planner for
a fresh plan. Both arms get exactly the same mechanism, which matters: if
replanning worked differently for the two, the closed-loop comparison would be
measuring the mechanism rather than the planners.

This is deliberately *not* prefix inpainting, and the reason is worth recording.
Conditioning on the executed prefix alone cannot express what went wrong: a
failed craft and a successful one leave the same action in the history and
completely different inventories. A planner handed only the prefix would replan
against a world it believes exists and does not. The residual instance carries
the true state through the ordinary conditioning vector, so both arms see what
actually happened.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from ..envs.base import FUEL, NOOP, Instance, dep
from ..envs.forge import ForgeEnv, residual_instance
from ..planners.base import CallLedger, Planner


@dataclass
class EpisodeResult:
    instance_id: str
    tier: str
    success: bool
    steps: int
    replans: int
    craft_failures: int
    infeasible_actions: int
    stopped: str                    # goal | out_of_steps | replan_budget
    forward_passes: int = 0


def run_episode(
    inst: Instance,
    planner: Planner,
    rng: Optional[random.Random] = None,
    ledger: Optional[CallLedger] = None,
    replan: bool = True,
    max_replans: int = 8,
) -> EpisodeResult:
    """Execute one episode. `replan=False` runs the first plan open-loop, which
    is what isolates how much of the closed-loop result replanning is buying."""
    rng = rng or random.Random(inst.seed)
    env = ForgeEnv(inst, random.Random(rng.randrange(2**31)))
    before = _passes(ledger, planner.name)

    plan: List[str] = planner.plan(inst, rng, ledger)
    i = 0
    steps = replans = infeasible = 0
    stopped = "out_of_steps"

    while steps < inst.horizon:
        if env.goal_met():
            stopped = "goal"
            break
        if i >= len(plan):
            # The plan ran out before the goal did.
            if not replan or replans >= max_replans:
                break
            replans += 1
            plan, i = planner.plan(residual_instance(inst, env), rng, ledger), 0
            continue

        action = plan[i]
        i += 1
        if action == NOOP:
            continue

        res = env.step(action)
        steps += 1
        diverged = False
        if not res.ok:
            infeasible += 1
            diverged = True
        elif res.craft_failed:
            diverged = True

        if diverged and replan:
            if replans >= max_replans:
                stopped = "replan_budget"
                break
            replans += 1
            plan, i = planner.plan(residual_instance(inst, env), rng, ledger), 0

    if env.goal_met():
        stopped = "goal"
    return EpisodeResult(
        instance_id=inst.instance_id,
        tier=inst.tier,
        success=env.goal_met(),
        steps=steps,
        replans=replans,
        craft_failures=env.craft_failures,
        infeasible_actions=infeasible,
        stopped=stopped,
        forward_passes=_passes(ledger, planner.name) - before,
    )


def _passes(ledger: Optional[CallLedger], arm: str) -> int:
    if not ledger:
        return 0
    return int(ledger.by_arm.get(arm, {}).get("forward_passes", 0))


def aggregate_episodes(results: Sequence[EpisodeResult]) -> Dict[str, object]:
    if not results:
        return {}
    n = len(results)
    stops: Dict[str, int] = {}
    for r in results:
        stops[r.stopped] = stops.get(r.stopped, 0) + 1
    ok = [r for r in results if r.success]
    return {
        "n_episodes": n,
        "success_rate": round(sum(r.success for r in results) / n, 4),
        "mean_replans": round(sum(r.replans for r in results) / n, 3),
        "mean_craft_failures": round(sum(r.craft_failures for r in results) / n, 3),
        "mean_infeasible_actions": round(sum(r.infeasible_actions for r in results) / n, 3),
        "mean_steps_when_successful": round(sum(r.steps for r in ok) / len(ok), 2) if ok else None,
        "mean_forward_passes": round(sum(r.forward_passes for r in results) / n, 1),
        "stopped": stops,
    }
