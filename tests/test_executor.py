"""Closed-loop execution and replanning.

The property that matters most is that replanning is the *same mechanism* for
every arm. If it were not, the closed-loop comparison would be measuring the
replanning machinery rather than the planners.
"""

import random

import pytest

from dfp.envs import FUEL, NOOP, ForgeEnv, dep, families, solve
from dfp.eval.executor import (
    aggregate_episodes, residual_instance, run_episode,
)
from dfp.planners import CallLedger, MyopicPlanner, OraclePlanner, RandomPlanner

FAMS = families(20, seed0=2_000_000)
STOCH = families(20, seed0=2_000_000, p_fail=0.05, deposit_bonus=3)


# -- residual instances ----------------------------------------------------

def test_residual_restates_the_task_from_the_current_state():
    inst = FAMS[0]["medium"]
    env = ForgeEnv(inst)
    for a in solve(inst)[:6]:
        if a != NOOP:
            env.step(a)
    r = residual_instance(inst, env)
    assert r.goal == inst.goal and r.capacity == inst.capacity
    assert r.start_inventory == {k: v for k, v in env.inv.items()
                                if v > 0 and not k.startswith("_dep:")}
    for raw in inst.domain.raws:
        assert r.deposits[raw] == env.inv.get(dep(raw), 0)


def test_residual_drops_the_oracle_length():
    """A stale optimal_len would be worse than none, and it is an oracle field."""
    inst = FAMS[0]["medium"]
    assert residual_instance(inst, ForgeEnv(inst)).optimal_len is None


def test_residual_carries_remaining_fuel_into_the_start_stock():
    inst = FAMS[0]["easy"]
    env = ForgeEnv(inst)
    env.inv["coal"] = env.inv.get("coal", 0) + 1
    env.step("STOKE")
    r = residual_instance(inst, env)
    assert r.start_inventory.get(FUEL, 0) == inst.domain.fuel_per_coal


def test_residual_at_step_zero_reproduces_the_instance():
    inst = FAMS[0]["hard"]
    r = residual_instance(inst, ForgeEnv(inst))
    assert dict(r.start_inventory) == {k: v for k, v in inst.initial().items()
                                       if v > 0 and not k.startswith("_dep:")}
    assert ForgeEnv(r).validate(solve(r)).valid


# -- episodes --------------------------------------------------------------

def test_oracle_succeeds_deterministically_without_replanning():
    for f in FAMS:
        r = run_episode(f["medium"], OraclePlanner(), replan=False)
        assert r.success and r.stopped == "goal"
        assert r.replans == 0 and r.craft_failures == 0


def test_random_never_succeeds():
    rs = [run_episode(f["hard"], RandomPlanner(), random.Random(1), replan=False)
          for f in FAMS]
    assert not any(r.success for r in rs)


def test_replanning_recovers_from_craft_failures():
    """The whole reason the closed loop exists."""
    arm = OraclePlanner(shuffle=True)
    open_loop = [run_episode(f["medium"], arm, random.Random(f["medium"].seed),
                             replan=False) for f in STOCH]
    closed = [run_episode(f["medium"], arm, random.Random(f["medium"].seed),
                          replan=True, max_replans=12) for f in STOCH]
    assert sum(r.success for r in closed) > sum(r.success for r in open_loop)


def test_craft_failures_are_recorded_even_when_the_episode_succeeds():
    rs = [run_episode(f["medium"], OraclePlanner(shuffle=True),
                      random.Random(f["medium"].seed), replan=True, max_replans=12)
          for f in STOCH]
    assert any(r.craft_failures > 0 for r in rs)


def test_replan_budget_is_enforced():
    rs = [run_episode(f["hard"], RandomPlanner(), random.Random(2),
                      replan=True, max_replans=2) for f in FAMS]
    assert all(r.replans <= 2 for r in rs)
    assert any(r.stopped == "replan_budget" for r in rs)


def test_steps_never_exceed_the_horizon():
    for f in FAMS:
        for arm in (RandomPlanner(), MyopicPlanner(), OraclePlanner()):
            r = run_episode(f["medium"], arm, random.Random(3), replan=True)
            assert r.steps <= f["medium"].horizon


def test_replanning_compute_is_charged_to_the_ledger():
    """An arm that replans a lot must pay for it in the compute table."""
    led = CallLedger()
    r = run_episode(STOCH[0]["medium"], MyopicPlanner(), random.Random(0), led,
                    replan=True, max_replans=6)
    assert led.by_arm["myopic"]["plans"] == r.replans + 1


def test_aggregate_reports_stop_reasons_that_sum_to_the_episodes():
    rs = [run_episode(f["medium"], MyopicPlanner(), random.Random(4), replan=True)
          for f in FAMS]
    a = aggregate_episodes(rs)
    assert a["n_episodes"] == len(rs) == sum(a["stopped"].values())
    assert 0.0 <= a["success_rate"] <= 1.0


def test_aggregate_of_nothing_is_empty_not_a_crash():
    assert aggregate_episodes([]) == {}
