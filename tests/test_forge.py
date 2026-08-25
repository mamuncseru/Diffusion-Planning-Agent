"""Dynamics and, above all, failure attribution.

The span numbers are the instrument the whole project reads, so they are tested
against hand-built plans whose correct answer can be worked out by eye rather
than only against generated ones.
"""

import pytest

from dfp.envs.base import (
    FUEL, NOOP, STOKE, Domain, Instance, Recipe, dep, gather, make,
)
from dfp.envs.forge import CAPACITY, ForgeEnv, held

D = Domain(
    raws=("coal", "iron"),
    recipes={"ingot": Recipe("ingot", {"iron": 2}, furnace=True)},
    fuel_per_coal=2,
)


def inst(deposits=None, start=None, goal=None, capacity=10, horizon=12, p_fail=0.0):
    return Instance(
        instance_id="t", tier="test", domain=D,
        deposits=deposits or {"coal": 5, "iron": 5},
        start_inventory=start or {},
        goal=goal or {"ingot": 1},
        horizon=horizon, capacity=capacity, p_fail=p_fail, seed=0,
    )


def test_effect_is_consume_produce():
    assert D.effect(NOOP) == ({}, {})
    assert D.effect(STOKE) == ({"coal": 1}, {FUEL: 2})
    assert D.effect(gather("iron")) == ({dep("iron"): 1}, {"iron": 1})
    assert D.effect(make("ingot")) == ({"iron": 2, FUEL: 1}, {"ingot": 1})


def test_vocab_is_stable_and_noop_is_zero():
    v = D.vocab()
    assert v[0] == NOOP and v == D.vocab()
    assert set(v) == {NOOP, STOKE, "GATHER:coal", "GATHER:iron", "MAKE:ingot"}


def test_valid_plan_reaches_goal():
    plan = [gather("coal"), STOKE, gather("iron"), gather("iron"), make("ingot")]
    r = ForgeEnv(inst()).validate(plan)
    assert r.valid and r.feasible and r.goal_met
    assert r.length == 5 and not r.violations


def test_noop_padding_is_free():
    plan = [gather("coal"), STOKE, gather("iron"), gather("iron"), make("ingot")]
    r = ForgeEnv(inst()).validate(plan + [NOOP] * 7)
    assert r.valid and r.length == 5


def test_goal_unmet_is_not_a_violation():
    """A plan can be perfectly feasible and still not do the job."""
    r = ForgeEnv(inst()).validate([gather("coal"), NOOP])
    assert r.feasible and not r.goal_met and not r.valid


# -- attribution -----------------------------------------------------------

def test_span_points_at_the_earliest_consumer():
    """Deposit holds one coal; the second GATHER is caused by the first."""
    r = ForgeEnv(inst(deposits={"coal": 1, "iron": 5})).validate(
        [gather("coal"), NOOP, NOOP, gather("coal")]
    )
    v = r.first_violation
    assert v.index == 3 and v.resource == dep("coal")
    assert v.cause_index == 0 and v.span == 3 and not v.never_acquired


def test_span_blames_the_earliest_of_several_consumers():
    """Three consumers, and the span is the distance to the furthest back."""
    r = ForgeEnv(inst(deposits={"coal": 3, "iron": 9})).validate(
        [gather("coal")] * 3 + [NOOP] * 4 + [gather("coal")]
    )
    v = r.first_violation
    assert v.cause_index == 0 and v.index == 7 and v.span == 7


def test_never_acquired_spans_the_whole_prefix():
    """Nothing ever took the resource, so the fix could go anywhere before it."""
    r = ForgeEnv(inst()).validate([NOOP, NOOP, NOOP, STOKE])
    v = r.first_violation
    assert v.resource == "coal" and v.cause_index is None
    assert v.never_acquired and v.span == 3


def test_capacity_violation_blames_the_oldest_thing_still_held():
    r = ForgeEnv(inst(capacity=2)).validate(
        [gather("iron"), gather("iron"), gather("coal")]
    )
    v = r.first_violation
    assert v.index == 2 and v.resource == CAPACITY
    assert v.cause_index == 0 and v.span == 2


def test_capacity_counts_items_but_not_fuel_or_deposits():
    e = ForgeEnv(inst(capacity=1))
    assert held({"iron": 1, FUEL: 9, dep("coal"): 9}) == 1
    # Two iron in hand, spent on a craft, leaves one ingot: net holding falls.
    r = e.validate([gather("iron")])
    assert r.feasible


def test_walk_continues_past_a_violation():
    """One early mistake must not mask every later one, or spans are unreadable."""
    r = ForgeEnv(inst(deposits={"coal": 0, "iron": 0})).validate(
        [gather("coal"), gather("iron"), gather("coal")]
    )
    assert len(r.violations) == 3
    assert [v.index for v in r.violations] == [0, 1, 2]


def test_prefix_ok_counts_only_the_clean_run():
    r = ForgeEnv(inst(deposits={"coal": 1, "iron": 5})).validate(
        [gather("coal"), gather("iron"), gather("coal"), gather("iron")]
    )
    assert r.prefix_ok == 2


def test_unknown_action_is_a_violation_not_a_crash():
    r = ForgeEnv(inst()).validate(["MAKE:nonexistent", "FLY:away"])
    assert len(r.violations) == 2
    assert all(v.resource == "_unknown_action" for v in r.violations)


# -- execution -------------------------------------------------------------

def test_step_rejects_infeasible_without_mutating():
    e = ForgeEnv(inst())
    before = dict(e.inv)
    assert not e.step(STOKE).ok
    assert e.inv == before and e.t == 0


def test_step_respects_capacity():
    e = ForgeEnv(inst(capacity=1))
    assert e.step(gather("iron")).ok
    assert not e.step(gather("coal")).ok


def test_craft_failure_consumes_inputs_but_makes_nothing():
    e = ForgeEnv(inst(p_fail=1.0))
    for a in (gather("coal"), STOKE, gather("iron"), gather("iron")):
        assert e.step(a).ok
    res = e.step(make("ingot"))
    assert res.ok and res.craft_failed
    assert e.inv.get("ingot", 0) == 0
    # Inputs and one furnace charge are spent. One STOKE yields two charges, so
    # the second charge survives -- the loss is the ore and the coal, not the fire.
    assert e.inv.get("iron", 0) == 0 and e.inv.get(FUEL, 0) == 1


def test_validate_never_rolls_dice():
    """Open-loop scoring must not depend on luck, even at p_fail=1."""
    plan = [gather("coal"), STOKE, gather("iron"), gather("iron"), make("ingot")]
    assert ForgeEnv(inst(p_fail=1.0)).validate(plan).valid


def test_reset_restores_start_inventory():
    e = ForgeEnv(inst(start={"iron": 2}))
    e.step(gather("coal"))
    e.reset()
    assert e.inv.get("iron") == 2 and e.t == 0 and e.history == []
