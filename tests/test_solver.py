"""The oracle, which is both the ceiling and the source of training data.

If it is wrong in the optimistic direction every headline number is inflated;
if it is wrong in the pessimistic direction the ceiling is not a ceiling. So it
is checked against the environment's own `validate` rather than against a
second implementation of the rules.
"""

import random

import pytest

from dfp.envs.base import FUEL, NOOP, Domain, Instance, Recipe, gather, make
from dfp.envs.forge import ForgeEnv
from dfp.envs.generator import FORGE_V1, families
from dfp.envs.solver import (
    Unsolvable, batch_peak, pad, peak_held, requirements, solve, topo_order, verify,
)

D = FORGE_V1


def inst(goal, deposits=None, start=None, capacity=99, horizon=60):
    return Instance(
        instance_id="t", tier="test", domain=D,
        deposits=deposits or {r: 99 for r in D.raws},
        start_inventory=start or {}, goal=goal,
        horizon=horizon, capacity=capacity, seed=0,
    )


def test_topo_order_puts_dependencies_first():
    order = topo_order(D)
    pos = {x: i for i, x in enumerate(order)}
    for item, rec in D.recipes.items():
        for r in rec.inputs:
            if r in D.recipes:
                assert pos[r] < pos[item], f"{r} must precede {item}"


def test_topo_order_detects_a_cycle():
    bad = Domain(raws=("x",), recipes={
        "a": Recipe("a", {"b": 1}), "b": Recipe("b", {"a": 1}),
    })
    with pytest.raises(Unsolvable):
        topo_order(bad)


def test_requirements_unroll_by_hand():
    """Worked through on paper for one engine; the closed form must agree.

    engine = 2 gear + 1 steel; gear = steel + ingot_iron  -> 3 steel, 2 ingot_iron
    steel  = ingot_iron + coal (furnace)                  -> +3 ingot_iron, 3 coal
    ingot_iron = 2 iron (furnace)                         -> 5 ingots, 10 iron
    furnace charges: 5 ingots + 3 steel = 8 -> 4 stokes -> 4 coal
    coal total = 3 direct + 4 stoked = 7
    """
    req = requirements(inst({"engine": 1}))
    assert req["make:engine"] == 1 and req["make:gear"] == 2
    assert req["make:steel"] == 3 and req["make:ingot_iron"] == 5
    assert req["gather:iron"] == 10 and req["gather:coal"] == 7
    assert req["STOKE"] == 4
    assert req["_len"] == 17 + 4 + 11 == 32


def test_requirements_credit_starting_stock():
    bare = requirements(inst({"engine": 1}))
    stocked = requirements(inst({"engine": 1}, start={"steel": 1}))
    assert stocked["make:steel"] == bare["make:steel"] - 1
    assert stocked["_len"] < bare["_len"]


def test_optimal_length_is_one_action_per_unit():
    """Length is forced, so optimal plans differ only in order -- the property
    that makes the target distribution multimodal."""
    for goal in ({"engine": 1}, {"scope": 1}, {"gear": 2, "lens": 1}):
        i = inst(goal)
        req = requirements(i)
        plan = solve(i)
        assert sum(1 for a in plan if a != NOOP) == req["_len"]


def test_shuffle_yields_several_distinct_optimal_plans():
    i = inst({"scope": 1})
    seen = {tuple(solve(i, random.Random(s), shuffle=True)) for s in range(30)}
    assert len(seen) > 5
    for p in seen:
        assert verify(i, list(p))


def test_solve_verifies_against_the_real_dynamics():
    for f in families(15, seed0=500):
        for tier, i in f.items():
            assert ForgeEnv(i).validate(solve(i)).valid, f"{tier} {i.instance_id}"


def test_unsolvable_when_deposit_is_short():
    with pytest.raises(Unsolvable):
        requirements(inst({"engine": 1}, deposits={r: 1 for r in D.raws}))


def test_unsolvable_when_horizon_is_short():
    with pytest.raises(Unsolvable):
        solve(inst({"engine": 1}, horizon=5))


def test_pad_fills_to_horizon_with_noop():
    p = pad(["MAKE:steel"], 4)
    assert p == ["MAKE:steel", NOOP, NOOP, NOOP]
    with pytest.raises(Unsolvable):
        pad(["a", "b", "c"], 2)


def test_peak_held_ignores_fuel_and_deposits():
    i = inst({"steel": 1})
    assert 0 < peak_held(i, solve(i)) < 10


def test_batch_peak_is_at_least_jit_peak():
    """Stocking up can never carry less than doing it just in time."""
    for f in families(10, seed0=700):
        i = f["easy"]
        assert batch_peak(i) >= 1
        assert batch_peak(i) >= peak_held(i, solve(i)) - len(i.start_inventory)
