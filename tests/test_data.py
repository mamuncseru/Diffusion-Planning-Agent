"""Encoding and corpus construction.

The property that matters most here is that the corpus preserves the
multimodality of the target. Optimal length in `forge` is forced, so an instance
has many optimal plans differing only in order. Training on one canonical
ordering would quietly make a multimodal target unimodal and hand the
autoregressive arm an advantage before either model was written.
"""

import collections
import dataclasses
import random

import numpy as np
import pytest

from dfp.data.dataset import (
    action_multiset, build, build_splits, optimal_plans, random_valid_ordering,
    resume_examples,
)
from dfp.data.encoding import Encoder
from dfp.envs import FORGE_V1, FUEL, HORIZON, ForgeEnv, families, solve

FAMS = families(12, seed0=0)
ENC = Encoder(FORGE_V1, HORIZON)


def test_vocab_is_stable_and_noop_is_index_zero():
    assert ENC.vocab[0] == "NOOP" and ENC.stoi["NOOP"] == 0
    assert ENC.vocab_size == len(set(ENC.vocab)) == 18


def test_plan_roundtrips_through_ids():
    plan = solve(FAMS[0]["medium"])
    assert ENC.decode_plan(ENC.encode_plan(plan)) == plan


def test_encode_plan_requires_the_horizon():
    with pytest.raises(ValueError):
        ENC.encode_plan(["NOOP"] * 5)


def test_conditioning_is_the_task_statement_and_nothing_more():
    """No oracle-derived field may leak in: length would be handing over the answer."""
    i = FAMS[0]["medium"]
    c = ENC.encode_instance(i)
    assert c.shape == (ENC.cond_dim,)
    assert float(i.optimal_len) not in set(c.tolist()[: len(ENC.items)])
    layout = ENC.describe()["cond_layout"]
    flat = [x for v in layout.values() for x in v]
    assert len(flat) == ENC.cond_dim
    # The conditioning has exactly four sections, all of them things an agent
    # facing the task would be told. Anything oracle-derived -- the optimal
    # length above all -- would be handing over part of the answer.
    assert set(layout) == {"goal", "start", "deposits", "capacity"}
    assert all(f.split(":")[0] in {"goal", "have", "dep", "capacity"} for f in flat)


def test_conditioning_tracks_capacity_and_deposits():
    fam = FAMS[0]
    easy, hard = ENC.encode_instance(fam["easy"]), ENC.encode_instance(fam["hard"])
    assert easy[-1] > hard[-1]                       # capacity slot
    assert not np.allclose(easy, hard)


def test_action_multiset_is_order_independent():
    """Requirements do not depend on sequence, so the multiset is well defined."""
    i = FAMS[0]["easy"]
    a = action_multiset(i)
    b = collections.Counter(x for x in solve(i, random.Random(9), shuffle=True) if x != "NOOP")
    assert a == b


def test_random_valid_ordering_yields_a_valid_optimal_plan():
    i = FAMS[0]["medium"]
    counts = action_multiset(i)
    env = ForgeEnv(i)
    got = 0
    for s in range(25):
        p = random_valid_ordering(i, counts, random.Random(s))
        if p is None:
            continue
        got += 1
        assert env.validate(p).valid
        assert sum(1 for a in p if a != "NOOP") == sum(counts.values())
    assert got > 0


def test_corpus_keeps_several_distinct_plans_per_instance():
    i = FAMS[0]["easy"]
    plans = optimal_plans(i, 8, rng=random.Random(0))
    assert len(plans) > 1
    assert len({tuple(p) for p in plans}) == len(plans)
    env = ForgeEnv(i)
    assert all(env.validate(p).valid for p in plans)


def test_every_corpus_plan_is_valid_and_optimal():
    """Fresh examples carry `optimal_len`; resumed ones do not, since it is an
    oracle field and the residual task is a different one. Both are still
    checked for optimality -- against `requirements()` for the resumed case."""
    from dfp.envs.solver import requirements
    c = build("t", 8, seed0=0, plans_per_instance=4, resume_per_plan=1)
    seen_resumed = False
    for e in c.examples:
        r = ForgeEnv(e.instance).validate(e.plan)
        assert r.valid
        if e.instance.optimal_len is not None:
            assert r.length == e.instance.optimal_len
        else:
            seen_resumed = True
            assert r.length == requirements(e.instance)["_len"]
    assert seen_resumed


def test_corpus_tensors_have_matching_shapes():
    c = build("t", 6, seed0=0, plans_per_instance=3)
    cond, ids = c.tensors()
    assert cond.shape == (len(c), ENC.cond_dim)
    assert ids.shape == (len(c), HORIZON) and ids.dtype == np.int64
    assert ids.max() < ENC.vocab_size and ids.min() >= 0


def test_corpus_covers_all_tiers():
    c = build("t", 6, seed0=0, plans_per_instance=2)
    assert set(c.by_tier()) == {"easy", "medium", "hard"}


def test_splits_do_not_share_instances():
    s = build_splits(n_train=5, n_val=3, n_test=3, plans_per_instance=1)
    ids = {k: {e.instance.instance_id for e in v.examples} for k, v in s.items()}
    assert not (ids["train"] & ids["val"])
    assert not (ids["train"] & ids["test"])
    assert not (ids["val"] & ids["test"])


def test_corpus_is_deterministic():
    a = build("t", 5, seed0=0, plans_per_instance=3)
    b = build("t", 5, seed0=0, plans_per_instance=3)
    assert [e.plan for e in a.examples] == [e.plan for e in b.examples]


# -- resumption augmentation ----------------------------------------------

def test_resume_examples_are_valid_plans_for_their_residual_state():
    i = FAMS[0]["medium"]
    plan = solve(i)
    for e in resume_examples(i, plan, 6, random.Random(0)):
        assert ForgeEnv(e.instance).validate(e.plan).valid
        assert e.instance.goal == i.goal


def test_resume_examples_start_mid_episode():
    """They must actually be partial, or they teach nothing new."""
    i = FAMS[0]["medium"]
    plan = solve(i)
    full = sum(1 for a in plan if a != "NOOP")
    got = resume_examples(i, plan, 8, random.Random(1))
    assert got
    for e in got:
        assert 0 < sum(1 for a in e.plan if a != "NOOP") < full


def test_resume_examples_are_deterministic_targets():
    """Forced p_fail=0: a craft that failed during generation would pair a
    residual state with a plan that no longer solves it."""
    i = dataclasses.replace(FAMS[0]["medium"], p_fail=1.0)
    for e in resume_examples(i, solve(i), 6, random.Random(2)):
        assert ForgeEnv(dataclasses.replace(e.instance, p_fail=0.0)).validate(e.plan).valid


def test_corpus_resumption_lights_the_furnace_sometimes():
    """Without this the fuel conditioning slot is a constant during training and
    the first replan after a STOKE is out of distribution."""
    c = build("t", 30, seed0=0, plans_per_instance=3, resume_per_plan=1)
    lit = [e for e in c.examples if e.instance.start_inventory.get(FUEL, 0) > 0]
    assert len(lit) > 0.1 * len(c.examples)
    assert c.stats["n_resumed_examples"] > 0


def test_fresh_instances_never_start_with_a_lit_furnace():
    for f in FAMS:
        for tier in ("easy", "medium", "hard"):
            assert f[tier].start_inventory.get(FUEL, 0) == 0


def test_conditioning_now_carries_fuel():
    layout = ENC.describe()["cond_layout"]
    assert any("_fuel" in f for f in layout["start"])
    i = FAMS[0]["medium"]
    lit = dataclasses.replace(i, start_inventory={**i.start_inventory, FUEL: 2})
    assert not np.allclose(ENC.encode_instance(i), ENC.encode_instance(lit))
