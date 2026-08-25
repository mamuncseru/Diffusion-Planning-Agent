"""Scoring, and the span-bucketed measure the central claim is stated in."""

import pytest

from dfp.data.dataset import optimal_plans
from dfp.envs import NOOP, families, solve
from dfp.eval.metrics import (
    SPAN_BUCKETS, aggregate, bucket_of, paired_bootstrap, score_plan, span_advantage,
)
from dfp.planners import MyopicPlanner, OraclePlanner, RandomPlanner

FAMS = families(20, seed0=0)


def test_bucket_boundaries():
    assert bucket_of(0) == "0-4" and bucket_of(4) == "0-4"
    assert bucket_of(5) == "5-9" and bucket_of(9) == "5-9"
    assert bucket_of(10) == "10-19" and bucket_of(19) == "10-19"
    assert bucket_of(20) == "20+" and bucket_of(999) == "20+"


def test_oracle_plans_score_perfect():
    for f in FAMS[:8]:
        s = score_plan(f["medium"], solve(f["medium"]))
        assert s.valid and s.n_violations == 0 and s.excess_len == 0


def test_random_plans_score_badly():
    scores = [score_plan(f["hard"], RandomPlanner().plan(f["hard"])) for f in FAMS]
    a = aggregate(scores)
    assert a["valid_rate"] == 0.0 and a["violations_per_plan"] > 5


def test_violations_per_plan_uses_plans_as_denominator():
    """An arm must not look good by failing in fewer, larger ways."""
    scores = [score_plan(f["hard"], RandomPlanner().plan(f["hard"])) for f in FAMS]
    a = aggregate(scores)
    total = sum(s.n_violations for s in scores)
    assert a["violations_per_plan"] == pytest.approx(total / len(scores), abs=1e-3)
    assert sum(a["violations_per_plan_by_span"].values()) == pytest.approx(
        a["violations_per_plan"], abs=1e-3
    )


def test_all_span_buckets_are_reported_even_when_empty():
    a = aggregate([score_plan(f["easy"], solve(f["easy"])) for f in FAMS])
    assert set(a["violations_per_plan_by_span"]) == {n for _, _, n in SPAN_BUCKETS}
    assert all(v == 0.0 for v in a["violations_per_plan_by_span"].values())


def test_span_advantage_is_flat_for_a_uniformly_better_arm():
    """Distinguishing 'uniformly better' from 'better at long range' is the point."""
    rnd = aggregate([score_plan(f["medium"], RandomPlanner().plan(f["medium"])) for f in FAMS])
    myo = aggregate([score_plan(f["medium"], MyopicPlanner().plan(f["medium"])) for f in FAMS])
    adv = span_advantage(rnd, myo)
    finite = [v for v in adv.values() if v not in (None, float("inf"))]
    assert len(finite) >= 3 and all(v > 1 for v in finite)


def test_excess_length_only_counted_for_valid_plans():
    f = FAMS[0]["medium"]
    s = score_plan(f, RandomPlanner().plan(f))
    assert not s.valid and s.excess_len == 0


def test_paired_bootstrap_brackets_a_known_difference():
    a = [1.0] * 40
    b = [0.0] * 40
    r = paired_bootstrap(a, b, n_boot=500, seed=0)
    assert r["mean_diff"] == 1.0 and r["lo"] == 1.0 and r["hi"] == 1.0


def test_paired_bootstrap_straddles_zero_for_no_effect():
    import random as _r
    rng = _r.Random(0)
    a = [rng.gauss(0, 1) for _ in range(200)]
    b = [rng.gauss(0, 1) for _ in range(200)]
    r = paired_bootstrap(a, b, n_boot=800, seed=1)
    assert r["lo"] < 0 < r["hi"]


def test_paired_bootstrap_refuses_unpaired_input():
    with pytest.raises(ValueError):
        paired_bootstrap([1.0, 2.0], [1.0])


def test_oracle_arm_emits_only_verified_plans():
    """A ceiling that sometimes emits an infeasible plan understates the ceiling."""
    arm = OraclePlanner(shuffle=True)
    for f in FAMS:
        for tier in ("easy", "medium", "hard"):
            s = score_plan(f[tier], arm.plan(f[tier]))
            assert s.valid, f"{tier} {f[tier].instance_id}"
            assert s.excess_len == 0
