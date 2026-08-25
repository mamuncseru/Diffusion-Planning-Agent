"""Instance generation, and the invariants the tier comparison rests on.

Three properties are load-bearing and each has bitten during Phase 0:

- Tiers must be *matched*: the same task at three tightnesses, not three
  samples from three distributions.
- Tier knobs must be *monotone*, so feasibility is nested and the three tiers
  read as one axis.
- Generation must be *deterministic across processes*, which rules out `hash()`.
"""

import collections
import os
import random
import subprocess
import sys

import pytest

from dfp.envs.forge import ForgeEnv
from dfp.envs.generator import (
    FORGE_V1, HORIZON, LEN_BAND, TIER_NAMES, TIERS, families, generate,
    make_family, make_instance, splits,
)
from dfp.envs.solver import Unsolvable, solve
from dfp.planners.myopic import myopic_plan

FAMS = families(40, seed0=0)
# Not every seed yields an in-band task, so tests that need a specific seed
# take one that generation already accepted rather than guessing.
GOOD_SEED = FAMS[0]["easy"].seed


def test_family_is_matched_across_tiers():
    """Same goal, same starting stock, same optimal length -- only tightness moves."""
    for f in FAMS:
        goals = {str(sorted(f[t].goal.items())) for t in TIER_NAMES}
        starts = {str(sorted(f[t].start_inventory.items())) for t in TIER_NAMES}
        lens = {f[t].optimal_len for t in TIER_NAMES}
        assert len(goals) == len(starts) == len(lens) == 1


def test_tier_knobs_are_monotone():
    for f in FAMS:
        assert f["easy"].capacity >= f["medium"].capacity >= f["hard"].capacity
        for r in FORGE_V1.raws:
            assert (f["easy"].deposits[r] >= f["medium"].deposits[r]
                    >= f["hard"].deposits[r])


def test_feasibility_is_nested_across_tiers():
    """A plan valid at a tighter tier is valid at every looser one.

    This is what licenses reading easy/medium/hard as one difficulty axis.
    """
    for f in FAMS[:20]:
        for k in range(3):
            plans = {t: myopic_plan(f[t], random.Random(k)) for t in TIER_NAMES}
            assert plans["easy"] == plans["medium"] == plans["hard"]
            ok = {t: ForgeEnv(f[t]).validate(plans[t]).valid for t in TIER_NAMES}
            assert not (ok["hard"] and not ok["medium"])
            assert not (ok["medium"] and not ok["easy"])


def test_oracle_solves_every_tier_of_every_family():
    for f in FAMS:
        for t in TIER_NAMES:
            assert ForgeEnv(f[t]).validate(solve(f[t])).valid


def test_optimal_length_stays_in_band_and_is_flat_across_tiers():
    """Tiers differ in coupling, not distance -- or the comparison is confounded."""
    lens = collections.defaultdict(list)
    for f in FAMS:
        for t in TIER_NAMES:
            lens[t].append(f[t].optimal_len)
            assert LEN_BAND[0] <= f[t].optimal_len <= LEN_BAND[1]
    assert lens["easy"] == lens["medium"] == lens["hard"]


def test_instances_are_diverse_enough_to_rule_out_memorisation():
    sigs = {
        (str(sorted(f["easy"].goal.items())),
         str(sorted(f["easy"].start_inventory.items())))
        for f in FAMS
    }
    assert len(sigs) >= 0.8 * len(FAMS)


def test_splits_use_disjoint_seeds():
    s = splits(6, 4, 4)
    seeds = {k: {f["easy"].seed for f in v} for k, v in s.items()}
    assert not (seeds["train"] & seeds["val"])
    assert not (seeds["train"] & seeds["test"])
    assert not (seeds["val"] & seeds["test"])


def test_generation_is_deterministic_within_a_process():
    a, b = make_instance("hard", GOOD_SEED), make_instance("hard", GOOD_SEED)
    assert a.goal == b.goal and a.deposits == b.deposits
    assert a.capacity == b.capacity and a.start_inventory == b.start_inventory


def test_generation_is_deterministic_across_processes():
    """Salted `hash()` silently broke this once; PYTHONHASHSEED must not matter."""
    code = (
        "import sys; sys.path.insert(0, 'src');"
        "from dfp.envs.generator import make_instance;"
        f"i = make_instance('medium', {GOOD_SEED});"
        "print(sorted(i.goal.items()), sorted(i.start_inventory.items()), i.capacity)"
    )
    out = []
    for seed in ("0", "1", "12345"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        out.append(subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True,
            env=env, cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        ).stdout)
    assert out[0] and len(set(out)) == 1, out


def test_horizon_always_leaves_room_for_the_optimal_plan():
    for f in FAMS:
        assert f["easy"].optimal_len <= HORIZON
        assert len(solve(f["easy"])) == HORIZON


def test_generate_pulls_one_tier_from_the_families():
    insts = generate("hard", 8, seed0=0)
    assert len(insts) == 8 and all(i.tier == "hard" for i in insts)


def test_p_fail_override_reaches_every_tier():
    f = make_family(GOOD_SEED, p_fail=0.25)
    assert all(f[t].p_fail == 0.25 for t in TIER_NAMES)
