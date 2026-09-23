"""Procedural `forge` instances.

Two design commitments here carry most of the weight of the later comparisons.

**Tiers vary coupling, not length.** The tiers change how tightly a plan has to
be organised and deliberately not how long it has to be. Optimal plan length is
held to the same band across all three, so a success-rate gap between tiers is
attributable to coupling rather than to distance.

**Tiers are matched instance by instance.** A seed produces a *family*: the same
goal, the same starting stock, the same optimal plan, presented at three
tightnesses. If any tier's variant is unsolvable the whole seed is dropped, so
the three tiers are the same tasks and never merely the same distribution. This
is the difference between "hard is harder" being a fact about coupling and it
being an artifact of which seeds happened to survive a filter.
"""

from __future__ import annotations

import random
from typing import Dict, List, Mapping, Optional, Tuple

from .base import FUEL, Domain, Instance, Recipe
from .forge import held
from .solver import Unsolvable, batch_peak, peak_held, requirements, solve, verify

# The reference domain. `steel` is the load-bearing recipe: it takes coal as a
# direct input while the furnace also burns coal, so coal spent one way early is
# coal missing the other way late. That single overlap is what puts the cause of
# a failure far from the point where it surfaces.
FORGE_V1 = Domain(
    raws=("coal", "iron", "copper", "sand", "wood"),
    fuel_source="coal",
    fuel_per_coal=2,
    recipes={
        "ingot_iron": Recipe("ingot_iron", {"iron": 2}, furnace=True),
        "ingot_copper": Recipe("ingot_copper", {"copper": 2}, furnace=True),
        "glass": Recipe("glass", {"sand": 2}, furnace=True),
        "steel": Recipe("steel", {"ingot_iron": 1, "coal": 1}, furnace=True),
        "plank": Recipe("plank", {"wood": 2}),
        "wire": Recipe("wire", {"ingot_copper": 1}),
        "lens": Recipe("lens", {"glass": 2}),
        "gear": Recipe("gear", {"steel": 1, "ingot_iron": 1}),
        "frame": Recipe("frame", {"plank": 2, "ingot_iron": 1}),
        "engine": Recipe("engine", {"gear": 2, "steel": 1}),
        "scope": Recipe("scope", {"lens": 1, "frame": 1, "wire": 1}),
    },
)

GOAL_POOL = ("engine", "scope", "gear", "frame", "lens", "wire", "steel")
TIER_NAMES = ("easy", "medium", "hard")

# Carrying capacity is set between two structural quantities: `jit`, the peak of
# a just-in-time plan (as tight as anything could be), and `batch`, the peak of
# stocking up for one whole target before crafting -- what locally fluent,
# batched generation costs. `cap_frac` places a tier in that interval.
#
# Every knob is monotone across the tiers -- deposits and capacity only ever
# shrink -- which makes feasibility *nested*: any plan valid at `hard` is valid
# at `medium`, and any plan valid at `medium` is valid at `easy`. That is worth
# stating as an invariant because it is what licenses reading the three tiers as
# one difficulty axis instead of three unrelated conditions. `test_generator`
# enforces it.
#
# tier -> (deposit slack per raw, cap_frac, cap_offset, default p_fail)
TIERS: Dict[str, Tuple[int, float, int, float]] = {
    "easy": (6, 1.0, 3, 0.0),
    "medium": (2, 0.5, 2, 0.0),
    "hard": (1, 0.0, 1, 0.0),
}

HORIZON = 40
LEN_BAND = (18, 34)


def make_family(
    seed: int,
    horizon: int = HORIZON,
    p_fail: Optional[float] = None,
    len_band: Tuple[int, int] = LEN_BAND,
    domain: Domain = FORGE_V1,
    deposit_bonus: int = 0,
) -> Dict[str, Instance]:
    """One task at all three tightnesses, or `Unsolvable` if any variant fails."""
    rng = random.Random(seed)
    goal = _sample_goal(rng, domain)
    start = _sample_start(rng, domain)

    probe = Instance(
        instance_id=f"probe-{seed:05d}",
        tier="probe",
        domain=domain,
        deposits={r: 999 for r in domain.raws},
        start_inventory=start,
        goal=goal,
        horizon=horizon,
        capacity=999,
        p_fail=0.0,
        seed=seed,
    )
    req = requirements(probe)                      # raises Unsolvable
    if not (len_band[0] <= req["_len"] <= min(len_band[1], horizon)):
        raise Unsolvable(f"length {req['_len']} outside {len_band}")

    jit = peak_held(probe, solve(probe))
    batch = held(start) + batch_peak(probe)

    family: Dict[str, Instance] = {}
    for tier in TIER_NAMES:
        dep_slack, cap_frac, cap_offset, tier_pfail = TIERS[tier]
        inst = Instance(
            instance_id=f"{tier}-{seed:05d}",
            tier=tier,
            domain=domain,
            # `deposit_bonus` is the recovery buffer for stochastic runs. A
            # failed craft consumes its inputs, so without spare raw material a
            # single unlucky roll makes the instance unsolvable and the episode
            # measures luck rather than planning. It is zero for the
            # deterministic open-loop benchmark, where the tiers set the slack.
            deposits={
                r: req.get(f"gather:{r}", 0)
                + (dep_slack + deposit_bonus if req.get(f"gather:{r}", 0) else 0)
                for r in domain.raws
            },
            start_inventory=start,
            goal=goal,
            horizon=horizon,
            capacity=jit + round(cap_frac * max(0, batch - jit)) + cap_offset,
            p_fail=tier_pfail if p_fail is None else p_fail,
            seed=seed,
            optimal_len=req["_len"],
        )
        # Verify against the real dynamics rather than a second copy of the
        # rules. If the oracle and the environment ever disagree, every number
        # downstream is meaningless, so the whole family is dropped.
        if not verify(inst, solve(inst)):
            raise Unsolvable(f"{tier} variant of seed {seed} does not replay")
        family[tier] = inst
    return family


def _sample_goal(rng: random.Random, domain: Domain) -> Dict[str, int]:
    pool = [g for g in GOAL_POOL if g in domain.recipes]
    k = rng.choice([1, 1, 2])
    picks = rng.sample(pool, min(k, len(pool)))
    return {p: rng.choice([1, 1, 1, 2]) for p in picks}


def _sample_start(rng: random.Random, domain: Domain) -> Dict[str, int]:
    """A partial stock the agent begins with -- the main source of diversity.

    The domain is fixed, so without this the same handful of goals would produce
    the same handful of plans and both models would be scored on how well they
    memorised eleven recipes. Varying what is already in hand changes which part
    of the recipe DAG a plan has to cover, and by how much, without touching the
    rules that make the task what it is.
    """
    start: Dict[str, int] = {}
    for r in domain.raws:
        if rng.random() < 0.45:
            start[r] = rng.choice([1, 1, 2, 3])
    mids = [x for x in domain.recipes if x not in GOAL_POOL[:2]]
    if mids and rng.random() < 0.5:
        start[rng.choice(mids)] = 1
    return start


def families(n: int, seed0: int = 0, **kw) -> List[Dict[str, Instance]]:
    out: List[Dict[str, Instance]] = []
    seed = seed0
    while len(out) < n and seed < seed0 + 60 * max(n, 1) + 500:
        try:
            out.append(make_family(seed, **kw))
        except Unsolvable:
            pass
        seed += 1
    if len(out) < n:
        raise Unsolvable(f"only generated {len(out)}/{n} families from seed {seed0}")
    return out


def generate(tier: str, n: int, seed0: int = 0, **kw) -> List[Instance]:
    return [f[tier] for f in families(n, seed0, **kw)]


def make_instance(tier: str, seed: int, **kw) -> Instance:
    return make_family(seed, **kw)[tier]


def splits(n_train: int, n_val: int, n_test: int, **kw) -> Dict[str, List[Dict[str, Instance]]]:
    """Disjoint seed ranges, so nothing evaluated on was ever trained on."""
    return {
        "train": families(n_train, seed0=0, **kw),
        "val": families(n_val, seed0=1_000_000, **kw),
        "test": families(n_test, seed0=2_000_000, **kw),
    }
