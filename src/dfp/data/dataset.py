"""Building the plan corpus both arms train on.

The corpus is *the same object* for the diffusion planner and the
autoregressive transformer -- same instances, same plans, same order. That is
the data half of the matched-model contract, and it is enforced by there being
only one builder.

The design point worth stating: each instance contributes **several distinct
optimal plans**, not one. Optimal length in `forge` is forced, so all optimal
plans for an instance have the same length and differ only in order. Training on
one canonical ordering per instance would quietly turn a multimodal target into
a unimodal one, and multimodality is precisely the property the diffusion arm is
supposed to handle better. Collapsing it would rig the experiment in
autoregression's favour before either model was written.
"""

from __future__ import annotations

import collections
import json
import pathlib
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..envs.base import NOOP, Instance, pad
from ..envs.forge import ForgeEnv, held
from ..envs.generator import FORGE_V1, HORIZON, TIER_NAMES, families
from ..envs.solver import solve
from .encoding import Encoder


@dataclass
class Example:
    instance: Instance
    plan: List[str]


@dataclass
class Corpus:
    examples: List[Example]
    encoder: Encoder
    split: str
    stats: Dict[str, object] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.examples)

    def tensors(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.encoder.encode_batch(
            [e.instance for e in self.examples], [e.plan for e in self.examples]
        )

    def by_tier(self) -> Dict[str, List[Example]]:
        out: Dict[str, List[Example]] = collections.defaultdict(list)
        for e in self.examples:
            out[e.instance.tier].append(e)
        return dict(out)


def action_multiset(inst: Instance) -> collections.Counter:
    """The actions an optimal plan contains, independent of their order.

    Requirements in `forge` are order-independent -- what a goal costs does not
    depend on the sequence -- so the oracle's plan fixes the multiset, and every
    valid ordering of that multiset is itself an optimal plan.
    """
    return collections.Counter(a for a in solve(inst) if a != NOOP)


def random_valid_ordering(
    inst: Instance, counts: collections.Counter, rng: random.Random
) -> Optional[List[str]]:
    """Sample a valid linear extension of the optimal action multiset.

    At each step, choose uniformly among the actions still owed that are legal
    right now. This samples the space of valid orderings far more broadly than
    re-running the solver, which is always just-in-time and therefore always
    produces a plan tight enough for any capacity.

    That difference matters more than it looks. If every training plan fits the
    tightest tier, carrying capacity carries no information about the target,
    and the conditioning vector's capacity slot is decoration. Sampling the
    orderings the *tier* admits makes the target genuinely tier-dependent: loose
    tiers have many, tight tiers have few.

    Returns None when the walk paints itself into a corner, which is the honest
    outcome and simply gets resampled.
    """
    d = inst.domain
    remaining = collections.Counter(counts)
    state: Dict[str, int] = inst.initial()
    plan: List[str] = []
    while remaining:
        legal = []
        for a in remaining:
            consumes, produces = d.effect(a)
            if any(state.get(r, 0) < k for r, k in consumes.items()):
                continue
            if held(state) + _net(consumes, produces) > inst.capacity:
                continue
            legal.append(a)
        if not legal:
            return None
        a = rng.choice(sorted(legal))
        consumes, produces = d.effect(a)
        for r, k in consumes.items():
            state[r] = state.get(r, 0) - k
        for r, k in produces.items():
            state[r] = state.get(r, 0) + k
        plan.append(a)
        remaining[a] -= 1
        if not remaining[a]:
            del remaining[a]
    return pad(plan, inst.horizon)


def _net(consumes: Mapping[str, int], produces: Mapping[str, int]) -> int:
    gain = sum(v for k, v in produces.items() if not k.startswith("_"))
    loss = sum(v for k, v in consumes.items() if not k.startswith("_"))
    return gain - loss


def optimal_plans(
    inst: Instance, k: int, tries: int = 60, rng: Optional[random.Random] = None
) -> List[List[str]]:
    """Up to `k` distinct optimal plans, each verified against the dynamics.

    The sampler proposes orderings; the environment decides which survive. The
    number returned is itself a measurement -- how multimodal the target really
    is at that tightness -- so it is reported rather than assumed.
    """
    rng = rng or random.Random(inst.seed)
    env = ForgeEnv(inst)
    counts = action_multiset(inst)
    seen: Dict[Tuple[str, ...], List[str]] = {}
    for _ in range(tries):
        if len(seen) >= k:
            break
        plan = random_valid_ordering(inst, counts, rng)
        if plan is None:
            continue
        key = tuple(plan)
        if key not in seen and env.validate(plan).valid:
            seen[key] = plan
    if not seen:
        plan = solve(inst)                      # just-in-time fallback
        if env.validate(plan).valid:
            seen[tuple(plan)] = plan
    return list(seen.values())


def build(
    split: str,
    n_families: int,
    seed0: int,
    plans_per_instance: int = 8,
    tiers: Sequence[str] = TIER_NAMES,
    horizon: int = HORIZON,
    domain=FORGE_V1,
) -> Corpus:
    """One corpus pooled across tiers.

    Pooled, not one model per tier: carrying capacity and deposits are already
    in the conditioning vector, so a single model can learn tightness-dependent
    behaviour, and pooling means the tiers are compared using one model rather
    than three that might have trained unequally well.
    """
    enc = Encoder(domain, horizon)
    fams = families(n_families, seed0=seed0, horizon=horizon, domain=domain)
    examples: List[Example] = []
    per_instance: Dict[str, List[int]] = collections.defaultdict(list)

    for fam in fams:
        for tier in tiers:
            inst = fam[tier]
            plans = optimal_plans(inst, plans_per_instance,
                                  rng=random.Random(inst.seed * 7919 + 13))
            per_instance[tier].append(len(plans))
            examples.extend(Example(inst, p) for p in plans)

    stats: Dict[str, object] = {
        "split": split,
        "seed0": seed0,
        "n_families": len(fams),
        "n_examples": len(examples),
        "plans_requested_per_instance": plans_per_instance,
        "distinct_optimal_plans_per_instance": {
            tier: {
                "mean": round(float(np.mean(v)), 2),
                "median": float(np.median(v)),
                "min": int(min(v)),
                "max": int(max(v)),
                "frac_unimodal": round(float(np.mean([x <= 1 for x in v])), 3),
            }
            for tier, v in per_instance.items()
        },
    }
    return Corpus(examples=examples, encoder=enc, split=split, stats=stats)


def build_splits(
    n_train: int = 400, n_val: int = 60, n_test: int = 120, **kw
) -> Dict[str, Corpus]:
    """Disjoint seed ranges. Nothing evaluated on was ever trained on."""
    return {
        "train": build("train", n_train, seed0=0, **kw),
        "val": build("val", n_val, seed0=1_000_000, **kw),
        "test": build("test", n_test, seed0=2_000_000, **kw),
    }


def save_stats(corpora: Dict[str, Corpus], path: str) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({k: c.stats for k, c in corpora.items()}, indent=2))
