"""Scoring plans, and the span-resolved measure the central claim rests on.

**Why exact match is not here.** An instance has hundreds of valid optimal
orderings -- measured in Phase 1, 400+ even at the tightest tier. Scoring a
generated plan against one reference plan would therefore mostly measure which
of many correct answers the model happened to pick. Everything is scored by
replaying the plan through the environment instead.

**The headline measure.** The claim under test is not "diffusion has fewer
violations" but "diffusion's advantage *grows with the distance between a
violation and its cause*". So violations are bucketed by span and counted per
plan. A uniform improvement across buckets means the arm is simply better; an
improvement concentrated in the high-span buckets is the coherence effect the
project is about. The ratio between arms per bucket is what carries the claim,
which is why the buckets are reported rather than pooled.
"""

from __future__ import annotations

import collections
import statistics as st
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..envs.base import NOOP, Instance, PlanReport
from ..envs.forge import ForgeEnv

#: Span buckets. Chosen from the Phase 0 span distribution (median 4-8, p90
#: 12-17, max 29) so that every bucket is populated rather than to make a
#: prettier curve.
SPAN_BUCKETS: Tuple[Tuple[int, int, str], ...] = (
    (0, 4, "0-4"),
    (5, 9, "5-9"),
    (10, 19, "10-19"),
    (20, 10**9, "20+"),
)


def bucket_opportunities(horizon: int) -> Dict[str, int]:
    """How many (failure index, cause index) pairs a plan even *has* per bucket.

    A violation at span s needs a failing index at least s from its cause, so a
    horizon-H plan admits H - s such pairs. The buckets have unequal widths
    (5, 5, 10, 20+), which means raw counts are comparable *between arms* within
    a bucket but not *across* buckets for one arm. Dividing by this makes the
    across-bucket reading valid too, and it is the reading the central
    prediction is stated in.
    """
    out: Dict[str, int] = {}
    for lo, hi, name in SPAN_BUCKETS:
        out[name] = sum(max(0, horizon - s) for s in range(lo, min(hi, horizon - 1) + 1))
    return out


def bucket_of(span: int) -> str:
    for lo, hi, name in SPAN_BUCKETS:
        if lo <= span <= hi:
            return name
    return SPAN_BUCKETS[-1][2]


@dataclass
class PlanScore:
    """Everything measurable about one emitted plan."""

    instance_id: str
    tier: str
    valid: bool
    feasible: bool
    goal_met: bool
    length: int
    optimal_len: int
    excess_len: int
    n_violations: int
    first_span: Optional[int]
    prefix_ok: int
    spans: List[int] = field(default_factory=list)
    kinds: List[str] = field(default_factory=list)


def score_plan(inst: Instance, plan: Sequence[str], env: Optional[ForgeEnv] = None) -> PlanScore:
    env = env or ForgeEnv(inst)
    r: PlanReport = env.validate(plan)
    opt = inst.optimal_len or 0
    return PlanScore(
        instance_id=inst.instance_id,
        tier=inst.tier,
        valid=r.valid,
        feasible=r.feasible,
        goal_met=r.goal_met,
        length=r.length,
        optimal_len=opt,
        excess_len=r.length - opt if r.valid else 0,
        n_violations=len(r.violations),
        first_span=r.first_violation.span if r.first_violation else None,
        prefix_ok=r.prefix_ok,
        spans=[v.span for v in r.violations],
        kinds=[v.resource for v in r.violations],
    )


def aggregate(scores: Sequence[PlanScore]) -> Dict[str, object]:
    """Roll up a set of plan scores from one arm on one tier."""
    if not scores:
        return {}
    n = len(scores)
    valid = [s for s in scores if s.valid]

    # Violations per plan, by span bucket. The denominator is plans, not
    # violations, so an arm cannot look good by failing in fewer, bigger ways.
    per_bucket: Dict[str, float] = {name: 0.0 for _, _, name in SPAN_BUCKETS}
    for s in scores:
        for sp in s.spans:
            per_bucket[bucket_of(sp)] += 1
    per_bucket = {k: round(v / n, 4) for k, v in per_bucket.items()}

    # Same counts, divided by how many chances a plan had to fail at that span.
    horizon = max((s.length for s in scores), default=40)
    opp = bucket_opportunities(max(horizon, 40))
    density = {
        k: round(v / opp[k], 6) if opp.get(k) else None for k, v in per_bucket.items()
    }

    kinds = collections.Counter(k for s in scores for k in s.kinds)
    first = [s.first_span for s in scores if s.first_span is not None]

    return {
        "n_plans": n,
        "valid_rate": round(len(valid) / n, 4),
        "feasible_rate": round(sum(s.feasible for s in scores) / n, 4),
        "goal_met_rate": round(sum(s.goal_met for s in scores) / n, 4),
        "violations_per_plan": round(sum(s.n_violations for s in scores) / n, 4),
        "violations_per_plan_by_span": per_bucket,
        "violation_density_by_span": density,
        "mean_prefix_ok": round(sum(s.prefix_ok for s in scores) / n, 2),
        "excess_len_when_valid": round(st.mean([s.excess_len for s in valid]), 3) if valid else None,
        "first_span": {
            "median": st.median(first) if first else None,
            "p90": sorted(first)[min(len(first) - 1, int(0.9 * len(first)))] if first else None,
            "max": max(first) if first else None,
        },
        "violation_kinds": dict(kinds.most_common(8)),
    }


def span_advantage(
    baseline: Mapping[str, object], arm: Mapping[str, object]
) -> Dict[str, Optional[float]]:
    """Per-bucket ratio baseline/arm -- the shape that carries the claim.

    A flat profile means the arm is uniformly better (or worse) and the win has
    nothing to do with coherence. A profile that *rises* with span is the
    prediction: the further a violation's cause sits from the violation, the
    more the arm's whole-sequence view is worth.
    """
    b = baseline.get("violations_per_plan_by_span") or {}
    a = arm.get("violations_per_plan_by_span") or {}
    out: Dict[str, Optional[float]] = {}
    for _, _, name in SPAN_BUCKETS:
        num, den = b.get(name, 0.0), a.get(name, 0.0)
        out[name] = round(num / den, 3) if den else (None if not num else float("inf"))
    return out


# -- uncertainty -----------------------------------------------------------

def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_boot: int = 2000, seed: int = 0
) -> Dict[str, float]:
    """CI on the paired difference a - b, resampling instances.

    Paired because every arm sees the same instances in the same order; the
    variation that matters is between instances, not between arms on different
    instances.
    """
    if len(a) != len(b):
        raise ValueError(f"unpaired: {len(a)} vs {len(b)}")
    if not a:
        return {"mean_diff": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    x = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    return {
        "mean_diff": round(float(x.mean()), 4),
        "lo": round(float(np.percentile(means, 2.5)), 4),
        "hi": round(float(np.percentile(means, 97.5)), 4),
        "n": len(x),
    }
