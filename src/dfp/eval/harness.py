"""Running arms against the same instances and reporting the result.

Everything here exists to keep comparisons *paired*: every arm sees the same
families, in the same order, with the same per-instance sampling seeds. The
variation that matters is between instances, and pairing removes it from the
comparison rather than averaging over it.

The ledger is owned here, not by the arms. An arm that totals its own compute
can flatter itself, and every claim in this project is conditioned on compute
being matched.
"""

from __future__ import annotations

import random
import time
from typing import Dict, List, Mapping, Optional, Sequence

from ..envs.base import Instance
from ..envs.forge import ForgeEnv
from ..planners.base import CallLedger, Planner
from .metrics import PlanScore, aggregate, paired_bootstrap, score_plan, span_advantage


def run_arm(
    arm: Planner,
    instances: Sequence[Instance],
    samples: int = 1,
    seed: int = 0,
    ledger: Optional[CallLedger] = None,
) -> List[PlanScore]:
    """Score `samples` plans per instance. Sampling seeds depend on the
    instance and the draw, never on the arm, so arms are paired draw for draw."""
    out: List[PlanScore] = []
    for inst in instances:
        env = ForgeEnv(inst)
        for k in range(samples):
            rng = random.Random((inst.seed * 1_000_003) ^ (seed * 7919) ^ k)
            t0 = time.perf_counter()
            plan = arm.plan(inst, rng, ledger)
            dt = time.perf_counter() - t0
            if ledger is not None:
                ledger.charge(arm.name, seconds=dt)
            out.append(score_plan(inst, plan, env))
    return out


def evaluate(
    arms: Mapping[str, Planner],
    families_: Sequence[Mapping[str, Instance]],
    tiers: Sequence[str] = ("easy", "medium", "hard"),
    samples: int = 1,
    seed: int = 0,
    baseline: str = "myopic",
) -> Dict[str, object]:
    """Full cross-product of arms and tiers, plus paired comparisons.

    `baseline` names the arm every other arm is compared against. It defaults to
    the myopic planner rather than to random: the interesting question is never
    "did you beat chance".
    """
    ledger = CallLedger()
    report: Dict[str, object] = {
        "n_families": len(families_),
        "samples_per_instance": samples,
        "tiers": {},
        "compute_per_plan": {},
        "oracle_arms": sorted(n for n, a in arms.items() if a.is_oracle),
    }

    for tier in tiers:
        instances = [f[tier] for f in families_]
        scores: Dict[str, List[PlanScore]] = {
            name: run_arm(a, instances, samples, seed, ledger)
            for name, a in arms.items()
        }
        summary = {name: aggregate(s) for name, s in scores.items()}

        # Paired comparisons. Excluding oracle arms from the *comparisons* while
        # keeping them in the table is the whole point of flagging them.
        comparisons: Dict[str, object] = {}
        if baseline in scores:
            base_valid = [float(s.valid) for s in scores[baseline]]
            for name, s in scores.items():
                if name == baseline or arms[name].is_oracle:
                    continue
                comparisons[name] = {
                    "valid_rate_vs_baseline": paired_bootstrap(
                        [float(x.valid) for x in s], base_valid, seed=seed
                    ),
                    "span_advantage_over_baseline": span_advantage(
                        summary[baseline], summary[name]
                    ),
                }

        report["tiers"][tier] = {
            "baseline": baseline,
            "arms": summary,
            "comparisons": comparisons,
        }

    for name in arms:
        report["compute_per_plan"][name] = ledger.per_plan(name)
    report["ledger_totals"] = dict(ledger.by_arm)
    return report


def format_table(report: Mapping[str, object], tiers: Sequence[str]) -> str:
    """A terminal table. Oracle arms are marked so they are never misread."""
    lines: List[str] = []
    arm_names: List[str] = []
    for tier in tiers:
        arm_names = list(report["tiers"][tier]["arms"])
        break
    oracle = set(report.get("oracle_arms", ()))

    hdr = (f"{'tier':8s} {'arm':12s} {'valid':>6s} {'goal':>6s} {'viol/plan':>9s} "
           f"{'0-4':>6s} {'5-9':>6s} {'10-19':>6s} {'20+':>6s} {'excess':>7s}")
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for tier in tiers:
        for name in arm_names:
            a = report["tiers"][tier]["arms"][name]
            if not a:
                continue
            b = a["violations_per_plan_by_span"]
            ex = a["excess_len_when_valid"]
            tag = f"{name}*" if name in oracle else name
            lines.append(
                f"{tier:8s} {tag:12s} {a['valid_rate']:6.2f} {a['goal_met_rate']:6.2f} "
                f"{a['violations_per_plan']:9.2f} {b['0-4']:6.2f} {b['5-9']:6.2f} "
                f"{b['10-19']:6.2f} {b['20+']:6.2f} "
                f"{(f'{ex:.2f}' if ex is not None else '-'):>7s}"
            )
        lines.append("")
    lines.append("* oracle arm - reads the true rules, excluded from headline claims")
    return "\n".join(lines)
