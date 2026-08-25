"""Phase 0 validation: does `forge` have the coupling it claims?

An environment built to measure long-range plan coherence has to be shown to
contain some, before anything is trained on it. Three things get checked:

1. The oracle solves every instance at every tier -- so the ceiling is real and
   any failure below it is the planner's.
2. A myopic, batching planner (the stand-in for left-to-right decoding)
   degrades monotonically as coupling tightens -- so the tiers measure coupling.
3. The failures it produces are *far* from their causes -- so the span
   instrument has range to read, rather than only ever reporting span 1.

Writes runs/env_validation.json.
"""

import argparse
import collections
import json
import pathlib
import random
import statistics as st
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from dfp.envs import TIER_NAMES, ForgeEnv, families, solve  # noqa: E402
from dfp.planners import myopic_plan  # noqa: E402


def pct(xs, q):
    return sorted(xs)[min(len(xs) - 1, int(q * len(xs)))] if xs else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="families")
    ap.add_argument("--samples", type=int, default=5, help="myopic plans per instance")
    ap.add_argument("--out", default="runs/env_validation.json")
    args = ap.parse_args()

    fams = families(args.n, seed0=0)
    report = {"n_families": len(fams), "samples_per_instance": args.samples, "tiers": {}}

    for tier in TIER_NAMES:
        insts = [f[tier] for f in fams]
        oracle_ok = sum(ForgeEnv(i).validate(solve(i)).valid for i in insts)

        ok = n = 0
        first_spans, all_spans = [], []
        kinds = collections.Counter()
        goal_only = 0
        for i in insts:
            env = ForgeEnv(i)
            for k in range(args.samples):
                r = env.validate(myopic_plan(i, random.Random(1000 + k)))
                n += 1
                ok += r.valid
                if r.feasible and not r.goal_met:
                    goal_only += 1
                if r.first_violation:
                    first_spans.append(r.first_violation.span)
                for v in r.violations:
                    all_spans.append(v.span)
                    kinds[v.resource] += 1

        report["tiers"][tier] = {
            "n_instances": len(insts),
            "capacity_median": st.median(i.capacity for i in insts),
            "optimal_len": {
                "min": min(i.optimal_len for i in insts),
                "median": st.median(i.optimal_len for i in insts),
                "max": max(i.optimal_len for i in insts),
            },
            "oracle_valid_rate": round(oracle_ok / len(insts), 4),
            "myopic_valid_rate": round(ok / n, 4),
            "myopic_feasible_but_goal_unmet": round(goal_only / n, 4),
            "violations_total": len(all_spans),
            "first_violation_span": {
                "median": st.median(first_spans) if first_spans else 0,
                "p90": pct(first_spans, 0.9),
                "max": max(first_spans) if first_spans else 0,
                "frac_over_5": round(sum(s > 5 for s in first_spans) / max(1, len(first_spans)), 4),
                "frac_over_15": round(sum(s > 15 for s in first_spans) / max(1, len(first_spans)), 4),
            },
            "violation_kinds": dict(kinds.most_common(8)),
        }

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print(f"{len(fams)} families x {args.samples} myopic samples -> {out}\n")
    hdr = f"{'tier':8s} {'cap':>4s} {'optlen':>7s} {'oracle':>7s} {'myopic':>7s} {'span med':>9s} {'p90':>4s} {'max':>4s} {'>15':>6s}"
    print(hdr); print("-" * len(hdr))
    for tier in TIER_NAMES:
        t = report["tiers"][tier]; s = t["first_violation_span"]
        print(f"{tier:8s} {t['capacity_median']:4.0f} {t['optimal_len']['median']:7.0f} "
              f"{t['oracle_valid_rate']:7.2f} {t['myopic_valid_rate']:7.2f} "
              f"{s['median']:9.0f} {s['p90']:4d} {s['max']:4d} {s['frac_over_15']:6.2f}")
    print()
    for tier in TIER_NAMES:
        print(f"  {tier:7s} violation kinds: {report['tiers'][tier]['violation_kinds']}")


if __name__ == "__main__":
    main()
