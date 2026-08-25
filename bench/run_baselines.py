"""Phase 1 baselines: the floors and the ceiling, on the test split.

This fixes the bottom and the top of every scale the learned arms will be read
against, before either of them exists. Running it now rather than later is
deliberate -- a baseline chosen after seeing the model's numbers is not a
baseline.
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from dfp.envs import TIER_NAMES, families  # noqa: E402
from dfp.eval import evaluate, format_table  # noqa: E402
from dfp.planners import MyopicPlanner, OraclePlanner, RandomPlanner  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120, help="test families")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=2_000_000, help="test split")
    ap.add_argument("--out", default="runs/baselines.json")
    args = ap.parse_args()

    fams = families(args.n, seed0=args.seed0)
    arms = {
        "random": RandomPlanner(),
        "myopic": MyopicPlanner(),
        "oracle": OraclePlanner(shuffle=True),
    }
    report = evaluate(arms, fams, TIER_NAMES, samples=args.samples, seed=args.seed0)
    report["split"] = {"seed0": args.seed0, "n_families": len(fams)}

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(format_table(report, TIER_NAMES))
    print(f"\ncompute per plan: {report['compute_per_plan']}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
