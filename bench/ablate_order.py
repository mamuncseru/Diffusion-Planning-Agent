"""Does the diffusion arm lose because of its model, or its decode order?

At `T = H` the masked denoiser commits roughly one position per round, so it is
already as sequential as the autoregressive arm -- it just picks *which* slot to
fill by confidence rather than left to right. That makes a clean three-way
comparison possible at identical compute, identical capacity and identical data:

  ar                   causal model,        left-to-right order
  diff / left_to_right bidirectional model, left-to-right order
  diff / confidence    bidirectional model, most-confident-first order
  diff / random        bidirectional model, arbitrary order

Reading the rows:

- If `diff/left_to_right` is close to `ar`, the bidirectional model learned the
  domain, and what costs the diffusion arm is the *order* it fills slots in.
  That would say the domain's constraints are sequential -- an action's legality
  depends on the resource state its prefix built up -- so left-to-right decoding
  is aligned with the constraint structure and confidence ordering fights it.
- If `diff/left_to_right` is far below `ar`, the bidirectional training
  objective itself is the cost, and decode order is a side issue.

Either way the answer is about the mechanism rather than about which arm wins,
which is the thing this project exists to find out.
"""

import argparse
import json
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from dfp.data import build  # noqa: E402
from dfp.envs import TIER_NAMES, families  # noqa: E402
from dfp.eval import evaluate, format_table  # noqa: E402
from dfp.eval.metrics import span_advantage  # noqa: E402
from dfp.models import ARPlanner, DiffusionPlanner  # noqa: E402
from dfp.models.io import load_arm  # noqa: E402
from dfp.planners import MyopicPlanner, OraclePlanner  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-families", type=int, default=120)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--T", type=int, default=40, help="one commitment per round")
    ap.add_argument("--ar-temperature", type=float, default=0.2)
    ap.add_argument("--diffusion-temperature", type=float, default=0.2)
    ap.add_argument("--gumbel", type=float, default=0.0)
    ap.add_argument("--ar-ckpt", default="runs/ar.pt")
    ap.add_argument("--diffusion-ckpt", default="runs/diffusion.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/ablate_order.json")
    args = ap.parse_args()

    enc = build("val", 4, seed0=1_000_000, plans_per_instance=1).encoder
    ar = load_arm("ar", args.ar_ckpt, enc, args.device)
    df = load_arm("diffusion", args.diffusion_ckpt, enc, args.device)

    arms = {
        "myopic": MyopicPlanner(),
        "ar": ARPlanner(ar, enc, temperature=args.ar_temperature, device=args.device),
    }
    for order in ("left_to_right", "confidence", "random"):
        arms[f"diff_{order}"] = DiffusionPlanner(
            df, enc, steps=args.T, temperature=args.diffusion_temperature,
            gumbel=args.gumbel, order=order, device=args.device,
            name=f"diff_{order}")
    arms["oracle"] = OraclePlanner(shuffle=True)

    fams = families(args.test_families, seed0=2_000_000)
    report = evaluate(arms, fams, TIER_NAMES, samples=args.samples,
                      seed=2_000_000, baseline="ar")
    report["span_advantage_ar_over"] = {
        tier: {n: span_advantage(report["tiers"][tier]["arms"]["ar"],
                                 report["tiers"][tier]["arms"][n])
               for n in arms if n.startswith("diff_")}
        for tier in TIER_NAMES
    }
    report["args"] = vars(args)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(format_table(report, TIER_NAMES))
    print("\ncompute per plan (forward passes):")
    for k, v in report["compute_per_plan"].items():
        print(f"  {k:18s} {v['forward_passes']:7.1f}")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
