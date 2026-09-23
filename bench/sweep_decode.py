"""Tune decoding on the validation split, for both arms, by the same procedure.

A comparison where one arm's decoding is tuned and the other's is left at a
default is not a comparison. So both arms are swept over the knob they share --
temperature -- on the **validation** families, and only the winners are reported
on test.

Two stages, because the full grid is not worth its compute:

1. **Decoding.** Temperature for both arms; additionally, for the diffusion arm,
   the noise on its confidence ordering. Held at one `T` so the comparison is
   about decoding rather than budget.
2. **Budget.** With decoding fixed at stage 1's winner, sweep `T`. This is
   reported as a curve, not collapsed to a winner: `T` is the compute knob, and
   the question it answers is what the arm does per forward pass, not what it
   does at its best.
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
from dfp.eval import run_arm  # noqa: E402
from dfp.eval.metrics import aggregate  # noqa: E402
from dfp.models import ARPlanner, DiffusionPlanner  # noqa: E402
from dfp.models.io import load_arm  # noqa: E402
from dfp.planners import CallLedger  # noqa: E402


def score(arm, fams, samples, tiers=TIER_NAMES):
    """Mean valid rate across tiers, plus the per-tier detail."""
    led = CallLedger()
    per = {}
    for tier in tiers:
        a = aggregate(run_arm(arm, [f[tier] for f in fams], samples, 1_000_000, led))
        per[tier] = a["valid_rate"]
    return sum(per.values()) / len(per), per, led.per_plan(arm.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-families", type=int, default=40)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--temperatures", type=float, nargs="+",
                    default=[0.2, 0.5, 0.8, 1.0])
    ap.add_argument("--gumbel", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    ap.add_argument("--stage1-T", type=int, default=40)
    ap.add_argument("--budget-T", type=int, nargs="+", default=[10, 20, 40, 80, 160])
    ap.add_argument("--ar-ckpt", default="runs/ar.pt")
    ap.add_argument("--diffusion-ckpt", default="runs/diffusion.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/sweep_decode.json")
    args = ap.parse_args()

    enc = build("val", 4, seed0=1_000_000, plans_per_instance=1).encoder
    ar = load_arm("ar", args.ar_ckpt, enc, args.device)
    df = load_arm("diffusion", args.diffusion_ckpt, enc, args.device)
    fams = families(args.val_families, seed0=1_000_000)
    out = {"stage1": [], "stage2": [], "args": vars(args)}

    print(f"stage 1 - decoding, on {args.val_families} val families "
          f"x {args.samples} samples (T={args.stage1_T})\n", flush=True)
    best_ar = (-1.0, None)
    for temp in args.temperatures:
        m, per, _ = score(ARPlanner(ar, enc, temperature=temp, device=args.device,
                                    name="ar"), fams, args.samples)
        out["stage1"].append({"arm": "ar", "temperature": temp, "mean": m, "per_tier": per})
        print(f"  ar          temp={temp:<4} mean={m:.3f}  {per}", flush=True)
        if m > best_ar[0]:
            best_ar = (m, {"temperature": temp})

    best_df = (-1.0, None)
    for temp in args.temperatures:
        for g in args.gumbel:
            arm = DiffusionPlanner(df, enc, steps=args.stage1_T, temperature=temp,
                                   gumbel=g, device=args.device, name="diffusion")
            m, per, _ = score(arm, fams, args.samples)
            out["stage1"].append({"arm": "diffusion", "temperature": temp,
                                  "gumbel": g, "mean": m, "per_tier": per})
            print(f"  diffusion   temp={temp:<4} gumbel={g:<4} mean={m:.3f}  {per}",
                  flush=True)
            if m > best_df[0]:
                best_df = (m, {"temperature": temp, "gumbel": g})

    print(f"\n  best ar:        {best_ar[1]}  (mean {best_ar[0]:.3f})")
    print(f"  best diffusion: {best_df[1]}  (mean {best_df[0]:.3f})\n", flush=True)

    print("stage 2 - budget curve at the winning decoding\n", flush=True)
    m, per, comp = score(ARPlanner(ar, enc, device=args.device, name="ar",
                                   **best_ar[1]), fams, args.samples)
    out["stage2"].append({"arm": "ar", "passes": comp["forward_passes"],
                          "mean": m, "per_tier": per, **best_ar[1]})
    print(f"  ar        passes={comp['forward_passes']:6.1f}  mean={m:.3f}  {per}",
          flush=True)
    for t in args.budget_T:
        arm = DiffusionPlanner(df, enc, steps=t, device=args.device,
                               name="diffusion", **best_df[1])
        m, per, comp = score(arm, fams, args.samples)
        out["stage2"].append({"arm": f"diff_T{t}", "T": t,
                              "passes": comp["forward_passes"], "mean": m,
                              "per_tier": per, **best_df[1]})
        print(f"  diff_T{t:<4} passes={comp['forward_passes']:6.1f}  mean={m:.3f}  {per}",
              flush=True)

    out["best"] = {"ar": best_ar[1], "diffusion": best_df[1]}
    p = pathlib.Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"\n-> {p}")


if __name__ == "__main__":
    main()
