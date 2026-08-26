"""Phase 2: train the autoregressive planner and score it.

Trained before the diffusion arm exists, on purpose. A baseline tuned after
seeing the model it is meant to test is not a baseline, and the entire claim of
this project rests on this arm being strong.
"""

import argparse
import json
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from dfp.data import build  # noqa: E402
from dfp.envs import TIER_NAMES, families  # noqa: E402
from dfp.eval import evaluate, format_table  # noqa: E402
from dfp.models import ARPlanner, BackboneConfig, TrainConfig, ar_loss, build_ar, fit  # noqa: E402
from dfp.planners import MyopicPlanner, OraclePlanner, RandomPlanner  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-families", type=int, default=800)
    ap.add_argument("--val-families", type=int, default=80)
    ap.add_argument("--test-families", type=int, default=120)
    ap.add_argument("--plans-per-instance", type=int, default=8)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--samples", type=int, default=4, help="eval plans per instance")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/ar.json")
    ap.add_argument("--ckpt", default="runs/ar.pt")
    args = ap.parse_args()

    print("building corpora ...", flush=True)
    tr = build("train", args.train_families, seed0=0,
               plans_per_instance=args.plans_per_instance)
    va = build("val", args.val_families, seed0=1_000_000,
               plans_per_instance=args.plans_per_instance)
    print(f"  train {len(tr)} examples | val {len(va)} examples", flush=True)

    cfg = BackboneConfig(
        vocab_size=tr.encoder.vocab_size, cond_dim=tr.encoder.cond_dim,
        horizon=tr.encoder.horizon, d_model=args.d_model, n_layers=args.n_layers,
    )
    model = build_ar(tr.encoder, cfg)
    tcfg = TrainConfig(steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                       seed=args.seed, device=args.device)
    print(f"training AR: {model.n_params():,} params, {args.steps} steps ...", flush=True)
    log = fit(model, tr.tensors(), va.tensors(), ar_loss, tcfg)
    print(f"  done in {log.seconds:.0f}s  train {log.train_loss[-1]:.4f}  "
          f"val {log.val_loss[-1]:.4f}", flush=True)

    print("evaluating on the held-out test split ...", flush=True)
    fams = families(args.test_families, seed0=2_000_000)
    arms = {
        "random": RandomPlanner(),
        "myopic": MyopicPlanner(),
        "ar": ARPlanner(model, tr.encoder, temperature=args.temperature,
                        device=args.device),
        "oracle": OraclePlanner(shuffle=True),
    }
    report = evaluate(arms, fams, TIER_NAMES, samples=args.samples, seed=2_000_000)
    report["training"] = {
        "ar": log.as_dict(),
        "corpus": {"train": tr.stats, "val": va.stats},
        "backbone": vars(cfg),
        "train_config": vars(tcfg),
        "args": vars(args),
    }

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    torch.save({"state_dict": model.state_dict(), "cfg": vars(cfg),
                "encoder": tr.encoder.describe()}, args.ckpt)

    print()
    print(format_table(report, TIER_NAMES))
    print(f"\ncompute per plan: {report['compute_per_plan']}")
    print(f"-> {out}  |  {args.ckpt}")


if __name__ == "__main__":
    main()
