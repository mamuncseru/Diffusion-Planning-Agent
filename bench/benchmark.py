"""Phases 3 and 4: both arms at a matched budget, open-loop and closed-loop.

One script, one corpus, one optimiser configuration, two loss functions. The
arms cannot drift apart on data, capacity, or schedule because there is nowhere
for them to drift.

Two evaluations, measuring different things:

- **Open loop** (Phase 3) on the deterministic test families. Does the plan hold
  together as emitted? This is where global coherence is measured, with no
  replanning safety net and no dice.
- **Closed loop** (Phase 4) on stochastic families, with and without
  replanning. Crafts fail with probability `p_fail`, consuming their inputs and
  producing nothing. `deposit_bonus` gives the recovery buffer without which a
  single unlucky roll makes an instance unsolvable and the episode measures luck
  instead of planning; the operating point was chosen by sweeping the oracle
  until replanning mattered (0.57 -> 0.93) with headroom left to read.

`T` is the diffusion arm's compute knob and the autoregressive arm's cost is
fixed at one forward pass per action, so the sweep makes the compute contract
checkable rather than asserted.
"""

import argparse
import json
import pathlib
import random
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from dfp.data import build  # noqa: E402
from dfp.envs import TIER_NAMES, families  # noqa: E402
from dfp.eval import evaluate, format_table  # noqa: E402
from dfp.eval.executor import aggregate_episodes, run_episode  # noqa: E402
from dfp.eval.metrics import span_advantage  # noqa: E402
from dfp.models import (  # noqa: E402
    ARPlanner, BackboneConfig, DiffusionPlanner, TrainConfig, ar_loss, build_ar,
    build_diffusion, diffusion_loss, fit,
)
from dfp.planners import CallLedger, MyopicPlanner, OraclePlanner, RandomPlanner  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-families", type=int, default=800)
    ap.add_argument("--val-families", type=int, default=80)
    ap.add_argument("--test-families", type=int, default=120)
    ap.add_argument("--plans-per-instance", type=int, default=8)
    ap.add_argument("--resume-per-plan", type=int, default=1)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=4)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--diffusion-steps", type=int, nargs="+", default=[5, 10, 20, 40])
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--p-fail", type=float, default=0.05)
    ap.add_argument("--deposit-bonus", type=int, default=3)
    ap.add_argument("--max-replans", type=int, default=8)
    ap.add_argument("--closed-loop-T", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/benchmark.json")
    ap.add_argument("--ckpt-dir", default="runs")
    args = ap.parse_args()

    print("building corpora ...", flush=True)
    tr = build("train", args.train_families, seed0=0,
               plans_per_instance=args.plans_per_instance,
               resume_per_plan=args.resume_per_plan)
    va = build("val", args.val_families, seed0=1_000_000,
               plans_per_instance=args.plans_per_instance,
               resume_per_plan=args.resume_per_plan)
    enc = tr.encoder
    print(f"  train {len(tr)} ({tr.stats['n_resumed_examples']} resumed) | val {len(va)}",
          flush=True)

    cfg = BackboneConfig(vocab_size=enc.vocab_size, cond_dim=enc.cond_dim,
                         horizon=enc.horizon, d_model=args.d_model,
                         n_layers=args.n_layers)
    tcfg = TrainConfig(steps=args.steps, batch_size=args.batch_size, lr=args.lr,
                       seed=args.seed, device=args.device)
    tr_t, va_t = tr.tensors(), va.tensors()

    logs, models = {}, {}
    for tag, builder, loss_fn in (("ar", build_ar, ar_loss),
                                  ("diffusion", build_diffusion, diffusion_loss)):
        model = builder(enc, cfg)
        print(f"training {tag}: {model.n_params():,} params, {args.steps} steps ...",
              flush=True)
        logs[tag] = fit(model, tr_t, va_t, loss_fn, tcfg)
        models[tag] = model
        print(f"  {tag} done in {logs[tag].seconds:.0f}s  "
              f"train {logs[tag].train_loss[-1]:.4f}  val {logs[tag].val_loss[-1]:.4f}",
              flush=True)
        torch.save({"state_dict": model.state_dict(), "cfg": vars(cfg)},
                   f"{args.ckpt_dir}/{tag}.pt")
    assert models["ar"].n_params() == models["diffusion"].n_params(), "capacity mismatch"

    def make_arms(diffusion_steps):
        arms = {
            "random": RandomPlanner(),
            "myopic": MyopicPlanner(),
            "ar": ARPlanner(models["ar"], enc, temperature=args.temperature,
                            device=args.device),
            "ar_bo4": ARPlanner(models["ar"], enc, temperature=args.temperature,
                                n_samples=4, device=args.device, name="ar_bo4"),
        }
        for t in diffusion_steps:
            arms[f"diff_T{t}"] = DiffusionPlanner(
                models["diffusion"], enc, steps=t, temperature=args.temperature,
                device=args.device, name=f"diff_T{t}")
        arms["oracle"] = OraclePlanner(shuffle=True)
        return arms

    # ---- Phase 3: open loop ------------------------------------------------
    print("open-loop evaluation ...", flush=True)
    arms = make_arms(args.diffusion_steps)
    fams = families(args.test_families, seed0=2_000_000)
    report = evaluate(arms, fams, TIER_NAMES, samples=args.samples,
                      seed=2_000_000, baseline="ar")
    report["headline_span_advantage_ar_over_diffusion"] = {
        tier: {name: span_advantage(report["tiers"][tier]["arms"]["ar"],
                                    report["tiers"][tier]["arms"][name])
               for name in arms if name.startswith("diff_")}
        for tier in TIER_NAMES
    }

    # ---- Phase 4: closed loop ---------------------------------------------
    print("closed-loop evaluation ...", flush=True)
    stoch = families(args.test_families, seed0=2_000_000,
                     p_fail=args.p_fail, deposit_bonus=args.deposit_bonus)
    cl_arms = make_arms([args.closed_loop_T])
    closed = {}
    for replan in (False, True):
        led = CallLedger()
        block = {}
        for tier in TIER_NAMES:
            block[tier] = {}
            for name, arm in cl_arms.items():
                rs = [run_episode(f[tier], arm, random.Random(f[tier].seed), led,
                                  replan=replan, max_replans=args.max_replans)
                      for f in stoch]
                block[tier][name] = aggregate_episodes(rs)
        closed["replan" if replan else "open_loop"] = block
    report["closed_loop"] = closed
    report["closed_loop_config"] = {
        "p_fail": args.p_fail, "deposit_bonus": args.deposit_bonus,
        "max_replans": args.max_replans, "diffusion_T": args.closed_loop_T,
        "n_families": len(stoch),
    }

    report["training"] = {k: v.as_dict() for k, v in logs.items()}
    report["training"]["corpus"] = {"train": tr.stats, "val": va.stats}
    report["training"]["backbone"] = vars(cfg)
    report["training"]["train_config"] = vars(tcfg)
    report["args"] = vars(args)

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print()
    print(format_table(report, TIER_NAMES))
    print("\ncompute per plan (forward passes / ms):")
    for k, v in report["compute_per_plan"].items():
        print(f"  {k:12s} {v['forward_passes']:8.1f}   {v['seconds']*1000:7.2f} ms")
    print("\nheadline - AR/diffusion violation ratio by span (>1 favours diffusion):")
    for tier in TIER_NAMES:
        print(f"  {tier}:")
        for name, adv in report["headline_span_advantage_ar_over_diffusion"][tier].items():
            print(f"    {name:10s} {adv}")
    print(f"\nclosed loop (p_fail={args.p_fail}, bonus={args.deposit_bonus}):")
    hdr = f"  {'tier':8s} {'arm':10s} {'open':>6s} {'replan':>7s} {'replans':>8s} {'passes':>8s}"
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for tier in TIER_NAMES:
        for name in cl_arms:
            o = closed["open_loop"][tier][name]["success_rate"]
            r = closed["replan"][tier][name]
            print(f"  {tier:8s} {name:10s} {o:6.2f} {r['success_rate']:7.2f} "
                  f"{r['mean_replans']:8.2f} {r['mean_forward_passes']:8.1f}")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
