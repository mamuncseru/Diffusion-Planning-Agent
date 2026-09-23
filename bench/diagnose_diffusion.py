"""Is the diffusion arm undertrained, or is generating whole plans just harder?

The two have the same symptom -- bad samples -- and completely different fixes,
so the question is settled by measuring the denoiser directly rather than by
looking at what it generates.

Mask a held-out optimal plan at a known ratio and ask the model to fill the gaps
in one shot. At a low ratio this is nearly free: 39 correct actions are visible
and one is missing, and the resource bookkeeping pins it down. If the model
cannot do *that*, it has not learned the domain and the arm is undertrained. If
it does it well and still degrades toward high ratios, then the model is fine
and the difficulty is in generating a whole coherent plan from nothing, which is
the task the arm is actually asked to do.

The autoregressive arm is measured on the same plans under the matching
condition -- predict every action from its true prefix, teacher-forced -- so the
two numbers sit on the same axis at the one ratio where they mean the same
thing.
"""

import argparse
import json
import pathlib
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from dfp.data import build  # noqa: E402
from dfp.models.io import load_arm  # noqa: E402
from dfp.models.torch_utils import as_float, as_long, pick_device  # noqa: E402


@torch.no_grad()
def reconstruct(model, cond, tokens, ratio, gen, mask_id):
    """One-shot fill of a fraction `ratio` of positions. Returns accuracy."""
    keep = torch.rand(tokens.shape, device=tokens.device, generator=gen) >= ratio
    x = tokens.masked_fill(~keep, mask_id)
    logits = model(cond, x)[:, 1:, : model.cfg.vocab_size]
    pred = logits.argmax(-1)
    sel = ~keep
    if not bool(sel.any()):
        return None
    return float((pred[sel] == tokens[sel]).float().mean())


@torch.no_grad()
def teacher_forced(model, cond, tokens):
    """Autoregressive accuracy with the true prefix -- the matching condition."""
    logits = model(cond, tokens)[:, :-1, : model.cfg.vocab_size]
    return float((logits.argmax(-1) == tokens).float().mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-families", type=int, default=120)
    ap.add_argument("--ratios", type=float, nargs="+",
                    default=[0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    ap.add_argument("--ar-ckpt", default="runs/ar.pt")
    ap.add_argument("--diffusion-ckpt", default="runs/diffusion.pt")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="runs/diagnose.json")
    args = ap.parse_args()

    corpus = build("test", args.test_families, seed0=2_000_000,
                   plans_per_instance=2, resume_per_plan=0)
    enc = corpus.encoder
    dev = pick_device(args.device)
    cond, ids = corpus.tensors()
    cond, ids = as_float(cond).to(dev), as_long(ids).to(dev)

    df = load_arm("diffusion", args.diffusion_ckpt, enc, args.device)
    ar = load_arm("ar", args.ar_ckpt, enc, args.device)
    gen = torch.Generator(device=dev).manual_seed(0)

    rows = []
    for r in args.ratios:
        accs = [reconstruct(df, cond, ids, r, gen, df.cfg.mask_id) for _ in range(5)]
        accs = [a for a in accs if a is not None]
        rows.append({"mask_ratio": r, "diffusion_fill_accuracy": sum(accs) / len(accs)})

    ar_acc = teacher_forced(ar, cond, ids)
    out = {"n_plans": int(ids.shape[0]), "rows": rows,
           "ar_teacher_forced_accuracy": ar_acc}
    p = pathlib.Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))

    print(f"{int(ids.shape[0])} held-out optimal plans\n")
    print(f"{'mask ratio':>11s} {'diffusion one-shot fill acc':>28s}")
    for row in rows:
        print(f"{row['mask_ratio']:11.3f} {row['diffusion_fill_accuracy']:28.4f}")
    print(f"\nAR teacher-forced next-action accuracy: {ar_acc:.4f}")
    print("(comparable to the diffusion row at the lowest mask ratio: both are"
          "\n predicting an action with the rest of the plan essentially known)")
    print(f"\n-> {p}")


if __name__ == "__main__":
    main()
