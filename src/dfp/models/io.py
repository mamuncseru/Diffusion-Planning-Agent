"""Saving and reloading trained arms.

Checkpoints carry the backbone config, so a reloaded model cannot silently
disagree with the one that was trained -- and `load_arm` rebuilds through the
same `build_ar` / `build_diffusion` used at training time rather than
reconstructing the architecture by hand.
"""

from __future__ import annotations

import pathlib
from typing import Dict, Tuple

import torch

from .ar import build_ar
from .backbone import BackboneConfig, PlanTransformer
from .diffusion import build_diffusion
from .torch_utils import pick_device


def save_arm(model: PlanTransformer, cfg: BackboneConfig, path: str) -> None:
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "cfg": vars(cfg)}, path)


def load_arm(kind: str, path: str, encoder, device="cpu") -> PlanTransformer:
    # `pick_device` first: "auto" is this project's convention, not torch's, and
    # torch.load rejects it with a message that names neither the flag nor the
    # caller that passed it.
    dev = pick_device(device)
    blob = torch.load(path, map_location=dev, weights_only=False)
    cfg = BackboneConfig(**blob["cfg"])
    if cfg.cond_dim != encoder.cond_dim or cfg.vocab_size != encoder.vocab_size:
        raise ValueError(
            f"checkpoint was trained with cond_dim={cfg.cond_dim}, "
            f"vocab={cfg.vocab_size}; this encoder has cond_dim="
            f"{encoder.cond_dim}, vocab={encoder.vocab_size}. "
            "Retrain, or rebuild the encoder that matches."
        )
    build = {"ar": build_ar, "diffusion": build_diffusion}[kind]
    model = build(encoder, cfg)
    model.load_state_dict(blob["state_dict"])
    return model.to(dev).eval()
