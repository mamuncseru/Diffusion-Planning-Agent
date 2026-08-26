"""One training loop, used by both arms.

Shared deliberately. The matched-model contract says the two arms get the same
optimiser, the same schedule, and the same number of steps; the cheapest way to
guarantee that is for there to be exactly one implementation, with the arms
supplying only a loss function. Anything else drifts.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .torch_utils import as_float, as_long, pick_device, seed_everything


@dataclass
class TrainConfig:
    steps: int = 4000
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup: int = 200
    grad_clip: float = 1.0
    eval_every: int = 500
    seed: int = 0
    device: str = "auto"


@dataclass
class TrainLog:
    steps: List[int] = field(default_factory=list)
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    seconds: float = 0.0
    n_params: int = 0

    def as_dict(self) -> Dict[str, object]:
        return {
            "steps": self.steps,
            "train_loss": [round(x, 5) for x in self.train_loss],
            "val_loss": [round(x, 5) for x in self.val_loss],
            "seconds": round(self.seconds, 1),
            "n_params": self.n_params,
            "final_train_loss": round(self.train_loss[-1], 5) if self.train_loss else None,
            "final_val_loss": round(self.val_loss[-1], 5) if self.val_loss else None,
        }


#: (model, cond, tokens, generator) -> scalar loss
LossFn = Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Generator], torch.Tensor]


def _lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    p = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def fit(
    model: nn.Module,
    train: Tuple,
    val: Optional[Tuple],
    loss_fn: LossFn,
    cfg: TrainConfig,
) -> TrainLog:
    """`train` and `val` are (cond, tokens) array pairs."""
    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    model.to(device)

    ct, tt = as_float(train[0]).to(device), as_long(train[1]).to(device)
    cv = tv = None
    if val is not None:
        cv, tv = as_float(val[0]).to(device), as_long(val[1]).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    log = TrainLog(n_params=sum(p.numel() for p in model.parameters()))
    t0 = time.perf_counter()

    for step in range(cfg.steps):
        model.train()
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, cfg)
        idx = torch.randint(0, ct.shape[0], (min(cfg.batch_size, ct.shape[0]),), generator=gen)
        loss = loss_fn(model, ct[idx.to(device)], tt[idx.to(device)], gen)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        if step % cfg.eval_every == 0 or step == cfg.steps - 1:
            log.steps.append(step)
            log.train_loss.append(float(loss.detach()))
            log.val_loss.append(
                evaluate_loss(model, cv, tv, loss_fn, cfg) if cv is not None else float("nan")
            )
    log.seconds = time.perf_counter() - t0
    return log


@torch.no_grad()
def evaluate_loss(
    model: nn.Module, cond: torch.Tensor, tokens: torch.Tensor,
    loss_fn: LossFn, cfg: TrainConfig, batches: int = 8,
) -> float:
    """Averaged over several draws, since the diffusion loss is stochastic in
    its corruption level and a single batch would be noise."""
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 9999)
    total = 0.0
    for _ in range(batches):
        idx = torch.randint(0, cond.shape[0], (min(cfg.batch_size, cond.shape[0]),), generator=gen)
        i = idx.to(cond.device)
        total += float(loss_fn(model, cond[i], tokens[i], gen))
    return total / batches
