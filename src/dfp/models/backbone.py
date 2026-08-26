"""The transformer both arms are built on.

This file is the matched-model contract made concrete. The autoregressive
planner and the diffusion planner instantiate *this same class* with the same
width, depth, and vocabulary, and differ in exactly two things:

- `causal`: whether attention may look right. Left-to-right decoding needs a
  causal mask; whole-sequence denoising must not have one, because seeing the
  whole draft at once is the entire mechanism under test.
- what the training objective asks the output head to predict.

Everything else -- embeddings, positions, conditioning, parameter count -- is
identical by construction, so a difference in results cannot be a difference in
capacity. `tests/test_models.py` asserts the two parameter counts match.

**Two extra vocabulary slots exist in both models.** `BOS` is used only by the
autoregressive arm and `MASK` only by the diffusion arm, but both are allocated
in both, because dropping the unused one would leave the two arms with
different parameter counts for no reason anyone could defend later.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


@dataclass
class BackboneConfig:
    vocab_size: int          # real actions only; the two extras are added here
    cond_dim: int
    horizon: int
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512
    dropout: float = 0.1

    @property
    def n_tokens(self) -> int:
        """Action vocabulary plus BOS and MASK."""
        return self.vocab_size + 2

    @property
    def bos_id(self) -> int:
        return self.vocab_size

    @property
    def mask_id(self) -> int:
        return self.vocab_size + 1


class PlanTransformer(nn.Module):
    """Maps (conditioning, token sequence) to per-position logits.

    The conditioning vector is projected to a single prefix token rather than
    added to every position. That gives the autoregressive arm a natural BOS
    slot -- position 0 is the task, and predicting from it is predicting the
    first action from the task alone -- while the denoiser simply attends to it
    like any other token.
    """

    def __init__(self, cfg: BackboneConfig, causal: bool):
        super().__init__()
        self.cfg = cfg
        self.causal = causal

        self.tok = nn.Embedding(cfg.n_tokens, cfg.d_model)
        self.pos = nn.Embedding(cfg.horizon + 1, cfg.d_model)
        self.cond = nn.Sequential(
            nn.Linear(cfg.cond_dim, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,          # pre-LN: stabler at this depth
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.n_tokens)
        self.drop = nn.Dropout(cfg.dropout)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, cond: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """cond (B, cond_dim), tokens (B, H) -> logits (B, H + 1, n_tokens).

        Position 0 is the conditioning token. Logits at position i are the
        model's prediction *for* whatever sits at position i, so the two arms
        slice the same output tensor differently:

        - autoregressive reads `logits[:, :-1]`, predicting token i from
          everything strictly before it;
        - diffusion reads `logits[:, 1:]`, predicting the clean token at each
          corrupted position from the whole draft.
        """
        b, h = tokens.shape
        if h != self.cfg.horizon:
            raise ValueError(f"expected horizon {self.cfg.horizon}, got {h}")
        x = torch.cat([self.cond(cond).unsqueeze(1), self.tok(tokens)], dim=1)
        x = self.drop(x + self.pos(torch.arange(h + 1, device=tokens.device)))
        mask = None
        if self.causal:
            mask = nn.Transformer.generate_square_subsequent_mask(
                h + 1, device=tokens.device
            )
        x = self.blocks(x, mask=mask, is_causal=self.causal)
        return self.head(self.norm(x))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
