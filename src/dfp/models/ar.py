"""The autoregressive planner -- the headline control.

It emits a plan left to right, one action at a time, each conditioned on the
prefix already committed. That is the whole of what distinguishes it from the
diffusion arm: same backbone, same parameters, same corpus, same optimiser
budget, different decode order.

**What it may look at.** Only the conditioning vector -- goal, starting stock,
deposits, capacity -- and its own weights. It has no access to the environment's
dynamics and none to the oracle, so it cannot check a draft against the rules;
it has to have learned them. Best-of-N reranking therefore scores candidates by
the model's *own* likelihood, which is the only signal available to it.
"""

from __future__ import annotations

import random
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..envs.base import NOOP, Instance
from ..planners.base import CallLedger, Planner
from .backbone import BackboneConfig, PlanTransformer
from .torch_utils import as_float, as_long, pick_device


def ar_loss(model, cond: torch.Tensor, tokens: torch.Tensor, gen=None) -> torch.Tensor:
    """Next-action cross-entropy.

    Position 0 of the input is the conditioning token, so `logits[:, :-1]`
    predicts `tokens` with no shifting needed: logits at slot i see the task and
    every action strictly before i.
    """
    logits = model(cond, tokens)[:, :-1]
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), tokens.reshape(-1)
    )


class ARPlanner(Planner):
    name = "ar"

    def __init__(
        self,
        model: PlanTransformer,
        encoder,
        temperature: float = 1.0,
        top_k: int = 0,
        n_samples: int = 1,
        device: str = "auto",
        name: Optional[str] = None,
    ):
        self.model = model
        self.enc = encoder
        self.temperature = temperature
        self.top_k = top_k
        self.n_samples = n_samples
        self.device = pick_device(device)
        self.model.to(self.device).eval()
        if name:
            self.name = name

    @torch.no_grad()
    def _sample(
        self, cond: torch.Tensor, n: int, gen: torch.Generator,
        prefix_ids: Sequence[int] = (),
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (tokens (n, H), summed log-prob (n,)).

        One full forward pass per emitted action. No KV cache: the sequential
        dependency is the point being measured, and caching would change the
        cost without changing the number of network evaluations, which is the
        unit the compute contract is stated in.
        """
        h = self.enc.horizon
        v = self.enc.vocab_size
        toks = torch.zeros(n, h, dtype=torch.long, device=self.device)
        logp = torch.zeros(n, device=self.device)
        c = cond.unsqueeze(0).expand(n, -1)
        start = len(prefix_ids)
        for i, t in enumerate(prefix_ids):
            toks[:, i] = int(t)
        for i in range(start, h):
            logits = self.model(c, toks)[:, i, :v]     # real actions only
            if self.temperature != 1.0:
                logits = logits / max(1e-6, self.temperature)
            if self.top_k:
                kth = logits.topk(min(self.top_k, v), dim=-1).values[:, -1:]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
            logp += torch.log(probs.gather(1, nxt.unsqueeze(1)).squeeze(1) + 1e-12)
            toks[:, i] = nxt
        return toks, logp

    def plan(self, inst: Instance, rng=None, ledger=None, prefix=()):
        rng = rng or random.Random(inst.seed)
        gen = torch.Generator(device=self.device).manual_seed(rng.randrange(2**31))
        cond = as_float(self.enc.encode_instance(inst)).to(self.device)
        prefix_ids = [self.enc.stoi[a] for a in prefix][: self.enc.horizon]

        toks, logp = self._sample(cond, self.n_samples, gen, prefix_ids)
        # Rerank by the model's own likelihood. Nothing else is available to it:
        # checking a draft against the rules would require the environment.
        best = int(torch.argmax(logp).item())
        plan = self.enc.decode_plan(toks[best].tolist())

        if ledger:
            steps = self.enc.horizon - len(prefix_ids)
            ledger.charge(
                self.name,
                forward_passes=steps * self.n_samples,
                tokens=self.enc.horizon * self.n_samples,
                plans=1,
            )
        return plan


def build_ar(encoder, cfg: Optional[BackboneConfig] = None) -> PlanTransformer:
    cfg = cfg or BackboneConfig(
        vocab_size=encoder.vocab_size, cond_dim=encoder.cond_dim, horizon=encoder.horizon
    )
    return PlanTransformer(cfg, causal=True)
