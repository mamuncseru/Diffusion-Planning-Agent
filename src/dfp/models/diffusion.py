"""The diffusion planner: masked (absorbing-state) discrete diffusion over plans.

**Why masked diffusion and not a continuous one.** Actions are categorical. A
continuous diffuser would have to embed them, denoise in that space, and round
back, and the rounding step would sit inside the comparison -- a win could then
be the decoder's rather than the denoiser's. The absorbing-state formulation
corrupts by replacing tokens with `[MASK]` and denoises by predicting what they
were, so the model works in the same discrete space the autoregressive arm does
and the two differ only in decode order.

**The forward process.** At corruption level `t` in (0, 1], each position is
independently replaced by `[MASK]` with probability `t`. Training samples `t`
uniformly and predicts the original tokens at the masked positions. So the model
learns to fill any subset of a plan given the rest -- which is exactly the
capability the project is testing, and exactly what left-to-right decoding
cannot do.

**Sampling.** Start from an all-masked plan and unmask over `T` rounds, keeping
the positions the model is most confident about (MaskGIT-style). Every round is
one forward pass over the whole sequence and every round may revise anything
still masked, so a commitment made early is made *because* it was confident,
not because it happened to come first in the sequence.

`T` is the compute knob. The autoregressive arm spends `H = 40` sequential
forward passes per plan; this arm spends `T`, and the two are reported against
each other at matched `T`.

**Replanning is inpainting.** Executed actions are simply held unmasked while
the rest is re-denoised. That is structurally unavailable to a left-to-right
sampler, which can only condition on a prefix and continue.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from ..envs.base import NOOP, Instance
from ..planners.base import CallLedger, Planner
from .backbone import BackboneConfig, PlanTransformer
from .torch_utils import as_float, pick_device


def diffusion_loss(model, cond: torch.Tensor, tokens: torch.Tensor, gen=None) -> torch.Tensor:
    """Cross-entropy on masked positions, at a uniformly sampled corruption level.

    The mask ratio is drawn per example rather than per batch so a single step
    sees plans corrupted from barely to entirely, which is the range sampling
    will walk through in reverse.
    """
    b, h = tokens.shape
    dev = tokens.device
    mask_id = model.cfg.mask_id

    t = torch.rand(b, 1, device=dev, generator=_dev_gen(gen, dev))
    t = t.clamp(min=1.0 / h)                       # always mask at least one
    keep = torch.rand(b, h, device=dev, generator=_dev_gen(gen, dev)) >= t
    # Guarantee a supervised position even if the draw kept everything.
    forced = torch.randint(0, h, (b,), device=dev, generator=_dev_gen(gen, dev))
    keep[torch.arange(b, device=dev), forced] = False

    x = tokens.masked_fill(~keep, mask_id)
    logits = model(cond, x)[:, 1:]                 # position 0 is the conditioning
    sel = ~keep
    return F.cross_entropy(logits[sel], tokens[sel])


def _dev_gen(gen: Optional[torch.Generator], dev: torch.device):
    """torch requires a generator on the same device as the sampled tensor."""
    if gen is None:
        return None
    return gen if gen.device == dev else None


def cosine_keep_schedule(horizon: int, steps: int) -> List[int]:
    """How many positions are unmasked after each round.

    Cosine: slow at first, so the early, most-consequential commitments are the
    few the model is surest about, then faster once the plan's shape is fixed.

    `steps` is clamped to `horizon`. Without re-masking -- which this sampler
    deliberately does not do, because committed positions must stay committed --
    a round can commit at most one new position once the schedule is that fine,
    so asking for more rounds than there are slots cannot buy anything. Clamping
    says so honestly. The earlier version instead let a "make progress every
    round" floor override the cosine, which for `steps > horizon` quietly
    replaced it with a linear schedule and made extra budget look actively
    harmful (T=80 and T=160 scoring below T=40). That was an artifact of the
    floor, not a property of the arm.
    """
    steps = max(1, min(steps, horizon))
    out: List[int] = []
    for i in range(1, steps + 1):
        frac_masked = math.cos(math.pi / 2 * i / steps)
        out.append(int(round(horizon * (1 - frac_masked))))
    # Guarantee every round unmasks at least one position. Without this the
    # cosine's flat start rounds to zero for the first rounds whenever `steps`
    # approaches `horizon`, spending forward passes that commit nothing -- which
    # would quietly overcharge this arm under the compute contract.
    for i in range(len(out)):
        out[i] = max(out[i], min(horizon, i + 1))
        if i:
            out[i] = max(out[i], out[i - 1])
    out[-1] = horizon
    return out


class DiffusionPlanner(Planner):
    name = "diffusion"

    def __init__(
        self,
        model: PlanTransformer,
        encoder,
        steps: int = 20,
        temperature: float = 1.0,
        gumbel: float = 1.0,
        anneal: bool = True,
        order: str = "confidence",
        n_samples: int = 1,
        device: str = "auto",
        name: Optional[str] = None,
    ):
        self.model = model
        self.enc = encoder
        self.steps = steps
        self.temperature = temperature
        self.gumbel = gumbel          # noise on the confidence ranking, not the tokens
        # Anneal that noise toward zero across rounds. Early rounds decide the
        # plan's skeleton and benefit from exploring which positions to commit;
        # late rounds are filling in forced detail, where randomising the order
        # only costs accuracy. Constant noise treats both the same.
        self.anneal = anneal
        # Which positions get committed each round. `confidence` is what masked
        # diffusion normally does. The other two are ablations, and they are the
        # ones that separate the model from the decode order: if this same
        # bidirectional model does well filling positions left to right, then it
        # has learned the domain and the confidence ordering is what costs it --
        # which would say the domain's constraints are sequential, since a plan's
        # legality depends on the resource state its prefix built up. If it does
        # badly in every order, the bidirectional objective itself is the cost.
        if order not in ("confidence", "left_to_right", "random"):
            raise ValueError(f"unknown order: {order!r}")
        self.order = order
        self.n_samples = n_samples
        self.device = pick_device(device)
        self.model.to(self.device).eval()
        if name:
            self.name = name

    @torch.no_grad()
    def _denoise(
        self, cond: torch.Tensor, n: int, gen: torch.Generator,
        prefix_ids: Sequence[int] = (),
        trace: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, v = self.enc.horizon, self.enc.vocab_size
        mask_id = self.model.cfg.mask_id
        dev = self.device
        self._last_passes = 0

        x = torch.full((n, h), mask_id, dtype=torch.long, device=dev)
        # Once a position is filled it keeps its value. Progressive commitment
        # is the entire mechanism: each round conditions on what is already
        # decided, so the plan coordinates with itself. Re-sampling committed
        # positions every round instead would end -- at the final round, where
        # every position is due -- in one independent draw per slot from its own
        # marginal, which is sampling with no coordination at all.
        committed = torch.zeros(n, h, dtype=torch.bool, device=dev)
        for i, t in enumerate(prefix_ids):
            x[:, i] = int(t)
            committed[:, i] = True

        c = cond.unsqueeze(0).expand(n, -1)
        n_prefix = len(prefix_ids)

        schedule = cosine_keep_schedule(h, self.steps)
        for round_i, keep_n in enumerate(schedule):
            target = max(keep_n, n_prefix)
            n_new = target - int(committed[0].sum().item())
            if n_new <= 0:
                continue
            logits = self.model(c, x)[:, 1:, :v]   # real actions only; never emit MASK
            self._last_passes += 1
            probs = F.softmax(logits / max(1e-6, self.temperature), dim=-1)
            drawn = torch.multinomial(
                probs.reshape(-1, v), 1, generator=gen
            ).reshape(n, h)
            conf = probs.gather(-1, drawn.unsqueeze(-1)).squeeze(-1).log()
            if self.order == "left_to_right":
                # Rank by position, so slot 0 is committed first and so on.
                conf = -torch.arange(h, device=dev, dtype=conf.dtype).expand(n, h).clone()
            elif self.order == "random":
                conf = torch.rand(n, h, device=dev, generator=gen)
            else:
                scale = self.gumbel
                if self.anneal and len(schedule) > 1:
                    scale *= 1.0 - round_i / (len(schedule) - 1)
                if scale > 0:
                    u = torch.rand(conf.shape, device=dev, generator=gen).clamp_(1e-9, 1 - 1e-9)
                    conf = conf + scale * (-torch.log(-torch.log(u)))
            # Already-decided positions are not candidates.
            conf = conf.masked_fill(committed, float("-inf"))

            order = conf.argsort(dim=-1, descending=True)
            sel = torch.zeros(n, h, dtype=torch.bool, device=dev)
            sel.scatter_(1, order[:, :n_new], True)
            sel &= ~committed
            x = torch.where(sel, drawn, x)
            committed |= sel
            if trace is not None:
                trace.append((x.clone(), committed.clone()))

        # Anything the schedule left masked (it should not) is filled greedily.
        if bool((~committed).any()):
            logits = self.model(c, x)[:, 1:, :v]
            self._last_passes += 1
            x = torch.where(committed, x, logits.argmax(-1))

        # Final pass to score the completed plan under the model.
        logits = self.model(c, x)[:, 1:, :v]
        self._last_passes += 1
        lp = F.log_softmax(logits, dim=-1)
        logp = lp.gather(-1, x.clamp(max=v - 1).unsqueeze(-1)).squeeze(-1).sum(-1)
        return x, logp

    def plan(self, inst: Instance, rng=None, ledger=None, prefix=()):
        rng = rng or random.Random(inst.seed)
        gen = torch.Generator(device=self.device).manual_seed(rng.randrange(2**31))
        cond = as_float(self.enc.encode_instance(inst)).to(self.device)
        prefix_ids = [self.enc.stoi[a] for a in prefix][: self.enc.horizon]

        toks, logp = self._denoise(cond, self.n_samples, gen, prefix_ids)
        best = int(torch.argmax(logp).item())
        plan = self.enc.decode_plan(toks[best].tolist())

        if ledger:
            ledger.charge(
                self.name,
                # Rounds actually executed, counted during denoising rather than
                # inferred from `steps`. A round that has nothing left to commit
                # is skipped, so charging `steps + 1` would bill this arm for
                # passes it never made.
                forward_passes=self._last_passes * self.n_samples,
                tokens=self.enc.horizon * self.n_samples,
                plans=1,
            )
        return plan


def build_diffusion(encoder, cfg: Optional[BackboneConfig] = None) -> PlanTransformer:
    cfg = cfg or BackboneConfig(
        vocab_size=encoder.vocab_size, cond_dim=encoder.cond_dim, horizon=encoder.horizon
    )
    return PlanTransformer(cfg, causal=False)
