"""Turning an instance and a plan into tensors.

Both the diffusion planner and the autoregressive transformer use *this* module
and no other. That is part of the matched-model contract: if the two arms saw
the task through different encoders, a win would be an encoder result rather
than a decoding-order result.

Two things are deliberately absent from the conditioning vector:

- **`optimal_len`.** It comes from the oracle, and the isolation contract says
  no planner may consult the oracle. Handing over the answer's length is a
  quiet way of consulting it.
- **Anything derived from a solved plan.** Only the task statement is encoded:
  what is wanted, what is in hand, what is in the ground, how much can be
  carried. All four are things an agent facing the task would be told.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np

from ..envs.base import FUEL, Domain, Instance


class Encoder:
    """Fixed-width encoding of a `forge` instance and its plans."""

    def __init__(self, domain: Domain, horizon: int):
        self.domain = domain
        self.horizon = horizon
        self.vocab: List[str] = domain.vocab()
        self.stoi: Dict[str, int] = {a: i for i, a in enumerate(self.vocab)}
        self.itos: Dict[int, str] = {i: a for a, i in self.stoi.items()}
        # Conditioning layout, fixed once so the two arms cannot drift apart.
        self.items: Tuple[str, ...] = tuple(domain.recipes)
        self.raws: Tuple[str, ...] = tuple(domain.raws)
        # FUEL is in the conditioning because a plan resumed mid-episode may
        # start with the furnace already lit. Leaving it out would make the
        # single most consequential piece of mid-episode state invisible, and
        # every replan would budget coal for a fire that is already burning.
        self.carriable: Tuple[str, ...] = self.raws + self.items + (FUEL,)
        self.cond_dim = len(self.items) + len(self.carriable) + len(self.raws) + 1

    # -- plans -------------------------------------------------------------

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode_plan(self, plan: Sequence[str]) -> np.ndarray:
        if len(plan) != self.horizon:
            raise ValueError(f"plan of {len(plan)} actions, horizon is {self.horizon}")
        return np.array([self.stoi[a] for a in plan], dtype=np.int64)

    def decode_plan(self, ids: Sequence[int]) -> List[str]:
        return [self.itos[int(i)] for i in ids]

    # -- instances ---------------------------------------------------------

    def encode_instance(self, inst: Instance) -> np.ndarray:
        """[goal counts | starting stock | deposits | capacity].

        Counts are left as raw magnitudes rather than normalised: they are small
        integers with a meaning ("two of these"), and the arithmetic the planner
        has to get right is arithmetic on exactly these numbers.
        """
        goal = [float(inst.goal.get(x, 0)) for x in self.items]
        start = [float(inst.start_inventory.get(x, 0)) for x in self.carriable]
        deps = [float(inst.deposits.get(r, 0)) for r in self.raws]
        return np.array(goal + start + deps + [float(inst.capacity)], dtype=np.float32)

    def encode_batch(
        self, instances: Sequence[Instance], plans: Sequence[Sequence[str]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        cond = np.stack([self.encode_instance(i) for i in instances])
        ids = np.stack([self.encode_plan(p) for p in plans])
        return cond, ids

    def describe(self) -> Dict[str, object]:
        return {
            "vocab_size": self.vocab_size,
            "vocab": self.vocab,
            "horizon": self.horizon,
            "cond_dim": self.cond_dim,
            "cond_layout": {
                "goal": [f"goal:{x}" for x in self.items],
                "start": [f"have:{x}" for x in self.carriable],
                "deposits": [f"dep:{r}" for r in self.raws],
                "capacity": ["capacity"],
            },
        }
