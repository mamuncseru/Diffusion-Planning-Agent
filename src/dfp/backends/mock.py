"""A deterministic, offline backend with a dial on how good it is.

Its job is not to imitate an LLM's prose. It is to let the whole LLM-planner
path -- prompt construction, parsing, repair, scoring, ledger accounting -- be
exercised and tested on a machine with no GPU and no network, at a *chosen*
quality level. That matters because most of the bugs in an LLM arm are in the
plumbing around the model, and those bugs are much easier to find against a
backend whose output you already know the right answer for.

`competence` is the dial: 1.0 emits the rule-based plan verbatim, 0.0 emits
noise, and values between corrupt a fraction of the actions. So a test can ask
"does the parser survive a 30%-garbled plan" and get a deterministic answer.
"""

from __future__ import annotations

import random
import re
from typing import Dict, List, Optional, Sequence

from ..envs.base import NOOP, Instance
from ..envs.generator import FORGE_V1
from .base import Completion, LLMBackend

_GOAL = re.compile(r"^\s*GOAL:\s*(.+)$", re.M)
_HAVE = re.compile(r"^\s*HAVE:\s*(.+)$", re.M)


class MockBackend(LLMBackend):
    """Reads the task back out of the prompt and answers at a set competence."""

    name = "mock"

    def __init__(self, competence: float = 0.8, seed: int = 0, domain=FORGE_V1):
        self.competence = competence
        self.seed = seed
        self.domain = domain
        self.calls = 0

    def complete(self, prompts, max_new_tokens=512, temperature=0.7, seed=None):
        out: List[Completion] = []
        for i, prompt in enumerate(prompts):
            rng = random.Random((seed if seed is not None else self.seed) * 977 + i
                                + len(prompt))
            body = self._answer(prompt, rng)
            self.calls += 1
            out.append(Completion(
                text=body,
                prompt_tokens=max(1, len(prompt) // 4),
                output_tokens=max(1, len(body) // 4),
            ))
        return out

    def _answer(self, prompt: str, rng: random.Random) -> str:
        vocab = [a for a in self.domain.vocab() if a != NOOP]
        # The prompt states the plan length; without it, guess a plausible one.
        m = re.search(r"at most (\d+) actions", prompt)
        n = int(m.group(1)) if m else 24
        n = max(4, min(n, 40))

        # A rule-following skeleton, then corruption at the chosen rate.
        skeleton = _skeleton_from_prompt(prompt, self.domain, n, rng)
        plan: List[str] = []
        for a in skeleton:
            if rng.random() > self.competence:
                plan.append(rng.choice(vocab))
            else:
                plan.append(a)
        return "PLAN:\n" + "\n".join(plan) + "\n"


def _skeleton_from_prompt(prompt: str, domain, n: int, rng: random.Random) -> List[str]:
    """A crude but rule-respecting plan, built from the goal line in the prompt."""
    m = _GOAL.search(prompt)
    goals: List[str] = []
    if m:
        for tok in re.findall(r"([a-z_]+)\s*x\s*(\d+)", m.group(1)):
            goals += [tok[0]] * int(tok[1])
    if not goals:
        goals = [rng.choice(list(domain.recipes))]

    plan: List[str] = []
    for target in goals:
        if target not in domain.recipes:
            continue
        need: Dict[str, int] = {}
        furnace = 0
        stack = [(target, 1)]
        while stack and len(plan) < n:
            x, k = stack.pop()
            if x not in domain.recipes:
                need[x] = need.get(x, 0) + k
                continue
            if domain.recipes[x].furnace:
                furnace += k
            for r, c in domain.recipes[x].inputs.items():
                stack.append((r, c * k))
        for r, k in need.items():
            plan += [f"GATHER:{r}"] * k
        plan += ["STOKE"] * -(-furnace // domain.fuel_per_coal)
        plan += _build_order(domain, target)
    return plan[:n]


def _build_order(domain, target: str) -> List[str]:
    out: List[str] = []

    def visit(x: str, k: int) -> None:
        if x not in domain.recipes:
            return
        for r, c in domain.recipes[x].inputs.items():
            visit(r, c * k)
        out.extend([f"MAKE:{x}"] * k)

    visit(target, 1)
    return out
