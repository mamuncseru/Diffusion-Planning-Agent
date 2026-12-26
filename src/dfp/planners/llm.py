"""The LLM planner arm.

This is the *practical* comparison the project was commissioned to make -- a
prompted language model asked for a whole plan -- and it is kept deliberately
separate from the controlled one. The controlled comparison is `ar` against
`diffusion`: same backbone, same data, same budget, differing only in decode
order. This arm differs from those in every way at once, so it answers a
different question: how does a general-purpose model do on the same tasks.

**One asymmetry has to be stated up front, because it favours this arm.** The
LLM is *told the rules* -- the recipes, the furnace, the capacity -- in its
prompt. The learned arms were told nothing and had to infer all of it from
plans. So an LLM win here is not evidence that prompting beats training; it is,
at most, evidence that stating the rules is worth more than learning them. The
matched comparison to `ar` is the one that isolates decode order, and this arm
does not participate in it.

The planner never touches the environment or the oracle. It builds a prompt,
reads back a plan, and repairs the plan only syntactically -- dropping tokens
that are not actions and padding to the horizon. It cannot check feasibility,
because checking feasibility would mean simulating the world.
"""

from __future__ import annotations

import random
import re
from typing import Dict, List, Optional, Sequence

from ..envs.base import NOOP, STOKE, Domain, Instance, pad
from .base import CallLedger, Planner

_ACTION = re.compile(r"\b(NOOP|STOKE|GATHER:[a-z_]+|MAKE:[a-z_]+)\b")


def render_rules(domain: Domain) -> str:
    lines = [
        "RULES",
        "Actions: GATHER:<resource>, STOKE, MAKE:<item>, NOOP",
        f"- GATHER:<r> takes one <r> from its deposit. Deposits are finite.",
        f"- STOKE burns 1 {domain.fuel_source} and adds {domain.fuel_per_coal} "
        f"furnace charges.",
        "- MAKE:<item> consumes the recipe inputs below. Recipes marked [furnace]",
        "  also burn one furnace charge, so the furnace must be stoked first.",
        "- You may hold at most CAPACITY items at once. Furnace charges and",
        "  resources still in the ground do not count toward it.",
        f"- {domain.fuel_source} is both the furnace fuel and a direct input to some",
        "  recipes, so it has to be budgeted across the whole plan.",
        "",
        "RECIPES",
    ]
    for name, rec in domain.recipes.items():
        ins = " + ".join(f"{r} x{k}" for r, k in rec.inputs.items())
        lines.append(f"  {name} <- {ins}" + ("  [furnace]" if rec.furnace else ""))
    return "\n".join(lines)


def render_task(inst: Instance, budget: int) -> str:
    def counts(d, keys=None) -> str:
        items = [(k, v) for k, v in sorted(d.items()) if v and not k.startswith("_dep:")]
        return " ".join(f"{k} x{v}" for k, v in items) or "nothing"

    return "\n".join([
        "TASK",
        f"GOAL: {counts(inst.goal)}",
        f"HAVE: {counts(inst.start_inventory)}",
        "DEPOSITS: " + " ".join(
            f"{r} x{inst.deposits.get(r, 0)}" for r in inst.domain.raws
        ),
        f"CAPACITY: {inst.capacity}",
        "",
        f"Write a plan of at most {budget} actions, one action per line, after a",
        "line reading PLAN:. Use only the action names above. Do not explain.",
    ])


def build_prompt(inst: Instance, budget: int, shots: Sequence[str] = ()) -> str:
    parts = [render_rules(inst.domain), ""]
    for shot in shots:
        parts += [shot, ""]
    parts.append(render_task(inst, budget))
    return "\n".join(parts)


def parse_plan(text: str, domain: Domain, horizon: int) -> List[str]:
    """Pull actions out of a completion, syntactically only.

    Everything that is not a legal action name is dropped. No feasibility check
    happens here and none can: that would require simulating the world, which
    this arm has no access to.
    """
    body = text.split("PLAN:", 1)[-1]
    vocab = set(domain.vocab())
    plan = [a for a in _ACTION.findall(body) if a in vocab]
    return pad(plan[:horizon], horizon)


class LLMPlanner(Planner):
    name = "llm"

    def __init__(
        self,
        backend,
        budget: Optional[int] = None,
        temperature: float = 0.7,
        max_new_tokens: int = 700,
        shots: Sequence[str] = (),
        name: Optional[str] = None,
    ):
        self.backend = backend
        self.budget = budget
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.shots = list(shots)
        # Parse bookkeeping. Without it, "the model planned badly" and "the
        # parser failed" are the same number, and they need completely
        # different fixes.
        self.stats: Dict[str, int] = {
            "calls": 0, "empty_completions": 0, "no_marker": 0,
            "actions_parsed": 0, "plans_with_no_actions": 0,
        }
        if name:
            self.name = name

    def plan(self, inst: Instance, rng=None, ledger=None, prefix=()):
        rng = rng or random.Random(inst.seed)
        budget = self.budget or inst.horizon
        prompt = build_prompt(inst, budget, self.shots)
        comp = self.backend.complete(
            [prompt], max_new_tokens=self.max_new_tokens,
            temperature=self.temperature, seed=rng.randrange(2**31),
        )[0]
        plan = parse_plan(comp.text, inst.domain, inst.horizon)

        self.stats["calls"] += 1
        if not comp.text.strip():
            self.stats["empty_completions"] += 1
        if "PLAN:" not in comp.text:
            self.stats["no_marker"] += 1
        n_actions = sum(1 for a in plan if a != NOOP)
        self.stats["actions_parsed"] += n_actions
        if not n_actions:
            self.stats["plans_with_no_actions"] += 1

        if prefix:
            plan = pad((list(prefix) + plan)[: inst.horizon], inst.horizon)
        if ledger:
            ledger.charge(self.name, forward_passes=1,
                          tokens=comp.total_tokens, plans=1)
        return plan
