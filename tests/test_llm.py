"""The LLM arm: prompt construction, parsing, repair, and accounting.

Most of what can go wrong in an LLM arm is in the plumbing around the model
rather than in the model, so these run against a backend whose output is known
in advance and whose quality is a dial.
"""

import random

import pytest

from dfp.backends import Completion, LLMBackend, MockBackend
from dfp.envs import FORGE_V1, HORIZON, NOOP, ForgeEnv, families
from dfp.planners import CallLedger, LLMPlanner, build_prompt, parse_plan
from dfp.planners.llm import render_rules, render_task

FAMS = families(8, seed0=2_000_000)
INST = FAMS[0]["medium"]


# -- prompt ----------------------------------------------------------------

def test_prompt_states_every_recipe():
    rules = render_rules(FORGE_V1)
    for name, rec in FORGE_V1.recipes.items():
        assert name in rules
        for r in rec.inputs:
            assert r in rules
    assert "[furnace]" in rules


def test_prompt_states_the_task_without_leaking_the_answer():
    """The LLM is told the rules -- an asymmetry that favours it -- but it must
    not be told the plan or its length."""
    task = render_task(INST, 26)
    assert "GOAL:" in task and "CAPACITY:" in task and "DEPOSITS:" in task
    assert str(INST.optimal_len) not in task.split("at most")[0]
    assert "optimal" not in task.lower()


def test_prompt_reports_the_dual_purpose_resource():
    assert FORGE_V1.fuel_source in render_rules(FORGE_V1)
    assert "budgeted across the whole plan" in render_rules(FORGE_V1)


# -- parsing ---------------------------------------------------------------

def test_parse_extracts_actions_after_the_marker():
    text = "Here is my reasoning, MAKE:engine is needed.\nPLAN:\nGATHER:coal\nSTOKE\n"
    plan = parse_plan(text, FORGE_V1, HORIZON)
    assert plan[:2] == ["GATHER:coal", "STOKE"]
    assert plan[2:] == [NOOP] * (HORIZON - 2)


def test_parse_drops_invented_actions():
    text = "PLAN:\nGATHER:coal\nFLY:away\nMAKE:unobtanium\nSTOKE\n"
    assert parse_plan(text, FORGE_V1, HORIZON)[:2] == ["GATHER:coal", "STOKE"]


def test_parse_truncates_an_overlong_plan():
    text = "PLAN:\n" + "\n".join(["STOKE"] * (HORIZON + 25))
    plan = parse_plan(text, FORGE_V1, HORIZON)
    assert len(plan) == HORIZON and all(a == "STOKE" for a in plan)


def test_parse_survives_an_empty_or_refusing_completion():
    for text in ("", "I cannot help with that.", "PLAN:\n"):
        plan = parse_plan(text, FORGE_V1, HORIZON)
        assert plan == [NOOP] * HORIZON


def test_parse_without_the_marker_still_finds_actions():
    assert parse_plan("GATHER:iron then STOKE", FORGE_V1, HORIZON)[:2] == \
        ["GATHER:iron", "STOKE"]


# -- planner ---------------------------------------------------------------

def test_planner_emits_a_horizon_length_plan_of_real_actions():
    plan = LLMPlanner(MockBackend(competence=0.9)).plan(INST)
    assert len(plan) == INST.horizon
    assert set(plan) <= set(FORGE_V1.vocab())


def test_competence_dial_is_monotone_in_violations():
    """The dial exists so the plumbing can be tested at a known quality."""
    counts = []
    for comp in (1.0, 0.6, 0.1):
        plan = LLMPlanner(MockBackend(competence=comp, seed=3)).plan(INST, random.Random(0))
        counts.append(len(ForgeEnv(INST).validate(plan).violations))
    assert counts[0] < counts[-1]


def test_planner_honours_an_executed_prefix():
    prefix = ["GATHER:coal", "STOKE"]
    plan = LLMPlanner(MockBackend()).plan(INST, prefix=prefix)
    assert plan[:2] == prefix and len(plan) == INST.horizon


def test_tokens_are_charged_to_the_ledger_by_the_harness():
    led = CallLedger()
    LLMPlanner(MockBackend(), name="llm").plan(INST, ledger=led)
    assert led.by_arm["llm"]["tokens"] > 0
    assert led.by_arm["llm"]["plans"] == 1
    assert led.by_arm["llm"]["forward_passes"] == 1


def test_planner_is_deterministic_for_a_fixed_seed():
    a = LLMPlanner(MockBackend()).plan(INST, random.Random(7))
    b = LLMPlanner(MockBackend()).plan(INST, random.Random(7))
    assert a == b


def test_backend_reports_tokens_but_does_not_charge_itself():
    """Accounting belongs to the harness; a backend that totals its own cost
    can flatter the arm using it."""
    import inspect
    from dfp.backends import mock
    assert "CallLedger" not in inspect.getsource(mock)
    c = MockBackend().complete(["GOAL: gear x1"])[0]
    assert isinstance(c, Completion) and c.total_tokens > 0


def test_a_backend_that_returns_prose_yields_an_empty_plan_not_a_crash():
    class Chatty(LLMBackend):
        name = "chatty"

        def complete(self, prompts, max_new_tokens=512, temperature=0.7, seed=None):
            return [Completion("I would rather discuss something else.", 10, 8)
                    for _ in prompts]

    plan = LLMPlanner(Chatty()).plan(INST)
    assert plan == [NOOP] * INST.horizon


def test_hf_backend_resolves_a_cached_repo_id_to_a_local_path():
    """Compute nodes have no outbound network and `transformers` treats a repo
    id as something to resolve online even when it is already cached."""
    from dfp.backends.hf import resolve_local
    got = resolve_local("Qwen/Qwen2.5-1.5B-Instruct")
    if got != "Qwen/Qwen2.5-1.5B-Instruct":
        import os
        assert os.path.isdir(got) and os.path.exists(os.path.join(got, "config.json"))


def test_hf_backend_passes_through_an_uncached_name_unchanged():
    from dfp.backends.hf import resolve_local
    assert resolve_local("Nobody/Not-A-Real-Model") == "Nobody/Not-A-Real-Model"


def test_hf_backend_imports_lazily():
    """The suite must run with neither transformers nor a GPU present."""
    import inspect
    from dfp.backends import hf
    src = inspect.getsource(hf)
    top = src.split("class HFBackend")[0]
    assert "import transformers" not in top and "from transformers" not in top
