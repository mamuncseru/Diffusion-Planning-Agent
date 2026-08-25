"""The contracts, enforced by reading the code rather than trusting comments.

These are the tests that keep the comparison honest. Every one of them
corresponds to a claim in ROADMAP.md that would be worthless if it were only a
convention.
"""

import ast
import pathlib

import pytest

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "dfp"
PLANNERS = SRC / "planners"

#: The single sanctioned exception. It reads the true rules on purpose, exists
#: to measure the ceiling, and is excluded from every headline number.
ORACLE_EXEMPT = {"oracle.py"}


def imported_modules(path: pathlib.Path):
    tree = ast.parse(path.read_text())
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.add(("." * node.level) + (node.module or ""))
    return out


def planner_files():
    return [p for p in PLANNERS.glob("*.py") if p.name != "__init__.py"]


def test_no_planner_imports_the_oracle():
    """The isolation contract. A planner that can call the solver is the solver."""
    offenders = []
    for path in planner_files():
        if path.name in ORACLE_EXEMPT:
            continue
        for mod in imported_modules(path):
            if "solver" in mod:
                offenders.append(f"{path.name} imports {mod}")
    assert not offenders, offenders


def test_the_oracle_arm_declares_itself():
    """Anything that reads the true rules must be flaggable for exclusion."""
    from dfp.planners.oracle import OraclePlanner
    from dfp.planners.base import MyopicPlanner, RandomPlanner

    assert OraclePlanner.is_oracle is True
    assert RandomPlanner.is_oracle is False
    assert MyopicPlanner.is_oracle is False


def test_solver_import_is_confined_to_the_exempt_file():
    """Guards against a new planner file quietly gaining oracle access."""
    users = {p.name for p in planner_files()
             if any("solver" in m for m in imported_modules(p))}
    assert users <= ORACLE_EXEMPT, f"unexpected solver users: {users - ORACLE_EXEMPT}"


def test_both_arms_share_one_encoder():
    """The matched-model contract: one encoder module, not one per arm."""
    encoders = list((SRC / "data").glob("*encoding*.py"))
    assert len(encoders) == 1, f"expected exactly one encoder, found {encoders}"


def test_planners_do_not_import_the_generator():
    """An arm that can regenerate the instance can read its construction."""
    offenders = [f"{p.name}" for p in planner_files()
                 if any("generator" in m for m in imported_modules(p))]
    assert not offenders, offenders


def test_ledger_is_charged_by_the_harness_not_self_reported():
    """Arms take a ledger they do not own; they must not construct one."""
    for path in planner_files():
        src = path.read_text()
        assert "CallLedger()" not in src, f"{path.name} builds its own ledger"
