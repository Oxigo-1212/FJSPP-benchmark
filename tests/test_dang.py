"""The model of Dang et al. (2026) with one factory must decide exactly the same F_H as ORG (encoders/org.py)."""

import pytest
from pysat.solvers import Solver

from encoders.dang import bound_dang, encode_dang, estimate_dang
from solvers.common import lower_bound, validate
from solvers.sat import solve

from .conftest import random_instance
from .test_roe import duplicated_instance, uniform_instance

MAKE = {"random": lambda s: random_instance(3, 3, 3, seed=s),
        "uniform": lambda s: uniform_instance(3, 3, 3, seed=s),
        "duplicated": lambda s: duplicated_instance(4, seed=s)}


@pytest.mark.parametrize("kind", sorted(MAKE))
def test_dang_decision_problem_matches_org(kind):
    for seed in range(8):
        inst = MAKE[kind](5000 + seed)
        opt = solve(inst, backend="glucose4", encoding="org").makespan
        for H in range(max(0, lower_bound(inst) - 1), opt + 3):
            enc = encode_dang(inst, H)
            with Solver(name="glucose4", bootstrap_with=enc.clauses) as s:
                assert s.solve() == (H >= opt), (kind, seed, H, opt)


@pytest.mark.parametrize("kind", sorted(MAKE))
def test_dang_bound_assumptions(kind):
    """F_H with the indicator of 'C_max <= T' is satisfiable iff T >= opt."""
    for seed in range(5):
        inst = MAKE[kind](6000 + seed)
        opt = solve(inst, backend="glucose4", encoding="org").makespan
        enc = encode_dang(inst, opt + 4)
        with Solver(name="glucose4", bootstrap_with=enc.clauses) as s:
            for T in range(opt + 3, max(0, lower_bound(inst) - 2), -1):
                lits = bound_dang(enc, T)
                if lits is None:
                    assert T < opt
                    continue
                s.append_formula(enc.pending)
                enc.pending.clear()
                assert s.solve(assumptions=lits) == (T >= opt), (kind, seed, T, opt)


@pytest.mark.parametrize("kind", sorted(MAKE))
def test_dang_estimate_is_exact(kind):
    for seed in range(5):
        inst = MAKE[kind](7000 + seed)
        for H in (lower_bound(inst), lower_bound(inst) + 7, 2 * lower_bound(inst)):
            enc = encode_dang(inst, H)
            if enc.infeasible:
                continue
            assert estimate_dang(inst, H) == (enc.n_vars, enc.n_clauses), (kind, seed, H)


OPTS = [
    dict(search="descent", lb="jps", ub=0.5),
    dict(search="binary"),
    dict(search="descent"),
    dict(search="descent", incremental=False),
]


@pytest.mark.parametrize("opts", OPTS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()))
def test_dang_finds_optimum(opts, known):
    name, inst, opt = known
    r = solve(inst, backend="cadical195", encoding="dang", **opts)
    assert r.status == "optimal" and r.makespan == opt, (name, r.status, r.makespan)
    assert not validate(inst, r.schedule)
