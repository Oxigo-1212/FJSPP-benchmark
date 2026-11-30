"""COE (compact order encoding) must decide exactly the same F_H as ORG (encoders/org.py)."""

import pytest
from pysat.solvers import Solver

from encoders.coe import IntVar, _le, encode3, Encoding3
from solvers.common import lower_bound, validate
from solvers.sat import solve

from .conftest import random_instance
from .test_roe import duplicated_instance, uniform_instance


@pytest.mark.parametrize("B", [2, 3, 4, 7])
def test_le_gadget_exhaustive(B):
    """x + c <= y for all digit values, all small c, with and without a condition literal."""
    for Wx in (0, 3, 9):
        for Wy in (0, 4, 10):
            for c in range(-12, 13):
                enc = Encoding3(None, 0, B, [])
                x = IntVar(0, Wx, B, enc.n_vars); enc.n_vars += x.n_vars
                y = IntVar(0, Wy, B, enc.n_vars); enc.n_vars += y.n_vars
                out = x.clauses() + y.clauses()
                _le(enc, [], x, c, y, out)
                for xs in range(Wx + 1):
                    for ys in range(Wy + 1):
                        assume = x.phase(xs) + y.phase(ys)
                        with Solver(name="glucose4", bootstrap_with=out) as s:
                            assert s.solve(assumptions=assume) == (xs + c <= ys), (B, Wx, Wy, c, xs, ys)


@pytest.mark.parametrize("B", [0, 2, 3, 5])
@pytest.mark.parametrize("kind", ["random", "uniform", "duplicated"])
def test_coe_decision_problem_matches_org(B, kind):
    make = {"random": lambda s: random_instance(3, 3, 3, seed=s),
            "uniform": lambda s: uniform_instance(3, 3, 3, seed=s),
            "duplicated": lambda s: duplicated_instance(4, seed=s)}[kind]
    for seed in range(6):
        inst = make(4000 + seed)
        opt = solve(inst, backend="glucose4", encoding="org").makespan
        for H in range(max(0, lower_bound(inst) - 1), opt + 2):
            enc = encode3(inst, H, base=B)
            with Solver(name="glucose4", bootstrap_with=enc.clauses) as s:
                assert s.solve() == (H >= opt), (kind, B, seed, H, opt)


OPTS = [
    dict(search="descent"),
    dict(search="binary"),
    dict(search="descent", base=2),
    dict(search="descent", lb="jps", ub=0.1),
    dict(search="binary", incremental=False),
    dict(search="descent", incremental=False, base=3),
]


@pytest.mark.parametrize("opts", OPTS, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()))
def test_coe_finds_optimum(opts, known):
    name, inst, opt = known
    r = solve(inst, backend="cadical195", encoding="coe", **opts)
    assert r.status == "optimal" and r.makespan == opt == r.lower_bound, name
    assert validate(inst, r.schedule) == []


@pytest.mark.parametrize("seed", range(25))
def test_coe_matches_org_on_random(seed):
    inst = random_instance(3 + seed % 3, 2 + seed % 3, 2 + seed % 3, seed=5000 + seed)
    ref = solve(inst, backend="glucose4", encoding="org")
    r = solve(inst, backend="glucose4", encoding="coe", search="descent" if seed % 2 else "binary",
              base=2 + seed % 4)
    assert r.status == "optimal" and r.makespan == ref.makespan
    assert validate(inst, r.schedule) == []


@pytest.mark.parametrize("seed", range(60))
def test_one_machine_bound_is_valid(seed):
    from solvers.common import lower_bound, one_machine_bound, strong_lower_bound

    inst = (random_instance if seed % 2 else uniform_instance)(3 + seed % 3, 2 + seed % 3, 3, seed=6000 + seed)
    opt = solve(inst, backend="glucose4", encoding="org").makespan
    assert lower_bound(inst) <= strong_lower_bound(inst) <= opt
    assert one_machine_bound(inst) <= opt


def test_one_machine_bound_on_mk08():
    from problem import load_fjs
    from solvers.common import strong_lower_bound
    from .conftest import DATA

    assert strong_lower_bound(load_fjs(DATA / "brandimarte" / "Mk08.fjs")) == 523  # = optimum


@pytest.mark.parametrize("encoding", ["roe", "coe"])
def test_jps_search_finds_optimum(encoding, known):
    name, inst, opt = known
    r = solve(inst, backend="cadical195", encoding=encoding, search="descent", lb="jps")
    assert r.status == "optimal" and r.makespan == opt == r.lower_bound


@pytest.mark.parametrize("seed", range(20))
def test_randomized_schedule_is_valid_and_no_worse(seed):
    from solvers.common import initial_schedule, makespan, randomized_schedule

    inst = random_instance(4, 3, 4, seed=7000 + seed)
    s = randomized_schedule(inst, 0.05, seed=seed)
    assert validate(inst, s) == []
    assert makespan(s) <= makespan(initial_schedule(inst))


@pytest.mark.parametrize("encoding", ["roe", "coe"])
def test_rand_ub_search_finds_optimum(encoding, known):
    name, inst, opt = known
    r = solve(inst, backend="cadical195", encoding=encoding, search="descent", lb="jps", ub=0.1)
    assert r.status == "optimal" and r.makespan == opt == r.lower_bound
    assert validate(inst, r.schedule) == []


def test_coe_fixed_duration_shortcut_is_equivalent():
    """COE with and without the fixed-duration shortcut give the same optimum; the shortcut is smaller."""
    from encoders.coe import encode3
    from solvers.common import upper_bound
    from solvers.sat import solve
    from .test_roe import uniform_instance

    for seed in range(8):
        inst = uniform_instance(3, 3, 3, seed=900 + seed)
        a = solve(inst, backend="glucose4", encoding="coe", search="descent")
        b = solve(inst, backend="glucose4", encoding="coe", search="descent", fixed_durations=True)
        assert a.status == b.status == "optimal" and a.makespan == b.makespan
    inst = uniform_instance(5, 4, 4, seed=1)
    H = upper_bound(inst)
    assert encode3(inst, H, fixed_durations=True).n_vars < encode3(inst, H).n_vars
