"""ROE (encoders/roe.py) must give the same optimum as ORG (encoders/org.py), with valid schedules."""

import pytest

from encoders.roe import bound2, encode2, windows
from solvers.common import lower_bound, upper_bound, validate
from solvers.sat import solve

from .conftest import random_instance

ROE = [
    dict(encoding="roe"),
    dict(encoding="roe", incremental=False),
    dict(encoding="roe", search="descent"),
    dict(encoding="roe", search="descent", incremental=False),
    dict(encoding="roe", search="descent", lb="jps", ub=0.1),
    dict(encoding="roe", search="descent", fixed_durations=True),
]


@pytest.mark.parametrize("opts", ROE, ids=lambda o: ",".join(f"{k}={v}" for k, v in o.items()))
def test_roe_finds_optimum(opts, known):
    name, inst, opt = known
    r = solve(inst, backend="glucose4", **opts)
    assert r.lower_bound == opt
    assert r.status == "optimal" and r.makespan == opt, name
    assert validate(inst, r.schedule) == []


@pytest.mark.parametrize("seed", range(40))
def test_roe_matches_org_on_random(seed):
    inst = random_instance(3 + seed % 3, 2 + seed % 3, 2 + seed % 3, seed=100 + seed)
    ref = solve(inst, backend="glucose4", encoding="org")
    r = solve(inst, backend="glucose4", encoding="roe", search="descent" if seed % 2 else "binary",
              lb="jps", time_limit=30)
    assert ref.status == r.status == "optimal"
    assert r.makespan == ref.makespan
    assert validate(inst, r.schedule) == []


def test_roe_decision_problem_matches_org():
    """F_H of ROE is satisfiable exactly for H >= C*max, for every H (not only via the search)."""
    from pysat.solvers import Solver

    for seed in range(8):
        inst = random_instance(3, 3, 3, seed=500 + seed)
        opt = solve(inst, backend="glucose4", encoding="org").makespan
        for H in range(max(0, lower_bound(inst) - 2), opt + 2):
            enc = encode2(inst, H)
            with Solver(name="glucose4", bootstrap_with=enc.clauses) as s:
                assert s.solve() == (H >= opt), (seed, H, opt)


def test_windows_are_valid_bounds():
    inst = random_instance(4, 3, 4, seed=7)
    r = solve(inst, backend="glucose4", encoding="org")
    ES, LC, _ = windows(inst, r.makespan)
    for op, (_, s, e) in r.schedule.items():
        assert ES[op] <= s and e <= LC[op]


def test_bound2_below_windows_is_none():
    inst = random_instance(3, 2, 3, seed=3)
    enc = encode2(inst, upper_bound(inst))
    assert bound2(enc, 0) is None


def test_phases_of_a_valid_schedule_satisfy_the_formula():
    """The phase hint of a feasible schedule is a (partial) model of F_H."""
    from encoders.roe import phases2
    from pysat.solvers import Solver

    for seed in range(5):
        inst = random_instance(3, 3, 3, seed=900 + seed)
        r = solve(inst, backend="glucose4", encoding="org")
        enc = encode2(inst, r.makespan)
        with Solver(name="glucose4", bootstrap_with=enc.clauses) as s:
            assert s.solve(assumptions=phases2(enc, r.schedule))


def uniform_instance(n_jobs: int, n_machines: int, n_ops: int, seed: int):
    """Like the Hurink sets: an operation has the same time on every eligible machine."""
    import random
    from problem import make_instance

    rnd = random.Random(seed)
    jobs = []
    for _ in range(n_jobs):
        ops = []
        for _ in range(n_ops):
            p = rnd.randint(1, 9)
            row = [p if rnd.random() < 0.6 else None for _ in range(n_machines)]
            if all(t is None for t in row):
                row[rnd.randrange(n_machines)] = p
            ops.append(row)
        jobs.append(ops)
    return make_instance(jobs)


def test_fixed_durations_decision_problem():
    """The fixed-duration shortcut (no eb variables for machine-independent durations) keeps F_H exact."""
    from pysat.solvers import Solver

    for seed in range(10):
        inst = uniform_instance(3, 3, 3, seed=700 + seed)
        opt = solve(inst, backend="glucose4", encoding="org").makespan
        enc = encode2(inst, opt, fixed_durations=True)
        assert len(enc.fixed) == len(enc.ops)
        for H in range(max(0, lower_bound(inst) - 1), opt + 2):
            enc = encode2(inst, H, fixed_durations=True)
            with Solver(name="glucose4", bootstrap_with=enc.clauses) as s:
                assert s.solve() == (H >= opt), (seed, H, opt)
        r = solve(inst, backend="cadical195", encoding="roe", search="descent", fixed_durations=True)
        assert r.status == "optimal" and r.makespan == opt
        assert validate(inst, r.schedule) == []
        r = solve(inst, backend="cadical195", encoding="coe", search="descent", fixed_durations=True)
        assert r.status == "optimal" and r.makespan == opt
        assert validate(inst, r.schedule) == []


def test_fixed_durations_shrink_the_formula():
    inst = uniform_instance(5, 4, 4, seed=1)
    H = upper_bound(inst)
    short, full = encode2(inst, H, fixed_durations=True), encode2(inst, H)
    assert short.n_clauses < full.n_clauses and short.n_vars < full.n_vars


def duplicated_instance(n_jobs: int, seed: int):
    """Like the Barnes sets: machines 0/1 and 2/3 are identical copies."""
    import random
    from problem import make_instance

    rnd = random.Random(seed)
    jobs = []
    for _ in range(n_jobs):
        ops = []
        for _ in range(3):
            p = rnd.randint(1, 9)
            g = rnd.randrange(3)  # 0: machines 0,1; 1: machines 2,3; 2: machine 4 only
            ops.append([p if (g == 0 and m < 2) or (g == 1 and 2 <= m < 4) or (g == 2 and m == 4) else None
                        for m in range(5)])
        jobs.append(ops)
    return make_instance(jobs)
