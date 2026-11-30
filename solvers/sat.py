"""SAT approach of the report (SAT-FJSS): an encoding of encoders/ driven by the makespan
search of Section 7.

Options:
    encoding         "org" (Section 5, S1-S7), "roe" (rules R1-R3), "coe" (compact order
                     encoding, Section 6), "dang" (model of Dang et al. (2026) with one factory)
    search           "binary": T = (lo + hi) // 2;
                     "descent": T = best - 1 after every improvement, until the first UNSAT
                     answer, which proves the optimum.  With the descent, every
                     improvement is added as permanent unit clauses and the solver's phases are
                     set to the best schedule (solution-guided phases).
    incremental      True: encode F_UB once and pass each bound as assumptions;
                     False (non-incremental SAT): a new formula F_T and solver for every bound
    amo              at-most-one encoding of S1: "seqcounter", "binary", "commander", "product"
    backend          PySAT solver name ("cadical195", "glucose4", ...)
    fixed_durations  roe, coe: C = S + p for machine-independent durations (shortcut used in the
                     reported runs; equivalent, only the formula size changes)
    lb               "basic": LB of Section 4.1; "jps": LB+ (one-machine Jackson bound)
    ub               seconds of randomized list scheduling for the initial schedule (0: none)
    base             coe: base B of the two digits (0: floor(sqrt(W_max)) + 1)

The time limit covers the whole run (bounds and formula generation included): each solver
call gets the time left.  CaDiCaL cannot be interrupted, so it runs in conflict-budget slices
(solvers/backend.py).
"""

import time

from encoders.coe import bound3, decode3, encode3, phases3
from encoders.dang import bound_dang, decode_dang, encode_dang, phases_dang
from encoders.org import bound, decode, encode, eb as eb_org, phases as phases_org
from encoders.roe import bound2, decode2, encode2, phases2
from problem import Instance

from .backend import new_solver
from .common import (FEASIBLE, OPTIMAL, Result, initial_schedule, lower_bound, makespan, randomized_schedule,
                     strong_lower_bound)

ENCODINGS = ("org", "roe", "coe", "dang")


def solve(inst: Instance, time_limit: float | None = None, backend: str = "cadical195",
          amo: str = "seqcounter", search: str = "binary", incremental: bool = True,
          encoding: str = "org", fixed_durations: bool = False, base: float = 0,
          lb: str = "basic", ub: float = 0.0) -> Result:
    if search not in ("binary", "descent"):
        raise ValueError(f"unknown search {search!r}")
    if encoding not in ENCODINGS:
        raise ValueError(f"unknown encoding {encoding!r}")
    if lb not in ("basic", "jps"):
        raise ValueError(f"unknown lower bound {lb!r}")
    if encoding == "org":
        _encode, _bound, _decode, _phases = (lambda H: encode(inst, H, amo)), bound, decode, phases_org
    elif encoding == "roe":
        _encode, _bound, _decode, _phases = (lambda H: encode2(inst, H, amo, fixed_durations)), bound2, decode2, phases2
    elif encoding == "coe":
        _encode, _bound, _decode, _phases = (lambda H: encode3(inst, H, amo, base, fixed_durations)), bound3, decode3, phases3
    else:
        _encode, _bound, _decode, _phases = (lambda H: encode_dang(inst, H)), bound_dang, decode_dang, phases_dang
    reduced = encoding != "org"                 # the encodings with time windows
    guided = search == "descent"                # unit clauses and solution-guided phases
    # 'C_max > T' clauses (initial LB, every UNSAT bound): always for roe, and for org with LB+
    # (so that ORG-BIN, binary search with the basic LB, is exactly the configuration of the report)
    lb_clauses = reduced or lb == "jps"

    start = time.perf_counter()
    deadline = None if time_limit is None else start + time_limit
    lo = strong_lower_bound(inst) if lb == "jps" else lower_bound(inst)
    if ub > 0:  # randomized list scheduling for ub seconds (part of the time limit)
        best = randomized_schedule(inst, ub if time_limit is None else min(ub, time_limit / 2), lower=lo)
    else:
        best = initial_schedule(inst)
    hi = makespan(best)
    lo = min(lo, hi)
    build_time = time.perf_counter() - start  # bounds are counted with the encoding time
    solve_time = 0.0
    n_vars = n_clauses = calls = 0
    with new_solver(backend) as s:
        interruptible = s.interruptible
    shared: list | None = None  # [encoding, solver] in incremental mode

    def lb_clause(enc, T: int) -> list[int] | None:
        """'C_max > T' as one clause (some job ends after T); None when implied or not expressible."""
        if encoding == "org":
            end = lambda op, t: eb_org(enc, op, t)
        elif hasattr(enc, "eb"):
            end = enc.eb
        else:  # coe, dang: no single completion literal per job
            return None
        lits = []
        for i, job in enumerate(inst.jobs):
            lit = end((i, len(job.times) - 1), T)
            if lit is False:
                return None
            if lit is not True:
                lits.append(-lit)
        return lits

    def bound_in(enc, s, T: int):
        """Assumptions for 'C_max <= T'; coe and dang queue the clauses of a new indicator first."""
        lits = _bound(enc, T)
        pending = getattr(enc, "pending", None)
        if pending:
            s.add_clauses(pending)
            pending.clear()
        return lits

    def remaining() -> float | None:
        return None if deadline is None else deadline - time.perf_counter()

    if incremental:
        t0 = time.perf_counter()
        enc = _encode(hi)
        s = new_solver(backend)
        s.add_clauses(enc.clauses)
        if lb_clauses and lo > 0:
            c = lb_clause(enc, lo - 1)
            if c is not None:
                s.add_clause(c)
        if guided:
            s.set_phases(_phases(enc, best))
        build_time += time.perf_counter() - t0
        n_vars, n_clauses = enc.n_vars, enc.n_clauses
        shared = [enc, s]

    def check(T: int):
        """Solve F_T: the decoded schedule, False when UNSAT, None when the time ran out."""
        nonlocal build_time, solve_time, n_vars, n_clauses, calls
        calls += 1
        if shared:
            enc, s = shared
            assumptions = bound_in(enc, s, T)
            if assumptions is None:  # T is below what the time windows allow
                return False
            t0 = time.perf_counter()
            sat = s.solve(assumptions, time_limit=remaining())
            solve_time += time.perf_counter() - t0
            return _decode(enc, s.model())[0] if sat else sat
        t0 = time.perf_counter()
        enc = _encode(T)
        if getattr(enc, "infeasible", False):
            build_time += time.perf_counter() - t0
            return False
        with new_solver(backend) as s:
            s.add_clauses(enc.clauses)
            if guided:
                s.set_phases(_phases(enc, best))
            build_time += time.perf_counter() - t0
            n_vars, n_clauses = max(n_vars, enc.n_vars), max(n_clauses, enc.n_clauses)
            t0 = time.perf_counter()
            sat = s.solve([], time_limit=remaining())
            solve_time += time.perf_counter() - t0
            return _decode(enc, s.model())[0] if sat else sat

    def improved(schedule) -> None:
        nonlocal best, hi, lo
        best, hi = schedule, makespan(schedule)
        if not shared or not guided or lo >= hi:
            return
        enc, s = shared
        s.set_phases(_phases(enc, best))
        units = bound_in(enc, s, hi - 1)   # "C_max <= hi - 1" as permanent unit clauses
        if units is None:
            lo = hi
        else:
            s.add_clauses([u] for u in units)

    def proved_above(T: int) -> None:
        """UNSAT at T: raise lo and, in incremental mode, keep 'C_max > T' as a clause."""
        nonlocal lo
        lo = max(lo, T + 1)
        if shared and lb_clauses:
            c = lb_clause(shared[0], T)
            if c is not None:
                shared[1].add_clause(c)

    try:
        while lo < hi and (deadline is None or time.perf_counter() < deadline):
            T = hi - 1 if search == "descent" else (lo + hi) // 2
            found = check(T)
            if found is None:
                break
            if found is False:
                proved_above(T)
            else:
                improved(found)
    finally:
        if shared:
            shared[1].close()

    return Result(
        solver=f"sat[{backend},{amo},{search},{'incremental' if incremental else 'non-incremental'},{encoding}"
               + (",fixdur" if fixed_durations and encoding in ("roe", "coe") else "")
               + (",lb=jps" if lb == "jps" else "") + (f",ub=rand{ub}" if ub else "") + "]",
        status=OPTIMAL if lo >= hi else FEASIBLE,
        makespan=makespan(best),
        lower_bound=min(lo, hi),
        schedule=best,
        build_time=build_time,
        solve_time=solve_time,
        n_vars=n_vars,
        n_constraints=n_clauses,
        extra={"sat_calls": calls, "interruptible": interruptible},
    )
