"""Shared pieces for every solver: result record, bounds (8.1) and validator (8.3).

A schedule maps each operation (job, op) to (machine, start, end), machines 0-based,
the same shape `encoder.decode` returns.
"""

import math
from functools import lru_cache
from dataclasses import dataclass, field

from problem import Instance, eligible, operations

Op = tuple[int, int]
Schedule = dict[Op, tuple[int, int, int]]

OPTIMAL, FEASIBLE, INFEASIBLE, TIMEOUT, UNKNOWN = "optimal", "feasible", "infeasible", "timeout", "unknown"


@dataclass
class Result:
    """What section 9 asks to record for every run."""

    solver: str
    status: str  # OPTIMAL | FEASIBLE (limit hit with a solution) | INFEASIBLE | TIMEOUT (no solution) | UNKNOWN
    makespan: int | None
    lower_bound: int | None
    schedule: Schedule | None
    build_time: float  # model / CNF generation, seconds
    solve_time: float  # time inside the solver, seconds
    n_vars: int
    n_constraints: int  # clauses for SAT
    extra: dict = field(default_factory=dict)

    @property
    def total_time(self) -> float:
        return self.build_time + self.solve_time


def min_times(inst: Instance) -> list[list[int]]:
    """min_k p_ijk for every operation."""
    return [[min(t for t in row if t is not None) for row in job.times] for job in inst.jobs]


def lower_bound(inst: Instance) -> int:
    """LB of Section 4.1: max of the longest job and the machine-load bound."""
    mins = min_times(inst)
    lb_job = max((sum(job) for job in mins), default=0)
    lb_load = math.ceil(sum(map(sum, mins)) / inst.n_machines)
    return max(lb_job, lb_load)


def _jackson_preemptive(tasks: list[tuple[int, int, int]]) -> int:
    """Optimal makespan of one machine with release dates r, times p and tails q when preemption
    is allowed (Jackson's preemptive schedule: always run the released task with the largest tail)."""
    import heapq

    tasks = sorted(tasks)
    n, i, t, best, heap = len(tasks), 0, 0, 0, []
    while i < n or heap:
        if not heap and t < tasks[i][0]:
            t = tasks[i][0]
        while i < n and tasks[i][0] <= t:
            r, p, q = tasks[i]
            heapq.heappush(heap, (-q, i, p))
            i += 1
        negq, idx, p = heapq.heappop(heap)
        run = min(p, (tasks[i][0] if i < n else t + p) - t)
        t, p = t + run, p - run
        if p > 0:
            heapq.heappush(heap, (negq, idx, p))
        else:
            best = max(best, t - negq)
    return best


def one_machine_bound(inst: Instance) -> int:
    """Lower bound from each machine alone: the operations that can only run on machine k must
    be processed there one at a time, each after its job head (sum of the shortest times of its
    job predecessors) and followed by its job tail. The preemptive one-machine relaxation is
    solved exactly by Jackson's rule. The result is a valid lower bound on the makespan."""
    mins = min_times(inst)
    best = 0
    for k in range(inst.n_machines):
        tasks = []
        for i, job in enumerate(inst.jobs):
            head, tail = 0, sum(mins[i])
            for j, row in enumerate(job.times):
                tail -= mins[i][j]
                if [m for m, t in enumerate(row) if t is not None] == [k]:
                    tasks.append((head, row[k], tail))
                head += mins[i][j]
        if tasks:
            best = max(best, _jackson_preemptive(tasks))
    return best


def strong_lower_bound(inst: Instance) -> int:
    """LB+ of Section 4.2: max of LB and the one-machine (Jackson) bound."""
    return max(lower_bound(inst), one_machine_bound(inst))


def sequential_upper_bound(inst: Instance) -> int:
    """(22): every operation on its fastest machine, run one after another."""
    return sum(map(sum, min_times(inst)))


def sequential_schedule(inst: Instance) -> Schedule:
    """The schedule behind (22): fastest machine per operation, all jobs in sequence."""
    schedule, t = {}, 0
    for op in operations(inst):
        k, p = min(eligible(inst.jobs[op[0]], op[1]), key=lambda kp: kp[1])
        schedule[op] = (k, t, t + p)
        t += p
    return schedule


def dispatch_schedule(inst: Instance, rule: str) -> Schedule:
    """Greedy list scheduling with one dispatching rule.

    At each step the candidates are the next unscheduled operation of every job; an
    operation on machine k starts at max(its job's previous end, k's last end).
        "ect"   pick the (operation, machine) pair that finishes earliest
        "mwkr"  pick the job with the most work remaining (sum of min p over its
                unscheduled operations), then put its next operation on the machine
                where it finishes earliest
    Ties go to the lowest job index, then the lowest machine index, so the result is
    deterministic.
    """
    if rule not in ("ect", "mwkr"):
        raise ValueError(f"unknown rule {rule!r}")
    mins = min_times(inst)
    n = len(inst.jobs)
    next_op, job_end, mach_end = [0] * n, [0] * n, [0] * inst.n_machines
    remaining = [sum(m) for m in mins]
    schedule: Schedule = {}
    while True:
        jobs = [i for i in range(n) if next_op[i] < len(inst.jobs[i].times)]
        if not jobs:
            return schedule
        if rule == "mwkr":
            jobs = [max(jobs, key=lambda i: (remaining[i], -i))]
        end, i, k, s = min((max(job_end[i], mach_end[k]) + p, i, k, max(job_end[i], mach_end[k]))
                           for i in jobs for k, p in eligible(inst.jobs[i], next_op[i]))
        j = next_op[i]
        schedule[(i, j)] = (k, s, end)
        job_end[i] = mach_end[k] = end
        remaining[i] -= mins[i][j]
        next_op[i] += 1


def randomized_schedule(inst: Instance, budget: float, seed: int = 0, lower: int = 0) -> Schedule:
    """Best of `initial_schedule` and repeated randomized list scheduling for `budget` seconds.

    Each run uses one of four priority rules in turn (earliest completion, most work remaining,
    most operations remaining, shortest processing time) and picks among the candidate
    (operation, machine) pairs with a bias towards the best ones. A light, deterministic (fixed
    seed) heuristic that only provides a better upper bound."""
    import random
    import time

    rnd = random.Random(seed)
    mins = min_times(inst)
    n = len(inst.jobs)
    best = dict(_initial_schedule(inst))
    best_ms = makespan(best)
    t0, it = time.perf_counter(), 0
    while time.perf_counter() - t0 < budget and best_ms > lower:  # stop once the lower bound is reached
        rule = it % 4
        it += 1
        nxt, jend, mend = [0] * n, [0] * n, [0] * inst.n_machines
        rem = [sum(m) for m in mins]
        left = [len(j.times) for j in inst.jobs]
        sched: Schedule = {}
        cmax = 0
        while True:
            cands = []
            for i in range(n):
                if nxt[i] >= len(inst.jobs[i].times):
                    continue
                for k, p in eligible(inst.jobs[i], nxt[i]):
                    s = max(jend[i], mend[k])
                    e = s + p
                    key = (e,) if rule == 0 else (-rem[i], e) if rule == 1 else (-left[i], e) if rule == 2 else (p, e)
                    cands.append((key, rnd.random(), i, k, s, e))
            if not cands:
                break
            cands.sort()
            _, _, i, k, s, e = cands[min(int(rnd.random() ** 2 * 0.3 * len(cands)), len(cands) - 1)]
            sched[(i, nxt[i])] = (k, s, e)
            jend[i] = mend[k] = e
            rem[i] -= mins[i][nxt[i]]
            left[i] -= 1
            nxt[i] += 1
            cmax = max(cmax, e)
            if cmax >= best_ms:  # cannot improve: stop this run early
                break
        if cmax < best_ms and len(sched) == sum(len(j.times) for j in inst.jobs):
            best, best_ms = sched, cmax
    return best


def initial_schedule(inst: Instance) -> Schedule:
    """The best of the ECT and MWKR schedules and the sequential schedule (22) (a fresh copy)."""
    return dict(_initial_schedule(inst))


@lru_cache(maxsize=64)
def _initial_schedule(inst: Instance) -> Schedule:
    candidates = [dispatch_schedule(inst, "ect"), dispatch_schedule(inst, "mwkr"), sequential_schedule(inst)]
    return min(candidates, key=makespan)


def upper_bound(inst: Instance) -> int:
    """UB used by every solver: makespan of `initial_schedule`, never above (22)."""
    return makespan(_initial_schedule(inst))


def makespan(schedule: Schedule) -> int:
    return max((end for _, _, end in schedule.values()), default=0)


def validate(inst: Instance, schedule: Schedule, H: int | None = None) -> list[str]:
    """Section 8.3 checks. Returns the list of violations (empty when the schedule is valid)."""
    errors = []
    ops = operations(inst)
    if set(schedule) != set(ops):
        missing, extra = set(ops) - set(schedule), set(schedule) - set(ops)
        errors.append(f"operations missing {sorted(missing)} / unknown {sorted(extra)}")
        return errors

    # 1, 2: eligible machine, non-negative start, duration matches the chosen machine
    for op in ops:
        k, s, c = schedule[op]
        times = dict(eligible(inst.jobs[op[0]], op[1]))
        if k not in times:
            errors.append(f"O{op} on machine {k}, not in its eligible set {sorted(times)}")
            continue
        if s < 0:
            errors.append(f"O{op} starts at {s} < 0")
        if c - s != times[k]:
            errors.append(f"O{op} on machine {k}: C-S = {c - s} != p = {times[k]}")

    # 3: job precedence
    for i, job in enumerate(inst.jobs):
        for j in range(len(job.times) - 1):
            if schedule[(i, j)][2] > schedule[(i, j + 1)][1]:
                errors.append(f"O{(i, j)} ends at {schedule[(i, j)][2]} after O{(i, j + 1)} starts at {schedule[(i, j + 1)][1]}")

    # 4: no overlap on a machine
    by_machine: dict[int, list[tuple[int, int, Op]]] = {}
    for op, (k, s, c) in schedule.items():
        by_machine.setdefault(k, []).append((s, c, op))
    for k, items in by_machine.items():
        items.sort()
        for (s1, c1, a), (s2, _, b) in zip(items, items[1:]):
            if s2 < c1:
                errors.append(f"machine {k}: O{b} starts at {s2} before O{a} ends at {c1}")

    # 5: makespan within the bound
    if H is not None and makespan(schedule) > H:
        errors.append(f"makespan {makespan(schedule)} > H = {H}")
    return errors


def same_job_pairs_skipped(a: Op, b: Op) -> bool:
    """Operations of one job never overlap: precedence (4) already orders them.

    The MIP and CP models skip such pairs in C5; the SAT encoder keeps them as written.
    """
    return a[0] == b[0]
