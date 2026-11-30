"""FJSS -> CNF following the SAT model of Dang Anh, Nguyen Kim Trung and To (2026),
"Solving Distributed Flexible Job Shop Scheduling Problem Using SAT", arXiv:2610.14749,
with a single factory.  With one factory every job is in factory 1, the factory variables
f_jq and sf_jl are constant true and the symmetry breaking (13) is empty, so the model is a
model of the classical FJSSP.  It is used as a SAT baseline for the encodings of this repo.

Equation numbers refer to the paper.  For an operation i with window [ES_i, LS_i]
(ES from the minimum processing times of its predecessors, LS = H - tail - p_i^min):

  (6)  machine selection: the eligible machines are sorted by processing time
       k_1, .., k_n; xm_{i,r} = "position r or later" is order encoded (xm_{i,1} true) and
       m_{i,k_r} <-> xm_{i,r} and not xm_{i,r+1}
  (7)  start time: x_{i,t} = "starts at or after t" for t in (ES, LS] (x_{i,ES} true) and
       s_{i,t} = "starts at t" <-> x_{i,t} and not x_{i,t+1}
  (8)  direct precedence with p_i^min:          s_{i,t} -> x_{h,t+p_min}
  (9)  tightened for slower positions r:        s_{i,t} and xm_{i,r} -> x_{h,t+p_r}
  (10) transitive precedence with the summed minimum times w_{i,h} (non-direct pairs)
  (11) sm_{i,h,k} <-> m_{i,k} and m_{h,k} (same machine; with one factory sfm = sm)
  (12) capacity, for every pair of operations of different jobs, every shared machine k
       and every t in [ES_i, LS_i]:  sm_{i,h,k} and s_{i,t} -> (S_h <= t - p_hk or S_h >= t + p_ik)
  (15) makespan bound U: for every last operation i and machine k, m_{i,k} -> S_i <= U - p_ik.

The details follow the authors' code (repository DFJSSP_with_DAG, main.py, run with
--sb --full_transitive as in their 3- and 4-factory experiments) where it differs from the text:
  - (9) is generated twice, with the position literal xm_{i,r} (as in the paper) and with the
    machine literal m_{i,k_r} for every slower machine; both loops stop at the first machine
    that cannot finish before LS_h, and no machine clause is made for a t that p_min already forbids;
  - sm_{i,h,k} and (12) only for pairs whose windows can overlap on k
    (not ES_i >= LS_h + p_hk and not ES_h >= LS_i + p_ik);
  - --sb adds "some first operation starts at 0" (the factory part of --sb is empty for F = 1).
With one factory the factory variables f, sf and sfm of the code are fixed by unit propagation
and are left out.  The code keeps x_{i,ES} and xm_{i,1} as variables with unit clauses; here
they are constants, which only removes those units.
As in the paper, a literal whose value is fixed by the windows is dropped and a clause
that the windows satisfy is not generated.  The bound U = H is part of the formula; a
smaller bound T is passed as an indicator literal whose clauses are queued in
`enc.pending` (the solver driver adds them before the call), like coe.py.  The paper adds
the clauses of each new bound permanently; with the descent that only lowers the bound this
is equivalent, and the indicator also allows bounds below the best makespan that the search tests and refutes.
"""

from dataclasses import dataclass, field
from itertools import combinations

from encoders.roe import windows
from problem import Instance, eligible, operations

Clause = list[int]


@dataclass
class EncodingD:
    inst: Instance
    H: int
    clauses: list[Clause]
    n_vars: int
    ops: list
    ES: dict
    LS: dict
    order: dict                 # op -> [(k, p)] sorted by p (positions r = 0 .. n-1)
    m: dict                     # (op, k) -> m var
    xm: dict                    # op -> [None, xm_1, .., xm_{n-1}] (position 0 is constant true)
    x0: dict                    # x(op, t) = x0 + t - ES - 1 for ES < t <= LS
    s0: dict                    # s(op, t) = s0 + t - ES      for ES <= t <= LS
    sm: dict = field(default_factory=dict)       # (a, b, k) -> var
    ind: dict = field(default_factory=dict)      # T -> indicator literal of "C_max <= T"
    pending: list = field(default_factory=list)  # clauses of new indicators, not yet in a solver
    infeasible: bool = False

    @property
    def n_clauses(self) -> int:
        return len(self.clauses)

    # x is also the name used by decode3/phases callers for machine variables; keep m here
    @property
    def x(self):
        return self.m

    def xs(self, op, t: int):
        """Literal of 'S_op >= t' (True / False outside the window)."""
        if t <= self.ES[op]:
            return True
        if t > self.LS[op]:
            return False
        return self.x0[op] + t - self.ES[op] - 1

    def st(self, op, t: int) -> int:
        return self.s0[op] + t - self.ES[op]

    def new_var(self) -> int:
        self.n_vars += 1
        return self.n_vars


def _define_and_not(out: list[Clause], v: int, a, b) -> None:
    """v <-> a and not b, where a is True or a variable and b is False or a variable."""
    if a is not True:
        out.append([-v, a])
    if b is not False:
        out.append([-v, -b])
    out.append(([] if a is True else [-a]) + ([] if b is False else [b]) + [v])


def _bound_rows(enc: EncodingD, U: int) -> list[Clause] | None:
    """Clauses (15) for 'C_max <= U'; None when some job cannot end by U on any machine."""
    rows: list[Clause] = []
    for i, job in enumerate(enc.inst.jobs):
        op = (i, len(job.times) - 1)
        es, ls = enc.ES[op], enc.LS[op]
        possible = False
        for k, p in enc.order[op]:
            tau = U - p
            if tau < es:
                rows.append([-enc.m[op, k]])
            else:
                possible = True
                if tau < ls:
                    rows.append([-enc.m[op, k], -enc.xs(op, tau + 1)])
        if not possible:
            return None
    return rows


def encode_dang(inst: Instance, H: int, sb: bool = True) -> EncodingD:
    ops = operations(inst)
    ES, LC, pmin = windows(inst, H)
    LS = {op: LC[op] - pmin[op] for op in ops}
    clauses: list[Clause] = []
    add = clauses.append
    order = {op: sorted(eligible(inst.jobs[op[0]], op[1]), key=lambda kp: (kp[1], kp[0])) for op in ops}
    enc = EncodingD(inst, H, clauses, 0, ops, ES, LS, order, {}, {}, {}, {})
    for op in ops:
        if ES[op] > LS[op]:  # the job alone does not fit into H
            enc.infeasible = True
            add([])
            return enc

    # variables
    top = 0
    for op in ops:
        n = len(order[op])
        for k, _ in order[op]:
            top += 1
            enc.m[op, k] = top
        enc.xm[op] = [None] + list(range(top + 1, top + n))
        top += n - 1
        W = LS[op] - ES[op]
        enc.x0[op] = top + 1
        top += W                       # x(op, t), t = ES+1 .. LS
        enc.s0[op] = top + 1
        top += W + 1                   # s(op, t), t = ES .. LS
    enc.n_vars = top

    for op in ops:
        # (6) machine selection by position
        n, xm = len(order[op]), enc.xm[op]
        clauses.extend([-xm[r + 1], xm[r]] for r in range(1, n - 1))
        for r, (k, _) in enumerate(order[op]):
            a = True if r == 0 else xm[r]
            b = False if r == n - 1 else xm[r + 1]
            _define_and_not(clauses, enc.m[op, k], a, b)
        # (7) start time
        es, ls = ES[op], LS[op]
        clauses.extend([-enc.xs(op, t + 1), enc.xs(op, t)] for t in range(es + 1, ls))
        for t in range(es, ls + 1):
            _define_and_not(clauses, enc.st(op, t), enc.xs(op, t), enc.xs(op, t + 1))

    # (8)-(10) precedence
    for i, job in enumerate(inst.jobs):
        nops = len(job.times)
        for j in range(nops - 1):
            a = (i, j)
            _direct(enc, a, (i, j + 1), clauses)                         # (8) and (9)
            w = pmin[a]
            for h_idx in range(j + 2, nops):                             # (10), full transitive
                w += pmin[(i, h_idx - 1)]
                _prec(enc, a, (i, h_idx), w, clauses)

    # (11)-(12) capacity
    ms = {op: dict(order[op]) for op in ops}
    for a, b in combinations(ops, 2):
        if a[0] == b[0]:
            continue
        shared = ms[a].keys() & ms[b].keys()
        for k in sorted(shared):
            if ES[a] >= LS[b] + ms[b][k] or ES[b] >= LS[a] + ms[a][k]:
                continue                     # the windows cannot overlap on k
            sm = enc.new_var()
            enc.sm[a, b, k] = sm
            ma, mb = enc.m[a, k], enc.m[b, k]
            clauses.extend([[-sm, ma], [-sm, mb], [-ma, -mb, sm]])
            pa, pb = ms[a][k], ms[b][k]
            es_h, ls_h = ES[b], LS[b]
            for t in range(ES[a], LS[a] + 1):
                A, B = t - pb, t + pa
                if A >= ls_h or B <= es_h:
                    continue
                lits = [-sm, -enc.st(a, t)]
                if A >= es_h:
                    lits.append(-enc.xs(b, A + 1))
                if B <= ls_h:
                    lits.append(enc.xs(b, B))
                add(lits)

    # --sb of the authors' code: some first operation starts at time 0 (a schedule can be
    # shifted left until one does).  First operations have ES = 0.
    if sb:
        add([enc.st((i, 0), 0) for i in range(len(inst.jobs))])

    # (15) the bound U = H itself
    rows = _bound_rows(enc, H)
    if rows is None:
        enc.infeasible = True
        add([])
        return enc
    clauses.extend(rows)
    return enc


def _prec(enc: EncodingD, a, h, d: int, out: list[Clause]) -> None:
    """(10): s_{a,t} -> S_h >= t + d for every t in a's window."""
    es_h, ls_h = enc.ES[h], enc.LS[h]
    for t in range(enc.ES[a], enc.LS[a] + 1):
        v = t + d
        if v > ls_h:
            out.append([-enc.st(a, t)])
        elif v > es_h:
            out.append([-enc.st(a, t), enc.xs(h, v)])


def _direct(enc: EncodingD, a, h, out: list[Clause]) -> None:
    """(8) and (9) for the direct precedence a -> h, as in the authors' code."""
    es_h, ls_h = enc.ES[h], enc.LS[h]
    order, xm = enc.order[a], enc.xm[a]
    pmin = order[0][1]
    for t in range(enc.ES[a], enc.LS[a] + 1):
        s = enc.st(a, t)
        v = t + pmin
        if v > ls_h:                        # (8): a cannot start at t at all
            out.append([-s])
            continue
        if v > es_h:
            out.append([-s, enc.xs(h, v)])
        for r in range(1, len(order)):      # (9) with the machine literal
            k, p = order[r]
            if p > pmin:
                v = t + p
                if v > ls_h:
                    out.append([-s, -enc.m[a, k]])
                    break
                if v > es_h:
                    out.append([-s, -enc.m[a, k], enc.xs(h, v)])
        prev = pmin
        for r in range(1, len(order)):      # (9) with the position literal
            p = order[r][1]
            if p > prev:
                v = t + p
                if v > ls_h:
                    out.append([-s, -xm[r]])
                    break
                if v > es_h:
                    out.append([-s, -xm[r], enc.xs(h, v)])
                prev = p


def bound_dang(enc: EncodingD, T: int) -> list[int] | None:
    """Assumption literal for 'C_max <= T' (clauses queued in enc.pending), [] at T >= H,
    None when no schedule can end by T."""
    if T >= enc.H:
        return []
    if T in enc.ind:
        return [enc.ind[T]]
    rows = _bound_rows(enc, T)
    if rows is None:
        return None
    ind = enc.ind[T] = enc.new_var()
    enc.pending.extend([-ind] + c for c in rows)
    return [ind]


def decode_dang(enc: EncodingD, model: list[int]) -> tuple[dict, int]:
    true = {l for l in model if l > 0}
    schedule = {}
    for op in enc.ops:
        k, p = next((k, p) for k, p in enc.order[op] if enc.m[op, k] in true)
        es, ls = enc.ES[op], enc.LS[op]
        start = es + sum(1 for v in range(enc.x0[op], enc.x0[op] + ls - es) if v in true)
        schedule[op] = (k, start, start + p)
    return schedule, max(end for _, _, end in schedule.values())


def phases_dang(enc: EncodingD, schedule: dict) -> list[int]:
    """Literals of m, xm, x, s and sm that describe `schedule` (a phase hint)."""
    lits = []
    for op in enc.ops:
        k, start, _ = schedule[op]
        pos = next(r for r, (kk, _) in enumerate(enc.order[op]) if kk == k)
        for r, (kk, _) in enumerate(enc.order[op]):
            lits.append(enc.m[op, kk] if kk == k else -enc.m[op, kk])
            if r > 0:
                lits.append(enc.xm[op][r] if pos >= r else -enc.xm[op][r])
        es, ls = enc.ES[op], enc.LS[op]
        for t in range(es + 1, ls + 1):
            v = enc.xs(op, t)
            lits.append(v if start >= t else -v)
        for t in range(es, ls + 1):
            v = enc.st(op, t)
            lits.append(v if start == t else -v)
    for (a, b, k), v in enc.sm.items():
        lits.append(v if schedule[a][0] == k and schedule[b][0] == k else -v)
    return lits


class _Count:
    """A clause sink that only counts."""
    def __init__(self):
        self.n = 0

    def append(self, _clause) -> None:
        self.n += 1


def estimate_dang(inst: Instance, H: int, sb: bool = True) -> tuple[int, int]:
    """(variables, clauses) of encode_dang(inst, H, sb) without storing the clauses: the
    precedence loops run with a counting sink, the capacity clauses use a closed form."""
    ops = operations(inst)
    ES, LC, pmin = windows(inst, H)
    LS = {op: LC[op] - pmin[op] for op in ops}
    if any(ES[op] > LS[op] for op in ops):
        return 0, 1
    order = {op: sorted(eligible(inst.jobs[op[0]], op[1]), key=lambda kp: (kp[1], kp[0])) for op in ops}
    # same variable layout as encode_dang, without the clause list
    enc = EncodingD(inst, H, [], 0, ops, ES, LS, order, {}, {}, {}, {})
    top = 0
    nc = 0
    for op in ops:
        n, W = len(order[op]), LS[op] - ES[op]
        for k, _ in order[op]:
            top += 1
            enc.m[op, k] = top
        enc.xm[op] = [None] + list(range(top + 1, top + n))
        top += n - 1
        enc.x0[op] = top + 1
        top += W
        enc.s0[op] = top + 1
        top += W + 1
        nc += max(0, n - 2) + (1 if n == 1 else 3 * n - 2)   # (6)
        nc += max(0, W - 1) + (1 if W == 0 else 3 * W + 1)   # (7)
    sink = _Count()
    for i, job in enumerate(inst.jobs):
        nops = len(job.times)
        for j in range(nops - 1):
            a = (i, j)
            _direct(enc, a, (i, j + 1), sink)
            w = pmin[a]
            for h_idx in range(j + 2, nops):
                w += pmin[(i, h_idx - 1)]
                h = (i, h_idx)
                lo = max(ES[a], ES[h] - w + 1)               # (10): t + w > ES_h
                sink.n += max(0, LS[a] - lo + 1)
    nc += sink.n
    ms = {op: dict(order[op]) for op in ops}
    for a, b in combinations(ops, 2):
        if a[0] == b[0]:
            continue
        for k in ms[a].keys() & ms[b].keys():
            pa, pb = ms[a][k], ms[b][k]
            if ES[a] >= LS[b] + pb or ES[b] >= LS[a] + pa:
                continue
            top += 1
            nc += 3
            lo = max(ES[a], ES[b] - pa + 1)      # B > ES_b
            hi = min(LS[a], LS[b] + pb - 1)      # A < LS_b
            nc += max(0, hi - lo + 1)
    if sb:
        nc += 1
    for i, job in enumerate(inst.jobs):          # (15) at U = H
        op = (i, len(job.times) - 1)
        nc += sum(1 for _, p in order[op] if H - p < LS[op])
    return top, nc
