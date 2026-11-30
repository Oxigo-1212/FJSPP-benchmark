"""ROE: the reduced order encoding (Section 5.5 of the report).

Same order-encoded literals as org.py (sa = "starts at or after t", eb = "ends at or before
t") and the same constraint groups S1-S7, with three reductions:

  R1  Time windows (rules 3-4 of Koshimura et al.).  From job precedence alone, O_ij cannot
      start before its head ES_ij and must end by LC_ij = H - tail_ij.  Every sa / eb literal
      outside the window is a constant, and a machine k with ES + p_ijk > LC is removed.
  R2  No ordering variables for two operations of the same job (S5 already orders them) or
      for two operations whose windows cannot overlap.
  R3  One ordering variable Y_ab per ordered pair instead of one per pair and machine: S7
      does not depend on the machine, so its clauses are generated once per pair.

Optional shortcut (fixed_durations=True, used in the reported runs, see the report's
implementation note): when every usable machine of O_ij has the same processing time p,
C_ij = S_ij + p on any machine, so eb(t) is the literal not sa(t - p + 1) and no eb variable,
S3 clause or S4 clause is created.  This is equivalent and only changes the formula size.

Variables are numbered arithmetically (one block per operation for sa and eb), which
makes generation much faster than looking up tuples in an IDPool.
"""

from dataclasses import dataclass
from itertools import combinations

from pysat.formula import IDPool

from encoders.org import AMO as AMO_V1
from problem import Instance, eligible, operations

Clause = list[int]


@dataclass
class Encoding2:
    inst: Instance
    H: int
    clauses: list[Clause]
    n_vars: int
    ops: list
    x: dict            # (op, k) -> var
    ES: dict           # earliest start
    LC: dict           # latest completion
    sa0: dict          # var of sa(op, ES + 1); sa(op, t) = sa0 + t - ES - 1 for ES < t <= LS
    eb0: dict          # first eb variable of op (unused when the duration is fixed, shortcut)
    pmin: dict
    infeasible: bool = False  # some window is empty: no schedule with C_max <= H
    y: dict | None = None     # (a, b) -> Y_ab
    ms: dict | None = None    # op -> set of usable machines
    positive: bool = True     # all processing times > 0
    ebs: dict | None = None   # eb(op, t) = ebs * (ebb + t) for EC <= t < LC: +1 (own variable)
    ebb: dict | None = None   # or -1 (shortcut: the negated sa variable of t - p + 1)
    fixed: set | None = None  # operations with a machine-independent duration (shortcut)

    @property
    def n_clauses(self) -> int:
        return len(self.clauses)

    def sa(self, op, t: int):
        ES, LS = self.ES[op], self.LC[op] - self.pmin[op]
        if t <= ES:
            return True
        if t > LS:
            return False
        return self.sa0[op] + t - ES - 1

    def eb(self, op, t: int):
        EC, LC = self.ES[op] + self.pmin[op], self.LC[op]
        if t < EC:
            return False
        if t >= LC:
            return True
        return self.ebs[op] * (self.ebb[op] + t)


def windows(inst: Instance, H: int):
    """Earliest start (head) and latest completion (H - tail) of every operation."""
    ES, LC, pmin = {}, {}, {}
    for i, job in enumerate(inst.jobs):
        mins = [min(t for t in row if t is not None) for row in job.times]
        head = 0
        for j, p in enumerate(mins):
            ES[(i, j)], pmin[(i, j)] = head, p
            head += p
        tail = 0
        for j in reversed(range(len(mins))):
            LC[(i, j)] = H - tail
            tail += mins[j]
    return ES, LC, pmin


def encode2(inst: Instance, H: int, amo: str = "seqcounter", fixed_durations: bool = False) -> Encoding2:
    ops = operations(inst)
    ES, LC, pmin = windows(inst, H)
    clauses: list[Clause] = []
    add = clauses.append
    top = 0
    x, sa0, eb0, mach = {}, {}, {}, {}
    enc = Encoding2(inst, H, clauses, 0, ops, x, ES, LC, sa0, eb0, pmin)
    ebs, ebb, fixed = {}, {}, set()
    enc.ebs, enc.ebb, enc.fixed = ebs, ebb, fixed

    # variables: X, then sa and eb blocks per operation
    for op in ops:
        es, lc = ES[op], LC[op]
        if es + pmin[op] > lc:  # the job alone does not fit into H
            enc.infeasible = True
            clauses.append([])
            return enc
        mach[op] = [(k, p) for k, p in eligible(inst.jobs[op[0]], op[1]) if es + p <= lc]
        for k, _ in mach[op]:
            top += 1
            x[op, k] = top
        ls, ec = lc - pmin[op], es + pmin[op]
        sa0[op] = top + 1
        top += max(0, ls - es)        # sa(op, t), t = es+1 .. ls
        eb0[op] = top + 1
        if fixed_durations and all(p == pmin[op] for _, p in mach[op]):
            fixed.add(op)             # shortcut: eb(t) = not sa(t - p + 1)
            ebs[op], ebb[op] = -1, sa0[op] - pmin[op] - es
        else:
            top += max(0, lc - ec)    # eb(op, t), t = ec .. lc-1
            ebs[op], ebb[op] = 1, eb0[op] - ec

    pool = IDPool(start_from=top + 1)  # for the AMO encodings of org.py
    for op in ops:
        es, lc, pm = ES[op], LC[op], pmin[op]
        ls, ec = lc - pm, es + pm
        s0, e0 = sa0[op], eb0[op]
        xs = [x[op, k] for k, _ in mach[op]]
        # S1: exactly one machine
        add(xs)
        if len(xs) > 1:
            clauses.extend(AMO_V1[amo](xs, pool))
        # S2: sa(t+1) -> sa(t);  S3: eb(t) -> eb(t+1)
        clauses.extend([-(v + 1), v] for v in range(s0, s0 + ls - es - 1))
        if op in fixed:  # shortcut: eb is defined through sa, so S3 and S4 hold by construction
            continue
        clauses.extend([-v, v + 1] for v in range(e0, e0 + lc - ec - 1))
        # S4: X_k -> (eb(t) <-> not sa(t-p+1))
        for k, p in mach[op]:
            xv = x[op, k]
            if p > pm:  # C >= es + p and S <= lc - p on this machine
                add([-xv, -(e0 + es + p - 1 - ec)])
                add([-xv, -(s0 + lc - p + 1 - es - 1)])
            # interior t = es+p .. lc-1:  eb(t) = e0 + t - ec,  sa(t-p+1) = s0 + t - p - es
            de, ds = e0 - ec, s0 - p - es
            for t in range(es + p, lc):
                add([-xv, -(de + t), -(ds + t)])
                add([-xv, ds + t, de + t])

    # S5: not eb_ij(t) -> sa_i,j+1(t+1); with the windows both literals are variables exactly
    # for t = EC_ij .. LC_ij - 1, and all other clauses are satisfied by the constants
    for i, job in enumerate(inst.jobs):
        for j in range(len(job.times) - 1):
            a, b = (i, j), (i, j + 1)
            ec = ES[a] + pmin[a]
            sg, de, ds = ebs[a], ebb[a], sa0[b] - ES[b]
            clauses.extend([sg * (de + t), ds + t] for t in range(ec, LC[a]))

    enc.positive = all(p > 0 for op in ops for _, p in mach[op])
    enc.ms = {op: {k for k, _ in mach[op]} for op in ops}
    enc.y = {}
    enc.n_vars = pool.top
    for a, b in combinations(ops, 2):   # S6-S7 with R2 and R3
        clauses.extend(pair_clauses(enc, a, b))
    return enc


def pair_needed(enc: Encoding2, a, b) -> bool:
    """Whether the pair needs S6-S7: different jobs, overlapping windows, a shared machine."""
    ES, LC = enc.ES, enc.LC
    return (a[0] != b[0]                                   # R2: same job is ordered by S5
            and not (ES[b] >= LC[a] or ES[a] >= LC[b])     # R2: windows cannot overlap
            and bool(enc.ms[a] & enc.ms[b]))


def pair_clauses(enc: Encoding2, a, b) -> list[Clause]:
    """S6-S7 for the pair {a, b} with one ordering variable per direction (R3). Allocates
    Y_ab and Y_ba after enc.n_vars. Returns [] when the pair is not needed or already encoded."""
    if (a, b) in enc.y or not pair_needed(enc, a, b):
        return []
    out: list[Clause] = []
    y_ab, y_ba = enc.n_vars + 1, enc.n_vars + 2
    enc.n_vars += 2
    enc.y[a, b], enc.y[b, a] = y_ab, y_ba
    x = enc.x
    shared = enc.ms[a] & enc.ms[b]
    for k in shared:                         # S6: same machine -> ordered
        out.append([-x[a, k], -x[b, k], y_ab, y_ba])
    if enc.positive:
        out.append([-y_ab, -y_ba])
    _order_clauses(enc, a, b, y_ab, out)
    _order_clauses(enc, b, a, y_ba, out)
    return out


def _order_clauses(enc: Encoding2, a, b, y: int, out: list[Clause]) -> None:
    """S7 for Y_ab: y -> C_a <= S_b, i.e. y and not eb_a(t) -> sa_b(t+1)."""
    ES, LC, pmin = enc.ES, enc.LC, enc.pmin
    ec_a, lc_a = ES[a] + pmin[a], LC[a]
    es_b, ls_b = ES[b], LC[b] - pmin[b]
    if ec_a > ls_b:          # a cannot end before b's latest start
        out.append([-y])
        return
    if ec_a - 1 >= es_b:     # t = ec_a - 1: eb_a false -> S_b >= ec_a
        out.append([-y, enc.sa0[b] + ec_a - es_b - 1])
    sg, de, ds = enc.ebs[a], enc.ebb[a], enc.sa0[b] - es_b
    if ls_b <= lc_a - 1:     # t = ls_b: sa_b(ls_b+1) false -> C_a <= ls_b
        out.append([-y, sg * (de + ls_b)])
    lo, hi = max(es_b, ec_a), min(lc_a - 1, ls_b - 1)
    out.extend([-y, sg * (de + t), ds + t] for t in range(lo, hi + 1))


def bound2(enc: Encoding2, T: int) -> list[int] | None:
    """Assumptions for 'makespan <= T', or None when T is below what the windows allow."""
    lits = []
    for i, job in enumerate(enc.inst.jobs):
        lit = enc.eb((i, len(job.times) - 1), T)
        if lit is False:
            return None
        if lit is not True:
            lits.append(lit)
    return lits


def decode2(enc: Encoding2, model: list[int]) -> tuple[dict, int]:
    true = {l for l in model if l > 0}
    schedule = {}
    for op in enc.ops:
        i, j = op
        k, p = next((k, p) for k, p in eligible(enc.inst.jobs[i], j) if enc.x.get((op, k)) in true)
        es, ls = enc.ES[op], enc.LC[op] - enc.pmin[op]
        start = es + sum(1 for v in range(enc.sa0[op], enc.sa0[op] + ls - es) if v in true)
        schedule[op] = (k, start, start + p)
    return schedule, max(end for _, _, end in schedule.values())


def estimate2(inst: Instance, H: int) -> float:
    """Approximate clause count of encode2(inst, H) without building it (for the size limit)."""
    ES, LC, pmin = windows(inst, H)
    ops = operations(inst)
    mach = {op: [(k, p) for k, p in eligible(inst.jobs[op[0]], op[1]) if ES[op] + p <= LC[op]] for op in ops}
    n = 0.0
    for op in ops:  # S2-S5 and S4, inside the window (shortcut: only S2 and S5 for fixed durations)
        w = max(0, LC[op] - ES[op])
        n += 2 * w if len({p for _, p in mach[op]}) == 1 else (2 + 2 * len(mach[op])) * w
    ms = {op: {k for k, _ in mach[op]} for op in ops}
    for a, b in combinations(ops, 2):
        if a[0] == b[0] or ES[b] >= LC[a] or ES[a] >= LC[b] or not ms[a] & ms[b]:
            continue
        for u, v in ((a, b), (b, a)):
            lo, hi = max(ES[v], ES[u] + pmin[u] - 1), min(LC[u] - 1, LC[v] - pmin[v])
            n += max(0, hi - lo + 1)
    return n


def phases2(enc: Encoding2, schedule: dict) -> list[int]:
    """The literals of the X, sa, eb and Y variables that describe `schedule` (a phase hint
    for the SAT solver; the schedule may violate the windows of enc, which is harmless)."""
    lits = []
    for op in enc.ops:
        k, start, end = schedule[op]
        for m, _ in eligible(enc.inst.jobs[op[0]], op[1]):
            v = enc.x.get((op, m))
            if v is not None:
                lits.append(v if m == k else -v)
        es, lc, pm = enc.ES[op], enc.LC[op], enc.pmin[op]
        s0, e0, ec = enc.sa0[op], enc.eb0[op], es + pm
        lits.extend(s0 + t - es - 1 if start >= t else -(s0 + t - es - 1) for t in range(es + 1, lc - pm + 1))
        if op not in enc.fixed:
            lits.extend(e0 + t - ec if end <= t else -(e0 + t - ec) for t in range(ec, lc))
    if enc.y:
        for (a, b), v in enc.y.items():
            ka, sa_, _ = schedule[a]
            kb, sb, _ = schedule[b]
            lits.append(v if ka == kb and sa_ < sb else -v)
    return lits
