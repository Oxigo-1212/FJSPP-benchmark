"""COE: the compact order encoding of the time variables (Section 6 and Appendix A of the report).

The order encoding (org.py, roe.py) uses one Boolean per time point, so every
constraint "C_a <= S_b" costs O(W) clauses, where W is the width of a time window.  Here
every time variable is written in base B with two digits,

    s = s1 * B + s0,    0 <= s0 < B,    0 <= s1 <= W // B,

and each digit is order-encoded (Tanjo, Tamura and Banbara, compact order encoding).  A
constraint x + c <= y between two such variables (c any integer) is encoded digit-wise
with a carry, in O(W / B + B) clauses and two auxiliary variables (see `_le`).  With
B ~ sqrt(W) a time variable has O(sqrt W) Booleans and an ordering constraint O(sqrt W)
clauses instead of O(W).

The rest of the model is that of roe.py:
    X_ak                machine choice (exactly one, AMO from org.py), usable machines only
    S_a = ES_a + s_a    start time inside the window [ES_a, LS_a] (R1)
    C_a                 completion variable with X_ak -> C_a >= S_a + p_ak; with
                        fixed_durations=True (the shortcut used in the reported runs, see the
                        report's implementation note) C_a = S_a + p when the duration does not
                        depend on the machine, and no variable is created
    Y_ab                one ordering variable per pair (R2, R3), Y_ab -> C_a <= S_b
The makespan bound "C_max <= T" is one indicator literal per T, created on demand, whose
clauses are queued in `enc.pending`; the solver driver adds them before using the literal.
"""

from dataclasses import dataclass, field
from itertools import combinations
from math import isqrt

from pysat.formula import IDPool

from encoders.org import AMO as AMO_V1
from encoders.roe import windows
from problem import Instance, eligible, operations

Clause = list[int]


class IntVar:
    """s in [0, W], two digits in base B, each digit order-encoded.

    hi(u) is the literal of "s1 >= u", lo(v) of "s0 >= v"; both return True / False for
    constant cases.  The value of the variable is offset + s."""

    __slots__ = ("offset", "W", "B", "hmax", "lmax", "h0", "l0")

    def __init__(self, offset: int, W: int, B: int, top: int):
        self.offset, self.W, self.B = offset, W, B
        self.hmax = W // B
        self.lmax = B - 1 if self.hmax > 0 else W
        self.h0 = top + 1                     # hi(u) = h0 + u - 1, u = 1..hmax
        self.l0 = top + 1 + self.hmax         # lo(v) = l0 + v - 1, v = 1..lmax

    @property
    def n_vars(self) -> int:
        return self.hmax + self.lmax

    def hi(self, u: int):
        if u <= 0:
            return True
        if u > self.hmax:
            return False
        return self.h0 + u - 1

    def lo(self, v: int):
        if v <= 0:
            return True
        if v > self.lmax:
            return False
        return self.l0 + v - 1

    def clauses(self) -> list[Clause]:
        out = [[-(self.h0 + u), self.h0 + u - 1] for u in range(1, self.hmax)]
        out += [[-(self.l0 + v), self.l0 + v - 1] for v in range(1, self.lmax)]
        if self.hmax > 0 and self.W % self.B < self.B - 1:  # s1 = hmax -> s0 <= W mod B
            out.append([-self.hi(self.hmax), -self.lo(self.W % self.B + 1)])
        return out

    def ge(self, w: int) -> list[Clause]:
        """CNF of "s >= w" (empty list = true, [[]] = false)."""
        if w <= 0:
            return []
        if w > self.W:
            return [[]]
        w1, w0 = divmod(w, self.B)
        return _cnf([[self.hi(w1)], [self.hi(w1 + 1), self.lo(w0)]])

    def le(self, w: int) -> list[Clause]:
        """CNF of "s <= w"."""
        if w >= self.W:
            return []
        if w < 0:
            return [[]]
        w1, w0 = divmod(w + 1, self.B)  # not (s >= w + 1)
        return _cnf([[_neg(self.hi(w1 + 1))], [_neg(self.hi(w1)), _neg(self.lo(w0))]])

    def value(self, true: set) -> int:
        s1 = sum(1 for u in range(1, self.hmax + 1) if self.h0 + u - 1 in true)
        s0 = sum(1 for v in range(1, self.lmax + 1) if self.l0 + v - 1 in true)
        return s1 * self.B + s0

    def phase(self, s: int) -> list[int]:
        s = min(max(s, 0), self.W)
        s1, s0 = divmod(s, self.B)
        if self.hmax == 0:
            s1, s0 = 0, s
        return ([self.h0 + u - 1 if s1 >= u else -(self.h0 + u - 1) for u in range(1, self.hmax + 1)]
                + [self.l0 + v - 1 if s0 >= v else -(self.l0 + v - 1) for v in range(1, self.lmax + 1)])


def _neg(l):
    return (not l) if isinstance(l, bool) else -l


def _cnf(clauses) -> list[Clause]:
    """Fold boolean constants: drop satisfied clauses, remove false literals."""
    out = []
    for c in clauses:
        if any(l is True for l in c):
            continue
        out.append([l for l in c if l is not False])
    return out


@dataclass
class Encoding3:
    inst: Instance
    H: int
    B: int
    clauses: list[Clause]
    n_vars: int = 0
    ops: list = field(default_factory=list)
    x: dict = field(default_factory=dict)       # (op, k) -> var
    S: dict = field(default_factory=dict)       # op -> IntVar of the start
    C: dict = field(default_factory=dict)       # op -> (IntVar, constant): C_op = var value + constant
    y: dict = field(default_factory=dict)       # (a, b) -> Y_ab
    ES: dict = field(default_factory=dict)
    LC: dict = field(default_factory=dict)
    pmin: dict = field(default_factory=dict)
    ms: dict = field(default_factory=dict)
    ind: dict = field(default_factory=dict)     # T -> indicator of "C_max <= T"
    pending: list = field(default_factory=list)  # clauses of new indicators, not yet in a solver
    infeasible: bool = False

    @property
    def n_clauses(self) -> int:
        return len(self.clauses)

    def new_var(self) -> int:
        self.n_vars += 1
        return self.n_vars


def _le(enc: Encoding3, cond: list[int], x: IntVar, c: int, y: IntVar, out: list[Clause]) -> None:
    """cond -> (x.s + c <= y.s), with x.s, y.s the digit-encoded values (offsets handled by the caller).

    c = c1 * B + c0 with 0 <= c0 < B.  Without carry (x0 + c0 < B) the constraint is
    y1 >= x1 + c1 and (y1 >= x1 + c1 + 1 or y0 >= x0 + c0); with carry it is
    y1 >= x1 + c1 + 1 and (y1 >= x1 + c1 + 2 or y0 >= x0 + c0 - B).  The disjunctions
    use g1 -> y1 >= x1 + c1 + 1 and g2 -> y1 >= x1 + c1 + 2."""
    B = enc.B
    c1, c0 = divmod(c, B)
    g1 = enc.new_var()
    g2 = enc.new_var() if c0 > 0 else None
    rows = []
    for u in range(0, x.hmax + 1):
        xu = _neg(x.hi(u))
        rows.append(cond + [xu, y.hi(u + c1)])                            # H1
        rows.append(cond + [-g1, xu, y.hi(u + c1 + 1)])                   # G1
        if c0 > 0:
            rows.append(cond + [xu, _neg(x.lo(B - c0)), y.hi(u + c1 + 1)])  # H2 (carry)
            rows.append(cond + [-g2, xu, y.hi(u + c1 + 2)])               # G2
    for v in range(0, min(x.lmax, B - 1 - c0) + 1):                      # L1 (no carry)
        rows.append(cond + [_neg(x.lo(v)), g1, y.lo(v + c0)])
    if c0 > 0:
        for v in range(B - c0 + 1, x.lmax + 1):                           # L2 (carry)
            rows.append(cond + [_neg(x.lo(v)), g2, y.lo(v + c0 - B)])
    out.extend(_cnf(rows))


def _le_vals(enc, cond, xv: IntVar, xc: int, yv: IntVar, out) -> None:
    """cond -> (xv.offset + xv.s + xc <= yv.offset + yv.s)."""
    _le(enc, cond, xv, xv.offset + xc - yv.offset, yv, out)


def choose_base(widths: list[int], base: float = 0) -> int:
    """base > 1: that base; 0 < base <= 1 is not used; base <= 0: -base times sqrt of the
    widest window (0 means 1 x sqrt)."""
    if base >= 2:
        return int(base)
    scale = -base if base < 0 else 1.0
    W = max(widths, default=1)
    return max(2, int(round(scale * (isqrt(W) + 1))))


def encode3(inst: Instance, H: int, amo: str = "seqcounter", base: float = 0,
            fixed_durations: bool = False) -> Encoding3:
    ops = operations(inst)
    ES, LC, pmin = windows(inst, H)
    widths = [LC[o] - pmin[o] - ES[o] for o in ops]
    enc = Encoding3(inst, H, choose_base(widths, base), [], ops=ops, ES=ES, LC=LC, pmin=pmin)
    out = enc.clauses
    if min(widths, default=0) < 0:
        enc.infeasible = True
        out.append([])
        return enc
    mach = {}
    for op in ops:
        mach[op] = [(k, p) for k, p in eligible(inst.jobs[op[0]], op[1]) if ES[op] + p <= LC[op]]
        for k, _ in mach[op]:
            enc.x[op, k] = enc.new_var()
        enc.ms[op] = {k for k, _ in mach[op]}
    for op in ops:  # start and completion variables
        sv = IntVar(ES[op], LC[op] - pmin[op] - ES[op], enc.B, enc.n_vars)
        enc.n_vars += sv.n_vars
        enc.S[op] = sv
        out.extend(sv.clauses())
        if fixed_durations and len({p for _, p in mach[op]}) == 1:
            enc.C[op] = (sv, pmin[op])                  # shortcut: C = S + p
        else:
            cv = IntVar(ES[op] + pmin[op], LC[op] - ES[op] - pmin[op], enc.B, enc.n_vars)
            enc.n_vars += cv.n_vars
            out.extend(cv.clauses())
            enc.C[op] = (cv, 0)
    pool = IDPool(start_from=enc.n_vars + 1)
    for op in ops:
        xs = [enc.x[op, k] for k, _ in mach[op]]
        out.append(xs)
        if len(xs) > 1:
            out.extend(AMO_V1[amo](xs, pool))
    enc.n_vars = max(enc.n_vars, pool.top)
    for op in ops:  # X_ak -> C_a >= S_a + p_ak  (only where C is a variable)
        cv, cc = enc.C[op]
        if cv is enc.S[op]:
            continue
        for k, p in mach[op]:
            _le_vals(enc, [-enc.x[op, k]], enc.S[op], p, cv, out)
    for i, job in enumerate(inst.jobs):  # job precedence: C_ij <= S_i,j+1
        for j in range(len(job.times) - 1):
            cv, cc = enc.C[(i, j)]
            _le_vals(enc, [], cv, cc, enc.S[(i, j + 1)], out)
    positive = all(p > 0 for op in ops for _, p in mach[op])
    for a, b in combinations(ops, 2):
        if not _pair_needed(enc, a, b):
            continue
        y_ab, y_ba = enc.new_var(), enc.new_var()
        enc.y[a, b], enc.y[b, a] = y_ab, y_ba
        for k in enc.ms[a] & enc.ms[b]:
            out.append([-enc.x[a, k], -enc.x[b, k], y_ab, y_ba])
        if positive:
            out.append([-y_ab, -y_ba])
        for u, w, yv in ((a, b, y_ab), (b, a, y_ba)):
            cv, cc = enc.C[u]
            _le_vals(enc, [-yv], cv, cc, enc.S[w], out)
    return enc


def _pair_needed(enc: Encoding3, a, b) -> bool:
    return (a[0] != b[0] and not (enc.ES[b] >= enc.LC[a] or enc.ES[a] >= enc.LC[b])
            and bool(enc.ms[a] & enc.ms[b]))


def bound3(enc: Encoding3, T: int) -> list[int] | None:
    """Assumption literal for 'makespan <= T' (its clauses go to enc.pending), [] when
    implied by the windows, None when impossible."""
    if T in enc.ind:
        return [enc.ind[T]]
    rows: list[Clause] = []
    for i, job in enumerate(enc.inst.jobs):
        cv, cc = enc.C[(i, len(job.times) - 1)]
        cnf = cv.le(T - cv.offset - cc)
        if cnf == [[]]:
            return None
        rows.extend(cnf)
    if not rows:
        return []
    ind = enc.ind[T] = enc.new_var()
    enc.pending.extend([-ind] + c for c in rows)
    return [ind]


def decode3(enc: Encoding3, model: list[int]) -> tuple[dict, int]:
    true = {l for l in model if l > 0}
    schedule = {}
    for op in enc.ops:
        i, j = op
        k, p = next((k, p) for k, p in eligible(enc.inst.jobs[i], j) if enc.x.get((op, k)) in true)
        sv = enc.S[op]
        start = sv.offset + sv.value(true)
        schedule[op] = (k, start, start + p)
    return schedule, max(end for _, _, end in schedule.values())


def phases3(enc: Encoding3, schedule: dict) -> list[int]:
    lits = []
    for op in enc.ops:
        k, start, end = schedule[op]
        for m in enc.ms[op]:
            v = enc.x[op, m]
            lits.append(v if m == k else -v)
        sv = enc.S[op]
        lits += sv.phase(start - sv.offset)
        cv, cc = enc.C[op]
        if cv is not sv:
            lits += cv.phase(end - cv.offset)
    for (a, b), v in enc.y.items():
        ka, sa, _ = schedule[a]
        kb, sb, _ = schedule[b]
        lits.append(v if ka == kb and sa < sb else -v)
    return lits


def estimate3(inst: Instance, H: int, base: float = 0) -> float:
    """Approximate clause count of encode3 (pairs dominate: 2 constraints of ~4 W/B + B clauses)."""
    ops = operations(inst)
    ES, LC, pmin = windows(inst, H)
    widths = {o: max(0, LC[o] - pmin[o] - ES[o]) for o in ops}
    B = choose_base(list(widths.values()), base)
    ms = {o: {k for k, p in eligible(inst.jobs[o[0]], o[1]) if ES[o] + p <= LC[o]} for o in ops}
    n = 0.0
    for a, b in combinations(ops, 2):
        if a[0] == b[0] or ES[b] >= LC[a] or ES[a] >= LC[b] or not ms[a] & ms[b]:
            continue
        n += 2 * (4 * (widths[a] // B + 1) + B) + len(ms[a] & ms[b]) + 1
    return n + sum(4 * len(ms[o]) * (widths[o] // B + 1) + 2 * B for o in ops)
