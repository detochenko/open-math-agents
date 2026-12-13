"""Extinction of the one-dimensional contact process at rate 3257/2000 with a 113-site window.

Derived from TheBeems' PR 273406 (commit 45cfefba92, Apache-2.0), adapted from MoistGavin's
PR 267381 and the lower-bound part of nikcron's PR 260497 (Apache-2.0).  The exact integer
arithmetic on digit planes and the streamed cores follow my oriented-percolation verifier
(PR 276719).  See README.md for the argument, the changes and the error analysis.
"""
import json
import os
from fractions import Fraction as Q
from math import lcm

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np


def check(test):
    if not test:
        raise ArithmeticError("certificate failed")


require = check

N_SITES = 113
RATE = Q(3257, 2000)          # 1.6285
MAXDIM = 448                  # largest cut dimension allowed by the integer bounds below
MKA, MKB = 0.165, 0.8         # prefix Markov chain of the ellipsoid proposal (PR 273406: 0.165, 0.735)


# ----------------------------------------------------------------------------------------
# The comparison process acting on matrix products (float version for the search; the same
# routines applied to Fraction arrays give the exact first and last cores).

def drop(t):
    # Discard the first bit and append 1.
    return t[:-2] + [t[-2] @ t[-1][1]]


def birth(t):
    # Insert 1 before a known leading 1 and discard the last input.
    last = np.ones((2, 1, 1), dtype=t[-1].dtype)
    return [t[0][1] @ t[1][1] @ t[2]] + t[3:] + [last]


def flips(t, lam, diagonal=0):
    """Sum the single-site terms on a word starting with 1.
    The four blocks implement the generator expansion in README.md. The
    optional diagonal adds that multiple of the current potential.
    """
    first = t[0][1]
    left = np.hstack([first, first, 0*first, t[0][0] + (diagonal - 1)*first])
    out = []
    for i, x in enumerate(t[1:], 1):
        m, n = x.shape[1:]
        y = np.zeros((2, 4*m, 4*n), dtype=x.dtype)
        y[:, :m, :n] = y[:, 3*m:, 3*n:] = x
        y[1, :m, n:2*n] = y[1, 2*m:3*m, 3*n:] = x[1]
        z = lam * (x[1] - x[0])
        y[0, :m, 2*n:3*n] = y[0, m:2*m, 3*n:] = z
        y[1, :m, 3*n:] = x[0] - x[1]
        if i == len(t) - 1:
            y[0, :m, 3*n:] = z
            y = y[:, :, 3*n:]
        if i == 1:
            y = left @ y
        out.append(y)
    return out



# ----------------------------------------------------------------------------------------
# Exact integer matrices stored as signed digit planes.
#
# A matrix X is the list of int64 arrays P_0, P_1, ... with X = sum_k P_k 2^(B k).  After
# normalize() every digit satisfies -2^(B-1) <= P_k < 2^(B-1).  Products of planes are
# computed with float64 matrix products: with |digits| <= 2^(B-1) = 2^19 and inner dimension
# at most MAXDIM = 448, every product of two digits is an integer of magnitude at most 2^38 and
# every partial sum of at most 448 of them is an integer of magnitude below 2^47 < 2^53, so the
# float64 result is exact for any order of summation (and stays exact even for algorithms that
# add up to 64 such sums before rounding).  Accumulations of plane products use int64 with
# explicit bounds.  Squared norms and comparisons are exact Python integers.


B = 20
BASE = 1 << B
HALF = 1 << (B - 1)


def _check(t):
    check(t)


class Big:
    __slots__ = ("planes",)

    def __init__(self, planes):
        self.planes = planes

    # -- construction ------------------------------------------------------------------
    @staticmethod
    def from_int64(n):
        n = np.asarray(n)
        _check(n.dtype == np.int64)
        _check(int(np.abs(n).max(initial=0)) < (1 << 62))
        return Big([n.copy()]).normalize()

    @staticmethod
    def from_float(f):
        """f: float64 array of integer values (exact), |f| < 2^1000."""
        f = np.asarray(f, dtype=np.float64)
        _check(bool(np.all(np.isfinite(f))) and bool(np.all(f == np.rint(f))))
        sign = np.where(f < 0, -1, 1).astype(np.int64)
        rest = np.abs(f)
        planes = []
        while True:
            q = np.floor(rest / BASE)          # exact: division by a power of two, floor
            r = rest - q * BASE                # exact: an integer in [0, 2^B)
            planes.append(r.astype(np.int64) * sign)
            rest = q
            if not rest.any():
                break
            _check(len(planes) < 60)
        return Big(planes).normalize()

    @staticmethod
    def from_object(o):
        o = np.asarray(o, dtype=object)
        flat = [int(v) for v in o.ravel()]
        sign = np.array([-1 if v < 0 else 1 for v in flat], dtype=np.int64).reshape(o.shape)
        rest = [abs(v) for v in flat]
        planes = []
        while any(rest):
            planes.append(np.array([v & (BASE - 1) for v in rest], dtype=np.int64).reshape(o.shape) * sign)
            rest = [v >> B for v in rest]
            _check(len(planes) < 400)
        if not planes:
            planes = [np.zeros(o.shape, dtype=np.int64)]
        return Big(planes).normalize()

    @staticmethod
    def scalar_eye(k, value):
        """value * I for a Python integer value."""
        e = np.eye(k, dtype=np.int64)
        digits = Big.from_object(np.array([value], dtype=object))
        return Big([e * int(d[0]) for d in digits.planes]).normalize()

    # -- shape --------------------------------------------------------------------------
    @property
    def shape(self):
        return self.planes[0].shape

    def map(self, fn):
        return Big([fn(p) for p in self.planes])

    @staticmethod
    def vstack(xs):
        L = max(len(x.planes) for x in xs)
        return Big([np.vstack([x.planes[k] if k < len(x.planes) else np.zeros_like(x.planes[0])
                               for x in xs]) for k in range(L)])

    @staticmethod
    def hstack(xs):
        L = max(len(x.planes) for x in xs)
        return Big([np.hstack([x.planes[k] if k < len(x.planes) else np.zeros_like(x.planes[0])
                               for x in xs]) for k in range(L)])

    # -- arithmetic -----------------------------------------------------------------------
    def normalize(self):
        """Carry propagation to balanced digits.  Input digits may be any int64 with
        magnitude below 2^61; carries are then below 2^42 and sums stay below 2^62."""
        planes = [p.copy() for p in self.planes]
        k = 0
        while k < len(planes):
            p = planes[k]
            _check(int(np.abs(p).max(initial=0)) < (1 << 61))
            c = (p + HALF) >> B                       # floor((p + 2^(B-1)) / 2^B)
            if c.any():
                p -= c << B
                if k + 1 == len(planes):
                    planes.append(c)
                else:
                    planes[k + 1] = planes[k + 1] + c
            k += 1
        while len(planes) > 1 and not planes[-1].any():
            planes.pop()
        return Big(planes)

    def neg(self):
        return Big([-p for p in self.planes])

    def add(self, other):
        L = max(len(self.planes), len(other.planes))
        out = []
        for k in range(L):
            a = self.planes[k] if k < len(self.planes) else 0
            b = other.planes[k] if k < len(other.planes) else 0
            out.append(a + b)
        return Big(out).normalize()

    def sub(self, other):
        return self.add(other.neg())

    def shift(self, bits):
        """Multiply by 2^bits, bits >= 0."""
        q, r = divmod(bits, B)
        zero = np.zeros_like(self.planes[0])
        return Big([zero] * q + [p << r for p in self.planes]).normalize()

    def mul_int(self, c):
        """Multiply by a Python integer."""
        c = int(c)
        if c == 0:
            return Big([np.zeros_like(self.planes[0])])
        cd = Big.from_object(np.array([c], dtype=object))
        digits = [int(p[0]) for p in cd.planes]
        _check(min(len(self.planes), len(digits)) <= 64)
        out = [np.zeros_like(self.planes[0]) for _ in range(len(self.planes) + len(digits))]
        # each product below 2^38 in magnitude; at most min(len) <= 64 terms per plane
        for i, p in enumerate(self.planes):
            for j, d in enumerate(digits):
                if d:
                    out[i + j] += p * d
        return Big(out).normalize()

    def matmul(self, other):
        a, b = self.planes, other.planes
        k = self.shape[-1]
        _check(len(self.shape) == 2 and len(other.shape) == 2 and k == other.shape[0])
        _check(k <= MAXDIM)
        af = [p.astype(np.float64) for p in a]
        bf = [p.astype(np.float64) for p in b]
        out = [None] * (len(a) + len(b) - 1)
        _check(min(len(a), len(b)) <= 64)
        for i, x in enumerate(af):
            for j, y in enumerate(bf):
                z = (x @ y).astype(np.int64)          # exact, magnitude below 448 * 2^38 < 2^47
                out[i + j] = z if out[i + j] is None else out[i + j] + z
        return Big(out).normalize()

    def sqnorm(self):
        """Exact sum of squares of all entries, as a Python integer."""
        P = self.planes
        total = 0
        for i in range(len(P)):
            for j in range(i, len(P)):
                # each product below 2^38, at most 2^24 entries: sum below 2^62
                _check(P[i].size < (1 << 24))
                s = int(np.sum(P[i] * P[j], dtype=np.int64))
                total += (s if i == j else 2 * s) << (B * (i + j))
        return total

    def to_float(self):
        v = np.zeros(self.shape)
        for k in reversed(range(len(self.planes))):
            v = v * BASE + self.planes[k]
        return v

    def to_object(self):
        out = np.zeros(self.shape, dtype=object)
        for k in reversed(range(len(self.planes))):
            out = out * BASE + self.planes[k].astype(object)
        return out



# ----------------------------------------------------------------------------------------
# The exact cores of the two centered drift tests.  The potential has entries N/2^41.

def numerators(t):
    out = []
    for core in t:
        n = np.rint(np.asarray(core, dtype=np.float64) * 2.0**41)
        check(bool(np.all(np.abs(n) < 2.0**52)))
        out.append(n.astype(np.int64))
    return out


def as_fractions(n):
    return np.frompyfunc(lambda v: Q(int(v), 1 << 41), 1, 1)(n)


def difference_core(x, y, extra, first, last):
    """Exact (m, den) for one core of future - current + extra (Fraction arrays)."""
    a0, a1 = x.shape[1:]
    b0, b1 = y.shape[1:]
    z = np.zeros((2, a0 + b0 + 1, a1 + b1 + 1), dtype=object)
    z[:, :a0, :a1] = x
    z[:, a0:a0+b0, a1:a1+b1] = y
    z[:, -1, -1] = 1
    if first:
        check(a0 == b0 == 1)
        z = z[:, 0:1] - z[:, 1:2] + extra * z[:, 2:3]
    if last:
        check(a1 == b1 == 1)
        z = z.sum(axis=2, keepdims=True)
    den = lcm(*(Q(v).denominator for v in z.flat))
    m = np.frompyfunc(lambda v: Q(v).numerator * (den // Q(v).denominator), 1, 1)(z)
    return Big.from_object(m), den


def flips_core(t, lam, i, diagonal):
    """Core i (1 <= i <= n-1) of flips(t, lam, diagonal), for Fraction arrays t (as in flips)."""
    x = t[i]
    m, n = x.shape[1:]
    y = np.zeros((2, 4*m, 4*n), dtype=object)
    y[:, :m, :n] = x
    y[:, 3*m:, 3*n:] = x
    y[1, :m, n:2*n] = x[1]
    y[1, 2*m:3*m, 3*n:] = x[1]
    z = lam * (x[1] - x[0])
    y[0, :m, 2*n:3*n] = z
    y[0, m:2*m, 3*n:] = z
    y[1, :m, 3*n:] = x[0] - x[1]
    if i == len(t) - 1:
        y[0, :m, 3*n:] = z
        y = y[:, :, 3*n:]
    if i == 1:
        first = t[0][1]
        left = np.hstack([first, first, 0*first, t[0][0] + (diagonal - 1)*first])
        y = left @ y
    return y


def exact_cores(N, lam, test, center):
    """Yield (m, den) for the cores of D_test - center.  test 0: dry leading site (drop),
    test 1: occupied leading site (flips plus birth)."""
    n = len(N)
    F = lambda j: as_fractions(N[j])
    Ln, Ld = lam.numerator, lam.denominator
    for i in range(n - 1):
        if 0 < i < n - 2 and test == 0:
            x, y = N[i], N[i + 1]                    # drop core T_i, current core T_{i+1}
            a0, a1 = x.shape[1:]
            b0, b1 = y.shape[1:]
            m = np.zeros((2, a0 + b0 + 1, a1 + b1 + 1), dtype=np.int64)
            m[:, :a0, :a1] = x
            m[:, a0:a0+b0, a1:a1+b1] = y
            m[:, -1, -1] = 1 << 41
            yield Big.from_int64(m), 1 << 41
            continue
        if 0 < i < n - 2 and test == 1:
            # future: the four-block flips core built from T_{i+1}; current: birth core T_{i+2}
            x = N[i + 1]
            mm, nn = x.shape[1:]
            cur = N[i + 2]
            c0, c1 = cur.shape[1:]
            rows, cols = 4*mm + c0 + 1, 4*nn + c1 + 1
            X0, X1 = Big.from_int64(x[0]), Big.from_int64(x[1])
            xb = [X0.mul_int(Ld), X1.mul_int(Ld)]               # x over 2^41 Ld
            zb = X1.sub(X0).mul_int(Ln)                         # lam (x1 - x0)
            db = X0.sub(X1).mul_int(Ld)                         # x0 - x1
            cb = [Big.from_int64(cur[b]).mul_int(Ld) for b in (0, 1)]
            const = Big.from_object(np.array([[(1 << 41) * Ld]], dtype=object))
            L = max(len(v.planes) for v in xb + [zb, db, const] + cb)
            planes = [np.zeros((2, rows, cols), dtype=np.int64) for _ in range(L)]
            def put(big, letter, r0, c0_):
                for q, p in enumerate(big.planes):
                    planes[q][letter, r0:r0 + p.shape[0], c0_:c0_ + p.shape[1]] = p
            for b in (0, 1):
                put(xb[b], b, 0, 0)
                put(xb[b], b, 3*mm, 3*nn)
            put(xb[1], 1, 0, nn)
            put(xb[1], 1, 2*mm, 3*nn)
            put(zb, 0, 0, 2*nn)
            put(zb, 0, mm, 3*nn)
            put(db, 1, 0, 3*nn)
            for b in (0, 1):
                put(cb[b], b, 4*mm, 4*nn)
                put(const, b, rows - 1, cols - 1)
            yield Big(planes).normalize(), (1 << 41) * Ld
            continue
        # first and last cores: small, exact rational arithmetic as in PR 273406
        if test == 0:
            extra = -1 - center
            if i < n - 2:
                x = F(i)
            else:
                x = np.stack([F(n - 2)[b] @ F(n - 1)[1] for b in (0, 1)])
            y = np.stack([F(0)[0] @ F(1)[b] for b in (0, 1)]) if i == 0 else F(i + 1)
        else:
            extra = lam - center
            T = {j: F(j) for j in ((0, 1, 2, 3) if i == 0 else (n - 1,))}
            if i == 0:
                tt = [T[0], T[1], T[2]] + [None] * (n - 3)
                x = flips_core(tt, lam, 1, -lam)
                y = -lam * np.stack([T[0][1] @ T[1][1] @ T[2][b] for b in (0, 1)])
            else:
                tt = [None] * (n - 1) + [T[n - 1]]
                x = flips_core(tt, lam, n - 1, -lam)
                y = np.ones((2, 1, 1), dtype=object)
        yield difference_core(x, y, extra, i == 0, i == n - 2)


# ----------------------------------------------------------------------------------------
# Certification of one cut, following PR 260597: integer bases G with G_m = [s], s = 2^72.

SCALE = 1 << 72
INV_SCALE = 1 << 33
GRID = 1 << 26
EPS = Q(1, 65536)
DELTA = Q(1, 2**18) + Q(1, 2**19)
SPLIT = 1 << 14

def exact_mm(a, b):
    """Exact product of int64 matrices with entries of magnitude at most 3*2^25 and inner
    dimension at most MAXDIM = 448: a = hi*2^14 + lo with |lo| <= 2^13, |hi| <= 3*2^11 + 1, so
    every partial sum of products is an integer below 2^49 and both float64 products are exact;
    the int64 combination stays below 448*(3*2^25)^2 < 2^62."""
    check(a.dtype == np.int64 and b.dtype == np.int64 and a.shape[1] == b.shape[0] <= MAXDIM)
    check(int(np.abs(a).max(initial=0)) <= 3 * GRID // 2 and int(np.abs(b).max(initial=0)) <= 3 * GRID // 2)
    lo = ((a + SPLIT // 2) % SPLIT) - SPLIT // 2
    hi = (a - lo) // SPLIT
    bf = b.astype(np.float64)
    return (hi.astype(np.float64) @ bf).astype(np.int64) * SPLIT + (lo.astype(np.float64) @ bf).astype(np.int64)


def certify_norm(x):
    """x: Big, about s K.  Returns integer Z with ||X/s - Z/h||_F < 2^-18 and ||Z/h|| <= 1 + eps."""
    step_bits = 46                                      # s / h = 2^46
    zf = np.rint(x.to_float() / 2.0**step_bits)
    check(bool(np.all(np.abs(zf) <= 3 * GRID // 2)))
    z = zf.astype(np.int64)
    gap = x.sub(Big.from_int64(z).shift(step_bits))
    check(gap.sqnorm() * (1 << 36) < SCALE**2)
    gram = exact_mm(z, np.ascontiguousarray(z.T))
    lam, u = np.linalg.eigh(np.eye(len(gram)) * (1.00001 * GRID**2) - gram.astype(np.float64))
    w = np.rint(u * np.sqrt(np.maximum(0, lam)))
    check(bool(np.all(np.abs(w) <= 3 * GRID // 2)))
    w = w.astype(np.int64)
    total = gram.astype(object) + exact_mm(w, np.ascontiguousarray(w.T)).astype(object)
    check(max(abs(total).sum(axis=1)) <= (GRID + GRID // 65536)**2)
    return z


def certify_core(gf, g, nf, ng, m, den):
    """gf, nf: float copies of the integer bases G, G'.  g, ng, m: Big.  Returns two letters."""
    k = g.shape[0]
    check(max(g.shape + ng.shape) <= MAXDIM and g.shape[0] == g.shape[1] and ng.shape[0] == ng.shape[1])
    check(m.shape == (2, k, ng.shape[0]))
    scale_inv = INV_SCALE * SCALE
    v = Big.from_float(np.rint(np.linalg.inv(gf / float(SCALE)) * INV_SCALE))
    z = v.matmul(g).sub(Big.scalar_eye(k, scale_inv))
    check(4 * z.sqnorm() <= scale_inv**2)
    stacked = m.map(lambda p: p.reshape(2 * k, -1))
    rhs = stacked.matmul(ng)
    rhs = rhs.map(lambda p: np.hstack([p[:k], p[k:]]))
    x = Big.from_float(np.rint(np.linalg.solve(gf, rhs.to_float()) * float(Q(SCALE, den))))
    vf = v.to_float()
    for _ in range(4):
        residual = rhs.shift(72).sub(g.matmul(x).mul_int(den))
        if 4 * v.sqnorm() * residual.sqnorm() * (1 << 38) <= (scale_inv * SCALE * den)**2:
            half = ng.shape[0]
            return [certify_norm(x.map(lambda p: p[:, :half])), certify_norm(x.map(lambda p: p[:, half:]))]
        x = x.add(Big.from_float(np.rint((vf @ residual.to_float()) / float(scale_inv * den))))
    raise ArithmeticError("change of basis failed")



# ----------------------------------------------------------------------------------------
# Covering every word (PR 273406): the test proves D - c < -49c/50, that is D < c/50.

def cover_prefixes(z, start, c):
    """The prefix cover of PR 273406, breadth first with a bounded frontier.
    Every retained row of depth i is expanded exactly once by both letters of cut i, with the same
    rounding, bounds and cuts as the breadth-first version of the earlier commits.  When the rows
    retained at some depth exceed CAP, they are split into pieces of at most CAP/2 rows and each
    piece is covered to the end before the next one; this only changes the order of the expansions
    and bounds the number of rows held at any time."""
    n = len(z)
    delta = DELTA
    eta = Q(1, 2**22)
    check(MAXDIM < (2 * GRID * eta)**2)    # grid rounding of a row costs at most sqrt(MAXDIM)/(2h) < eta
    top = MAXDIM * (3 * GRID // 2)**2       # bound for every squared row norm
    check(top < (1 << 62))
    rho = 1 + EPS + delta
    powers = [rho**i for i in range(n+1)]
    check(c < 0 and start > 0)
    CAP, CH = 8192, 2048
    dims = [1] + [x[0].shape[1] for x in z]
    check(max(dims) <= MAXDIM and all(x[0].shape[0] == dims[i] for i, x in enumerate(z)))
    # E_i and the integer cuts: a row u of depth i is kept iff |u|^2 >= cut_i
    errors = [Q(0)]
    for i in range(n):
        errors.append((1 + EPS) * errors[-1] + delta * powers[i] + eta)
    limits = [((-c * Q(49, 50)) / (start * powers[n-i]) - errors[i]) * GRID for i in range(n + 1)]
    check(all(l > 0 for l in limits))
    cuts = []
    for l in limits:
        l2 = l * l
        cuts.append(-(-l2.numerator // l2.denominator))
    if GRID**2 < cuts[0]:
        return                              # the root row is already below the cut

    def expand(rows, i):
        """Rows of depth i+1 kept from both letters of cut i (for i+1 = n: check the leaves)."""
        last = i + 1 == n
        xs = [x.astype(np.int64) for x in z[i]]
        check(len(xs) == 2 and all(x.shape == (dims[i], dims[i + 1]) for x in xs))
        check(all(int(np.abs(x).max(initial=0)) <= 3 * GRID // 2 for x in xs))
        out = None if last else np.empty((2 * len(rows), dims[i + 1]), dtype=np.int32)
        w = 0
        for x in xs:
            bf = x.astype(np.float64)       # exact: |entries| <= 3*2^25 < 2^53
            for r0 in range(0, len(rows), CH):
                a = rows[r0:r0 + CH].astype(np.int64)
                check(a.shape[1] == dims[i] and int(np.abs(a).max(initial=0)) <= 3 * GRID // 2)
                # a = hi*2^14 + lo with |lo| <= 2^13, |hi| <= 3*2^11 + 1: both float64 products are
                # exact (partial sums below 2^49) and the int64 result is below 448*(3*2^25)^2 < 2^62
                lo = ((a + SPLIT // 2) % SPLIT) - SPLIT // 2
                hi = (a - lo) // SPLIT
                prod = (hi.astype(np.float64) @ bf).astype(np.int64) * SPLIT \
                    + (lo.astype(np.float64) @ bf).astype(np.int64)
                rows1 = (prod + GRID//2) // GRID
                check(int(np.abs(rows1).max(initial=0)) <= 3 * GRID // 2)
                if last:
                    check(rows1.shape[1] == 1)
                    check(int(rows1.max(initial=-1)) < limits[n])
                    continue
                keep = (rows1 * rows1).sum(axis=1) >= cuts[i + 1]
                k = int(keep.sum())
                out[w:w + k] = rows1[keep]
                w += k
        if last:
            return None
        kept = out[:w].copy()               # compact copy: the bound 2*len(rows) is not kept alive
        del out
        return kept

    def run(rows, i):
        while True:
            check(len(rows) <= CAP)
            nxt = expand(rows, i)
            i += 1
            if i == n or len(nxt) == 0:
                return
            if len(nxt) > CAP:
                for r0 in range(0, len(nxt), CAP // 2):
                    run(nxt[r0:r0 + CAP // 2], i)
                return
            rows = nxt

    run(np.full((1, 1), GRID, dtype=np.int32), 0)


def float_difference(future, current, extra):
    """Float approximations of the cores (for the proposals only)."""
    out = []
    for i, (x, y) in enumerate(zip(future, current)):
        a0, a1 = x.shape[1:]
        b0, b1 = y.shape[1:]
        z = np.zeros((2, a0 + b0 + 1, a1 + b1 + 1))
        z[:, :a0, :a1] = x
        z[:, a0:a0+b0, a1:a1+b1] = y
        z[:, -1, -1] = 1
        if i == 0:
            z = z[:, 0:1] - z[:, 1:2] + extra * z[:, 2:3]
        if i == len(future) - 1:
            z = z.sum(axis=2, keepdims=True)
        out.append(z)
    return out


def float_cores(t, lam, test, c):
    if test == 0:
        current = [t[0][0] @ t[1]] + t[2:]
        return float_difference(drop(t), current, float(-1 - c))
    y = birth(t)
    y[0] = -float(lam) * y[0]
    return float_difference(flips(t, float(lam), -float(lam)), y, float(lam - c))


def check_residual(t, N, lam, test, c):
    h = propose_bases(float_cores(t, lam, test, c))
    gfl = [np.rint(x * float(SCALE)) for x in h]
    del h
    check(len(gfl) == len(t) and gfl[-1].shape == (1, 1) and gfl[-1].item() == float(SCALE))
    check(gfl[0].shape == (1, 1) and gfl[0].item() > 0)
    z = []
    nxt = Big.from_float(gfl[0])
    for i, (m, den) in enumerate(exact_cores(N, lam, test, c)):
        cur, nxt = nxt, Big.from_float(gfl[i+1])
        z.append([x.astype(np.int32) for x in certify_core(gfl[i], cur, gfl[i+1], nxt, m, den)])
        del m
    cover_prefixes(z, Q(int(gfl[0].item()), SCALE), c)


def check_lower(lam, n):
    pot, center = propose_potential(n, float(lam))
    check(center < 0 and type(center) is Q)
    N = numerators(pot)
    t = [x * 2.0**-41 for x in N]          # exact values of the potential, as floats
    check(len(N) == n >= 4)
    k = 1
    for core in N:
        check(core.ndim == 3 and core.shape[:2] == (2, k))
        k = core.shape[2]
    check(k == 1)
    # Dry leading site, centered at center/3: proves D_0 < center/150.
    check_residual(t, N, lam, 0, center / 3)
    # Occupied leading site, centered at center: proves D_1 < center/50.
    check_residual(t, N, lam, 1, center)


# ----------------------------------------------------------------------------------------
# Everything below this line up to the driver is numerical search.
# These routines only propose the potential, the center and the bases for the verifier.

def propose_bases(mats):
    """Fit quadratic bounds to both continuations, working from the right (float cores)."""
    # Precondition using a Markov distribution on prefixes.
    f = [np.eye(1)]
    y0 = y1 = np.eye(1) * np.sqrt(0.5)
    for a0, a1 in mats[:-1]:
        def advance(x, u, v):
            stack = np.vstack((np.sqrt(u)*(y0 @ x), np.sqrt(v)*(y1 @ x)))
            return np.linalg.qr(stack, mode="r")
        y0, y1 = advance(a0, 1-MKA, 1-MKB), advance(a1, MKA, MKB)
        _, values, axes = np.linalg.svd(np.vstack([y0, y1]), full_matrices=True)
        values = np.pad(values, (0, len(axes) - len(values)))
        f.append(np.maximum(values, values[0]*1.e-8 + 1.e-16)[:, None] * axes)

    h = np.eye(1)
    out = [h]
    for i in reversed(range(len(mats))):
        x, y = f[i] @ (mats[i] @ h)
        a0, a1 = x @ x.T, y @ y.T
        lam, u = np.linalg.eigh(a1 - a0)
        upper = a0 + (u * np.maximum(lam, 0)) @ u.T
        upper += 1.e-6 * np.trace(upper) * np.eye(len(upper))
        h = np.linalg.solve(f[i], np.linalg.cholesky(upper))
        out.append(h)
    return out[::-1]


def total(*products):
    """Sum of equal-length matrix products by block direct sum."""
    ans = []
    for i, cores in enumerate(zip(*products)):
        if i == 0:
            z = np.concatenate(cores, axis=2)
        elif i == len(products[0]) - 1:
            z = np.concatenate(cores, axis=1)
        else:
            z = np.zeros((2, sum(x.shape[1] for x in cores), sum(x.shape[2] for x in cores)))
            j = k = 0
            for x in cores:
                a0, a1 = x.shape[1:]
                z[:, j:j+a0, k:k+a1] = x
                j += a0
                k += a1
        ans.append(z)
    return ans


weights = np.sqrt([1 - 0.25, 0.25])[:, None, None]


def compress(t, rank):
    """Tensor train rounding with Bernoulli weights, in place on the list t."""
    x = t
    for i in reversed(range(1, len(t))):
        l = x[i].shape[1]
        orth, tri = np.linalg.qr((x[i]*weights).transpose(0, 2, 1).reshape(-1, l))
        x[i] = orth.reshape(2, -1, orth.shape[1]).transpose(0, 2, 1) / weights
        x[i-1] = x[i-1] @ tri.T
    for i in range(len(t)-1):
        m = x[i].shape[2]
        u, s, v = np.linalg.svd((x[i]*weights).reshape(-1, m), full_matrices=False)
        r = min(rank, max(1, int(sum(s > 1.e-13))))
        x[i] = u[:, :r].reshape(2, -1, r) / weights
        x[i+1] = (s[:r, None]*v[:r]) @ x[i+1]
    return x


def scaled(t, factor):
    return [t[0] * factor] + t[1:]


def value(t, bias=1.):
    v = np.ones((1, 1))
    for block in t:
        x = block[1] if bias == 1. else ((1 - bias)*block[0] + bias*block[1])
        v = v @ x
    return v.item()


def iteration(t, old, lam, step, momentum):
    """Terms of the relaxed update. Only a proposal is computed here."""
    first = t[0]*np.array([1+momentum - 3*step, 1+momentum - lam*step])[:, None, None]
    wet = np.array([0., step]).reshape(2, 1, 1)
    dry = np.array([3*step, 0.]).reshape(2, 1, 1)
    reward = [np.array([-3*step, lam*step]).reshape(2, 1, 1)]
    reward += [np.ones((2, 1, 1))] * (len(t)-1)
    terms = [[first] + t[1:], scaled(old, -momentum),
             [wet] + flips(t, lam), [lam*wet] + birth(t), [dry] + drop(t), reward]
    reward[0] = reward[0] - sum(value(x) for x in terms)
    return terms


def sweep(terms, t, weights):
    """Compress a sum by projecting onto the preceding right bases,
    then orthonormalizing updated left bases.
    """
    cores = list(zip(*terms))
    right = np.eye(1)
    env = [np.eye(1)] * len(terms)
    suffix = [None] * len(t)
    for i in reversed(range(1, len(t))):
        x = t[i] @ right
        ortho, r = np.linalg.qr((x*weights).transpose(0, 2, 1).reshape(-1, x.shape[1]))
        right = r.T
        v = ortho.reshape(2, -1, ortho.shape[1]) * weights
        env = [((a @ b) @ v).sum(axis=0) for a, b in zip(cores[i], env)]
        suffix[i] = env
    left = [np.eye(1)] * len(terms)
    out = []
    for i in range(len(t)-1):
        m0 = [u @ x for u, x in zip(left, cores[i])]
        n = m0[0].shape[1]
        z = sum(u @ v for u, v in zip(m0, suffix[i+1]))
        ortho, _ = np.linalg.qr((z*weights).reshape(2*n, -1))
        u = ortho.reshape(2, n, ortho.shape[1])
        out.append(u / weights)
        z = (u*weights).transpose(0, 2, 1)
        left = [(z @ v).sum(axis=0) for v in m0]
    out.append(sum(u @ x for u, x in zip(left, cores[-1])))
    return out


# The flip term of the relaxed update is handled block by block in the sweeps (it is
# formed densely only for the periodic full compressions).  This changes floating-point
# rounding only; nothing in the search is used by the proof.

class Flips:
    def __init__(self, t, lam, dense_flips):
        self.t, self.lam = t, lam
        self.n = len(t)
        self._dense = dense_flips           # function computing the dense flips(t, lam)
        self._edge = {}                     # dense first and last cores, built lazily

    # dense cores of the full term [wet] + flips(t, lam) are needed only for compress steps
    def dense_list(self, wet):
        return [wet] + self._dense(self.t, self.lam)

    def edge(self, i):
        if i not in self._edge:
            if i == 1:
                tt = self.t
                first = tt[0][1]
                left = np.hstack([first, first, 0*first, tt[0][0] + (-1)*first])
                x = tt[1]
                m, n = x.shape[1:]
                y = np.zeros((2, 4*m, 4*n))
                y[:, :m, :n] = y[:, 3*m:, 3*n:] = x
                y[1, :m, n:2*n] = y[1, 2*m:3*m, 3*n:] = x[1]
                z = self.lam * (x[1] - x[0])
                y[0, :m, 2*n:3*n] = y[0, m:2*m, 3*n:] = z
                y[1, :m, 3*n:] = x[0] - x[1]
                if self.n - 1 == 1:
                    y[0, :m, 3*n:] = z
                    y = y[:, :, 3*n:]
                self._edge[i] = left @ y
            else:
                x = self.t[i]
                m, n = x.shape[1:]
                y = np.zeros((2, 4*m, 4*n))
                y[:, :m, :n] = y[:, 3*m:, 3*n:] = x
                y[1, :m, n:2*n] = y[1, 2*m:3*m, 3*n:] = x[1]
                z = self.lam * (x[1] - x[0])
                y[0, :m, 2*n:3*n] = y[0, m:2*m, 3*n:] = z
                y[1, :m, 3*n:] = x[0] - x[1]
                y[0, :m, 3*n:] = z
                self._edge[i] = y[:, :, 3*n:]
        return self._edge[i]

    def is_dense(self, i):
        return i <= 1 or i == self.n - 1

    def blocks(self, i):
        x = self.t[i]
        x0, x1 = x[0], x[1]
        return x0, x1, self.lam * (x1 - x0), x0 - x1

    def right_env(self, i, E, v):
        """sum_b (Y_i[b] @ E) @ v[b] for a middle core, E of shape (4n, rho), v (2, rho, q)."""
        x0, x1, z, d = self.blocks(i)
        n = x0.shape[1]
        E0, E1, E2, E3 = E[:n], E[n:2*n], E[2*n:3*n], E[3*n:]
        x0E3, x1E3 = x0 @ E3, x1 @ E3
        v0, v1 = v[0], v[1]
        P0 = (x0 @ E0 + z @ E2) @ v0 + (x1 @ (E0 + E1) + d @ E3) @ v1
        P1 = (z @ E3) @ v0
        P2 = x1E3 @ v1
        P3 = x0E3 @ v0 + x1E3 @ v1
        return np.vstack([P0, P1, P2, P3])

    def left_m0(self, i, L):
        """L @ Y_i[b] for both letters, L of shape (sigma, 4m): returns (2, sigma, 4n)."""
        x0, x1, z, d = self.blocks(i)
        m, n = x0.shape
        L0, L1, L2, L3 = L[:, :m], L[:, m:2*m], L[:, 2*m:3*m], L[:, 3*m:]
        s = L.shape[0]
        out = np.zeros((2, s, 4*n))
        out[0, :, :n] = L0 @ x0
        out[0, :, 2*n:3*n] = L0 @ z
        out[0, :, 3*n:] = L1 @ z + L3 @ x0
        q = L0 @ x1
        out[1, :, :n] = q
        out[1, :, n:2*n] = q
        out[1, :, 3*n:] = L0 @ d + (L2 + L3) @ x1
        return out

    def value_row(self, i, v):
        """v @ Y_i[1] for a middle core (letter 1 only), v of shape (1, 4m)."""
        x0, x1, z, d = self.blocks(i)
        m, n = x0.shape
        v0, v1, v2, v3 = v[:, :m], v[:, m:2*m], v[:, 2*m:3*m], v[:, 3*m:]
        q = v0 @ x1
        return np.hstack([q, q, np.zeros_like(q), v0 @ d + (v2 + v3) @ x1])


class FlipsTerm:
    def __init__(self, wet, F):
        self.wet, self.F = wet, F


def term_core(term, i):
    if isinstance(term, FlipsTerm):
        return term.wet if i == 0 else term.F.edge(i)
    return term[i]


def term_value(term):
    if not isinstance(term, FlipsTerm):
        return value(term)
    v = term.wet[1]
    n = term.F.n
    for i in range(1, n):
        v = v @ term.F.edge(i)[1] if term.F.is_dense(i) else term.F.value_row(i, v)
    return v.item()


def dense_terms(terms):
    return [t.F.dense_list(t.wet) if isinstance(t, FlipsTerm) else t for t in terms]


def iteration_fast(t, old, lam, step, momentum):
    first = t[0]*np.array([1+momentum - 3*step, 1+momentum - lam*step])[:, None, None]
    wet = np.array([0., step]).reshape(2, 1, 1)
    dry = np.array([3*step, 0.]).reshape(2, 1, 1)
    reward = [np.array([-3*step, lam*step]).reshape(2, 1, 1)]
    reward += [np.ones((2, 1, 1))] * (len(t)-1)
    terms = [[first] + t[1:], scaled(old, -momentum),
             FlipsTerm(wet, Flips(t, lam, flips)), [lam*wet] + birth(t), [dry] + drop(t), reward]
    reward[0] = reward[0] - sum(term_value(x) for x in terms)
    return terms


def sweep_fast(terms, t, weights):
    nT = len(terms)
    right = np.eye(1)
    env = [np.eye(1)] * nT
    suffix = [None] * len(t)
    for i in reversed(range(1, len(t))):
        x = t[i] @ right
        ortho, r = np.linalg.qr((x*weights).transpose(0, 2, 1).reshape(-1, x.shape[1]))
        right = r.T
        v = ortho.reshape(2, -1, ortho.shape[1]) * weights
        new = []
        for term, b in zip(terms, env):
            if isinstance(term, FlipsTerm) and not term.F.is_dense(i):
                new.append(term.F.right_env(i, b, v))
            else:
                a = term_core(term, i)
                new.append(((a @ b) @ v).sum(axis=0))
        env = new
        suffix[i] = env
    left = [np.eye(1)] * nT
    out = []
    for i in range(len(t)-1):
        m0 = []
        for term, u in zip(terms, left):
            if isinstance(term, FlipsTerm) and not term.F.is_dense(i):
                m0.append(term.F.left_m0(i, u))
            else:
                m0.append(u @ term_core(term, i))
        n = m0[0].shape[1]
        z = sum(u @ v for u, v in zip(m0, suffix[i+1]))
        ortho, _ = np.linalg.qr((z*weights).reshape(2*n, -1))
        u = ortho.reshape(2, n, ortho.shape[1])
        out.append(u / weights)
        z = (u*weights).transpose(0, 2, 1)
        left = [(z @ v).sum(axis=0) for v in m0]
    out.append(sum(u @ term_core(term, len(t)-1) for u, term in zip(left, terms)))
    return out


def flips_dense_core(term, i):
    """Dense core i of [wet] + flips(t, lam) (as in flips), formed on demand."""
    if i == 0:
        return term.wet
    if term.F.is_dense(i):
        return term.F.edge(i)
    x0, x1, z, d = term.F.blocks(i)
    m, n = x0.shape
    y = np.zeros((2, 4*m, 4*n))
    y[:, :m, :n] = y[:, 3*m:, 3*n:] = term.F.t[i]
    y[1, :m, n:2*n] = y[1, 2*m:3*m, 3*n:] = x1
    y[0, :m, 2*n:3*n] = y[0, m:2*m, 3*n:] = z
    y[1, :m, 3*n:] = d
    return y


def total_terms(terms):
    """total(*dense_terms(terms)) without keeping a dense copy of the flip term."""
    n = len(terms[0]) if not isinstance(terms[0], FlipsTerm) else terms[0].F.n
    ans = []
    for i in range(n):
        cores = [flips_dense_core(t, i) if isinstance(t, FlipsTerm) else t[i] for t in terms]
        if i == 0:
            z = np.concatenate(cores, axis=2)
        elif i == n - 1:
            z = np.concatenate(cores, axis=1)
        else:
            z = np.zeros((2, sum(x.shape[1] for x in cores), sum(x.shape[2] for x in cores)))
            j = k = 0
            for x in cores:
                a0, a1 = x.shape[1:]
                z[:, j:j+a0, k:k+a1] = x
                j += a0
                k += a1
        ans.append(z)
        del cores
    return ans


def propose_potential(n, lam):
    # Begin with minus the number of initial vacant sites.
    block = np.array([[[1., 0.], [-1., 1.]], [[1., 0.], [0., 0.]]])
    t = [block[:, 1:]] + [block]*(n-2) + [block[:, :, :1]]
    stages = [(19, 884, 0),
              (23, 450, 0.82),
              (27, 398, 1.04),
              (32, 380, 1.15),
              (39, 312, 1.16),
              (88, 500, 0)]
    for rank, count, factor in stages:
        start = old = t
        for i in range(1, count+1):
            terms = iteration_fast(t, old, lam, 0.0175, 0.715)
            # Full roundings at the listed steps; in the last stage only at its first step
            # (later ones would materialize rank 8r+1 cores and do not improve the proposal).
            if (i == 1) if rank == stages[-1][0] else (i in (1, 4, 12, 30, 70) or i % 180 == 0):
                tt = total_terms(terms)
                del terms
                u = compress(tt, rank)
                del tt
            else:
                u = sweep_fast(terms, t, weights)
                del terms
            old, t = t, u
        if factor:
            t = compress(total(scaled(t, 1+factor), scaled(start, -factor)), rank)
    # Choose the center from an approximate average drift.
    x = [t[0][0] @ t[1]] + t[2:]
    mu0 = 3 * (value(drop(t), .35) - value(x, .35) - 1)
    mu1 = value(flips(t, lam, -lam), .35) + lam * (1 + value(birth(t), .35))
    return t, Q(round((.65*mu0 + .35*mu1) * 10**7), 10**7)




if __name__ == "__main__":
    check_lower(RATE, N_SITES)
    print(json.dumps({"interval": [str(RATE), "1.942"]}))
