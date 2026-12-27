#!/usr/bin/env python3
"""Certified upper bound for the configuration constant w of cubic ice (ice rule on the diamond lattice).

    w^40 <= rho(T^4),   T = transfer matrix of one slice (10 vertices) of a ring with 5 lanes and a cut of 35 bonds,

restricted to 17 forward arrows on the cut and to vectors invariant under a dihedral group of order 10.
With L = 2^-24 T^4 and R = U^40 2^-24 the certificate is a sign test: for a stored positive vector x
every coordinate of L^h (R x - L x) is shown to be nonnegative for some h.  README.md has the proofs.
Python 3 with NumPy; about 1.5 GB of memory; no input, no network, no randomness.
"""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import json, sys, time
from fractions import Fraction
from math import comb
import numpy as np

np.seterr(all="ignore")
T0 = time.time()
f32 = np.float32
UPPER = "1.50984"                                        # the upper endpoint
U = Fraction(UPPER)
SHIFTS = (0, 0, -0.05, -0.1, -0.15, -0.15, -0.15, -0.15)  # power iteration with L - shift, one pass per entry
FLUX = 17


def log(*a):
    print("[%6.1f s]" % (time.time() - T0), *a, file=sys.stderr, flush=True)


def require(ok, what):
    if not ok:
        raise SystemExit("CHECK FAILED: " + what)


# ---------------------------------------------------------------- one slice of the ring (README, Section 3)
def bit(word, lane):
    return (word >> (lane % 5)) & 1


def slice_matrix():
    """M[p' + 32 q', p + 32 q] = number of arrow choices x, z on the ten bonds inside a slice."""
    M = np.zeros((1024, 1024), np.int64)
    for p in range(32):
        for q in range(32):
            for x in range(32):
                for z in range(32):
                    qn = pn = 0
                    for a in range(5):
                        s = 1 + bit(p, a) - bit(x, a) - bit(z, a)            # rule at the A site of lane a
                        t = bit(q, a) + bit(x, a - 2) + bit(z, a - 3) - 1    # rule at the C site of lane a
                        if s not in (0, 1) or t not in (0, 1):
                            break
                        qn |= s << a
                        pn |= t << a
                    else:
                        M[pn + 32 * qn, p + 32 * q] += 1
    return M


M = slice_matrix()
PC = np.array([bin(i).count("1") for i in range(1 << 15)])
W5 = [np.flatnonzero(PC[:32] == w) for w in range(6)]
W10 = [np.flatnonzero(PC[:1024] == w) for w in range(11)]
C5 = [len(v) for v in W5]
C10 = [len(v) for v in W10]
POS10 = np.zeros(1024, np.int64)                         # position of a 10-bit word inside its weight class
for v in W10:
    POS10[v] = np.arange(len(v))
c15 = lambda f: comb(15, f) if 0 <= f <= 15 else 0
require(M[PC[:1024][:, None] != PC[:1024][None, :]].sum() == 0, "a slice conserves the number of arrows")
MF = [(M[np.ix_(v, v)] / 64.0).astype(f32) for v in W10]  # entries 0, 1/64, 2/64 are exact
require(set(np.unique(M)) <= {0, 1, 2}, "slice matrix entries")
TERMS = int((M > 0).sum(1).max())                        # nonzero terms in a row

# ---------------------------------------------------------------- 15-bit words  a + 32 b + 1024 q
WORD = np.arange(1 << 15)
Wa, Wb, Wq = WORD & 31, (WORD >> 5) & 31, WORD >> 10
RANK_A = np.zeros(1 << 15, np.int64)                     # order A: by b, then by the 10-bit word (a, q)
RANK_B = np.zeros(1 << 15, np.int64)                     # order B: by a, then by the 10-bit word (b, q)
LIST_A, LIST_B, SEG = [], [], []
for f in range(16):
    start, seg, o = np.zeros(32, np.int64), [], 0
    for wb in range(6):
        if 0 <= f - wb <= 10:
            seg.append((o, f - wb, C5[wb], C10[f - wb]))
            for b in W5[wb]:
                start[b] = o
                o += C10[f - wb]
    require(o == c15(f), "segment sizes")
    SEG.append(seg)
    s = np.flatnonzero(PC == f)
    RANK_A[s] = start[Wb[s]] + POS10[Wa[s] + 32 * Wq[s]]
    RANK_B[s] = start[Wa[s]] + POS10[Wb[s] + 32 * Wq[s]]
    la, lb = np.full(len(s), -1), np.full(len(s), -1)
    la[RANK_A[s]] = s
    lb[RANK_B[s]] = s
    require(la.min() >= 0 and lb.min() >= 0, "orders are bijections")
    LIST_A.append(la)
    LIST_B.append(lb)
A_TO_B = [RANK_A[LIST_B[f]] for f in range(16)]

# ---------------------------------------------------------------- the dihedral group: lane a -> e a + r (mod 5)
GROUP = [(e, r) for e in (1, -1) for r in range(5)]
ACT5 = np.array([[sum(bit(p, a) << ((e * a + r) % 5) for a in range(5)) for p in range(32)] for e, r in GROUP])
_w = np.arange(1024)
ACT10 = ACT5[:, _w & 31] + 32 * ACT5[:, _w >> 5]
for g in range(10):
    require((M[np.ix_(ACT10[g], ACT10[g])] == M).all(), "the slice matrix commutes with the group")
TO_REP = ACT10.min(0)                                    # representative of the orbit of a pair of words
BY = ACT10.argmin(0)                                     # a fixed group element that leads there
REPS = np.unique(TO_REP)
NR = len(REPS)
REP_NO = np.searchsorted(REPS, TO_REP)
require((ACT10[BY, _w] == TO_REP).all() and (BY[REPS] == 0).all(), "orbit tables")
STAB = [[g for g in range(1, 10) if ACT10[g][x] == x] for x in REPS]
COL = [[POS10[ACT10[g][W10[w]]] for w in range(11)] for g in range(10)]    # column of g Y for the column of Y

# ---------------------------------------------------------------- storage: for w = |Y| a byte array [rows, C10[w]]
BASE, NROW, BROW = [], [], []
for w in range(11):
    n = [c15(FLUX - w - PC[x]) for x in REPS]
    BASE.append(np.concatenate([[0], np.cumsum(n)]))
    NROW.append(sum(n))
    BROW.append(np.concatenate([32 * i + (LIST_B[FLUX - w - PC[x]] >> 10) for i, x in enumerate(REPS) if n[i]]))
ENTRIES = sum(r * c for r, c in zip(NROW, C10))


class Vector:
    """entry = beta[(rep, q), Y] * (lo[row] + step[row] * code), evaluated in binary32 in exactly this order"""

    def __init__(self):
        self.code = [np.zeros((NROW[w], C10[w]), np.uint8) for w in range(11)]
        self.lo = [np.ones(NROW[w], f32) for w in range(11)]
        self.step = [np.zeros(NROW[w], f32) for w in range(11)]


BETA = [np.ones((32 * NR, C10[w]), f32) for w in range(11)]

GATHER = []                                              # rows (X, q) of order A, split by the group element of X
for f in range(16):
    X, q = LIST_A[f] & 1023, LIST_A[f] >> 10
    GATHER.append([(g, I, REP_NO[X[I]], ACT5[g][q[I]]) for g in range(10) for I in [np.flatnonzero(BY[X] == g)] if len(I)])
TURN = {(wx, wq): (RANK_B[W10[wx][None, :] + 1024 * W5[wq][:, None]], RANK_A[W10[wx][None, :] + 1024 * W5[wq][:, None]])
        for wx in range(11) for wq in range(6)}


def decode(v, w, rows, beta):
    z = v.code[w].take(rows, axis=0).astype(f32)
    z *= v.step[w][rows][:, None]
    z += v.lo[w][rows][:, None]
    z *= beta[w].take(BROW[w][rows], axis=0)
    return z


def double_step(z, f):
    """the slice matrix on (a, q), then on (b, q); rows arrive in order A and leave in order B"""
    nc, out = z.shape[1], np.empty_like(z)
    for turn in (0, 1):
        for o, g, n5, n10 in SEG[f]:
            np.matmul(MF[g], z[o:o + n5 * n10].reshape(n5, n10, nc), out=out[o:o + n5 * n10].reshape(n5, n10, nc))
        if turn == 0:
            np.take(out, A_TO_B[f], axis=0, out=z)
    return out


def image(v, beta, i):
    """L v on the block with passing pair REPS[i]: list over w of arrays [(Z', q') in order B, Y' of weight w]"""
    rho = REPS[i]
    k = FLUX - PC[rho]
    Z = [None] * 11
    for w in range(11):                                  # rows (X, q), columns Y
        if c15(k - w):
            z = np.empty((c15(k - w), C10[w]), f32)
            for g, I, rep, gq in GATHER[k - w]:
                y = decode(v, w, BASE[w][rep] + RANK_B[ACT10[g][rho] + 1024 * gq], beta)
                z[I] = y if g == 0 else y[:, COL[g][w]]
            Z[w] = double_step(z, k - w)                 # rows (X', q'), order B
    D = [None] * 11
    for wx in range(11):                                 # rows (Y, q'), columns X'
        if c15(k - wx):
            d = np.empty((c15(k - wx), C10[wx]), f32)
            for wy in range(11):
                wq = k - wx - wy
                if 0 <= wq <= 5:
                    d[TURN[wy, wq][1]] = Z[wy][TURN[wx, wq][0]].transpose(0, 2, 1)
            D[wx] = double_step(d, k - wx)
    return D


def lowest(d, i, f, w):
    """minimum over the stabiliser of the passing pair (makes a block exactly invariant)"""
    out = d
    for g in STAB[i]:
        lb = LIST_B[f]
        out = np.minimum(out, d.take(RANK_B[ACT10[g][lb & 1023] + 1024 * ACT5[g][lb >> 10]], axis=0)[:, COL[g][w]])
    return out


def blocks(i):
    for w in range(11):
        f = FLUX - w - PC[REPS[i]]
        if c15(f):
            yield w, f, slice(BASE[w][i], BASE[w][i + 1])


ONEHOT = []
for f in range(16):
    h = (np.arange(32)[:, None] == (LIST_B[f] >> 10)[None, :]).astype(f32)
    ONEHOT.append(h / np.maximum(h.sum(1, keepdims=True), 1))


def iterate(v, beta, out, new_beta, shift):
    """out ~ (L - shift) v, not rigorous; with new_beta the column factors are fitted again"""
    nb = [np.ones_like(b) for b in beta] if new_beta else beta
    for i in range(NR):
        D = image(v, beta, i)
        for w, f, rows in blocks(i):
            d = D[w]
            if shift:
                d -= f32(shift) * decode(v, w, np.arange(rows.start, rows.stop), beta)
            d = lowest(d, i, f, w)
            if new_beta:
                b = ONEHOT[f] @ (d / d.mean(1, keepdims=True))
                b[b == 0] = 1
                c = b
                for g in STAB[i]:
                    c = np.minimum(c, b[ACT5[g]][:, COL[g][w]])
                nb[w][32 * i:32 * i + 32] = c
            d /= nb[w][BROW[w][rows]]
            lo, hi = d.min(1), d.max(1)
            st = (hi - lo) / f32(255)
            out.lo[w][rows], out.step[w][rows] = lo, st
            d -= lo[:, None]
            d *= (1 / np.maximum(st, f32(1e-30)))[:, None]
            d += f32(0.5)
            out.code[w][rows] = np.minimum(d, 255).astype(np.uint8)
    return nb


def store_below(out, e, i, w, f, rows):
    """store a vector that is <= e in every coordinate and exactly invariant; returns the stored values"""
    y = e / BETA[w][BROW[w][rows]]
    lo, hi = y.min(1), y.max(1)
    span = hi - lo
    lo = lo - span * f32(2.0 ** -10) - np.abs(lo) * f32(2.0 ** -20)
    st = span * f32((1 + 2.0 ** -8) / 255)
    y -= lo[:, None]
    y *= (f32(1 - 2.0 ** -12) / np.maximum(st, f32(1e-30)))[:, None]
    out.code[w][rows] = np.clip(y, 0, 255).astype(np.uint8)
    out.lo[w][rows], out.step[w][rows] = lo, st
    m = decode(out, w, np.arange(rows.start, rows.stop), BETA)
    require(bool((m <= e).all()), "rounding goes down")
    require(invariant(m, i, f, w), "stored vector is invariant")
    return m


def invariant(m, i, f, w):
    return not STAB[i] or bool((lowest(m, i, f, w) == m).all())


if __name__ == "__main__":
    log("states in sector %d: %d, stored entries %d in %d blocks, at most %d terms per row"
        % (FLUX, comb(35, FLUX), ENTRIES, NR, TERMS))
    v, u = Vector(), Vector()
    for n, shift in enumerate(SHIFTS):
        BETA = iterate(v, BETA, u, n < 4, shift)
        v, u = u, v
        log("iteration", n + 1)

    # ------------------------------------------------------------ constants of the certificate (README, Section 5)
    H = 5                                                # at most this many applications of L to the defect
    ETA = Fraction(1, 64)                                # |m| <= ETA x is checked for every stored defect m
    EPS = Fraction(4 * TERMS + 1, 2 ** 24)               # relative error of image() for a nonnegative vector
    require((1 + Fraction(1, 2 ** 24)) ** (4 * TERMS) - 1 <= EPS, "accumulated rounding")
    KAPPA = EPS * ETA * sum(Fraction(6, 5) ** n for n in range(H))
    R = U ** 40 / 2 ** 24
    RX = np.nextafter(f32(float((R - KAPPA) / (1 + Fraction(3, 2 ** 24)))), f32(0))
    ED = np.nextafter(f32(float((1 + Fraction(4, 2 ** 24)) / (1 - EPS))), f32(2))
    require(Fraction(float(RX)) * (1 + Fraction(3, 2 ** 24)) <= R - KAPPA, "constant RX")
    require(Fraction(float(ED)) * (1 - Fraction(3, 2 ** 24)) * (1 - EPS) >= 1, "constant ED")
    TEST = f32(0.99 * float(ETA))

    # first defect:  m <= (R - KAPPA) x - L x
    top, low, ray, size = 0.0, 9.0, [0.0, 0.0], 0.0
    for b in BETA:
        require(bool((b > 2.0 ** -20).all() and (b < 2.0 ** 20).all()), "size of the column factors")
    XLOW = [None] * 11                                   # lower bounds for x / beta on every row
    for w in range(11):
        lo, st = v.lo[w], v.step[w]
        require(bool((lo > 2.0 ** -20).all() and (st >= 0).all() and (lo + 256 * st < 2.0 ** 20).all()), "x is positive")
        XLOW[w] = lo.copy()
    for i in range(NR):
        D = image(v, BETA, i)
        for w, f, rows in blocks(i):
            x = decode(v, w, np.arange(rows.start, rows.stop), BETA)
            require(invariant(x, i, f, w), "x is invariant")
            require(bool((D[w] >= f32(0.84) * x).all()), "L x >= 5/6 x")
            q = D[w] / x
            top, low = max(top, float(q.max())), min(low, float(q.min()))
            ray[0] += float((x.astype(np.float64) * D[w]).sum())
            ray[1] += float((x.astype(np.float64) ** 2).sum())
            m = np.abs(store_below(u, lowest(RX * x - ED * D[w], i, f, w), i, w, f, rows))
            size = max(size, float((m / x).max()))
            require(bool((m <= TEST * x).all()), "size of the first defect")
    log("L x / x lies in [%.8f, %.8f] (upper bound without the defect test: w <= %.7f); mean value w = %.8f; |m| <= %.5f x"
        % (low, top, (top * 2 ** 24) ** 0.025, (ray[0] / ray[1] * 2 ** 24) ** 0.025, size))

    # next defects:  m' <= computed L m, until a computed L m has no negative coordinate
    for h in range(1, H + 1):
        worst, size = 9.0, 0.0
        for i in range(NR):
            D = image(u, BETA, i)
            for w, f, rows in blocks(i):
                e = lowest(D[w], i, f, w)
                worst = min(worst, float(e.min()))
                store_below(v, e, i, w, f, rows)
        log("application %d of L: smallest coordinate %.3e" % (h, worst))
        if worst >= 0:
            break
        for w in range(11):
            m = np.maximum(np.abs(v.lo[w]), np.abs(v.lo[w] + 256 * v.step[w]))
            size = max(size, float((m / XLOW[w]).max()))
        require(size <= 0.98 * float(ETA), "size of the next defect")
        u, v = v, u
    require(worst >= 0, "a power of L makes R x - L x nonnegative")
    log("certified: w^40 <= rho(T^4) <= %s^40" % UPPER)
    print(json.dumps({"interval": ["1.5", UPPER]}))
