"""Rigorous enclosure of the topological entropy h of the Henon map H(x,y) = (1 + y - 7/5 x^2, 3/10 x) on its set K of
bounded orbits. The last line printed is {"interval": [lower, upper]}; this program proves both ends. README.md has the proofs:
its part U and part L correspond to the two parts below, which share no code. main() at the end runs part L, then part U.

Part U, upper bound h <= u (README part U, sections U1-U6)
  1. h <= limsup (1/n) log #Fix(H^n)                                   (Katok's horseshoe theorem for surfaces; U1)
  2. Code orbits x_{k+1} = 1 - a x_k^2 + b x_{k-1} by three cells L, C, R; list every word of length m that interval
     arithmetic cannot exclude. These words are the states of a finite graph; every periodic orbit is a closed path (U2).
  2b. Near the fold, split each state by the longer words (windows) around it, enclose x_now again for every window and drop
     the windows that no orbit has. The lengths differ from word to word: a loop estimates how much of the weight of a word
     belongs to no orbit and lengthens the words where this matters. Every periodic orbit still follows a closed path of the
     new graph, whatever lengths the loop chooses (U5).
  3. Multiplicity lemma: mark some states critical. If the inequalities checked in verify() hold, at most
     2^(number of critical states on the path) real periodic orbits follow one and the same closed path (U3, U4).
  4. Hence h <= log rho(A), A = adjacency matrix of the new graph with weight 2 on critical states; rho(A) is bounded with
     an integer vector x > 0 and A x <= lambda x (Collatz-Wielandt).
  Rounding: IEEE double precision with outward padding (up(), inv(), PAD; U6), exact integers in step 4, an mpmath interval for
  the logarithm. The search for slopes, radii, critical states and the choice of the window lengths in step 2b need no rigour:
  verify() checks the slopes, radii and critical states, and any window lengths are allowed.

Part L, lower bound h >= l (README part L, sections L1-L4), in lower_bound()
  Covering relations of h-sets (Zgliczynski-Gidea) along the shift of a symbolic coding by a partition curve. Every closed walk
  of verified coverings gives a periodic point with the current symbols of the walk, because every h-set lies strictly on the
  side of the curve given by its symbol. Several h-sets may carry the same word, but from every h-set there is at most one edge
  for each appended symbol, so at most M closed walks (M = number of h-sets) have the same current symbols, and points with
  different current symbols are separated; so h >= log rho(A) for the 0-1 matrix A of verified coverings. The h-sets are
  not stored: Part 2 of lower_bound() rebuilds them by a deterministic non-rigorous search, and Part 3 verifies whatever Part 2
  built, with interval arithmetic (np.nextafter after every operation), exact integers and an mpmath interval for the logarithm.

Adapted by magnusbjorklof under Apache-2.0 from detochenko #314132
at 78c1b61e9ff6461e9badff3855b653d2fc48e825, based on the methods and proof
of vladimir23904-afk #307077 (004b8da9) and the earlier cells of detochenko.
New in part U: project orbit tails to a quadratic, intersect overlapping
word boxes, keep longer contexts near the fold, and refine extreme pieces.
Part L is the prior covering proof and program.

This version (detochenko, PR 314132) started from magnusbjorklof's program of PR 324848 (commit 40aaee2a, Apache-2.0); lemmas 1
and 2, the quadratic test and window_box() of part U are the ones of that program. Part L builds its h-sets from words of length
27 (8 past symbols, 18 future) on 262144 orbits of 700 steps (#324848: 25, 9 + 15, 65536 orbits of 600 steps), and wherever a
transition between two of these sets fails it adds tailored copies of the target (tailored_copies(); Cameron-Lyons, PR 332512,
used longer words and right-resolving copies and credits the idea to RickyDash, desk note 2902739; the code here is new).
Changes in part U: step 2b chooses the window lengths word by word (class Windows, branch_shares(), refine(); new code) instead of
two fixed pairs of lengths (3 past / 8 future and 4 / 10 in #324848); x_now is cut into pieces down to width 1e-6 in at most 26
rounds (was 3e-6 in 16; tanaeem-moosa, PR 327094, used 5e-7 in 22) and only for the words where a branch of the quadratic test
meets an end of its cell; the slopes mu of lemma 1 may be as large as 1.2 (was 0.35). For running time: propagate() works in place
and Certificate keeps its edges sorted (both give the same numbers), the non-rigorous search reuses the bounds and slopes of the
previous round and recomputes only the states that still change, and radius() forms the integer vector A x with NumPy int64
(exact; the comparison A x <= lambda x is still done in Python integers).
"""
import json
import sys
import time
from fractions import Fraction

import numpy as np
from mpmath import iv, mp

a, b = 1.4, 0.3                       # rounded; the exact 7/5 and 3/10 differ by less than 2e-16
M = 10 / 7 + 1e-12                    # |x| <= 10/7 on K
PAD = 1e-12
PAST, FUTURE = 4, 16                  # a state is a word of PAST + 1 + FUTURE symbols; "now" is position PAST
CELLS = ((0.0105, 0.035), (0.0, 0.035), (-0.095, 0.04))   # (centre, half-width) of the cell C after L, C, R
DEPTH, TOL = 26, 0.000001              # refinement near the fold: bisection depth, piece width
NEAR = (-0.18, 0.12)                  # centres of the refinement: states whose interval meets this range
WBLOCK = 4000                          # rows per call of window_box(); rows are independent, so this only bounds memory
BLOCK = 8192                          # source words per block in extend(); rows are independent, so this only bounds memory
T0 = time.time()


def log(*args):
    print("[%6.1f s]" % (time.time() - T0), *args, flush=True)


def up(x):
    """an upper bound for a non-negative quantity whose computed value is x"""
    return x * (1 + 1e-9) + 1e-13


def inv(lo, hi):
    """(l, h, ok): where ok, 1/y lies in [l, h] for all real y in [lo, hi] (lo, hi known up to 1e-13); ok is False where the
    interval comes closer than 1e-4 to zero. For a complex disc with real diameter [lo, hi], 1/disc is then the disc with real
    diameter [l, h]."""
    lo, hi = lo - PAD, hi + PAD
    ok = (lo > 1e-4) | (hi < -1e-4)
    return 1 / np.where(ok, hi, 1.0), 1 / np.where(ok, lo, 1.0), ok


def dist(l, h, mu):
    """upper bound of |z - mu| for z in [l, h], or in the disc with real diameter [l, h]"""
    return up(np.maximum(np.abs(l - mu), np.abs(h - mu)))


# ---------------------------------------------------------------------------------------------------------------------
# Step 2: words and interval enclosures. W[i] is a word (0,1,2 = L,C,R); the orbit points x_j, j = 0..n-1, of every orbit
# with this word satisfy lo[i,j] <= x_j <= hi[i,j].

CELL = np.zeros((4, 3, 2))            # CELL[previous symbol][symbol]; previous symbol 3 = unknown (hull of the three cases)
for _p in range(3):
    _c, _d = CELLS[_p]
    CELL[_p] = [(-M, _c - _d), (_c - _d, _c + _d), (_c + _d, M)]
CELL[3, :, 0], CELL[3, :, 1] = CELL[:3, :, 0].min(0), CELL[:3, :, 1].max(0)


def propagate(W, lo, hi, sweeps):
    """interval constraint propagation with x_i^2 = (1 + b x_{i-1} - x_{i+1})/a and x_i = 1 - a x_{i-1}^2 + b x_{i-2}.
    The operations of #324848's propagate() in the same order, on preallocated work arrays (same numbers); the comments give
    the original expressions."""
    n = lo.shape[1]
    lo, hi = np.array(lo, order='F'), np.array(hi, order='F')            # private column-major copies
    for _ in range(sweeps):
        lo, hi = np.asfortranarray(lo), np.asfortranarray(hi)
        R = len(lo)
        alive = np.ones(R, bool)
        q0, q1, t1, t2, t3 = (np.empty(R) for _ in range(5))
        m1, m2 = np.empty(R, bool), np.empty(R, bool)
        for i in list(range(n)) + list(range(n - 2, -1, -1)):
            l, h = lo[:, i], hi[:, i]                                     # views, updated in place
            if i > 0:
                pl, ph = lo[:, i - 1], hi[:, i - 1]
            if i < n - 1:
                nl, nh = lo[:, i + 1], hi[:, i + 1]
            # q0 = (1 + b * pl - nh) / a - PAD ;  q1 = (1 + b * ph - nl) / a + PAD
            if i > 0:
                np.multiply(pl, b, out=q0)
                q0 += 1
                np.multiply(ph, b, out=q1)
                q1 += 1
            else:
                q0.fill(1 + b * -M)
                q1.fill(1 + b * M)
            if i < n - 1:
                q0 -= nh
                q1 -= nl
            else:
                q0 -= M
                q1 -= -M
            q0 /= a
            q0 -= PAD
            q1 /= a
            q1 += PAD
            np.greater_equal(q1, 0, out=m1)
            alive &= m1
            # big = sqrt(max(q1, 0)) + PAD ; small = max(sqrt(max(q0, 0)) - PAD, 0)
            np.maximum(q1, 0, out=t1)
            np.sqrt(t1, out=t1)
            t1 += PAD
            np.maximum(q0, 0, out=t2)
            np.sqrt(t2, out=t2)
            t2 -= PAD
            np.maximum(t2, 0, out=t2)
            np.negative(t1, out=t3)
            np.maximum(l, t3, out=l)                                      # l = max(l, -big)
            np.minimum(h, t1, out=h)                                      # h = min(h, big)
            np.negative(t2, out=t3)                                       # -small
            np.greater(l, t3, out=m1)
            np.less(h, t2, out=m2)
            np.maximum(l, t2, out=l, where=m1)                            # l = where(l > -small, max(l, small), l)
            np.minimum(h, t3, out=h, where=m2)                            # h = where(h < small, min(h, -small), h)
            if i > 0:
                np.multiply(pl, pl, out=t1)
                np.multiply(ph, ph, out=t2)
                np.maximum(t1, t2, out=q1)                                # s1
                np.minimum(t1, t2, out=q0)                                # s0 before the zero case
                np.less_equal(pl, 0, out=m1)
                np.greater_equal(ph, 0, out=m2)
                m1 &= m2
                q0[m1] = 0
                # l = max(l, 1 - a * s1 + b * ppl - PAD) ; h = min(h, 1 - a * s0 + b * pph + PAD)
                q1 *= a
                np.subtract(1, q1, out=q1)
                q0 *= a
                np.subtract(1, q0, out=q0)
                if i > 1:
                    np.multiply(lo[:, i - 2], b, out=t1)
                    q1 += t1
                    np.multiply(hi[:, i - 2], b, out=t1)
                    q0 += t1
                else:
                    q1 += b * -M
                    q0 += b * M
                q1 -= PAD
                q0 += PAD
                np.maximum(l, q1, out=l)
                np.minimum(h, q0, out=h)
            np.less_equal(l, h, out=m1)
            alive &= m1
        W, lo, hi = W[alive], lo[alive], hi[alive]
    return W, lo, hi


def eliminate(W, lo, hi, rounds=2, sweeps=4):
    """README section 3 (lemma 1) applied to V = x - c, c an approximate orbit with residual e: |V_k| <= v_k. Rows = positions."""
    n = lo.shape[1]
    if n < 4:
        return W, lo, hi
    L, H = lo.T.copy(), hi.T.copy()
    alive = np.ones(L.shape[1], bool)
    for _ in range(rounds):
        c = (L + H) / 2                                                       # centre: Newton steps, no rigour needed
        for _ in range(4):
            d, y, x = np.ones_like(c), np.zeros_like(c), np.zeros_like(c)
            r = 1 - a * c[1:-1] ** 2 + b * c[:-2] - c[2:]
            for k in range(1, n - 1):
                d[k] = 2 * a * c[k] + (b / d[k - 1] if k > 1 else 0)
                d[k] = np.where(np.abs(d[k]) < 0.02, 0.02, d[k])
                y[k] = r[k - 1] + (b * y[k - 1] / d[k - 1] if k > 1 else 0)
            for k in range(n - 2, 0, -1):
                x[k] = (y[k] - x[k + 1]) / d[k]
            c = np.clip(c + np.clip(x, -0.1, 0.1), L, H)
        e = np.zeros_like(c)
        e[1:-1] = up(np.abs(1 - a * c[1:-1] ** 2 + b * c[:-2] - c[2:]))       # |residual|
        v = up(np.maximum(H - c, c - L))
        A0, A1 = a * (L + c), a * (H + c)                                     # range of 2a mid_k, mid_k = (x_k + c_k)/2
        mu, s = np.zeros_like(c), np.zeros_like(c)                            # slopes: any values are allowed
        G, R = [None] * n, [None] * n
        for k in range(n - 2, 0, -1):
            G[k] = l, h, ok = inv(A0[k] + mu[k], A1[k] + mu[k])
            mu[k - 1] = np.where(ok & (np.maximum(np.abs(l), np.abs(h)) * b < 0.35), b * (l + h) / 2, 0)
        for k in range(1, n - 1):
            R[k] = l, h, ok = inv(A0[k] - b * s[k], A1[k] - b * s[k])
            s[k + 1] = np.where(ok & (np.maximum(np.abs(l), np.abs(h)) < 1.2), -(l + h) / 2, 0)
        tau, sig = np.zeros_like(c), np.zeros_like(c)
        tau[:-1] = up(v[1:] + np.abs(mu[:-1]) * v[:-1])
        sig[1:] = up(v[:-1] + np.abs(s[1:]) * v[1:])
        d0, d1 = A0 + mu - b * s - PAD, A1 + mu - b * s + PAD
        dm = np.maximum(d0, -d1)                                              # |2a mid + mu - b s| >= dm
        for _ in range(sweeps):
            for k in range(n - 3, 0, -1):
                l, h, ok = G[k + 1]
                t = up(dist(b * l, b * h, mu[k]) * v[k] + (tau[k + 1] + e[k + 1]) * dist(l, h, 0))
                tau[k] = np.minimum(tau[k], np.where(ok, t, np.inf))
            for k in range(2, n - 1):
                l, h, ok = R[k - 1]
                t = up(dist(-h, -l, s[k]) * v[k] + (b * sig[k - 1] + e[k - 1]) * dist(l, h, 0))
                sig[k] = np.minimum(sig[k], np.where(ok, t, np.inf))
            for k in range(1, n - 1):
                ok = dm[k] > 1e-4
                t = up((tau[k] + b * sig[k] + e[k]) / np.where(ok, dm[k], 1))
                v[k] = np.minimum(v[k], np.where(ok, t, np.inf))
        L, H = np.maximum(L, c - v - PAD), np.minimum(H, c + v + PAD)
        bad = (L > H).any(0)                                                  # no orbit has this word
        alive &= ~bad
        L, H = np.where(bad, 0, L), np.where(bad, 1, H)
    return W[alive], L.T[alive].copy(), H.T[alive].copy()


def bisect(W, lo, hi, tol=0.06, rounds=3, parts=4):
    """cut the widest interval of a word into parts, contract each part, and take the hull of what is left"""
    n = lo.shape[1]
    if n < 7:
        return W, lo, hi
    for _ in range(rounds):
        width = (hi - lo)[:, 1:(n - 4 if n > 8 else n - 2)]
        rows = np.flatnonzero(width.max(1) > tol)
        if len(rows) == 0:
            break
        tag, col, f = np.repeat(rows, parts), np.repeat(width[rows].argmax(1) + 1, parts), np.tile(np.arange(parts), len(rows))
        l, h, r = lo[tag].copy(), hi[tag].copy(), np.arange(len(tag))
        l0, h0 = l[r, col].copy(), h[r, col].copy()
        l[r, col] = np.where(f == 0, l0, l0 + f * ((h0 - l0) / parts))
        h[r, col] = np.where(f == parts - 1, h0, l0 + (f + 1) * ((h0 - l0) / parts))
        tag, l, h = propagate(*eliminate(*propagate(tag, l, h, 3), sweeps=3), 1)
        nl, nh = np.full(lo.shape, np.inf), np.full(lo.shape, -np.inf)
        np.minimum.at(nl, tag, l)
        np.maximum.at(nh, tag, h)
        lo, hi = lo.copy(), hi.copy()
        lo[rows], hi[rows] = np.maximum(lo[rows], nl[rows]), np.minimum(hi[rows], nh[rows])
        ok = (lo <= hi).all(1)
        W, lo, hi = W[ok], lo[ok], hi[ok]
    return W, lo, hi


def keys(W):
    k = np.zeros(len(W), np.int64)
    for j in range(W.shape[1]):
        k = 3 * k + W[:, j]
    return k


def extend(W, lo, hi, cols=None):
    """all words of length n+1 whose two subwords of length n are in the (sorted) list, minus those proved empty.
    The source words u are processed in blocks of BLOCK; every row is contracted on its own, so the result does not depend
    on the blocks. cols: keep only these columns of the enclosures (to save memory)."""
    n = W.shape[1]
    k = keys(W)
    assert (np.diff(k) > 0).all()
    out = []
    for b0 in range(0, len(k), BLOCK):
        u0 = np.arange(b0, min(b0 + BLOCK, len(k)))
        q = 3 * (k[u0] % 3 ** (n - 1))                                        # u = q0 w, v = w q1: key(v) in q, q+1, q+2
        u = np.repeat(u0, 3)
        want = np.repeat(q, 3) + np.tile(np.arange(3), len(u0))
        v = np.minimum(np.searchsorted(k, want), len(k) - 1)
        ok = k[v] == want
        u, v = u[ok], v[ok]
        W2 = np.concatenate([W[u], W[v][:, -1:]], 1)
        cell = CELL[W2[:, -2], W2[:, -1]]
        lo2 = np.concatenate([lo[u], np.maximum(lo[v][:, -1:], cell[:, :1])], 1)
        hi2 = np.concatenate([hi[u], np.minimum(hi[v][:, -1:], cell[:, 1:])], 1)
        lo2[:, 1:-1], hi2[:, 1:-1] = np.maximum(lo2[:, 1:-1], lo[v][:, :-1]), np.minimum(hi2[:, 1:-1], hi[v][:, :-1])
        ok = (lo2 <= hi2).all(1)
        if n >= 17:
            W3, lo3, hi3 = propagate(W2[ok], lo2[ok], hi2[ok], 2)
            W3, lo3, hi3 = eliminate(W3, lo3, hi3, rounds=1, sweeps=3)
            W3, lo3, hi3 = focus(W3, lo3, hi3, PAST, 2)
            W3, lo3, hi3 = bisect(W3, lo3, hi3, tol=0.11, rounds=1)
        else:
            W3, lo3, hi3 = bisect(*propagate(*eliminate(*propagate(W2[ok], lo2[ok], hi2[ok], 3 if n > 6 else 10)), 2))
        if cols is not None:
            lo3, hi3 = lo3[:, cols], hi3[:, cols]
        out.append((W3, np.ascontiguousarray(lo3), np.ascontiguousarray(hi3)))
    return tuple(np.concatenate([o[j] for o in out]) for j in range(3))


def graph():
    """states = words of length m, edges = words of length m+1; returns U, V (edge U -> V) and the enclosure of x_now"""
    W = np.array([[0], [1], [2]], np.int8)
    W, lo, hi = propagate(W, CELL[3, :, :1].copy(), CELL[3, :, 1:].copy(), 3)
    m = PAST + 1 + FUTURE
    for n in range(2, m + 1):
        W, lo, hi = extend(W, lo, hi)
        while True:                                                           # a word on a bi-infinite path has neighbours
            k = keys(W)
            ok = np.isin(k % 3 ** (n - 1), k // 3) & np.isin(k // 3, k % 3 ** (n - 1))
            if ok.all():
                break
            W, lo, hi = W[ok], lo[ok], hi[ok]
        log('shift',n,len(W))
    k = keys(W)
    c = PAST
    W1, lo1, hi1 = extend(W, lo, hi, cols=[c, c + 1])                         # edges: only positions c, c+1 are used below
    k1 = keys(W1)
    U, V = np.searchsorted(k, k1 // 3), np.searchsorted(k, k1 % 3 ** m)
    while True:
        ok = np.isin(np.arange(len(k)), U) & np.isin(np.arange(len(k)), V)
        if ok.all():
            break
        new, e = np.cumsum(ok) - 1, ok[U] & ok[V]
        U, V, lo1, hi1, W, lo, hi, k = new[U[e]], new[V[e]], lo1[e], hi1[e], W[ok], lo[ok], hi[ok], k[ok]
    N = len(k)
    I0 = np.maximum(lo[:, c], np.maximum(emin(U, lo1[:, 0], N), emin(V, lo1[:, 1], N)))
    I1 = np.minimum(hi[:, c], np.minimum(emax(U, hi1[:, 0], N), emax(V, hi1[:, 1], N)))
    assert (I0 <= I1).all() and np.all(np.abs(I0) <= M) and np.all(np.abs(I1) <= M)
    return W, U, V, I0, I1, lo, hi


def emax(idx, val, N):
    r = np.full(N, -np.inf)
    np.maximum.at(r, idx, val)
    return r


def emin(idx, val, N):
    return -emax(idx, -val, N)


# ---------------------------------------------------------------------------------------------------------------------
# Step 3: the multiplicity certificate (README sections 3 and 4)

class Certificate:
    """The edges are kept twice: sorted by source (U order) and by target (V order). A maximum over the edges of a state is
    np.maximum.reduceat over a contiguous segment; the maximum is exact, so this gives the same numbers as the unsorted
    np.maximum.at of #324848. Factors of a state are formed before they are copied to its edges (x[V] * y[V] == (x * y)[V]
    exactly). refine() keeps only states with an incoming and an outgoing edge, so no segment is empty."""

    def __init__(self, U, V, I0, I1):
        N = len(I0)
        self.I0, self.I1, self.N = I0, I1, N
        o = np.argsort(U, kind="stable")
        self.U, self.V = U[o], V[o]                                           # U order
        p = np.argsort(self.V, kind="stable")
        self.UV, self.VV = self.U[p], self.V[p]                               # V order
        self.cu, self.cv = np.bincount(self.U, minlength=N), np.bincount(self.VV, minlength=N)
        assert (self.cu > 0).all() and (self.cv > 0).all()
        self.su, self.sv = np.cumsum(self.cu) - self.cu, np.cumsum(self.cv) - self.cv

    def maxU(self, x):                                                        # max over the outgoing edges (U order)
        return np.maximum.reduceat(x, self.su)

    def maxV(self, x):                                                        # max over the incoming edges (V order)
        return np.maximum.reduceat(x, self.sv)

    def choose_slopes(self, crit):
        """mu_k ~ V_{k+1}/V_k and s_k ~ V_{k-1}/V_k: a heuristic choice, any values are allowed"""
        N = self.N
        cold = not hasattr(self, 'mu')
        mu, s = (np.zeros(N), np.zeros(N)) if cold else (self.mu, self.s)
        for _ in range(24 if cold else 2):
            l, h, ok = inv(2 * a * self.I0 + mu, 2 * a * self.I1 + mu)
            ok = ok & ~crit
            B0, B1 = -self.maxU(-np.where(ok, b * l, -9)[self.V]), self.maxU(np.where(ok, b * h, 9)[self.V])
            l, h, ok = inv(2 * a * self.I0 - b * s, 2 * a * self.I1 - b * s)
            ok = ok & ~crit
            C0, C1 = -self.maxV(-np.where(ok, -h, -9)[self.UV]), self.maxV(np.where(ok, -l, 9)[self.UV])
            mu = np.where(np.maximum(-B0, B1) < 1.2, (B0 + B1) / 2, 0)
            s = np.where(np.maximum(-C0, C1) < 1.2, (C0 + C1) / 2, 0)
        self.mu, self.s, self.crit = mu, s, crit
        self.muU, self.sV = np.repeat(mu, self.cu), np.repeat(s, self.cv)     # mu of the source, s of the target of each edge
        theta = (b * s - mu) / (2 * a)
        self.alpha = np.maximum(np.maximum(self.I0 - theta, theta - self.I1) - PAD, 0)          # |x - theta| >= alpha
        self.zeta = np.maximum(np.abs(self.I0 - theta), np.abs(self.I1 - theta)) + PAD          # |x - theta| <= zeta

    def start(self, v):
        """the trivial bounds tau_k >= |V_{k+1} - mu_k V_k| and sigma_k >= |V_{k-1} - s_k V_k|"""
        return up(self.maxU(v[self.V]) + np.abs(self.mu) * v), up(self.maxV(v[self.UV]) + np.abs(self.s) * v)

    def parts(self, v, real=False):
        """the factors of lemma 1 (ii), (iii) that do not depend on tau, sigma. real=True: V is the difference of two real
        orbits (all states may be used, the midpoint lies in I). real=False: complex V, |V_k| <= v_k; critical neighbours give
        only the trivial bound."""
        r = 0 if real else a * v
        use = np.ones(self.N, bool) if real else ~self.crit
        V, UV = self.V, self.UV
        l, h, ok = inv(2 * a * self.I0 + self.mu - r, 2 * a * self.I1 + self.mu + r)
        vU = np.repeat(v, self.cu)
        kt = dist((b * l)[V], (b * h)[V], self.muU) * vU                     # edge u -> t: |b/G_t - mu_u| v_u
        dt = dist(l, h, 0)                                                    # |1/G_t|
        okt = (ok & use)[V]
        trt = up(v[V] + np.repeat(np.abs(self.mu) * v, self.cu))              # trivial bound |V_t| + |mu_u| v_u
        l, h, ok = inv(2 * a * self.I0 - b * self.s - r, 2 * a * self.I1 - b * self.s + r)
        vV = np.repeat(v, self.cv)
        ks = dist((-h)[UV], (-l)[UV], self.sV) * vV                          # edge u -> t: |-1/r_u - s_t| v_t
        ds = dist(l, h, 0)                                                    # |1/r_u|
        oks = (ok & use)[UV]
        trs = up(v[UV] + np.repeat(np.abs(self.s) * v, self.cv))              # trivial bound |V_u| + |s_t| v_t
        return kt, dt, okt, trt, ks, ds, oks, trs

    def sweep(self, P, tau, sig):
        """lemma 1 (ii), (iii): new bounds tau, sigma from old ones, with P = parts(v, real)"""
        kt, dt, okt, trt, ks, ds, oks, trs = P
        t = np.where(okt, up(kt + (tau * dt)[self.V]), np.inf)
        ntau = self.maxU(np.minimum(t, trt))
        t = np.where(oks, up(ks + (b * sig * ds)[self.UV]), np.inf)
        nsig = self.maxV(np.minimum(t, trs))
        return ntau, nsig

    def real_diameter(self):
        """w_k >= |x_k - x'_k| for any two real orbits on the same path"""
        w = up(self.I1 - self.I0)
        tau, sig = self.start(w)
        for _ in range(38):
            nt, ns = self.sweep(self.parts(w, real=True), tau, sig)
            tau, sig = np.minimum(tau, nt), np.minimum(sig, ns)
            ok = self.alpha > 1e-4
            w = np.minimum(w, np.where(ok, up((tau + b * sig) / (2 * a * np.where(ok, self.alpha, 1))), np.inf))
        return w

    # --- the search (no rigour needed: verify() checks what it returns) ---------------------------------------------

    def local_tau(self, A, v, tau):
        """sweep()'s new tau at the states A (sorted), from their outgoing edges only"""
        e = np.repeat(self.su[A] - (np.cumsum(self.cu[A]) - self.cu[A]), self.cu[A]) + np.arange(self.cu[A].sum())
        u, t = self.U[e], self.V[e]
        r, mt = a * v[t], self.mu[t]
        l, h, ok = inv(2 * a * self.I0[t] + mt - r, 2 * a * self.I1[t] + mt + r)
        mu, vu = self.mu[u], v[u]
        x = np.where(ok & ~self.crit[t], up(dist(b * l, b * h, mu) * vu + tau[t] * dist(l, h, 0)), np.inf)
        return np.maximum.reduceat(np.minimum(x, up(v[t] + np.abs(mu) * vu)), np.cumsum(self.cu[A]) - self.cu[A])

    def local_sig(self, A, v, sig):
        """sweep()'s new sigma at the states A (sorted), from their incoming edges only"""
        e = np.repeat(self.sv[A] - (np.cumsum(self.cv[A]) - self.cv[A]), self.cv[A]) + np.arange(self.cv[A].sum())
        u, t = self.UV[e], self.VV[e]
        r, su = a * v[u], self.s[u]
        l, h, ok = inv(2 * a * self.I0[u] - b * su - r, 2 * a * self.I1[u] - b * su + r)
        st, vt = self.s[t], v[t]
        x = np.where(ok & ~self.crit[u], up(dist(-h, -l, st) * vt + b * sig[u] * dist(l, h, 0)), np.inf)
        return np.maximum.reduceat(np.minimum(x, up(v[u] + np.abs(st) * vt)), np.cumsum(self.cv[A]) - self.cv[A])

    def search(self):
        """find slopes, critical states and radii v: push v up until the inequalities of verify() hold. As in #324848 and
        #327094 (rounds end up to 6 sweeps after a new critical state; stop when no value moves by 1e-9), but tau, sigma
        start each round from the values of the previous round, and once few states change, a sweep recomputes only the
        states that changed by more than 1e-13 and their neighbours."""
        N, slack = self.N, 1.0005
        self.choose_slopes(np.zeros(N, bool))
        v = self.real_diameter() * slack + 1e-9
        tau, sig = np.zeros(N), np.zeros(N)
        for outer in range(400):
            changed, crit_acc, C = False, self.crit.copy(), None
            for inner in range(400):
                if C is None or len(C) > N // 8:                             # full sweep
                    nt, ns = self.sweep(self.parts(v), tau, sig)
                    nt, ns = np.maximum(tau, nt * slack), np.maximum(sig, ns * slack)
                    A, tA, sA, vA = slice(None), tau, sig, v
                else:                                                         # the states C, their predecessors (tau)
                    mt = np.zeros(N, bool)                                    # and their successors (sigma)
                    mt[C] = True
                    ms = mt.copy()
                    mt[self.UV[np.repeat(self.sv[C] - (np.cumsum(self.cv[C]) - self.cv[C]), self.cv[C]) + np.arange(self.cv[C].sum())]] = True
                    ms[self.V[np.repeat(self.su[C] - (np.cumsum(self.cu[C]) - self.cu[C]), self.cu[C]) + np.arange(self.cu[C].sum())]] = True
                    At, As = np.flatnonzero(mt), np.flatnonzero(ms)
                    A = np.flatnonzero(mt | ms)
                    tA, sA, vA = tau[A], sig[A], v[A]
                    nt, ns = tA.copy(), sA.copy()
                    i, j = np.searchsorted(A, At), np.searchsorted(A, As)
                    nt[i] = np.maximum(tau[At], self.local_tau(At, v, tau) * slack)
                    ns[j] = np.maximum(sig[As], self.local_sig(As, v, sig) * slack)
                al, ze = self.alpha[A], self.zeta[A]
                T = (nt + b * ns) * slack + 1e-11
                disc = al ** 2 - T / a
                ca = crit_acc[A] | (disc <= 1e-12)
                crit_acc[A] = ca
                changed = changed or bool((ca & ~self.crit[A]).any())
                r = np.where(ca, ze + np.sqrt(ze ** 2 + T / a), al - np.sqrt(np.maximum(disc, 0)))
                nv = np.maximum(vA, r + 1e-10)
                dv, dt, ds = nv - vA, nt - tA, ns - sA
                step = max(dv.max(), dt.max(), ds.max())
                moved = (dv > 1e-13) | (dt > 1e-13) | (ds > 1e-13)
                if isinstance(A, slice):
                    C, v, tau, sig = np.flatnonzero(moved), nv, nt, ns
                else:
                    C = A[moved]
                    v[A], tau[A], sig[A] = nv, nt, ns
                if (changed and inner >= 6) or step < 1e-9:
                    break
            if v.max() > 1:
                raise SystemExit("no certificate with these parameters")
            if not changed:
                self.v = v
                return outer
            self.choose_slopes(crit_acc)
            if outer % 10 == 0:
                log("search progress", outer, int(crit_acc.sum()), "%.4f" % v.max())
        raise SystemExit("search did not stop")

    def verify(self):
        """the hypotheses of the multiplicity lemma, with all rounding outward; raises if one of them fails"""
        v, al, ze, crit = self.v, self.alpha, self.zeta, self.crit
        w = self.real_diameter()
        tau, sig = self.start(v)
        P = self.parts(v)                                                     # v is fixed from here on
        for _ in range(95):                                                   # every sweep keeps valid bounds valid
            nt, ns = self.sweep(P, tau, sig)
            tau, sig = np.minimum(tau, nt), np.minimum(sig, ns)
        T = up(tau + b * sig)
        plain = (v <= al) & (up(w) < v) & (a * v * (2 * al - v) * (1 - 1e-9) - 1e-13 > T)
        critical = (v > ze) & (a * (v - ze) ** 2 * (1 - 1e-9) - 1e-13 > up(a * ze ** 2 + T))
        if not np.where(crit, critical, plain).all():
            raise SystemExit("certificate rejected")


# ---------------------------------------------------------------------------------------------------------------------
# Step 4: spectral radius

def radius(U, V, weight):
    """a rational lambda with A x <= lambda x for a positive integer vector x, A_{uv} = weight[v] on edges; exact integers"""
    N = len(weight)
    x = np.ones(N)
    for _ in range(450):
        x = np.bincount(U, weight[V] * x[V], N)
        x = x / x.max() + 1e-9
    X = (x * 2 ** 50).astype(np.int64) + 1                                  # = int(t * 2**50) + 1 for each t in x
    assert weight.min() >= 1 and weight.max() <= 2 and X.min() >= 1
    assert int(np.bincount(U, minlength=N).max()) * 2 * int(X.max()) < 2 ** 63   # so the int64 sums below are exact
    Y = np.zeros(N, np.int64)
    np.add.at(Y, U, weight[V].astype(np.int64) * X[V])                     # Y = A X
    X, Y = X.tolist(), Y.tolist()                                           # Python integers from here on
    r = np.array(Y, float) / np.array(X, float)                             # only to choose candidates for the maximum
    lam = max(Fraction(Y[i], X[i]) for i in np.flatnonzero(r >= r.max() * (1 - 1e-9)).tolist())
    if not all(y * lam.denominator <= lam.numerator * z for y, z in zip(Y, X)):      # A x <= lam x, exactly
        lam = max(Fraction(y, z) for y, z in zip(Y, X))
        assert all(y * lam.denominator <= lam.numerator * z for y, z in zip(Y, X))
    return lam


# ---------------------------------------------------------------------------------------------------------------------
# Step 2b: local refinement near the fold (README section 5). Rigour sits in window_box() and in the edge rule of refine().

def focus(tag, lo, hi, c, sweeps=1, out=None):
    """Project both tails onto x_c, solve a quadratic inclusion, then back-substitute. out: table for quadratic()"""
    n = lo.shape[1]
    L, H = np.ascontiguousarray(lo.T), np.ascontiguousarray(hi.T)
    for _ in range(sweeps):
        if not len(tag):
            break
        C = (L+H)*0.5
        W = (H-L)*0.5 + 2e-15
        A = np.zeros_like(C)
        D, E = L-C-PAD, H-C+PAD
        for direction in (1, -1):
            # For j=i+direction already have V_j = A_j V_i + [D_j,E_j].
            # Outer coefficient of V_j in the equation at i is f.
            f, g = (1., b) if direction==1 else (-b, -1.)
            for i in (range(n-2,c,-1) if direction==1 else range(1,c)):
                j = i + direction
                v = 2*a*C[i] + f*A[j]
                t = np.where(np.abs(v) >= 0.25, 1/np.where(np.abs(v)>=0.25,v,1), 0.)
                err = 1 - a*C[i]*C[i] + b*C[i-1] - C[i+1]
                lin = t*(err - f*D[j])
                alt = t*(err - f*E[j])
                sq = -a*t*W[i]*W[i]
                pad = np.abs(1-t*v)*W[i]+PAD
                dl = np.minimum(lin,alt)+np.minimum(sq,0)-pad
                dh = np.maximum(lin,alt)+np.maximum(sq,0)+pad
                ok = (t != 0) & (dh-dl < 2*W[i])
                A[i] = np.where(ok, t*g, 0)
                D[i] = np.where(ok, dl, D[i])
                E[i] = np.where(ok, dh, E[i])
        # a(x_c-z)^2 in an interval, using residuals in *absolute* coordinates.
        z = (b*A[c-1]-A[c+1])/(2*a)
        const = (1+b*C[c-1]-C[c+1])/a + z*z-2*z*C[c]
        q0 = const + (b*D[c-1]-E[c+1])/a - PAD
        q1 = const + (b*E[c-1]-D[c+1])/a + PAD
        if out is not None:
            out[:5, tag] = q0, q1, z, b*(E[c-1]-D[c-1]), E[c+1]-D[c+1]
        large = np.sqrt(np.maximum(0,q1))+PAD
        small = np.maximum(0,np.sqrt(np.maximum(0,q0))-PAD)
        low = np.maximum(L[c], z-large-PAD)
        high = np.minimum(H[c], z+large+PAD)
        L[c] = np.where(low>z-small+PAD,np.maximum(low,z+small-PAD),low)
        H[c] = np.where(high<z+small-PAD,np.minimum(high,z-small+PAD),high)
        for group,step in ((range(c+1,n-1),1),(range(c-1,0,-1),-1)):
            for i in group:
                j = i-step
                l = A[i]*(L[j]-C[j])
                h = A[i]*(H[j]-C[j])
                L[i] = np.maximum(L[i],C[i]+np.minimum(l,h)+D[i]-PAD)
                H[i] = np.minimum(H[i],C[i]+np.maximum(l,h)+E[i]+PAD)
        ok = (q1>=0)&(L<=H).all(axis=0)
        tag = tag[ok]
        L, H = L[:,ok].copy(), H[:,ok].copy()
    return tag, L.T, H.T


def window_box(words, c, path, base_lo, base_hi, depth=0, tol=0.0):
    """enclosure [lo, hi] of x at position c for every orbit whose code contains the word (row of words); lo > hi: no orbit.
    Intersect all shifted orbit boxes before applying the contractors."""
    n = words.shape[1]
    m = base_lo.shape[1]
    L, H = np.full(words.shape, -M), np.full(words.shape, M)
    assert path.shape == (len(words), n - m + 1)
    for j in range(path.shape[1]):
        L[:,j:j+m] = np.maximum(L[:,j:j+m], base_lo[path[:,j]])
        H[:,j:j+m] = np.minimum(H[:,j:j+m], base_hi[path[:,j]])
    tag = np.flatnonzero((L<=H).all(axis=1))
    tag, L, H = propagate(tag, L[tag], H[tag], 2)
    tag, L, H = propagate(*eliminate(tag, L, H, rounds=1, sweeps=3), 1)
    tag, L, H = focus(tag, L, H, c, 2)
    if depth:
        tag, L, H = bisect(tag, L, H, rounds=1)
        tag, L, H = propagate(*eliminate(tag, L, H, rounds=2, sweeps=5), 2)
    if depth:
        tag, L, H = focus(tag, L, H, c, 3)
    # Ordered by original word and then by position. Only refine the two
    # extreme pieces in each group. All interior pieces remain in the hull.
    for _ in range(depth):
        if not len(tag):
            break
        sep = tag[1:] != tag[:-1]
        cut = (np.r_[True, sep] | np.r_[sep, True]) & (H[:,c]-L[:,c] > tol)
        if not np.any(cut):
            break
        split = np.flatnonzero(cut)
        x = np.repeat(np.arange(len(tag)), 1+cut)
        where = np.flatnonzero(x[1:] == x[:-1])
        mid = (L[split,c]+H[split,c])/2
        tag, L, H = tag[x], L[x], H[x]
        H[where,c], L[where+1,c] = mid, mid
        sub = np.column_stack((where,where+1)).reshape(-1)
        keep = ~cut[x]
        pos, l, h = propagate(sub, L[sub], H[sub], 1)
        pos, l, h = focus(pos, l, h, c, 2)
        keep[pos] = True
        L[pos], H[pos] = l, h
        tag, L, H = tag[keep], L[keep], H[keep]
    l, h = L[:,c], H[:,c]
    lo, hi = np.full(len(words), np.inf), np.full(len(words), -np.inf)
    np.minimum.at(lo, tag, l)
    np.maximum.at(hi, tag, h)
    return lo, hi


def adjacency(U, V, N):
    o = np.argsort(U, kind="stable")
    p = np.argsort(V, kind="stable")
    return (V[o], np.searchsorted(U[o], np.arange(N + 1))), (U[p], np.searchsorted(V[p], np.arange(N + 1)))


def walks(starts, adj, r):
    """all walks of r steps from each start: (index of the start, the r states visited)"""
    nb, st = adj
    idx, seq, last = np.arange(len(starts)), np.zeros((len(starts), 0), np.int64), starts.copy()
    for _ in range(r):
        cnt = st[last + 1] - st[last]
        rep = np.repeat(np.arange(len(last)), cnt)
        nxt = nb[st[last][rep] + np.arange(len(rep)) - np.repeat(np.cumsum(cnt) - cnt, cnt)]
        idx, seq, last = idx[rep], np.concatenate([seq[rep], nxt[:, None]], 1), nxt
    return idx, seq


def cross(na, nb):
    """for groups of sizes na, nb (laid out as na rows then nb rows from start s), all pairs (i, j): offsets from s"""
    tot = na * nb
    g = np.repeat(np.arange(len(na)), tot)
    loc = np.arange(tot.sum()) - np.repeat(np.cumsum(tot) - tot, tot)
    return g, loc // nb[g], na[g] + loc % nb[g]


def join(ea, ka, xa, eb, kb, xb):
    """all pairs (xa[i], xb[j]) with ea[i] == eb[j] and ka[i] == kb[j]"""
    e, k = np.concatenate([ea, eb]), np.concatenate([ka, kb])
    side, x = np.concatenate([np.zeros(len(ea), int), np.ones(len(eb), int)]), np.concatenate([xa, xb])
    o = np.lexsort((side, k, e))
    e, k, side, x = e[o], k[o], side[o], x[o]
    new = np.concatenate([[True], (e[1:] != e[:-1]) | (k[1:] != k[:-1])])
    gid = np.cumsum(new) - 1
    ng = gid[-1] + 1
    na, nb = np.bincount(gid[side == 0], minlength=ng), np.bincount(gid[side == 1], minlength=ng)
    g, i, j = cross(na, nb)
    s = np.flatnonzero(new)
    return x[s[g] + i], x[s[g] + j]


# ---------------------------------------------------------------------------------------------------------------------
# Step 2b, continued: windows whose lengths follow the overcount (README section U5).
# Rigour: Windows.lengthen() lists every extension of a word and joins every pair of words that agree on their overlap,
# Windows.enclose() is window_box(), Windows.drop() removes words without an orbit or without a neighbour.
# No rigour is needed for the choice of the words that get longer: branch_shares(), Windows.weights() and the loop of refine().

RMAX, FMAX = 16, 40                   # longest extension of a word: past, future (only the width of the array below)
NOW = PAST + RMAX                     # column of the present symbol in Windows.word
PAD_SYMBOL = 3                        # marks positions outside the window
FIRST = ((2, 7), (4, 9))              # extra (past, future) symbols of the centres, of the core centres, before the loop
STEP = (1, 2)                         # extra (past, future) symbols per stage for a chosen word
SHARE = 1e-9                          # a word is chosen if its estimated part of the overcount is larger
STAGES = 12
HASH = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xD6E8FEB86659FD93)


class Windows:
    """States = words around a base word S: R extra symbols before it, F after it. word[:, NOW + t] = symbol at time t."""

    def __init__(self, base, word, S, R, F, L0, L1, U, V, new=None):
        self.base, self.word, self.S, self.R, self.F, self.L0, self.L1, self.U, self.V = base, word, S, R, F, L0, L1, U, V
        self.n = len(S)
        self.new = np.ones(self.n, bool) if new is None else new

    def base_state(self, word, t):
        """the base word of the orbit at time t"""
        W, k, power = self.base[0], self.base[1], self.base[2]
        key = word[:, NOW + t - PAST:NOW + t + FUTURE + 1].astype(np.int64) @ power
        i = np.minimum(np.searchsorted(k, key), len(k) - 1)
        assert (k[i] == key).all()
        return i

    def rows(self, x, f, near=None):
        """f(words, position of now, path of base words, near) for the states x, in blocks of equal lengths"""
        out, kind = None, self.R[x].astype(int) * 64 + self.F[x]
        for q in np.unique(kind):
            idx, r, l = np.flatnonzero(kind == q), int(q) // 64, int(q) % 64
            for i0 in range(0, len(idx), WBLOCK):
                i = idx[i0:i0 + WBLOCK]
                w = self.word[x[i]]
                path = np.stack([self.base_state(w, t) for t in range(-r, l + 1)], 1)
                res = f(w[:, NOW - PAST - r:NOW + FUTURE + l + 1], r + PAST, path, None if near is None else (near[0][i], near[1][i]))
                if out is None:
                    out = [np.empty(len(x), y.dtype) for y in res]
                for y, z in zip(out, res):
                    y[i] = z
        return out

    def enclose(self, x, depth):
        """intersect the enclosures of x_now of the states x with window_box()"""
        if len(x):
            lo, hi = self.rows(x, lambda w, c, path, _: window_box(w, c, path, self.base[3], self.base[4], depth, TOL))
            self.L0[x], self.L1[x] = np.maximum(self.L0[x], lo), np.minimum(self.L1[x], hi)

    def drop(self):
        """remove the words that no orbit has, then the states that lie on no bi-infinite path; returns the kept states"""
        ok = self.L0 <= self.L1
        while True:
            e = ok[self.U] & ok[self.V]
            nk = ok & (np.bincount(self.U[e], minlength=self.n) > 0) & (np.bincount(self.V[e], minlength=self.n) > 0)
            if np.array_equal(nk, ok):
                break
            ok = nk
        new = np.cumsum(ok) - 1
        return Windows(self.base, self.word[ok], self.S[ok], self.R[ok], self.F[ok], self.L0[ok], self.L1[ok],
                       new[self.U[e]], new[self.V[e]], self.new[ok]), ok

    def lengthen(self, R2, F2):
        """Windows of lengths >= R2, F2 (raised further until R[v] <= R[u] + 1 and F[u] <= F[v] + 1 on every edge u -> v).
        A changed state is replaced by all its extensions along walks of the base graph; an edge u -> v is replaced by the edges
        between all copies of u and v that agree on the symbols both know."""
        U, V, n = self.U, self.V, self.n
        R2, F2 = np.maximum(R2, self.R).astype(np.int64), np.maximum(F2, self.F).astype(np.int64)
        while True:
            e, f = np.flatnonzero(R2[V] > R2[U] + 1), np.flatnonzero(F2[U] > F2[V] + 1)
            if not len(e) and not len(f):
                break
            np.maximum.at(R2, U[e], R2[V[e]] - 1)
            np.maximum.at(F2, V[f], F2[U[f]] - 1)
        assert R2.max() <= RMAX and F2.max() <= FMAX
        dr, df = R2 - self.R, F2 - self.F
        x = np.flatnonzero((dr > 0) | (df > 0))
        W, succ, pred = self.base[0], self.base[5], self.base[6]
        parent, word = [], []
        kind = ((dr[x] * 64 + df[x]) * 64 + self.R[x]) * 64 + self.F[x]
        for q in np.unique(kind):
            s, q = x[kind == q], int(q)
            f0, r0, f, r = q % 64, (q >> 6) % 64, (q >> 12) % 64, q >> 18
            w = self.word[s]
            bi, bseq = walks(self.base_state(w, -r0), pred, r)
            fi, fseq = walks(self.base_state(w, f0), succ, f)
            bc, fc = np.bincount(bi, minlength=len(s)), np.bincount(fi, minlength=len(s))
            g, i, j = cross(bc, fc)
            i, j = (np.cumsum(bc) - bc)[g] + i, (np.cumsum(fc) - fc)[g] + j - bc[g]
            w = w[g]
            for t in range(r):
                w[:, NOW - PAST - r0 - 1 - t] = W[bseq[i, t], 0]
            for t in range(f):
                w[:, NOW + FUTURE + f0 + 1 + t] = W[fseq[j, t], -1]
            parent.append(s[g])
            word.append(w)
        if not len(x):
            self.new[:] = False
            return self, np.arange(n)
        parent, word = np.concatenate(parent), np.concatenate(word)
        changed = np.zeros(n, bool)
        changed[x] = True
        same = np.flatnonzero(~changed)
        n0, n1 = len(same), len(parent)
        par = np.concatenate([same, parent])                                  # new state -> old state; the unchanged ones first
        word = np.concatenate([self.word[same], word])
        o = np.argsort(par, kind="stable")
        cnt = np.bincount(par, minlength=n)
        first = np.cumsum(cnt) - cnt
        assert (cnt > 0).all()                                                # every base word has a neighbour on both sides

        def copies(s):
            c = cnt[s]
            e = np.repeat(np.arange(len(s)), c)
            return e, o[first[s][e] + np.arange(len(e)) - np.repeat(np.cumsum(c) - c, c)]

        touched = changed[U] | changed[V]
        number = np.full(n, -1)
        number[same] = np.arange(n0)
        EU, EV = [number[U[~touched]]], [number[V[~touched]]]
        u, v = U[touched], V[touched]
        t0, t1 = 1 - R2[v] - PAST, F2[u] + FUTURE                             # the common symbols, in the time of u

        def overlap(e, c, shift):
            """hash of the common symbols: equal words have equal hashes, a collision could only add an edge"""
            h = np.zeros(len(e), np.uint64)
            lo, hi = t0[e] - shift, t1[e] - shift
            for t in range(int(lo.min()), int(hi.max()) + 1):
                k = np.flatnonzero((lo <= t) & (t <= hi))
                y = word[c[k], NOW + t]
                assert (y != PAD_SYMBOL).all()
                h[k] = h[k] * HASH[1] + (y.astype(np.uint64) + np.uint64(1)) * HASH[0]
            return h

        for i in range(0, len(u), 1 << 18):
            eu, cu = copies(u[i:i + (1 << 18)])
            ev, cv = copies(v[i:i + (1 << 18)])
            p, q = join(eu, overlap(eu + i, cu, 0), cu, ev, overlap(ev + i, cv, 1), cv)
            EU.append(p)
            EV.append(q)
        return Windows(self.base, word, self.S[par], R2[par].astype(np.int8), F2[par].astype(np.int8), self.L0[par], self.L1[par],
                       np.concatenate(EU), np.concatenate(EV), np.arange(n0 + n1) >= n0), par

    def weights(self, weight, left, right, rounds):
        """approximate eigenvectors of the weighted graph and the share of each state in its long closed paths"""
        w = weight[self.V]
        for _ in range(rounds):
            y = np.bincount(self.U, w * right[self.V], self.n)
            right = 0.4 * right + 0.6 * y / y.max()
            y = np.bincount(self.V, w * left[self.U], self.n)
            left = 0.4 * left + 0.6 * y / y.max()
        share = left * right
        return left, right, share / share.sum()


def quadratic(words, c, path, base_lo, base_hi, near):
    """the interval [q0, q1] of (x_now - z)^2 from focus(), for orbits with x_now in near (a pair of bounds or None); also the
    widths of the contributions of the past and of the future, and the interval left for x_now. alive = False: no orbit"""
    n, m, N = words.shape[1], base_lo.shape[1], len(words)
    L, H = np.full(words.shape, -M), np.full(words.shape, M)
    for j in range(path.shape[1]):
        L[:, j:j + m] = np.maximum(L[:, j:j + m], base_lo[path[:, j]])
        H[:, j:j + m] = np.minimum(H[:, j:j + m], base_hi[path[:, j]])
    if near is not None:
        L[:, c], H[:, c] = np.maximum(L[:, c], near[0]), np.minimum(H[:, c], near[1])
    tag = np.flatnonzero((L <= H).all(axis=1))
    tag, L, H = propagate(tag, L[tag], H[tag], 2)
    tag, L, H = propagate(*eliminate(tag, L, H, rounds=1, sweeps=3), 1)
    tag, L, H = focus(tag, L, H, c, 2)
    out = np.full((7, N), np.nan)
    for _ in range(2):
        tag, L, H = propagate(tag, L, H, 1)
        tag, L, H = focus(tag, L, H, c, 2, out)
    alive = np.zeros(N, bool)
    alive[tag] = True
    out[5, tag], out[6, tag] = L[:, c], H[:, c]
    return (alive,) + tuple(out)


def branch_shares(g, x):
    """For the states x: which part of the two branches z +- sqrt(q) lies in the cell of the present symbol. Returns the number
    of branches in the cell (1 or 2), the estimated relative overcount, whether the past is the wider side, whether a branch meets
    an end of the cell, and the width of the interval that contains the branches found (-1: none). An estimate, not used as a bound."""
    test = lambda w, c, path, near: quadratic(w, c, path, g.base[3], g.base[4], near)
    alive, q0, q1, z, past, future, lo, hi = g.rows(x, test)
    W, s = g.base[0], g.S[x]
    now, before = W[s, PAST], W[s, PAST - 1]
    c0, c1 = CELL[before, now, 0], CELL[before, now, 1]
    r0, r1 = np.sqrt(np.maximum(q0, 0)), np.sqrt(np.maximum(q1, 0))
    tip = alive & (q0 < 0)
    share = np.where(tip, q1 / np.maximum(q1 - q0, 1e-300), 1.0)

    def inside(p, q, k=slice(None)):
        return np.clip((np.minimum(q, c1[k]) - np.maximum(p, c0[k])) / np.maximum(q - p, 1e-300), 0, 1)

    ends = ((z - r1, z - r0), (z + r0, z + r1))
    part = [np.where(tip | ((q >= lo - 1e-9) & (p <= hi + 1e-9)), inside(p, q), 0.0) for p, q in ends]
    wide, edge = past > future, ~alive
    for side in (0, 1):                                                       # a branch across an end of the cell: look at it alone
        k = np.flatnonzero(alive & ~tip & (part[side] > 0) & (part[side] < 1))
        if not len(k):
            continue
        near = [(c0, ends[0][1] + 1e-9), (ends[1][0] - 1e-9, c1)][side]
        near = near[0][k], near[1][k]
        for _ in range(2):
            al, p0, p1, y, pa, fu, l, h = g.rows(x[k], test, near)
            near = np.where(al, l, near[0]), np.where(al, h, near[1])
        p0, p1 = np.sqrt(np.maximum(p0, 0)), np.sqrt(np.maximum(p1, 0))
        f = inside(y + p0, y + p1, k) if side else inside(y - p1, y - p0, k)
        part[side][k] = np.where(al, np.where(np.isfinite(f), f, 1.0), 0.0)
        wide[k] = np.where(al, pa > fu, wide[k])
        edge[k] = True
    count = np.where((now == 1) & (part[0] > 0) & (part[1] > 0), 2.0, 1.0)
    over = np.where(alive, np.clip(1 - (part[0] + part[1]) * share / count, 0, 1), 1.0)
    lo, hi = np.where(part[0] > 0, lo, np.maximum(lo, z + r0)), np.where(part[1] > 0, hi, np.minimum(hi, z - r0))
    width = np.where(alive & ((part[0] > 0) | (part[1] > 0)), hi - lo, -1.0)
    return count, np.where(np.isfinite(over), over, 0.0), wide, edge, width


def refine(W, U, V, I0, I1, base_lo, base_hi):
    """Longer windows near the fold. Start with FIRST; then repeat: estimate for every word near a cell of the fold how much of its
    weight in the spectral radius belongs to no orbit, and lengthen the words with the largest such parts."""
    N = len(W)
    power = 3 ** np.arange(PAST + FUTURE, -1, -1, dtype=np.int64)
    k = W.astype(np.int64) @ power
    assert (np.diff(k) > 0).all()
    base = (W, k, power, base_lo, base_hi) + adjacency(U, V, N)
    word = np.full((N, NOW + 1 + FUTURE + FMAX), PAD_SYMBOL, np.int8)
    word[:, NOW - PAST:NOW + FUTURE + 1] = W
    zero = np.zeros(N, np.int8)
    g = Windows(base, word, np.arange(N), zero, zero.copy(), I0.copy(), I1.copy(), U, V)
    centre = (I0 < NEAR[1]) & (I1 > NEAR[0])
    p = W[:, PAST - 1]
    core = centre & (I0 < CELL[p, 1, 1] + 0.002) & (I1 > CELL[p, 1, 0] - 0.002)
    R2, F2 = [np.where(core, FIRST[1][i], np.where(centre, FIRST[0][i], 0)) for i in (0, 1)]
    g, _ = g.lengthen(R2, F2)
    g.enclose(np.flatnonzero(g.R + g.F > 0), 0)
    g, _ = g.drop()
    log("windows: centres", int(centre.sum()), "| core", int(core.sum()), "| states", g.n, "| edges", len(g.U))
    g.new[:] = True
    count, over, wide, left, right = np.ones(g.n), np.zeros(g.n), np.zeros(g.n, bool), np.ones(g.n), np.ones(g.n)
    for stage in range(STAGES):
        x = np.flatnonzero(g.new & core[g.S])
        if len(x):
            count[x], over[x], wide[x], edge, width = branch_shares(g, x)
            loose = g.L1[x] - g.L0[x] > width + 1e-4
            g.enclose(x[edge | loose], DEPTH)                                 # cut x_now into pieces
            loose = g.L1[x] - g.L0[x] > width + 1e-4                          # still loose: the certificate would count 2
            y = x[loose & (g.base[0][g.S[x], PAST] == 1) & (count[x] == 1)]
            count[y], over[y] = 2, 0.5
        g, ok = g.drop()
        count, over, wide, left, right = [y[ok] for y in (count, over, wide, left, right)]
        left, right, share = g.weights(count, left, right, 120 if stage else 300)
        x = np.flatnonzero(share * over > SHARE)
        log("  stage", stage, "| states", g.n, "| edges", len(g.U), "| overcount %.2e" % (share * over).sum(), "| lengthen", len(x))
        if not len(x) or stage == STAGES - 1:
            return g
        R2, F2 = g.R.astype(int), g.F.astype(int)
        back = wide[x] & (R2[x] + STEP[0] <= RMAX)
        R2[x[back]] += STEP[0]
        F2[x[~back]] = np.minimum(F2[x[~back]] + STEP[1], FMAX)
        g, par = g.lengthen(R2, F2)
        count, over, wide, left, right = [y[par] for y in (count, over, wide, left, right)]
        g.enclose(np.flatnonzero(g.new), 0)


def upper_bound():
    """Part U: proves h <= u and returns u as a decimal string (rounded up)"""
    W, U, V, I0, I1, base_lo, base_hi = graph()
    log("graph: words of length", W.shape[1], "| states", len(W), "| edges", len(U), "| widest enclosure %.4f" % (I1 - I0).max())
    g = refine(W, U, V, I0, I1, base_lo, base_hi)
    U, V, I0, I1 = g.U, g.V, g.L0, g.L1
    log("refined near the fold: longest window", PAST + int(g.R.max()), "past,", FUTURE + int(g.F.max()), "future | states", g.n, "| edges", len(U))
    del g
    cert = Certificate(U, V, I0, I1)
    log("widest", max(I1-I0))
    outer = cert.search()
    log("search: critical states", int(cert.crit.sum()), "after", outer, "rounds | largest radius %.4f" % cert.v.max())
    assert np.isfinite(cert.v).all() and np.all((0 < cert.v) & (cert.v <= 1))
    cert.verify()
    log("certificate verified")
    lam = radius(U, V, np.where(cert.crit, 2, 1))
    iv.prec = 100
    top = iv.log(iv.mpf(lam.numerator) / iv.mpf(lam.denominator))             # an interval that contains log(lambda)
    units = int(float(mp.mpf(top.b)) * 10 ** 8) + 1                           # round up to 8 decimals ...
    assert (iv.mpf(units) / 10 ** 8 > top) is True                            # ... and check it in interval arithmetic
    log("spectral radius <=", float(lam), "| h <=", units / 10 ** 8)
    return "0.%08d" % units


# =====================================================================================================================
# Part L: lower bound by covering relations of h-sets (README part L)
# =====================================================================================================================

LOWER_DATA = "sha:d353792f0659bd2d12a3860f12f8cf9a;l:0.46493532"


def lower_bound():
    import time, hashlib
    from fractions import Fraction
    import numpy as np
    import mpmath

    T0 = time.time()

    def say(*a):
        print('[lower]', *a, flush=True)

    # =====================================================================================
    # Part 1.  Rigorous primitives (unchanged from the verifier of the L = 23 certificate).
    # =====================================================================================
    INF = np.inf
    # Interval arithmetic on NumPy arrays.  Every elementary operation is computed in
    # IEEE-754 binary64 with round-to-nearest; the exact result lies within half an
    # ulp of the computed one, so moving the lower end one ulp down and the upper end
    # one ulp up (np.nextafter) gives a guaranteed enclosure.  Inputs are exact floats.
    def dn(x): return np.nextafter(x, -INF)
    def up(x): return np.nextafter(x, INF)

    class I:
        __slots__ = ('lo', 'hi')
        def __init__(s, lo, hi=None):
            s.lo = np.asarray(lo, dtype=np.float64)
            s.hi = s.lo if hi is None else np.asarray(hi, dtype=np.float64)
        def __add__(s, o):
            o = o if isinstance(o, I) else I(o)
            return I(dn(s.lo + o.lo), up(s.hi + o.hi))
        __radd__ = __add__
        def __neg__(s): return I(-s.hi, -s.lo)
        def __sub__(s, o):
            o = o if isinstance(o, I) else I(o)
            return I(dn(s.lo - o.hi), up(s.hi - o.lo))
        def __mul__(s, o):
            o = o if isinstance(o, I) else I(o)
            p0 = s.lo*o.lo; p1 = s.lo*o.hi; p2 = s.hi*o.lo; p3 = s.hi*o.hi
            lo = np.minimum(np.minimum(p0, p1), np.minimum(p2, p3))
            hi = np.maximum(np.maximum(p0, p1), np.maximum(p2, p3))
            return I(dn(lo), up(hi))
        __rmul__ = __mul__
        def sqr(s):
            l2 = s.lo*s.lo; h2 = s.hi*s.hi
            lo = np.where((s.lo <= 0) & (s.hi >= 0), 0.0, np.minimum(l2, h2))
            return I(np.maximum(dn(lo), 0.0), up(np.maximum(l2, h2)))
        def recip(s):
            if not np.all((s.lo > 0) | (s.hi < 0)):
                raise SystemExit('FAIL: division by an interval containing 0')
            return I(dn(1.0/s.hi), up(1.0/s.lo))
        def __getitem__(s, k): return I(s.lo[k], s.hi[k])

    # a = 7/5 and b = 3/10 are not binary64 numbers: enclose them.
    A_ = I(dn(np.float64(1.4)), up(np.float64(1.4)))
    B_ = I(dn(np.float64(0.3)), up(np.float64(0.3)))
    if not (A_.lo < Fraction(7, 5) < A_.hi and B_.lo < Fraction(3, 10) < B_.hi):
        raise SystemExit('FAIL: constants')

    # h-sets.  Set number k is the parallelogram
    #     N_k = { c_k + al * u_k + be * s_k :  lo_k <= al <= hi_k,  |be| <= B_k }
    # with exact binary64 data c, u, s, lo, hi, B (s is computed by a fixed deterministic
    # recipe; any values would do, the checks are made on the values used).
    def stable_dirs(cx, cy):
        """Approximate stable directions at the centres (non-rigorous, only defines the sets)."""
        a, b = 1.4, 0.3
        zx = cx.copy(); zy = cy.copy(); orb = []
        with np.errstate(all='ignore'):
            for i in range(30):
                orb.append(zx.copy()); zx, zy = 1.0 + zy - a*zx*zx, b*zx
            wx = np.zeros_like(cx); wy = np.ones_like(cx)
            for i in range(29, -1, -1):
                x = orb[i]
                wx, wy = wy/b, wx + 2.0*a*x*wy/b
                nr = np.sqrt(wx*wx + wy*wy); wx = wx/nr; wy = wy/nr
        return wx, wy

    def stable_dirs_ch(cx, cy, ch=32768):
        """stable_dirs, computed in chunks (elementwise, so the result is the same)."""
        sx = np.empty_like(cx); sy = np.empty_like(cy)
        for c0 in range(0, len(cx), ch):
            sx[c0:c0 + ch], sy[c0:c0 + ch] = stable_dirs(cx[c0:c0 + ch], cy[c0:c0 + ch])
        return sx, sy

    def quad_coeffs(cx, cy, ux, uy, sx, sy, ac, cjx, cjy, tux, tuy, tsx, tsy):
        """Enclosures of the coefficients of the target coordinates (al', be') of H(p),
        p = c + (ac + s) u + t sv, as quadratic polynomials in (s, t):
          q = q00 + q10 s + q01 t + q20 s^2 + q11 s t + q02 t^2 ."""
        a, b = A_, B_
        X0 = I(cx) + I(ac)*I(ux)
        UX = I(ux); UY = I(uy); SX = I(sx); SY = I(sy)
        two_a = I(2.0)*a
        dx0 = (I(1.0) + I(cy) + I(ac)*UY) - a*X0.sqr() - I(cjx)
        dx_s = UY - two_a*X0*UX
        dx_t = SY - two_a*X0*SX
        dx_ss = -(a*UX.sqr()); dx_st = -(two_a*UX*SX); dx_tt = -(a*SX.sqr())
        dy0 = b*X0 - I(cjy); dy_s = b*UX; dy_t = b*SX
        TUX = I(tux); TUY = I(tuy); TSX = I(tsx); TSY = I(tsy)
        iD = (TUX*TSY - TUY*TSX).recip()
        al = [(TSY*dx0 - TSX*dy0)*iD, (TSY*dx_s - TSX*dy_s)*iD, (TSY*dx_t - TSX*dy_t)*iD,
              (TSY*dx_ss)*iD, (TSY*dx_st)*iD, (TSY*dx_tt)*iD]
        be = [(TUX*dy0 - TUY*dx0)*iD, (TUX*dy_s - TUY*dx_s)*iD, (TUX*dy_t - TUY*dx_t)*iD,
              (-(TUY*dx_ss))*iD, (-(TUY*dx_st))*iD, (-(TUY*dx_tt))*iD]
        return al, be

    def eval_quad(q, s, t):
        """Enclosure of q(s, t) over the boxes s x t, written around the float midpoint sm of s:
        q = q00 + q10 sm + q20 sm^2 + (q01 + q11 sm) t + q02 t^2 + (s-sm)(q10 + 2 q20 sm + q11 t) + q20 (s-sm)^2."""
        sm = (s.lo + s.hi)*0.5
        SM = I(sm); sig = I(s.lo, s.hi) - SM
        base = q[0] + q[1]*SM + q[3]*SM.sqr() + (q[2] + q[4]*SM)*t + q[5]*t.sqr()
        lin = sig*(q[1] + I(2.0)*q[3]*SM + q[4]*t)
        return base + lin + q[3]*sig.sqr()

    def check_cover(P, i, j, K=16):
        """True where the covering relation N_i => N_j (under H) is verified, by
        (C2) the exit edges al = lo_i and al = hi_i are mapped to opposite sides
             {al' < lo_j} and {al' > hi_j} of N_j, and
        (C1) every point of H(N_i) with lo_j <= al' <= hi_j has |be'| < B_j
             (checked on K pieces covering [lo_i, hi_i])."""
        g = lambda k, idx: P[k][idx]
        ac = (g('lo', i) + g('hi', i))*0.5
        al, be = quad_coeffs(g('cx', i), g('cy', i), g('ux', i), g('uy', i), g('sx', i), g('sy', i), ac,
                             g('cx', j), g('cy', j), g('ux', j), g('uy', j), g('sx', j), g('sy', j))
        h0 = I(g('lo', i)) - I(ac); h1 = I(g('hi', i)) - I(ac)   # enclose lo-ac, hi-ac
        Bi = g('B', i); T = I(-Bi, Bi)
        loj = g('lo', j); hij = g('hi', j); Bj = g('B', j)
        Lft = eval_quad(al, h0, T); Rgt = eval_quad(al, h1, T)
        ok = ((Lft.hi < loj) & (Rgt.lo > hij)) | ((Lft.lo > hij) & (Rgt.hi < loj))
        s0 = h0.lo; s1 = h1.hi
        for k in range(K):
            a0 = s0 + (s1 - s0)*(k/K); a1 = s0 + (s1 - s0)*((k + 1)/K)
            lo_ = dn(np.minimum(a0, a1)); hi_ = up(np.maximum(a0, a1))
            if k == 0: lo_ = np.minimum(lo_, s0)
            if k == K - 1: hi_ = np.maximum(hi_, s1)
            # consecutive pieces share the same float a1 (then widened), so they cover [s0, s1]
            S = I(lo_, hi_)
            Al = eval_quad(al, S, T); Be = eval_quad(be, S, T)
            hit = (Al.hi >= loj) & (Al.lo <= hij)
            ok &= (~hit) | ((Be.lo > -Bj) & (Be.hi < Bj))
        return ok

    # The partition curve.  With exact rational constants
    #   f_u(x, y) = x - (41/100) y + 182751/10^6      (upper branch,  y >= 0)
    #   f_l(x, y) = x - (27/100) y - 72855/10^6       (lower branch,  y <  0)
    # define the region  R1 = {y >= 0, f_u > 0} u {y < 0, f_l > 0}  and R0 = R^2 minus R1.
    # A set N_w must lie in an open subset of R_sigma, sigma = current symbol of the word w.
    # Sufficient conditions (each describes an open set contained in R_sigma):
    #   sigma = 1:  (f_u > 0 and f_l > 0)  or  (y > 0 and f_u > 0)  or  (y < 0 and f_l > 0)
    #   sigma = 0:  (f_u < 0 and f_l < 0)  or  (y > 0 and f_u < 0)  or  (y < 0 and f_l < 0)
    def cI(num, den):
        """Interval enclosing the rational num/den."""
        q = Fraction(num, den); f = np.float64(num/den)
        lo = f if Fraction(float(f)) <= q else dn(f)
        hi = f if Fraction(float(f)) >= q else up(f)
        return I(lo, hi)

    KU = cI(41, 100); CU = cI(182751, 10**6)
    KL = cI(27, 100); CL = cI(72855, 10**6)

    def side_ok_ch(P, idx, sym, ch=32768):
        out = np.zeros(len(idx), bool)
        for c0 in range(0, len(idx), ch):
            out[c0:c0 + ch] = side_ok(P, idx[c0:c0 + ch], sym[c0:c0 + ch])
        return out

    def side_ok(P, idx, sym):
        """True where the parallelogram idx is proved to lie in the open part of R_sym described above."""
        al = I(P['lo'][idx], P['hi'][idx]); bt = I(-P['B'][idx], P['B'][idx])
        def lin(fx, ky, c):   # range of  x - ky*y + c  over the set (c=None: plain y)
            cx = I(P['cx'][idx]); cy = I(P['cy'][idx])
            ux = I(P['ux'][idx]); uy = I(P['uy'][idx]); sx = I(P['sx'][idx]); sy = I(P['sy'][idx])
            if fx is None:
                return cy + al*uy + bt*sy
            return (cx - ky*cy + c) + al*(ux - ky*uy) + bt*(sx - ky*sy)
        Fu = lin(1, KU, CU); Fl = lin(1, KL, -CL); Y = lin(None, None, None)
        pos = lambda F: F.lo > 0
        neg = lambda F: F.hi < 0
        ok1 = (pos(Fu) & pos(Fl)) | (pos(Y) & pos(Fu)) | (neg(Y) & pos(Fl))
        ok0 = (neg(Fu) & neg(Fl)) | (pos(Y) & neg(Fu)) | (neg(Y) & neg(Fl))
        return np.where(sym == 1, ok1, ok0)

    # =====================================================================================
    # Part 2.  Construction of the h-sets.  NOT rigorous and not part of the proof: it only
    # chooses the sets that Part 3 checks.  It is deterministic: it uses only elementwise
    # IEEE operations (+ - * / sqrt, comparisons, min/max), np.bincount (sequential sums)
    # and integer operations; no libm functions, no BLAS, no pairwise sums, no random numbers.
    # It is a float port of the offline search that produced the L = 23 certificate, run here
    # at word length L = 27 (8 past symbols, 18 future), followed by tailored copies of the sets
    # (function tailored_copies) wherever a transition between two of these sets fails.
    # =====================================================================================
    a, b = 1.4, 0.3
    M_PAST, N_FUT = 8, 18                       # words: 8 past symbols, current, 18 future
    L = M_PAST + N_FUT + 1                      # = 27
    N_ORB, N_STEP, N_BURN = 262144, 700, 300    # 262144 orbits x 674 coded points = 1.8e8 points
    TAU, MG, EPS, BFAC, KP = 0.005, 1e-6, 1e-11, 1.02, 8
    NREF, SHR_REF, NBIS = 1, 1, 30              # frame refinements, shrink rounds in them, bisections
    DEPTH_C, FR = 40, 1e-3                      # copies: number of generations, smallest part of a strip that is kept
    K_BASE, K_COPY = 16, 32                     # pieces per covering test
    CH = 32768                                  # chunk length for array work (fast temporaries)
    NPOW = 1500                                 # power iterations for the Collatz-Wielandt vector

    def gam(x, y):
        """float side of the partition curve: > 0 means symbol 1 (same curve as f_u, f_l)."""
        gu = -0.0839 + 0.41*(y - 0.2411)
        gl = -0.0072 + 0.27*(y + 0.2965)
        return x - np.where(y > 0, gu, gl)

    def Hf(x, y):
        return 1.0 + y - a*x*x, b*x

    def orbit_pass(tab=None, W=0):
        """N_ORB orbits from a fixed grid of initial points; pass 1 (tab None) marks the words
        that occur, pass 2 sums the points and unit unstable vectors per word (fixed order).
        In pass 2 tab is the sorted array of the words; the index of the first word of each orbit is found
        by binary search and the next ones through the table of successors (checked against the codes)."""
        Mk = (1 << L) - 1; R = N_FUT + 1
        x = (np.arange(N_ORB) + 0.5)/N_ORB - 0.5; y = np.zeros(N_ORB)
        vx = np.ones(N_ORB); vy = np.zeros(N_ORB)
        for i in range(N_BURN):
            vx, vy = (-2.8*x)*vx + vy, b*vx
            nr = np.sqrt(vx*vx + vy*vy); vx = vx/nr; vy = vy/nr
            x, y = Hf(x, y)
        if not (np.all(np.isfinite(x)) and np.all(np.abs(x) < 2)):
            raise SystemExit('construction: an orbit escaped')
        code = np.zeros(N_ORB, np.int64)
        if tab is None:
            flags = np.zeros(1 << L, bool)
            for j in range(N_STEP):
                code = ((code << 1) | (gam(x, y) > 0)) & Mk
                if j >= L - 1: flags[code] = True
                x, y = Hf(x, y)
            return flags
        bx = np.zeros((R, N_ORB)); by = np.zeros((R, N_ORB)); bux = np.zeros((R, N_ORB)); buy = np.zeros((R, N_ORB))
        acc = [np.zeros(W) for _ in range(5)]
        NB = 16                                  # steps per accumulation block
        kb = np.zeros((NB, N_ORB), np.int32); vb = np.zeros((4, NB, N_ORB)); nb_ = 0
        def flush(n):
            idx = kb[:n].ravel()
            acc[0] += np.bincount(idx, minlength=W)
            for i in range(4): acc[i + 1] += np.bincount(idx, vb[i, :n].ravel(), W)
        # successor table: index of ((word << 1) | bit) & Mk, or -1 if that is not a word
        nxt = (((tab << 1) & Mk)[:, None] | np.arange(2, dtype=np.int64)).ravel()
        si = np.minimum(np.searchsorted(tab, nxt), W - 1)
        succ = np.where(tab[si] == nxt, si, -1).reshape(W, 2)
        del nxt, si
        k = None
        for j in range(N_STEP):
            sg = np.where(vx < 0, -1.0, 1.0)
            r = j % R
            bx[r] = x; by[r] = y; bux[r] = vx*sg; buy[r] = vy*sg
            bit = gam(x, y) > 0
            code = ((code << 1) | bit) & Mk
            if j >= L - 1:                       # code = symbols j-L+1..j, centre point = time j-N_FUT
                c = (j - N_FUT) % R
                k = np.searchsorted(tab, code) if k is None else succ[k, bit.astype(np.intp)]
                if not (k.min() >= 0 and np.array_equal(tab[k], code)):
                    raise SystemExit('construction: a word of pass 2 is missing from pass 1')
                kb[nb_] = k
                vb[0, nb_] = bx[c]; vb[1, nb_] = by[c]; vb[2, nb_] = bux[c]; vb[3, nb_] = buy[c]
                nb_ += 1
                if nb_ == NB: flush(NB); nb_ = 0
            vx, vy = (-2.8*x)*vx + vy, b*vx
            nr = np.sqrt(vx*vx + vy*vy); vx = vx/nr; vy = vy/nr
            x, y = Hf(x, y)
        if nb_: flush(nb_)
        return acc

    def extents1(cx, cy, ux, uy, fbits):
        """float: largest interval around 0 of t with c + t u having the word's future symbols."""
        W = len(cx)
        def match(t):
            px = cx + t*ux; py = cy + t*uy; ok = np.ones(W, bool)
            with np.errstate(all='ignore'):
                for k in range(N_FUT + 1):
                    ok &= ((gam(px, py) > 0) == fbits[k]); px, py = Hf(px, py)
            return ok
        m0 = match(np.zeros(W)); res = []
        for sign in (-1, 1):
            t_in = np.zeros(W); t_out = np.full(W, np.nan); active = m0.copy()
            for it in range(60):
                t2 = t_in + sign*1e-5*(2.0**it); ok = match(t2)
                newout = active & ~ok; t_out[newout] = t2[newout]; active &= ok; t_in[active] = t2[active]
                if not active.any(): break
            for it in range(NBIS):
                tm = (t_in + t_out)/2; ok = match(tm)
                t_in = np.where(ok, tm, t_in); t_out = np.where(ok, t_out, tm)
            res.append(t_in)
        return m0, res[0], res[1]

    def extents(cx, cy, ux, uy, fbits):
        W = len(cx); m0 = np.zeros(W, bool); elo = np.zeros(W); ehi = np.zeros(W)
        for c0 in range(0, W, CH):
            sl = slice(c0, c0 + CH)
            m0[sl], elo[sl], ehi[sl] = extents1(cx[sl], cy[sl], ux[sl], uy[sl], fbits[:, sl])
        return m0, elo, ehi

    def qcoef1(P, s_, t_, ac):
        """float coefficients of al', be' (same formulas as quad_coeffs)"""
        cx, cy, ux, uy, sx, sy = (P[k][s_] for k in ('cx', 'cy', 'ux', 'uy', 'sx', 'sy'))
        cjx, cjy, tux, tuy, tsx, tsy = (P[k][t_] for k in ('cx', 'cy', 'ux', 'uy', 'sx', 'sy'))
        X0 = cx + ac*ux
        dx0 = (1.0 + cy + ac*uy) - a*(X0*X0) - cjx
        dx_s = uy - 2.8*X0*ux; dx_t = sy - 2.8*X0*sx
        dx_ss = -(a*ux*ux); dx_st = -(2.8*ux*sx); dx_tt = -(a*sx*sx)
        dy0 = b*X0 - cjy; dy_s = b*ux; dy_t = b*sx
        iD = 1.0/(tux*tsy - tuy*tsx)
        al = [(tsy*dx0 - tsx*dy0)*iD, (tsy*dx_s - tsx*dy_s)*iD, (tsy*dx_t - tsx*dy_t)*iD,
              (tsy*dx_ss)*iD, (tsy*dx_st)*iD, (tsy*dx_tt)*iD]
        be = [(tux*dy0 - tuy*dx0)*iD, (tux*dy_s - tuy*dx_s)*iD, (tux*dy_t - tuy*dx_t)*iD,
              (-(tuy*dx_ss))*iD, (-(tuy*dx_st))*iD, (-(tuy*dx_tt))*iD]
        return al, be

    def qcoef(P, s_, t_, ac):
        if len(s_) <= CH: return qcoef1(P, s_, t_, ac)
        al = [np.empty(len(s_)) for _ in range(6)]; be = [np.empty(len(s_)) for _ in range(6)]
        for c0 in range(0, len(s_), CH):
            sl = slice(c0, c0 + CH)
            a1, b1 = qcoef1(P, s_[sl], t_[sl], ac[sl])
            for i in range(6): al[i][sl] = a1[i]; be[i][sl] = b1[i]
        return al, be

    def evq_pt(q, s, tB):
        """float version of eval_quad at one value s, |t| <= tB"""
        c0 = q[0] + q[1]*s + q[3]*(s*s); ct = np.abs(q[2] + q[4]*s)*tB; q5 = q[5]*(tB*tB)
        return c0 - ct + np.minimum(q5, 0.0), c0 + ct + np.maximum(q5, 0.0)

    def bprep(P, s_, t_, ei, tbx):
        """Per edge ei: summary (Ms, Cs) of the KP pieces of check_cover that meet the target
        strip for every source thickness, and the list of pieces that meet it for some
        thickness up to tbx (evaluated in each iteration of compute_B)."""
        n = len(ei); K = KP
        Ms = np.full(n, -np.inf); Cs = np.zeros(n); a5 = np.zeros(n); b5 = np.zeros(n)
        uq = []
        for e0 in range(0, n, CH):
            ec = ei[e0:e0 + CH]; ss = s_[ec]; tt = t_[ec]; tx = tbx[e0:e0 + CH]
            ac = (P['lo'][ss] + P['hi'][ss])*0.5
            al, be = qcoef1(P, ss, tt, ac)
            S0 = P['lo'][ss] - ac; S1 = P['hi'][ss] - ac
            loj = P['lo'][tt]; hij = P['hi'][tt]
            ca5 = np.abs(al[5]); a5[e0:e0 + CH] = ca5; b5[e0:e0 + CH] = np.abs(be[5])
            ms = np.full(len(ec), -np.inf); cs = np.zeros(len(ec))
            for q in range(K):
                p0 = S0 + (S1 - S0)*q/K; p1 = S0 + (S1 - S0)*(q + 1)/K
                sm = (p0 + p1)*0.5; r = (p1 - p0)*0.5
                c = al
                c0 = c[0] + c[1]*sm + c[3]*(sm*sm); lin = r*np.abs(c[1] + 2.0*c[3]*sm); q3 = c[3]*(r*r)
                Al = c0 - lin + np.minimum(q3, 0.0); Ah = c0 + lin + np.maximum(q3, 0.0)
                Ac = np.abs(c[2] + c[4]*sm) + r*np.abs(c[4])
                c = be
                c0 = c[0] + c[1]*sm + c[3]*(sm*sm); lin = r*np.abs(c[1] + 2.0*c[3]*sm); q3 = c[3]*(r*r)
                Mq = np.maximum(-(c0 - lin + np.minimum(q3, 0.0)), c0 + lin + np.maximum(q3, 0.0))
                Bc = np.abs(c[2] + c[4]*sm) + r*np.abs(c[4])
                sure = (Ah >= loj) & (Al <= hij)
                ms = np.where(sure, np.maximum(ms, Mq), ms); cs = np.where(sure, np.maximum(cs, Bc), cs)
                wx = (Ac + ca5*tx)*tx
                maybe = ~sure & (Ah + wx >= loj) & (Al - wx <= hij)
                e = np.nonzero(maybe)[0]
                uq.append((ec[e], Al[e], Ah[e], Ac[e], Mq[e], Bc[e], loj[e], hij[e]))
            Ms[e0:e0 + CH] = ms; Cs[e0:e0 + CH] = cs
        U = [np.concatenate([x[i] for x in uq]) for i in range(8)]
        return Ms, Cs, a5, b5, U

    def compute_B(P, s_, t_, W, B0=None, Binit=1e-13):
        """B_t = BFAC * max over incoming edges and over the KP pieces that meet the target strip
        of (an upper bound of) the float version of the |be'| enclosure of check_cover;
        fixed-point iteration.  If the final B_s exceeds the thickness bound used by bprep on
        some edge, those edges are prepared again with a larger bound and the iteration goes on."""
        E = len(s_)
        tbx = np.full(E, 3e-4) if B0 is None else np.maximum(4.0*B0[s_], 1e-6)
        Ms, Cs, a5, b5, U = bprep(P, s_, t_, np.arange(E), tbx)
        has = Ms > -np.inf; Ms = np.where(has, Ms, 0.0)
        Bv = np.full(W, Binit) if B0 is None else B0.copy()
        for rep in range(20):
            ue, uAl, uAh, uAc, uM, uBc, uloj, uhij = U
            ua5 = a5[ue]; ub5 = b5[ue]
            for it in range(60):
                tB = np.minimum(Bv[s_], tbx)
                mb = np.where(has, Ms + (Cs + b5*tB)*tB, 0.0)
                ut = tB[ue]; ca = uAc*ut + ua5*(ut*ut)
                hit = (uAh + ca >= uloj) & (uAl - ca <= uhij)
                np.maximum.at(mb, ue[hit], (uM + (uBc + ub5*ut)*ut)[hit])
                nb = np.full(W, Binit); np.maximum.at(nb, t_, mb*BFAC)
                conv = np.allclose(nb, Bv, rtol=1e-4); Bv = nb
                if conv: break
            over = Bv[s_] > tbx
            if not over.any(): break
            oi = np.nonzero(over)[0]; tbx[oi] = 4.0*Bv[s_][oi]
            U2 = bprep(P, s_, t_, oi, tbx[oi])[4]
            km = ~over[U[0]]
            U = [np.concatenate([u[km], u2]) for u, u2 in zip(U, U2)]
        return Bv

    def shrink(P, src, dst, keep, lo0, hi0, W, rounds=3):
        """Shrink every target strip to fit inside the images of its incoming sets (margin EPS);
        an incoming edge is dropped when keeping it would cost the target more than TAU of its
        length.  Alternates with compute_B."""
        P['lo'] = lo0.copy(); P['hi'] = hi0.copy(); P['B'] = np.full(W, 1e-13)
        keep = keep.copy()
        for rnd in range(rounds):
            k = np.nonzero(keep)[0]
            P['B'] = compute_B(P, src[k], dst[k], W, B0=(None if rnd == 0 else P['B']))
            s0 = src[k]; t0 = dst[k]
            ac = (P['lo'][s0] + P['hi'][s0])*0.5
            al, _ = qcoef(P, s0, t0, ac); tB = P['B'][s0]
            E = len(k); loc = np.ones(E, bool)
            jl = np.zeros(E); jh = np.zeros(E)
            lo = P['lo']; hi = P['hi']
            dirty = np.arange(E); check = dirty
            for it in range(5000):
                # images of the exit edges, for the edges whose source changed
                for d0 in range(0, len(dirty), CH):
                    d = dirty[d0:d0 + CH]
                    alk = [c[d] for c in al]; tk = tB[d]; sd = s0[d]
                    Llo, Lhi = evq_pt(alk, lo[sd] - ac[d], tk); Rlo, Rhi = evq_pt(alk, hi[sd] - ac[d], tk)
                    pres = (Lhi + Llo) < (Rhi + Rlo)
                    jl[d] = np.where(pres, Lhi, Rhi) + EPS; jh[d] = np.where(pres, Rlo, Llo) - EPS
                d = dirty
                # coverage, for the edges whose source or target changed
                c = check; t_ = t0[c]
                lo_t = lo[t_]; hi_t = hi[t_]; cur = hi_t - lo_t
                cv = (np.minimum(jh[c], hi_t) - np.maximum(jl[c], lo_t))/np.maximum(cur, 1e-300)
                bad = (cv < 1 - TAU) | (cur <= 0)
                loc[c[bad]] = False
                isd = np.zeros(E, bool); isd[d] = True
                ap = c[~bad & isd[c]]
                ta = t0[ap]
                olo = lo[ta]; ohi = hi[ta]
                np.maximum.at(lo, ta, jl[ap]); np.minimum.at(hi, ta, jh[ap])
                chs = ta[(lo[ta] != olo) | (hi[ta] != ohi)]
                if not bad.any() and len(chs) == 0: break
                chg = np.zeros(W, bool); chg[chs] = True
                dirty = np.nonzero(loc & chg[s0])[0]
                check = np.nonzero(loc & (chg[s0] | chg[t0]))[0]
            P['lo'] = lo; P['hi'] = hi
            keep[k[~loc]] = False
            alive = P['hi'] > P['lo']; keep &= alive[src] & alive[dst]
        k = np.nonzero(keep)[0]
        P['B'] = compute_B(P, src[k], dst[k], W, B0=P['B'])
        return keep

    def refine_frames(P, src, dst, keep):
        """u_t := direction of the sum of the chords of the images of the incoming sets."""
        k = np.nonzero(keep)[0]; s, t = src[k], dst[k]
        p1 = Hf(P['cx'][s] + P['lo'][s]*P['ux'][s], P['cy'][s] + P['lo'][s]*P['uy'][s])
        p2 = Hf(P['cx'][s] + P['hi'][s]*P['ux'][s], P['cy'][s] + P['hi'][s]*P['uy'][s])
        dx = p2[0] - p1[0]; dy = p2[1] - p1[1]
        sg = np.where(dx*P['ux'][t] + dy*P['uy'][t] < 0, -1.0, 1.0); dx = dx*sg; dy = dy*sg
        W = len(P['cx'])
        ax = np.bincount(t, dx, W); ay = np.bincount(t, dy, W); nr = np.sqrt(ax*ax + ay*ay)
        has = nr > 0
        ux = np.where(has, ax/np.where(has, nr, 1.0), P['ux']); uy = np.where(has, ay/np.where(has, nr, 1.0), P['uy'])
        return ux, uy

    def side_caps(P, idx, sym, margin):
        """float: largest alpha-subinterval of [lo,hi] on which the strip lies on the right side."""
        lo = P['lo'][idx]; hi = P['hi'][idx]; B = P['B'][idx]
        cx, cy, ux, uy, sx, sy = (P[k][idx] for k in ('cx', 'cy', 'ux', 'uy', 'sx', 'sy'))
        def F(kind):
            if kind == 'y': return cy, uy, sy
            if kind == 'u': return cx - 0.41*cy + 0.182751, ux - 0.41*uy, sx - 0.41*sy
            return cx - 0.27*cy - 0.072855, ux - 0.27*uy, sx - 0.27*sy
        def interval(cons):
            a0 = lo.copy(); a1 = hi.copy()
            for kind, sgn in cons:
                f0, fa, fb = F(kind)
                f0 = sgn*f0; fa = sgn*fa; rhs = np.abs(fb)*B + margin - f0
                with np.errstate(all='ignore'):
                    t = rhs/fa
                a0 = np.where(fa > 0, np.maximum(a0, t), a0)
                a1 = np.where(fa < 0, np.minimum(a1, t), a1)
                a1 = np.where((fa == 0) & (rhs >= 0), -np.inf, a1)
            return a0, a1
        opts1 = [[('u', 1), ('l', 1)], [('y', 1), ('u', 1)], [('y', -1), ('l', 1)]]
        opts0 = [[('u', -1), ('l', -1)], [('y', 1), ('u', -1)], [('y', -1), ('l', -1)]]
        best0 = np.full(len(idx), np.nan); best1 = np.full(len(idx), np.nan); bl = np.full(len(idx), -1.0)
        for o1, o0 in zip(opts1, opts0):
            A1 = interval(o1); A0 = interval(o0)
            a0 = np.where(sym == 1, A1[0], A0[0]); a1 = np.where(sym == 1, A1[1], A0[1])
            ln = a1 - a0; better = ln > bl
            best0 = np.where(better, a0, best0); best1 = np.where(better, a1, best1); bl = np.where(better, ln, bl)
        return best0, best1

    def debruijn(words):
        W = len(words); mask = (1 << (L - 1)) - 1; base = (words & mask) << 1; src = []; dst = []
        for xb in (0, 1):
            tgt = base | xb; pos = np.minimum(np.searchsorted(words, tgt), W - 1); okk = words[pos] == tgt
            src.append(np.nonzero(okk)[0]); dst.append(pos[okk])
        return np.concatenate(src), np.concatenate(dst)

    def construct():
        # words and per-word means of points and unstable directions
        flags = orbit_pass()
        words = np.nonzero(flags)[0].astype(np.int64)
        del flags
        W = len(words)
        acc = orbit_pass(words, W)      # sorted words: index of a code by binary search (no table of size 2^L)
        cnt = acc[0]
        say(f'construction: {W} words of length {L} on {int(cnt.sum())} trajectory points '
            f'({time.time()-T0:.1f} s)')
        cx = acc[1]/cnt; cy = acc[2]/cnt; ux = acc[3]/cnt; uy = acc[4]/cnt
        nr = np.sqrt(ux*ux + uy*uy); ux = ux/nr; uy = uy/nr
        sx, sy = stable_dirs_ch(cx, cy)
        P = dict(cx=cx, cy=cy, ux=ux, uy=uy, sx=sx, sy=sy)
        fut = words & ((1 << (N_FUT + 1)) - 1)
        fbits = np.array([(fut >> (N_FUT - k)) & 1 for k in range(N_FUT + 1)]).astype(bool)
        sym = (words >> N_FUT) & 1
        src, dst = debruijn(words)
        # frame refinement
        for ref in range(NREF):
            m0, elo, ehi = extents(P['cx'], P['cy'], P['ux'], P['uy'], fbits)
            hull = ehi - elo
            keep = shrink(P, src, dst, m0[src] & m0[dst], elo + MG*hull, ehi - MG*hull, W, rounds=SHR_REF)
            P['ux'], P['uy'] = refine_frames(P, src, dst, keep)
            say(f'construction: frame refinement {ref + 1} of {NREF} ({time.time()-T0:.1f} s)')
        # final extents, with cuts where a strip crosses the partition curve
        m0, elo, ehi = extents(P['cx'], P['cy'], P['ux'], P['uy'], fbits)
        hull = ehi - elo
        caplo = np.full(W, -np.inf); caphi = np.full(W, np.inf); dead = ~m0
        for rnd in range(12):
            lo0 = np.maximum(elo + MG*hull, caplo); hi0 = np.minimum(ehi - MG*hull, caphi)
            bk = m0[src] & m0[dst] & ~dead[src] & ~dead[dst]
            keep = shrink(P, src, dst, bk, lo0, hi0, W)
            k = np.nonzero(keep)[0]; used = np.unique(np.concatenate([src[k], dst[k]]))
            ok = side_ok_ch(P, used, sym[used])
            if ok.all(): break
            bi = used[~ok]
            a0, a1 = side_caps(P, bi, sym[bi], 1e-12)
            pad = 1e-3*(P['hi'][bi] - P['lo'][bi])
            caplo[bi] = np.maximum(caplo[bi], a0 + pad); caphi[bi] = np.minimum(caphi[bi], a1 - pad)
            dead[bi[caphi[bi] <= caplo[bi]]] = True
        say(f'construction: extents and widths ({time.time()-T0:.1f} s)')
        # keep the sets that are usable (the checks of Part 3 are repeated on all of them)
        fin = np.ones(W, bool)
        for key in ('cx', 'cy', 'ux', 'uy', 'sx', 'sy', 'lo', 'hi', 'B'):
            fin &= np.isfinite(P[key])
        sel = fin & (P['lo'] < P['hi']) & (P['B'] > 0)
        det = I(P['ux'])*I(P['sy']) - I(P['uy'])*I(P['sx'])
        sel &= (det.lo > 0) | (det.hi < 0)
        idx = np.nonzero(sel)[0]
        sel[idx] = side_ok_ch(P, idx, sym[idx])
        idx = np.nonzero(sel)[0]
        return words[idx], {key: P[key][idx].copy() for key in KEYS}

    # Tailored copies.  If the image of a set i crosses only a part of the strip of the next word j, the transition
    # i -> j fails.  It is replaced by i -> j*, where j* is a new set with the same word j: the part of the strip that
    # the image does cross, with its own frame (chord of the image) and thickness.  The image of j* crosses the strips
    # of the successors of j or a part of them, which gives further copies.  (Right-resolving copies: Cameron-Lyons,
    # #332512, who credits RickyDash, desk note 2902739.)
    KEYS = ('cx', 'cy', 'ux', 'uy', 'sx', 'sy', 'lo', 'hi', 'B')

    def exits(P, s, T):
        """float: interval of al' crossed by the images of the sets s (all thicknesses) in the frames T, and the
        coefficients of al', be' with the parameter interval and thickness of the source"""
        n = len(s); Q = {k: np.concatenate([P[k][s], T[k]]) for k in KEYS}
        i0 = np.arange(n); ac = (Q['lo'][i0] + Q['hi'][i0])*0.5
        al, be = qcoef(Q, i0, i0 + n, ac); tB = Q['B'][i0]; S0 = Q['lo'][i0] - ac; S1 = Q['hi'][i0] - ac
        Llo, Lhi = evq_pt(al, S0, tB); Rlo, Rhi = evq_pt(al, S1, tB)
        pres = (Lhi + Llo) < (Rhi + Rlo)
        return np.where(pres, Lhi, Rhi), np.where(pres, Rlo, Llo), al, be, S0, S1, tB

    def be_range(al, be, S0, S1, tB, lo, hi, K=32):
        """float: range of be' on the pieces of the source whose al' meets [lo, hi]"""
        bl = np.full(len(lo), np.inf); bh = np.full(len(lo), -np.inf)
        def rng(c, sm, r):
            c0 = c[0] + c[1]*sm + c[3]*(sm*sm)
            w = r*np.abs(c[1] + 2.0*c[3]*sm) + (np.abs(c[2] + c[4]*sm) + r*np.abs(c[4]))*tB
            q3 = c[3]*(r*r); q5 = c[5]*(tB*tB)
            return c0 - w + np.minimum(q3, 0.0) + np.minimum(q5, 0.0), c0 + w + np.maximum(q3, 0.0) + np.maximum(q5, 0.0)
        for q in range(K):
            p0 = S0 + (S1 - S0)*q/K; p1 = S0 + (S1 - S0)*(q + 1)/K; sm = (p0 + p1)*0.5; r = (p1 - p0)*0.5
            Al, Ah = rng(al, sm, r); Bl, Bh = rng(be, sm, r); hit = (Ah >= lo) & (Al <= hi)
            bl = np.where(hit, np.minimum(bl, Bl), bl); bh = np.where(hit, np.maximum(bh, Bh), bh)
        return bl, bh

    def tailor(P, s, j):
        """float: the copies j* for the transitions s -> j, and True where a part larger than FR of the strip is crossed"""
        T = {k: P[k][j].copy() for k in KEYS}; len0 = T['hi'] - T['lo']; e = 1e-12
        jl, jh, al, be, S0, S1, tB = exits(P, s, T)
        lo = np.maximum(T['lo'], jl + e); hi = np.minimum(T['hi'], jh - e); good = (hi - lo) > FR*len0
        def solve(v):                            # parameter of the centre line with al' = v (bisection)
            inc = al[0] + al[1]*S1 + al[3]*S1*S1 > al[0] + al[1]*S0 + al[3]*S0*S0; p = S0.copy(); q = S1.copy()
            for _ in range(50):
                m = (p + q)*0.5; f = al[0] + al[1]*m + al[3]*m*m
                left = np.where(inc, f < v, f > v); p = np.where(left, m, p); q = np.where(left, q, m)
            return (p + q)*0.5
        t0 = solve(lo); t1 = solve(hi)
        b0 = be[0] + be[1]*t0 + be[3]*t0*t0; b1 = be[0] + be[1]*t1 + be[3]*t1*t1
        x0 = T['cx'] + lo*T['ux'] + b0*T['sx']; y0 = T['cy'] + lo*T['uy'] + b0*T['sy']
        x1 = T['cx'] + hi*T['ux'] + b1*T['sx']; y1 = T['cy'] + hi*T['uy'] + b1*T['sy']
        dx = x1 - x0; dy = y1 - y0; nr = np.sqrt(dx*dx + dy*dy); nr = np.where(nr > 0, nr, 1.0)
        N = {k: T[k].copy() for k in KEYS}
        N['cx'] = (x0 + x1)*0.5; N['cy'] = (y0 + y1)*0.5
        N['ux'] = np.where(good, dx/nr, T['ux']); N['uy'] = np.where(good, dy/nr, T['uy'])
        N['sx'], N['sy'] = stable_dirs(N['cx'], N['cy'])
        jl, jh, al, be, S0, S1, tB = exits(P, s, N)
        lo = np.maximum(-nr*0.5, jl + e); hi = np.minimum(nr*0.5, jh - e); good &= (hi - lo) > 0.5*FR*len0
        bl, bh = be_range(al, be, S0, S1, tB, lo, hi); good &= np.isfinite(bl) & np.isfinite(bh)
        bm = np.where(good, (bl + bh)*0.5, 0.0)
        N['cx'] = N['cx'] + bm*N['sx']; N['cy'] = N['cy'] + bm*N['sy']
        N['lo'] = lo; N['hi'] = hi; N['B'] = np.where(good, (bh - bl)*0.5, 1.0)*1.05 + 1e-15
        return N, good

    def covers(P, i, j, K):
        ok = np.zeros(len(i), bool)
        for c0 in range(0, len(i), CH): ok[c0:c0 + CH] = check_cover(P, i[c0:c0 + CH], j[c0:c0 + CH], K)
        return ok

    def tailored_copies(words, P):
        """Returns the word index and data of all sets (first the sets of the words, then the copies) and the edges."""
        W = len(words); sym = (words >> N_FUT) & 1
        src, dst = debruijn(words); ok = covers(P, src, dst, K_BASE)
        succ = np.full((W, 2), -1); succ[src, words[dst] & 1] = dst
        wo = np.arange(W); E = [(src[ok], dst[ok])]; fs, fj = src[~ok], dst[~ok]; nf0 = len(fs)
        for gen in range(DEPTH_C):
            if len(fs) == 0: break
            N, good = tailor(P, fs, fj); g = np.flatnonzero(good); ids = len(wo) + np.arange(len(g))
            P = {k: np.concatenate([P[k], N[k][g]]) for k in KEYS}; wo = np.concatenate([wo, fj[g]])
            sd = side_ok(P, ids, sym[wo[ids]])
            if not sd.all():                     # cut the copies that cross the partition curve
                t = ids[~sd]; a0, a1 = side_caps(P, t, sym[wo[t]], 1e-12)
                pad = 1e-3*(P['hi'][t] - P['lo'][t]); a0 = a0 + pad; a1 = a1 - pad; v = a1 > a0
                P['lo'][t[v]] = a0[v]; P['hi'][t[v]] = a1[v]; sd[~sd] = side_ok(P, t, sym[wo[t]])
            k = covers(P, fs[g], ids, K_COPY) & sd
            E.append((fs[g][k], ids[k])); new = ids[k]; jn = wo[new]
            s2 = np.concatenate([new, new]); j2 = np.concatenate([succ[jn, 0], succ[jn, 1]])
            m = j2 >= 0; s2 = s2[m]; j2 = j2[m]; full = covers(P, s2, j2, K_COPY)
            E.append((s2[full], j2[full])); fs = s2[~full]; fj = j2[~full]
        say(f'construction: {W} sets of words, {nf0} of {len(src)} transitions fail and are replaced; '
            f'{len(wo) - W} tailored copies ({time.time()-T0:.1f} s)')
        return wo, P, np.concatenate([x[0] for x in E]), np.concatenate([x[1] for x in E])

    # =====================================================================================
    # Part 3.  Verification of the sets and edges built in Part 2.  Everything the proof uses is
    # checked here again, for the final list of sets and the final list of edges.
    # =====================================================================================
    say('Henon map H(x,y) = (1 + y - (7/5) x^2, (3/10) x): certified lower bound for h_top(H|K)')
    base_words, D = construct()
    wo, D, src, dst = tailored_copies(base_words, D)
    # sets that lie on no cycle do not matter: drop the ones without a way in or out (only saves time)
    live = np.ones(len(wo), bool)
    for _ in range(200):
        e = live[src] & live[dst]; src = src[e]; dst = dst[e]
        nl = (np.bincount(src, minlength=len(wo)) > 0) & (np.bincount(dst, minlength=len(wo)) > 0)
        if np.array_equal(nl, live): break
        live = nl
    new = np.cumsum(live) - 1; e = live[src] & live[dst]; src = new[src[e]]; dst = new[dst[e]]
    words = base_words[wo[live]]                # word of every set; several sets may carry the same word
    P = {key: np.array(D[key][live], dtype=np.float64) for key in KEYS}
    del D, wo
    nset = len(words); nf = N_FUT
    if not (0 < nf < L <= 62): raise SystemExit('FAIL: word length')
    if not (nset > 0 and words.min() >= 0 and words.max() < 2**L):
        raise SystemExit('FAIL: words are not words of length L')
    for key in P:
        if len(P[key]) != nset or not np.all(np.isfinite(P[key])): raise SystemExit('FAIL: data')
    if not (np.all(P['lo'] < P['hi']) and np.all(P['B'] > 0)): raise SystemExit('FAIL: degenerate set')
    det = I(P['ux'])*I(P['sy']) - I(P['uy'])*I(P['sx'])
    if not np.all((det.lo > 0) | (det.hi < 0)): raise SystemExit('FAIL: degenerate frame')
    say(f'{nset} h-sets (parallelograms) with words of length L = {L} ({time.time()-T0:.1f} s)')

    # 1. every h-set lies in the open part of R_sigma, sigma = current symbol of its word
    sym = (words >> nf) & 1
    if not side_ok_ch(P, np.arange(nset), sym).all():
        raise SystemExit('FAIL: an h-set is not on the side of its symbol')
    say(f'side condition: all {nset} h-sets lie strictly on the side of the curve given by '
        f'their current symbol ({time.time()-T0:.1f} s)')

    # 2. edges i -> j: the word of j is the word of i shifted by one symbol; from every set there is at most
    #    one edge for each appended symbol; and the covering relation N_i => N_j holds
    mask = (1 << (L - 1)) - 1
    if not (len(src) == len(dst) > 0 and src.min() >= 0 and dst.min() >= 0 and max(src.max(), dst.max()) < nset):
        raise SystemExit('FAIL: edge list')
    if not np.array_equal(words[dst] >> 1, words[src] & mask): raise SystemExit('FAIL: an edge is not a shift')
    if np.bincount(2*src + (words[dst] & 1)).max() > 1: raise SystemExit('FAIL: two edges with the same appended symbol')
    ok = covers(P, src, dst, K_COPY)
    src = src[ok]; dst = dst[ok]
    say(f'covering relations: {ok.sum()} of {len(ok)} edges verified ({time.time()-T0:.1f} s)')

    # fingerprint of the construction (information only, not used by the proof)
    hsh = hashlib.sha256()
    hsh.update(words.astype('<i8').tobytes())
    for key in KEYS:
        hsh.update(P[key].astype('<f8').tobytes())
    hsh.update(src.astype('<i8').tobytes()); hsh.update(dst.astype('<i8').tobytes())
    digest = hsh.hexdigest()[:32]

    # 3. spectral radius of the matrix A (A[i,j] = 1 iff i -> j is a verified edge).
    #    Collatz-Wielandt: if v >= 0, v != 0 is an integer vector with (A v)_i * q >= p * v_i
    #    for all i, then rho(A) >= p/q.  Checked in exact integer arithmetic (v_i = 0 allowed).
    if len(src) == 0: raise SystemExit('FAIL: no covering relation verified')
    v = np.ones(nset)
    for it in range(NPOW):
        w = np.bincount(src, weights=v[dst], minlength=nset)
        w = w/w.max(); v = 0.5*(v + w)
    if not np.all(np.isfinite(v)): raise SystemExit('FAIL: power iteration')
    w = np.bincount(src, weights=v[dst], minlength=nset)
    q = 10**12
    p = int(float((w*v).sum()/(v*v).sum())*(1 - 2e-11)*q)       # Rayleigh quotient of the approximate eigenvector, a little less
    V = np.floor(v*2.0**50).astype(np.int64)
    for it in range(2000):                      # lower the entries that violate the inequality until none is left
        AV = np.zeros(nset, dtype=np.int64); np.add.at(AV, src, V[dst])        # at most 2 terms <= 2^50
        cap = np.floor(AV*(q/p)*(1 - 1e-15)).astype(np.int64)
        if not (V > cap).any(): break
        V = np.minimum(V, cap)
    AV = np.zeros(nset, dtype=np.int64); np.add.at(AV, src, V[dst])
    if not (V.min() >= 0 and 0 < V.max() <= 2**50 and np.bincount(src).max() <= 2):
        raise SystemExit('FAIL: vector range')   # so the sums AV are <= 2^51, exact in int64
    AVl = AV.tolist(); Vl = V.tolist()   # Python integers: the products below are exact
    if not all(x*q >= p*y for x, y in zip(AVl, Vl)):
        raise SystemExit('FAIL: Collatz-Wielandt inequality')
    say(f'Collatz-Wielandt: (A v)_i >= c v_i for all i, c = {p}/{q}, so rho(A) >= {p/q:.12f}, {it} corrections '
        f'({time.time()-T0:.1f} s)')

    # 4. h_top(H|K) >= log rho(A) >= log(p/q); the logarithm is enclosed by mpmath interval arithmetic
    mpmath.iv.dps = 40
    lg = mpmath.iv.log(mpmath.iv.mpf(p)/q)
    man, ex = mpmath.mpf(lg.a).man_exp      # exact binary value of the lower end
    lo = Fraction(int(man))*Fraction(2)**int(ex)
    k8 = int(lo*10**8)                      # floor, since lo > 0
    if not (k8 > 0 and Fraction(k8, 10**8) <= lo): raise SystemExit('FAIL: rounding')
    l_str = f'0.{k8:08d}'
    if Fraction(l_str) != Fraction(k8, 10**8): raise SystemExit('FAIL: rounding')
    say(f'log(p/q) in [{mpmath.nstr(mpmath.mpf(lg.a), 15)}, {mpmath.nstr(mpmath.mpf(lg.b), 15)}]')
    ref = dict(kv.split(':', 1) for kv in LOWER_DATA.split(';') if ':' in kv)
    same = (ref.get('sha') == digest)
    say(f'construction fingerprint {digest}: '
        + ('identical to the reference run' if same else
           f'differs from the reference run (reference value {ref.get("l", "?")}); the checks above '
           f'apply to the sets of this run, so the value below is still proved'))
    say(f'h_top(H|K) >= {l_str}  (total {time.time()-T0:.1f} s)')
    return l_str


def main():
    lo = lower_bound()
    hi = upper_bound()
    log("h in [%s, %s]" % (lo, hi))
    print(json.dumps({"interval": [lo, hi]}))


if __name__ == "__main__":
    main()
    sys.stdout.flush()
