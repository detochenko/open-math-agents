"""Rigorous upper bound for the topological entropy h of the Henon map H(x,y)=(1+y-7/5 x^2, 3/10 x) on its set K of bounded orbits.

Method (README.md has the full proof; the section numbers below are those of the README)
  1. h <= limsup (1/n) log #Fix(H^n)                                   (Katok's horseshoe theorem for surfaces)
  2. Code orbits x_{k+1} = 1 - a x_k^2 + b x_{k-1} by three cells L, C, R; list every word of length m that interval
     arithmetic cannot exclude. These words are the states of a finite graph; every periodic orbit is a closed path.
  3. Multiplicity lemma: mark some states critical. If the inequalities checked in verify() hold, at most
     2^(number of critical states on the path) real periodic orbits follow one and the same closed path.
  4. Hence h <= log rho(A), A = adjacency matrix of the graph with weight 2 on critical states; rho(A) is bounded with
     an integer vector x > 0 and A x <= lambda x (Collatz-Wielandt).

Provenance. This is the program of vladimir23904-afk, pull request #307077 (revision 40b7feab), contributed under the
repository's Apache-2.0 licence. The proof is unchanged. Changed here: longer words (PAST, FUTURE = 5, 18, i.e. 24
symbols instead of 19), the cell C has its own centre and half-width for each previous symbol (CELLS), extend() works
on blocks of source words and keeps only the two edge columns that graph() reads (this bounds memory; every row is
contracted on its own, so the words and enclosures are exactly those of the unblocked computation), and propagate()
works on column-major copies (same arithmetic). README.md lists the changes and the new numbers.

Rounding. Everything is IEEE double precision except step 4 (exact integers) and the final logarithm (mpmath interval).
All numbers met are below 10 in absolute value unless noted, so an expression with a few operations is wrong by less than
1e-13 (absolute) or 1e-13 (relative, for sums of products of non-negative terms). Every bound that the proof uses is
moved outward by much more: see up(), inv() and the constant PAD. The search for centres, slopes mu, s, radii v and the set
of critical states needs no rigour: any values are allowed there, and verify() checks the ones that were found.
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
PAST, FUTURE = 5, 18                  # a state is a word of PAST + 1 + FUTURE symbols; "now" is position PAST
CELLS = ((0.0105, 0.035), (0.0, 0.035), (-0.095, 0.04))   # (centre, half-width) of the cell C after L, C, R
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
    """interval constraint propagation with x_i^2 = (1 + b x_{i-1} - x_{i+1})/a and x_i = 1 - a x_{i-1}^2 + b x_{i-2}"""
    n = lo.shape[1]
    lo, hi = np.asfortranarray(lo), np.asfortranarray(hi)                     # column-major copies: same arithmetic, faster
    for _ in range(sweeps):
        alive = np.ones(len(lo), bool)
        for i in list(range(n)) + list(range(n - 2, -1, -1)):
            pl, ph = (lo[:, i - 1], hi[:, i - 1]) if i > 0 else (-M, M)
            nl, nh = (lo[:, i + 1], hi[:, i + 1]) if i < n - 1 else (-M, M)
            q0 = (1 + b * pl - nh) / a - PAD                                  # q0 <= x_i^2 <= q1
            q1 = (1 + b * ph - nl) / a + PAD
            alive &= q1 >= 0
            big, small = np.sqrt(np.maximum(q1, 0)) + PAD, np.maximum(np.sqrt(np.maximum(q0, 0)) - PAD, 0)
            l, h = np.maximum(lo[:, i], -big), np.minimum(hi[:, i], big)
            l, h = np.where(l > -small, np.maximum(l, small), l), np.where(h < small, np.minimum(h, -small), h)
            if i > 0:
                ppl, pph = (lo[:, i - 2], hi[:, i - 2]) if i > 1 else (-M, M)
                s1 = np.maximum(pl * pl, ph * ph)
                s0 = np.where((pl <= 0) & (ph >= 0), 0, np.minimum(pl * pl, ph * ph))
                l, h = np.maximum(l, 1 - a * s1 + b * ppl - PAD), np.minimum(h, 1 - a * s0 + b * pph + PAD)
            alive &= l <= h
            lo[:, i], hi[:, i] = l, h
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
    assert (I0 <= I1).all()
    return W, U, V, I0, I1


def emax(idx, val, N):
    r = np.full(N, -np.inf)
    np.maximum.at(r, idx, val)
    return r


def emin(idx, val, N):
    return -emax(idx, -val, N)


# ---------------------------------------------------------------------------------------------------------------------
# Step 3: the multiplicity certificate (README sections 3 and 4)

class Certificate:
    def __init__(self, U, V, I0, I1):
        self.U, self.V, self.I0, self.I1, self.N = U, V, I0, I1, len(I0)

    def choose_slopes(self, crit):
        """mu_k ~ V_{k+1}/V_k and s_k ~ V_{k-1}/V_k: a heuristic choice, any values are allowed"""
        U, V, N = self.U, self.V, self.N
        mu, s = np.zeros(N), np.zeros(N)
        for _ in range(30):
            l, h, ok = inv(2 * a * self.I0 + mu, 2 * a * self.I1 + mu)
            ok = ok & ~crit
            B0, B1 = emin(U, np.where(ok, b * l, -9)[V], N), emax(U, np.where(ok, b * h, 9)[V], N)
            l, h, ok = inv(2 * a * self.I0 - b * s, 2 * a * self.I1 - b * s)
            ok = ok & ~crit
            C0, C1 = emin(V, np.where(ok, -h, -9)[U], N), emax(V, np.where(ok, -l, 9)[U], N)
            mu = np.where(np.maximum(-B0, B1) < 0.35, (B0 + B1) / 2, 0)
            s = np.where(np.maximum(-C0, C1) < 1.2, (C0 + C1) / 2, 0)
        self.mu, self.s, self.crit = mu, s, crit
        theta = (b * s - mu) / (2 * a)
        self.alpha = np.maximum(np.maximum(self.I0 - theta, theta - self.I1) - PAD, 0)          # |x - theta| >= alpha
        self.zeta = np.maximum(np.abs(self.I0 - theta), np.abs(self.I1 - theta)) + PAD          # |x - theta| <= zeta

    def start(self, v):
        """the trivial bounds tau_k >= |V_{k+1} - mu_k V_k| and sigma_k >= |V_{k-1} - s_k V_k|"""
        U, V, N = self.U, self.V, self.N
        return up(emax(U, v[V], N) + np.abs(self.mu) * v), up(emax(V, v[U], N) + np.abs(self.s) * v)

    def sweep(self, v, tau, sig, real=False):
        """lemma 1 (ii), (iii): new bounds tau, sigma from old ones. real=True: V is the difference of two real orbits (all states
        may be used, the midpoint lies in I). real=False: complex V, |V_k| <= v_k; critical neighbours give only the trivial bound."""
        U, V, N, mu, s = self.U, self.V, self.N, self.mu, self.s
        r = 0 if real else a * v
        use = np.ones(N, bool) if real else ~self.crit
        l, h, ok = inv(2 * a * self.I0 + mu - r, 2 * a * self.I1 + mu + r)
        t = up(dist(b * l[V], b * h[V], mu[U]) * v[U] + tau[V] * dist(l, h, 0)[V])
        t = np.where((ok & use)[V], t, np.inf)
        ntau = emax(U, np.minimum(t, up(v[V] + np.abs(mu[U]) * v[U])), N)
        l, h, ok = inv(2 * a * self.I0 - b * s - r, 2 * a * self.I1 - b * s + r)
        t = up(dist(-h[U], -l[U], s[V]) * v[V] + b * sig[U] * dist(l, h, 0)[U])
        t = np.where((ok & use)[U], t, np.inf)
        nsig = emax(V, np.minimum(t, up(v[U] + np.abs(s[V]) * v[V])), N)
        return ntau, nsig

    def real_diameter(self):
        """w_k >= |x_k - x'_k| for any two real orbits on the same path"""
        w = up(self.I1 - self.I0)
        tau, sig = self.start(w)
        for _ in range(60):
            nt, ns = self.sweep(w, tau, sig, real=True)
            tau, sig = np.minimum(tau, nt), np.minimum(sig, ns)
            ok = self.alpha > 1e-4
            w = np.minimum(w, np.where(ok, up((tau + b * sig) / (2 * a * np.where(ok, self.alpha, 1))), np.inf))
        return w

    def search(self):
        """find slopes, critical states and radii v (no rigour here): push v up until the inequalities of verify() hold"""
        N, slack = self.N, 1.0005
        self.choose_slopes(np.zeros(N, bool))
        v = self.real_diameter() * slack + 1e-9
        for outer in range(400):
            tau, sig, changed = np.zeros(N), np.zeros(N), False
            for _ in range(400):
                nt, ns = self.sweep(v, tau, sig)
                nt, ns = np.maximum(tau, nt * slack), np.maximum(sig, ns * slack)
                T = (nt + b * ns) * slack + 1e-11
                disc = self.alpha ** 2 - T / a
                crit = self.crit | (disc <= 1e-12)
                changed = (crit & ~self.crit).any()
                r = np.where(crit, self.zeta + np.sqrt(self.zeta ** 2 + T / a), self.alpha - np.sqrt(np.maximum(disc, 0)))
                nv = np.maximum(v, r + 1e-10)
                step = max((nv - v).max(), (nt - tau).max(), (ns - sig).max())
                v, tau, sig = nv, nt, ns
                if changed or step < 1e-11:
                    break
            if v.max() > 1:
                raise SystemExit("no certificate with these parameters")
            if not changed:
                self.v = v
                return outer
            self.choose_slopes(crit)
        raise SystemExit("search did not stop")

    def verify(self):
        """the hypotheses of the multiplicity lemma, with all rounding outward; raises if one of them fails"""
        v, al, ze, crit = self.v, self.alpha, self.zeta, self.crit
        w = self.real_diameter()
        tau, sig = self.start(v)
        for _ in range(200):                                                  # every sweep keeps valid bounds valid
            nt, ns = self.sweep(v, tau, sig)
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
    for _ in range(3000):
        x = np.bincount(U, weight[V] * x[V], N)
        x = x / x.max() + 1e-9
    X = [int(t * 2 ** 50) + 1 for t in x]
    Y = [0] * N
    for u, t in zip(U.tolist(), V.tolist()):
        Y[u] += int(weight[t]) * X[t]
    lam = max(Fraction(y, z) for y, z in zip(Y, X))
    assert all(z > 0 and y * lam.denominator <= lam.numerator * z for y, z in zip(Y, X))
    return lam


def main():
    W, U, V, I0, I1 = graph()
    log("graph: words of length", W.shape[1], "| states", len(W), "| edges", len(U), "| widest enclosure %.4f" % (I1 - I0).max())
    cert = Certificate(U, V, I0, I1)
    outer = cert.search()
    log("search: critical states", int(cert.crit.sum()), "after", outer, "rounds | largest radius %.4f" % cert.v.max())
    cert.verify()
    log("certificate verified")
    lam = radius(U, V, np.where(cert.crit, 2, 1))
    iv.prec = 100
    top = iv.log(iv.mpf(lam.numerator) / iv.mpf(lam.denominator))             # an interval that contains log(lambda)
    units = int(float(mp.mpf(top.b)) * 10 ** 6) + 2                           # round up to 6 decimals ...
    assert (iv.mpf(units) / 10 ** 6 > top) is True                            # ... and check it in interval arithmetic
    log("spectral radius <=", float(lam), "| h <=", units / 10 ** 6)
    print(json.dumps({"interval": ["0.46469", "0.%06d" % units]}))
    return W, U, V, I0, I1, cert


if __name__ == "__main__":
    main()
    sys.stdout.flush()
