#!/usr/bin/env python3
"""Lieb-Oxford constant: certified enclosure  1.44423075... <= C_LO <= (9/10 - DELTA) (4 pi/3)^(1/3),  DELTA = 2.9e-6.

The proof is in README.md; section numbers below refer to it.  What is verified here:
  part 1  variance()    two polynomials are positive (exact rational arithmetic)              (README 3)
  part 2  budget()      the pair weights c(rho, vc) respect the budget                        (README 4)
  part 3  row()         the local inequality Phi >= DELTA for densities <= Z0, one row of the
                        table for every range of the distance to the nearest particle         (README 8)
  part 4  spikes()      the same for densities with arbitrarily high spikes                   (README 9)
  part 5  lower_end()   energy of the BCC Wigner crystal (Ewald sums, tail bound)             (README 10)
Python 3 + NumPy + mpmath, no input, no network.  Rounding errors: README 11.
"""
import json
import sys
import time
from fractions import Fraction as Fr
from math import comb
import numpy as np
from mpmath import mp, mpf, erfc, exp as mexp, sqrt as msqrt, pi as mpi, floor as mfloor, ceil as mceil

T_START = time.time()
OK = []                                     # results of all checks


def check(name, cond, info=""):
    OK.append(bool(cond))
    print("[%s] %-66s %s  (%.0f s)" % ("ok" if cond else "FAILED", name, info, time.time() - T_START), flush=True)


# ------------------------------------------------------------------ parameters
DELTA_STR = "2.9e-6"
DELTA = float(DELTA_STR)                    # the gain
MU = 3.75e-5                                # weight of the packing inequality
Z0 = 5.                                     # densities above Z0 (in units of the density at the particle) are "spikes"
TAU = 4 / 7
BUDGET = .3 * (TAU ** 3 / 3 - TAU ** 7 / 7)
KAPPA = 6 * np.sqrt(2) * (np.pi / 3 - np.arctan(np.sqrt(2))) * (1 + 1e-12)       # Rogers' constant 0.77963...
RS = np.sqrt(1.5)
DBALL = 3.5                                 # test balls of the k-part: centres within DBALL * t of the particle
SAFE = 1 - 1e-9

# pair weights: share (in 1/10000) of the budget given to the distance RHO[i] with the threshold VC[j]
RHO = np.array([1.143, 1.165, 1.2, 1.25, 1.36, 1.45, 1.55, 1.65, 1.75, 1.85, 1.95, 2.05, 2.2, 2.4, 2.7, 3.0])
VC = np.array([0.0, 0.2, 0.4, 0.6, 0.76, 0.92, 1.17, 9.0])
SHARE = np.array([[0, 0, 0, 0, 0, 153, 0, 1252], [0, 0, 0, 0, 0, 93, 0, 93], [0, 0, 0, 0, 0, 120, 0, 0], [0, 0, 0, 0, 0, 93, 71, 0],
                  [0, 0, 0, 0, 0, 263, 28, 0], [0, 0, 0, 0, 0, 163, 58, 0], [35, 24, 0, 0, 72, 217, 68, 0], [40, 0, 0, 0, 0, 317, 240, 0],
                  [91, 48, 0, 0, 0, 354, 254, 0], [224, 119, 46, 53, 0, 551, 265, 0], [108, 92, 62, 49, 148, 227, 143, 364], [104, 66, 35, 39, 0, 188, 74, 402],
                  [89, 65, 41, 44, 0, 145, 66, 0], [86, 68, 49, 52, 0, 121, 73, 0], [58, 50, 41, 42, 0, 72, 51, 0], [230, 209, 183, 187, 0, 262, 210, 0]])
CBAR = SHARE * 1e-4 * BUDGET * SAFE / RHO[:, None] ** 2          # c(rho, vc)
COEF = 2 / 3 * CBAR / RHO[:, None] ** 2                          # T_+(v, z) = (1/v) sum COEF [min(z, (rho/v)^3) - 1]_+^2


# ------------------------------------------------------------------ part 1: the variance lemma (README 3)
def variance():
    """P(z) >= 0 on [0, 1]: positive Bernstein coefficients of P/z^6 on [0, tau] and of P on [tau, 1]"""
    eps, lam, tau = Fr(29, 100), Fr(16, 100), Fr(4, 7)

    def add(*ps):
        return [sum((p[i] for p in ps if i < len(p)), Fr(0)) for i in range(max(map(len, ps)))]

    def mul(p, q):
        r = [Fr(0)] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            for j, b in enumerate(q):
                r[i + j] += a * b
        return r

    def mon(c, n):
        return [Fr(0)] * n + [Fr(c)]

    def bernstein(p, a, b):                 # coefficients on [a, b]
        q = [Fr(0)]
        for c in reversed(p):
            q = add(mul(q, [a, b - a]), [c])
        n = len(p) - 1
        return [sum(Fr(comb(j, k), comb(n, k)) * q[k] for k in range(min(j, len(q) - 1) + 1)) for j in range(n + 1)]

    F = [Fr(0), Fr(3, 2), Fr(0), Fr(-1, 2)]                                     # F(z^3)
    M = add(mon(Fr(9, 8), 4), mon(Fr(-1, 4), 6))                                # int_0^s F
    A1 = mul(mul([Fr(2)], F), add([Fr(1, 8)], mon(-1, 3), M))
    A2 = mul(mul([Fr(2)], add([Fr(1)], [-c for c in F])), M)
    K = add([(1 - eps) * c for c in A1], [eps * c for c in A2])
    S = add([Fr(0)] * 5 + [3 * c / (i + 5) for i, c in enumerate(K)], mul(mon(Fr(3, 4) * lam, 5), A1))     # 3 int_0^z K x^4 dx + (3/4) lam z^5 A1
    c1 = (1 - tau) - (1 - tau ** 5) / 5
    c2 = -1 + (tau ** -2 + tau ** 2) / 2
    low = add(mon(Fr(3, 4) * c1, 6), mon(-c2 / 2, 9), [-c for c in S])
    q = Fr(1, 4)
    high = add([q * (tau ** 11 / 11 - tau ** 7 / 7)], mon(q * (Fr(1, 7) - 4), 7), mon(q * (Fr(3, 5) - Fr(1, 11) - 1), 11), mon(q * Fr(12, 5), 6), mon(q * 2, 9), [-c for c in S])
    b1 = bernstein(low[6:], Fr(0), tau)
    b2 = bernstein(high, tau, Fr(1))
    check("variance: P/z^6 on [0, 4/7], P on [4/7, 1] positive (exact)", not any(low[:6]) and min(b1) > 0 and min(b2) > 0, "minima %.3e, %.3e" % (min(b1), min(b2)))


def budget():
    check("pair weights: sum c rho^2 <= (3/10)(tau^3/3 - tau^7/7), rho >= 2 tau", SHARE.min() >= 0 and SHARE.sum() == 10000 and RHO.min() > 8 / 7 + 1e-9 and (CBAR * RHO[:, None] ** 2).sum() < BUDGET, "%d weights" % (SHARE > 0).sum())


# ------------------------------------------------------------------ part 3: the local inequality without spikes (README 8)
def g(q):                                   # 1 - F
    z = np.cbrt(q)
    return .5 * (1 - z) ** 2 * (2 + z)


def f0(q):
    return .5 * (q ** (-2 / 3) - 1)


def share_up(C, xa, xb, ca, cb):
    """upper bound, over xi in [xa, xb] and c in [ca, cb], of the share of the circle {w: w.e = xi} with cos angle(w, u) > C, where c = cos angle(u, e)"""
    C1 = np.maximum(C, 1e-9)
    c = np.clip(xb / C1, ca, cb)
    t = (C - xb * c - 1e-12) / np.sqrt((1 - xb * xb) * (1 - c * c) + 1e-40)
    x = np.clip(cb / C1, xa, xb)
    t = np.minimum(t, (C - x * cb - 1e-12) / np.sqrt((1 - x * x) * (1 - cb * cb) + 1e-40))
    return np.where(C >= 1, 0, np.arccos(np.clip(t - 1e-9, -1, 1)) / np.pi + 1e-9)


def share_low(C, xa, xb, ca, cb):
    """lower bound of the same share"""
    t = -1e300
    for x in (xa, xb):
        for c in (ca, cb):
            t = np.maximum(t, (C - x * c + 1e-12) / np.sqrt((1 - x * x) * (1 - c * c) + 1e-40))
    return np.maximum(np.arccos(np.clip(t + 1e-9, -1, 1)) / np.pi - 1e-9, 0)


LEVEL = {0: (.01, 120, 60), 1: (.005, 240, 120), 2: (.0025, 360, 160)}               # step in v, number of cells in theta, number of rings


def row(rp, bp, rmax, lam, y0, y1, m, level):
    """distance to the nearest particle in [2 rp, 2 bp) (units s): packing radius rp, lens plane at bp, rays from r in (bp, rmax] to 1"""
    dv, nth, nr = LEVEL[level]
    v = np.unique(np.concatenate([np.arange(0, 2 + dv / 2, dv), RHO[RHO < 2], VC[VC < 2], [rp, RS * rp, 2 * rmax]]))
    c = np.cos(np.linspace(np.pi, 0, nth + 1))
    c[0], c[-1] = -1., 1.
    v1, v2, ca, cb = v[:-1], v[1:], c[None, :-1], c[None, 1:]
    vol = np.outer(v2 ** 3 - v1 ** 3, np.diff(c) / 2)
    K, w, E = np.zeros_like(vol), np.zeros_like(vol), 0.
    if bp:                                  # overlap energy: E - int K psi_+ - int w psi_-^2
        r = np.linspace(bp, rmax, nr + 1)
        for r0, r1 in zip(r[:-1], r[1:]):
            xa, xb, nu = bp / r1, min(bp / r0, 1.), 1 - r1 ** 3
            e = nu * (1 - y0 - y1 * (r1 - bp) / (rmax - bp))
            assert 0 < e < nu and xa < xb
            phi, S = g(r1 ** 3 + e) / r1, f0(r1 ** 3 + e) / r1
            a = lam * (xb - xa) / 2 * r1 / (1 - r1) * phi
            E += a * (phi / 2 + S * e)
            K += a * S * share_up(v1[:, None] / (2 * r1), xa, xb, ca, cb)
            w += a * g(r1 ** 3) / nu * np.maximum(share_up(v1[:, None] / 2, xa, xb, ca, cb) - share_low(v2[:, None] / (2 * r1), xa, xb, ca, cb), 0)
    inn, sh = v2 <= rp, (v1 >= rp) & (v2 <= RS * rp)
    # z >= 1: maximum of K (z-1) - T_+ - MU 1_inn (z^(4/3) - 1) on the intervals between the caps
    act = (RHO[None] >= v2[:, None]) / v2[:, None]
    Tc = act * np.einsum("vt,rt->vr", (VC[None] <= v1[:, None]) * 1., COEF)
    cm = (act * np.einsum("vt,rt->vr", (VC[None] >= v2[:, None]) * 1., COEF)).sum(1) * SAFE
    one = np.ones((len(v1), 1))
    cap = np.concatenate([np.clip((RHO[None] / v2[:, None]) ** 3, 1, Z0), one * np.array([1.5, 2., 3., 4.])], 1)
    Tc = np.concatenate([Tc, np.zeros((len(v1), 4))], 1) * SAFE
    o = np.argsort(cap, 1)
    cap, Tc = np.take_along_axis(cap, o, 1), np.take_along_axis(Tc, o, 1)
    left, right = np.concatenate([one, cap], 1), np.concatenate([cap, Z0 * one], 1)
    A = np.concatenate([np.cumsum(Tc[:, ::-1], 1)[:, ::-1], 0 * one], 1)            # coefficient of (z-1)^2 on the interval
    D = np.concatenate([0 * one, np.cumsum(Tc * (cap - 1) ** 2, 1)], 1)             # caps already reached
    G = np.zeros_like(K)
    for a, b, Ai, Di in zip(left.T, right.T, A.T, D.T):
        slope = np.where(inn, MU * 4 / 3 * np.cbrt(a), 0)                           # tangent of MU z^(4/3) at z = a
        Di = Di + np.where(inn, MU * (a ** (4 / 3) - 1) - slope * (a - 1), 0)
        N, Ai = K - slope[:, None], Ai[:, None]
        y = np.where(Ai > 0, N / np.maximum(2 * Ai, 1e-300), np.where(N > 0, 1e9, 0))
        y = np.clip(y, (a - 1)[:, None], (b - 1)[:, None])
        G = np.maximum(G, N * y - Ai * y * y - Di[:, None])
    # z < 1: psi = 1 - z

    def low_part(w):
        q = cm[:, None] - w + 2 * MU / 9
        H = np.where(q > 1e-9, (4 * MU / 3) ** 2 / (4 * np.maximum(q, 1e-9)), 1.)
        rest = np.maximum(w - cm[:, None], 0)
        return np.where(inn[:, None], H, np.where(sh[:, None], np.maximum(MU * (m - 1) + H, rest), rest))

    pack = MU * (rp ** 3 - 1 + m * rp ** 3 * (1 / KAPPA - 1))
    n = DELTA - pack + (vol * low_part(np.zeros_like(w))).sum()
    Phi = E + pack - (vol * np.maximum(G, low_part(w))).sum()
    Kv = K.max(1)
    assert np.isfinite(Phi) and np.isfinite(n) and np.isfinite(Kv).all()
    return Phi, n, v, Kv, np.maximum(Kv - np.where(inn, MU * 4 / 3 * np.cbrt(Z0), 0), 0)


# ------------------------------------------------------------------ part 4: spikes (README 9)
HB = .01                                    # bins of |u| for the radial bounds of K
NB = 200


def to_bins(v, f):
    """maximum of the step function f (cells v) on every bin"""
    out = np.zeros(NB)
    for a, b, x in zip(v[:-1], v[1:], f):
        if x > 0:
            i, j = int(np.floor(a / HB + 1e-9)), int(np.ceil(b / HB - 1e-9))
            out[max(i, 0):min(j, NB)] = np.maximum(out[max(i, 0):min(j, NB)], x)
    return out


class Spike:
    """lower bound of (k-part of a point mass P at distance v) + int [T_+ - K (z-1)]_+  over all low parts with J_+ < n"""

    def __init__(self, nt, na, nd, nx, nz):
        t, a = np.linspace(Z0 ** (-1 / 3) * (1 + 1e-12), .95, nt + 1), np.linspace(.2, TAU, na + 1)
        t1, t2, a1, a2 = t[:-1], t[1:], a[:-1], a[1:]
        self.t1, self.a2 = t1, a2
        self.A = np.outer((t1 ** -4 - t2 ** -4) / 4, ((a2 ** 4 - a1 ** 4) / 4 - (a2 ** 8 - a1 ** 8) / 8) / 2) / DBALL ** 3 * SAFE
        self.B = np.outer((t1 ** -7 - t2 ** -7) / 7, ((a2 - a1) - (a2 ** 5 - a1 ** 5) / 5) / 2) / DBALL ** 3 / SAFE
        R = np.outer(t2, a2)
        d = np.linspace(0, 2 * R.max(), nd + 1)
        q = d / R[..., None]
        self.ov = np.where(q < 2, 1 - .75 * q + q ** 3 / 16, 0)                     # overlap of two balls, convex in d
        self.z = 1 + (Z0 - 1) * (np.arange(nz + 1) / nz) ** 1.5
        self.f = np.minimum(t2[:, None] ** 3 * self.z[1:], 1)
        x = np.linspace(-1, 1, nx + 1)
        self.d1, self.d2, self.x1, self.x2 = d[:-1, None], d[1:, None], x[None, :-1], x[None, 1:]
        vol = (self.d2 ** 3 - self.d1 ** 3) * (self.x2 - self.x1) / 2
        self.w2 = (.75 * (self.d2 ** 4 - self.d1 ** 4) - self.d1 * (self.d2 ** 3 - self.d1 ** 3)) / (self.d2 - self.d1) * (self.x2 - self.x1) / 2
        self.w1 = vol - self.w2

    def cert(self, n, P, va, vb, Kbin, iters=50):
        """returns (lower bound)/n; the multipliers q (one per cell) and s are found by iteration, any values are valid"""
        d1, d2, x1, x2, va, vb = self.d1, self.d2, self.x1, self.x2, max(va - 1e-6, 0), vb + 1e-6
        hi = np.sqrt(vb ** 2 + d2 ** 2 + 2 * np.where(x2 >= 0, vb * d2 * x2, va * d1 * x2)) + 1e-12
        lo = np.sqrt(np.maximum(va ** 2 + d1 ** 2 + 2 * np.where(x1 >= 0, va * d1 * x1, vb * d2 * x1), 0))
        lo = np.maximum(np.maximum(lo, np.maximum(va - d2, d1 - vb)) - 1e-12, 0)
        co = np.einsum("dxt,rt->dxr", (VC <= lo[..., None]) * 1., COEF) * (RHO >= hi[..., None]) / hi[..., None] * SAFE
        T = np.einsum("dxr,dxrz->dxz", co, np.clip(np.minimum(self.z, ((RHO / hi[..., None]) ** 3)[..., None]) - 1, 0, None) ** 2)[..., :-1]
        i, j = np.floor((lo - 1e-6) / HB).astype(int), np.floor((hi + 1e-6) / HB).astype(int)
        pad = np.concatenate([Kbin, np.zeros(max(int(j.max()), int(i.max())) + 2)])
        Km = np.max([pad[np.minimum(np.maximum(i, 0) + k, j)] for k in range(int((j - i).max()) + 2)], 0)
        Tex = np.maximum(T - Km[..., None] * (self.z[1:] - 1), 0)
        ok = vb / self.t1[:, None] + self.a2[None] <= DBALL
        A, B, p = self.A * ok, self.B * ok, np.minimum(1, P / self.a2 ** 3 * SAFE)[None] * ok
        q, s, best = np.minimum(p, .3), .5, -9.
        for it in range(iters):
            F = np.einsum("td,tz->dz", np.einsum("ta,tad->td", 2 * q * B, self.ov), self.f)
            H1, H2 = F[:-1, None, :] - s * T - Tex, F[1:, None, :] - s * T - Tex    # at both ends of the d-cell
            k1, k2 = H1.argmax(2), H2.argmax(2)
            loss = (self.w1 * np.take_along_axis(H1, k1[..., None], 2)[..., 0] + self.w2 * np.take_along_axis(H2, k2[..., None], 2)[..., 0]).sum()
            best = max(best, (A * (2 * q - q * q)).sum() - loss - s * n)
            if best > 1.3 * n:
                break
            h1, h2 = np.einsum("dx,tdx->td", self.w1, self.f[:, k1]), np.einsum("dx,tdx->td", self.w2, self.f[:, k2])
            fill = np.einsum("td,tad->ta", h1, self.ov[..., :-1]) + np.einsum("td,tad->ta", h2, self.ov[..., 1:])
            used = (self.w1 * np.take_along_axis(T, k1[..., None], 2)[..., 0] + self.w2 * np.take_along_axis(T, k2[..., None], 2)[..., 0]).sum()
            step = .4 * .97 ** it
            q = np.clip(q + step * (1 - q - fill * B / np.maximum(A, 1e-300)), 0, p)
            s = max(1e-6, s * np.exp(np.clip(step * (used / n - 1), -.6, .6)))
        return best / n


def spikes(n, Kb, Ks, coarse, fine):
    """every bin with K^s > 0 is covered by a certificate with P = n / max K^s; returns (worst ratio, number of certificates, number of failures)"""
    worst, count, bad = 9., 0, 0
    todo = [(i, i + 10) for i in range(0, NB, 10)]
    while todo:
        i, j = todo.pop()
        k = Ks[i:j].max()
        if k == 0:
            continue
        count += 1
        r = coarse.cert(n, n / k, i * HB, j * HB, Kb)
        if not r >= 1.01 and j - i > 2:
            h = (i + j) // 2
            todo += [(i, h), (h, j)]
            continue
        if not r >= 1.01:
            r = fine.cert(n, n / k, i * HB, j * HB, Kb)
        if not r >= 1.01 and j - i > 1:
            todo += [(i, i + 1), (i + 1, j)]
            continue
        worst = min(worst, r)
        bad += not r >= 1.001
    return worst, count, bad


# ------------------------------------------------------------------ part 5: lower end (README 10)
def lower_end(digits=320, guard=30):
    """- energy per particle of the BCC Wigner crystal of density 1: Ewald sums over all shells n <= Nc"""
    mp.dps = digits + guard
    Nc = int((digits + 12) * 2.302585 / 3.14159265 / 2 ** (2 / 3) * 4) + 8
    r = int(Nc ** .5) + 1
    direct, dual = {}, {}
    for i in range(r + 1):
        for j in range(r + 1):
            for k in range(r + 1):
                n = i * i + j * j + k * k
                if 0 < n <= Nc:
                    m = (1 + (i > 0)) * (1 + (j > 0)) * (1 + (k > 0))
                    if i % 2 == j % 2 == k % 2:         # lattice (a/2)(i,j,k), equal parities, a^3 = 2
                        direct[n] = direct.get(n, 0) + m
                    if (i + j + k) % 2 == 0:            # dual lattice (1/a)(i,j,k), even sum
                        dual[n] = dual.get(n, 0) + m
    a = mpf(2) ** (mpf(1) / 3)
    s = mpf(0)
    for n, m in direct.items():
        R = a / 2 * msqrt(mpf(n))
        s += m * erfc(msqrt(mpi) * R) / R
    for n, m in dual.items():
        s += m * mexp(-mpi * n / a ** 2) / (mpi * n / a ** 2)
    value = (3 - s) / 2
    # at most (2 sqrt n + 1)^3 <= 27 n^(3/2) points of norm <= n; every omitted term is at most exp(-.3968 pi n)
    tail = 2 * sum(27 * mpf(n) ** 1.5 * mexp(-mpi * mpf("0.3968") * n) for n in range(Nc + 1, Nc + 400))
    low = mfloor((value - tail - mpf(10) ** -(digits + 10)) * mpf(10) ** digits)
    check("lower end: Ewald sums of the BCC crystal", tail < mpf(10) ** -digits, "%d shells" % Nc)
    t = str(int(low))
    return t[0] + "." + t[1:]


def upper_end():
    mp.dps = 60
    c = (mpf(9) / 10 - mpf(DELTA_STR)) * (4 * mpi / 3) ** (mpf(1) / 3)
    t = str(int(mceil(c * mpf(10) ** 30)))
    return t[0] + "." + t[1:]


# ------------------------------------------------------------------ the table: (packing radius, r_max, lambda, y0, y1, m, level)
# row k covers beta in [ROWS[k][0], ROWS[k-1][0]), beta = half the distance to the nearest particle in units of s; the first row covers all larger beta
ROWS = [
    (.948, 0, 0, 0, 0, .98, 0), (.9455, .97, 1, .899, -.047, .985, 0), (.943, .97, 1, .894, -.065, .985, 0),
    (.9405, .97, 1, .891, -.085, .985, 0), (.938, .97, 1, .883, -.096, .985, 0), (.9355, .97, 1, .878, -.112, .985, 0),
    (.9335, .97, 1, .873, -.134, .985, 1), (.932, .97, 1, .865, -.142, .985, 1), (.931, .97, 1, .86, -.149, .985, 0),
    (.93, .97, 1, .852, -.142, .985, 1), (.929, .97, 1, .847, -.148, .985, 1), (.928, .97, 1, .844, -.153, .985, 1),
    (.927, .97, 1, .841, -.162, .985, 1), (.9265, .965, 1, .838, -.135, .985, 1), (.926, .965, 1, .838, -.14, .985, 1),
    (.9255, .965, 1, .838, -.145, .985, 1), (.925, .965, 1, .833, -.143, .985, 1), (.9245, .965, 1, .833, -.145, .985, 1),
    (.924, .965, 1, .828, -.143, .985, 1), (.9235, .965, 1, .828, -.146, .985, 1), (.923, .965, 1, .828, -.157, .985, 1),
    (.9225, .965, 1, .825, -.162, .985, 1), (.922, .965, 1, .822, -.162, .985, 1), (.9215, .965, 1, .819, -.162, .985, 1),
    (.9205, .965, 1, .814, -.155, .985, 1), (.92, .955, 1, .814, -.105, .985, 1), (.919, .965, 1, .8, -.139, .985, 1),
    (.918, .965, 1, .8, -.153, .985, 1), (.917, .965, 1, .8, -.167, .985, 1), (.9155, .965, 1, .8, -.181, .985, 1),
    (.914, .96, 1, .797, -.174, .985, 1), (.9125, .955, 1, .792, -.15, .985, 1), (.9105, .95, 1, .787, -.126, .985, 1),
    (.908, .95, 1, .787, -.163, .985, 1), (.905, .95, 1, .779, -.186, .985, 1), (.901, .95, 1, .768, -.218, .985, 1),
    (.896, .945, 1, .757, -.217, .985, 1), (.892, .93, 1, .746, -.15, .985, 0), (.887, .93, 1, .738, -.195, .985, 0),
    (.881, .92, 1, .72, -.145, .985, 0), (.88, .905, 1, .715, -.078, .985, 0), (.876, .905, 1, .72, -.11, .985, 0),
    (.871, .905, 1, .655, -.02, .9875, 0), (.865, .895, 1, .65, .01, .9875, 0), (.859, .89, 1, .643, -.02, .9875, 0),
    (.854, .885, 1, .623, -.016, .9875, 0), (.849, .88, 1, .612, -.015, .9875, 0), (.845, .875, 1, .578, .035, .9875, 0),
    (.841, .87, .761, .672, -.074, .9875, 0), (.8395, .87, .728, .618, .012, .9875, 0), (.837, .86, 1, .586, .038, .9875, 0),
    (.833, .86, 1, .554, .064, .9875, 0), (.829, .86, .655, .59, .093, .9875, 0), (.8275, .85, .931, .517, .154, .9875, 0),
    (.825, .85, .913, .509, .156, .9875, 0), (.821, .85, .588, .569, .156, .9875, 0), (.818, .845, .836, .489, .184, .9875, 0),
    (.817, .84, .803, .481, .219, .9875, 0), (.8155, .84, .792, .473, .227, .9875, 0), (.813, .84, .776, .468, .223, .99, 0),
    (.8125, .835, .751, .468, .246, .99, 0), (.8115, .835, .746, .468, .243, .99, 0), (.81, .835, .736, .468, .238, .99, 0),
    (.808, .84, .481, .667, -.074, .99, 0), (.805, .835, .468, .633, .036, .99, 0), (.8025, .83, .449, .622, .079, .99, 0),
    (.7985, .83, .434, .611, .081, .9925, 0), (.7945, .825, .412, .603, .11, .9925, 0), (.7915, .82, .393, .603, .121, .9925, 0),
    (.7865, .82, .379, .598, .112, .9925, 0), (.7805, .815, .357, .595, .123, .9925, 0), (.7725, .81, .332, .592, .126, .9925, 0),
    (.77, .8, .295, .6, .141, .9925, 0), (.767, .8, .284, .711, -.11, .9925, 0), (.762, .795, .271, .674, 0, .9925, 0),
    (.754, .795, .251, .64, .05, .9925, 0), (.744, .785, .223, .627, .109, .9925, 0), (.729, .79, .191, .607, .099, .9925, 0),
    (.709, .765, .153, .651, .095, .9925, 0), (.701, .76, .114, .64, .106, .9925, 0), (.7, .75, .101, .643, .129, .9925, 0),
    (.65, .75, .1, .684, .046, .9925, 0), (.55, .71, .075, .673, .061, .995, 0), (.45, .585, .105, .678, .056, .995, 0),
    (0, .55, .008, .75, 0, .995, 0),
]


def main():
    variance()
    budget()
    coarse, fine = Spike(60, 45, 40, 32, 60), Spike(100, 75, 60, 48, 90)
    assert all(a[0] > b[0] for a, b in zip(ROWS[:-1], ROWS[1:])) and ROWS[-1][0] == 0
    bp, block = 0, []
    for k, (rp, rmax, lam, y0, y1, m, level) in enumerate(ROWS):
        assert k == 0 or (rp < bp < rmax < 1 and 0 < lam <= 1 and 0 <= m <= 1)
        Phi, n, v, K, Ks = row(rp, bp, rmax, lam, y0, y1, m, level)
        worst, count, bad = spikes(n, to_bins(v, K), to_bins(v, Ks), coarse, fine) if n > 0 else (9., 0, 0)
        block.append((Phi, worst, count, bad))
        bp = rp
        if k % 10 == 0 or k == len(ROWS) - 1:
            P = min(b[0] for b in block)
            check("rows down to beta = %-6g: Phi >= DELTA, spikes" % rp, P >= DELTA * (1 + 1e-3) and not any(b[3] for b in block),
                  "min Phi %.4e, worst spike ratio %.3f (%d certificates)" % (P, min(b[1] for b in block), sum(b[2] for b in block)))
            block = []
    low = lower_end()
    high = upper_end()
    if not all(OK):
        sys.exit("some check failed: no claim")
    print("all %d checks passed; Lieb-Oxford constant in [%s..., %s...]" % (len(OK), low[:20], high[:20]))
    print(json.dumps({"interval": [low, high]}))


if __name__ == "__main__":
    main()
