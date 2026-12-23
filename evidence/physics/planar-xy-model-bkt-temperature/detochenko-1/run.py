"""Certified enclosure for planar-xy-model-bkt-temperature.

Computes an exact rational enclosure [500000000000000000/1248490315294901413, 500/547]
for the BKT transition temperature T_c = 1 / beta_c of the square-lattice XY model
with unit coupling. See README.md for the full proof, error budget, and attributions.

The program descends from the one of treybeathard-jpg (pull request #302858, revision
d633dd25, Apache-2.0). The lower end is computed exactly as there. The upper end keeps
its strip criterion and its initial cap on lambda_0; the overlap argument, the Gram
routine of the residual test and the untrusted search are new.
"""
import os

for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import gc
import json
import math
import sys
import time
from fractions import Fraction as F
from functools import cache

import numpy as np

Q = 8
UNIT = F(1000001, 1000000)


def require(cond, msg="certificate inequality failed"):
    if not cond:
        raise ArithmeticError(msg)


# ---------------------------------------------------------------------------
# Lower bound on T_c: exact rational three-leaf criterion (pure Fractions).
# Adapted from rongou-1 (#297655, Apache-2.0).
# ---------------------------------------------------------------------------
def temperature_lower():
    beta = F("2.496980630589802826")
    left = F("0.8518329193402768706427")
    right = F("0.8518329193402768706428")
    k_trunc = 15
    grid = 10**50

    @cache
    def bessel(t, n):
        require(0 < t < 2 and n >= 0, "bessel domain")
        half = t / 2
        term = half**n / math.factorial(n)
        total = term
        for j in range(1, 26):
            term *= half**2 / (j * (n + j))
            total += term
        rho = half**2 / (26 * (26 + n))
        require(rho < 1, "bessel ratio")
        high = total + term * rho / (1 - rho)
        return F(int(total * grid), grid), F(int(high * grid) + 1, grid)

    def table(x, y, end):
        w = [bessel(x, i)[end] for i in range(k_trunc + 2)]
        u = [bessel(y, i)[end] ** 2 for i in range(k_trunc + 2)]
        tail = F(324, math.factorial(k_trunc) ** 4) if end else F(0)

        def star(a, b):
            return tail + sum(
                u[abs(k - a)] * w[abs(k - b)] * w[abs(k)]
                for k in range(-k_trunc, k_trunc + 1)
            )

        return star(0, 0), star(1, 0), star(0, 1)

    require(F("0.85") < left < right < F("0.86"), "lower x range")
    require(F("1.64") < beta - right < beta - left < F("1.65"), "lower y range")
    for x, i, j in ((left, 1, 2), (right, 2, 1)):
        lo = table(x, beta - x, 0)
        hi = table(x, beta - x, 1)
        require(lo[i] - hi[j] > F(1, 10**23), "three-leaf sign change")

    lo = table(left, beta - right, 0)
    hi = table(right, beta - left, 1)
    require(2 * min(lo[1:]) - hi[0] > F(1, 10**18), "three-leaf half threshold")
    return F(1, 1) / beta


# ---------------------------------------------------------------------------
# Upper bound on T_c: diagonal mod-8 strip transfer certification at B = 2177/2000.
# Builds on nikcron-1 (#270384, Apache-2.0) with Kraus-factorized two-substep
# Loewner Gram enclosure, exact positive C_7/C_6 seed, exact positive prefix,
# one-line spectral cap contraction, streaming history, and untrusted FFT sweeps.
# ---------------------------------------------------------------------------
def fac(n):
    return math.factorial(n)


def up(x):
    return F(int(x * 2**60) + 1, 2**60)


def root(x):
    require(x >= 0, "negative radicand")
    return F(math.isqrt(int(x * 2**120)) + 1, 2**60)


def compute_constants(d_edges, tilt):
    def log_bounds(r):
        x = r - 1
        require(0 < x < 1, "log series domain")
        lo = hi = F(0)
        for k in range(1, 22):
            term = (-1) ** (k - 1) * x**k / k
            if k % 2:
                hi = lo + term
            else:
                lo = hi + term
        return lo, hi

    def atan_bounds(x, terms):
        lo = hi = F(0)
        for k in range(terms):
            term = (-1) ** k * x ** (2 * k + 1) / (2 * k + 1)
            if k % 2 == 0:
                hi = lo + term
            else:
                lo = hi + term
        return lo, hi

    _, a1_hi = atan_bounds(F(1, 5), 14)
    a2_lo, _ = atan_bounds(F(1, 239), 6)
    pi_hi = 4 * (4 * a1_hi - a2_lo)
    log_lo, _ = log_bounds(tilt)
    require(log_lo > 0 and pi_hi > 0, "positive log/pi")

    x_e = d_edges * log_lo**2 / pi_hi
    require(0 < x_e < 1, "x_e out of (0,1)")
    e_lo = sum(x_e**k / fac(k) for k in range(15))
    e_bound = F(int(e_lo * 10**8), 10**8)
    require(0 < e_bound < e_lo, "E enclosure")

    return e_bound


# ---- Untrusted single-site power sweeps ----
_a = 2*np.pi*np.outer(np.arange(8), np.arange(8))/8; _k = [0, 4, 1, 2, 3]
_f = np.concatenate((np.cos(_a[_k]), -np.sin(_a[1:4])))                     # rows: Re f0, Re f4, Re f1..f3, Im f1..f3
_f = np.where(np.abs(_f) < 1e-12, 0, _f); _g = (_f*np.array([1, 1] + [2]*6)[:, None]).T/8
FW = {np.dtype(t): _f.astype(t) for t in (np.float32, np.float64)}; BW = {np.dtype(t): _g.astype(t) for t in (np.float32, np.float64)}
def rf(a): return (FW[a.dtype] @ a.reshape(8, -1)).reshape(a.shape)          # real transform over Z_8
def irf(a): return (BW[a.dtype] @ a.reshape(8, -1)).reshape(a.shape)
def cj(a): a = a.copy(); a[5:] *= -1; return a
def mul(a, b):                                                              # product of two transforms: 2 + 3*3 real products
    out = np.empty((8, a.shape[1], b.shape[2]), a.dtype); np.matmul(a[:2], b[:2], out=out[:2])
    p, q = a[2:5] @ b[2:5], a[5:] @ b[5:]; r = (a[2:5] + a[5:]) @ (b[2:5] + b[5:])
    out[2:5] = p - q; out[5:] = r - p - q; return out
def Tr(a): return a.transpose(0, 2, 1)
def rev(v): return [Tr(g) for g in v[::-1]]
def cast(v, t): return [g.astype(t) for g in v]
def ov(a, b):
    x = np.ones((1, 1))
    for g, h in zip(a, b): x = (Tr(g) @ x @ h).sum(0)
    return float(x[0, 0])
def lqr(a):
    s = a.shape; m = a.reshape(s[0]*s[1], s[2])
    if m.shape[0] > m.shape[1] > 8:
        try:
            b = m.astype(np.float64); g = b.T @ b; d = 1/np.sqrt(np.diag(g) + 1e-300); g = g*d*d[:, None]
            z = np.linalg.inv(np.linalg.cholesky(g)).T
            t = np.abs(z).max(); z *= d[:, None]
            if t < 30: return (m @ z.astype(a.dtype)).reshape(s)
            if t < 3e5: return (b @ z).astype(a.dtype).reshape(s)
        except np.linalg.LinAlgError: pass
    q, _ = np.linalg.qr(m); return q.reshape(s[0], s[1], -1)
def sweep(v, w, y=None, srcs=(), back=False):
    """one single-site update of y ~ T_w v + sum c*s over (s, c) in srcs, left to right (and back); returns rev(y)/|y|, |y|"""
    K = len(v); dt = v[K//2].dtype; w = w.astype(dt); W = w[:, None, None]
    y = rev(v) if y is None else y
    n = len(srcs); tg = [rev(s) for s, _ in srcs]
    R = [None]*(K+1); R[K] = W*np.ones((Q, 1, 1), dt); O = [[None]*(K+1) for _ in srcs]
    for k in range(n): O[k][K] = np.ones((1, 1), dt)
    def rstep(j): return W*irf(mul(rf(v[j]), rf(W*irf(mul(rf(R[j+1]), rf(Tr(y[j])))))))
    def ostep(j):
        for k in range(n): O[k][j] = ((tg[k][j] @ O[k][j+1]) @ Tr(y[j])).sum(0)
    for j in range(K-1, 0, -1): R[j] = rstep(j); ostep(j)
    L = [None]*(K+1); L[0] = W*np.ones((Q, 1, 1), dt); r = [[None]*(K+1) for _ in srcs]
    for k in range(n): r[k][0] = np.array([[srcs[k][1]]], dt)
    def center(j):
        F = rf(W*irf(mul(rf(L[j]), cj(rf(v[j]))))); p = irf(mul(F, cj(rf(R[j+1])))); b = [r[k][j] @ tg[k][j] for k in range(n)]
        for k in range(n): p = p + b[k] @ O[k][j+1]
        return F, p, b
    for j in range(K-1):
        F, p, b = center(j); y[j] = lqr(p); yt = Tr(y[j])
        L[j+1] = W*irf(mul(cj(rf(yt)), F))
        for k in range(n): r[k][j+1] = (yt @ b[k]).sum(0)
        if not back: R[j+1] = None; L[j] = None
    F, p, b = center(K-1); j = K-1
    if back:
        for j in range(K-1, 0, -1):
            if j < K-1: F, p, b = center(j)
            y[j] = Tr(lqr(Tr(p))); R[j] = rstep(j); ostep(j)
        F, p, b = center(0); j = 0
    sc = float(np.linalg.norm(p.astype(np.float64))); y[j] = p/dt.type(sc)
    return rev(y), sc
def nodes(n, th):         # shifts of a Chebyshev cycle on [-th, th], the largest first
    return sorted((th*np.cos(np.pi*(2*i+1)/(2*n)) for i in range(n)), key=lambda x: -abs(x))

# ---- Certified circulant Gram enclosure ----
# certified Loewner enclosure of || T_w v + sum_k c_k u_k ||^2 using the block-circulant reduction
UU = 1.02*2.0**-53
_q = np.arange(Q)
_SUM = (_q[:, None] - _q[None, :]) % Q                 # [l, s] = l - s
def cnt(m, nb): c = -(-m//nb); return -(-m//c) + c - 1       # roundings per path of mm with inner dimension m
def mm(a, b, nb):          # a @ b, the inner sum split into parts of length at most nb
    m = a.shape[-1]; c = -(-m//nb)
    if c == 1: return a @ b
    e = [m*i//c for i in range(c+1)]; out = a[..., :e[1]] @ b[..., :e[1], :]
    for i in range(1, c): out += a[..., e[i]:e[i+1]] @ b[..., e[i]:e[i+1], :]
    return out
def conv(a, b, nb):            # c[l] = sum_s a[l-s] @ b[s]
    p, m, e = a.shape[1], a.shape[2], b.shape[2]
    x = mm(a.reshape(Q*p, m), b.transpose(1, 0, 2).reshape(m, Q*e), nb).reshape(Q, p, Q, e)
    out = np.zeros((Q, p, e))
    for s in range(Q): out += x[_SUM[:, s], :, s]
    return out
def conv_split(a, b):      # the same through x^8-1 = (x-1)(x+1)(x^2+1)(x^4+1): 22 block products instead of 64
    p, m, e = a.shape[1], a.shape[2], b.shape[2]
    a4, b4, a3, b3 = a[:4] - a[4:], b[:4] - b[4:], a[:4] + a[4:], b[:4] + b[4:]
    a2, b2, a1, b1 = a3[:2] - a3[2:], b3[:2] - b3[2:], a3[:2] + a3[2:], b3[:2] + b3[2:]
    c0 = ((a1[0] + a1[1]) @ (b1[0] + b1[1]))*0.125; c1 = ((a1[0] - a1[1]) @ (b1[0] - b1[1]))*0.125
    A = np.empty((2, p, 2, m)); A[0, :, 0] = a2[0]; A[1, :, 1] = a2[0]; A[1, :, 0] = a2[1]; A[0, :, 1] = -a2[1]
    c2 = (A.reshape(2*p, 2*m) @ b2.reshape(2*m, e)).reshape(2, p, e)*0.25
    A = np.empty((4, p, 4, m))
    for i in range(4):
        for j in range(4): A[i, :, j] = a4[i-j] if i >= j else -a4[i-j+4]
    c4 = (A.reshape(4*p, 4*m) @ b4.reshape(4*m, e)).reshape(4, p, e)*0.5
    s0, s1 = c0 + c1, c0 - c1; lo = np.stack((s0 + c2[0], s1 + c2[1], s0 - c2[0], s1 - c2[1]))
    return np.concatenate((lo + c4, lo - c4))
def check_cores(tr, k):
    require(len(tr) == k, "train length"); prev = 1
    for g in tr:
        require(isinstance(g, np.ndarray) and g.ndim == 3 and g.dtype in (np.float32, np.float64), "core type")
        require(g.shape[0] == Q and g.shape[1] == prev and 0 < g.shape[2] <= 2400, "core shape")
        require(np.isfinite(g).all() and np.abs(g).max() < 1e15, "core entries"); prev = g.shape[2]
    require(prev == 1, "last bond")
def check_weights(w):
    require(
        isinstance(w, np.ndarray) and w.shape == (Q,) and w.dtype == np.float64,
        "weight shape/dtype",
    )
    require(np.isfinite(w).all() and (w > 1e-3).all() and (w < 1.0).all(), "weight range")


def gram_circ(v_tr, w, extras=(), side=1, fast=False, nb=112):
    require(side in (-1, 1), "side"); check_weights(w); n = len(extras); K_ = len(v_tr)
    for tr in [v_tr] + [u for u, _ in extras]: check_cores(tr, K_)
    require(all(math.isfinite(float(c)) and abs(float(c)) < 1e15 for _, c in extras), "coefficients"); W3 = w[:, None, None]; cv = conv_split if fast else (lambda a, b: conv(a, b, nb)); wm = float(w.max()); ct = (lambda m: 4*m) if fast else (lambda m: cnt(m, nb))
    kap = np.array([[[np.sum(w[(e+_q) % Q]*w[(e+_q+d) % Q]*w[_q]*w[(_q-m) % Q]) for m in range(Q)] for d in range(Q)] for e in range(Q)])
    kz = np.zeros((Q, Q, Q))                             # [b, m, a] -> kap[e, d, m], b = e+m, a = e+d
    wt3 = np.zeros((Q, Q, Q, Q))                         # [s, b, t, a] -> w[b+t], a = s-b-t
    for e in range(Q):
        for d in range(Q):
            for m in range(Q): kz[(e+m) % Q, m, (e+d) % Q] = kap[e, d, m]
    for b in range(Q):
        for t in range(Q):
            for a in range(Q): wt3[(a+b+t) % Q, b, t, a] = w[(b+t) % Q]
    wbt = w[(_q[:, None] + _q[None, :]) % Q]             # [b, t] = w[b+t]
    pick = (_q[:, None] + _q[None, :]) % Q
    C = np.array([float(np.sum(w*np.roll(w, -d))) for d in range(Q)])[:, None, None]
    r0 = np.full(1, 32*UU*float(C.sum()))                # error row sums of the leading block
    Y0 = [np.full((Q, 1, 1), float(c)) for _, c in extras]
    M = [[np.full((1, 1), float(a)*float(b)) for _, b in extras] for _, a in extras]
    ag = None; an = [None]*n; di = 1
    def left_maj(k):                                     # sum_j w_j 1^T |Y0k[j]| majorant
        if ag is None: return (Q if fast else 1)*(W3*np.abs(Y0[k])).sum((0, 1))
        if fast: return Q*wm*wm*(ag.sum((0, 1)) @ an[k].sum(0))      # the split products are bounded shift by shift, hence Q
        a1 = ag.sum(1); return np.einsum('ti,tie->e', (wbt*w[None, :]).T @ a1, an[k])
    for s in range(K_):
        us = [np.asarray(u[s], np.float64) for u, _ in extras]; ab = [np.abs(u) for u in us]
        rows = np.zeros((Q, C.shape[1])); pads = [np.zeros(u.shape[2]) for u in us]; nk = []
        for k in range(n):
            u1 = ab[k].sum(2); c = (ct(di) + ct(us[k].shape[1]) + 64)*UU
            if fast: R = (wm*np.abs(Y0[k]).sum((0, 1)) if ag is None else wm*wm*(ag.sum(0) @ (an[k].sum(0) @ u1.sum(0))))[None] * (u1.sum() if ag is None else 1.0)
            elif ag is None: R = np.stack([sum(w[j]*(np.abs(Y0[k][j]) @ u1[(t-j) % Q]) for j in range(Q)) for t in range(Q)])
            else:
                V = (an[k] @ u1.T)*W3                                                    # [t, i, a]
                B = (ag.reshape(-1, ag.shape[2]) @ V.transpose(1, 0, 2).reshape(ag.shape[2], Q*Q)).reshape(Q, -1, Q, Q)
                R = wt3.reshape(Q, -1) @ B.transpose(0, 2, 3, 1).reshape(Q**3, -1)
            rows += c*R; pads[k] += c*(left_maj(k) @ ab[k].sum(0))
            nk.append(Tr(cv(Tr(us[k]), Tr(Y0[k]*W3))))
        for k in range(n):
            for l in range(k, n):
                am = np.abs(M[k][l]); c = (us[k].shape[1] + us[l].shape[1] + 24)*UU
                pads[k] += c*np.einsum('zie,zi->e', ab[k], ab[l].sum(2) @ am.T)
                if l > k: pads[l] += c*np.einsum('zie,zi->e', ab[l], ab[k].sum(2) @ am)
                M[k][l] = (Tr(us[k]) @ M[k][l] @ us[l]).sum(0)
            M[k][k] = (M[k][k] + M[k][k].T)*0.5
        p0 = (r0 + rows.max(0))*(1 + 1e-9) + 1e-135
        require(np.isfinite(p0).all() and p0.min() >= 0, "row sums"); C[0].flat[::C.shape[1]+1] += side*p0
        for k in range(n):
            require(np.isfinite(pads[k]).all() and pads[k].min() >= 0, "row sums"); M[k][k].flat[::M[k][k].shape[0]+1] += side*(pads[k]*(1 + 1e-9) + 1e-135)
            require(np.isfinite(nk[k]).all() and all(np.isfinite(M[k][l]).all() for l in range(k, n)), "extras range")
        require(np.isfinite(C).all() and np.abs(C).max() < 1e100, "C range")
        require(all(np.abs(nk[k]).max() < 1e100 and all(np.abs(M[k][l]).max() < 1e100 for l in range(k, n)) for k in range(n)), "extras size")
        g = np.asarray(v_tr[K_-1-s], np.float64); ro, ri = g.shape[1], g.shape[2]; ag = np.abs(g)
        G = mm(g.reshape(Q*ro, ri), C.transpose(1, 0, 2).reshape(ri, Q*ri), nb).reshape(Q, ro, Q, ri)
        X = (np.abs(C) @ ag.sum(1).T).transpose(1, 0, 2).reshape(ri, Q*Q)                # [i, (m, a)]
        Z = (ag.reshape(Q*ro, ri) @ X).reshape(Q, ro, Q, Q).transpose(1, 0, 2, 3).reshape(ro, -1)
        r0 = (2*cnt(ri, nb) + 64)*UU*(Z @ kz.reshape(-1))
        Cn = np.zeros((Q, ro, ro)); gt = Tr(g)
        for e in range(Q):
            Se = (kap[e, :5] @ G[pick[e], :, _q].reshape(Q, -1)).reshape(5, ro, ri)
            Cn[:5] += mm(Se, gt[pick[e, :5]], nb)
        Cn[0] = (Cn[0] + Cn[0].T)*0.5; Cn[4] = (Cn[4] + Cn[4].T)*0.5
        for d in (1, 2, 3): Cn[8-d] = Cn[d].T
        for k in range(n): an[k] = np.abs(nk[k]); Y0[k] = cv(g, nk[k]*W3)
        C = Cn; di = ri
    val = float(C.sum()); err = float(r0[0]); tot = float(np.abs(C).sum())
    for k in range(n):
        t = float((Y0[k][:, 0, 0]*w).sum()); m = float(left_maj(k)[0]); val += 2*t; tot += 2*m; err += 2*(ct(di) + 64)*UU*m
        for l in range(k, n): x = float(M[k][l][0, 0])*(1 if l == k else 2); val += x; tot += abs(x)
    val += side*(err*(1 + 1e-9) + 64*UU*tot + 1e-135); require(math.isfinite(val), "terminal")
    return F(val)


def temperature_upper():
    require(np.finfo(np.float64).eps == 2.0**-52, "binary64 eps required")
    require(Q == 8, "Q=8 required")
    K, beta, tilt, c_scale = 192, F(547, 500), F(101, 100), F(697, 1000)
    # untrusted search parameters: rank of the trial vector for lambda_0, sweep schedule, source strength, Chebyshev interval
    w_low = 112
    ranks = ((40, (-3, 20, -3, 20, -3)), (84, (-2, 20, -4, 20, -4)), (128, (-1, 14, -2)), (188, (-1, 6, -2)), (276, (-1, 2, -2)))
    alpha, kappa, theta, n_sl = 0.000156, 1.15, 0.985, 64
    t_start = time.time()
    def log(*a): print("[%5.1f s]" % (time.time() - t_start), *a, file=sys.stderr, flush=True)

    d_edges = 2 * K + 1
    e_bound = compute_constants(d_edges, tilt)

    i_og, j_og = np.ogrid[:Q, :Q]
    circ = (j_og - i_og) % Q
    plus = (i_og + j_og) % Q
    minus = (i_og - j_og) % Q
    ridx = (j_og - i_og) % Q

    def coefficients(z):
        require(z > 0, "tilt positive")
        lo = [F(0)] * Q
        hi = [F(0)] * Q
        for n in range(-30, 31):
            a = abs(n)
            s_val = sum((beta / 2) ** (a + 2 * j) / (fac(j) * fac(a + j)) for j in range(24))
            rem = 2 * (beta / 2) ** (a + 48) / (fac(24) * fac(a + 24))
            t_pow = z**n
            lo[n % Q] += s_val * t_pow
            hi[n % Q] += (s_val + rem) * t_pow
        tail = 8 * (beta * max(z, 1 / z) / 2) ** 31 / fac(31)
        out = np.empty(Q, dtype=np.float64)
        for d in range(Q):
            l_val = c_scale * lo[d]
            u_val = c_scale * (hi[d] + tail)
            val = float((l_val + u_val) / 2)
            require(math.isfinite(val) and 1e-3 < val < 1.0, "weight range")
            v_f = F(val)
            require(
                v_f * (1 - F(1, 2**51)) <= l_val and u_val <= v_f * (1 + F(1, 2**51)),
                "weight rational enclosure",
            )
            out[d] = val
        return out

    def balance(v, dt=np.float64):       # diagonal rescaling of the bonds; the represented vector stays a free trial choice
        x = np.ones((1, 1)); s0 = np.ones(1); out = []
        for g in v:
            g = np.asarray(g, np.float64); x = (Tr(g) @ (x @ g)).sum(0); s1 = np.maximum(np.diag(x), 1e-30) ** 0.25
            out.append((g * s0[None, :, None] / s1[None, None, :]).astype(dt)); s0 = s1
        out[-1] = (out[-1] * s0[0]).astype(dt)
        return out

    w0 = coefficients(F(1))
    wt = coefficients(tilt)

    def check_train(tr, max_entry=1e15, nonneg=False, max_bond=2048):
        require(len(tr) == K, "train length")
        prev = 1
        for g in tr:
            require(
                isinstance(g, np.ndarray) and g.ndim == 3 and g.dtype == np.float64,
                "core type/ndim",
            )
            require(
                g.shape[0] == Q and g.shape[1] == prev and 0 < g.shape[2] <= max_bond,
                "core bond shape",
            )
            require(np.isfinite(g).all(), "non-finite core")
            if nonneg:
                require(g.min() >= 0.0 and g.max() < max_entry, "nonneg core range")
            else:
                require(np.abs(g).max() < max_entry, "core entry range")
            prev = g.shape[2]
        require(prev == 1, "trailing bond != 1")

    def check_weights(w):
        require(
            isinstance(w, np.ndarray) and w.shape == (Q,) and w.dtype == np.float64,
            "weight shape/dtype",
        )
        require(np.isfinite(w).all() and (w > 1e-3).all() and (w < 1.0).all(), "weight range")

    def product(x):
        arr = np.asarray(x, dtype=np.float64)
        require(arr.shape == (Q,) and np.isfinite(arr).all(), "product vector")
        return [arr[:, None, None].copy() for _ in range(K)]

    def reverse(v):
        return [g.transpose(0, 2, 1) for g in v[::-1]]

    def plain(v):
        yield np.ones((1, 1, 1), dtype=np.float64)
        for g in v: yield np.asarray(g, np.float64)
        yield np.ones((1, 1, 1), dtype=np.float64)

    def combined_plain(a, b, coeff):          # the train a + coeff*b, one core at a time
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            if i == 0: yield np.concatenate((x, coeff * y), axis=2)
            elif i == K + 1: yield np.concatenate((x, y), axis=1)
            else:
                z = np.zeros((x.shape[0], x.shape[1] + y.shape[1], x.shape[2] + y.shape[2]), dtype=np.float64)
                z[:, : x.shape[1], : x.shape[2]] = x
                z[:, x.shape[1] :, x.shape[2] :] = y
                yield z

    def image(v, w):
        out = []
        for g in v:
            r, c = g.shape[1], g.shape[2]
            t = np.empty((Q, Q, r, Q, c), dtype=np.float64)
            for z in range(Q):
                t[z] = (w[plus[z]] * w)[None, None, :, None] * g[minus[:, plus[z]]].transpose(0, 2, 1, 3)
            out.append(t.reshape(Q, Q * r, Q * c))
        out[0] = (w @ out[0].reshape(Q, Q, -1))[:, None, :]
        out[-1] = out[-1].reshape(Q, -1, Q).sum(2)[:, :, None]
        return reverse(out)

    def gram_plain(cores, side=1):
        require(side in (-1, 1), "gram_plain args"); count = 0
        x = np.ones((1, 1), dtype=np.float64)
        for idx, c in enumerate(cores):
            count += 1
            require(
                isinstance(c, np.ndarray)
                and c.ndim == 3
                and c.dtype == np.float64
                and np.isfinite(c).all(),
                "gram_plain core",
            )
            q_dim, m, n = c.shape
            require(q_dim == (1 if idx in (0, K + 1) else Q), "gram_plain physical dim")
            require(0 < m <= 2400 and 0 < n <= 2400 and x.shape == (m, m), "gram_plain shape")
            require(np.abs(c).max() < 1e15 and np.abs(x).max() < 1e100, "gram_plain range")
            v = np.abs(c)
            r = (v.transpose(0, 2, 1) @ (np.abs(x) @ v.sum(2)[..., None])).sum(0)[:, 0]
            require(np.isfinite(r).all() and (r >= 0.0).all(), "gram_plain row sum")
            x = (c.transpose(0, 2, 1) @ x @ c).sum(0)
            x = (x + x.T) * 0.5
            x.flat[:: n + 1] += side * ((m + 32) * 2.0**-51 * r + 1e-135)
            require(np.isfinite(x).all() and np.abs(x).max() < 1e100, "gram_plain x range")
        require(count == K + 2 and x.shape == (1, 1) and np.isfinite(x.item()), "gram_plain terminal")
        val = F(float(x.item()))
        if side == 1:
            require(val >= 0, "gram_plain negative upper")
        return val

    def norm(v):
        check_train(v)
        return root(gram_plain(plain(v), side=1))

    def distance(a, b, c):                    # upper bound for |a - c b|
        check_cores(a, K); check_cores(b, K)
        return root(gram_plain(combined_plain(plain(a), plain(b), -c), side=1))

    def scalar(a, b):
        check_train(a)
        check_train(b)
        p_lo = gram_plain(combined_plain(plain(a), plain(b), 1.0), side=-1)
        p_hi = gram_plain(combined_plain(plain(a), plain(b), 1.0), side=1)
        m_lo = gram_plain(combined_plain(plain(a), plain(b), -1.0), side=-1)
        m_hi = gram_plain(combined_plain(plain(a), plain(b), -1.0), side=1)
        return (p_lo - m_hi) / 4, (p_hi - m_lo) / 4

    def from_left_blas(a, left, w):
        h, j = left.shape[1], a.shape[2]
        m = (left[:, None] @ a[None, :]).reshape(Q, Q, h, j)
        n = m[np.arange(Q)[None, :], ridx].sum(1)
        return (w[plus] * w[None, :])[:, :, None, None] * n[plus]

    def pos_ip_t(xs, ys, w, sign):
        """Positive enclosure of <xs, T_w ys> with directed per-site padding and exact Fraction sum."""
        require(sign in (-1, 1), "pos_ip_t sign")
        check_train(xs, max_entry=1e10, nonneg=True, max_bond=64)
        check_train(ys, max_entry=1e10, nonneg=True, max_bond=64)
        check_weights(w)
        rev_xs = reverse(xs)
        left = w[:, None, None].copy()
        for jj in range(K):
            a = from_left_blas(ys[jj], left, w)
            left = np.maximum(
                0.0,
                (rev_xs[jj].transpose(0, 2, 1)[:, None] @ a).sum(0) * (1.0 + sign * 1e-11)
                + sign * 1e-150,
            )
            require(
                np.isfinite(left).all() and left.min() >= 0.0 and left.max() < 1e100,
                "pos_ip_t range",
            )
            require(max(left.shape) <= 64, "pos_ip_t dim")
        require(left.shape == (Q, 1, 1), "pos_ip_t terminal shape")
        return sum(F(float(x)) for x in left.ravel())

    def pos_ip_tt(xs, ys, w, sign):
        """Positive enclosure of <T_w xs, T_w ys> via Kraus-factorized 512x512 steps."""
        require(sign in (-1, 1), "pos_ip_tt sign")
        check_train(xs, max_entry=1e10, nonneg=True, max_bond=64)
        check_train(ys, max_entry=1e10, nonneg=True, max_bond=64)
        check_weights(w)
        x_mat = np.ones((Q, Q), dtype=np.float64)
        for s in range(K):
            ga = xs[K - 1 - s]
            gu = ys[K - 1 - s]
            ra_in, ra_out = ga.shape[2], ga.shape[1]
            ru_in, ru_out = gu.shape[2], gu.shape[1]
            require(
                x_mat.shape == (Q * ra_in, Q * ru_in) and max(x_mat.shape) <= 512,
                "pos_ip_tt X shape",
            )
            x4 = x_mat.reshape(Q, ra_in, Q, ru_in)
            xw = x4 * w[:, None, None, None] * w[None, None, :, None]
            m4 = np.zeros_like(x4)
            for z in range(Q):
                m4 += np.roll(xw, (z, z), axis=(0, 2))
            m4 *= w[:, None, None, None] * w[None, None, :, None]
            m_mat = np.maximum(
                0.0, m4.reshape(Q * ra_in, Q * ru_in) * (1.0 + sign * 1e-11) + sign * 1e-150
            )
            require(
                np.isfinite(m_mat).all() and m_mat.min() >= 0.0 and m_mat.max() < 1e100,
                "pos_ip_tt M range",
            )
            ba = ga[circ].transpose(0, 3, 1, 2).reshape(Q * ra_in, Q * ra_out)
            bu = gu[circ].transpose(0, 3, 1, 2).reshape(Q * ru_in, Q * ru_out)
            x_mat = np.maximum(
                0.0, (ba.T @ m_mat @ bu) * (1.0 + sign * 1e-11) + sign * 1e-150
            )
            require(
                np.isfinite(x_mat).all()
                and x_mat.min() >= 0.0
                and x_mat.max() < 1e100
                and max(x_mat.shape) <= 512,
                "pos_ip_tt X range",
            )
        require(x_mat.shape == (Q, Q), "pos_ip_tt terminal shape")
        tot = F(0)
        w_f = [F(float(x)) for x in w]
        for i in range(Q):
            for j in range(Q):
                tot += w_f[i] * F(float(x_mat[i, j])) * w_f[j]
        if sign == 1:
            return tot * (1 + F(1, 10**13))
        return max(F(0), tot * (1 - F(1, 10**13)))

    def scale_pos(cores):
        check_train(cores, max_entry=1e10, nonneg=True, max_bond=64)
        _, n_est = compress(cores, max(g.shape[2] for g in cores))
        require(math.isfinite(n_est) and n_est > 0.0, "n_est range")
        s_core = float(n_est ** (1.0 / K)) * (1.0 + 1e-7 / K + 1e-10)
        require(math.isfinite(s_core) and 0.05 < s_core < 10.0, "s_core range")
        scaled = [g / s_core for g in cores]
        check_train(scaled, max_entry=1e10, nonneg=True, max_bond=64)
        for g in scaled:
            nz = g[g > 0.0]
            require(nz.size > 0 and float(nz.min()) > 1e-200, "scale_pos underflow guard")
        return scaled, F(s_core) ** K

    def compress(v, rank):
        left = []
        carry = np.ones((1, 1), dtype=np.float64)
        for g in v:
            a = carry @ g
            x, carry = np.linalg.qr(a.reshape(-1, a.shape[2]))
            left.append(x.reshape(Q, -1, x.shape[1]))
        right = []
        for g in left[:0:-1]:
            a = (g @ carry).transpose(1, 0, 2).reshape(g.shape[1], -1)
            u, s, vt = np.linalg.svd(a, full_matrices=False)
            carry = u[:, :rank] * s[:rank]
            right.append(vt[:rank].reshape(-1, Q, a.shape[1] // Q).transpose(1, 0, 2).copy())
        top = left[0] @ carry
        sc = float(np.linalg.norm(top))
        return [top / sc] + right[::-1], sc

    rng = np.random.default_rng(7)
    f32, f64 = np.float32, np.float64

    def padded(v, rank, dt, eps):                              # v with bonds enlarged to at most rank, small noise in the new entries
        d = [1] + [max(g.shape[2], min(rank, Q ** min(i + 1, K - 1 - i, 5))) for i, g in enumerate(v[:-1])] + [1]; out = []
        for i, g in enumerate(v):
            a = np.zeros((Q, d[i], d[i + 1]), dt)
            if a.shape != g.shape: a += (eps * rng.standard_normal(a.shape) / math.sqrt(Q * d[i])).astype(dt); a[:, : g.shape[1], : g.shape[2]] = 0
            a[:, : g.shape[1], : g.shape[2]] += g; out.append(a)
        return out

    def grow(v, w, rank, dt=np.float32, **kw):                 # one sweep with a randomly enlarged output space
        y = padded(rev(v), rank, dt, 1e-3); return cast(sweep(cast(v, dt), w, y=y, **kw)[0], f32)

    def relax(v, w, cycles, src=None, al=0.0):
        """Chebyshev cycles (n > 0) and plain steps (n < 0) for (sigma - T_w) v = al*src, |v| = 1; untrusted"""
        sig = None; s0 = () if src is None else ((src, al),)
        for n in cycles:
            for x in (nodes(n, theta) if n > 0 and sig else [0.0] * abs(n)):
                v, s = sweep(v, w, srcs=s0 + (((v, -x * sig),) if x else ())); sig = s + (x * sig if x else 0.0)
        return v, sig

    delta = product(np.eye(Q)[0]); free = product(np.full(Q, 0.5))
    half_corr = lambda w: np.array([w @ np.roll(w, -j) for j in range(Q)], dtype=np.float64) * 0.5
    def first(w):                      # T_w applied to the product vector 1/2
        u = product(half_corr(w)); u[0] = u[0] * float(w.sum()); return u

    # 1. positive short products: first cap on lambda_0
    a2 = image(image(delta, w0), w0); u3 = image(image(first(w0), w0), w0)
    c6_lo = pos_ip_t(a2, u3, w0, -1); c7_hi = pos_ip_tt(a2, u3, w0, 1); c7_lo = pos_ip_tt(a2, u3, w0, -1)
    require(c6_lo > 0 and c7_lo > 0 and c7_hi > 0, "C6/C7 positivity")
    cap_cur = up(c7_hi / c6_lo); log("cap %.5f E %.6f" % (float(cap_cur), float(e_bound))); del a2, u3; gc.collect()

    # 2. lower bound on lambda_0
    v = compress(image(first(wt), wt), 8)[0]; v = grow(v, wt, 36, f64)
    v, lt = relax(v, wt, (-6, 12, -2, 16, -2, 16, -2, 16, -3)); z, _ = relax(v, w0, (-3, 16, -2, 16, -2))
    z, _ = relax(grow(z, w0, w_low), w0, (-1, 12, -3))
    z = balance(cast(z, f64)); z2 = gram_plain(plain(z)); y2 = gram_circ(z, w0, side=-1)
    require(z2 > 0 and y2 > 0, "z2/y2 positivity"); low = F(int(math.sqrt(float(y2 / z2)) * 10**7) - 1, 10**7)
    require(low > 0 and y2 > low**2 * z2, "LOW bound failed"); l_target = e_bound * low
    log("LOW=%.7f L=%.7f lam_t(36)=%.7f gap(36)=%.3e" % (float(low), float(l_target), lt, float(l_target)/lt - 1)); del z

    # 3. certified chains: T v_{i-1} - x_i v_{i-1} = l_i (v_i + r_i), |r_i| <= e_i, |v_i| <= UNIT
    def chain(initial, w, is_free, spec, keep):
        data = [(initial if 0 in keep else None, F(1), F(0), F(0))]; old = initial; k_ex = 3 if is_free else 2; lam = float(low)
        for i, (x, r) in enumerate(spec, 1):
            fast = r < 0; r = abs(r); x = x * lam
            if i <= k_ex:
                require(x == 0, "prefix"); vv, sc = scale_pos(first(w) if is_free and i == 1 else image(old, w)); err = F(1, 10**9) if i == k_ex else F(0)   # one combined exact step
            else:
                y = None; src = ((old, -x),) if x else (); b = old[K // 2].shape[2]
                if b != r: y = rev(compress(old, r)[0] if b > r else padded(old, r, f64, 1e-4))
                if i <= 14: tr, s_f = sweep(old, w, y=y, srcs=src, back=i <= 10 or y is not None or x != 0)
                else:
                    o = cast(old, f32); tr, s_f = sweep(o, w, y=None if y is None else cast(y, f32), srcs=((o, -x),) if x else (), back=y is not None or x != 0); tr = cast(tr, f64)
                if i <= 6: tr, s_f = sweep(old, w, y=rev(tr), back=True)
                require(math.isfinite(s_f) and s_f > 0, "positive trial scale"); vv = balance(tr); nn = math.sqrt(ov(vv, vv)); vv[0] = vv[0] / nn; s_f *= nn; sc = F(s_f)
                err = up(root(gram_circ(old, w, ((vv, -s_f),) + src, fast=fast, nb=32)) / sc)
            require(sc > 0 and norm(vv) <= UNIT, "unit norm bound"); data.append((vv if i in keep else None, sc, err, F(x))); old = vv
        return data

    def rnd(x, side, bits=160):                     # relative outward rounding of an exact rational
        k = bits - x.numerator.bit_length() + x.denominator.bit_length(); y = x * F(2) ** k
        return F(math.floor(y) if side < 0 else math.ceil(y)) / F(2) ** k

    def power(data, i, cap):                        # plain steps: T^i v_0 = size (v_i + s), |s| <= e
        size, e = F(1), F(0); require(data[i][2] > 0, "inside the exact prefix")
        for _, sc, err, x in data[1 : i + 1]: require(x == 0, "plain step"); size *= sc; e = rnd(err + cap * e / sc, 1)
        return size, e

    def start_above(data, lam):                     # <p, v_0> <= result whenever T p = lam' p, |p| = 1, lam' >= lam
        q = UNIT
        for _, sc, err, x in reversed(data[1:]): require(lam > x, "shift"); q = rnd(sc * (q + err) / (lam - x), 1)
        return q

    def end_below(data, lam, q):                    # <p, v_N> >= result whenever p T = lam' p, |p| = 1, lam' >= lam, <p, v_0> >= q
        for _, sc, err, x in data[1:]: require(lam > x, "shift"); q = rnd((lam - x) * q / sc - err, -1); require(q > 0, "overlap lost")
        return q

    plain_a, tail_a = (1, 1) + (64,) * 6 + (48,) * 5 + (56,) + tuple(-min(80, 56 + i) for i in range(1, 27)), ((-0.987, -88), (0.955, -88))
    plain_b = (1, 1, 1) + (56,) * 5 + (48,) * 5 + tuple(-min(64, 48 + i // 2) for i in range(1, 40))
    plain_u, tail_u = (1, 1, 1) + (40,) * 5 + (44,) * 4, ((-0.985, -88), (0.95, -88), (-0.9, -88), (0.0, -88), (-0.985, -88), (0.8, -88), (0.0, -88))
    ia, ib = len(plain_a), len(plain_b); pl = lambda t: [(0.0, r) for r in t]
    pairs = [(0, 7), (6, 6), (8, 8), (12, 12), (ib // 2, ib // 2)]                   # (0, 7) stands for the exact positive C_7
    da = chain(delta, w0, False, pl(plain_a) + list(tail_a), {a for a, _ in pairs[1:]} | {ia}); log("chain a", " ".join("%.0e" % float(d[2]) for d in da[3:9] + da[12::4]))
    db = chain(free, w0, True, pl(plain_b), {b for _, b in pairs[1:]} | {ib}); log("chain b", " ".join("%.0e" % float(d[2]) for d in db[4::4]))

    def c_low(ra, rb, d, cap):
        (s, e), (t, g) = power(da, ra, cap), power(db, rb, cap); return s * t * (d - UNIT * (e + g) - e * g)

    for ra, rb in pairs:
        j = ra + rb; c = c7_lo if ra == 0 else c_low(ra, rb, scalar(da[ra][0], db[rb][0])[0], cap_cur)
        if c <= 0: log("pair", ra, rb, "no use"); continue
        s, e = power(db, j, cap_cur); p0 = rnd(c / (s * (UNIT + e)), -1); lo_m, hi_m = 1.0, float(cap_cur / low); best = None
        for _ in range(14):
            mid = 0.5 * (lo_m + hi_m); m = F(int(float(low) * mid * 10**6) + 1, 10**6)
            if m < cap_cur and start_above(da, m) < p0: best, hi_m = m, mid
            else: lo_m = mid
        if best is not None: cap_cur = best
        log("pair", ra, rb, "cap/LOW %.5f" % float(cap_cur / low))
    d_mid = scalar(da[ia][0], db[ib][0])[0]
    du = chain(free, wt, True, pl(plain_u) + list(tail_u), {len(plain_u) + len(tail_u)}); log("chain u", " ".join("%.0e" % float(d[2]) for d in du[4:]))
    slices = []; h = du[-1][0]; cut = [low + (cap_cur - low) * F(i, n_sl) ** 2 for i in range(n_sl + 1)]
    for i in range(n_sl):
        l, r = cut[i], cut[i + 1]
        c = c_low(ia, ib, d_mid, r); require(c > 0, "center overlap"); a0 = start_above(da, l); f0 = rnd(c / (r ** (ia + ib) * a0), -1)
        p = end_below(du, e_bound * l, f0)
        if i in (0, n_sl - 1): log("slice", i, "P %.5f; <p0,f> >= %.4e; p0(0) <= %.4e d_mid %.5f accs %.4f %.4f" % (float(p), float(f0), float(a0), float(d_mid), float(power(da, ia, r)[1]), float(power(db, ib, r)[1])))
        slices.append((l, p))
    log("cap/LOW=%.5f P=%.5f" % (float(cap_cur / low), float(slices[0][1]))); del da, db, du; gc.collect()

    # 4. trial vector of the inhomogeneous equation
    src = cast((compress(h, 72)[0] if h[K // 2].shape[2] > 72 else h), f32)                      # cheaper source for the untrusted sweeps
    if scalar(h, balance(v))[0] < 0: v[0] = -v[0]
    for r, cyc in ranks:
        if v[K // 2].shape[2] < r: v = grow(v, wt, r, srcs=((src, alpha),))
        v, mu = relax(v, wt, cyc, src, alpha)
        log("rank", r, "sigma %.7f" % mu)
    v = balance(v, f32); gc.collect()

    # 5. final residual
    dist = distance(v, h, 1.25); mu = min(float(l_target) - 1e-7, mu); require(F(mu) < l_target, "mu < L"); log("dist %.5f mu %.7f L %.7f" % (float(dist), mu, float(l_target)))
    ac = alpha * kappa; err = root(gram_circ(v, wt, ((v, -mu), (h, ac)), nb=80)); require(all(dist < F(5, 4) * pl for _, pl in slices), "distance")
    def ratio(e, a): return max(e / ((e_bound * l - F(mu)) * (F(5, 4) * pl - dist) + F(a) * pl) for l, pl in slices)
    log("err %.4e ratio %.4f (slice 0: %.4f, last: %.4f)" % (float(err), float(ratio(err, ac)), float(err / (F(ac) * slices[0][1])), float(err / ((e_bound * slices[-1][0] - F(mu)) * (F(5, 4) * slices[-1][1] - dist) + F(ac) * slices[-1][1]))))
    require(ratio(err, ac) < 1, "residual")
    return 1 / beta


def enclosure():
    lo = temperature_lower()
    hi = temperature_upper()
    require(lo < hi, "invalid interval")
    return lo, hi


if __name__ == "__main__":
    lo_val, hi_val = enclosure()
    print(json.dumps({"interval": [str(lo_val), str(hi_val)]}))
