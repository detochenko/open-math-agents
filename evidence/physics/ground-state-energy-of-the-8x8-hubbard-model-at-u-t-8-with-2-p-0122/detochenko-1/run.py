"""Certified 8 x 8 Hubbard energy bounds. See README.md for proofs and data provenance."""
import os
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import base64, itertools, json, lzma, math, sys, time
from fractions import Fraction
import numpy as np
from mpmath import mp, mpf

mp.dps = 40
np.seterr(all="ignore")
T0 = time.time()


def log(text):
    print("%6.1f s  %s" % (time.time() - T0, text), flush=True)


# ---------------------------------------------------------------- upper bound
EPS = 2.0 ** -53
G1 = 128 * EPS
G2 = 4096 * EPS
QRC = 32 * EPS


def fro(x):
    """upper bound of the Frobenius norms of a stack of matrices"""
    return np.sqrt(np.einsum("...ij,...ij->...", x, x)) * (1 + G2)


def qrdet(x):
    """determinants from Householder QR: product of the diagonal of R times (-1)^(number of reflections)"""
    h, tau = np.linalg.qr(x, mode="raw")
    return np.prod(np.einsum("...ii->...i", h), -1) * (-1.0) ** (tau != 0).sum(-1)


def integer_element(A0, B0, Pu, Pd, T, U, c, s, w):
    """one matrix element (overlap, overlap * energy) for a nearly singular overlap matrix, with integers: S is an exact dyadic matrix, elimination
    with partial pivoting in fixed point with p = 400 binary digits.  The entries of S are below 2^7 and partial pivoting lets them grow by less than
    2^56, so the computed triangular factors belong to a matrix that differs from S by less than 2^-300 (entrywise).  The inverse X is checked
    afterwards: S X - 1 is computed exactly and is below 2^-250, X is below 2^45.  So the determinant (relative) and the density matrix have
    errors below 2^-190, far below the rounding of the returned floats."""
    p, N, V = 400, A0.shape[1], len(A0)
    big = lambda x: np.array([[int(v) for v in r] for r in x * 512.0], dtype=object)
    C, Z = int(c * 2.0 ** 80), int(s * 2.0 ** 80)
    assert Fraction(float(c)) == Fraction(C, 2 ** 80) and Fraction(float(s)) == Fraction(Z, 2 ** 80)
    a0, b0, pu, pd = big(A0), big(B0), big(Pu), big(Pd)
    P = np.concatenate([np.concatenate([C * pu, -Z * pd], 1), np.concatenate([Z * pu, C * pd], 1)])
    S = np.concatenate([a0.T @ P[:V], b0.T @ P[V:]])
    n = 2 * N
    M = np.concatenate([S * 2 ** (p - 98), np.array([[int(i == j) << p for j in range(n)] for i in range(n)], dtype=object)], 1)
    det = mpf(1)
    for k in range(n):
        q = k + max(range(n - k), key=lambda i: abs(M[k + i, k]))
        if q != k:
            M[[k, q]], det = M[[q, k]], -det
        det *= mpf(int(M[k, k])) / mpf(2) ** p
        row = M[k, k:] * 2 ** p // M[k, k]
        f = M[:, k].copy()
        f[k] = 0
        M[:, k:] = M[:, k:] - f[:, None] * row // 2 ** p
        M[k, k:] = row
    X = M[:, n:]
    R = S @ X - np.array([[int(i == j) << (p + 98) for j in range(n)] for i in range(n)], dtype=object)
    assert max(abs(v) for v in R.ravel()) < 2 ** (p + 98 - 250) and max(abs(v) for v in X.ravel()) < 2 ** (p + 45)
    Y = P @ X
    row = lambda i, j, H: (Y[i * V:i * V + V, j * N:j * N + N] * H).sum(1)
    t = np.array([[int(v) for v in r] for r in T], dtype=object)
    e = Fraction(int(row(0, 0, t @ a0).sum() + row(1, 1, t @ b0).sum()), 2 ** (p + 98))
    e += Fraction(U) * Fraction(int((row(0, 0, a0) * row(1, 1, b0) - row(0, 1, b0) * row(1, 0, a0)).sum()), 2 ** (2 * p + 196))
    ov = det * mpf(float(w))
    return float(ov), float(ov * mpf(e.numerator) / mpf(e.denominator))


def direct_block(A0, B0, Pu, Pd, T, U, c, s, w, scale):
    """the same as pair_block for single elements, from the full 2N x 2N overlap matrix (used where both pivots are bad);
    the few elements whose error is above 1e-6 * scale go to integer_element"""
    N, V = A0.shape[1], len(A0)
    c, s, O = c[:, None, None], s[:, None, None], np.zeros((V, N))
    F = np.block([[A0, O], [O, B0]])
    P = np.concatenate([np.concatenate([c * Pu, -s * Pd], 2), np.concatenate([s * Pu, c * Pd], 2)], 1)
    S = F.T @ P
    X = np.linalg.inv(S)
    nS, nX, nP, nF = fro(S), fro(X), fro(P), fro(F)
    r = fro(np.eye(2 * N) - S @ X) + G1 * 2 * (nP * nF * nX + 2 * N)
    worst = ~(r < .1)
    r = np.where(worst, 0, r)
    q = 1 / (1 - r)
    f = np.expm1(math.sqrt(2 * N) * nX * q * (QRC * 4 * N * N * nS + 2 * G1 * nP * nF) + 200 * EPS)
    worst |= ~(f < .4)
    f = np.where(worst, 0, f / (1 - f))
    ov = qrdet(S) * w
    Y = P @ X
    nY = fro(Y)
    dY = q * (r * nY + 4 * G1 * nP * nX)
    row = lambda i, j, H: np.einsum("bij,ij->bi", Y[:, i * V:i * V + V, j * N:j * N + N], H)
    g = [row(0, 0, A0), row(0, 1, B0), row(1, 0, A0), row(1, 1, B0)]
    dg = (dY + G1 * nY) * nF
    ng = sum(np.sqrt((x * x).sum(-1)) for x in g) * (1 + G2)
    e = row(0, 0, T @ A0).sum(-1) + row(1, 1, T @ B0).sum(-1) + U * (g[0] * g[3] - g[1] * g[2]).sum(-1)
    de = 8 * (dY + G2 * nY) * nF + U * (2 * dg * (ng + dg) + G2 * ng * ng)
    m = np.abs(ov)
    worst |= ~(m * (f * (np.abs(e) + de) + de) < 1e-6 * scale)
    if worst.any():
        m, ov, f, e, de = (np.where(worst, 0, v) for v in (m, ov, f, e, de))
        x = np.array([integer_element(A0, B0, Pu[k], Pd[k], T, U, c[k, 0, 0], s[k, 0, 0], w) for k in np.flatnonzero(worst)])
        y = np.abs(x).sum(0)
        return ov.sum() + x[:, 0].sum(), (ov * e).sum() + x[:, 1].sum(), \
            (m * f).sum() + G2 * (m.sum() + y[0]) + 1e-30, (m * (f * (np.abs(e) + de) + de)).sum() + G2 * ((m * np.abs(e)).sum() + y[1]) + 1e-30
    return ov.sum(), (ov * e).sum(), (m * f).sum() + G2 * m.sum(), (m * (f * (np.abs(e) + de) + de)).sum() + G2 * (m * np.abs(e)).sum()


def torus(L):
    a = np.arange(L * L)
    x, y = np.divmod(a, L)
    return a, x, y, lambda p, q: (p % L) * L + q % L


def hopping(L):
    a, x, y, f = torus(L)
    T = np.zeros((L * L, L * L))
    for j in (f(x + 1, y), f(x - 1, y), f(x, y + 1), f(x, y - 1)):
        T[a, j] -= 1
    return T


def space_group(L):
    """translations times {1, x -> -x, y -> -y, both}: 4 L^2 permutations"""
    a, x, y, f = torus(L)
    return np.array([f(p * x + i, q * y + j) for p in (1, -1) for q in (1, -1) for i in range(L) for j in range(L)])


def spin_nodes(nb):
    """Gauss-Legendre in cos(beta): exact float pairs (c, s) ~ (cos, sin)(beta/2) and positive weights"""
    z, w = np.polynomial.legendre.leggauss(nb)
    return np.sqrt((1 + z) / 2), np.sqrt((1 - z) / 2), w / 2


def pair_block(A0, B0, Pu, Pd, T, U, nodes, scale=1.0):
    """sum over a stack of spatially moved determinants (Pu, Pd) and the spin nodes of <A0 B0| R(beta) |Pu Pd> and of the same with H;
    returns n, h and rigorous bounds of their errors.  All matrix entries are multiples of 2^-9, so the 28 x 28 overlaps are exact.
    Elements with an error above 1e-10 * scale are recomputed by direct_block."""
    tr = lambda q: np.swapaxes(q, 1, 2)
    N = A0.shape[1]
    A, B, C, D = A0.T @ Pu, A0.T @ Pd, B0.T @ Pu, B0.T @ Pd
    l = [np.linalg.slogdet(q)[1] for q in (A, B, C, D)]
    fl = l[1] + l[2] > l[0] + l[3]
    pick = lambda p, q: np.where(fl[:, None, None], q, p)
    Pu, Pd, A, B, C, D = pick(Pu, Pd), pick(Pd, Pu), pick(A, B), pick(B, A), pick(C, D), pick(D, C)
    I, sq = np.eye(N), math.sqrt(N)
    XA, XD = np.linalg.inv(A), np.linalg.inv(D)
    nA0, nB0, nP, nQ, nXA, nXD = fro(A0), fro(B0), fro(Pu), fro(Pd), fro(XA), fro(XD)
    rA = fro(I - XA @ A) + G1 * (nXA * fro(A) + sq)
    rD = fro(I - XD @ D) + G1 * (nXD * fro(D) + sq)
    bad0 = (rA > .1) | (rD > .1)
    rA, rD = np.minimum(rA, .5), np.minimum(rD, .5)
    kA, kD = rA / (1 - rA), rD / (1 - rD)

    def solved(X, nX, k, R, nR):
        v = X @ R
        nv, e0 = fro(v), G1 * nX * nR
        return v, nv, k * (nv + e0) + e0
    a, na, da = solved(XA, nXA, kA, A0.T, nA0)
    d, nd, dd = solved(XD, nXD, kD, B0.T, nB0)
    K, nK, dK = solved(XA, nXA, kA, B, fro(B))
    L, nL, dL = solved(XD, nXD, kD, C, fro(C))
    W = Pd - Pu @ K
    nW = fro(W)
    dW = nP * dK + G1 * (nP * nK + nQ + nW)
    la, LK = L @ a, L @ K
    nla, nLK = fro(la), fro(LK)
    dla = dL * (na + da) + nL * da + G1 * nL * na
    dLK = dL * (nK + dK) + nL * dK + G1 * nL * nK
    aT, dT, laT = tr(a), tr(d), tr(la)
    ta, td, tla = T @ aT, T @ dT, T @ laT
    g0 = np.einsum("bij,bij->bi", Pu, aT)
    dg0 = nP * da + G1 * nP * na
    h0 = np.einsum("bij,bij->b", Pu, ta)
    dh0 = 4 * nP * da + 8 * G2 * nP * na
    # determinants of the two pivots, relative errors
    det0 = qrdet(A) * qrdet(D)
    qr = sq * QRC * N * N * (1 + G2)
    f0 = qr * (nXA * fro(A) / (1 - rA) + nXD * fro(D) / (1 - rD))
    n = h = en = eh = 0.0
    ii = np.arange(N)
    for c, s, w in zip(*nodes):
        cc, ss = np.where(fl, s, c), np.where(fl, -c, s)
        t = ss / cc
        t2 = t * t
        t1, q2 = t[:, None], t2[:, None, None]
        Q = q2 * LK
        Q[:, ii, ii] += 1
        nq = fro(Q)
        dQ = t2 * dLK * (1 + G1) + G1 * (t2 * nLK + nq + sq)
        Z = np.linalg.inv(Q)
        nZ = fro(Z)
        r = fro(I - Q @ Z) + G1 * (nq * nZ + sq) + dQ * nZ
        q = 1 / (1 - np.minimum(r, .5))
        f = np.expm1(nZ * q * (qr * nq + sq * dQ) + f0 + 200 * EPS)
        ov = det0 * qrdet(Q) * (cc * cc) ** N * w
        # relative error of the overlap (product of three determinants and cos^2N)
        f = np.where(f < .5, f / (1 - np.minimum(f, .5)), 1.0)
        WZ, PZ = W @ Z, Pd @ Z
        VZ = (1 + q2) * PZ - q2 * WZ
        nWZ, nPZ, nVZ = fro(WZ), fro(PZ), fro(VZ)
        dWZ = q * (r * nWZ + (dW + G1 * nW) * nZ)
        dPZ = q * (r * nPZ + G1 * nQ * nZ)
        dVZ = (1 + t2) * dPZ + t2 * dWZ + G1 * ((1 + t2) * nPZ + t2 * nWZ)
        e1 = dWZ * (nla + dla) + nWZ * dla + G1 * nWZ * nla
        e2 = dWZ * (nd + dd) + nWZ * dd + G1 * nWZ * nd
        e3 = dVZ * (nla + dla) + nVZ * dla + G1 * nVZ * nla
        e4 = dVZ * (nd + dd) + nVZ * dd + G1 * nVZ * nd
        row = lambda x, y: np.einsum("bij,bij->bi", x, y)
        s1, s2, s3, s4 = row(WZ, laT), row(WZ, dT), row(VZ, laT), row(VZ, dT)
        uu, ud, du, dn = g0 + t2[:, None] * s1, -t1 * s2, t1 * (g0 - s3), s4
        vn = lambda x: np.sqrt((x * x).sum(-1)) * (1 + G2)
        nuu, nud, ndu, ndn = vn(uu), vn(ud), vn(du), vn(dn)
        at = np.abs(t)
        duu = dg0 + t2 * e1 + G1 * (nuu + vn(g0) + t2 * nWZ * nla)
        dud = at * e2 + G1 * nud
        ddu = at * (dg0 + e3) + G1 * (ndu + at * (vn(g0) + nVZ * nla))
        ddn = e4
        e = h0 + t2 * np.einsum("bij,bij->b", WZ, tla) + np.einsum("bij,bij->b", VZ, td) + U * (uu * dn - ud * du).sum(-1)
        de = dh0 + 4 * (t2 * e1 + e4) + 8 * G2 * (t2 * nWZ * nla + nVZ * nd + nP * na)
        de = de + U * (duu * (ndn + ddn) + nuu * ddn + dud * (ndu + ddu) + nud * ddu + G2 * (nuu * ndn + nud * ndu))
        m = np.abs(ov)
        bad = bad0 | (r > .1) | (f > .4) | ~(m * (f * (np.abs(e) + de) + de) < 1e-10 * scale)
        if bad.any():
            g = np.flatnonzero(bad)
            x = direct_block(A0, B0, Pu[g], Pd[g], T, U, cc[g], ss[g], w, scale)
            n, h, en, eh = n + x[0], h + x[1], en + x[2], eh + x[3]
            m, ov, f, e, de = (np.where(bad, 0, v) for v in (m, ov, f, e, de))
        n, h = n + ov.sum(), h + (ov * e).sum()
        en += (m * f).sum() + G2 * m.sum()
        eh += (m * (f * (np.abs(e) + de) + de)).sum() + G2 * (m * np.abs(e)).sum()
    return n, h, en * (1 + G2), eh * (1 + G2)


def high_spin(DA, DB, S, nb=29):
    """matrix <D_i| P_S |D_j> for one total spin S (Gauss-Legendre with 29 nodes integrates degree 57 exactly)"""
    M, N = len(DA), DA[0].shape[1]
    z, w = np.polynomial.legendre.leggauss(nb)
    pS = w * (2 * S + 1) / 2 * np.polynomial.legendre.legval(z, np.eye(S + 1)[S])
    out = np.zeros((M, M))
    c, s = np.sqrt((1 + z) / 2)[:, None, None], np.sqrt((1 - z) / 2)[:, None, None]
    for i in range(M):
        for j in range(i, M):
            X = np.block([[c * (DA[i].T @ DA[j]), -s * (DA[i].T @ DB[j])], [s * (DB[i].T @ DA[j]), c * (DB[i].T @ DB[j])]])
            out[i, j] = out[j, i] = pS @ qrdet(X)
    return out


def upper(DA, DB, L=8, U=8.0, nb=10, log=None):
    """rigorous upper bound of E_0 (total) from the determinants; the coefficients come from the generalised eigenvalue problem"""
    M, V, N = len(DA), L * L, DA[0].shape[1]
    T, G, nodes = hopping(L), space_group(L), spin_nodes(nb)
    n, h, en, eh = (np.zeros((M, M)) for _ in range(4))
    size = [math.exp(.5 * (np.linalg.slogdet(x.T @ x)[1] + np.linalg.slogdet(y.T @ y)[1])) for x, y in zip(DA, DB)]
    for j in range(M):
        Pu, Pd = DA[j][G], DB[j][G]
        for i in range(j + 1):
            r = np.zeros(4)
            for k in range(0, len(G), 64):
                r += pair_block(DA[i], DB[i], Pu[k:k + 64], Pd[k:k + 64], T, U, nodes, size[i] * size[j])
            r /= len(G)
            for m, v in zip((n, h, en, eh), r):
                m[i, j] = m[j, i] = v
        if log:
            log("determinant %d of %d" % (j + 1, M))
    q = 1 / np.sqrt(np.diag(n))
    w, v = np.linalg.eigh(n * q[:, None] * q)
    X = q[:, None] * v[:, w > 1e-9] / np.sqrt(w[w > 1e-9])
    e, y = np.linalg.eigh(X.T @ h @ X)
    c = X @ y[:, 0]
    a = np.abs(c)
    cn, ch = c @ n @ c, c @ h @ c
    dn = (a @ en @ a + 4 * G2 * (a @ np.abs(n) @ a)) * (1 + G2)
    dh = (a @ eh @ a + 4 * G2 * (a @ np.abs(h) @ a)) * (1 + G2)
    # the spin filter sum_k w_k R(beta_k) = sum_S p_S P_S : its negative p_S are compensated
    hmax = (4 * 2 + U) * N
    nrm = (a @ np.array(size)) * (1 + 1e-6)
    leak = 0.0
    for S, p in enumerate(filter_coefficients(nodes, N)):
        if S and p < 0:
            wS = nrm ** 2 if p > -1e-13 else c @ high_spin(DA, DB, S) @ c + 1e-11 * nrm ** 2
            leak += -p * max(wS, 0.0) * (1 + 1e-9)
    lo, hi = cn - dn, cn + dn + leak
    num = ch + dh + hmax * leak
    if log:
        log("norm %.3g error %.2e, energy %.6g error %.2e, spin leak %.2e, |c| norm %.3g" % (cn, dn, ch, dh, leak, nrm))
    assert lo > 0
    if log:
        log("variational energy per site %.8f, errors: norm %.1e, energy %.1e, spin leak %.1e" % (ch / cn / V, dn, dh, leak))
    return num / (hi if num < 0 else lo) + 1e-12 * abs(num), n, h, c


def filter_coefficients(nodes, N):
    """p_S = sum_k w_k r_k^N P_S(cos beta_k) for S = 0..N, rounded down; (c_k, s_k) = sqrt(r_k) (cos, sin)(beta_k / 2)"""
    out = [mpf(0)] * (N + 1)
    for c, s, w in zip(*nodes):
        c, s, w = mpf(float(c)), mpf(float(s)), mpf(float(w))
        r = c * c + s * s
        x = (c * c - s * s) / r
        w = w * r ** N
        p, q = mpf(1), x
        for S in range(N + 1):
            out[S] += w * p
            p, q = q, ((2 * S + 3) * x * q - (S + 1) * p) / (S + 2)
    return [float(v) - 1e-17 for v in out]


# ---------------------------------------------------------------- lower bound: correlation functions
class Lattice:
    """L x L torus, its eight point operations, and the numbering of the correlation functions
    E_n(I; J) = sum over s_1..s_n of <c+_{i1 s1} .. c+_{in sn} c_{jn sn} .. c_{j1 s1}>"""

    def __init__(s, L):
        s.L, s.V = L, L * L
        s.a, s.x, s.y, f = torus(L)
        s.f, x, y = f, s.x, s.y
        s.add, s.sub = f(x[:, None] + x, y[:, None] + y), f(x[:, None] - x, y[:, None] - y)
        s.ops = [f(p * x + q * y, r * x + t * y) for p, q, r, t in
                 ((1, 0, 0, 1), (-1, 0, 0, 1), (1, 0, 0, -1), (-1, 0, 0, -1), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, -1, 0), (0, -1, -1, 0))]
        s.table = [(g[:, None] * s.V + g).ravel().astype(np.int16) for g in s.ops]
        s.nb = [int(f(*b)) for b in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        s.reps, w = np.unique(np.min(s.ops, 0), return_counts=True)
        s.wt, s.nn = w.astype(float), len(w)
        kr = (x[:, None] * x + y[:, None] * y) % L
        s.phase = np.cos(2 * np.pi / L * kr) + 1j * np.sin(2 * np.pi / L * kr)

    def canon(s, I, J):
        """code of E_n(I; J): the smallest one over the point group, the translations, hermitian conjugation and the common permutations of the
        pairs (i, j)"""
        n, V = len(I), s.V
        raw = np.zeros(I.shape[1], np.int64)
        for q in list(I[1:]) + list(J):
            raw = raw * V + s.sub[q, I[0]]
        raw, inv = np.unique(raw, return_inverse=True)
        best = np.empty_like(raw)
        for a in range(0, len(raw), 16384):
            d = [raw[a:a + 16384] // V ** k % V for k in range(2 * n - 1)][::-1]
            best[a:a + 16384] = s.smallest([0 * d[0]] + d[:n - 1], d[n - 1:])
        return best[inv]

    def smallest(s, I, J, family=False):
        n, V, best = len(I), s.V, None
        for A, B in ((I, J), (J, I)):
            for c in range(n):
                a, b = ([s.sub[x, A[c]].astype(np.int16) for x in q] for q in (A, B))
                for g, h in zip(s.ops, s.table):
                    if family:
                        code, rest, base = 0, ordered([g[x] for k, x in enumerate(a) if k != c]) + ordered([g[x] for x in b]), V
                    else:
                        code, rest, base = g[b[c]], ordered([h[x * V + y] for k, (x, y) in enumerate(zip(a, b)) if k != c]), V * V
                    for r in rest:
                        code = code * base + r
                    best = code if best is None else np.minimum(best, code)
        return best

    def decode(s, u, n):
        V2 = s.V ** 2
        d = [u // V2 ** k % V2 for k in range(n - 1)]
        return np.array([0 * u] + [q // s.V for q in d]), np.array([u // V2 ** (n - 1)] + [q % s.V for q in d])

    def family(s, I, J):
        """code common to the functions E_n(I; J p) for all permutations p"""
        return np.concatenate([s.smallest(I[:, a:a + 16384], J[:, a:a + 16384], True) for a in range(0, I.shape[1], 16384)] + [np.zeros(0, np.int64)])


def ordered(q):
    """sorts the columns of a list of rows"""
    for i in range(len(q) - 1, 0, -1):
        for j in range(i):
            q[j], q[j + 1] = np.minimum(q[j], q[j + 1]), np.maximum(q[j], q[j + 1])
    return q


def parity(q):
    return (-1) ** sum(q[i] > q[j] for i in range(len(q)) for j in range(i + 1, len(q)))


def normal_order(seq):
    """a product of operators c+ and c as a sum of functions E_n: [(coefficient, pairs of positions with equal sites, ((creator, annihilator), ..))].
    seq = [(dagger, spin label)]; every label occurs in one c+ and one c and is summed over both spins"""
    out = {}

    def rec(q, sign, con):
        for p in range(len(q) - 1):
            a, b = q[p], q[p + 1]
            if not seq[a][0] and seq[b][0]:
                rec(q[:p] + [b, a] + q[p + 2:], -sign, con)
                rec(q[:p] + q[p + 2:], sign, con + [(a, b)])
                return
        root = {v: v for _, v in seq}

        def find(v):
            while root[v] != v:
                v = root[v]
            return v
        for a, b in con:
            root[find(seq[a][1])] = find(seq[b][1])
        cr, an = [x for x in q if seq[x][0]], [x for x in q if not seq[x][0]]
        sc, sa = [find(seq[x][1]) for x in cr], [find(seq[x][1]) for x in an]
        loops = len({find(v) for _, v in seq} - set(sc))
        pa = [sa.index(v) for v in sc]
        key = tuple(sorted(con)), tuple(sorted((cr[i], an[j]) for i, j in enumerate(pa)))
        out[key] = out.get(key, 0) + sign * parity(pa[::-1]) * 2.0 ** loops
    rec(list(range(len(seq))), 1, [])
    return [(c, con, ln) for (con, ln), c in out.items() if c]


class Linear:
    """linear combinations of functions E_n, one per row; terms (rows, coefficients, codes, n)"""

    def __init__(s, lat):
        s.lat, s.t = lat, []

    def product(s, row, coef, seq, sites):
        """adds coef * (product of operators), sites[k] = sites of the k-th operator"""
        for c, con, ln in normal_order(seq):
            ok = np.ones(sites.shape[1], bool)
            for a, b in con:
                ok &= sites[a] == sites[b]
            cr, an = [i for i, _ in ln], [j for _, j in ln]
            g = np.flatnonzero(ok & ~crowded(sites[cr], sites[an]))
            if len(g):
                s.t.append((row[g], np.full(len(g), coef * c), s.lat.canon(sites[cr][:, g], sites[an][:, g]) if ln else 0 * g, len(ln)))


def crowded(I, J):
    """three creators or three annihilators at one site: the function vanishes"""
    out = np.zeros(I.shape[1], bool)
    for q in (I, J):
        for a, b, c in itertools.combinations(range(len(q)), 3):
            out |= (q[a] == q[b]) & (q[a] == q[c])
    return out


# ---------------------------------------------------------------- relations of spins 1/2: the functions E_n(I; J p), p a permutation, are dependent for n >= 3
PRIME = 32003


def spin_relations(n):
    """permutations, and independent relations between them: the sum over all permutations of three partners vanishes"""
    P = list(itertools.permutations(range(n)))
    pos, rows = {p: i for i, p in enumerate(P)}, set()
    for T in itertools.combinations(range(n), 3):
        for p in P:
            q = []
            for t in itertools.permutations(T):
                r = list(p)
                for a, b in zip(T, t):
                    r[a] = p[b]
                q.append(pos[tuple(r)])
            rows.add(tuple(sorted(q)))
    C = np.zeros((len(rows), len(P)), np.int64)
    for i, q in enumerate(sorted(rows)):
        C[i, list(q)] = 1
    return np.array(P), C[eliminate(C.T.copy())[1]]


def eliminate(M):
    """reduced row echelon form modulo PRIME; returns it with the pivot columns"""
    piv = []
    for c in range(M.shape[1]):
        r = len(piv)
        b = np.flatnonzero(M[r:, c])
        if len(b):
            M[[r, r + b[0]]] = M[[r + b[0], r]]
            M[r] = M[r] * pow(int(M[r, c]), -1, PRIME) % PRIME
            o = M[:, c].copy()
            o[r] = 0
            k = np.flatnonzero(o)
            M[k] = (M[k] - o[k, None] * M[r]) % PRIME
            piv.append(c)
            if r + 1 == len(M):
                break
    return M, piv


def spin_reduce(lat, terms, other=()):
    """rewrites the terms with independent functions.  Functions that occur only in `other` are replaced first, by functions of `terms` if possible.
    All coefficients are multiples of 1/4, so they are exact"""
    out = [[q for q in t if q[3] < 3] for t in (terms, other)]
    for n in (3, 4, 5):
        t = [[q for q in x if q[3] == n] for x in (terms, other)]
        if not t[0] + t[1]:
            continue
        P, C = spin_relations(n)
        main = np.unique(np.concatenate([np.zeros(0, np.int64)] + [q[2] for q in t[0]]))
        u = np.unique(np.concatenate([main] + [q[2] for q in t[1]]))
        I, J = lat.decode(u, n)
        _, first, cnt = np.unique(lat.family(I, J), return_index=True, return_counts=True)
        first = first[cnt > 1]
        pc = np.array([lat.canon(I[:, first], J[p][:, first]) for p in P]).T
        srt = np.argsort(pc, 1, kind="stable")
        sv = np.take_along_axis(pc, srt, 1)
        new = np.ones_like(sv, bool)
        new[:, 1:] = sv[:, 1:] != sv[:, :-1]
        lab = np.empty_like(pc)
        np.put_along_axis(lab, srt, np.take_along_axis(srt, np.maximum.accumulate(np.where(new, np.arange(len(P)), 0), 1), 1), 1)
        rank = np.isin(pc, u).astype(np.int64) + np.isin(pc, main)
        key, inv = np.unique(np.concatenate([lab, rank], 1).astype(np.int8), axis=0, return_inverse=True)
        inv = inv.ravel()
        members = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
        A, B, W = [], [], []
        for k, fm in zip(key.astype(np.int64), members):
            one, la = np.unique(k[:len(P)], return_inverse=True)
            rk, nv = k[len(P):][one], len(one)
            M0 = np.zeros((len(C), nv), np.int64)
            np.add.at(M0.T, la, C.T)
            order = np.argsort(rk, kind="stable")
            M, piv = eliminate(M0[:, order] % PRIME)
            fr = np.setdiff1d(np.arange(nv), piv)
            for den in (1, 2, 4):
                S = np.zeros((nv, len(fr)), np.int64)
                S[order[fr], np.arange(len(fr))] = den
                v = -den * M[:len(piv)][:, fr] % PRIME
                S[order[piv]] = np.where(v > PRIME // 2, v - PRIME, v)
                if not (M0 @ S).any():
                    break
            else:
                raise ArithmeticError("spin relations")
            # M0 S = 0, and S has nv - rank(M0 mod PRIME) >= nv - rank(M0) independent columns, so it spans all solutions of M0 e = 0
            a, b = np.nonzero(S)
            g = rk[a] > 0
            a, b = a[g], b[g]
            A.append(pc[fm][:, one[a]].ravel()), B.append(pc[fm][:, one[order[fr[b]]]].ravel()), W.append(np.tile(S[a, b] / den, len(fm)))
        A, B, W = map(np.concatenate, (A, B, W))
        srt = np.argsort(A, kind="stable")
        A, B, W = A[srt], B[srt], W[srt]
        lo, num = np.searchsorted(A, u), np.searchsorted(A, u, "right") - np.searchsorted(A, u)
        for x, o in zip(t, out):
            for row, c, code, _ in x:
                ix = np.searchsorted(u, code)
                g = num[ix] == 0
                o.append((row[g], c[g], code[g], n))
                for z in range(num[ix].max(initial=0)):
                    g = num[ix] > z
                    k = lo[ix[g]] + z
                    o.append((row[g], c[g] * W[k], B[k], n))
    return out


def collect(terms, codes):
    """constants (rows, values), and merged entries (rows, functions, coefficients); -1 = a function that is not in codes"""
    r, v, c, r0, c0 = [], [], [], [np.zeros(0, int)], [np.zeros(0)]
    for n in sorted({t[3] for t in terms}):
        row, co, code = (np.concatenate([t[i] for t in terms if t[3] == n]) for i in range(3))
        if n == 0:
            r0.append(row), c0.append(co)
            continue
        q, iq = np.unique(code, return_inverse=True)
        key, inv = np.unique(row * len(q) + iq, return_inverse=True)
        co = np.bincount(inv, co)
        k = co != 0
        row, code, co = key[k] // len(q), q[key[k] % len(q)], co[k]
        u, off = codes[n]
        ix = np.minimum(np.searchsorted(u, code), len(u) - 1)
        r.append(row), c.append(co), v.append(np.where(u[ix] == code, off + ix, -1))
    r, v, c = map(np.concatenate, (r, v, c))
    k = np.lexsort((v, r))
    return np.concatenate(r0), np.concatenate(c0), r[k], v[k], c[k]


def independent_rows(r, v, c, nr):
    """complete rows (no function -1), linearly independent: [(functions, coefficients)]"""
    bad = np.zeros(nr, bool)
    bad[r[v < 0]] = True
    k = ~bad[r]
    r, v, c = r[k], v[k], c[k]
    st = np.flatnonzero(np.r_[True, r[1:] != r[:-1]])
    piv, out = {}, []
    for a, b in sorted(zip(st.tolist(), np.r_[st[1:], len(r)].tolist()), key=lambda q: q[1] - q[0]):
        d = dict(zip(v[a:b].tolist(), c[a:b].tolist()))
        while d:
            k = max(d)
            if k not in piv:
                piv[k] = {i: x / d[k] for i, x in d.items()}
                out.append((v[a:b], c[a:b]))
                break
            x0 = d[k]
            for i, x in piv[k].items():
                y = d.get(i, 0.0) - x0 * x
                if abs(y) < 1e-9:
                    d.pop(i, None)
                else:
                    d[i] = y
    return out


# ---------------------------------------------------------------- moment matrices of the dressed electron operators, symmetry by symmetry
class Layout:
    """operators O_mu = E(A;B) c_0 grouped into orbits of the point group; for every star K the moment matrix sum_R e^{iKR} <O+_mu(0) O_nu(R)>
    is a direct sum of real symmetric blocks; a pair of orbits enters them through a small matrix that depends only on the types of the orbits"""

    def __init__(s, lat, items):
        V = lat.V
        canon = lambda A, B: tuple(sorted(zip(A, B)))
        keys = {}
        for A, B in items:
            for g in lat.ops:
                keys.setdefault(canon([int(g[a]) for a in A], [int(g[b]) for b in B]), len(keys))
        img = np.array([[keys[canon([int(g[a]) for a, _ in k], [int(g[b]) for _, b in k])] for k in keys] for g in lat.ops])
        order, s.orb, seen = [], [], set()
        for mu in range(len(keys)):
            if mu in seen:
                continue
            stab = lambda e: tuple(np.flatnonzero(img[:, e] == e).tolist())
            r = min(sorted(set(img[:, mu].tolist())), key=lambda e: (stab(e), e))
            el = list(dict.fromkeys(img[:, r].tolist()))
            seen |= set(el)
            s.orb.append((stab(r), len(order)))
            order += el
        s.keys = [list(keys)[i] for i in order]
        s.no = M = len(order)
        img = np.argsort(order)[img[:, order]]
        s.size = {t: len(set(img[:, a].tolist())) for t, a in s.orb}
        act = {t: img[:, a:a + s.size[t]] - a for t, a in s.orb[::-1]}
        # symmetry sectors of every star: characters of commuting reflections, and a phase convention that makes the matrices real
        s.sect, U = [], {t: [] for t in s.size}
        for iK, K in enumerate(lat.reps):
            keep, grp = [], [lat.a]
            for ig, g in list(enumerate(lat.ops))[1:]:
                if g[K] == K and (g[g] == lat.a).all() and all((g[h] == h[g]).all() for h in grp) and not any((g == h).all() for h in grp):
                    keep.append(ig)
                    grp += [g[h] for h in grp]
            for ch in itertools.product((1, -1), repeat=len(keep)):
                s.sect.append(iK)
                for t, m in s.size.items():
                    Q = np.eye(m, dtype=complex)
                    for ig, c in zip(keep, ch):
                        P = np.zeros((m, m))
                        P[act[t][ig], np.arange(m)] = 1
                        Q = (Q + c * P @ Q) / 2
                    P = np.zeros((m, m))
                    P[act[t][3], np.arange(m)] = 1
                    T = P @ Q.conj()
                    C = np.concatenate([Q + T, 1j * (Q - T)], 1)
                    w, u = np.linalg.eigh((C.conj().T @ C).real)
                    k = w > 1e-9
                    U[t].append(C @ (u[:, k] / np.sqrt(w[k])))
        ns = len(s.sect)
        dims = [sum(U[t][q].shape[1] for t, _ in s.orb) for q in range(ns)]
        s.use = sorted((q for q in range(ns) if dims[q]), key=lambda q: dims[q])
        s.stacks, s.base, at = [], {}, 0
        for n in sorted(set(dims) - {0}):
            qs = [q for q in s.use if dims[q] == n]
            s.stacks.append((at, len(qs), n, np.array([s.sect[q] for q in qs])))
            for q in qs:
                s.base[q] = (at, n)
                at += n * n
        s.len = at
        s.wt = np.concatenate([np.repeat(lat.wt[k], n * n) for _, _, n, k in s.stacks])
        s.basis, off = {}, {}
        for q in s.use:
            B, c = np.zeros((M, dims[q]), complex), 0
            for p, (t, a) in enumerate(s.orb):
                n = U[t][q].shape[1]
                off[q, p] = c
                B[a:a + s.size[t], c:c + n] = U[t][q]
                c += n
            s.basis[q] = B
        # pairs of orbits
        s.pairs, codes, s.w, n0 = [], [], [], 0
        ty = list(s.size)
        for i1, t1 in enumerate(ty):
            for t2 in ty[i1:]:
                m1, m2 = s.size[t1], s.size[t2]
                pp = [(p, q) for p, (a, _) in enumerate(s.orb) for q, (b, _) in enumerate(s.orb) if a == t1 and b == t2 and (t1 != t2 or p <= q)]
                i, j, R = (x.ravel() for x in np.meshgrid(np.arange(m1), np.arange(m2), lat.a, indexing="ij"))
                best = np.min([(act[t1][ig][i] * m2 + act[t2][ig][j]) * V + g[R] for ig, g in enumerate(lat.ops)], 0)
                u, iv, w = np.unique(best, return_inverse=True, return_counts=True)
                W, P1, P2 = [], [], []
                for q in s.use:
                    u1, u2 = U[t1][q], U[t2][q]
                    n1, n2 = u1.shape[1], u2.shape[1]
                    if not n1 * n2:
                        continue
                    ph = lat.phase[lat.reps[s.sect[q]]]
                    A = (u1.conj()[:, None, None, :, None] * u2[None, :, None, None, :] * ph[None, None, :, None, None]).reshape(m1 * m2 * V, n1 * n2)
                    G = np.zeros((len(u), n1 * n2))
                    np.add.at(G, iv, A.real)
                    W.append(G.T)
                    b0, n = s.base[q]
                    a, b = (x.ravel() for x in np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij"))
                    P1.append(np.array([b0 + (off[q, p] + a) * n + off[q, r] + b for p, r in pp]).T)
                    P2.append(np.array([b0 + (off[q, r] + b) * n + off[q, p] + a for p, r in pp]).T)
                W, P1, P2 = np.concatenate(W), np.concatenate(P1), np.concatenate(P2)
                a1, a2 = np.array([s.orb[p][1] for p, _ in pp]), np.array([s.orb[q][1] for _, q in pp])
                mu, nu = (u // V // m2)[:, None] + a1, (u // V % m2)[:, None] + a2
                codes.append(((mu * M + nu) * V + (u % V)[:, None]).ravel())
                mult = np.array([1.0 if p == q else 2.0 for p, q in pp])
                s.w.append((w[:, None] * mult).ravel())
                s.pairs.append((W, P1, P2, mult, slice(n0, n0 + len(u) * len(pp)), (len(u), len(pp)), (m1, m2, iv.reshape(m1, m2, V), a1, a2), pp))
                n0 += len(u) * len(pp)
        s.codes, s.w = np.concatenate(codes), np.concatenate(s.w)

    def blocks(s, t):
        """values of the representatives -> all reduced blocks (flat)"""
        out = np.empty(s.len)
        for W, P1, P2, _, sl, sh, _, _ in s.pairs:
            out[P1] = out[P2] = W @ t[sl].reshape(sh)
        return out

    def adjoint(s, X):
        """sum over the momenta of <X, blocks(t)>, as coefficients of t"""
        out, X = np.empty(len(s.codes)), X * s.wt
        for W, P1, _, mult, sl, _, _, _ in s.pairs:
            out[sl] = (W.T @ (X[P1] * mult)).ravel()
        return out

    def rows(s, lat):
        """representative of every (mu <= nu, R), one line for every pair"""
        M, V = s.no, lat.V
        full = np.full((M, M, V), -1, np.int32)
        for _, _, _, _, sl, sh, (m1, m2, iv, a1, a2), _ in s.pairs:
            ix = np.arange(sl.start, sl.stop).reshape(sh)
            for p in range(sh[1]):
                full[a1[p]:a1[p] + m1, a2[p]:a2[p] + m2] = ix[iv, p]
        i, j = np.triu_indices(M)
        r, k = full[i, j], np.flatnonzero(full[i, j, 0] < 0)
        r[k] = full[j[k], i[k]][:, lat.sub[0]]
        assert (r >= 0).all()
        return r

    def expand(s, lat, X):
        F = np.zeros((lat.nn, s.no, s.no), complex)
        for q in s.use:
            at, n = s.base[q]
            F[s.sect[q]] += s.basis[q] @ X[at:at + n * n].reshape(n, n) @ s.basis[q].conj().T
        return F

    def split(s, X):
        return [X[at:at + k * n * n].reshape(k, n, n) for at, k, n, _ in s.stacks]


# ---------------------------------------------------------------- the relaxation
def moments(lat, keys, u, mode, k0, acc):
    """rows k0 + i: <O+_mu(0) O_nu(R)> (mode 0) or <O_nu(R) O+_mu(0)> (mode 1) for the representatives u.  The free spin of the operators is
    summed too, with the factor 1/2"""
    V, M = lat.V, len(keys)
    mu, nu, R = u // V // M, u // V % M, u % V
    kd = np.array([len(k) for k in keys])
    seq = lambda m, d: [(1, d + i) for i in range(m)] + [(0, d + i) for i in range(m)][::-1] + [(0, -1)]
    st = {m: np.array([[a for a, _ in k] + [b for _, b in k][::-1] + [0] if len(k) == m else [0] * (2 * m + 1) for k in keys]) for m in set(kd.tolist())}
    for m1 in st:
        for m2 in st:
            g = np.flatnonzero((kd[mu] == m1) & (kd[nu] == m2))
            if len(g):
                A, B = st[m1][mu[g]].T[::-1], lat.add[st[m2][nu[g]].T, R[g]]
                ka, kb = [(1 - d, z) for d, z in seq(m1, 0)[::-1]], seq(m2, 100)
                acc.product(k0 + g, 0.5, *((ka + kb, np.concatenate([A, B])) if mode == 0 else (kb + ka, np.concatenate([B, A]))))


def motion(lat, acc, u, n, U, known, k0):
    """rows k0 + i: the commutators [H, E_n(I;J)] for functions u_i; only those are kept whose hopping terms belong to known families"""
    I, J = lat.decode(u, n)
    seq, st = [(1, i) for i in range(n)] + [(0, i) for i in range(n)][::-1], np.concatenate([I, J[::-1]])
    moved = lambda k, b: np.concatenate([st[:k], lat.add[st[k], b][None], st[k + 1:]])
    for k in range(2 * n):
        for b in lat.nb:
            q = moved(k, b)
            A, B = q[:n], q[n:][::-1]
            st = st[:, np.isin(lat.family(A, B), known) | crowded(A, B)]
    row = k0 + np.arange(st.shape[1])
    for k in range(2 * n):
        for b in lat.nb:
            acc.product(row, -1.0 if k < n else 1.0, seq, moved(k, b))
    D = [(1, 50), (1, 51), (0, 51), (0, 50)]
    for k in range(2 * n):
        g = np.flatnonzero(~np.any([st[z] == st[k] for z in range(k)], 0)) if k else np.arange(len(row))
        if len(g):
            xx = np.broadcast_to(st[k][g], (4, len(g)))
            acc.product(row[g], U / 2, D + seq, np.concatenate([xx, st[:, g]]))
            acc.product(row[g], -U / 2, seq + D, np.concatenate([st[:, g], xx]))
    return k0 + len(row)


class Relaxation:
    """min c.z subject to the linear equalities E z = f and to the positivity of the moment matrices; z = the functions E_1 .. E_5 that occur
    in them.  Every eigenstate, averaged over the symmetries, gives a feasible z."""

    def __init__(s, L, U, N, items, orders=(1, 2, 3, 4)):
        lat = s.lat = Lattice(L)
        V, f = lat.V, lat.f
        s.Y = Y = Layout(lat, [(tuple(int(f(*x)) for x in A), tuple(int(f(*x)) for x in B)) for A, B in items])
        big, eqs, nr, x0 = Linear(lat), Linear(lat), len(Y.codes), 0 * lat.a
        for mode in (0, 1):
            moments(lat, Y.keys, Y.codes, mode, mode * nr, big)
        for i, j in enumerate(lat.reps):
            eqs.t += [(x0 + i, x0 + 1.0, lat.canon(np.array([x0, lat.a]), np.array([x0 + j, lat.a])), 2), (x0[:1] + i, x0[:1] - (N - 1.0), lat.canon(x0[None, :1], x0[None, :1] + j), 1)]
        k0 = lat.nn
        for n in orders:
            u = np.unique(np.concatenate([t[2] for t in big.t if t[3] == n]))
            k0 = motion(lat, eqs, u, n, U, np.unique(lat.family(*lat.decode(u, n))), k0)
        big, eqs = spin_reduce(lat, big.t, eqs.t)
        s.codes, s.nz = {}, 0
        for n in range(1, 6):
            u = np.unique(np.concatenate([np.zeros(0, np.int64)] + [t[2] for t in big if t[3] == n]))
            s.codes[n] = (u, s.nz)
            s.nz += len(u)
        r0, c0, r, v, c = collect(big, s.codes)
        del big
        const, s.B = np.bincount(r0, c0, 2 * nr), []
        for mode in (0, 1):
            k = (r >= mode * nr) & (r < (mode + 1) * nr)
            s.B.append((const[mode * nr:(mode + 1) * nr], r[k] - mode * nr, v[k], c[k]))
        var = lambda I, J: int(np.searchsorted(s.codes[len(I)][0], lat.canon(np.array([I]).T, np.array([J]).T)[0])) + s.codes[len(I)][1]
        _, c0, r, v, c = collect(eqs, s.codes)
        assert not c0.any()
        s.E = [([var((0,), (0,))], [1.0])] + independent_rows(r, v, c, k0)
        s.f = np.zeros(len(s.E))
        s.f[0] = N / V
        s.Ez = np.repeat(np.arange(len(s.E)), [len(q[0]) for q in s.E]), np.concatenate([q[0] for q in s.E]), np.concatenate([q[1] for q in s.E])
        s.c = np.zeros(s.nz)
        s.c[var((0,), (lat.nb[0],))], s.c[var((0, 0), (0, 0))] = -4.0, U / 2

    def values(s, mode, z, const=1.0):
        c0, r, v, co = s.B[mode]
        return const * c0 + np.bincount(r, co * z[v], len(c0))


# ---------------------------------------------------------------- approximate solution (nothing here has to be rigorous)
class Solver:
    """alternating direction method for the relaxation; the multipliers -rho U of the moment matrices give the dual certificate"""

    def __init__(s, R, sc):
        """sc: a scale for every orbit of operators, for both families of matrices"""
        s.R, Y = R, R.Y
        s.sc = sc
        fac = lambda q: np.concatenate([np.tile([q[i] * q[j] for i, j in p[7]], p[5][0]) for p in Y.pairs])
        s.B = [(c0 * f, r, v, co * f[r]) for (c0, r, v, co), f in zip(R.B, map(fac, sc))]
        s.ne = len(R.f)
        s.r, s.v, s.c = R.Ez
        s.scale = 1 / np.sqrt(np.bincount(s.r, s.c ** 2, s.ne))
        s.c, s.f = s.c * s.scale[s.r], R.f * s.scale
        s.local_inverse()
        S = np.zeros((s.ne, s.ne))
        for k in range(0, s.ne, 4):
            g = (s.r >= k) & (s.r < k + 4)
            D = np.zeros((R.nz, min(4, s.ne - k)))
            D[s.v[g], s.r[g] - k] = s.c[g]
            D = s.hz(D)[s.v]
            for q in range(D.shape[1]):
                S[k + q] = np.bincount(s.r, s.c * D[:, q], s.ne)
        s.Si = np.linalg.inv((S + S.T) / 2 + 1e-9 * np.eye(s.ne))
        s.LC = [Y.blocks(c0) for c0, _, _, _ in s.B]

    def loc(s, z, const=1.0):
        return [s.R.Y.blocks(const * c0 + np.bincount(r, co * z[v], len(c0))) for c0, r, v, co in s.B]

    def loc_adj(s, F):
        return sum(np.bincount(v, co * s.R.Y.adjoint(X)[r], s.R.nz) for (_, r, v, co), X in zip(s.B, F))

    def local_inverse(s):
        """the normal equations fall into groups of functions: inverse group by group"""
        R, V, nz = s.R, s.R.lat.V, s.R.nz
        lab = np.arange(nz)
        while True:
            new = lab.copy()
            for c0, r, v, _ in s.B:
                m = np.full(len(c0), nz)
                np.minimum.at(m, r, lab[v])
                np.minimum.at(new, v, m[r])
            new = new[new]
            if (new == lab).all():
                break
            lab = new
        order = np.argsort(lab, kind="stable")
        _, first, grp, cnt = np.unique(lab[order], return_index=True, return_inverse=True, return_counts=True)
        pos, size, off = np.empty(nz, int), np.empty(nz, int), np.empty(nz, int)
        pos[order], size[order] = np.arange(nz) - first[grp], cnt[grp]
        start = np.cumsum(cnt ** 2) - cnt ** 2
        off[order] = start[grp]
        H = np.zeros(int((cnt ** 2).sum()))
        for c0, r, v, co in s.B:
            ct = np.bincount(r, minlength=len(c0))
            co, st, big, ix, val, tot = co * np.sqrt(V * R.Y.w)[r], np.cumsum(ct) - ct, ct.max(), [], [], 0
            for p in range(big):
                for q in range(big):
                    g = np.flatnonzero(ct > max(p, q))
                    a, b = st[g] + p, st[g] + q
                    ix.append(off[v[a]] + pos[v[a]] * size[v[a]] + pos[v[b]]), val.append(co[a] * co[b])
                    tot += len(g)
                    if tot > 500000 or p == q == big - 1:
                        u, inv = np.unique(np.concatenate(ix), return_inverse=True)
                        H[u] += np.bincount(inv, np.concatenate(val))
                        ix, val, tot = [], [], 0
        typ, s.hgroups = np.median(H[off + pos * size + pos]), []
        for z in np.unique(cnt):
            k = np.flatnonzero(cnt == z)
            ix, h = order[first[k][:, None] + np.arange(z)], np.array([H[a:a + z * z] for a in start[k]]).reshape(-1, z, z)
            d = np.einsum('kii->ki', h)
            free = d <= 1e-9 * typ
            d = np.sqrt(np.where(free, 1e-4 * typ, d))
            h = h / d[:, :, None] / d[:, None, :]
            h[:, np.arange(z), np.arange(z)] += np.where(free, 1.0, 1e-7)
            s.hgroups.append((ix, np.linalg.inv(h) / d[:, :, None] / d[:, None, :]))

    def hz(s, b):
        out = np.empty_like(b)
        for ix, h in s.hgroups:
            out[ix] = h @ b[ix] if b.ndim == 2 else (h @ b[ix][:, :, None])[:, :, 0]
        return out

    def rows(s, z):
        """E z"""
        return np.bincount(s.r, s.c * z[s.v], s.ne)

    def step(s, mu):
        """H^-1 E^T mu"""
        return s.hz(np.bincount(s.v, s.c * mu[s.r], s.R.nz))

    def positive(s, h, low=0.0):
        """positive part of all blocks"""
        out = []
        for q in s.R.Y.split(h):
            w, e = np.linalg.eigh((q + np.swapaxes(q, 1, 2)) / 2)
            out.append(((e * np.maximum(w, low)[:, None, :]) @ np.swapaxes(e, 1, 2)).ravel())
        return np.concatenate(out)

    def advance(s, steps, every=0):
        """iterations with over-relaxation; every > 0: rho is adapted (used only for the computation of the stored state)"""
        R, wt = s.R, s.R.Y.wt
        for k in range(1, steps + 1):
            t = s.hz(s.loc_adj([z - y - c for z, y, c in zip(s.Z, s.U, s.LC)]) - R.c / s.rho)
            z = t - s.step(s.Si @ (s.rows(t) - s.f))
            du = pr = 0.0
            for i, F in enumerate(s.loc(z)):
                H = 1.85 * F - .85 * s.Z[i] + s.U[i]
                Zn = s.positive(H)
                du, pr = du + wt @ (Zn - s.Z[i]) ** 2, pr + wt @ (F - Zn) ** 2
                s.Z[i], s.U[i] = Zn, H - Zn
            s.pr, s.du, s.E = math.sqrt(pr), s.rho * math.sqrt(du), R.c @ z
            if every and k % every == 0:
                nz, ny = (math.sqrt(sum(wt @ q ** 2 for q in Q)) for Q in (s.Z, s.U))
                t = (math.sqrt(pr) / nz) / (math.sqrt(du) / ny + 1e-300)
                f = 1.35 if t > 2 else 1 / 1.35 if t < .5 else 1
                s.rho, s.U = s.rho * f, [y / f for y in s.U]

    def per_operator(s, q):
        """values for the orbits -> values for the operators"""
        return np.concatenate([np.full(s.R.Y.size[t], v) for (t, _), v in zip(s.R.Y.orb, q)])

    def certificate(s, stops):
        """moves the multipliers onto the dual equations and back into the cone; yields the points on the dual equations after `stops` rounds"""
        R, Y = s.R, s.R.Y
        F, sc = [-s.rho * y for y in s.U], [s.per_operator(q) for q in s.sc]
        for k in range(max(stops) + 1):
            t = s.hz(R.c - s.loc_adj(F))
            mu = -s.Si @ s.rows(t)
            F = [p + q for p, q in zip(F, s.loc(t + s.step(mu), 0.0))]
            if k in stops:
                full = [Y.expand(R.lat, q) * c[:, None] * c for q, c in zip(F, sc)]
                yield [(q + np.swapaxes(q.conj(), 1, 2)) / 2 for q in full], mu * s.scale, sc
            F = [s.positive(q, 1e-9) for q in F]


# ---------------------------------------------------------------- rigorous evaluation of the certificate
def gamma(n):
    """relative error of a sum of n products, with a margin"""
    return 2 * (n + 1000) * EPS


def negative_part(X):
    """delta with X >= -delta for a Hermitian float matrix: X - u diag(w) u* is small, and u diag(w) u* >= 0 for any u and any w >= 0"""
    w, u = np.linalg.eigh(X)
    w = np.maximum(w, 0)
    D = X - (u * w) @ u.conj().T
    E = (np.abs(u) * w) @ np.abs(u).T + np.abs(X)
    norm = lambda q: math.sqrt((np.abs(q) ** 2).sum())
    return (norm(D) + 4 * gamma(len(X)) * norm(E)) * (1 + 1e-9)


def certified_lower(R, F, mu, sc, log=None):
    """c.z = <F, B(z)> - <F, C> - mu.f + r.z for every feasible z, with r = c - L*(F) + E^T mu ; B(z) = C + L z are the moment matrices"""
    lat, Y, V, wt = R.lat, R.Y, R.lat.V, R.lat.wt
    bound = np.array([4.0 ** len(k) for k in Y.keys])
    i, j = np.triu_indices(Y.no)
    mult, rows, ph = np.where(i == j, 1.0, 2.0), Y.rows(lat), lat.phase[lat.reps]
    r, v, c = R.Ez
    rz = R.c + np.bincount(v, mu[r] * c, R.nz)
    ez = np.abs(R.c) + np.bincount(v, np.abs(mu)[r] * np.abs(c), R.nz)
    nt = np.bincount(v, minlength=R.nz)
    main, size, loss = -mu[0] * R.f[0], abs(mu[0] * R.f[0]), []
    for f, (c0, r, v, co), s in zip(F, R.B, sc):
        s = 2.0 ** np.rint(np.log2(s))
        # f >= -delta diag(s^2) with s constant on the orbits, and the sum over all K of B_K(mu, mu) is V <O+_mu O_mu> <= V |O_mu|^2
        loss.append(max(negative_part(q / (s[:, None] * s)) for q in f) * V * ((s * s) @ bound))
        t, a = np.zeros(len(c0)), np.zeros(len(c0))
        for g in np.array_split(np.arange(len(i)), 16):
            T = f[:, i[g], j[g]] * wt[:, None] * mult[g]
            t += np.bincount(rows[g].ravel(), (T.real.T @ ph.real + T.imag.T @ ph.imag).ravel(), len(c0))
            a += np.bincount(rows[g].ravel(), np.repeat((np.abs(T.real) + np.abs(T.imag)).sum(0), V), len(c0))
        main -= t @ c0
        size += a @ np.abs(c0)
        rz -= np.bincount(v, co * t[r], R.nz)
        ez += np.bincount(v, np.abs(co) * a[r], R.nz)
        nt += np.bincount(v, minlength=R.nz)
    bz = np.concatenate([np.full(len(R.codes[n][0]), 2.0 ** n) for n in range(1, 6)])
    res, err = bz @ np.abs(rz), gamma(2 * len(c0)) * size + bz @ (gamma(nt) * ez)
    if log:
        log("dual value %.8f, loss from positivity %.1e, residual %.1e, rounding %.1e" % (main, sum(loss), res, err))
    return main - (sum(loss) + res + err) * (1 + 1e-9) - 1e-12


# ---------------------------------------------------------------- the stored approximate solution
FILTER = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "lc": 0, "lp": 0, "pb": 0}]


def by_distance(R):
    """order of the representatives: |R|^2"""
    lat = R.lat
    d = np.minimum(lat.x, lat.L - lat.x) ** 2 + np.minimum(lat.y, lat.L - lat.y) ** 2
    return np.argsort(d[R.Y.codes % lat.V], kind="stable")


def restore(R, text, rho, step):
    """solver with the stored state: H = Z + U in real space, as integers times step / sqrt(weight).  Z and -U are the positive and the negative part"""
    Y, k = R.Y, len(R.Y.orb)
    raw = lzma.decompress(base64.b85decode(text.replace("\n", "")), format=lzma.FORMAT_RAW, filters=FILTER)
    s = Solver(R, list(np.frombuffer(raw[:8 * k], "<f4").astype(float).reshape(2, k)))
    q = np.frombuffer(raw[-2 * len(Y.codes):], np.int8).astype(float)
    q[q == -128] = np.frombuffer(raw[8 * k:-2 * len(Y.codes)], "<i4")
    s.rho, s.Z, s.U, order = rho, [], [], by_distance(R)
    for x in q.reshape(2, -1):
        v = np.empty(len(x))
        v[order] = x
        H = Y.blocks(v * step / np.sqrt(Y.w * R.lat.V))
        s.Z.append(s.positive(H))
        s.U.append(H - s.Z[-1])
    return s


SHAPES = (1, 1, 2), (1, 2, 1), (1, 1, 4), (1, 4, 1), (2, 2, 4), (2, 4, 2), (1, 5, 2), (2, 5, 1)


def operators(L):
    """the operators E(A;B) c_0 with E(A;B) = sum over spins of c+_{a1 s1} c+_{a2 s2} c_{b2 s2} c_{b1 s1}, as pairs (A, B) of tuples of sites"""
    al = [(x, y) for x in range(-L // 2 + 1, L // 2 + 1) for y in range(-L // 2 + 1, L // 2 + 1)]
    size = lambda p: sum(min(c % L, -c % L) ** 2 for c in p)
    minus = lambda p, q: (p[0] - q[0], p[1] - q[1])
    o = (0, 0)
    out = [((), ()), ((o,), (o,))]
    for d in al:
        if d != o:
            out += [((d,), (d,)), ((o,), (d,))]
            out += [((o, d), (o, d)), ((o, d), (d, d))] if size(d) <= 5 else []
            out += [((d,), (o,)), ((o, o), (d, d)), ((d, d), (d, d))] if size(d) <= 2 else []
    for a, b in itertools.permutations(al, 2):
        k = size(a), size(b), size(minus(a, b))
        if a != o != b and sum(k) <= 6:
            out.append(((a,), (b,)))
        if k in SHAPES:
            out.append(((a, b), (a, b)))
            for x, y in ((a, b), (b, a)):
                h, c = minus(o, x), minus(y, x)
                out += [((o, c), (h, c)), ((o, c), (c, h))]
    return out


# ---------------------------------------------------------------- data and main program
def determinants():
    """frames (64 x 28) of the spin-up and spin-down orbitals: the unit matrix on 28 marked rows, multiples of 1/512 on the others"""
    raw = np.frombuffer(lzma.decompress(base64.b85decode(DATA.replace("\n", "")), format=lzma.FORMAT_RAW, filters=[{"id": lzma.FILTER_LZMA2, "lc": 0, "pb": 0}]), np.uint8)
    M = len(raw) // (2 * (8 + 2 * 36 * 28))
    mask = np.unpackbits(raw[:16 * M]).reshape(2 * M, 64).astype(bool)
    k = 2 * M * 36 * 28
    u = raw[16 * M:16 * M + k].astype(int) * 256 + raw[16 * M + k:]
    z = np.where(u % 2, -(u + 1) // 2, u // 2).reshape(2 * M, 36, 28) / 512.0
    F = np.zeros((2 * M, 64, 28))
    for f, m, q in zip(F, mask, z):
        f[m], f[~m] = np.eye(28), q
    return F[::2], F[1::2]


def decimal(x, up):
    """outward rounding of a float to six decimals, as a string"""
    q = Fraction(x) * 10 ** 6
    k = math.ceil(q) if up else math.floor(q)
    return "%s%d.%06d" % ("-" if k < 0 else "", abs(k) // 10 ** 6, abs(k) % 10 ** 6)


def lower():
    """lower bound of E_0 / 64"""
    R = Relaxation(8, 8.0, 56, operators(8))
    log("lower bound: %d operators, %d functions E_n, %d linear equalities" % (R.Y.no, R.nz, len(R.f)))
    s = restore(R, STATE, RHO, QUANTUM)
    log("stored solution unpacked")
    # Preserve the unscaled multiplier when changing the penalty.
    for penalty, steps in SCHEDULE:
        s.U = [u * (s.rho / penalty) for u in s.U]
        s.rho = penalty
        s.advance(steps)
        log("rho %.2f after %d more steps: %.8f" % (penalty, steps, s.E))
    log("%d steps, energy of the approximate solution %.6f" % (ITERATIONS, s.E))
    return max(certified_lower(R, *q, log) for q in s.certificate(STOPS))


def main():
    lo = lower()
    log("E_0 / 64 >= %.8f" % lo)
    DA, DB = determinants()
    log("upper bound: %d determinants" % len(DA))
    hi = upper(DA, DB, 8, 8.0, log=log)[0] / 64
    log("E_0 / 64 <= %.8f" % hi)
    print(json.dumps({"interval": [decimal(lo, False), decimal(hi, True)]}))


SCHEDULE = [(1., 40), (3., 260), (1., 110), (.35, 100), (.12, 100)]
ITERATIONS = sum(k for _, k in SCHEDULE)
STOPS, RHO, QUANTUM = (55,), 1.0, 0.0136
DATA = """
;yFL(W&i+D6-^-HeUWC+6C+JDZuvXQcjCLWkg*z#Z%{<$;ZNekY*%7M>P(@mr`!gJ)3(#Oy$=3y0n1x-3?LH^jx^XOgup@iExxo!8)2?C1pdx7cTa2A?k@X7;GRB(mlv8}>7#8Uj94S@U>n9QxF<i%c)f|hjxyR?WU~@>#9_NoVS87@%|(+ICD`}3$K@T6J66TUneEgKq|0=9%D1mf9T#*V(Ijphn6iD9OL2Cejd{jsAp|#{j!j>CKrIEZ`_p7Y(E|kwk2qm(Vel$ukLt4h(Df}^CMUg~LVc5VZ?*r2!c4quN<nz&@uaoMO@EzS*8AnScxi4shFrz86~DL0;KA4oOGzX^ug09|8_S+jhwEalLZX|92qo%2|7iSQ{3YKpCZKCarIBUub#G^#Dpq*f8n{3&h@}OXDSs$;0xB*f-?h?=AZG2Xri3M|nkw^N6y!867E2;gew}6S_UI?FUym$-c|*lz-1oU-pA+%2&j)Q$T9(pTAm{dzy#0rZ
l(o}hOUT~{i!MKbA!Q9AICi0dE^h1h>Wpo{G*1`Ui4u-*U_LOeo9+EaqM{&SA)pZWo(<A7ChL!xf&}{`kL0M~9TwZu)G)pNThiH|Ff>oq6GTj*4T9E$dCg|1v?2*b?}OS;Zb!?j??Gko`JAc`oU!M9YlJBZ_8^xGMlV?5bh!;L-9GO?p#@<*$Wlf^^%xp*w<?`&=uTlW9JJFSV{Z+0{hQ-=ya}@jUrD|3cHS-zt`vbH>!GAKSVKn$!ff&Dp4}~v@ql>xVSM<RZN@K-u*MheQU_l=I5Z-yU`Yl%>j`*-lh=_xiyXkGAa@YoHGv>u$no`{PSoA3w*gJ&M_RcJLFPvN7FlTe#fj5{!sdZU8=7rGDoDrbt$dM&GZnkh^Mnpkd<6SF{luK0O#K!r%u3>dji5I&iC@RY0m_GsxOG?&ZNVZ^Ud0MHwrUKm=Qby_%WofpCc;<eF*o0*@=3Tg$G#);9JPv~cW03w(rGWE^1DpoGEK5cAVpZdvJb9=
UIT|~L**G|X5clVT?aamKx)UT_6HjX`s!6#Y^{4X*dlFb;^`eD<(qj}JltfkrnPK&IKH8-th%ZXAL|jS8?knS(!w)hihz~@yTnx}tOv+2DpmKkF=Zs<_$A?sD$E9@LqwcnF4SDM{$}4YY%X0%izuaK=RjEWF5#T-YebP+1LDg)L!0iqr}jUqSOGp=z}I-8D(!dt>drLTO*rK8bjn-~92=gZq4o5v22@i<E!&MVqq{K{t)cgn*$^O;E+DKb_(1B31MLu+CUKP+@YLH}4233v)WR5+5~AbRMGskxt|HJ$-kOJgL~rMWND#)K642^MrHebVt6R}gl_)%4UD7v)5AD<ZwX|z~{CgKDd&M7zT?OVmDf@nMX}(Y4ZsISbBf4ydCd}J*yTPsj!!my0*Zw17{6-98U2`{k_&02$1>}}O=OR^hmm=TRJ^@%AtnS-L4@}*2^{km<d#Gn(og~PVXq#ie=2+R}@pN1r7;1q2B{~<jI+M{S&Rq>8X=q`r
(m6!dvxl<B#TqzT4LOL<km43QE+zQp+r?d9_3O!91Dl2;alYqgWh`g6D>7IYIN|b`TW-c)vK*kWPLG*Uird>1Tl#)0A*H`x;hBj@U&;gYzrVoN<#Iv0aOzVf9cZ^^JIF4{<Ek+X;jx?+C1q8#^RAMSq0Ed+@191tRW*$u6Sjq{z6l@Sg0-QvT%mJQtN}^MC#R|&u>N<p3reF)T*FdIq{}i%P6@B!jC#qHX*K}s?|H}NTl>mGE-PN_NQ+lTb{#uwX?6fn&H=aXzvA)hN@mgAxAs$#VGu3zEuO`9<y@>0XLh?W3FSrn;BCDhzN7UNK6*;>@pY_Yx{8JO(mzR{jSmhAlTfJpJ`B}3)?(=Bx_h#CE>TkS<p!Vj_+PL-qKVR8!DHHbfrUfStJs7BMQM0~gkvY6-2jcjGe-3P9pRzPHa!sggh*FK(1pSK+=#kt^WR#<%DOwot3iJbNZRGDh2f7Kr%;XsY%G3ttLBU2FjkmGC8_LKKVHAOQgi?)
qS(RAU>fQwV-I}tbGa$+&t-|~P`FRi{uTRE8@Pm$jS&!jL?wXqD)~e5%-CMdFQRKo!>{Fid+<-)R3`4ZXc<kNQhC;(|B{+r#+60Jc^<5mbmxxGG6)YxS^Uwo7HPt1Q?g*%%4!#gY-{%(bL=dfSo_&=5nc?OyR?HG`->v6>up$bg=BIoGQq(y*G4U;Wo>Vz9X7h=<o}|{2cO07+SbTRsMzjoAba{1b8ugTW<S^2FT{^Hy)+av^9Bu)=g-D6LR-7`l4P*31*f{9WY_aKqP(miUo>wmjS0^X9=cIAd@*J!<RG;>yL6YzyfXC<k89N*DQgoL_^6>c*F`<JgbnzhSz`Ao_1l#@&Ykqg>6P*DDq^`vZB$x*H~C7CGX6U6wD(L=5=phsU%N%k9>q>GzL09ySU~stVOhBtT4oD2Bz`Wlb}Tgt3R{X)+yZ3-MWOn2WWPYmAI1TeG|(lZpN9bv5^gs|WNB(aBz#q9zKi0T%GI0o#d`dYMR};J6Eu2@
sB5Kfo!k?f{8y(My!;=o1}3gj3#2204?K1O32L7w<Vowi<m6UXsUIXlb$b)li@JrpCFgbd2m`I<Me$AUuwyC{<LJJG1e#}O`IwLTnVa(F-s*8-Pd$jxX=WaSYD&JVF|wp5Z;y&`u){FECp<Nk{&jS=m-u5}-xzvKw2H86rT@Tsc#jeo)(jc;e6pos_)1eROTJg!mc#A%;ZYu9F3i2cd8B0hrKu{%EuZgDDo8H&g-B>mJQbbL30uR7LazN$8-SNm69&q8AK)+K8sQ<=C1O?iox;FyjaPzzpxGp7@@*eMyUxIwl3WjMx?n8qNAkPyc)F;uahk6_QT~UX>+7iySY%dS2>FZtP`?E9aDU`)kUycg@2HyM?(7w-<Oh&h`^!h}{M#<<a96Qey=fGW+b(IkC*p`+6%lFVp}(0bHsu5ctPz;}^k%SLW0{!$TSS_$MD>S?FaU?q<md<B;}5~|ccMd&qAPK}CT>;?WkIb=&zd#h+V`VVf+zkGYpf9r
-pVnr9~_p|vX$7})u*>o$b;4m`i8&LRU~9MbMy)j9f#uP1t?eTJWdM$8Q?p8`gsSY;Y@1MUAX&)vov$Y3~sR>^W^KA-Z;6YKcUchHhL@p^Kqoy0W?VB0`U0g-Y06aJ$dVP+fTv`Hsy9_N(z}B%1OV_1U_3W0euWE2IJhGJUMq_lyEit9n+4qy<M>sag=61*wA7F8>pTD#cKD2^qcj#8KWw-ytrb=sfGTpiYQTy^V13xA@08=Lrv6toR@*qw8Ylzl4Yy%cB$7vMes~B?|H~;Dq%AsAxMqF?{of?KmY2!UzV;ZF(n$?Xk13Ypc=~Q_cY8)2}U4zAb;UHU5lBcEEQ-+Xt33G(kE2<U&zukFN%eXa<;yl3uD%fieN|_bP~Ix!rXddd0-{~XRtca67%`;WjG%0SXXFGkCuc>%_wNhwqXxHg(2DqC3p3<TV@%#mihA)k%&TNw=Rl0-H>PBMt4X6noR-zO93wf0@_8d$}(6lfTpHw4$SI$2FF<t
ct@&wQ<RSP$~Zg`HCIyWu1Oq%nb(w)-|4DbGY0C6`P?0!n^b>b@u#TF6;S0)w)L~Hc$t+();UOA2}Ek>9z{pgXwOE|78__o=C;a{oKLc;Y4-z~Ip*czk0HMYx>%-en0P|9m65_GX0!wm6psD3ngasHK~WiBpB<8mGFE}_OIRTfT4oL%2uNE#o84*b<tQ(~ubJbmwS~0RmatA&hy|#}Ez=W=Z{R76(B^Jv$5PoXg$}p!<-4pd{-W@CZ~}zj>?5wHhkjWLUuytYDPtHLu91Nx-bRR6I{gjXg`PelRcYELP&0FFkU_kZHHh96!a00{G(~jz=8b%j5M{s`UAdGPktI6N4U_dp$NEWg+p8#H6FD%xg6fDEFNmz+zp2{KEcoewgKrvv)D3g@qY-X82de|)Vd9o*9!Nwh*h5#72CLYbsR0ST3(N$Wi~6aZ<WeFp-mMrRZuA)V^@7|Ea{p!*4-c{c(7;TK1!8PqU8_;^lJP6c?dg$P-*d}`0NdCf
fniFI+Fz(L3*ueU&FDRiSBXW^`>Fa6iyQ4Jgv{osd^2NIizDpQ#Xjd;6gmTXuvr?;KS+zxh#_p}S5(~++~Z9h%rU1LgK;LWVKdQ5Qtbxd1k!Q6PyvXMrbKG09xzW*wFOw-V5Sk;S>)*uLi_29ugj0J3g=kxoB<A_49}Wt*2RDDThNSDTwc-Dg~qphW}k3Lf|DIMn%~DO<5hIsnZ=IFZJY6|`%Cx8y4gKRL$xbN?)s#8&%9CxU!(7_XT{UX@S-+kd%MKVc9lC9htiaPKOUzHCzUAg8erCj=K*;aVl0v`V<h%s2h&#>oPxGAULQ4QCwS^5yBS*#1sAwI<}UyYdLAoo8FD~;qsS{1hkLA6Lo04V?9Dt3T@j}Ew=m|oqXbO#4f!vPLNd?Y)3IrCuvD}U7$)z1wXoITcVSJ0r8k~%`CZZ)4HM_Hj#OGng2+huHsry>w!PD{7|oOSmb}K99e4Q-T1lF)i{Fx}#GhjDdmY~BJA*<JD^f=5rK0)b
oIhS*E&XE%f@8)R=8o70Kabe{8LC^FJ%7E6uLLVWjV|)2tcCGZPUm4|6#~2vM0;cTSE0f$kigN8HEAYWq3I;{QvDClX|T;V=K|Xv0*W3D4xw0ts?r<|<AHe|VqMS2amn=Zz{_q=VA^?3_jl3H`N@Zzo00&L&ey7DstnY&<k>$$RRbliO|N9GQrOf$Z?Vkl?97b1GdZ;d7@&SIBlnGGm=kcVGDnFN3pSZ_K3+{?FZmeMY+{Kv=jo(BK$GLl#ms-#yhp!Sr-%(rtnXMKL!E@sYg|9X?r~TZH>jAfUI{QGd2%1-DUV5-FO$=k_AFNuSG7Pl5g;J^{PZl1P^*j{p(fUpQOEX^&47Yg&DEd-NEV_Gs?d@uMTUHmv=P~mOk}Y_)?c%s<(txl?d>XKtLIP>8SnSczDB3$k|TL{MJhV?kB>5<P_}s1UW}#v$6|&~bw{CfS&xD3FX5$2Gr{W8gK~74vkD?sv7}LB;?eGgxE_mG9bE;y)$r^-{eeUn
m8P#qF~!RP2zR;{bRtcN6>NQX47>#oK-7OGWy*PM@N1N3XJW~AA!KmUYS^re$6KQ$e9;<MP*dz>d^##bv)I)gXp|{G{n8vzJmEX%gXyzHzJP(7t&iiKA1Y6WEhw_8rbMrPn3s1=KMTuYbc71a(_`n9)7XI3DXx<AbE3j~YPZ{l^Ei0NpAP-!tgyvH)6QXQVm=v>)Q%?(E^V<f$fEiB>y@z4zXGb?_aCR|#H+)jd0M_tDR9fzlk1)Xji;3MpS`BS2`UGiJ1LqSVNl*ABQ{=?t5s{d;E*O!rAtJ^pT7FP9sYug@WHH;<aqQYfHvAYUG(+>e4)oATf9H<zvuy6#M({6DJy8K7L1cdL|>Aw<UV7%i_kwZGn1$F-gyJk0R_C^NMZts*6W3mHiPzh3%&jOIOw~cSQ^b13hn$eS`($a5H~{X+sRUibPa1T`@wm2=q55)i{>J3MoGQo^2-ad1cy-`*g3dtnryj3_~wR>pyU#UH`m?TFetc66;VET
iN#q|<ma@2Ga!FF`bvr@D$n3mZWEHYn~=DbXJgF=c<RGph=$8+L=;8X@c-L5SeO<c03DR;ZoASl)ukQtZ7CgH<$LxRmcI1ImG|b*5&VW7edZfkKA-TVS4i02h#?bJ$uk#Z09`^fLPq!JFhA&rok=Khml-jYmhNL!&j**i<5!({_SYLf><<mn3w(w@Z7}zvW;8@yIl}I~K^!jL^*Ru&&SB{ppN2NcDDaqZD!X!@Ax{3^xW+kw9)DG#n9Mh5Ta<!3zjKgtJW<AHm(R*-UTFT9?F)3}Ard6JXs^2wpSyL%g*^sQb$gaqvL{FmM0HiBNTvt3&3!X-Rr_xD$Y~F}?S^QH-=^oby1syf*B5$JD0@$E&3WtyPs#JiZ8g=)&sVGWIgBbTFR&<$m?3s5t>{&JCUtTaku_q~gjjcQdAc+{2fMgVyNOkrXjF#iy%p&WqB|&QYKrp8A|^Igde~t;EO9lfJMHojq5It*0^h^b9gq9^CI~pRrUx9wLItb@
{}=ZsWXgS`vZ}N_uoc8nk~(@XSfg@(Oq^+)+Sv%+$1Jql?Ku!Hqe1*F%GFAOoPRy-1mGqTZQei9agR5YH>|?QijcTp=Xa;(<SK8#g7?RBnM~7(FVh;!I=Oj9ziXa~E;Q<)W0UnTK12{o@IsQxU+M)8r%DX=vcw0u>U+xv__mjFGDBt!WS+q!r6xdL%(!W}&`YmhoIuiwJ;L<{*-3s||HE7BnK}tNO&XB7-sKjaZSx#}75E((Uec$lXTJB4bAG_YpryfIRgVK1vtk_%8+}QkH{%!!P<*e#S~3D&F4#eoZo1tPaX#B?2E#W{vibei`IDc|ZuOPieJ!OaR%rY$^vD@L2TBXZrP-S<E=D6DB3=WnV`JH4;it<}DAWQhB124{qQ0BIQz~$Go=p|=MET}JBjq5;yF=fGKy#Zx|Nl?)qLah#Qj8j8980_j&B5%tRC*Ct1zO&I?3cGi%b5o8VGj4?kTPq?hjo09Tvoc@H|)q9p%LGBSM45Kb>2xE
oLkx>!L#ycSmiGYN(`1#xx^qmBit2z3z>B3TiZ2FJQ7w{S%?2Dql~49a~K^4@)foC&lL%(;S~dC!j}haSiRbGvMYdnqV?`&K5;$mQC0p~qv;oiX1_WBU>Nb3t6h30PK*Riq|I|f|8sn`L-PvlM4q`32ZOUz_a|Al35BEnkX4&4$rLPR$6&QgI-mb`L}u<{K7YGO+asL7q~Gj)j&-LwhNar=WVHiZ>C0%37#^AV2Kckw^Ht#&`r=wC>zOnA4>u>E)iyp88IeZ7`kshcTxLFl(+h$1A63`(%Dd^+#QScc-vuCsE^FSJFNpy#i=t?mXx7Y2>FV09g?WdF0_iw_XIACSS3rAFl`~v?%>x^RXJfiJXYR<J^Utvz*Yg{!7K}J%yXsds64OQ}VCj3L*MUL$B#uL68sJ4{E7?~6iHxueLv}>w7adHRQiV<?e?5BaIE_KQ=v7@tslBQc2=scXh9~Vv(ta+qJLv>6M=wqh{)obHQpxbfw=YKh%51=c
cCNb$0cyIYU=u<V1a%jGHTa!>McEYr9xwJ*#4i`exj6HF+yto5#yb{Ys8+{M-KnFP3gGsVZf6f3TrdR3gM|H0`)%7u9N2QMghX?J6f_c*NM<DzJ?f(^pc}lW)>Hu&`1oYtz3ONsDVP;&(7T*Yl&o1+?(Ekm5d4PU3bJ@?_n#{6r*nE;o`5qr%HlbdrG(S$%#t{$Ek<6uyWT-k0{fB-RX55XtrG7zv}|>cosVjwuwOH$93PC`MzSs@x4rJMh?<69^YJmz_K;DbR;Ijom`Y^w(3R{uHs_!^!!l}p?)<@x0uETv6*M0}S8?DK->t&NVgt5%?$|lA6U_9}YyqcUpn$&uWW6Io&)lE3No66<TI=;w|E|G`LifH=pe@lkY~claEVqbsYG=<~<yHgaNYTPOP%TW&icPwZ;PxK1JJ?kgFRTZ&IahKI3LXMg&<V)vfshsh@{luJJH%Q5b89^AG>`#$Y*bV>Lt`pzu4YOlL;SCQO@S{{c-Ym7Z{S~V
3f2$NLiZzGxtlqCc>h)(O5FNvoiakz1cAvC2SwOW?Tk)<Wx(oI_tEh<HoCcG7~YBm!`?cGS)Ej}ayb|-<-BUBs#J|LWESC03x>)Pkt#8oZE2_XU=bmE*?C|oEGoDOU)?4?1@zSsLKy9-<pgeWO=NuWX=?NF`Zm8X7S>q%=rn3fSx~~$ugk;-N3^J|4#@ln*k;;pozdKsqiV0ECpK$sHVp4snD^MNiKhNqaeb8@BRdgYA3@#L+wnzOr>qC!Q76QeUsss5QgOr-3OanYLVO3kdrK%-DR*~&kPxz(ViDx*H~~>lT*fRo)+;;h4%JH3Wx-*u+dp-O{D!aVn0ylJz>Z%aEzGMx<4D*%kjILFfs$(*;R;=LfKr8dC<E^xD;(XDfvM8yk}G}66Y~*|v=tv~9c4K&L&NQxnI(6BR`Mp@07;F>+>vzDLjIMGghVB-zOmJhf(q|(zfKN8@Nc=icsrHqr9WLp_gS$jNvaL*rNS_u(`!`ZIv_%2&J>?`
BZDz9?lL`be`YgJSbSo?ogBxQX&7-brJ2?=3Y+rAvsM6~T7k##R~*NVzMr?FKk}{xIR_d<ImK;yfk#3B!Cw|28hrbh#4-U}z-JB64iQKsl;6<Sb?2jaX0kXw{CshXYJ{sAd4kOESTfg~?)vjFr7ZL?)L;cmQN<sPc7)hZJps&HtDt;Xfg;=FfvP^J=O`FPV#G9D&4~QnmJkT753(_cY7?ZyJeZv2KF)LmOts1e`9ZG4emepizB>$dre<}-FK=N;)|v~z;#qm-@r7Z0Vrh5>dYGbYXOyGgH}GGuzSlA@T~?5R%R_GHaouui6N>v|BDkc>&z=1i_zNhp!|*rn{W*a~O9A<x?vm4FYLL+F)1PV&KJ$BF459qR-zL>=oXq&R3UDXnRZGg;eZc<X@+nR9Y7oZ4%^Vk`74tdg98uhm#cBuuq$<lcy;awsC|lV^!afwVEni*S;<)0wk8nzjL6pO>;QBCPOtcZ%Xff~TjeX|(^O>93tvhoi%rCWO
fK2eD5G<2~+z5jxQhvUvGVyd!?%bXt>y!A;!7JN0G}(rIt!nFvz7rTfOmmvv9rZ$fCvy<lOD|h!`PBYeN_>>xG1jONm<rjeo|JAtm+{QX8227TzM~&e>#PV#gzA*Lr?#3}etuic_W0B2iQ-&0b?U!snW*Q*%rWg6`szCrX$QMMW2rIfa?}0p`L8l<x+3pdxVJS_nM|C8N^x&k1=X|p<dF`*{1m&#{V6jcdPCH4^ZsSD6OpG`+}zs~;$WrRe$uBNW=5?)NeZe!K%j~&)BDpcYYAbZXg>jwoZdgepW=k&dMi<^_Iy8jmqvbr5aA)w8!h50{D?h6?3@ft>!^)9AN%@hL=ar@f;t*G=M-J=)`O&WU=-|%o$}l<5@}~zZ>EqO^U7MrC^`)ayA_Y5*B2M*D`Y<oGZSah4JEFdPeelZbowU}!fJ$Ah=tbHuDqcRGCOkk-(TxBY;Ai5wl;_RAk7DU(5L<=!`ZM&E}gD#97BQqL<4q0*1hIa!vCTb
!gKfFI}{&pQcuY-Hoo#^)$p<WE`+-7nM!L;-l>J!F3OuR$zko|jK&sv*Vob>i_E@gEo|@Rb{G6oUo{jINmN`F)X|rFonBt}bb}S&oBYVOQbw3R63U3nMgym4eCNoTv}NE_8;+oHM!HQwH~{oJiFjzpjKX`wX0-FmQ6^v;9tpaY{bkNAAE`Q^&}_Q!E)@$tZq&vEUA_~dRD`EiJX>6$@BUtK{*NDHKmSInk6*lT{QQ<KI8p(XRgPkWER#`nh}D~=^2%A1(DjA2y-dS!wrc-dI3@G02kG>$Cy$Cy-VH!BtVI&0HH*uiaNQ6eid<TLtRH4JRI3H;k}U-?S?kK<9Zm?4F$pJB{zZ>b2LSq=u@Y2=TH^l8?0~H0xZ~B2hrsK~Qc({StIUwS>Ojk;&^7osN(jVj5k*xB#w~7n$%KB3zd;pVIJ}-EuRXkl1q_jnBvyjzR+Ay##60?#26hhziqsRg>Dxz3V!Ff$4NT2T7E>ZBvCbjaqEu*#)Uf+)
QrrY)7xZO)d<E3-PZd9k;-)@YP&`w3M6cRfgg5ubjqQ}a09hq+4<=ODE1ek+W2W>5d|;`yPRs-Kx8jOI^5Z{TD1Ol~NVD5Hao@;xfKzLutp@?T$vVKS>Qy+kH@%PGUeTE@%JYQFpmMesL%>l5;s6lsp%Yur?NRP8DIYVR9@Snu;9Q1S_d?DUVU<ZsiC7%1k|B#>J+!a{XV?bRD>!CL(ZLgLK##09n_ar4cTM+gIH-%j=brZ0y8q+tYa%OuPK^P&3!U(qKj3oPS!R8l*7&4PBJHp@1tG(h%ezCDYJxgu;su3?d|#$qD$Z1@SGp&EEUUY1AG?PQh#pp}9D)$Q6a%G|AY#6@9Lh6eS!TV1X&l!cTNo|0ey!&ypFkG5&u=ieDw%a#$C2y@ocny$SaeZ{XtQA6{;plx6eqHKljjV|RlSh+YE$&YoLVcX$xY|NNu@lzkpX<|g=k*pAF?H}I%YKhsokz1unCWEPH#Pw$OZ#E8a~_8mYzbg0C(Hd
n8AyA<{eKC@PF8WJ7h<ffa{d1AhSVUs<(LT0<&{<^Sc!Li5r}X{^RL7vb*}-3+b`-x3>n99<u8;6lC=J;DUn3`-ZlQ`3=J;p}HFtORJy20Vj_fS(388oM-w7O&OsU_ccc-^tYLKZ;}nNJh#nEM$EKby645GPtTlVRyh75H~17&sLW%+(sqP-mN&vCkEDFvV%%Zig)9r=E);`9@{#_gz3MIdh5DMNX_vBbrLW_2UAN0|k;*pf-}I2vcZHBY)t=>7cSve2<D0YsXASk>1O=3a7R!(=i8TG8lu^98m<_hlIW#AWk}MI%&YBbm9AqZwT<h2X_MFWa=1+zaBN{`Mx+`ZD`6yal(G@?hoq7o0n<WT2?x_zs<3`92*CCmQ%QCfi+F<7$HwxubMktCZ4jxKQ8tKlgT+W#HfD1k<q8T6fA0;f4E%T`+mIh5YACf76aX|INZfDY5@IACe5VV*q0(5QvwNZbEK3>e?7pQ(L?{z2q{30h>hBW;_Y)B=f
tW+3u?50)PZ#0D0TC)dN9Kw__l=U18L-H}QTcaTOZ^?bYV+k7-a*Hj#Xmh!(?QPN)8(^B%_2VO`6}Oc%Kp-Zm;RKeh+7cn^P86~db^Qq`EpvM&O49{0YM8-fK;Sw7BxWLb2p(JD85AUsQ9kiO!N~!I(TGB22Fxs>0TZa4?UKxd89x-gVd3Zo^lN8t%7v7q2vOw-r5>3Zk;{8-nOR%5M)PdzrBY1I)-pNNDsdWA)5CBgut0YwT;rpLo$c;?a|mF$6~@3a;Nb*}YW$x&<+a&^IGO{hoQ+`WwI1`lyLdsCv>wwx6q)y248&Fvvq}DKrS^yOSo0@AtHccM33IVz5+e)kTrB|P`?nHUXXIXNEChf;c{08H4V1sgce(_ZX|0QUkTy>j>rzC!IK)b#jtgZ}<Jz8v*+N&RJAg(}x+aYJXPf{cI4E;jH-g|p{QEIX^1(ah`iLeL?iX}=%su8j(3_D-G5zWsSdFVh5Jm9K7G4vFi(E?pozXn7^3lAv
J&dk?Hc!K$#F=X!ChW*{m1OW1bk)xm;24T6`l|ilZmcV9Vti_i*r&AW%x9@(U?=Y2*uxY~VasGE)$t79J?efRj6|*anrh**+Z<v&d@(xStZBW*e}0{xy~0fqvaGOuu(A)M*OsgRv|sfHbm?WSL~>f*=d-+9-$?HF#Lg)!WV}Qz?fgT{Nn6I6KHQnmyxyW+arkF-pzykzY$p|vn(i|>0*8{u4;TGs#;%9j9M#CdMR;`$twvu0p?mU`oyl)0s5UAm&4>EMx>$uAD3j{KD1H6a3ymE+1d)p$8SGjK#qUqe8AC^4`1^XhqNv4oIx64RO-GC%Lo%gm8aXM34kChrjA{Ntr0SZY#V#%q@tQ&g2lhS|38C9w3h0`HiPf&XzTk6VymuW2pyREb(Dys3I|X0^53+;eH%#~zf*WrR-3;gXo@KVkBDJ#-`R^^bi)Tz+tHxNd4sP~PF?5S`zWS8jav#D|D^sNHVQVw`D`1uOXZrmiY(24*gS#=%J!@$t
URPwS?cYm-D7T7xjGRHV$D2<bYoGh(L83=TAdK*sejYHdjGU3$*6$|Ob4B%shrf?wG#EaATe)Y-o35Ua&RWExG0K6-2lLTw#WnVzc49;>^(A<TEi|Yli5K5>8aMruZqUXy=)EZxMIoRI3Pm{y=sF~C4#_eXfJ%4E1md{Hzv_#no^cJ<NP(}^t`n1?xF@|J#e{rAUGI-5{w_<6a))oO6DeajPLEjUPx|zqOP&%y%s1Tw`&IgXpUL&OGT5Nm|87n&*8z@(HMgg+<^&QPN;QI=@hD}?wLso7x)x7pchzf8O2}6^(mm6Xe^)j+&*T95^By;kqPUS)hor=pWUh6FNP{8SA9k2u9b8XjgdN5^vG3yGkPL`;Ef`hsD(~^7?eSWm6buiAo&kt8H&JkRnT?vbp$Axf*X{2P!3^|Co)4aQ(!ScnuXZt1CbH(a6`8!eAH+*z&o&k$ZCGfbm69VruFevjRL>uP<H7QP^Z41lhbk}O_@xUbTEN&~8Rz-(
x>gS|>NrxzVukLgqV=}8s#C!%k<Lv+yp4_wPpZ#%H)_|%=kxeN<%`1j$h6?6f#|vXlbq$CS>m%=wJ^5Y#&p<t>%NEZiTBVdiwIUrl+@|r+DCIzPMgJNpAwSseB#`xeYYQDQvRUu)Le>m><A{z$0LRT2O=glPvzYPI4Z1B$MWQS%p7-jw??lVj^uz^Tf5iiL=K7>;AWt@VLZlXH|^N~E%H&Q#=E2UD#%xkd@v@mF)kx?6rgwau1M3ftA5b5@CHrZ{!Pd73aeF5$m9Xv<*cF_sBgy0670davONd%T3}<~9Fjc$6feoZvg^aOKt|4@B++tl+VrE}39of-!}P{bgB%&Z+pc2Rcpj}8P(q;>9`ozIHxIa!NL_lt1abG1K--(uVOZm^e(L`TL;*DxqF#cV-?d7bGh~7zvw)b^e_IeMU_TGHmkX#AkTx2M($6Z8sAu&W=u897$*OkTaSViTC`HOg&ND@FLxN^XQ;jPCF2rZ<M=C!c0d7z00qUjq
{qyh?daFOgbiVBw`-)+ewx80Uy=p~qqUrcR+q!MB1gaK*zAV^PgP{e+W<zh(h`D(M#IxA+1<c2cY_r{x^M3nzib@|rmI_n<VmXbbzPFh>gr-7IFr8ln<W|wvRQty$oYvbIzmj$g{0TW+%Mjl!6^&i~3u$3Sg<xK+96s&R=hX<XJZB#wmqi1ZKf*f@nS=Ggsu2*aLlZVqSR;N`4U8m1-hwg=ARNL~QIeAh^J1QuZdbGM>?m@3C<hbz&j~q*)re)xyYriqJ8jTu;@5Szv->5e2DajE%R|mlau**x+cc+f8h}Au@z@OCuFuG`t7oq!bos8<D=-I}r#(j2{4L|-kq62S@(JHs`yKfpOh8kE!|bz{6CHi#Z3PiH-VH(Z!!vvGauf`p<RfWRZ!F+_(1ka6MImw0D9K5a4^$sWyZxg;a>w(+m&fw*;;ijQPgcvh&-*R0N)ouB<2$z_3O5R;u3}prdjW>->rkG4%l{)Q32m<v+X0rK2Ab*i?UO>F
or7hJAkAbY>>e=UgoIqq<JbnF2_p|GF^-E?{*pXlgafot<ZTrUx629pIAWw<G309{Ks|6#no9UODzfrEMJLdVgWJFVf_e-3X57Kviz}?3oD(4rztbgE<MJdX#Yu2B>??xtkmE++9vWykz2eT^(Y8-;2Xs3eS}Pu?j?b3iqObZ029?KO$&24%(QHO^!>IV(KmzW5-70bbjQ)zIrhmH`bRD>{Iw-hau%GD(DLsruB#9MWjqLe+%r5<98-G&WMgaOTzT-}m%}Aq0`&a&`KL*sx*_+2Cxce@DoK!4e?|sx&X74i2`3fWkHqqhjDL3dt2>$0T4VjXwRKT^NuKBbMZS5AH9Hq{Nxqb8}hqNeNJ?Hij1e)}9aLfI2;~%<mTgv{aqbcCt`@7!5V}7O=!if2DsAY-notr1)LOF;E6<>j5!_?0)$WM%HkO?1xEMy%kprN}aa*k0UDTHv^Ykd~il&9Xg)J@>{H@q}QoQzC5#NNUuoS7J?ap}-x5&L;5
%KwM8_{|P3#OH{TS+*2=;@t)L1S!zIW)+ekbc}2h+e7>`g6`lP`Uz<s&63{Q3MRzN&(}%c_LmB)bQW8L$bXOVw1dx(I|m6Wp6Bw13G=7;tdRe{Y;eEq;i2{;C4YyLuPSLQ86O9^8jPF4yypJnUMj>srF5y)+W`<tPdq|z0xbP5fi&El&NWbnUpIg&qykC}3wXugN`d5`n;S24?1Gf3rsdc3N#gR5wk#ud>2N5CMJ%IY@9>9shq;nh$XsGDI3qDKsyN~&zNOfCuU+F1Osw$=|AX7Z!)HbPDeF#D#{ho)jY#8}!vYAIXS<?UEx!k#cQ-p8YK3AJU8U}3VDt^CM05_p5oM7U*l^|VP2(9hw&Y|%k7-4d4E+623Cxlj!w-<K2E(mGadTg086cA(QeSlXnf<kT7EzM_igY1m$!b~0djJ3at!?+I(&|SZBQ<UIrakhP6*aCDuT2lggktgdp+?W0;&mkNOQCnhU~Xd-Cjz=UeE+856_mB_T-)j@
u1Gt|+=4MFdIF>ZG)$Tfkmo*lS>pN*F&at;5?=WgeT3ActpF5Fa^HlWwdSjtTzF2l5<sp%VLU4qMUzK!`gP8bgySP3nwd%$n~O}If;Nt^FPOnI;Et(Er#~QXoKG}Quj>^b)4G?58V%)i_pzVRJc~!XO5)-;nWfg<?MgItAX-e7==B*Dv*TE=P4?h&)<CnP85ILybc?!&ocy|!sp>g%eql>T$ZEamnlL%E=Y-og^c6lqTnh6bs>PY{sJrbR0jX5B77_Nn<{D#nh79r!c9ah-4TU2Tp27(leKKg+9bYOBz9WWQe#I)8yfw9YfZ8HWpQu__X?)V|eEIwwo5KMPSpJ6Sy3&6XHp@niHC}>q3tnWx)64o&J)^1UVH+<Pk@fiAr=EHGQ#wGtJTz3xRaold=HH<^cd=L9M|@rt?W{Mn9MBDAS$_Cvx)(=AK>r7{Bu*{0(tm$i=!IH;^LR|IfodeR66aD71R?lcKl8E2iE!|8C>06bmm+#JbZUaE
^X(1is#R6P{*~$yuA>uZ&pXagCRz(mXX93MYsi`cBYSHkiv;Vc!}-yT{!cVE653dnT4WG*il_OgOAO^QE)1Ta($#aCoRC67`9I?^??@^sC|BUV8XN&Gy#0^@l=1|3S@6hq9gF>k&Q4;o+2-(r)Pm3mq?1ak{M^tGcb>u+7v4F9GcA*O3ozb+Cx1$L5>?2Q*I!$gWS;o*GU#4uJV|WIcbe#VJQCs7(r-4d=o|JlH_d*T?}H#q*3obOoE)Kw2=R#P`x)6ZM6Rnkl<4vS?{4^oldWEqcoOgqhC(z6rj2eNl$$Y?6@mA)39*OHzlH9ECk;0dL?1~v8qQ=A%wC)?NPEJjTlguCW1~ve<XjQ1<IcfCaOZ?#==ajhM=^KB($W`gzYOquPn|{$*meV`ZsUwR3%yi-owbE89I4KeQFU-5@>gN)i+ICWeSxF~!Sh2Is2!(Wj7sf`?;qA#LVlrE)noI$FIB#H5(Zdt`W>-W1r)P9kjpIDr)O1|0bk&(
A(LP&Bu)AeQ6JBj=bPwq3w-IoZ>T+oIg4eqIaL#;0^o;m?#+k;gG<?AKo4iY#n>8w(y;CprCV5t`aB9rU$7T;rYcS3<Sw}LXT|<2GcV-nKb%sllZ{1sv4jQQtX($-ew|ZKpbU1vc9DijmYMZ}fYRta(xMUm=T<cWq503b2?17Wg5&kteI8rUa?D0n)8RPMz2I{N`@+@aTdKgti*4n-T}mgd{A^tLif^i~&WowjPL}ej^g@24Y2xi-GVtlCc*&=xSX`_PCNSQRPZuGUfpml;zkGREj^7UntGn>ZCG1$ar`g<Ellls&e$>G5=9f>v+-IE^7z&vT(k=ZuQ}#)}wp=IxK3rqotAdfp3_$J!r5Lypj#2%&+(I&Dz}^!G3!QT~N8iAR@XNsT2B~$E-~ce8{Z%Of_o0WBLR3tvHRsWuFpd9`vi$z<))ZTf|7+$_F!t^c|5?apxLms1E&k>1ZaOT*Z;R?+tZ56?Euv&~Am?%F$x>{nCP-tD0w4Fi
6LmStv4`rEg8J7JE`=NMI0Z&i`gj0baiFbYIC))*93|Ut0PV)ja*TPaM-HmE)_6YO5qzQvCYn@Lf27l}MHW+YOvb41F8O*B0@dXsy`VYVl}lFSUEw%JN4=`#+zpIgt{_=H-OUiAPrCM7_fhT%_ic0)D4f!M;$%bfgpwW#3?CC1cD<=M$(K{)uX?wnBhRMj?#^KP=Ee{%5kO1}^D~7zza)KvIaj6nI3WqMYF0hyy)}KyM)(eU(j?ZB3WH><XbIW6wjs7n@+rWkBwBD&nD%tVG6(c3`e1CL&t#GRkAJ^jac(+<d7+zi9E4+(F3{Znt<%z#fb|FVD_`yLw*Db&yCTS<$~G|v_5<*2)!#eqU~GSuN(BXkBHEY7df6<LoY+#2^nCO~A>g{PKBc|20!`m4>qe>6A*WkTfR61h=BVrfzB(pcJg0|(0X6mKaQ~5oqggf#OQ0xMTZuv2)B?9DbHB*x$=rm#*c&rB4A+`UN)0pe@j&1ZQxtDAc}++1
S0`@2@kFOm25dl`?Mw^<4DzZX@sh<c8j}#`)S}vi|6xI*BFL#&{{-5e2--@@i(!3@c0O9M^<H<TWfHY{gSkvBzX#{w5IgS~HmQ}zn4aSGA#XWa$ZOxoDd+FYkR#EGKyLNlOZ+BD3y^T++;JtAe1cFBRE+c8GNfSt%|>!Qn*AEuYxLHP;JQsVvaGr>A<HZJ{=-H-I#R;a*jtuKHSn~Wp);zJ-p}%BvHDy>oK3P3ZSimiNI+@!T#DXHN)j}UTH=f?b1c`#RA?9MMKaVH_xW%+C>kiel(_)EXEBbZn#8|3vE{i&rqq0T$56JhW&=nPk~b0{`pW<}bFnAzX|4==GjDO>FKi1X-Zi}7{96&c?`ulg9B$2TX1C!h9mK{V60PfMi#i#}0nLvNd-^*Z&&Bchon*;S2@aQ$$+O==T>@Wi+SXJ`w&jDn3=~K;y#p_xp+);jrtmt93a9^;xqP&YG+l&MA7>aS*kN(nMN<U0pYuX%$(gC~P)d+Lej_(O
v-mw07-{!wO0?hJ8&xr?ZfiQUy13hKu|RCW4zU$%EL3SG=~<we<n5FdAFTsBA4y+=nMZ26@gGDX9cK)n7)7J6(Y)U5pA}tjHhXKi*RiJ~M&sfbW-bUJqmmBkiM5Qh?%MEyd{45W^9lpwPqckQVNQ9WD1=n!TY~K#MXvS`1)I$i2(PV0Jp#XTax@8Fa0Ru(^F3JZnuj?oUZ-EQ%z=Z@1&Jp&66OKxRye(KG;axk6h4#H-?<~_n|J*?`hLuJ&pN|m<(Hs<mOtLzz_7>rC>%qeZI6h)N*#&^fHag_))$u3fvMpmE`VY&t)=@~W#g7Y(uuU_Kg$1~#GSLsvH-VY|71yOz0aLpwypzXVqx<?<$GIzp2{VZug|$V-(cz(Z88<7dtbR&wF6v(d4&S3kUWRy2OewyPO>0`CJY1^8$<W<8^=prX3plg8OoL4R->5c!w)uL_eCL>J0$IZnmDR5@ZSRCkvyL}vi%CK$D4!=9{?g|S992VbV~lL<MsCb
<zS$}`BDPC5r$B?8*yGUB2G4_4Ob%e>t7`$92{9((oFw&Mgx8pGq}HA4A%BwV}!k|*~h+Zzd;l!&{Ee94^bz#@^kv};Cpem&yQ9}nk-(`1QVokuBK!ZYC)WAQumL-f{eo#{pFi*M{m{sNzb{3uO8THUR4cYVF$ocyA|Adqc?7qFUN$L4*~N)Ymt1y6LG-(_RC!aZD7@bZhtGNbJ1mcJWr@~m6U4o8PK@Z{nl3;cG3SJECQzgzg^}2jb3^$sIYq5B19`n7Mg?^0YI03|4K7=KxHxEK<2#Bs1Q|vd@;&A7Zi7p<DxN>T%9`)CJ6(5QxzBlXZ=x<Z%6n!(fU6a=uVg^*fZPH`#gIQak6cksGb}qb_)j-f>MI&?2^OnwxMVVeXp$SVnk|>M7%E($#*U2k5|OR4uz_(Y~uDPaV3qov#^^n^Z@S0VKLEIAfIlEP8nKuV=}*&bcJbwxY!Y<rJ91?0z!S>QsgoQHG5M?UFr{?rP=lV|KnSv0;EkL
h9o?H9v&96mt?>fyA~Zb0O8ag!q`j`$Wqaq-!(4gI#{byD|FN@S>c;TGG8T&!7N9U)iGX>Lv|PF`4@itw~B!lv4eGB$P=h9y;*5kWR`5`Ikbgq<0P2u1aG)eAZ-4>0~M?}P^SO_n{9iQqiDeJ2{!+O=49*^MbzLKknr>mwd>uW@8h==cqvV=c$rN4!8#nwc(4yCLDmT~Qz*Gl(-X;&31@!CFP$G28sU>5a7u+X{yN+YJUL=~?uX~$RAFS3-L4g5d}ik8)6*oKCv6(XjY#{XRA#SKITJ6;0KBP7Dz93$@-1@pp~Kz`7@(7Y+ywI1&Z=;4<>zVF#Er08r6Jhvb-v<J>~au2nW%TlVH#4*X%AaX4KE1o&nu{r*4|227_sif>Nv4Gp-6oT-X#z<oANjRZM!o8{yf|;{O-p>$jQ^+zJ)S4?nhrA+vyXg>>PEWZp+drsM6!5<2^YJZ_>hCfGqc^B}uK}D<7@YM`j5rw}Yn5V|U+3wmJ?1*z!W|
b^Q1c=kMhg>~y@meK3aJNc4y6`e7z68y5RGKc^x6u=y>RHIw;DvY#P(IFAjSn`094mCGJ40XIZD=Z^R7gI`q>pCgBBjFWd99A`SqO~h3UXBl$Xc#uyVs}^3<9FhwKIdW5?l`{t|*NNGtlj#H|LAykr5$xwjRpX5sbP@v`CwqYiq^^ce4_q3cjcKSmo?Q|*6)BixwL{gZWPcpf19J5;C=bnY&T)Adz6r2Syhm(5Z6R+B1FL3!O3+&_ZYTc8p+NNBHiE_xZb>zcdYawmyHP7|i-M-Yeim+MCV<?rj&fkzZeJLIotJdFFRVt1$zPv$LsfZ7vCe#m{D5=FoAjmH5J*0%!VdInW2FS5PsC+XYbG(qs?u^XKA8*m%1`KTL_nN(!sqT5DPt|p&ns<&P(&x1tm5X=6;iU5is;<eqJT{b=OZ3resEUK7)p-Nl?~JtEslLvt&q{0V5H(r2J*t_@imOIfal8x`aysM*$(>8N?)MP^W*7A*((Q?&1YMW
Ozq{$M16<_D#!x;TR=(xk8iW%W-J~7>VeYYIqYT4v_mx<lY{|j`{-mqJm_lMmR2ANmuB%$x2;+jsXf0ST{s&sb^YE)vM!ZJ>zAO2uR2ISk6X~JSSwXY)t>iSNhb4slc0czhma9j)8(4zK8^6ROGc!PT$Bb}6Qh>%*(so!VVt+;L7d#D@orEq&Je97pls-`lho+-8M!0|s9Qe%2BWb@C?E5E5(@34=Y>N}X7lCfqwYSWZ`+qV(Z|}@;(1~oa1klMrFj+H96974s^EA7VgSzzAsLUDTi|te3OJ8^aNan>t1{^P7mbm(<1E9JP7k2iS8Xli1v@Z!u^3@&?caiJ310JyS)Q3o2mvCVDQpGNiMHwYm_WA427UF&`eVU!1TjEI&vFPRv8CTx_o*|t0C>49FEXF3VbTrR69@)8hiKP~yAMNJxD;)`Y<}Fv49!NbG+dTy-yFN?lrR}AP<`NioRT}7zH-)#ElV9{RA=5Wlkg$*YMJhRG)Jnxt0HVt
Ir1pJ)Ye+UECcTv?D%RRwOp*`)fM;IacfnKwO4cIFF>%jY~w^S*$dMNZ&zSv-M2;dz^r`ODr)p81(U`?H~syabue*efqBzstbA1GUqY%NHd5vijh)ggqoTk@xTq}9&S=Ry@!!qXy)2*gDZrE*e2`Cl5vig;Cj^#)Jl<(Dx>|9ci9MI#iZuR8$&;&Y)9Wb`_)lQ1rkV?}m+`4Bc6(V>5f7|2Ex`RK2vyUWM)!F_m~mj<!X=l^UQRx*Tqd%K@{d(OND@v*asIHzIh$ff*dwgORhFf6X%qr+qeMge5J+{IQ_UQj8szwZ`g({l-GFzfL7NH_*LuWs^{snivsCgi!W`}-ggsaDH`h}MI+zDXw#A$@Hc0>AZGvzq5}C{@w2xxc8<Fz-A4UMec=XzbX4Fw;NBaM^Yl7eNTNuzzlPuno7}bfR+jNjyccyp<O4k*#8K0E5<Yh+;uLK@lzZ83a*Gj9H)9`60?{q$ywM}rMw^aeFmVfxMtY%Ij%V(N4
I3Q}gT>1COt&w;k`o+GiS#(!A?vWD~uZMHI>34SOcT9}w%``e4`>@d$GkAOJe9JZF$BKX`BQf9>(kmhm^pPksQ&LCE`K7k&0J;|B@;6E5fo>N5`P?npXierwL)-=x62A!{opy;YCUZgNO`Pg^esrEW<+f#K1b3(XtW-r}>h_^lGRZQVtVdYyNBsknI7w=4tD*f@xPTb5CPpJ#Mw_bT`To#zqw`@@xkm`3h!>W|@{dzIksBAh8g8s&Q)@zYlr3fHSIaSxu38s#_kFV1i|#h}xALBr)@K*6Owc<K<lGnEX#*htH`h3oRvyrr*H=>2vL&deNyI_QPM9jEOs8TiFqcfxi8meVkc|?y<&m_|{L`l771!W|69=2JrMAM43Q<8APL}qbGw7&#AAf4z*Ku<X_#36`JD30pCv=|+W+#BPeT@qrC&;O150K7+ho~Rc`?=)*)hc3HcV9XY)O$0SwZMOE*Cgq)EqZeh2p}r7^7EsY2)IGe@ET|(mic0<
xqDgpoKEuc83WGL9Qkpy@+1V0w}aJ<ICw@L>a}N~GTrd&(uN9S@wr+(6#*#yL=)~?Y(I^-(7>8NVz`y1a6DWWfq+YGM6p(_+!)ryay>LyCtsp98nJ|=P@mwkp*#lSu7PF)<ayS$TmN-wqerq&n0c{swv~r2l)GWrXrOE95C&m~crs?cppP%qh|(tG6sQR~NDf9iWuA%*$~*@RKh5s=&?*Dcd^R`cDMxX@89GOeX>3YK`7)e9ExI@gzc`n`x0YVMA<$OR;x8L8F)a%P4Eq63lyz(2N-(ZZiUNy(45P=xGqe|N%lD-g8I=Z!Bv3X+i+N2N`bg-%?3+p4vc*Y4A`#DBN(N9yF5Sd^8GA5<J${T4s)$Xo7h0FuNeLe8NIc2#ci|)o?+=@Y!ttVLi+Zr2encxlkEkAj^CJVeDOUN0X;RvV^0KW5Us7hG(;E#hEqHFPyt1D**&$3vKt5mXpsf)>TmYT6gH4l{_vpQQMGFpTGl|jup`nxa`w2#=
W1l6SbHB#wnFSQ<KoV%DV%w2*MtL=Nlz$@r0aWwD9CaqB099dtpqGH*MBwT-_6b1}Hea~4#OaMi>r1<!=-*Onfj%K4a1EuU+{V;sE`cGFlG@by<O3u-eZmboF2%7OJCfQi^2mp9!SrXr;fE(XiOpDvww^btQ;MoY4NeJCE?8n#9S{Eo?+Gj4axS)*;f$ZdK3=2`y$2Ww!BZN&d?5kr-WliM2PN60d&`Y}rknEL0mgt}xZ90gg$zE$70;~jr9!Tn==|Cl^C9O1h`|%2&(%Prgp-%A(R%dBMS3)645hdzhvt9qTSag1v+AY1s;9-E0OIBz3c3T`PKI$M1cB2G(-tQo5{@HPo}$om)^)f2*dxDQcGTzx0W2W@S(?F|1q`9K^VKm7`=rw`Hlvho+x^zLFfmJ9`CSNENMdfLAgF?1kotypVZu<Bbe`=aV^XzjmwxnMF7pCY^TT^2SipuyZ&U8)#WyG6i5rfg9ilDcmF?<joCn?OTI2DiOxw$4
?Xj$Wk;=#csk6XAq27cVS!ar|0f!7L#VxHi)Wc;YOkZd9*9NyZ0oms4sCsI5v&sGY_)cvu`Kw3ZKl)K+GCZ703>RGQB)ghVdg;oy%L25|vMrtMEjP4<wtNJjx$*V6ovipNtR3I0a#M8vbPVHYwRe-a%80FW1FbJT9}j1h_y!XxU(ob(Gf6U^w~N$)bI+zgoC&Bp!+T{YnY<;JvLvryY{^_^GSNmfrT+#qF#cRg<Z6R2Y5tmuzz1swDXH%+L+X=>a{rqJBT+nF59UUa>cQ2lP!F+H{r1p^!}dk-A@D_wZfQ#KKg!i#LaK}`8ZQq3j-@8LQ`fC*HA4NqpDpDqt?<=mr-G}#gw!^iduRL}a8o=oIbKy%oh=Xkm{EFrHs4m>0=~()P%z*N?7L<>FJy@3n!CnYT<gnTghg=#i<)4`EZztWI?b`ku49%2+!qr9F){_c-d^D_VLdSL7km>6MuBzTg+kk$dQThS1<fqebvm>Kdq4u}w`wyrtwS2E
MGv-<B~z%qKmL@#dr++^rPPn9C7bpT%C1&uM$@_iwXwZxcRa1VR`MFko;WP9j8VVvvJ7^sJJ2)cV-*B%`*75JK|!?=^8mPwYk1s9h%uK;Sdd^JWMTTAfl^M0IH7MZ%9gk+k1cKN9#L$SAgvbLzJHiai<9YC=sbtwC>y|Tota@>jl?`~R;2QFWM(2+!#m#G_wn{)eoOUV!i7X*nQh+TY|EC1c)2-~g+ziM{XqlFl9oqH4c6O<L-55sv|rVtBu;K5?;EgGrefS(FIwrsjP>3a-WV1}t{N4^Mj96H`pYkKBGI&1yHr$@-|0m757Gr}mJ*l<oZ~_{O>>#Nr42urzbPdiFwZ-Nils&3-ND&sSwE%jEE-`tAv1D476p9y&bo_yHbUPFYJbkQG2X%__LC%BuRg*YZk}yHu^LfUxPznyug?>Z^~l?#QpbCOy2c25Y@GMuH6`+52$l8o1qh}OVp(k|_h8aC+Mn|BG%#Du?OsaLnWY&qJ9%wfH7rBI
!F`W3dX4UXwSUM$Bi^q4X%v)`(S5a&O!7M|Z)xaQm~J_ncXe=Z!H-GsME+hBJZ#81@MK$M^B{aIu9<hhjvxIEVm#tfdR<^9QP0$&q_wP+gkEc?(ePaH0Wm8C^}tm657H%;g(9C{R8_8I7WSV;&^AXg?eANju)GH{3N*nDCyon_>cqf3M88i8au9XaoDjHmXs_qFPx(a7vfCdHm0;E7{H>{CesC}^jSZHa4g0poQ&dIWupu;cu%WE@E4m!e$$nqjpDSDAAC78`)A^bgTmp}`d!EuIGgm^y@<u$@Uev^z1GS0_5%D_`K!>7TxW!Yr=@ZOg0X4B2th;b%GthCq#*od=heR;#i~OOz({lkcC0}ZJ(WL49c`2oIh)b)EX<>jgG*D@D7p=U<`RNBTyfe>CX$~PwU?jWOG)AG$nHFQP{pR1;>e%10(tFqlBhk3cCBc~&_!+FDer1ME+^pdp>9~kx+?M4iuhJ>2Pv3Oztx~>RZ$1kASaU#p$K&y}
)`$=knAsBZIVM-jPJNVk0bME0K}!i0)<B_wqE4K-|88%waY&motz02tA5F|OmoqYL^pV!Pw74f^^8ef5`jQCVa4jSe9ar!<s-?Z5IB3Xr0nF<k9rA9%RfSFZJqPtAa-!s2*zd;~LR29myVJSryY4hz>hX|08N@2OG<mqH>7kJc@Zyq9s-^BK>H#o)h+U-#K+CLDdb>pUL`sUS93DAJx-#RtP^KtMJ*vyfbJxj{>Y{O}yK(q~B8{J^K0OkOh1N+iiPO<hh|sg{Zxin5-F~@Et7a<z;PeWKV~;oB$|@Vpng7a0d?_*?&|Z>3py_YRb3T4#n_Sf5x{DzythBD1l7Ys}a^M(6eahF(ml0(=U#=Lr*642_68vl7#tLa9PH+$)4MQLaya?F^o`J}dW}frdxo&XsWJt}2AoTd}o3r{<;*icSTf=Zpc%H0|Tw!59g$7(?DVp7Do#TDk*e$c|<rma^5QB6w#T*ohH?FaBEYr@iL8?p)SaHTE5htn=
s%9qn6scug2R6>V?+FU<k~Y3sxl1#col{}R4wFP#3(PTzlC?Ziim&t|;zCQ$$VFX27H+=uB=U-O=tRa|J*c)&JK0Fva`O*f!_m-Ii)Q*ND~-cUzrRj@Zw8ikM?zA3!8;+H#C~q#MND-2^-m!sLfy+U<*n9QJ#yGe-36uh`cI&wNK)#Gnzmu~NCxXOuZ#~;g=^L1`*=&-Qe>kUpS-WD({Lji+E1LT$13~)kq<gI!uK7ECUH<uN%>bt(?PRTAV3^Ktt~yt*z(V!WzofhFivi3{Jde^{B=!TfenYDjdypyKdzT?blJGyp7f=mXAt~o55e>v({mrVskPIiE|eSx0IT4bXn2rK5{GI%cz(L4KYv{O{?}6`k%t%3Xaf!R{BSS=!2GA5rY*5naXdCQN#sf08?mj}<0#z+t*({Kgfl#W@lN~prrnt}b4|A>!y1KeZ*BSNh1ov4ICX@61@KlipAkUb&|0ws-3E@&Sd1|N22y-U>*zI|T<B+c_@Y?d
>#B;LYm53kNJ;$8d5rczEbkH($tV?a7az}lH1>&+((6oNuu{kT;k&lH#VU*7`RwEkcicIzqp(^Qhs@@xJ39_Bu=*gc+Gyt_UmEz}=IYMmuFN=OXMy^ZcMX`R3?^)vOHN<o$mY2rLoR4>P)XgbR0~xD?E-0mmo6AVb*A%ZF5X#}UK*lUGa+>pcZAP@VK|kVVTtPcAh#R+<-P_W`zh_@dBvlbn(L4O#hit>MaWb7JDBN>{}v-}wdWMlN9nmh)H}Z_2;7s9fcS4x@LKb2ur<6&{BAq$T+dF|Lr!&o>tc8as?3$eNotM^P$d<%IG!9wF8+|pmubrgtt1Tx;e3L<y-8`;rCyK^D=no9x}C&W)T&oj1nb{34|OnZa5Ncxoxp`>`AWGR7xb)7;TQX12Sm7Lo2-85N&TsTK)#yhK|Fpduee`3a55Q|pk)9OnoTb3DXd@@;l>qCUDH`>E4%(O<)Zb4nX(iGMK1g69iGTk^TdV2BG}>3(s!u2X4Z`=
?XQhbRnZBjB~}?#$B*xGclWLGpM$slf5TP&0}N0uO@DNH)|wzkfImc3$nVVzSxjEo2g2JRc$8OIizAGqh|nqaQJneaw=n_1&|1hjf|iT^^eEFUsNF8M(N|-T(pj3OVRhFrA!7D3EbbQ*chRVx+iPd_oP6^=%b$N6NnzEH$+z6Ph0|l{efbQRIu}45cc@f9-m5uw4LI5cM#00b(--Kl8f#Z&1IBjs(YjQs5H-h)PK$GsWu&Z|mRxFWPL7r{4xM>wgem|(rLxE<2b#H1j&VE6xYzgLR@JCxjc{|2u&?MG<BQO?WA}5+-srXfqQYUyp8)V91=#6GPdniHb}c=#pm&RS-aW%**zPW{o=Ag@GN|%K3|M{)G$WXk@&ksUy!#%eNnd`|Mm>2-y8{ROQI3Tk01VDPN_iIw;$3uozGW;Pu3}K4yDH&UbZP0B@0`i^7FJr2WR|Z__YZq*RGfIqMFi*IqxctW<&_?e0B-b%Wi*MncKF2(wPzUjnD@or
&)dOHST2^PYPS<JyNLy~Vg_@&5DYEl;k;j{g1`((8}zw5gR`dR<mv<JRmbcoo5^AJW2HP0Akc-!PkPyg#C(UXHVs9;tmL@jy;+A;q6ITv#bI;5qAC0INUN>wMp@thOyhbPaF^^sH)Yp4berr!ZZV1+KtID4!fU7@=4_f-#XZLhZBrHTNIZKs0p$K*2vZqEV>}#r%s4#dE(N<*vqLoCin)NP*95b^8Cn>GMcCD5emy1W&QQDbr?k@P`>BcYP0YU0tN5;Rk_QEs0n@>cFjZ{bQ7&*|rl6RX)`3sslhAY~a7@L`rJLLt)d$eMa{hEN<&A~3r#k-h(67z=V=7$O)|cxZm;?Xo=h*SP>ckYJ_4uVZ4YNMrthhTRFkfp@r{~(1m<fE9&>PC7V^AR|o71*w?EN5pmen-t+hnKg1d65mNJkzH)d-VnFXfP0gvxEhm#+S>V)v%^)+`)sjx@-YEalNQ#Z9{&Ii)vX<5ZrgVM!INXWc?s9%nZq-Uo|S
0$Rrw;=Um)OkHSd9ahFKPpZ9^EAQ0#Y$(?kJ(uSArRcSe5s|bU7F+o=@Z;S}qV-|Exg^W|PX(7vdziege;g!C=EXU%)zY9DG|EfZwtN=mEP40TCY;aym}Kbg-Im!&uK(7eI}{+<sAf|duo(>fdvaJL!GQYU{@BvVc5g4BC2rQgTIZUdSZ`Wr-*=501~Cucxr4U?T(?xCLuuydJR_Js=0q$b49O0n+6OscZzj<kZfu?Pgh8BEf(sJHk7RHU5{U3fJTsm-V?r<0h99<*CWh3$vH;*h+>kja`idAU?Q!wod3Q7|$SrQlQxchs<sA8Fi?vB+!R-trxJ6kYevRZ3g;RzEZoD0tsZFuyHFp{`H@X*Z{GBTjHKE{5w=><OvOgDuFa^!w(ueu}pZB3kP+#^>$V4qr+;@%g%it>a2a(&K3$Bp3N~+qTwJggQ*XcV1S;8~^w6{EI*Dd20G}+V05-av*ld5G-#g`1z`L#v`XhXW1LRqLQqfATycBBVY
$&4uOc;(2wYeC1VUu74Q%9pJyPUk-eW{HPLs{4VY<S&ts;ro)908{W&b~DF3U*+AFmw+*gk$fO@o?^($nrWRq@6if1Z@jOJQk(@AlS3BsBoGtKgM$S;De_e=+LvHnuv`?VQfXQH-71=)YvvUPh?PbB9R~jOPv$+<Hsq>;gAM|ibRYaqRrzIgu55>bkLO%PO-h3Hr;abKfK{eez4z7oy~XFMp$vSm=aW(ocZor2LFQ9ApdJYb$+Lor<%A-%eAJwC&qB0w#RyPRA57T|kHCUc)*A6<o7I9aHy|;Fe?O=e2wBI>%>*vIkTA0gq>98PeC3-;n5aQRB$&&`?)?Vsy3j-i<0d6~X7Y#aKC=15nW_m+Yy4p>j_FM@XlfKxb^Bkgi?C1iyg|YkGHlO`q{22xusj2zzyBIyl@(eax3^rm74Z}mW=v7cj!m#j0UDZgyT<#boi+>+b&Cj|bT%|%oAg$Q`W^F}?SWL4H~_~uk^)2U9$rg!#4Ejw393!N
lop+s>ZS=_dw=GRV;kqlC_7;rjbO2MrF~dn2khjY{k3Mr<)#dTgCCk$h}v`sxzXGphIn92oS(k8tH{ZK!hx>J^q+U6!JHlV{rg_&wr%^lFS?<WIKar1$ss7*ALDl^^D(>YbQE8``Id9CM$cfTby*X^tVIR!Y1C{`oDQb8!GLH-1Vcgg8h=X}uN%z*%@uxgaGDg%ZCcUr$#&*fXoMS9hDc81McFR)i+@!~#zDk`f`n1*lz?*H+FRKX`(hR7lAf~4r`GbdFzNkZj&qqTo1#ILRj%MxfhO;%#<NmimzF*6w5-)9q}kP~G4;!|FLw3!1L@``y-U@NA6>CZTGVQ4g1y->Ha-~Q=Wz+XN2CIRM%a=wo3V4TkIQgHDjEm$l_;z9+=FoNl`Azy0SJCuBAEHVeUR;+ZLCfh+4JT5=&Mn0!`;nc8|-1K{YVc5AIcCdHiiJPL&Kf}=t6BOBh&mEOe}@J)hz=z#r>3KI`>m?m6MpEnNZq<LYEI0iwc13
31@^soK!m22JFqqG_)9lNfhX7DnS*k-CJcb$CM$^ea$8Lwg>clsHDp2eN_lHIl{L`uW{JSo>GUwyobP%EV}WG-0l$KA#@(y5b*0`fFdgg8%*Sn^92X*7aGKUIvi1YD3@du8WPy=-cvo?BZ$A9H%IRxI_G02iiAIQD;hqD9h)LK*O%!e&cirtE~7N3r#8>J3>x}gF3c+W*_W{O22i^(i8e#9EM@H;MNvKKf;WKN8j7v$SUd{^k^0>?-PMnZMuj6o(Rm~Wk@$2{2dH7+*5XpthBYNFyK`R_{<tIWjTxHmtKpf~lalZU9yBKJdb!{FM~vPONV_KHFSHYRM*KARH1(CRfq6^3?NmAc#%75%uneHaa`|_L_38Kjkc-AGWE$#xduBcACRbKG-e&o(Uu%M@_#-<EOsHloUki-k`B3P?vjBRD^78a*c1|j(!?-D_OR70f8*L+$x)#JO4-c+)p-mh2CZ(%VYU!Pz4cjwj!C|9s=mj|D3&)F}pT#+A
=J54PZxyl6-+t3QygfiY(x>oJTvy%ZgAcz+>7?)Csp3RpG^%2}-;%pn)l#I#(ABaG##zE_PYf8hgazoe_|JUMZ<e=!tr6{El<{goa8nz{h_$Fo^87C_5B2~y)!j2ozm+dIkq~m835=>3=IE<xPxTa&Ia=wdt3x;D1`k2oP(DC5=~Yosg2rK>BT|k;LvoYZkw)Ja&!x4&k#4Ii^1Lh0w6|)AKJz^_R7Hdy$$4#K=Wz5TL6z9!`zK+$lRl-)A1M7WT1b2l?b?57uGvZ43;2q`Rps<|tnS6el7anaFP{&D4jDA@j{2(xqO1X`euNk{@XFHG!21T;p29bqJ2~03a6<lm(O3QZ$;pA8biBkn$3Wfh&469En6GTS6FBF%duOV2e;S`k8J!J?Iwi6Be4d+Kn=SbMVEqz2b<|GVzP7uCKD5BCK?cgYD1hp-lg!#|IB)y6NF|VIZfjKyUTnj~)zWq}P~&F1tT5+1Tg?E+^%$!|JH}&VY!Sy~V^gJO
g~Nv1TFJ8Y(X4mPCYhEW63=nQ2P=|OD`@l)#^KXMqpn4otO{#&OdUev)CzC>faQXgut$nXcsZa|8kZpRv;C~58PpA?-1O#wuAg+(otd6xI_DyOxbf}zs})QeUL=2Kk|rOTVq{H2f|zbq%8W0%AYe1cuxLgo20iKst7n}Oj0byBi4`{Y<wK^o^0pMi)I=w8B008@jpq!5-FD$cAZ&(DUTLVm`Y!mED>Wk9!EC5)GTr|t!%*`3R=tqD1n23^l!x);|7^Qsw$4SAm#93H6d}i{s`6Fs|BgFhlAkam9u##zYNtOL59GyE9xI#8!+1tX-ka<wRja+(t4MBK@%0jVV$r>Nz(0SljUzFE;O|O?@*vzYKk5tVC($)9q<HJh@s>>(kkPYfh&`vfZ9@N@X&@Jm$c@$5nf#qq4V~cl&8`XqavH=?ilrEF&w-Tlx2TlzLY<@m@MO>}wl$6!b@5ZBp4{zcTft$Le{|IIf~w%F@1KNy=V2seR&1BATa$*k
(3Kt(`%DC;$-4f|h!6$KX&>L5`&#Y_^}Dr5v&zy^%u~L4LZ<vX_pnU{30x`6^w}izK7im#$X7TF7OM!L!gF|XJiGxA-{WDXNx!`Ct)m_axztzsk6`s^g8oEw0SBtf3f8yGo1z)vMgqhDd*K}U@tEt;f+yJ+`<oO7A#3MLE_ZFUV$H=6N+COT=p#O^DWnjGNpT~ODK_M{L~;P5^zQ#JblKXla4}x&i_B-}Ik}O>>9YhwlWs}M+Hpgi>OR<<DUyXG^!-2{z)$@40&=7jr_7s(kAkyjyw|TPc#VGxCgxl*6uI;wlQ;KaED9v#9)FDH5zM<A4(PolJkV{kr4qmV(@|vi?lkw99PJ0<|9^=?{Mt#`<{`soWi3FXgl4DAP@YdV83#DlFVxY~=`yT&$@`fAjl1d4nuu=cSxqg!yiX7xDlJK)0A53~F?6JP-F1?e9d}ZR-sRgWtK%Qa2KCE*MCGbzoumGH=$Bn^w;GK58@G77KRC~yJEVmM%j}d!
_^?kPv|yq-PaUjbE|4A%1};$8T|CqNQp7yjFk*MvEL&_r!P=c?+g3+4xqLX*PX0T6Teg{P^3KwSfCc_FG7_{qVRrzbJn3ZI7MApvw(tF?IuRx5(U5gN;*IXBw!Y5KOUPA=s^B?E5MJVL(9Ce1)8<NqlEv}rDx{adpA!;=WV8q1HbF`|50ooEzwX(i#QeA3q(Wz-!~P(@5_dga#kD3Xu|bcMcL>J(PgE2QmdG{Jn!=nbFPQ$P>W5`X4N6Y@d&RnKM0?fSeq4czE7h_i*)t6u5(~6ts8r(qKpZnZnuk1bXn%T~9kwq?w1<Pcy}}T#ppndx1`Xp@gVm7K!>*SBG;K;WLbe`eDW<-vqsr~7wl}@jxh-SB7Hr-sKjZ`+XYo8aRgJ%?4?=%VnyXjH{$<3@KmMIjPb5cE2;Ge5as#uX)pr#xS+vX~Cu}<Z|0{dg#}Jnb4H~J1dgRU_A?(azW6Jp;kr|2fZb`ijO|lfMA&l=bS!zNyg}(Qz{8D2N
Pcb$9W;&YVE<TQ>e1J{?E>^99%vS~Y#aP$n9Vcld8`rX>wq)g&57^IpOS+TA;9Ubj^x9Rk{EWmNQ`lQmR}<wV@<Qtry$bs;T|ZC;F3!>0JbOIM{>n0fU*3hEW(fxB2XM1wcD1H--j%&b!|0e}rQOVowP`*axn`LX8|T{H^|+ZeL&BgA%@(~vmq+LW4^`&Nsr&${@$0jmw6*90ZYzM{>0e0Yr`{1(0n5lZ6e7I5`SDLs2DJkIrB_hoCW?LtiPE#uRIGYo5s12#t9|X`L$NYo5|4C09olw0KXE&K0!SL{NzR0(BKKV6w#{oN>l#qHNjf>tw?V7wv=DqB7<FD{<>>G=p2QDS@qupUe=+qbt0Yl(XlI&gjqpne2+7A3E^~z*kSi*VUpY!>5<Kow$JQJ3{tpzJS>kK>DZAISsI81{i=!M4;W_)9w;HfkWdZr|*O`sqO(mG$hS(BqRx+=5R$vde;LR=eaD}S9d%a*ar#OoCBfSAS`eZF?8mGZO
mVQh;yk2)sg)_fW!T-I1Yi=Qm;uSlxv}^0b(bDZx`l;4D!UHWSTTOq?QUfT+&y(QR;^^|*`*<6A{*L5Y+dsw^faG0VhJ3=E#0_APL#BQn*rpT@2jcx6mq$u(GvlLucN(XyU=`f}2p~CXoP#tU-<X}j8m697*<_Tttz+wEV1*0KTu&wv>d&%BW?uQ)g)1l@rX-86=kDVcMl*bKPL!&s)EX@s$8VVsbcu9Ih<|P<0f$1Z^p$@H?x1p=Q4kizGypI#3PWcZIA>;YJr%CajvVhX)+p(Di62R{rz^vWcN%+egZMMD^Z1g7={uiVz$Z2N8BH1j0d)Sv@f2vyOE6FSJY@Lchfuc}0Ulg3F-U#(tMzatoPKuQ@7>4#pW89qDnGTkdniNY<z+`JSkT&%uoPBk3g7Sd`sbUEy*vU%^fPYD@yEgm43HSdYKCaQmA&h5$SeZBK@UE|tnN-si)yM-gTD}NrdZ1cKqi;hWH*=T=VF&S3JO@02G+F6T0gEB
>=hK8Rwe84q_G}*e@#YC?|hR2?M*h_KT%aw7<SG0N)5}Z2eiAI+xFt*hkz6Z&;ykUF&PbgW`@AcVMc)o1;99aRRA}uSMI{21${K+h+mp&s!O_#V{@iTW5T==Q!YMi^U|K-tGLU|L(va`)q9u)6QgEa3bfDDKLifMg4J+=p|}uWjj`|RX9(@{5LN=vLk=7@E0zo5+}vtoiFE?xA6ujJDtKc78dw87k==h?2$*l*GffD2G`dR#pM-a0)pAeoTlq0JP`0?JeUI7O6|L9H6T*kz)DVB1ch`$H6!29$^H3Nb@w5N0yTaa;i)LXsR_Qpe^KNK~Zdd5*58hPqR8+yW8M5fS$NNad!%VqM8yL*C!k@iXbd%IyVVjtNntYy%7P-!0H7iwIo4lX=44y(7J3O2}J+@ravb#nB>QU=QQrMc}p$UsLeDA*P-dQ^OLLY;8A0CmLID%A4f7}nEW$m4;Vub#WGf@qde^1{`PCDw9NtdpF{&ShXbcgl}-)GHv
H#B%d9!nFZc~Cwgh8Ei45qBO>W7!Cc`F3Dg02S%ZVzLN<eOy4pk74m&%`epgCU?1Px7Ii{{l*r_=y-}eKt)<LPYgeED1EhiEeU<rcNyN;<Wl<=Hm_YVUmKMEyyBDo8Ll5+mf+qVehH*Z`4{&EIf!Id&_XR=Q9L01j_uPRVwIFs%UNwaT;|n%JbNo3HAwCsXMQG6S!~fBRi{+n2F+|2&F%QRjEb5~4I(2O9hKKvfq6jx6jfDBL~Mt;O=w}|WO@s#zJ4w8evh_E8E^~5Js+*_J~fL1@jQu5ejD&PGU-g~duO+^_mXTJ2TKs(8}J%%2A*CvA>^mlaS3}_73nUbbEWQqmnnCR=@f#1_7nyMJDe6V!j?a@e}Gv6*Z8t8>4?qRg&w`k56p`Pl&ixV|IGw_rZc4j%Z2O*8s=)uf{jiw3p<WTL`uP2KoDaa%|IxdcvLS9Q7Z4P=JU`_0z_K~*3gZ~QmkFr=%(7&M5VdX#~>r#S{({wqUh=w<X*E5
k{q<bgWn+}610TlEiF&9Cf!T1#vb#p3deMuzWcx-T%it1;vV1It%;4aoiP*x=RV?7Z=1vY*r8IZO`9}_9249p#cR{S2tS&wp3$xOCa!33vTUIV0Db*g<#N4EThSnv?|Lk$o@R|m9Ci$JPa#rx#iuxdyKk{Iv8q3{(%=BGo92XQiwOi)<$Ieqx#q)f@27KA$h!kznC>w8z3*#4-bUPnxOf;VIE%<j1SCb21A$fjwEZ9Sc#Y&FBn~>CtYxZt*W7IHTIj8VO6MSU>Ck_J%lN{{63vRYtC0&CPF-N48TS&)*13ykD!*JbdsuvO$z2yLf27N1_BS{jWNfBbrM|fwRqb(0dhg;Py)135<2!m<nf*}+d-{ZJ2ghJ+vVvDjDAj`1VsmZ#GW8>7G?wF{P~C>ao{=C$BHwV|TfHSNz6-nJr`du0JAD5dEsg~qFidyce-DhpWgu^-7$Na&F%3)l<SQBZZ^G&jcE)(A`Bw5pRAGPCvWFO>@KJR+ynrEm
8O75bAZ3xmYu~p0i$FeDX#K;#kde=Y=70Q<0*<KA#+18nK5+o0&)<un61-yJhffOXkWRCiLNK0Yi7M(d0#ZDfU^bX7B&o73BG~nAl~iA*m*f6<=_?bl$lpw&{j^&1$_c_m(bv=b-BHwh3-zR=;CjA;kJotMLnu-#EA&*}TmlCQrJsn352Dsrfmrh2FP<zWSUyU>xzuJ>5W;q2P#9(DI-2R|6}aZyt3K!vdxHy1G_6>al%R)&QDVazFcS%d1fRmlk2P`T0dD)LTV#l2Ns9oMEF+uEz%{3jLKqU?%W^SWs=&NyH&@ihH1z7FHze=y{ahya5wfA`oOPc+$=O)O#%mJj9ag(Z4i6Lx_z-}<&Xo!g{%C*%Bc-Lb<vj3}j=0!KBx{OKI0v?|XToE@?68FXJ#J`QI^#E~ETFU7p4YQKZ3bkJMAQ7v4&%1w5FdaiAv0y1gW0>$w=!jSNlvWdja^Rik}Xhe3Fjf`zCXHxp{FmA5^KQfGNnT$>_g$e
gSTT)&r?l!`AIFMg6Od?Rrf{Iw~v2i`ii;Z?_iSzx2yftb}z_sTt1kDK|@KsW1aA8GeHa_&yyltJ#h#x!tfx++(zvkPPq=!oT|SZZb;BPO8;N-{wLfvK?eBSY?qAcY6S(bHA(r!(Ol9IO_*}IfRKOo?M^<5dj(0t@CAj@l00t$i#nA>7r};c->GG{RPuRR+D%0l@S}*!%?RHfrDnr7^3^-e6IyeA2Js|@e;)KH=(yN5{aw#?Zo=sA9fU$;j2a@D$@L_EGfn3p&YT?w;9CAKI=fNuPn&c;i<%??aFKx_bc1YHg@(!i(U%UjBBR&77yW@Dl6kFs+j-z8)nDLTpl%%YL2M%rqWbq)!o)3YKo_Oo9COhy&sY3M<8kULnv=P5pg9m(R*M6~Hz|XNJ=k2|>oGnHXuXQ(__lp$fd=bP@nPg7Cio`Q&Ci5x>i06&I&G~l_4)Y!6uZF_N}r6viQ!5WH2q80s3Wf?fYDXHsJ)~tzT17lkiG&@;#8YA
Cx?XBndLZ()xAw{p|BHLv*RQI2_iCoo8$?Lvpk9@2hG4X$C>uDj{mqOZ3VtDGkH>jeTQt<KCQcppg5k^O*FH(WFoXkrMcYDv9bf8^$~-&2Yd7UU2+eF6TBWGPI>aDZDhYu{>G@QP7@2t%Tc^Ujm1-PIhs5FD^mXu4y=Y;S2kA28Ett?$KT%xE@tmT;dB?BUVR)T+oiD|>OcC>6B`rc<7Z70-={|MPuE*gOSbvPw2HDSIPXG_9XQfK(vl9&SXn|NL6(;0gnMdq%P{QMIW1sOpHVQjc_sn>j@bDWXtqgJI5USt44n^2Dx7!hHHI-QEEF)BAnky(Z~E2B8p9hO(et2(ogEl6!fDXDz?x)Z#BG=(HGDLQ;ie7B#LkYqzoPeGPYTwEGB^sjR4;<%t|7EYLO?A;%}uFVr8Ta(IT&icMv1M41C+&vf@$3Io~Qh<h7V@EA>#r%9W}IXc>^MLW^d(ymuxU$yX3K0%*qk!0Uqf)UiD%(+b?@B3{fxw
_ouW`6%;{<=y8GsdXRwa7ITJmsp}7ToTIZ)^a*&p5fWNTuxH`B2i+!jQB3>FWK0k=_Rt_qABBzvbQ339b{90h%u%SGqmXtGJLe3TgH`<xdR(SOvNW=0kz{p8wO7w<toHwPhcsu);j}<fmC*S=_=RLZ%#A;?YmWU+2v^gta$k5vwg;AH#wc$$@tP96K|mQKdU(7(OtJ_q8=X6Nj*A4+QbGm0<3q%Jh?TaKQ!M&zL7zRxaiF%HkJ&LB`_!<vz}Zl(8YCs?pe*TrMRgeGIOu2=O{y-8i2bJ9_;@z71NzHob?SCoi!ixl9HiQ`=iLvAGttOb0*RT^7PV+CZ#dG3JA;0}?o<ya<=(|#5||cz#LS6ku@rPOi-muC_%1?xi@1VN8KEEk>M%*j-b4WK3W*FE$Aa08ksSr-8sW4s>OJ>vmt{8ZS&;?Xy`#yKhw9q75$;f!qdK7tEByY0Z*OCoLx~i#dxC%OSFeU(IJZg~^)){lhL1KdHO1p_9UXKg
z;0h31?y`$DXW0}2~jq`2`zk+p}X{6u6)Iv*YYtULyer!m5F+k=H{tp007h@X#DMRhFM*VBAV{*?z?gzcj}M3$cnr9nRRUmPwd<#PD?mSI8P*@r4@jtf~-=|nr24CKv+~1n*ce_O-ce5aY`3X5A(B?EgHYPmewU5*rk*)v?7kFpb_F&+kGKk$`y<h1-5Vn>FSUQDF#fTQlPbC`NP#5-yC@Z<%=_lGoD=FlEiQ|xygD3ujYrVQ%B0X(Tjc6tE}FUto98y+lm9QX^moWRK&qjasSznU;e3RmQ60(We`9VrtvMJUoIESm`TkrDKfnvJ5q}?uu>KF_y12qA2?fYTbeuxi|Wv?Uh71_TjI-|Vgq`$K8aX9tREqu{f-aX%7(UaBM!G@>@!70dvCLIvSsy{IilQhOF7NdHQZlLa;s*Otl{|E@*_AzR)H+0q!59i<ztY-IWFu!Pk%S4;O^?0<LHEITS{+Q8ukt%Ik21*J`IK&=Uk625ZOpGXw|LF
oXa%B`81xCv##Nywwd*@_aLX8BhKv^rGg;OSF$TWWNVdT1f|4Df3T4WkjXi#+H7axMU9Z?guIM(u<1S_yNjgS)=|}gv|wjl&e^*`z6ARgc>AkUSf030pPF_h$L%&z*4b2J7#yjnI$Lc(Tme;n4&5`a0{ABULj_V$Cwu7wAGXrp!-C`_gBZdJqqn-k4GB-fXQZ9jH+*deFD;b?<JNO<mm}{~8m;0yD_u_ZHx_EiF7q+tZ}cCI9t_TTznlmUSNUyt!tE6<WN!(?V!Fpo-9^Zj7l*1ib*9=#Ce!rdh_gbDF<GFkrL%U;4P?A=tkpr3PnJ%N6n{|`C2SgK3iZxI;S){5*oa4Oay4+$IrMBYp&i>lhQ4Nb73W?#MJ7N)T}(9jD3*Zw&i9ax4J~mgMe;Ah`PwvB?<CLBXFu_*s{SH{GUQ{RIk`nV^zA+ppQy^W^<?cnl5lrvHiS=R`HJz%7B4Ht&IXPYV6SHQzi`BCuo<4qYlyAXSvg}wj$`Yk
NS9cnZ<Qd01WQf%FS|Ly*G&o%W{WsgNXn|uWbnu2?FW=@ScbyeO90%$&dO@up0T6cw;E@_ivf*q<39SNQRlEuOVm5bSBx&k;8*~c4B`0*%Ny2btTr}Do}(*lamq@_1W55PKwn)nJq@TuiYToMp!=@AK>hV!y`gi#hI@4I*B~S{7+gt$?0=2>hF4m+v{H{B$}<1fgJ;qzaIh|tue?L@HB_GPJo1FErvVwvBOM*X9MK9m&bIIqny6`FQ@s66!a2__&;b|WpVh<k39%eTftK(3{jfD`B}AVBfXK{Pg1KJLBC6O<Q9(8Gx#oG5=2*^Re<OS8{)1EWAodFVkSFb7P;@Qi;2oiNHRS4r8uVW>I6!q9P@-^$nq0Yi8C<O0P}^&FD70?`URm^|_c*nYfyV$s%|$7L0-WWjh>oG4_BV-JR^Q6;R@51`bGmMT2pu)X>s!3R#D6<23UC@fU*gDCo>x=Co1JacYF->*p1PXqZcO$OAZG4|7ZaHFw$EGY
rg9)<TUHR&Vos0HJHMBVVidD`N7?A#>&%AlW`|9i0d`e}(j#ZS;5pzA`^RK8yayGc%j8Me*oI{Z#KDUE;+bSjdo2Nf8B-QaB8J})D49qM;nMshdZG?LI2+m)f6I^QdR~<*HqKs#VfeyAbHPX|kI49)n^nd`1GDDe@VPcBanW<7C4Uf~n>-M6<CIB(ZhuW%nMQ>sM(OR}MsgyJ-G+x*h@z_C@z!ZL>|f(_Z8yth*AxhbzlODzgI4qc%C+Vhh{;RCLUC%>4*-j%0AJ@>rs*41pAb)-`8kLm&@5!zH0tVo|EC7}t=U0V8x2Zopw_r2*RIo2=LG+bn$`xgkfr4Zpvl?<-L=(Ri^MvhGUdgnGnS1}Xfc{cR_Duybqj@LkiwW6xZ7{YA9R$-mv{}nlx_3x=)tf5*95n)1_0A2e!vzZO<mHXHNrcu`Z9h+9jAZg%~z0UE?q!)RH`vZ59nIdQnG>bq5kPpepajS!<mu>m&wjkm2v!>WLqtKYkQ>E
*O$?*@{ZRT&@bV}cwR{qUkbB~^?(Z0FNRY?WVRg^PKAonU3v+2Tq3*sYWnvB#PSQC8(p=ucvS-%48K><6^DDO=yUaj6NDji)3Su#h-SFTrrCNS<_R;3ld3&7O$2Mq6tkKdEu<`@=qOty4}5F)Ly1)_(EL26=L38kU*m{k&_qqOd&dXY>?jS5oQR@@qH}zl>vX_3>_ujbuSQ}XszK)BiG(M#ZCKcMX#+<XkF0W5*F(PzRVL4x+(X5XRL8Xax9@5S$<y(%|4Ppmh4%ei>)BfC6a|Vihu5EJ?sc6@LffXW*=64cAryhhgV`M?^&Na8CXr-`+i$c`FyV!!4%ji{`#6z;$Rjk0ZTGR|^Ny9Rbq<{$K!+G9;FB#ipr96vq2y-oy&QX2(u7Xq!vwGWx`g<W!EUKSJ_li^^3qlE48xUkL%O^Vr7;M62l9)Qhx4H_#e(m(_TqWH3U&Y{L|DcMojT|&1sIZ>(||s)8u9SYiTYlm00uby-@SQ;BP`6N
yf23W^&)FoDiOMLN4U}vjZj0UXu;ZczxOdtRA<(1sxK9cpTO9G_89SYH&M6I9hGY9hmT>X_bSxIVNo9mccuD|>SEGAzk!m=F(v!l0Ob&==CG}UHn|+h={0)YQ10M5WR;+Ns7&b0?UH4X15R9>nv>6K5`)10fS)B>?Rx@6KFKqT{|_#?D-foW`QwoUi<CnfwpDGe<GPXIC)df@vklZ(8lrb0p-D+<vi0zV;eu`t=Qp~qS@c<58rGzL>p2N7ck)n@Yec3I9b*Eq<o{Kk73g(0BREzw-YSs=!N|AuyC7YlW8qZPgu2L-h+wEbQ@2=oXyELlR$adeIaemjxuahpky^E@i!q$0O5?GgL3n|lC(qM9X?#X<Je{I654LM(PCv;Yf$C8w0>#N&185GwR~dS$ASl6VNM*FRmqJh+ONMLODt1&&#^LIl-GaMNiXOQre7ktAU#nNRKz!e1a2c&!<%!HS*}K!{?#$|&c^qAl^xIh-J1;)-*!M{O9k)EY
I?oR;IEBkW5>uZ%-VOJWtV|XiHf(`nhhFq9zNKAGR(3?e5?*KjBPbO$!8@|4Yy7fPau{O(=d06k>-mCMK^#7O@ahwf#aZOU2P(MQV}C#C)*Q=di2~=VMDvAj7zP;kVoE~M9L-gNEW+-VHae{dG0X|==k20Q6B))Se1j+BY}TF<e$?HrT8am$6Ps{xDA;w#br--8Ja7n@gi@@;Am#re021`sqZ7k9|ICwG>v(<l*Qv@up6ko|zSXnQ%*ndLY$P_KXEedvS_fDa3&4VLshM|J<Z<aRM^sAXz6zPM+@HE|f>_b1MvSuD2W#&6;<1^oO|r)@xvwfbtl>(hTL#PS0Q7V27ki;@wKHO@a@WEt$m}W&1-+nmvJ%jgSx~b$#RMDaM%*zsxB|$8pPJYLj6EQ_eG)kHl|lRM`Ra+|-A{TB6!U$(1ByMBxq26A#dARi7=lnu=s;=URs{k7W@uFk56T0edjSBy%=UaBu9(?G5pGqZvgh>9HC>_t!eby4
!&5LkZj3+op9i#xD+PMWa$F<D33NhY2mS;Y(4Mb3;nFWc>^@(MCcvULLKI{;gAQ`QjxqDM&-Y9O&f`^%or}iQ$lATGn?UGv+@k8RZ;4**LUewP4&#9WVuL$PWe)T#qX|WRqNuWekxhGUFU|K`lt$Hp$aO7>vaNB)BowoOJCL83$_{|+8%agVe1^tUD#)qXxQofeVxV}kpu1kB?&nG!Tpn|Z-(|{@#=9s&c8LQ-5)vbpkSG9cuX_>X`7D`xoN|K^FAg>fU$#WYg|z{)CCKmktU<rm{ybx)s`6PbM1mz{+Kj|*XKphyq&uCl6QJYO9Keg0V9KQuXH>1ky9FF6J3gYCzb-WPJ<eL4!v9L79dCkq9x%%ti+uYWAznY)`Z{d~?J75=mlz@qL^3HR#eu8_r~?^jK(uK6bkQ5~SdW~1B!%>gF>mHGp|9gOK9!8*hLFt)h*tG@|EM=2hu<|3zX*7W4H(^2?f1k$K-wX<QW4X*PC&}v;WKpNw-bFh
%4W{rF194o|LC9sS$a7X(=wyMs5GahW;XwOJoc|#R|PnLdK!ObWJ^WBz<%_vOISV-&bg%^+1(%ZslEvDKi7JroqD8O)>V=G%a<x-A-2Z*b~GM9^1y%g<|c#YQUaB&<x9#t_Sc<9c^NJ9KU2_grZd${9Jh8dl$Yx;8P>|VIV}k#t_U--0K2@+Qo(#T^umiUBqFY3HPk`*L~B+3C#Y`*u?G7<c&xUK*St{fDq7mdF@BX7RK!Sno`qu{9U^`N?B3(ww-WKBd;9-coWh#j#H3=aoLyJ5b)9H-hsdnI^l{Am`P|Zq$x?Yi?v(g(uXbW1r7QCW%t8#$-@rF^zN$8LE@9|=vZse-u?WM((!@o;--3^+50+}_>z$0a`<j!&BssxN_?tdu>uvnhppmX>Ic*YrYF2+BDd(Cd3a^dEL49)08Uq565KitK3=2j95GXkoMKC`HaE^)HdJo(XaR(<I*QbKT%1XYWg9b=XAws(_jr0MEGl`g+tea2aDyhI`
h7eX7hd3eQ7Jr6o<U)H}=DpV4E$DBPau;37BN<A#U<A@5DiURCuez3oEZK=glj50<0+0%h8r+nBJlUPgj5DA@*kYbe|4oo28u4wa1TtWkr4%A11w-9(M2GF?pVLm{yb7fo%eLRY5gC^c=RjsoJndFJw6&Uw6MSb5!m>5H8oG^G(zW|mFIgzCV0}DPTnk-tN^+=C1ro#*e0y_R_D9-x;Tbw|G*Jtl>Bk|vLqHw=NO>KM;gs*!ASb+Dqw10nqm!w3s#(tgVOWLOqHa-iLA2$Fe(%N37=#_X?WuA?)6cg`foP85#4*?WLNk3J_$1I-bJ%uKmK?n<4D{EU*~hM^Jm$P3otjsRsfyc?C_-g3Q75F*0}{(GaW9mvwV>2nTVBb(s?A7hg6?-&Jc4mpcmiSJS&Psay#u644xI^Sr*~Pl-MHGyhT*UaoEGo5y3luxc>v7#^Q9HiMinMJXf-H=a+}I-pTWG<>w80Ewb6`+l%Q=dF_a8P&4C6wNB2C^
Vukl$hR(5;ZB3Qe^Hzoh4`n{iNvE#=Oeq55cnSCeu?9bl%2GdVcvX66-Xn^xEq+kFj3?o$U^%^mTktrd5Y^A$-FkjDK4pVafF~Kc@tx|9F)S+vx09+H*pd3-tHRkxy#IyU@78|0BCQW>0l?8YeqqrUF#JI4f%<N<b(HA?rj4a3jXu?nVRJnBin75y(+`W&c`@AF%pE@$n4%nDf32rpCY}5vti-$F*eHgwv%iHK76^kM=sMEMH~07qmg76j9saKo+JUK1MxRX-+?37n*MZD6T<JRA%hN4H<Hw1b+qu#DF4}f*RBQQ!q$f{CvaJ9jR0u+Kt$2y#tP91}Rm~*P8LlMxwsjps2vo@LA#H-fWv1-cEceCUJpk88evo@d!P%q{<VN&1I<ssyXUzVG93X4*R`Q!JL*hEw>5=BB;>9RY#f4^p=#=;6VT(GWcoRdmD)#^~{L`?;!7z#t$(SwtR6bxq(NX)w%R6DR>FI_txjN4k+G!yqR6A$>^lc&{
DfU1jpC6#LATH`TyziYd4yYzS352$j+{G69PquN4l0HY+*?A}kqD46~Y-}PSO1@J;wg(~Ang@_@8L#gPLnG;SLei{#e=J=EJ%=e)g%=2N>A1vithMKQ{O{oTiq~3cocv?-_#Xl%Y&aj~yDk8x4d$(iK+#^bG>d>x!wVu&b7Hqbc}aWhGZde%xOuys8m4z!<qkjsBKUL4a4%Kg(w%4JlXxCiviaX-^x4(?XjCUgN~JJ?3BVHw;M5#PNx^<8rf4=(L@lZtD1m200Qr?JW9&S<ot4~q74u^~%cA)V3(G?z*C3a$fc!cpQRu^ISz5!FA5pc`pa*!xf-`@*(xxt|no)?&&_ow-PABwSG7+u^<&>z}`?TO!m;Q}j?&o-H%^m<6N5SMG$k6J@Trh&XNot0vp|o0>DgA$Bi9S-}bpU}^yFfAAQI5zjg+x@*E3aFSja>u&LEHcyfcMaqMRiYC1ODt}sIYw{EC?1>=n1+LJnZB-`hYq}IKXg5KCt(b
Vp>ZAAkb8$D_VTT!%&ad6Eap<yxRnFT#su3I&Con-8-||6K_Z29yUQNwy#516H}r$Z*f7R^0#^W+oYctIob(zSsU_!IjgG5WSkgig%9nH;EImvI~wKFYr#%=JX8YuxEnc@6p1e9IBzu`a={3rAWUQvJ8L~id7UfNmLh}}Ogc+H$-ll%y7)N%g_j8(RR7)yy=P-IgNAgeNw=>0zHZFHR1~XCYi3wNp>wuP9K+wq4vzjo6qbFi&xQ12l_8xDLJO}`F+l@#Le4lmtVD5Z`xlHP+xGt^<aT74F?D7lAjs4zFYVDcJH!G(FDC;T7S#s<kNuz`_aXEejan`k?;~yh8}1g?fs3z6#7r9)mQ^|j^<4Z1D-MzUR6==^)2nb0Q|+Aw3St%`p1=P!#P)cxFS9~L8+xL8t(CWz!y^c?uuC0s3F_w#l&hlqGca!g6(uj&z=l_oqO~7IlT*@k7s7sGg3OGxmL=6<8pbO7E}J~g;6}>Z+CKUv7Aft*wf0^$
SnpeE7V*?y?R=g^d<Mf;b>*<>-xewwJf!1Z3l6D?m^H<adO+~~4}t|elI29psUA8aqvl8K8}G<OXuqi*vAq<Im4L5|-DdL7I5<z)x8A_nMRoXARFuWWc_7=Ugn)tJAMGnFPe+=q!>oZTdrT;nE%jN@<ydk6A@7!Fali~L*C)>)9%})%2j8wlz#=34df3qrcRl%10J7>WHLs7w4SYXJ+3ev5>Lsm%nCcL>M@07=D>Sw0p9*6-lw(MafH(OX34FpK@WjcD7Jq>_@O(Hwn)n~~Y}|Funy>LV1GRC<Vdl{&QJE4h?cTJU!P8a^9l)MxZsXe0h!8GISZ)?q@VD_(O9%wp{NYgS%26!g(<echk06CdBW0|NWh$Xp<d8d*KLyk>qv^utta@c+etUn9hO0ULq5bo#MS!1Kgd%}T@BCF=@4j?S-yz#c4o9JLlO>?M!viJ^2Olxr&lWN1kjbAb<coo0OQMC@vGCC*zCZI_ck3oChHv_I?|T={jbVN;
6V>6xvW+b5>FRxsgR<QZ3iFI`6*yzjA}c|D+K+!PTLL`b)>~Tm;l!1p3+DwBTA<XV5p^V}ccVp!ai9H5-^=*xJzd3AMioKG{{=tkn7kee`1+Xmc8Xm&_-5rLZcDwp%8<Z$pXRt{ffiY0qL%(u5<BZ!7BzfDDT4b3O5I4SwuiYHhCx9Q>Z1%n?LoMnN90=ABQh01S~>YZFKz_ucF0y2&KL42#Xj+NfxC+WSfdFgB}|=)O{FG}W<_huSIid&%`W%(JG_xmmQ{8YUk*Cjx^OiMo*_@6z6nHJQG&2z)}9=~vEW2f1gg!1>(r*um5xj7y8Ad5&5=@VQ&kE!l!YV`t?($>#Z*^*Do2FC?y~)fGH|PTVQJQ@K_uY6n^3h8uv)phKMT<f#@cdbbM)c(vGc$t{gL>SvHVnL0ZqKWgn;JpPNHA04xD8_BDRAJ=xrUoSS90G*1I-{<`-J_Dv$||E1_<?l%>D*Y}Y4t(-*W>69IxlLC0XKy22aG2Fkl%
$D}ZMTUdYU<EVew>+cI1KeOkEhc-Hz>GA=RKCF6BoVY)2i-{noxoHHmu|=lX8iup~XT3g9aI$6ft~}#ALAsc+53RYp_T@mq7u$PKf|}ctO8mrPEhv17ytfJV;g9T0!t96Wbj3IlwEJ!^KfD8ug;72QWks-do@e^n@t-YcSjl!(c%;4C;W7x@QtVtzD&rn6-?%NyM9UL>=@QN$3uvn0Liqas12UuXNELRN_ma@{2-wtv?^#n~2tBQz%C6X&e@t_OhaHolmEMMslam$M7ykcDdmPU($Y&CQ#v9XkMc)N2OrT^1_l2`#LTV%nG@xM1-N1i72A5M)2gN3OitmW(AaQ*)4w)l2@6oyj509>Id~^`ot9GLP=R?zAW|}&ll@Ar}Pj0RIdT`j>x4U;Fb%wbG>T8fnWDduK?TukLOT^d^@AV{f16-G0J2!})LCgr5p!2nPYg_Kc8YZk*W&b%5xck?#P3#y|viuh6U;98`v$bDQqSP}<{mJw(k*f=R
9y@Mkc48bjTJks-V>N@kd=1$LHMn_UV@i253Uey>`%G>e-|S4r{d%mi5c^5T&!$wk{<OuN%GWVExNHq*YM|Uza4M`v(!qKP_`b7;5#}rqpVs`8t}6xO698p_NzU5OHV6P^t^@D25!ywX?aPXLd>aD_A^~`5%a}SGpL^&|eTwSJ<3;2Ipw=BDwH`d|zGId&8Zuc_g!L*LQ4PM(PQtuAL=U^fyDA<l&t4_g%0N}u&1*YVQaJ<VUfte^)HYZtnzoP~3v;RK9nAhCAlF^P-U>BSyja{Oo;W4)p4PhWN`jUggJBPSTO0I7+=6SYH(yS^_04rygu;tb8yA3?tYhyZFmPH9qku)Fl?mvYm=^y;d)tC+ObGEKLC3)*eoTbVRY_^|K5LQ=?t*as5+#4k_W$N5GEw6Qk9a)5^pMb|Qh`5`tWo&<kwLcL*+t0j3{h5KXH?ra1^|3l7frQs7G6QQL?4q`wPFX1fa@q<{7Ne1J8Q)x)69QPX&#oMRqO&9
+<K$FCmKEH_u$N0g`|$YJyB6kM|K*RIEAVxOO~BJ0iy@XmxQ3j0t?nJ5D{W+MyQ40mo|`&I+TGf??8o!F^(J@%78?=gY&Jf)>9^nYm9!3+|QZEwz=hu`J{m5hM&nRX@<7wNvmD4pjfW5-=Ok2U^t-nnDzcMgsQpxbKsj4U(G!0Ebg@VMRW6d03NbOe~HA?RC<7zxrN8}#fSh8=e=4A-F4Y;oQnW!mlz#W7}PKK<EMZ|{vMFGHuY+3rwI)$EL|=1Tn0%L2>AkTbniVECxlV}^SHn~-V)xjntDP8ZHxjvXD$id0IA-3w6y&l@XiE_ejcDzB<c#=h!iN>K}>pOfrCdO%ntxh=^Ki#SU0dP0FTjUsSm?!*aIZM<CiDaMyZ(I)G(x<G%(Bmc54u(KFvL&NHJRc%9xk$T`k4q-#|wG(-xWUMQk<j;kDj_r|{2~!;k+OGi--fQ3qTB5#n-}tie`E7xMCvlD&a(%MgPjEB$Cw)Pu|Sy-0}LkZ%LI
byFsJ{I*A#k2me==8D@*{T|MNykofR?8v;?WF%G`#{Nkd3L)ew9wRH@6A?gi&F)~HeN>F6H~13Uuw~$7f1uXo@0*_l<<kW4%XUm{E;*q4sqJYzSC2YHwK<werLSc8v5NL|XBQ{eOW5z9KR4^L5ED-pXXC0nk&29Cd>oo=yudkhMZLc?DDjtKENSeA_hZ7HH~HpoR*?6F#U*pU#u_#5Vr#TnWXm}?p!^5i4udR;U{NYu<V9qE-x}X#O#36);SSOjV!lGEQwYXe@>;c_eVGsNrgTC;M^3g$bJvJNMvBgcYu1*LOwf=N&dc-#uf`?*I!6_(fhL5HlJsG#7}JjYf8Tz!1WekAO9wK*I;C;znXvvnvSRAGE=v4AAlUcSJ((~@m3q>{04xxgV_r~$Fz21v%6zBO2ZP*UnH*Nc$C%UMMuc<P54<At1x6|GpM`x$LLmp|!9pfeP7<WdxF4PgVT#5>f1tmC0j3NccMUh*RD<IFaI@y$#|6iew_T|<
^lA36EFE2l!iOph28T(Sjp6FzONLitPH#*Tb@+t-T4^>k-=9g`oFO%XtGim+<FjBlk%vhxC_m7w*LBJJG5%>vg3r#+?hGs)L(2uR@`g1`XBnFP=4-rQmS6_+G>rRlDcLs=K3P@!PDZb>ueE)dIFfBWu|(HuP(8_%)$j!8+=SvBdOxMhk1vIu8IwXrPtN6o%nOhYO@TLsnp4y!d<MpG#!ccGItoy#En+|CBucJ}r;4-_SGox%I@xfHF4Pk$@Z>UbBQ!^ptB^a@A9l8Ej}P2<{qQ<*hm3&T*c6PmLgRmK%@pDhZ#vwB;vsdVSVaEKTa}K?BDD7~()+_+nDIl=GjvU_*TC=+#u|O)WX%mDfzH-ERk^5a`$8;7b$#fv^hDhz2H0XD6N&8YE*a%}#GPcmU$IsQK%=Wj0FrrnkMJL{qm=uWLXVo(ZxcqSb#YqnRo|ZM-Zpbyj}eH_L&g|)v+GR(9+#b7SpZ3ejdW(r{yS_ILt_T*v|M{vYvN|Y
=^Q{LyS3s^%my%w4{jqGJIS{IL=|$8{n_@AtVh@`Ow07=(<BkpiXMv}EHOSR(}!>6&PzF^RoA@n$i>h}jB(gQ%_4|a?jx5zo_hqnVAC9Gqo~iv!zCm7`?ZS?yjj^{_<UN#BH!cSMEn|qGok8TyAI^SS4Ckv7}e(ED_Xw^Bt(^meK3yYecop*&ok7XJ1Z(~Tp2v#xNK6*j9dSk>i0fNhfYolSCW`n3yONHS;cuXlb*R&MOwI3p3xtx9S|sm#`yR_qU{C`pcohvC+nSoj3k{V>v~RkqPYEr6IJaZuQ0!cDsF%%g~bVl2J*|DK2n;F@3unMvUL44*5&(nFs0N`%Q1|2oIlBr^z?@9PG-?LTIiCB4c&ekBepG8n0h<&`hz<R>4A|lP>{d;I+6eI$+IabEX0WeooD{TF7+F8BqGnAoPlp|lTLj$Z;hfB8zUb>s%|3tjI9VTsaVJS4v8VcoLg})Y8|ab<qCb)Kg1JR`)U`nyWzm!GIZ5GxMOVY
TxSC;LR0(Ar^)Wo(t^LYd2Ue3dfghx8(9{1wuUk2Ph8f+Sz=5@jg93OE#2Ji3IR3aB_`Hx^q!WFmK?-^O5XL}nq^ND?L)t|j7P86cYcqv!4V?hzyt4ymP5GxlCAKa`5OcPuryAUK&B)uQX=MTCvkeqN@4$<aO~8o(SlGXnS}l7V~WezWoY>ly+L`k*A5G2eff8+^!qu}3Qv}SpX!*WOJPr8Z*!T!o5uneqUhx{v~YT(b+o1J?<Len0EyM;A+}*r1$a+*zEl$o3w@rouBmofQ)xxtu!DAyWC@Rs(ExB`gidu*l)8Dw!IlB<+6h}ZPpHQBcMUGx&HFPWlnmhDR-p&<SLju(S9jVl2>UUAaS_27=EGn^XhAy(3#8E|wBevam~lxl5eD-_@Jr5Y$dRVFz3V&fr-IR^@Bzp(dnP~|fdU8c{Re=)BH;L*9;`ad?QOHnd83w6(3nsTuC7t%W#%cG2hOm}_-7&yt$Vc_)agbZ6q0x>qV>RZyz~(@
Ae5>W0oz~sML`HI?>yVyh2&9<%hCj;dhMbUh51bDXyb<6n@;PNC&C?|O?!y@^CbyQ($8B|j|uj7MMLH?dJ~vwYO{#J=r#LvZr*c7YX>(D_R6?-M5u}l%<$H?iw|v_a*D49BkXN<Nwlvw{d8)c0q^Tu`E3)+>L(HMls%0Lb-lZ}2?;leY9x3KAL}3Ns5nZ}<pJ9Z<{I$pISo1p;Nfp9lKoOh>jFHo{p!;Z>gc!(_F*Yjv!(+M3hX4=-IO;E5UYGbnfWB$SGrxZO)n>|?|7bxi9c<s6>96EF$9j{)eVW(^8f~Uc9ZkpEj@}CG<oJ7r!Ksh58g%0kg@3{NF~aLSa2U<cAZ&ZDL2mywlTp{?$aTVcA=68By2cn@IWhxi3hYXnsLzB9Vyzr8bw6efr$~NqKh$PTKVL0&F>dkuewAm%CoGyeM{V)z-Ox%21Tr6uS1apc_c8ya$ub4dO_r$SR+oX;0A<x97-hOLL^TQFEu>YKa{hFrFDI&!<qzk
zWGyZ!71kksr4uz(F9DAD#^=D?u*&8E_~77KTr5@g8l&;>9D3n#mF;{Cy6UfKAKrG(7ti7o|&T{e>lKQWZk4alC}rzcYK$)zQ3y6Y3E@Wnc0QAvQvnHuR~F}5Zw(PP;`FaSs`!|Z8mP?(&=Z!P)$>C1o4dV*iWBxhHjQZ2M`;Tp+XmyyWuq?-<X34(W~eYu}?vJFIJk0R(}$txV(etAN0BZn)#G}eI3S)Co0Ii%l1+tU5q6%5{c}`D|0E_eWExN$zrpmQ(H2kOPf&Zkq|tpi}E#JZuh~Vo2oA5`A<0Vz=s#vwHnnHmg382?0;H{*T<;v&43C1p#Fn$S&<dkLA>8b9JBRB7dz;#a;{v*W&`5R{a|F|X^w7QO_g?F#cXBvNQP)wp0!zs^AF3x&(Z?sf)KMDFt3cj41RwM0+|m(jc6EFNYA|`i4M5b7i^u-;eo!=%!7{6?Ef!C1JfDj+3J0+(0((zzPDw8T@w@qK2dO&4XHv?lw;ropM&Vt
TS}eiMCb&*M0yAfv(_bJUR^dW^R;E?HoPSlwgVnMK+4XU(p3(f-rgubv)rd1$AC|LAXK6^g<HfNOG3v8mvA+-j&4@S7J_?V;y!!ewNoxH1<neq0-^0-+FXAYTB7`X{`i@WBlMyfrMF@^$&rpQ)hQpoO+o1Jkep8b;$Yf6a?hcoi!<G=0Zc^CwpISQdd{*;hzSUc^Q<E!9#+FWnNo^oR7AE(5%6S>v$a590z#a1G$!`YDa{SRWOF?dRVZ+{!$CakFogO^=u%ToS{HoGS47*Y0%tjK#3<`uN+$|H>hkL!ZLK9d^scy>JL(PEGzK~e9v*=T`=;qTSKqfjKPw4st!3sbo-L<07Tvxyyf6FUn^+k?O-T}$k|;KS@l=%~Cq)7i^&pNrqxG%<jC1g-gA0}}SDLxdvNGr%d3U_I1$WNWn)dKj42zaKMmGxqZikrf)U#-KA~ChK$jpnV(qo^oiZ)=gh{H4uY<0+O4=pp0q8NOhT>lDs94+8J6sHB;
^&oW<W2{`Jjtqi*S_4l21arwetS9w_X=tpm-C-;wD1x>_`#1`C0B!-owtf&v-CPkp>n2ZclY;m{DLU|Sr@v2P=uEZeH|}oI%EEW5wpSRo-xvRPWo)6vYzg+5DCJJL_)yww?)~r1VK~+sptkd2EjC<^>ccNYr4=>`q7HZ@y5T*CCZ-xXa|b}H4dt_gf*+1XL8isGM%5QdKMEoZFvnzL0>{?RI^|j%4q|@}gXnE}<WZ_szHvjQ_^|We$$AYclTCHv)etc)OK)LSYSJA_CaY>1M*FO&_}y;-agsgAqz(JrebEaT<ho^XYxrmQ;qZM)TMb;`QwP*$>xj$sK8Wn?^OdgJsVO1hHuIK3w$4sxTWB3TIa9j5<JVj;V3*67H4>=Q!tS_?0Cn$h!1NLGqwUef5}?*m3CxmM?FLhm3uQ3G7a+lNwrzeqahr4p5EuUE(a1A{weci1uv9x?k0ILcra&%yx?pO9`pg2OtS&f%WF06bNIN#QW(c)#42KPI
HxhrthI`x%{C5nY&g&%*2Evw^>>8^PSzezi_jIN4$Ui46!kSEC=%{x4=vTZ~2HIYw%+8}5nKnaD;KErLF?z;2MhMmc%6HBYGC1$|J5vojh;A>G%_8BPxScq&WNZ!Yiv|0w^n!$ADeM7u%H~zi+Zc@x!&FnbDJpl*vO!x^g}Hp~etW<nm{jTiwvaOFbZ^him3pXq!IeE8#G+kW%>I>EN}}<lBGrQ!`H4xFk)NWfh2z+@RfqqGUsGpua8mj-X5~OI>pAF}bY}QSU>i!n=ZrKkYo)?a0HGb-DOB>)IR4VWv3B!Xq5bJeL*P~<<bz%iGVUz^2Gt0;e?zZf@xW9g%t^vVG{D{y{=YW4;Ijf{IEwc{*C8Xz?)D%AJLYb^YEYALQ`+u+uLT@q04Dr;{e|h*Qz^kfkX+rABFxaKOvl&(jh`FqZtO2qyOUV2REF7%B5>ZY$U2e$YV>DlLNyp#TEsGemGFz|yr;sMzi`e$7gbl_5oOf!HWI4J)KwI|
*Hf_EWt)L&NH_K0kmr+4J?>3!9XOUnvroW-5#C`UNe0|M@A$Dk)Zl8-jV;wAL-$X0@~oDEL}DlNU+ItS5~MC37E?^f=L3Mbkj>=hq|lCb4_S<WVmB8>8gW}8d!C$Yf2rn6mY^saSlqpzqoa-Rl`404r}n@YX{5}hSxwzb>8qzQ<a1}<lSL<Cn$%f(-EQ<RT<I<cJ5%hO36n8|8$oDb>xN$z^L>WF%ACSizvN{#ANr|hZ(Y46e4rw%UQDv^$s5}D^?GDZkexhk^KXNK3^|-zoB2g-Kg1h;X3dK#lGw~1HLBdXv@aWO)lI)hrQeZ8qs{PFPPX}9=!MumJ&F3r&D7ca7UlTum)_M5+o$d$Tzk%9W_A2%Y6hp2I^A+b`h;{Cl-Xd%hRvmPf^}_}k`j$)m?&v9di@B-?g193^fbt@<FB0275h9xRNq4v|FQPu3mCR&546C`3**Dpo;1~dvf!q&UzV#F30N)W%MJfd`?jSF=51TT49*HOk-(qF
<*wK$){WmM5<4K7`oyA^4lQ(K1QCGmR-C%|^Yrv}{y>00xVuPJAoD~YMt4SopalpJ!mDOvDdiEtxd)4ZK{2EW52KR4EKX)!qFKq472Nw=%F@g&fWCv3taADNDA%`eBi(lZM<$st#u4c2z&*|$hVMd?w7K<#R&_H%2f>=ER7-Cuck~HJUI-E=RBSOmZ`Jm@bL0|%T=o^Ads81kkM2W>83Gmp;aHERVsymVQ#qmGRW;aM$cudn9G9ZbQ(%v~`VrTwjC2sfraB!EUdxLnH)g+MK%RSA1^G-SQ|q+PU?`frkk>f*ch1=K&9o4TTn;E6Jp=&wKb`rI9zYmGcRMT8Fh!kGXr~e%4ww6Z)K|;=b>A6^d!j<Y*B?%hDM(Nazx()(wuUjcK*U-<@qYHuboN{h3I&)0^Dsia+u_!vTT^DeWGD@&%Nf}2@RASdz6Yp}bIj2`W9Lic%T}F=Jtd)j^^@bepTz5Vv|^tZ%W5X$E8vh3IJMFn4>iP(IIa)y
Ot`@3ZrUG*+}8uBSR{UR*NA``U4Gm5O>s2iY<Ffm=7&m@^4dDjfuX`V&>$C&BrS~AFn-WQB<QicO61gu4b1T=V1O*5BCukvT=KI?4G#i-q(!GRB^ds>Y(8udr)ii}ZR!(?RT#H}dhV28-z~+rnP&n+QdbOwF)!A|EJ3?@%+eFC6`%;-%6nZ-$uS@<=}Nw>aWZ449s~LZ`LHF=Ulcx%ORCxbF7dZcTaVX9YUCPOd!ad+e>aO5>EbV)Rd58zlxwoySN(XRmB#AZx`5J0egmfH&=^z7VTXVduS{<*v-o&<NRwv&MaPy7$m}W=$$QL)g~I)_plRO}6o(W#Z|8#eBOFaX=>BCR3pynHqfmDbUS0Z{)*1Kx#d4RCic9A$^-LE8qF!?}_a!2dkgX;%NB8&_+T((5BO}@W$BOIElF{zN(3Z{Xw1+Q2WeUm%5NK=z<Nzc^N3{g2T^f@+#Yg?gyTI}NG6e<d0FQ|`=U*TJ(w}qzH>VkoMB{<vb^Gt>
Pp-5@6Xo%1*h{-(<;~NEbHrv^&k6eB&h!3qOokmx8+=70n4#4QDUY=xD~>2AN4?+a>@XI6$T$=c$XL?gQ<fKjJ=`T{{^v__&gEc0TW2H{q+@%y5v4l-wA^_4-u0s5nLs;g2pb!ANUxLsnB(N3MA0cOg9_AkbdV#o$Sx^1Ppi8=A`(pj$X{RKf`g#l-sNwVh~hkGy7KU=9F;U$0cyh75=FxIYgOYT1r?Pc{C3iy%bv4h<W$;bf9|d)F)2{TT-Tvpp3N$*ypSTw6LiQpFwN-%438JgS@A6nt?b@*>aX#<xNKre3)cx=bAheq@Va-p&p*YtxOE0!+Pa+X)NB}sd{ftuJrexn0zVsQR>Mf1O!C@)s~6;xDYbi{k-V)h>K=nF&y$C?T|0rK!n$1^=qJOTdtGgxm*u|_!`0aFu=J~t2iMR&SJ6(hu2M?;2YnP~^dB9I7gtZ7hp>14WhLswf-jc4ule%WLWO(4*r075vRHT16>Q%08^@iLDcyb)
eU0b#Ke?zmo%I}+`&k1YF4B3&w7h8YkA0n6Y~QOK?Bxw(jT6bD^XJUmg#ZSf$<|}_($_T`n$O4Wn(@>_Vu(tP;{@inZ)Yu2E~}<ipu7EvSj|NL%103>QYFwaK6JREYuX72*{b{k8~<Ve1Rk%>pAkxvDa~1~-h8bZTT7aZWpco)>;ZVrZkdV0>p3M}W|Njl@5wa%StslQHeUlW9e?{G4Cf6-B9|m8C`aOM8l@(jria+8^%PoE#V<($>-EgePOxF|9|<?2Jk<;gK!Ze5A;;1CT8k4ns{=!e({1`XH>CpSdbo{OF`1Vm#K7|M8$lmGP%J=<I8p97m}(&N#icvAT2Y16byV(IEG(VX-@Xchz&PcprF`i6ni)7q`WQQs23Jv?l&TF3!gK={*`m(H?ukq)Ufc$fM_l5fw#pEbxu*nBbQz3`Ih3BhxzkHBEEPUcIJe~`$wG+4gE|r}_d6zc&^8GcSm|`~mX7r!_@Gi=C@5CjbO<ru7eh)S7$OSY
TEU@F3B%Ryo71Tfu8$Dc*56V7^hqOIz<neUqjMdXnXq(vR=-X!8B^P(I8Kh(eC0-)aB%u~0rOcwzA+lqYfOS;|81f15zHa4Uf*cYk&fO3_Bjob;i5<=!@jES@TMq7n{rNwP171NX_*R&KojQ5S;k~MsguBfjZ+pWR?U--+bwwxDFtPT0=HMnm*f!*k9y4dE08?i%Qu=^G=64HvOJ-!h&Z5mZ-`-$KPq`@r(xifMogk8fplHGMN6IP61AH9VOdNWoW=7|b-ph+d|_ehw$an)K1J%iB0NSv?P7m3v5r-m7XiMogna>lN2^#f_g~qiRD9G+RE`2)qX+d+b+7PxB0UVUI;S**&z#@4ElhiS#T4tX3|&3S24MP0cG!H287*W*bUVD3=~ar{UJ%J=0b7yHjl%2&B-7OQh?JEtu8I?j29nFJO6)!%41B+v9g5i0=)THgD#8-mr5-_=^pHcC`|hN9@q3@mEeeq=^N5JU8r94ro;{ikPq(<*J`9M?
@ZG?LD=OWF3FXPFQzYl=qIOP}>jEm&(@g%=Kgs98O*EWjLVcZlUycEk|GYQnX#CrTY8WIh)g<K|?PJEwaJs1bjS0Z>Bk=yy0A4l_E?=yxiXq;Tut#5e>6arkb*7J#u|Y)q_e-HTeg$*tC^n1oNr4|6G)Jp~U6AS^M-X{d_t9R(qq><PyLER*`1o0Ulc+C_`MJ}&nSb4liSNx81mB+%_#Xwc+wAwvVUQ>*Wl53!(+?w_DmzoJm?umb*8X8OxIPigm85D@wIa5EvV*U&MQ_g{c346JkBO%J70pdXryN|P$u4j-JVj52O2@@Ji0t;xAA5dq@5q&<QHlcgawNgF5&QJGyc5E|K7w7CObz1H%NPrE(5I6!Lc^5CWT<8ge-hMz#38Juu*Bm&@EmgOB8Z6tNi~gm31(NH&MFjsiJ+3;7lpY}&Prq59&^Up@kp>!22awaxuCIvFYmI+-JG5kUA`~Ii%&z9ImlFoBmHaMSZo3e5@Ydo9yB^49R|2=
A*mTHawvodIEJ>Y;Sl;TFvA56B|64V8YJJa@~a=(Z4F7q_MrDGT9U_Q96ozmQUlRCtdiO8`8aHFE8NYU{ft!jjkt;&$ip5O7_6;9QI^W6W=Wn6B%nLR=FLTQ8lAKPRP`?M4UUAMC6|6bC0+YdM{R4l1z^0!qKgRSZ@H2owNt7B7kI)og7^YA6laF&bvH!jUQZ`r-g)kX{h(a%vM6l6D%E@%gj!p#8gN+HIpI5uiLHhPj*KnxVT8QE63^YpJ`b99*Rt!}C2xEbp8~nm`FtJ*_qj+A{TApccOiVks?>fD6hMG3EOC94SNaANo|9GLl*r|Zt3Dc7;J6F~t!eE@9W<u?8;FI7elmg-t%Gr7hM1BFRGDs3x^%mBO2d31wj_-<5CJ%i?xuRpwWE38Mzivd`rzh+2=Zz}<4LE9HktpKMyivF!rqo-cmOLF{-Xjr0ZgXbwM>bKDw+4ayji!R3e5p6a|kW1-QG~=A!Zuv&BCpjv7$^_O~$}XPGXEk
W>KpLQcC{g9jGC6Z`vL*@f~F?!IEc9mG{4PoF%dpx^76(Bfheas;3X`BnVOmMj5M;s>nukyI6}~8e{yQL=op9n)$Hwpd%YSb$Yg~yf(^JR^Pd^#p7!%*&C4kxe8NLaJy~Rhh|?A1ZpAa>%Nkr;gNeTKS!D1xL_u=e>(|9s>B_JgQg~(n6M^Sn?abB2lQUP#*1(3YY2|Wz|Gah8l_a{mj%4}HUnx2ksVS;udPwlS=lqA>(cN&gFnxju`J=R&X{}ikWcF+KC$EwlpWWTZrmgC(L2!{3GfQ&_M+syN-mi1v;s9~M$2UEiF#ikmdr+KedkJ=$<K}rEfs<t+pT5&3Jykd`IKIOBB$h6W)6X!q9&P`GR@!VM6ujUO-A;Zr2%gi=}(k1BA`DzKqx`cN$5ajrlFsPGeiPbr`!t8Wg`zy!1r0fP1mlzc^bk*SrOhtNd4G$7;QQ1uHN$NwPWpK0KT2O)Te2m3;ddXnT@HyZT92UW0WAYq@B2jTC?E?
YHLMw02B;*3vCnoHP>@=1`?Eejt;=V3MF{)eMP1^-=82_$w!hIUFRV673(dp9|EggpXd1hM*!}1D1jn$%*p_BIecTPL;vFcgwPZ0Rs5sl;<ywk-2)MtjS{p--dh&ZvCKPS+cgobqaZb?IZl;VUH)cE0^ddIGX76Ra*j=rxXUvhm@-g`{{}B*Ma>b;gYYihbSQbC8lGs62u1C0)PPVm$aT&|UlFsGhKoF{DSmaBLXks_0)EvT5s!!T##1?;d?`OeLRc4MM#Y}Nwy_2_Kyx@(8<&k$x-K)+sPcI#O*W}`&P{f^^)YIXpMdmYQA)@Wxw0~dzJ6hcR6a^xN$+L=q&}+J8*byZ)hhho;GYQVfTE0|Rz{N?=NI6Tv64sU`^`Gro2~#hcUuslM!Amx@f-ksQAOF4yzqcj7y?XK&>UHllA(~)dyUL(hHN?O+a}d&kOoP3B>CZcY}AzE^!y-Bm2Tf`KUIusZGRl`bayWM7Vo!y@E;vxqM{vo(({U$
t32jP6(<4`nzFt9QLDv@U?>Fqno?5+SX3$jj?ke)ON}Wg<nXBx(v}#S1T$RuBQ)t&ckt=9BtCJ|$S4<5X6b5IOy}!kVv>quM*Nyd4hEL51l_em@^b$<6X)nx>$Ybxk!S+5ARNja{|4>@*p`R^5vb1m{fi3OOj!q1qrX1!CS(zU!^fkuQp9)a$bknGU!opc+W&U3HLA!#`Xu?-LAe{UI9p=p-OsFF4cr3gy>4A5_5eOP?5!gV{aMSqhFcZEG1aiRQu~QsW^=ck9?&o?Z;R;DEq8<;5rWp&U5!=;L`l4#^K9}UQTq_R<eQYmqa~#J^$X5Gw<q6)fhFIm{cU5<g9+0s^y1<-dwhgeK=G&X!>@^((hWd4W6e#SM!b(Fqu~gi>JZr4iHi33SR5}&wSZ~=G4n#@e<Hd^WBc|2{xTKwzFzSNvGV)c%tPC)QW(5H9-xG4HFj1GH{?zGFU*Q4YBg}!$G5KO=k0tlm-Fa^vwaox`%J>`i3T{^RM3hW
E+b#M__|z!*KhHYlU1*cCL|Sis?a=E9T>{;xQ<G*YoQ4X0_5lMP@Xx@q!E?|_%pd+vo&}TXp`%+Uo*W++eo6G2%${E5uA8N<a2-66nG-O2iB56yZw*Va`d2W5{2Z)f7nwO8mNz>nHBs6{2%T;=W8<qJkS0(SCg?Soo$6~Q77(DQA^<1q{Cs-O!b$$pO47VPP0P)4qQ(U$HMfRh6Ja$Es;+T`CMPV8nU*P!kh`WNs2{ho;0uc;G;*v8h!X5_<HUIQkCGpkvZ%0)Y$wywD<siTlBC2ucdvIm!$!Js`n3ys36W|Yw|sS8Mg!%NE>AtT6xv|*F~V|sbkkQK=cYfwP)3Z(Y9}oSNk-ZRQwi0aN4a1UBA4%0S+bzezi$v{;IYE_PQ4q#f64Bng@(r#wOdRBJ6uE>}6J{jg_o&&-*85adru`a9cvjFTocv-GWzkw$1$;9!e7~cj7(Dt#`md@}I3BbnJVQWX%p;CQrLl_GSQjCwYDNic!Wiqg~mX
H-zCa2oL}U>Nas+`9k=IlG}G$_2x1W(Dd2p^3QcjFM?xo7l0W07IwJLgKkDxL8^ex3wK-qdvDF_4pTPNpu;_*O6bDP^F!JQULA{fVJ9Y`K@^Q2EWzK|2~T{&DB7|j&efswja|0v{BIG~NI|yB-9x{9B7lSiRiYytqN_=v+GmBNx!vj^D%tux>{1F*Jgef++L@OF9LkiDyp2n0q}?Dt1j!Hy;f^DO!?-QNt{T`6msJTp%8d5n@;ydz_y^)F8(<v9QxrtOFsQYZSkrH&_0@X9Z`^f3yp);dsr0|vWmXhZMvb{CURny0KV!s#-a#~`EaG=_dUF}gA1(Ct)8LjSz37?sjqv}$XV~aMR(6Pei^N_lS^0@u#(wccNu_go@T^SF`*nS{OH_Q+rUud_lcmC6M0r-_oU%f&exTH;-r9U2s1!9X1N63)lK%wmSiDZbo_OE=1{g^X%fwJ4?+ha?%KE)9%nDRUZk4=aTCJE$R%5GC`+b;8g+y%{xhz|a
mD?{EMZz?t)|mO2*67{aw2F#l$kr0>3o0p#@t)hlOiU6wB*A8!0tvc#grjhNiprw$sP~n~&2S{8je=CL-*<-i+!nzYcuCQLr~)2ECbW#BfqX}QhvZtxewP;SQ>b2;r8!#Rc0wlTJ61(ppc>rNh@BjNtzg5Uil^`s&YT|zGvOCI3xp1TC`EoSB$vsW*8w<-HrRP`2==WRz1cwnR`EBb1WLT155qFaP0I)Y-(bv9<R5HdCxG#m8IiuenjonCWpZw|Ohv1%x{XG85nYu}lZ0OO$9w<ugR6Gzt2nYC77s#v)v~GPzPBuZ3O(eZ*x!Xc*lcH({4oLIO(l#)XFGLEl{3GfG}<hNS5siA8f{p#pAWpJPBc5U)?du_ZRVO$8Wx)<LV}bU+WBYMX!o<!g>}ZusXf?DwX0PPW7>p<2To0wmWi6_Ov_I??}KByt>3c_&loTA3`Bl2S0Fp=99oM&#pM1*BM&yn_3L=pP8MvaZL~g`*uCfD>wJEzq6{lQ
YMOd^eg}6@W{PbDg;-jRQ1w}y9#|QF4A04f<)$5k=)r$t9++ZRLb}1%EC1AMSSO_#6Ixw0*h+lYaiD#M2nSufrGa80Xu0pAI*LIah67dD@|HASnP&@blHXh6DjW|iZb)U<d&ikaiXM2{qZo;yPebXs6-0~f(YvmV)#vuiGpBLPRjVfYpHz*KV32w)_Kw8LdBUKTcK$ujJprLsERi6k5*Kh>IwEWINh#FzIi4IIb&c`<tfi=jt@o}JB~-uvt4Q%8KYFm{W;mr(urjh%bD-Y;kt5fk*-YkaTK<yKLPHv82Z0ppT5g=dx&btWT#@n)YBiI`5Ct(qsUeix48}gPG@BsF?JucG{T{jZh{n9lylZAw9dpgzW``$oJMP=>pJ!7Nzb%@TdslKzZ-|W`4LpJYJwLp*{9QEcTF>P1b|aFwG2}H_YSv%0RSE__(!l2vAEN>n6hMMDYpzSB4C4odcxN%@kPsckv1a?Ve1^LX#VG0)`UaX)O^+3j9DMog
{a`ktE2OwpvgdI9t?EN-X~Sf8nvHmy?k`&H8t$FzRhhUtgUWoYRBYZ`NO;N(&v<yG>NdY(#a$6qH(QR=&hKjskzbY`e!oOYxXvjgFuNHdgqhSZl{lJy`65+^<uhQs_nh0+FYcgaB*F>imFnoFX)YPJ#?#kTNfnjAFKB=xgq38F4Z!r<(ohg56DtXT$Vm1~0{J><XBo}_h@=!Lg53X}{yQ`NF9O?qRYI)aI!Dl%1{NHVTc6ke2}#CfXiwzE3Ry#Te#Iy_4nzvR6ZZP?%&PVfBcl3=>`<d)9&M0P68Nra8l&zq0fvcC@H3-gW3*qm1a!}|6ZV>(*AhgYt%q-zTxuk1Uu9K7B+*DP#DE3??SR`F7Vc7d(GiGyL5!rR&Jd&TLCwZpuW7$(?~xeL0W(&gP<@v>HaKgBw5c%5ZoU!MZ&Lh$c#RPcQ-@$e?BF=LfRby|SgRq{>?n>2k|W$O2HBPVqcYF=$kOmb(j})`7Wr)X5>05&L6Mxg{YSLq
(&tsbGlt*nPYcu{OIOqEBuT~*Mu0p>)7F4xNP4J}1XyVdg{qK_jIeZyZ^Se)?);HIwDEsAB?3@_UBdI4ax(joz;_l3JN)LYW)D0s)M8ErCNG0lJm4A`uJnFk{A6p<0I?A*TuaErfJNhykLTxfJ~&#8(0E9kB61`2tB>4<G?qO+I>mmXcN>7Fm;<2}8iV}e5P8;6n=Fcg25W~%nSh0@h;QT~7%Zff115iBwHi{jLw7C1iQOve8?dK=7~iIKfF~1Sojn%E8LCH?+{)xjq|c^aks3iGiJ8C|&9TbuXZdrIB2}TF&<aEA)KVqJ<Htr1ZFSFX6b*@<3_s7EUA}p;GOD%`G#p*n+1mBF5Sy^Y&oGHD483Id%}~l<_M~gc=2Y<aM*s_ci(^a*q>wLyesy3jEu2g-o0bv1Nq=SODC6wf&=bQY_4U>!t(Y@lJlaJu_7)o8lA^nl8^+7=oh#{&A`2kI4o<k0Yu3r@NQ*4hrJ?iNwCNkI&acaoZEtQ3
W_uDv8qPpo3BBT9eeex03i4>d?QVBd*EC;$=gj)Wk~4Bh!6SHoOZoJ)`Di;vy!g1=f_&?W0?#}pq2|eFivkMj<+aU$!Zpd!P0zfdwSNpSz@qp;&G#6q)Ci7#@u$Yfm&|E=RFu2~z;u(qd6mEehKj6zXXTm5pnkD4PiNm9Q<uFB`9exHb_sQH<vsLeVSCWOA-Tg*=POu3G5ZARSHw8+p06f$cQYFANL7w-=q?NJOehmt*Y~-Cb-Tft82hqBeLb@ePu*qTl+n42P~Mg}kE0VH{=M#0Yl6@rO}TuK&VU%2h{+rbx0+8hwIlnpjrb-S=+LClN97c$2@-K(lkgm}C<Hu8Rv4xb`fv`U$Wgt`FU?IhL7`|WPzK7bh?`frr@#W&JtIQ4+RGo)QM|6wT=af$6_sZX9L*Ay*6hfp67owI>%NnX_QHYSKiy4e8vb=%K=deZ=xIUZ%uJDL4ZGDx^{Q}`wM`)aevC@n^k$aM=^Om$19<3Pw-EItUY3UW
&sIU$WW#-tv~o|HHPNMCGbTnGa8NS@_k^$e^m4Gqjd)s4tp<|L1TOV@6%>7{*+fpXg6p+>9g%2j34nZ<)W>Tbk2C4JW;<&sXbcPde|T6<Cj2^NOXN{!U6=QcZ3@koGBpc9NW)<r|7yMW!3`lS5^<?ag@D&Hlj8Y@30!XuMV+Ur(qlmuKQ$n7adhc10O_R+*cJ-BX~`OO(>=IhH<Kt^^0P_o`BlsxP?I?%r*7O4A2b-*@Y)&D!lA(YdzFhm775?(pxusqbW%+Vv3AIo2uN=I1M;FIQ5pK&5Coi5+p^5aWa?^qf6$@xS!MmH^<7n$QI3F;XdLFi+`q9%^1#bOO`8=9ni3fiXjD>Ra3Bh?oiq%%xA?Aa&1n{Rhbt$U5yxD=Zx}^*fOnYx`44+$cb`0&O~eSax;A~0-OSkpg*|zOkz#nwb(^t3usqhrcPDwL?ZYr^@R%s_jOJ~TbuS`RT=6z}H!l%Z4r%71TyqGAkB77FE(qN-il$#i9752I
6J8HRdYNz4QkkPY?Q3~UTf*8dS<;q~#2Ea)cdIAbAshY9sLx~mVPlv}aLYi_ctgj09F#Lv2eaP%IAMwQclVtpbJ|YJ($7!_HuPb-3%OD6mT>b6X+Qp+Qi7UTg&ga`jlvNZfZ~nQfGY+GM=>NO<6f=?*5sPrJTF3sywvpqiuIZ7WX3O4sz%ZJmtt9X<OR-B!pVx=Z`$3sbhC9sjyEQ4KcO_GwsN=pO;z*3&j;PZe3J-I0ZhT#Vic6ZmUnO}A#vB*$WsI_FYe4W4CqxPv?NjixPNF^{rqtt=^DNuDRH5cyYs(;r-{hOK{;+ZJoz__E7kN|$z5Lw&VKU+J+S&Z8147df_@s8fv6Sb#>+xy(JPP`TH$sxFW^HR)KfbjS>ciimo6UWS_#IxrQ-)230MPAG2P>F$HhrvnH1Wa{+DWqq??2>py8$QVZE#>c#ctlUp8!$9v!tKwA3hj&{ls|#*kYHm=?J#z764xd+F6QQp<gNphcNAILGH;^3fHO
`0YH-7yRBBy90U&dRBk-Fia$*n<x!W{sk&2TuU9Y8=e}JrQ?L9TWI`%{<f{>oED1Q(nh0scjH`2UNIXC1QQ?C4U(93VD*LkbAyFt#vu*ZlX!;?-Es;#D0+Y4mfR4wcD<@a8IENhZ3A9K&S4Q&u3hhnX=oIb1LZc|7ZJt6A<~ufk?b@AqnZN>v=T)_`*?H!T%Mc51@nd#c|Wy@Cu{QZcXSl1oOySaZFD1rvy)x@dO6KfTzI@y8e>!e>tJEf9;~FMNA;l6z#vkZLfWGJZaCO5OEWhtc!6M9D`~OdzjcjC<;YZc_a1G_vvnCQ{^5W+M~El>9~uhJOF3sa<&G}|@^|YJg$KR1euJ_qY+?ohAQMEUUth)*B$p3Gf}E;kC88yz%v9l?ZDs`hA_bdyvx{ej64;uiIRt*-YK5w7&qVQ!9hL8u!&@4#RuC-r$4Ck-qPZi;*=meM5)^l<ejDazxmRFh{sKwq9w9o|ATzr|^qVaXrS$!N`Hl1)yv?f(
<Co^ojE#I@@zonH{VAiUN-(0{1gJ2m+v%CVb4vM`_t$<j3LY9w*?+;_RWy@~2U)(S@C@IFUb*!0>I!q2DecIYhTCQ%4yK`M+p0~3)^?4@jf3A(XV#KZ#ED^F4w|g`Fjre==yj}x6F`~J1TncD77<Bu;4(@!IOM>)_r`;tvpXmpko0GutCO*ZB<dTF3N1pC&uN&NdK;Gx7Qy9Li6dP4+Q0W`xM)fxjF2rU`bKh@6QD@5FY?`eBkV4wsSmFXmu$VGcCris!<6caG#Itybra9sZ7fLxD8Q$(rR=g3VYu?Ss9ILxV8PdiJ(3%m>3aA!ANQ4WWTM2QM~%%_g8x1R+pU;wZpP>U8wgDtnt$C&z!F=<1>awuOR%Zdp?gf-O18tKP{F`zt~}lwSrh^4jm$2D;#LwW;yW85GLyh>;h*GF9J`R~SH~33U8>OFPI+-mhdNl5OaLNvzTVwtcdqQtmS7?95>EVCn*wiTT1-#<oGFvuPX1j@O;F4+#C|1|
)fRf;qKY~(3@WnJ59CpRv^)k?qlf06fDh|zzUTIb7hX?xR%Btg7{HBmAyyZXn6Fo%MtN^`>TF30+@srU$eh&{bEonl=0=llKjRob!qS{F?tEr%mE+L+hbk1=LJhr=OVCnuyFdy_#usx%CXePg+uX2(W$)fD8?rQtn^XCEwD=5v3lr$3u!%oabqR(jWL279y=}_nYf8!IcgL}YJ*1b{r}dV%%K)j@>Z{BkH0u!k%2UF?JxAv13@nF&Yrn$Ucgx+%DCE?UQC`bhum$Pp?0jO)F_&>_mJh{JxX-m^3cuKrGe5q9$?zwvxn}QzZFp)8v7L5xa>=6b`p?cczv`6F0M4La!RS%(b0R+0a3)_{c=Ew2`(3xyuuYoYBUSyUY=yjRXWKa?QxMYCrw~K_^{9}nq|<JIQr>Dx*ant){Ht<SyFt5oRE4{`Q|ALFW>H_-LElIj0~O9({0HxLNlyMr?yCVn1k(mtcpvO(B1PBhT^t*LcLql^YMfYtA+}Sj
`R1`lxaJE~-)c?}hhg|i0v>OVj0S=jzF{Xqj?Yx`Ad<qlXV^MUZSk;zS@5e=vK$#LE2s>jJ%^F_et8_hm6pcS;+sQ)E&b4W(zg?5Jm<l4?6rm!=^c^E{%Lg*X!7{xP=68}r)FE37ym|d<l!xs%c7e+=&~1zY<g`i1YKUs;C4dtl4eO(rDTB}S&*^-pHfrU!#}}+yq2FJo3ukYf)+E6Cw{X2FB(DLKxlO96eEj)0pR?o{S08<+~F(=edN7$knj`8E~t{sqJ5kcEZ?wkba_Slh;<(Cquyz|1q>#TD0cH7BtQ-`DX+W_DuFx&?W+N139+olXUqu~m=yh81t2}LBChiF8J?;JZa0E)mARjda?yZsnA8mqYhJ8_-`u0;2%z^Xcj)SB(HfMG2ZSWc*67Xsrq(Tp11PYo;S*Q@*e&q9yN64(_O~V7H6eUSZLQR|!)GyE)Eg?ka0oPQk&@7rbL&<9?lg$LCRA^W*DyAUwRj$m9?dtLC)M0DSSMkn
28FDM|6hz|3}iMsUGM>Ve_eP;1|c`X!f$y;o4^}2rV!x1b=8|(1Q%|{$KmPw8HVl$2Z694&ZuD1xH{oA$4S_>d=_cCc}+>8N!%$BdZWUs9ge_<#U`Z2NXwcX%Sfq8t&4ZF_ByUC-v5|T`b&$#wRGw-0>B*RcM_(C!DsIf)1;RdK-4J6XQ|#{CVcl@0TJdnSwnNYB!B#FW?#I@SW)(T=CehW@|SFT*DF%Q=ktnG_^h0&u(6%)U;FAhr&15Cn76K%Nj|r*#@sIBd}IE*K;hr_<VnmmD3Q$*35MbcAOnq>V3%~+>AUiYL(SjE+WO%U7hs><3m*GHcJ%b)?+H#TkiT@~5j?dY<fZ4rWn|@)1LVZiiS4jx-OoNx+xMMeGy#7mY*b#xXW_78zvKLcRFS9yo{GYnFb`o|^}y#$;l=+g+p!H-$m^c8geD_}<Of!uGZ=4L`BovYJa6K{Y~$n=VlA0q97P0y?|>k)g&95+br)gincG`iko|~VOtxdH
4>y-ZB67E~b|0h&urTtX&5$9OALL7BzBnt99=4e*CPH+_01j+!eOW8k3F@io>wwOM^ZJ_7zX>eUhj)LuaU>8Hy82aA_I^z6##q3XR#Gjy9xmdkcixg|*!4gOM-sONQbk$PNHBq;#MiR+fk#&HJ%5{ZShbYr%Tsj{M59;h>YowZgl@Ea!Q(>ILR<`<k#PyJ4s$GJ=2tAQU2mM~eoVBd$LJajl1jdm9pauHhBSv|f2Zk5Rd9RW%Mm~eHxE8vFzr#-wBv};5l~+~=ZhN^wLlaxTlC_YfO}w2a$K|O*5O6>v86Vp35x`1XHX$SN5HUywCP28<}kHBm~bG`8NOB46rRYy@1ZlSNQ7xsexFHd<aoKZRG%&pLe{^<If8#YqUG;_lDJ^Lh;GNH6U!!$B1F=;1+CdnyOKd>TZicP8N*y&u~)JdnKih?Bt#l*24#-8n-9YyAHP7}dgGgebO2-`cLWf$2<M+tlLr9e`CiNpvJt>GV%TQs`g!yojT2`W
FQVSrCe*)BTD*iN=Y19cUo)3xFGx&%xjX|`4$)O|pCmLPxMumi$4TpLEj(bas7hY%*!)GBu%sZObg#6i7jN)=7zpa{Uw|mbGs|OeDDhtIOq~Rl6^|Dx)mz-+oc#o=_e#@_41_i*i&4sjuZl*0;ECMZ5Qb-Z%}ZiS0xTsODF9>qw$^baz`~gqu&i0&PpWSpgZ5=l)L2}|F%h9<$yfdtGM51RIJ4EtSB>Dx*C^pxo*8@R>q7Q<mQahfAY%t*%<9Hs3<9-O+bJwgj}qC3wWfcXvjEMoW?xVKoi(he<S_ImY=?Fk5Tq611PjdT!{m1a^Q(w9+=W^vt<(}{&+tTwJzF~(fy}_8e5vGB(mhVd#n*tER_;?!rf2O`(ASy2aM5d<DxI@3g5cL5xX`W-KYUsg;fdAZyOY7BIeizmo*|f$Jz%}DqzMAoR7w1%xI$zT8LC6O><Fkmz0jPChuow$7Ot59Ks3nwp*CzoEQ|z&Ez6SOpt@?m@-|<5vPtD6
WRj`kNTtKN^!=f=3@#&;j#oSyOpMf)?{PpVT0h5^7P(Xhz`1O2N4f+<L-gygXnP;lc=<NSw6X?G9zln5P(oF^zg|bVVT@EsGxJiFff=?FvhJNQ!VP&Ro`ldd2Nzwa@ndnHx*y0Lt~Vlp^M0X{QpebRRPcp^Y8z|CYGq6%2de+J`m8JWUYiZ}nbiE7vGXNwP`4z1DjL)i+l{5F3e!tv2e{8q{!?0cBBH8hi6j%%0$J2up8<fU4+?dP={T1_)f;EX2Kk6;LDC5w@-+}z36w<})nV6^L!&V9(t~Vy!xJ+^ffD!umRp#)@XlwSX%q!uE_)j(d4I}Y(v*YF$4(A*b1^i`V2%K=u2#&GhUx0oysY^TJ>u^7FdM6;4iBC_O{y{HL>-mNYp$>v@fK=MM5SFah^dDK3nr2l+Uwl6)17(Y+U2GVC_PI!67o=-UVF23^D{-hguT$dxoW0yDT4J8`#C2NaMJ2Ivau2RJ%FOj@E${_JtHF@*WNhdp_>NE
2hhzdxb2R%71o9XG}XW(PLlB3bIw!!76|})dgbMaim}p6A`Wn=gz+JndvT+!EavhE3{W@K4ciMatc^}%dS#E9NJz5?AD%w}zu$zBE?swjbR=X2B&%NOiSUhYwSW&^d7v_g@tQF7wfV<ye^m6Ec4W`=m{$R_^vb1gBoWt`u8Xj)ppZ%Mg-CHD!}^(fp@45o>9MT?CIv}#v(zTTM(IN8p*wY)SoTrndR#H9y$Ptc^Fc~k>YPZ_@sYH<bCk%g3NX;H0vm*JPl(i;{WP9k2K_x|kaeh`19H-{Kk`QF+@n)NH~8xf>mIUaY@C>&?7KjdOm$hXDs`4sn&mUkTj@JjUA7pxW4)Kz!YpjC&nzAw5h<p`El5`O6Vm%GUurEfzDFKJY4m7EShvqy6VPQf&g5YgA?9%GzzK!2bn))U?d?FSK!HMsi>f5fH8HpcTpDU+P)>!}O1`>+K2D?<T`S@;sKu*Leg7w!$V{h3|8Qu{RFrHN(DZ66=ULW-(!qJa
6y5T<@2yI`$}z;OL_t*?#wrv6!YSjo?I?Z3&?dIEAz13+Gjy!7QKg$|l0IJx>u2F`j~a6yb?n)a6yowACFQhY6fRSUH-ky5^j;sWHq>8SJa;!I_Xrl(;@|;jnGp50o@6Ch+FGKh24A^E#=>jJs5m1t@+>6)Hc0CYtVmAkS5PGHP2A6$+~U3HL5*G-=<><FGxA04*X!B?;y=Pq=l0PoohkUiW>2sZ9CPzL^n>$aeWp%Z?N=7cW&K&n$Yu}z^r&qnvrMjTBT1&6Vao-;<9R=`8oYdzin^0bHHFs;*`Xu^AK`>hcdLd|6C8!ILON&fUn)LAK%t~zBMp->EUZbqvbxqc1>xHW;~W$&e%!F94RwM>R%F73f04H|Ix+lPN}dQ}ad@yU9*IC)9FH%Jd2rcf3O98cHHMj$3)Tva6k*5Jofn_RMQQPXU$WQw%@jOt%_A&<Wuj~`rpM8FfOX%5w;<D-x5sa=JE`-gFOoq|_W$Yj7tp*t5fM+HctImf
zu0XGRA`LJ;xCu)(eJD_a$kziLmTHBsZMug^iSROR2kzLqT^Wn^|dO3MpnEh)7hiiIJtWCHI;{ffMMP!*H}NHRnW8efU(Z$2F}1KkRFS2Qk;O-UzNj{ql;U^GEz?*<F9K@jlL*cTG;{eY~k{Qhspk{@-_UK8SZ0sEoq#1X{{6J<7A6UmCF@r;aoY>MyK-|e@cq3D~t&)kW81JWy0{FaU8agNIvvC<a|0XOk2$Tk1;rBq3XgbI9~uAx{=>KQen4l<rFew(+<k>@e@{>3n(V_@tcUi|E8*0D0ziA(qLty5vJZE1!jC@^5Ucx3lt>VZLS2VmwROI#+4t9k7?YIpJdN|bAtzQ=V>07!SqeYa_`)ts@~g;Dar49#ZAziev-#`pvmc@+PmMjK${~0Hpx*VbA3K|<7fzdWv^A9S<N+z;60u&gLg~T$zp&demwV}5j(?=+irNU6A{*a7Cc#no4<sa1Pltv@UP<TR52&r8q=@3)$UoYX7DT=4<fd=
p@|#P7EVusIvhvmJ^9Xn;Y8pV0y@rR6F?*Cy<>FH-Nb{e2>|<79s4NemJnu7r(3m)2z_oG`=#`8xChO>+1N-9m2r&0sSlv>_ea_1HvGIx+3(G$eNU6(B1hWFiqX&i_g`HqhX&oSJbk;)PaG{7uSZ^zRPZEK0CT4@x1_3;dH;^IoI}j}Wai4z9pndN%OYeaUQCmjno~qNP1=O*YKglsWwU_?I*(<^$=ce-$-#cvsI+o0>nuf&M}g4@;zXOpdGRW<ShKXBj2v+HgOQM!;vhH%X67~}C=ouZzz|0<bSGoX^hx?)6SoaLQ6vyO$ndp!@=8T5QBvxQ{&V&oI%|kq&wpZlIpxiv((XUmRJ71>JR^Gt{n9Ak!0@@u&gKr>3`CjiEYbWfcBmaMxEm~Y?hwBjU$b_n+yj8?W6Y_n=-2vqvX>s3d*d?L$R(Q8Lj*d&?a2U3b$>3ye7TA}3dk(lTRy9wD8*aLN#9SU<<KiEXmEGI*(_2gdXHd10@15Y
h7&(O{3r?zdl5EWC{xPS)~>DQcA2B+Z7s`5pmi2;CNkh9h0E<P8x^Z&`z7F+WY=sU4(bj_9ufYi*2=lWdB~E8f;}o9=lA8dHv~$IoVT;sxV!C~r~GQr;Q0Aa;x(#VdT>+GmYri9KK!=0THV5xx%M<OU7M<&`4jR8bzo~oDk;iQ4BjA)u5*P(-&tr0fAY)Gq6S-E*)TbH)Xye9nY7y8gp*E*Us(znY{!xj?9IMHVZc|-i|7sQz?Al@nCMB;WlBvB+PWNHNcKy4INW=TJ+;mcn9(UPW9k#<f|RJ)lQv+NixpvI(`7O5A<8hN+YwtukCgpv&=#%}gDkffdudH&e^(B@{YQMRXh=e&7In=?f)~Lu!6iS`5@Hln$wp{e3IHX+&O^D7+C{!Cuu8b=kig@~r4e}DrJZucqo@(i7Sl!5?}hWl(g_hw$jz8IA}}c+e#<Nk2fx3DsfpvY;XSt(n7cANISRG?8#d*DtM@Dl+ic^tVs#Rz;(xdp0#Q<e
q0%dNDZw1GjP~yrjeiR2<q#_*8t>=r-+sR*bl5buld5UkYP%HzhGvpf*s*9;`S0JPk`8f5j1oT5!8>u&Vrt-=NL#7P=hjD%!>)4G+6zH|&DeU^)4LY61<v|Mb4Ty(p4Br*GZ-K|!QOAaC>fiQapG|vH~JkR3u~Y{g2oGbPFTgRcig;9To9QuEPY+z+nhkivA>D*$0UhnXgSz@(|CL&4jjb(92w@46?af$vuwGQB&bro_0U2lTb|cMw&pIjJV}0he@-;;*na0aQ^9vizciS~oUUwJo@b$&r?~{O^XkRAr+c+(ys+FXy8qz6s9<C^lZAdqIw6@-3)ncmy1NKNHhfb`)#b$QLl-fWk-cv;+{;7iAtcVS=RRtfzAu{iWI<AKPQT4wzYEXHgPG|BM|Z)*padFdDY@UH!0{RI>uSkw4VOB+-z#oEBjS5v^!(h-+!+lZBHGbO%zjnbtm6p{h+^SDs`$Os19yqAT903c`9iUUXD8Z;M54?;*=wZ@
U-M-7Vc-iZnxVASwDE_avK$BDV6n=SO6Q1#NFy5l(kt3p!iTU_aW!l&VeN+<*<T@6GK>d_@g$BqJqKX-`S!^F(x2_<Ln0*k@NNd}>=ol7Hq+-v72p{6hQL<QjM-O(!xoXIjDcK+AxEXc+E*KqkE@zKtF9&Q4@<vdn$|Xj<j0#WLbP9R@rO73J~BfKcZiJS!w-58vEe39ANG820fto0GoFTi^6b!+onbE^RHh3WDq5JgIZ&-PMH&6~M(o9Y^&W=_oTYR;5dh;It1f+3mg)jv%5l;h`pdU(t#X?FrYt3<e9it5{GK~8Ix>@9f?=y>1gln<4RWLNoVF8BEt>LB`JPv4G^cu_0*j0X5f8w0Mfy%SjQWWtWBEY3p-~!)=y_0803rUp^_FM>%~Ov6W1Y>f*{Q-X?woVo-f-v;T$E!QT{sqcl~X~O-E1&lwZl)<)wOnVasRMm99g#jzuY2kWy^tc+l-WgYpNDLMot7yDr2|1bXOIPs%$xXQ_c#8
2W&#ji96(||7nv`rpf%4jKw#T^36Kyzve~UBa#fm;H{jnGtf@(dN-juIj(rTQxc#FRJ4Vmfo3o{_skz8VoV-nqqXa?I#o7V?qw8ti!RTth8c&@Q_|L!QRmTd=CbUii*|SPBu5n#&49d>2;;|Sa(}pIL-)2)pmoY(14pOqCuSW<QKz&U@z?Oifa9??TD77%P1qr%sjRlPDwg7i{Hwa}WgCP~zPBY3uv!o9n(o%($gH!rgq|u~%A|Qf>TK7!Z~Ma(ZNpc6<Srd_6Z%$>b`p5=n00YAk9_zXXq%=(bM5jpsXYO8x^TyFWe50J>yV{%v&#EL-&KIDxzkMTqAo=$H9toab!Of+omJFq`!xi)Zyb+&eCkf&;E)#N)*K4wMhZ>2$lK|XsIRSUCp_JgGiG)(d8kfEN`UvK#r1DCZbgWZ`k;CjU}$ZLcQ>|<d9|-Hl<MVZ%j+x5)yUm1bepj)D&Uj+-R1XOs9^p(xJg)Z`3-0atV||Uy-#y_fa2HQ
7g**t8u^d@^HMk+jrG=JEubB4aB3g#bIxKmVs!%13qq8hQ?Lc7LlxF(3%_ZdqO^|J?oRB7=h;4Erh?6bA|j<U%*NVyY#GF0*wg{?tthA31jE(FzsDK-ddYEWJ)RViC|dZ@pWTBhlwp~LRGyuygI}(UFSZ3po&*nUq>Iu`^>CZ^>+qY$NtOmGR$K%=Cp!wD)>rB4UhaN88;}PlO^dtM`)7eA_NImIeUvH!_#Rq@d!zE3`~zzR1K|a^KG2T1VnDNf^I+E$B9hb!h>qOeI@jK0ux5prv|wdqfvwO^h)$+j$th54@|g9={;$M;tLv4}w&nq749kttb?~4EHrUtoSI-iaa%(Ke&)7k2QmE>w6A}<Da(ei^%$75GlB4TzVZ=?kPm#o}owcO{J$!<-xbJeB`@CpJRNd?4PZ61?1sx#2@OG;dS*-G2c5^ous1*OH8pyt+%~S>(NFrfy$wBccLypa0&`KQ+Drq8e@%!(E_4YP#?%lwjZ`k@HnvR8u
3*p>`%GbXH-s5FXDD!aJfDHU9l^^%=(w=$IaZ1(QW_eBCG-%za{STeiI9urD4p%Lay*Dp`Whh7X0dTj!1wiQ<=&}dt)9#ABPC_&a(g?{{Wy8PSap~QZDXA`V2<|jT4+n~-xD4Oju;*JDEI78QuRXpI2^obV97MCb=AbE-vXZbYo2Lw!YmZ4OC$1oT^m;0{p`By}RX+b3FB@fwi~$qL>nCwE<)ZG5k29Zy={;J>sg5kyAB%fS=8TviYBz55_Kf?K@Z26DpG#P!U}?m2C(dLI88W(3k-sG0@+T7Ns;ldU&*u+}xj3DF9h6l7z*I>grxWQS8&TuEUG|=7(&xoe4KbuIqg>sKP2e}UvuAKWa_`}Ii(l2t@lS<c;9;4F76(Zjxp!_I^yk&i7CqtqmU?Q%;&@yd5|S3acHij-%vD0XUmoj@SYTYmu#iPOZ1j3%ABeVWem;Gong*dhmkbfm7wGU~6W>(8dmA|UuXFuQjgVyy1qC|EX|e|ZT<xA=
G;$p5ftDPk*8N9jl^;k4n9Xi`I?zq>M4c=w;qwkq!r+Jdd66$5S6^GE@Y^*_E3|>S+4T*%IxoR=h~Abm0mec<eOP_z4{c~)^6(jdp6zcn548hrA;a*Wk0>3&F&P)_c@dfXz`}_z$5?i8TZHB={1L`c!m2OZde!bR>_NLozZF@c6=PGcIWTsZAJ2^dBroYYQx!qW&+{Hxircc>QzU^NkA#+}m15SewOYN+{U4(RB>o5qA+HQs$ET#G7JgdFe_Y{1M4*=w5n0N}^{c2<cpx?MiLv^>$*8ff%QnFIFwIE7eZOMdBo?fIs;HT^qwXK1#<|Uc;4S&S<8>5%t_KUVft9*!(&Ym>3{%fLd>9md8SFsl80>+0voyDQ=ZQmPloE4wmFmt$^F~A5rX!1j^bsiE8v*RMpC7s*e1i2V?O&SPBLL?!1p8y;>;Qt}&mOcy9R+852mAqJ34Q$HqPdh^oG-;R=(|urM00}cH%o}qyMYd48knmXR6bmmdBI+e
HRT?ufWjEmdW|zz#~eZwY%;UUzYjO)slW-iTXPJDi7Crrtk3R#LpGo%f98ly2l5rA_JqUT;GK1ozMLxAb%;)kDjJRL#v#pKS}<U^IQy(tS)4wU6<o-#-Y*@gm=Kh*wd%Gd+;Tb@{kP03_a?>1S_Ee}`xd+DF7H5BCIk&!95EI;L-hDFsFsEq2Q-~&{E(}TqT?Z1nzMtk!h3Lf3Es}cIts)eFOuZtf$9jf&JPHCCF1h;hdKrANVd2sc)r%iR&g`RY=y<A^RwvD<5++o|NgFEb7(}b>fykClvbh{^*7D@o5Z~5v+h`))}3InaG;dbZSw-$Yh7X4_*hb>N5n$$&BM2L_P^1jZOZC%P$|<YoEkJF90WqfkNSP@Kd#T{*yK^|*917@=^Pg+f4ryHpsBa|m*<OU=%>pUj@4X#zQ2+|Ar4gXv9A7TA>&t`aTPnKx6AT_Ulx(gP329%^P0y8!99>7EOtLPH)cR333H2D|I>tnT(LVc?buGJo)~~E
PvOH)ZCww=4@j%VI2I(w9xtpfiw5XPn2QI_z|-qN83AnMgwH8U?iS;Fn?Ibpbo7|giEj8~f%6oqX<G1JaWmYk8boCWw@>sm@&Iu67XixP4djjK_xOWs^45!xt9QvyeU!EMJ!tsV?sjXfBQrpC%WC1blkdQ$?^VCP4ESvb^f&I=wLQ(NRpNs3|H>|{n*^Xz`5>)UOhmi(*Bc@!t}q)rz$;tHjz#NJa6TlMoJV+jDc2jJN*f+KC&Rlyt21S3NVhZybTRLhaxGW!=eV;$t?~1y-Gu1O(Qd(>Z4(*Dsu0SCPQ^^f%YfXBr$Io^rl#jZ12Snfu-aG$DUc~0LE;qU0b*ksB=2=+t9VwDnbUv9WiCh-pUa$ER|V#ZZJu(GSLm+&&U?QDCI=HPZmeS~THF|CARlfIdg|kSoS8;Dx`o~Ou2rhKLRGybn{?Odp_>TKP{OTNs1+&<Q=7oj*Y<q_hpF_#*((^;?(g!_)2(eL{h)0!hF{1J4NlggYm+}S
2I8C97w!2Bk0fQ;5=t@HNI`E^frFu4rFbm>prDd$bI6`CwlDN9FKv9LtQMlz0=%o?V=JEP9An@-u&D`eV9a#`Xn#RW?i8jO<@p^Irqk~%O5Iib=34&s4dv_*=to;9OogqDdB1JOwk8Oh_rf)ro|V+Mv}f-1MEVFV7=Q4tfT^;VPc}B2ON?Kjw8eHr3l~2yWJiWfVenMSa#sZ(Pw_ZNs~6VHQMt)qGaOQPEl?G@WGeuu>?+1U9HvvuRHgOzSd-z~L>ik-N^+A1B)z&#N<LJH)T$lBnH7dQsTJ8`V9ihH<*dZP@XiwHinkiEBidgWIHvR3q4COy1<O$p7RJy%8#`$<l#CH3Tz7;vU$^IS^D@R#pW>LD6e~AigS#v?^)_{P^eQijt0SMTS7=fn?P#_>Ynafw?y8Cro;4PooaRhO7ycbUd999co%ll+0=)CYl$PBYfG*UzZM?lGGNCVssp_8#?#gz{<0#lk^c$~<%O*IZvS+WT>FiE8W+hv5
0~v%#4lSH+DECHemdBf4RHTA0jn1>7aMI*R^YpLv>*uRf3aQHq=yho&82C*EP06Cmfr2ViR$k_}40O`=n6kzPkqupA#9Jdy`RV;q4rVeL$4+@sJkY*%;LMGqRhgstO49NEW6wB|{aBse6H2M_6yJ1ypu+q13e8^h?Bxw$c|_L0^YvbO@dL_}`bZkm`qd5{Oz4X^syVeUXcjU3pU>M{7FDt=7FrqSqA6CrcO6S~!7@8vQ5uG~4L0R1evJ&5|2(J%RW{0CvbBO598lKgVvV?&>Ysx1lMhD672-c0<=>fSnacfvnX2y1!-`o%b*oN?S0gs3mFC1aL4xd9Q!8~_yh8xr%}!~T8hz7Y21)D3N@VvH5Mae$42^-j4>g{c6)(cu+i!^%ojsNJ`NqigglhF{IV{`?4=3KKz@06D>^h>Tr5*d18{rb>UHv>9mf=m)LG>Z|W1DZ1M@ZA1KfZ?zD!NEolzCucYq{QRej!D1?$E1ov4^Sx3$CYn<@VDR
=DB2RVYJ#Ba;y7nEs6i>QehZ*kd-<fx4hk=u6I4)S(N`An9xDJOX4)7vWWuMub=4ut?|Isv5+59mXM-&a6hBwE;z}Z3S__Wg0?7c5z}0vhxq-@?j$inaEETqS^#H4;u;nWJZ;gKq$)%(UbfO7Z`-;$$R=QV^Ak)=OF*vkT7ML_%J1$gn%^3LsqL4n!b|?$Me19fq!+jLN97|3ydY&o=;0LkZL>O)jU2yQ=tSmAHyvw4Ad}gyV=%iATd7MGEHLLsMR-Wv9Zafc*1>)WvicE^d%}&rgJlkGBIDFsjSC1kFyz<p4Xs_)cPp(4!x1>@wGB5=*D%~UM*{BTe2^Ak*8uh~L-4@PZRh^m{il_N)+hr;SIlbUqQnt5oOBg3h5DwC2uWF!Os4+FLKMTG`oodwL|!a8OntvoAA^=q^$&BSA=vUGYM1|~vLLbvP{sO<WEuD2dl;qaj`lY8lsU;QUkEfHW&D0toeOd*DeOJ6IPV&1y;tlg2&y8;wDq3s
TmIpE+UZmk{*0el^IFNkQ~9>nn)URsTcKJ@Q#!>IEM<hGSw(4nw#|R{<IG~LbX?@XDX3E5x}e=XP^~S*`I$4lsjL}tQVyvP^E3Cz+G=&`#LFxin$kmsR*SmBGzNsv#kRED##pwT@=LFfwI`%z;7)^3TN1d4!|>hAkqG9=8Nr_w)b_13rS^cF#bfQeKL@iv)a<QPPeHlEBkbJIS0VNIh7jU8p<#ndq+*AkECyk6rVEYb2W;prqJ-TdPlS6q<|y;CGWr^K49H8}6Ehx`GulznymygAcA&>M(ZSRZ*LM+2L~ACgk&h;oiv%~9CHrA9>g?2fG<%+qtSi^VWe4m^ydfgMWr){=htoE!yS|p+S^x8OkUWBurB(+FS9vQ1_wZ$U+{cVv$p&vo`1SCVn%J8Y#%wFCat`5VfTP@qFsrKLT_hX&gQ8Y3=$%>_y9NpIX|$tO=~KSLNrZO)vdi=t8aLqv=kq7K4lE>izIPD^Bd^E|74fRfzHIzWQ;z-O
-}{ntj}^B)e!>+Q0$ND>b!U?HGJB>uomNsQfAzkixSFzCJ^--q#}a<MZ`(w&Tki=W690Y&QVSsQ{7ehz`?J&hhr4Um<r94((*Wf-JWOf|v7DX;E+mxLy^4u`@T4Ey#Mo)B#-(DuEE;!$mti8ei~kf8Qllim-X4Tc?L1b#CwaFA_^Jk<D5q5R->ZM+km<m+`Y=I(V{kTbDxYX1a-4?5?v4wg5<#o6r!rwwaiprBkZN}(dQeCs4~6LEqD4}#46}8LK9Y^L)C#(My_f?8I2~z%%&<TJ%rn@oR+RD*!WJ%lcLi0KlKK8C&=i`IH^6E%<x8nh2#3DpHhB2n{-Sq~*9c8>E6Vn1_sl3dNU0gsdh;7ru@~M4t?<<OB!g{fUm9t^5?L263%P(19_RvcT0(7jhY*`3C5R$Z|4{HQ7a>NFVsI=!8mQn^`d<r!99pG}L_8~?Gp<RPBQt&|*NmM&0*{ZA7o#Hf;FvfcwH^50s3Zo2w>8Au9L-L5xc1E-
7z86nk#Q-{XBCglp-!N=Dox;?Bf3HUf<yrws*U_2Pp+_?^0o6O5&?1i8?juIvZ>vcmnqQZ?~XZ(;;N*0cy?6P)1S&+%h*jnBOfnY62X6-u~Km3EeMm?$^wHa|CxvKQnNRfT>Yjc$b48C{ozT<{^?>n(Ymk&#)sO`>(73y`gB(F*m)en)s^f4uw6V7$7$9=P&vGgW=KRlju)OLy*A{Q;dDmIiYu!YX`6H$p29K+2Vz+1QW+)5Am_%@$>HzS5oQ<qVvSPyms!ru%hE?4c(=_fAc_ETk(o#-XhT&Q#xnOhoKQ$k8HX%Rqebt=qdik!ei^OxLSZ{YuxA=mZJ)*Zro!#*V?)E45kV3s@=vTxzx-N)-pg*r!D+Cwi9w6Xjs0?#v+^7nHIl2oW4`U*5;e|B+xfY(CWVhc`YyPKx5b{w?Ln}~|7sG&Ab&N_f{d;2k4;n6zy4h?tJK~m9O=@xddv@+?Lm5M@O1L>KrYh*2cSDt44*n?amarc77-|r
uDmsp(K?&jb@<3a;>g$|WXW?rxK9!;MoNo0-19xOF1N?c1_>NOgsbdSBL`02_`=5$b|<Hk{$4MJs!fGgj)+EXLVA7GN`cRrX!b8>6BV5Z`&>CEiW`5JNM`%xo<9>>Py%A-DU-(pD?BJ_fZmYPb<51BqkMzs6VQ<h++-n211(3;AU%*PF`nC3T_ckvIeOE7K2ZXbu=g5N(51Sh(1mE+GWMz0zS59>0E9+^DF?Q3dMb53yy<<6Fq`XodZUjGPIT`D+t_wyTppYz4k_ai%RZwp0}1VmBhf-!;>lc(AVIe9N?|Uu-^YcLd8TfJH5hi>C}@!U+*<2~5__I<LdxrmKsTGW_yjngiB8_NVhq3Nv2W9;Eyb^R&PUGw^5MdCm)~xIW_3DH>(_ty=A;<GInYqlsiU2xU63J_rk%NZ@$teDjhO#Z7@s$-CiljqJo}L&_crI*^4O+Hyf+-do_mGMYeP%qRV5U|lEFR*I|-E)_864icaa_lmL{)Kp)8r3
CcmMl97^O<7m`^Sg<>5rXp9e)&nt$^M8IfP{-1`RufE5{`<6!lmp)cm<kMEiNYr5JV%$W}n*ztgX6T^4V_{EsN%?Qx+v|x3AnQZrd5u^%@eMqQN%Psf$TE~|#0|Z?2|YF<7Sxx=ejSS;IDu|Zer=^qd^Q}0nYacYWO<k8D1*L&uwX;Ew<_q?;cR8k(i$*^QT`N}k>>=>^+Q&xhpswEtCXiixb9??w;|LGUQkyM1Nbg*uc@$QHN`vQB$FRV?CDgbKm$S5|7WlzVAw673}da2|E7Q2f47ik)RT_JH~bI7O;KUM$tey%*gl`LO_0x7cM0@cI?W3ahv`Y!Pd(?ZY`SG`5dBNk`;*gJaw}q>teMBnk8$5+Uho8r#&A>ewIOzRx$Qz-{agHqW8gI|tj#cemqD*fv^O)+OS=H{A6H#Z68a=ay&kPpXND+g%SA7=-<N9IiU-L{K0C<N#UlVdqRF4dD-}jKc%=ik_)e4;L9$50E%fpNf38+lgxq;R
;PL^BxZD*9sd%yUO_C(m{NRvq^AQh<RB@%@hy={@=)Im1Jm0QUM>cV<)Pk76BQ%2qAku>3=&P_hfgT=WYTIx7&ZdZ0hE;U0W6ix|WMK+S_Pg|s^d^$Q9C}F)s2gU+M^C2%J=Bu%JY_gr^+p5xuRa_Qt#1%WPq@sh*=A!;00>rub1^rf`W_MZxCQoahPxHBXz)UJX*8~-bXp?7()TMc#hbY9rM8ZQ)yHqRIf(zqvfKp;`R?F;R=trTzB>ihiCS^*Z=Fo(RsgXcicgr}m}s;0pa&fJw9r|{2EWkB!_nM(x!KAH8IMA7y-uO*I)nm~DKiXT4xD#7Hn8G`dW24!VXsE1nB4utK`~d!0|V&qFjad!FC$34yNVJkMHclI62SF1;oF7?1LCjXn+*4|8^Dh{L08*EAE#(`I~THh@f>t{${=0EH8YAgSJ-yiI#LO9bF!lmuF->6srz;^?Fvctp2=Qoy{xJdjx5~+tbyK!&^_qkw_M%$A1qC%0ckII
)CiK!QJf2Ltlb5{iHKF|w4n@2y~N+KAVg#gzA#7D2vura2AGvq9sdm|yFk3;vJyN~W2N$q=%XJ#u<BO3u0iEvG_4M3-RXw5N*tnfUnzhsistAf51PKsU&uK#@+z>>5-0*3b;#y$ycj4hUzS{%QL=sNzPI#IBSt>Pv=((oZx^5Gzd~v5ODl3itjL3tn~We--u?D?xn1=1HR-}Z*&#3ou6Co>v(%2RTOU9ID!{BBH250<5VhUgR&yBH+j(c=-b|~z6f>F=?e&e!+6jWZX<IjL<>{Q57Ot$MZ%=kUuxm^D91|V&WEv3WitQwLGabR<&dPgeR&X_m$wx^q0zeUI8!e7cnoYx?!tKlmocBCthlh5PTcG;0EYU_n64N3zE$|GhCif(gs+l)YSlF9pxc$2RN<h;S2Zr@Jy&P1+T$r7pevLzs?Kn-^TW$s@yVa(0pm(Sth6X{NCmo3D_K3616;>)C1;1$(^qzH!O~_qu``2O7>Xg)OX2|fJ2iRC3
FrSt<^WcJtfWU|kR6V#tY~@{QoV%2&eIF;P;yZ7w^nj$5Hk_o;6c}XUN6)`$ce*4^)+Ut2qIYGs@b=4v;Ec04o5CRJg3OLS!ZxJ(SLBvHa*@4&Dlq|bg^B>;1ibi06i+})$}V2IAQfux`@7S(Px8c)a2%FsA{1KT_Q3qJ!~p6>Y1GE!(-EaotJbVx)GVoE!4OnjV&PNYXYHodx>Gn#d1`Z%7&q^PfxlljsZO@k#pWphS<B<j+Kz&THAqLgsa)Xb&o>ZzlNOcuHrvE~-Z}|3ZF*a{RD8{j%+^9UV8i=@9@Y4H=EQ;Baf7^;_}_pyrx?Vb^LSB(RGkTBqqLK;FNXn|l!ms$1ac4;hMNJB^RINzsV%%{10wuRj{#6WCII!IWn24z9s6D*8H<ORL3VAt>dp?&l*fAI9@?m7c^IybO~}p2-4}E>S~9{`uHw7+inxps%+2|knY{!$H1YCGqR-{Lv3VmZu*E$ku%~%6m!n=Wp@oyc$mp+O!>|ah
#VmhkJOZm=0Z3fX&#7=V?;Jf7!S8lTEY67$^5e*FYcycr*v5F}L*<*kpF|WUMLrss5~^mc7!&{QztbosbZHrjRTmbB3`&5d%~;tRbSSw17m&y^3*zG<eB=7L{*JsI?$7iW94_Q@bQ8vBu*-z}zI}dvtMfFEins>j`+8P*NNcJU>~;eF$Nfb$cT_Yu3sYbtoXz28<m%x|%fv6>nzf~|UnjNu&(x$f4@@QQFn`PMIQ+m<ZTxSgZ%nJXcn#JUVIC;dy1fkn$K#qat7o<<z@u>p<UaT95s}Z#8y1IimI5Hm7v^?M!j0S@8Ua}LWSiEeo^pOq{gk)Ja6!YFc#EkCt5LhY9HgU5`j<XQ)C6|m>r~T_E~bkY`kLZy&pUvW|Kif6v%Y2|g)*let4}o~7YpWD4m@@nx7?o0D@wr|^+Gg>*K$Iyz=a=4Qm)CP$e(yi7&Q17&%h_3oi_4Gg!=pusdAgZd7=WkWv&w#Nf2l=BMN1T^Y|7)_C~5dLVmkp
#~77q<6mPHRn|upQZY^X<nc-kaC$b;i{c7lj8tjPaKqA@jhtUA2?v~KrMa@IlW#oqW1})^hm6*!JK4nsc=QwtE_x9|M?rHVau8wT{pbx=;w;M~s(3e(6K5AzV^3tecz=q$e}1$jHGjN|r=P_JYOiMTIAbiwH!|%9%NI~^^x0fCeIA-gwcP&RkaIx!81(p`CbfrH4I!e4LV~T3j_;+NeKl{<;dhO{RWUZ}+g=Jn`^ZQLY8J+(O{NBv0K=K4K{Y=wvW6Jm(d54Xk*uF$fBbzYt9vbatq{+ETW#^9ZYDquu7*xz(5;cX=&;lHxvmIf8oka+4Q3Ezmm8Im4Qi^HB78ytv6`Rdsa>hMXX>nzr#FAK8ymEYepZxJj~|Fn(+gW}Y>7Ki*FfEn!dQ6Kyd*sD&qLAd-Xt_}mrnNX2|A@LmK%p)IfC;u0-nJ$HRQiiROzP{>Pb1kX`;S9%_;^yE>J>c{|wzi05q%4I=UaFA}ke`(bx@ZkdZr`zdPZ;
pB^(gVwKN_x7Q}}P`9CZ5_VgazkW|L?iea0rL`2H2;P##onxs28t4U`000"""
STATE = """
`cEt33jhEk1Z!(Ia^UbW9R`5P`>tBQgX_^70q)ZDn|7JSO+qzY*_P(M>oHtv3%Pm5W5c!ds+JQ@mq9WeEN60cGgH0TQ(DX=I#J0e5B8weDhaS3nS{rI^&^Mq+()`bpGSy&s9mO5bqbjwO~k>;JZXhB{f9+M$2sPY58!@v0Y~gz{$phqn}Bj-v*9-<-p0UCCC!zX^6V6ir;FQ}PG%aB5bTq->D2($8tS18UqD$$EFXDZoYt%T#`o_14|G4`)krE3NmQSSZ1!dy+c)<AL~gp|9M)(o@=TJpFTDEpiVDcQ?F9ANcuiFNihr*$L=A;DkUU!%J|xVVMO!(s;)eDbqW$r2>`L{c7`ih~se_D;ZRZR1_Myab;Qhnr)`nu1%<Yx{CY&51MLat*!-90eAl59hCg^oKj+l@WV$LVnGRscofdyIU11ElA24iuo{7hT{o%d`#M;Cug=iWhcHedfZorMKU1MRanpzf@x>p#V|#YEFvXR;BM`I?lnpkJj<
AbYHx|EpUEkI|#q><_k#L8iZ^W|YpV6)>nsV@9jb614>sM5FmG*G5s6TLuyKe;J!w1XiXAG#a#y5qO}UkC87|WAnt7cD~3ytKgFvnnsph3?`eBM|WW)eY;<_ch<^+=_;rVRDW3<tsX5$^<}E-`Llu>6Xe0$b%l=*1?n>`Ll0u#xy)FgqVx37z-sZ}jbg`ab}l!uy`8Hio~PF6)yBC2EO!bNd_2_#ot?$n=r!cwLK7pk^8Cpra+i<)DZDxbf_~SD->e0E*N3DNUwLTM&ZE-t7vJh69Z=%T&|ji6e67Lu{KdC^GTD7et|sHkKBBfkmK6^fyl@p=rvlvwu%-=!gT>;!WI~b2pjf04;B^BT$r!M~s7Sn){5vsa1CMZdmDoOmwNM*sPP~f60p=BVJiTYstuA7T@d#ZEAdGfRt?1e<-oFlhJ=rwdi;zUVUhgqg<>5+M+K-DE38*TbJeza85nBJo!?3ehrw>0;{-Y6+hEXcgQOOS5Bx(C_ryv6r
s&Mh6TXB(+aS{~-?d?#-S66ssbbiLe_vq_-!}I#73zlG7!V&L8>}~4uXe6fN*l;ILCP#e;TetCAu{$wmYYI>?X`}VlXje&PT5w^@(UPxfx=g`|*x@6Q88&S4cQ%OEuu6iiduC9bhq|oo!D~}WG+WQ4<+VZjf)~euX*trmldFWUcmWjp{$7Icl&sAIGA0W43WkQEO!mK*Blo>XHfMMJa>jE=Gb$>|V<_00{V9eX$T2glLsYi=@Luy^wVtj81xTbf1)j^NZcR#811JE}XrF#`(%P^WB4Y1Dk{7G%1WRg-)^&ZhtN`wQd~={zAe%EO2@KXvHHYSgPaG<2>CkqD9Ng<j2?VdN-23d@gL-SUM5F-Hf>*}Zt)7}@P7VfXZ!%rpH)TtON@NCc8EO2%Ku{6{Jj}zjri8|$IYsDZv_*h#bj!NIvv?JSar;q@3~Dy>XKX!lR3D=#qqm%)>H0-%21wN>@n!Qv9;$9UELt1F*QRrh9qN7@Fqhx_Nb>~Q
)v&$O=w^ieVWKSx**~H#DbbHoAm!%LVHCO(2S^QUHA4+Y&{gkz24#>Evu+I+Fb@g_wRdVTVV=6s8fK4nv7kJD%`W#4s7(J4TGLaOo$5So%i5S<I2$qN(A;2afRb#NHtmuD<oalTD$0Z=Ic5<Ufyz|N@5Lpjf+oLi$S3mgTZ!OjZRtq(IrWfV0i2J^N=eYOtYs{jD5|D#?=My?mCu3l=Nfz8=gAZ)iAO5VvbjfNJfylQu)tht>Y@?xw+isDB}IP}DeE=Q2ytuv+u?1WgBN?;Jw_*~rXRu{Yx>2woam(vn;iTF+g@7pO!uW|Rjit2=gQ^=_2X!T%BlTdH*^wFLuTy!@Bl^G0s_UO?wd290pQQ;IWS_6o+YoRhPPh0_X9xJr-MY%#QtZjD4-Or*R~FokvlG*iuIsF(CG*ddigRd%Fk6FVkA|dM$b}rC&!1`{$+VTJavUXF|axC3d^|E395mBGHrc$HQ?{xqQvmGyLKOw7!3?|+$M<!#Go~G
8cL*Y9bb*{<j*D64=p*JkSZ0vu_#>cJ2bTh7e4;Ql}*&8s;x%zI82eG`&Nj?0c|B>JqFz009FbFyb#nh`nFIzjN-tRv?>qaZ=77Phmx?A)Prr2)MEoB^ALa<Y&imQYbAgvXs{Uxe8(YEfWvU+l-a%c?kF8O)npPOvhi-{HRkb`hHs~18C>p~sUL#g`)FG$x!qt#g;Tr}^VT{jEfBP}8Rcf~QoyZKsD|x2qefujx@QVCC9s*3Zq;TxZ;TsTac>*8URXOPV#y`Mc}U5QWlHMtQdydqFM~VVC2AtL>+S`Q#X;vM?>c#e*TJZ_FZd5l>w30(imog<_A|*!d*;up7s%7WZdjVxq<8DMq<=juo+HS(sp7f%dKO}xDuQUTMs0y3z2*ckjesfRy1)sbPp%&d4U}lOwt9s~zE<f>__$(~YBNCf<r>UZlg>rxrP<JkRb@O21>E@me`HLWnGPeOs&}Ceq{`;30?tugu&rWK@6HfmlIDa&f@WXFMkF5v
J<{|)8$Z(+At&zq5;cLkZ9cY&_uqbZg8g99(r(+-gv%thQbJvn#ERR(-w3I3M^23`{}NssGjP(cdtxkG>Ck#paL53=Ea(}G!GR0H6+i-;yuY!it~!2SAIp}b_pk>z=aI4;5>DX_nrKXc{lt<Dk_}Q7VMi1wiqG50$3q)Omj*N+qQMJv1`lmLTU3nh?()SiCfyY)gSJpB)F++vfI?_tK;YNFPc?zWjiDELksk!1mItaUaVe1srJC(?Q!PtQB>~h>&JdU{EwO_YY~}A;n*t1|!2z@nog0I8?KT}NG#kx!!t?6yvUx@B``AC)&V|3fA+Ho_G)nJ~H(D|u@<PWVoWHb8eHv)dd9n+61KJe39f$)Uv&qKaNG#o=-d{=_?{H7v_c~g<Vh{KgSYSy$$$(hRCP?Zb5tlc21X)UNm2JW^SAeWs4&rxx@~4i7F)$mnLap7-cuK1)%IOFw$3n8pg##kBTpbL7a2Z~@jqGcz{3g>}@KK&tii7F9Q(^Fh
vZS#E9neYJhQMbPlH(SGDm%^XsEdyL&|{P&;C&+Pg`ksM9J>Z8;-_(`ey{uT{nrx?(n7EpXcf4SS>&#zpL-=ltV){Fb(?C_|1&#FvMEl%bL$XA__ZnhNt39$r^aC!2TSg=@<>lfqFcdbXcV4NfQxK#`LBJ6BQs{vcO@E3Q-H-66pZ-rl_}H*$|(x>18*$|DcXI#zCxYZ4^tO4*ML4GECOHGanvv26DBu9x@X-d$QlQvpGP8v2-kc3@DMSO%_McEJ23FPDV(S{4Y|*3xBYNpG5EA+Nn!A^eG?w1lL)4q@(C;z${bPYhu4GlTT)+BrR-r)<5`)cGL9z#ALBArb|ue=-l1L8KOslUaL?e>-L=$@;V?E;Ed0I`F*k)j%}@>jEIV)4l2C&m1(mtdw#{><OXfNEsL;Cq&BK@mRh6RZvDuw&k9}U6CsGg;^9i2x7Og)sW~$J+rw5#<Y#B@4Y6%1EG0OQo6s<$G4v?}0@_tZ|nD6Si6X|8mNc@xT
!LdN97fs2Nw=cN1b;v?{Fw}`SHo7;a+8UW%vjgzFn38pg()(Zu3H&Wyutr07&Y4D0>bNlxb{V8CWgSGc;DH81SW>h8@NaJyTwqy1djk|vf+Ns~f*p(*)z95>rJ`_QMBzm@(}b=Xl4ZKMmJu()Tn*1<azAKHaMez%{fM%w>Xp@12^x(7B<@2gTd0ZsmFTmES-<nLK<aU6e>dE28}HGLuR1=H=LdLTw%px{DMDS1uWx!woE79O9{^w{Xv=A?w8PuayEW^KsQD>~XpDgPM2_}sSE<lr*a<GTTtflJB)Ew=p{5FY=#_;MhrdIryo=4!v{EQnmuSv(aUui)KLtLdV3D(1q-J=@ywYKd%>Zk_u~-b)y`7%8gjOUmJv5CFlg<|ugH}CHf8z|s!fx|Y3TNM76O*6S0+-P+lrDl?y+ajNp%-T%lW+)`ukKW-?i%6jq+G#-l>s0U7xE1+%l?TfAx|$SgD}Ewv9P0Rh-Bk$gBxlEwC@pzs~$shHUlvb
ffTSt`OK27)}vA76mR{nKTFeS-j`%lmfAdnf@=aGPh|1M5O7B{P}&J_(y{(_SpaBYwOc$J*aB5$Dv#o$PKJ#5en+~X@3hS^*k<yTc8}{EtiwP2&9IFX%!17YRPi9%xs5<;j9hQ?cy^VkD-8VuOJ#Ybe+pc%+C(AE?@Kjcg>AcoIFMPN-4tAx;p-eOG2Dt#<+a}6))ISp=$ao~>;nY$sV3+C%pG|?5Hr67V5W$MW^2yExXddeZ}jZomG^&Go9Fle(Iy#FrA{SG8z`<qGZp}S`=G}1#UIPufavUlk{?Tqi!KBMNY^6;v#nN2)&v|fa&4%-mTLQqc`dnuUx9*@%v%acb(O?}Zz9i@0`?Gu19Ceww?!<|voHQH3Y4a=&`6I8eL8sQHtVN!X!l~u*;7oC=lLR^<cE#1aP~)4H+0ZWRy>pdUNr09wHmy=c$Al#B0I~lt;C~=eU5q)cEaZ%Swud|F0wjK9tYPCEwPIJqI!`$rTU+wv+u61)(HHd
m=+5h{abwJV98BR%RPd)NOvgOfE;j-*mypH5XX~#AHrv|?$&6o*-;umKz7ZZRknO8(w0&&db)cI@-yY4u20LeT(oFng??X_fY)!A04xehEgqB0x~soVLCTZjub*<)v0u#C>Pvh_G1unqlD7hYcVAznT_fKli8m`jC|Afi3H!m-H9mQA(=M)C^<O%toqYy86g7mP+F@F-WZ`|tDk|^?8Utf*{hXuXDH~>;*MHm24;ESdpgmD;3gOu?m8r=neDP>+-jq)gwiLMzG*9b3+TJMm_W}YNifk-KMe6?J_|#_fQ(W$-Ke6dX8<Y`=njj`~B3nW|llHk+C09Hl6wNC!XU<v?44y4a7YPL~XsK6Rp&}mrBllCS6U3udd&$?n1C%17cR8ZF!GcS}U<Md0YVqqH_m@fWyJ1o47=IU++9V5|fvH?b$r?*;RjiF`koF;Tfnsf0QsGvhT{SR6z#H?E{z3!CK}!54mN!r?SuLS#^!yg#kPZ=Jn^T5r$*>vZ
cp2bXCH6090L=7*mUT%9-v`s=uH(oQpZW*ZAZ~>+-p63VeBYVVHC#PH{+600xPZ}UJHxLG&ZxtP2o>Diwn#VR&bb>LgQdEhbUGp@r`n<yV*aZVYClUFXb<OZ|B&;Rt&{4?bhS~4PP@b7;13dBEBy3F<M$TK8EHfGSIOYb3fO_8x9neea23XomkOP2s_ejxzRCdA{_L0a0zrK=)|VawYd#T+irswTD2^i*XL2dx<4&w?VqofegEHnFrwUC6bDoD>(l-AD1fKm;m4Q{2Vq=$p?Y`Mm;KAgq%^Ejc@;dfrP;vA5QYx%~^MjkwQhE|=0#=}*^pRW~@^W%Wy^s;DX4R7kN&cBU_Td^Wk^=S9c$DEsF3sw>!q|Hi#(gyScZBg)2a{yI+fe$2LQEX)(E5HhDWke$1jdy7Ar(WRhH6x$BRge|_ZSILheh)3mp`j?(U`Nj@q$S06M77F*y};}q#}{?lOA5SR!F7}V$hn1lXX7q3H}QhpWY9{l&#Df
4$aT#DfX1PtJ_B^7Ny3O)Wfn6w;cT<Z~@!P*ZZUaO$WsQql!BUQxc>#sL^CCuA#((a3-02OD&e!3q8Jdp_~GE;G{u-jLTe*$#TDFk5-fCI)k)rnL$F0O3z5Xy7d#o)d97N4o<|1T<fVwmA-HkTL{MKq#3?m$#3}jcY|t+-2Jf+7#%_^{&I_t5CTuX#>?0qseM^{%ks|rWz3Dw4E|*>9Vz<+L({?|?|~r{EtkWRTU!7UKwv@<;?wDUHB=<%l_R`ZquzGxs^-#V)?Y+VXT`zVj}-vlWqWr=$^Qfp(QL3hca%@i(2vNJFYzFf$U7%c{Xm3C^Y&{ml^an_$5M?+a_r5Z$J{nPO9nf)61bmfXi0rX4w@2V^n-VH0@YVb5^LP`z%E#$dA`22D*RK23<)Yi!rQnFp>6X4(XRDto&&h7DMk0Q<Ms0-<3It0RBxo=;)TyYPd$M~@Rqpxd+;Y2W1Gc5-%*L2#yVfa5_#{{S<kc80zKNy6x@}*Br{O6
!$99y<^Mi81Rg+DzX_+Z`M$BmT5E$#-j?rSaC5j9UcT=#YIr~{7C@R4TUvUMltumAwf%-jB5GyA(-*0rnIj<tGb^eN(DvYH+%Ym<K|gM~rb+mf>dbkhaSm`F17}A6S`iYIms#fky+9B{ta0Rva#t=>vVXk?I9RRbAeN<Q62C1B!~K@S0IfB~UU30CUvx(?q&8@$BCf|e%>c#i+!K3xv+lLLT0XA2wq&&hTs{5NpBtq!2kmyezCw9F0hlzIZ%ej|Iz2)A@M{P6{5pY$)Y>eWrMrP*gmCZ2Ry^mbVZck`JQ6$Gdyi1Vdupr+n)!+L38CbZv=n#5k24R|*<4QLzRT2#FQl_jAI8K4aB7M~EplSQTpk?EQGaVznI~0aU%Ol&JkWSfsV4^)?AplbvOZG|t~rJ0Xv8lW{VFzbixGAA)Ea~(f8>%~8GptzeRIbt9+6hu_N9s)BT>K4|2FnCn)>7{?iE9qBJa=`fVfG;V2%odE^tKx7x-TaR?#Td
@~ajAVQgHoJ1JS_LEwDhTC;#$)K=(zzXDaRv$=Mx#AD7tW7t^1fJJs&K7ioMmTn*C`;5bcsh>n+q2TYZXLCBJDT^2{sLB13=+`H-nfu~RieughiU??yW(Gdauc*^}A_-8PA%x^XTS1!`r<zIeuY^csRtZvx%bw9X3dSW(mMGQl#hTbNTd)S1=k9X8lsICd7Uj)Zgvg>4ogh<AsBJLJu>Z(J0F1LJry@hFU({(Xbm$fb&*w%OU@72a#))y#!3lkN*>-;%moDCa--{JPVIsVovtcMF^gth)W2Te)D{dG(l`tCBoscf%w*Bi-)>!M?txkv=+hauljpQ(~j~B(Gx;oNL;q7uc91n=K`W1Ds&i}t%)6+Qwnt<hWFWSgKu}o@fQ}gbl=GEzzb*2=3t4G%BgDF^y)9mgU^idw!m0As7f|57@cO4@MJq-M$mB3n#<{6s{50e}EdZ*%1&Gm|r9$3o^-Hx0li2aMx(VQNT7GEC*?>{p$C~;P?cP~%q
>6xh$R20Mg!+9T0lEQdbDt`WhuST;OVClK;eTnusu1K&(K(L0SYhDO9(SrhiW@RiIs`Smy=Q5re{;wF&M{wKZq0g+ZrLw$yi5t}T$;h?fI1U%vV%Xic3QrVXuMl7AvjVhRYGkZWM?qQ)y7CRLzUYqEBG}NO)bE@ME*z~x=hkLEiBuG5_OwOVT+hR$3F6_;*@zm^LW+W<`GhzgAWM!p&m+bYhZcTIzi80Qqn+3qYSv7k4BWJ03S8f{v*!G-y8<Y$?t{UcglX=^+>?fll=kB(yuig@=0>X*5L`}4Ra)Nt1dRHV(h}9Ui+^m%5s^hNoGQCLFuk}VAc(rx`BC|(4n3pLL76;rmH`nM0^D_kNQxL<&M^;SX;Q0Re8I}qP4rw~buY=>>s>7+UZGx?kQ@jFPs(XuIu@@GfsO||P?n3${cYjn60Ms;+zjXRt^265Qx6-);7J%EV_yFnfX804{noYop)5;-vIJZ>Yennu(?2R{WQK<J$FYfWIZsc*
(Y88R4u=#>MK3)2HkHoo1IHfrVbig+AE~-oL#{M@UFb>D?2-4yGfeqkg)~knBMWZVp3KaG{2PYSvcHfCUXHj&B#xHH+R6CaIc;&vnIY-x;491WuMsln)%B_uZ+F%<@qM5bPGi;;?0j2>q3cdm{(8@0ly@Q)!k-@au|I{5Oj)!D+kg^G%0`wbf<Q0il930?VC-3&efXYHdUi;(fi2#LV^Tnpw0fL(TJ6%F=1vpK8JlA)87UzKgGQ*f(d@t%E5i18Bj^Wp;E=6Uuv_{Px`Sco8dZQ=hGyY0MYkLYkD_!YCCp3)`#fr?Dhop{Wh2Z#!v?0S^)q9qG9iV!47p7#T3P}JiD7(Pe{T8upGkP*`?rBEbwtiW?ks;si@yg&so3)U?$U9>mjc___kkkP<EjxKW%NSWwe@%t*6M_y$Gh-{iZ6=SV(BImm(Q>4Wd$THpX>AF`jpgk#!`4ssv=97`PETLbb7tsKSJ8GWD9$Xn@FOOj+UWfz041t9E`&Z
6{85N*Dm8pRYUX^H%l%iBr;w=h$#=;_wUcJSl7_<N<I|wUEg_!kxlDEa+^@d{6a(}AY8@CO8gGAL+tJ#zf1^EZ>snSI(U2sMek8(xr_YY;G29~s`*L(*HR=VR6;Cpo4!YQfd0MqNlx@3Bn^VnfO5N>LP9FUBL8CEnap!KkGEH^uNdE{F!Ie-wrFu+Ka4XnC~CEusgmyt+ZqwlFsp-Ui;9|7JY4;agJEb|&xHOxtxo~l_S7XP3>+NRIQlY@cKMTzp2o0oavfI|4}lz$SF>>V+R5bJq}}#li2(LkT6Nn=j1xZB8E!Y&uvGkx$e4RYksfp%KhfBV6EADsKw{D<om1&?@O9XNELe_)kS&W{t47;Q1?9eqkbw0Oiov0AB*QwwVTaPK!)VziJ%hhLyW9f=Y>)o<@rN2)rCSRDJ{nn*KFCtJ{&n)7QrRR!qUqSGRWne;LyX-=Qw%gpwwtD89n)A3FyN~M-PH`Ne{d<aq`-follF=086FgvMG=0p
`LA`qYKTypq?!ynGi+SOk-AMwd|(tP0P2lC6&yAl>9pbs<BJ|}sYLD?>b4wxeR1Ni1V0l~uGq7igyuU32dUF_MiCOb7&k@Dr7uUaKguH|hFqlIeev37Y&u0-cg;M*(x^fkJUci7O*N+|VZHW2kQuW?Shk0IxU!v+Ec(Oq@)4N=bsCGaQjFu4+=9~Wr*yDpp0)A@N?i1tM1cKwhf?_KDpt?78G%&NbzDs*H&9!V7!7%&latax*QO_g)KH}`<KkNS@jd)}=s>TxJHR1p7jo;FzR%i=P<}dBUN(PNHPd*h4|N%>LkBqOXlsthXC#s9dpdz(GG&AefCdO_se*Z7c;$A+x)$P+$-h#W9Tbm}C&YvAH4YjGQK6PYb$QX>`lf)5b<KA?E!_2^hf&yI;VWakG!U&gE)JbNM0ghADAVEmCX(9@$X6HrCnfuueAHTT{kwGW3avlPt;g;7zp~sY9nchcOycM89r@J=e@|i_{0SNcGQ#wQwykxQO7vkx
y8W>c{erKqB9em8W}qiN2plBnl{8?gadI7lfRM}7z1-kkaLW>W<BMMiElT9#ouZpqtyWdEKF2Ns!vMZQ!n=DV#`^n8+kZ!LLM0{_7uihj9wQ-P%w}E(Z2m?|PpLxOStqD+@-&_)du61`Ol>7MM5vAa4~o6K^HKRzNf+p6-&WGD&Q@4rfO8Nkx4!P7qfIFVr6txQm`wC){dflFJtjK6=k0<hFc`J<i{dDWu*FRH9ADQDPm)$;mtcsBUdcF>mO>3nNDaFM_jWZQ=Hbv5c5nNF39Y)PSA`MV%aBaN!C(0oI~hUF)4k6k>F<!oiYGeaOin$eIP&ttg#eNhJ18|4ThE|9l+UFyfi(M|ynwZnUk?h!%tL0OwIK_7#%l}Md~;G{;w(XuG-m-ErcwzMue-Iz?k*SsD6A9RtoK7CY{5FzwFXCk6*?p{&Kklg<WC+@)QuslV29k3O-HYro$F^y9$9{mv2ztc6+X=pl&9Hk>F;Hk8J^tNVC|;TqhM~m
--O`^KeOJgGR_QO{(J&=OA2O_qK`N=E~-1zPs+_AB)o|g3#0`0aW^Dx@_gYo>vEo=8`u0!1@~7fiRk1MQTD}5MX~aP#z=*vc1Q$Jd9K_%LTFd<rcLsm0eR45aZ0+B?HnGpgEFaAK#EORN*v-qZ)jCxqV|m9fHNa0`K6n%&Z;m>FbTjguWTPL4oDdoq8*81nzWn+hww^SjxnmQ1dIk+^JU%n>J#0*#>}%8O)eIJ`5*9P4@hxikd&B(o0^1K+urgFC_AvmqdPsmT&@ARxms|hX7Fo`d-;Rq;NZSc?gv!=8@cosy~H*$af1)3pTj16J(*A+r~YDU9W35@i5S5jWB)`U0%*@4REbPJ6CMFzC^U;PYj-2W%#BqQ-`7X3tgZ85wGg-Fjq8Fl=<R@B81vc9^Y{IvTEK!Jxzl~IYlSa-(V7T+gyjYc)STFaW(RYHT+W!<H-up7_;`!7NmrjA!Sy)S>vx7;Y{XHM6JuKz+J$rxa&jsX-RslYC&Kfh
{z6&U1jVa#A_^?0K-aDnY=RCUmnj`QYE--gbhtC*1eVk!>KN9$yKGraU{`r7HIHIc(O7{&6$Rq5`Se(c2lxbw^cKkmGl3#40=ahurzD*6OSssYV%jTD0Wta`=ul@eOBqA)lMy`FYstD$IWgodW%DsuRD=WbIwWG~JFZUm#;YFi(Ms6l{8w~nJgy5Bed-v%aqwq?71M~ElP0d^^?O~k8wvrxc$iMmSh5Cp*s2#)n+zqYv>)uJ&HkLavmlZzHg?RIJH0aENd~Kd16Av?^vjZYKm<w5&dwHn;=nj+PzV@p=cF|B!1)m`9cFZwm3rKI(p-u1i0t@T|3d>jjkZ!4e(ij<J@?B4p2t4O|MSr-R-?*V1R>@znlZwGvWt0&5wN;>JMsEjf>#C|ruNm1996ce8ikW|HXC3BK(eF9qOvwV37DwWiREuHT*C;wLe6F@Sxk$HPYQHAGUe(qahAlB76Oixh!~c($^Xk`K@4$Cn3jxU@%u-i=7ic(X-qIY
P(vS`X}X>=E*W1^&dA~GXi1S556A<+V>3A62lPf+sx^FSg`&w#P`ryi2hTWQs%)EFsa--R<*x}T$DsBK5)z4(GtHx)hOVwX(aYsmeTR5xh%^SzrXsttucE*piXVt|l!X!$0`2U9yDRe0K)1hD&>s<O)~=OONdqMvezn-Tf#Q7$ht1M0ANLA<WY#LbXoW-HJGQ-~n}I9SHLz~0jZX{6mNf%86C2ZjSgh)IT-bjOi=3vBbzr&b?yl})J0)hY84ffYanZto)v)oS8{fB~9m}m&U7RfLjq5N_1QlTPa##C~S~I;#COsz5q@`}4hj*vJ4pKnTa_B{__*p-{=;R-#8ykCsaMfkWQM(mJ29<{Tl(wGVGBO#}`kESWv50qufwzD{PS$RoFPciR<BkED(JOM+Bo+dRH4MTf`9bEJRzteVBw}-w=E4ep5p*er0I{k~5KCs6e2okrz=lj2U`YFg`&=+T&VCd_iwngt?$8n-ChTt7OK=g5q&4h+Iz#rg
K45y!HFs>K?1(o=O1mCrkmRgxLW(}_tuiJ@5=&ErSp77;_{5Prbrp>L>$$Ua*M$T~;jXt-j+^Z<e@a^eL2v8;S@W}Kn{6lJU}4%2ewdIbn*84T2P!&wW5hI<dano}4tJ2)iRX%?9_!Q41-1ntEa$!(?U`tS78caHGWaH7L}HzmXBGq)bhwqwUGCs=fh|;5?UR5jRTBbTmK8WX3Pq;YR5%ROnHI(HiPisO=d^`dDEhVCw~&N<M7CIMMD852UThK!u}YRx*8yLnA48lI^^>=O?kx_$3rt%EN>&bwEd=ofmn{yYBl25;mxY&8Wfd}tJT<b+SN?BggyWSwHpXcpzeO>w%j`+t>L5YsSjH}BF{8_e=B=lPR;psJyry$m1bf7h7a*(g%!dT^{HP`CM#Fc#hGXgNjck+rDS<L-X{jO^+nX+cIBm%*u064$lmbrnb$PU^|BmbzhBS<3Pl)>@akC<!@Y6TOj*;U@Lu(>vJXhrkc_)rBV{x9wcYdF&
mtXij8HfoZW3Zi_UoxzrOiMA{x~XEVT^QY;`6C-6-Gl8`FhUSJ!oX_McP=1q^yEuU-gdNYmK-UjB+r7W01O`uxQ3<|psR21<SDM8{eI^j!BL)liQ>G+LmT?d{YfMcegg2`IKacg+x;5B)IsEUY|FPa4`<zF<;vaWyz)jfe`*>Q10EUt)oNQ2%ln-Y+;2(pH?As}svI)irzt}HS4`>(k5X;QS{;Jvh*cb$!=cPS41&Wr{KJey`H0)Vi3vQoLEH`#7b{-N5sv;(9znR{8>F5zjL}5EGzu@<0QB_`9zd0uveB$AuUShz@{Dz(Ntd`Q)X2RFHlKKu92>E9V@C;F1~;%Vx)5Dgd{vRbm_{)o<1mc7erV4A(dVo-9eTpQH@I~{e6(<5ft&qpB_pQnXQBz1NVPY&`yun^NMNj{K;<rJ6Ti83t!~IDfnaMmkm?Go0XHI^(UmrSZIG^^-(m?v;lQ|lc&o`y9u~_{%*{#zmD;iUH2Wwiyh6c1D<2$h
#H&D|J#=YWZ^SrW;F24!Eh8Q0Tyqm3as-q5D|IXc7GB}rpEB{4461%`#!GK9T6m`Fv15)prSLCD79nic3Kam2i=HQn=d|~DkY#g_^KZIOGj7R_(Z+i+b4i8uZcvQKG#c1I%DB7I3a`_`l|$TAEi|jI^kVKqMq*%T(I|iZp|qgRD{q3SV=*6(aim<4H^!mp|DatNXcLnUQ4Mxq?d6&O$w9XVC!Q^;a%;zdbFg*{SH7$8TmM_M%FB`M79t*p)_vVc`bb}oaI##l5f?J(S$8}Z?kl2H+w;SL@o{;hUZ2pLZb1SH_^2ePX_zQ5YVphi^#KtOvrz}V8$WJ8)tKDU!EOw1P}`|MPGyvA<h4KfBEg-<-5xl*dGrvI46dNx>7NhIdT5T17;!@qv7o7Io(E_%(p;V_5zrtaxNnR4IQqjNVn=sU*RxnC`+;$rDMJTcA{teVIh6l@fzg{?UhfI|^G_+YP5jW*YejJNCKqah3~^ZC#>+O!(#}M)*}u{B
#fP%u&ot=KnwVzg#x|n(TM=2@BS6Kg^4~LD(8iA=uMIB`1gDglfg+)ynBS!L(JHxQp|y4Rf+x(&UQ~XqelgJ+k^F{3fr@Wv$07h4ms>|yXpOH~-^bf%FlahH5*yDbhe5JYqVL8AcG~RwOJn~XY4Y?1G4fHE<rV`wM$vuD*$O;L)g2*WYE^uwkJRZCVH-pa$oB-|j**qubUu3@PnLOEK|z5Q6n)dh{&f1|GZ&uOd$*xr?PKnXJk1q20(E$nAtp?BPY~N7XRNg_hzSoaxAD_Gtm6nME;_)*YN+++$6$d36~u17@M+&d0YQ6~_ZmpH*9&CQJr#ouDbr*3@(<0703NIA^(@=`ul;6=J0#x-10==%9Ev~Vs@uGd=xv3s-ZL##p!=sKm;=~ha`})P_Nr49q&L|7r|Un0ytxf|GzJ@)t_(MAgAM9pvNlZ%r%8Nr@+fxmoLOvddHWP@ZBr7C6FgBBPJ7YH#WbcC*!Tsu-b+IhhiB@cWnXd3yLHSt
`|N7a9>tmkWrAP9VmDnHndazA1?+pbZx<H2RATMltJq_ek0<-CTpJklhw`Wtytqi*KTifvJo$<VLjqop+UxE!4K&{+C;&580zpL?EPw`~I`iYJpn(6I*=h$EsSVP1%gA1nZ-MxMjuVZB4<Gg*nL5?km;=5+A+~pokP4R`Mcw5xKVZ&{`^iM?wl^6b%*P1C7AO|DvCltGFX>)X%^tv->u&Y<9%h)iRenA~vHlzpllFVm<(AXuP?2lba0xYjIhm2$(75~t-))X`5g)N~{{hp)+6P$JjSPg#_7|C)kgFOY6@$1d_4DS|;WT8xrr41$STzvVnbt4xWB89<x<N&%uL-N$iI6URNb!kzV7(0<0gUL4FJGVjsW#yEPwMf7!1DwU3M(OBp!lFVbib1c_NU38Iy8CS_`{g7_|~Y#BpFiR^5N#~rq_;ru1cYj<#^dkA|G<=b)g+2T5dJ0^3Bo1dVmnz`L8Z7=|3;)4$v7Cm&BIJkQ<t^NntJCr_aXg
pu?<6hDDP(R3_QV?7zWf`RQxh|1ySxNqqG5c&^CC(B$oWS0*PKe4asD1eXD60T_TF`6l?l#1J}{*7ny${2U<+2jX+;nwVH9y2Cdl14yXdX@9Y=ARm~BofUwWLrh?rM|y1ztF_F~6+^4u$koU5HI~yQgJWVZgxLOO)W;m<#%PHoc*La{&H)KIrj;1cQ_i<7^g3dp^Ig^BA2xViByCx}DP3!Od%Amyu6a%PDLi8bI-xlS7=?D4+nEA^aaID79>3sz_OwJZpEHWoazxhfF5sa6qyOwL#vl;+J3s0i>Q7eKcz)HC4`&4N4v&m(OYf&n&I4!Q9;f9d*J&jd&u6I6wD+BHPk!KX6?2iEFcXO`fo7iRe;zovneuJNgcFtv9DWj!hzvqoB>L7L-+#&&hvGVe{inx5&3>^H|0IsoRwgdRXjLleWV?u!W=ZJgw5+_kFwXdcGv1a9V{nUuF4!YVKg&al6|caf`}!g}W;GxKeta}F&5|G-(b9dD_Ns5*
vXXe4J^}uxe!bM)8loHO0GG_NlSgtWx=VTwI@kT;a<M;#SmnjTE{R{uNV(&xXK#Sr7gJHdM)C2->3Bfu?-eR(wT-oX#YJ9X51i7DkoHIr<lhnbP4_(&if<{0`|Oj;&V}|%_$-)SnkD086z4InK^RO__~WUPkh8=C{~K}9kqePnGH=dk>?#j4^>RaJl6f#b`hG#Do@RFI3$(o){a%nLYjUjepk&5Q_{c$n6^M{k47lYg9$-yv)Kz0;)DnLj??K8eQRcYCBaEg)a(P*Q{SPt~c;iMN4_kr-BqwkVN+l!;(2g&@$h1jF+NbaY@lD+5GWJ&LZyhDce8l#~`V59_&L%X(D}B+<n_a8VN)&{tg*`$7BZcqEV}NiQHU9%a*Am*N05ZcXhVBEiE>Jg5u^RQmi<_*swij_9m>(8lEjncF?Fcdov`9dl^U-ToCAV<lhXV=?FgC+)cFbyZBV87vtK_Y~S;SeffG^cD`Kn6Pe?>|W|7+a!i+4MK#b^%I
Q1#1qtTICj!UBM}BA?1tl9gc5g_owKzVT%k<PRNGwJq0^K1;YWlf)@)P8J?$%IWV=mI1WRwsZ0*fojV9v4&Tz!L0-dv1Qpc#d7)C-t7j6tPiy8cA1lE?4MeAD~KZAEB7Gyb#IZjSfzjWZ>`$08~PEFiEQFIP{=+b0)j8>tpcD4izns|jGbLO#q>CM{Ct$Ae_2>-87$KQ+s@HK$oI2M13`P=PBGYD)cakXcSlAKv)Z=4dPr=BupA2B0{p9i9nhqa=%lYC)ZWZer09!djKp{<LC9pJ5+CJx>EHIJI&QGbOmP1anQmSd1@*MOkH{}8jBH>pmN`@N^UjZP;Xb+85AMifmr4w|cepb`K;k!4ZNsMyvApGy<bFqa%_kTlvlibMKD0R`NUGZGxPQhMw`d>}yj}LnZN5t&ka9JW_Q$7+g@Y+CIaUMcsi4ZdfkXZflCASb>7qsJ9H)mdYR7^`i$ie<-Fmx@mj`;)*}@ZR_kX!wT^#Pe_5I<pKgN|D
B^cB-kobq%{a((p<-~xWJF?vTCyHpc0FYe|+=WZPLfySCg{__m#$_cNrUg4KV{|PpC5>f3Ra@;SgNIeO{AS5*IKRaL`#{A26eMEL7Zw-~Ats2DLl3=aZMs7A?wgN=76V6!_@LUGaty6WVrWQLO%h)h2980A%4(pz-N)@(;#ueN)tGtP8|PQ?@aui74}Q;^03kOJ%345G?`|-sr#R~%`#A0wSQM)scMD$=cLpb9Y^Ph&?76Dv$Q-cER58cRTYrD>yG+Crq&)-kzN&Hs4q8n3@VU4!SZ+UE7(5Eat^;%<7!G!fYh|>7+Yd<~`k46l)uC-Mk&8?rua56h-elb(g)FsK$K}CjXTQMd;ZXn2V(jpHUSac0-#hc#tWeA64kx;a0_XGfgiLNW@rV3tGc%9L_32|+gS?-G4jaXkQ?4f$zxBt@@mYIEPSCf(K;S9!Fi($(02=K#?ynZxJZ{aMC9%Bp;e_uEwJwuF+;UyMvAzXKkOl=C$nHO2&|X0d
5ty+Y)fNY%kXujCwW7}sO!UNF8`gzj{Su+=xge{XZOLmWT%@K>zB$(`|1%e!mk>}P9Y+*vSfXHe-#$#qTLP>Mg5`ZAUvBq`Uv^;SbFJby3~{9?Y<E)9;#}N(kd5an-!+JQFV@9#tcmbP*})=JLjA(Az3oqbZ`A}Nq$r$;I@D+vyxll-ks+|md{XdI|J-OhL0u)0+a0FDK|Y$iRP!)ykEbg4j9h&;mwhruW%)0MTw72U{o~K<hEE5pCZ3rzQ=sTa^jR(P{hTditDB)Tb(yFNo0Q#^FIRrD6L6sT=e-wfwqxs$eF-pA<MlnUXyv~%1_0tB%+}cvym~nvXoS~gY<<C;q8|8@1!_W_jy=WT0+m#!DbAa=+aldVG3WaTwy{p*qF;Vr!R@Ks|KU|=W$m?oSSu@znyiIFP@Ke3D^M7q>^s6nK!hRM>A!NhZ$xHN_H_G3I!g7`=SuPZ+k3O8Xy-tH%CJ-%;d|o+r=`T2QxCzj{G)60ON?;piio>;
RLW+0$l|TB`~0etKnJLC^&60m>88B3QzN=0d(#%aWIa?9!Ads7=07oQ8yFWTT2jH9Cv{B)t9~(`VFRYeE>~q=-4bD-1*vXdSMMCFAlqlK*FQO8E}`6HHreL`EJi}!=mg=sLq>v0wAn#_U>L196X!eOn%#M-ysSo;m@uc@WN58b!tYJyFHZqQ7(A0T`LySBj>|l3|5}$jt@T!ekkS>X;ASFXGFZ|zD+t3ZDR^F>)<gxJMnX`EPS81i6n!?@#<Lt3DLSW;v!fRzy>VY%dgx66CM$}H{0rqfM$_wRyl2~FZ~6R`vOIn6h(>6Zys&UfELvD0hMlq3Hf^8-DOoks9W(=g2I0R7xCh!<gAy;RBI(>+I$f~VsqBK%g8YD^;M@o=g&D9?7G*0d8omAtmL+5Z0`t6SJ~ZSTq_9%AX%+LIL||!2rMW(59$!<ZZzr`GV<Vz}JxF~n;4V+F^cn#*^qanp;D!%1<;rY*f!FTDp0=WHsDB%Q+_>ox4XBgS
Mw(Y9a;q)wza$N={ONo%!l}^b2ny;oKu1o>PA}LFoO&JTJ$V6-1WN0gKsxa=?e7s`dk+~-U@7Xu?VKrR_nEM$qOp-!E8nnKnrF+uUB;z{`=WC+-SDMXEHG%2|5<vsKJ=Sg7L-#)^uUWLp&5i6rHl+0d|JAcA(nYMu9^Ex(T<A@?59WNHYlQ8^bJV(m~jX}jC_wWxUe316=zj56HOPl3)?j&-dQ=<y~i~)y{&ej9ayJLmL<!wS&(^jkACd^e?x8OAp<ZNhGzVR1~;WflS(>|e#>Gp8O95zuQCwm;21asO(Nm_5slp8zBf>VL!2x<s1aTX6>77q8@B*AX-658#9PY#471YkVhHsup4AVQdx_)?oN(3>S&ZFuwGZyTI@D6Op>Re8crHgW27Tr~&RSdOep_{xmCzYZ70er%{n=xAXe?(WRV;Rym4WSv&u!;WDq$)>`!FoNfJb&(bbU|P_cFW0(0X8g&qsZNO^<~^6}lH^yWR!*^~kJKsEz%C
6u}u+2B3{5$7zFH^O2km;7C^>A8a%+pN1Gd{%J&wpWf{z9E^PC&K5gELCP_3E?Vt50UNDZ6AQl%;zA_P%7{aqjL_5v)%ej9KDR7Ihc?}ICM@wIjUzq4M|oD0V~luhjWHrka@g#?y3~63YLYP_urq`t(;>+==DTJp-j^ZW1)Dn9UJKw_G8DCC=Tn=u^b!og>a!67Y4e-l5o2nx#I>NYpfs3uK4}u`mzbDQe3tqSX3b<iejRmpeI|2TjK814^)|3aCD*Z-i2^|9;kfgHe2ob;%SK#dwN>!xhsd@M&z{DseFoVLHv1?nu4MVP*OdF%Et9*4y{0eYu!7Ot;gO<Kzfk9mN~6?1m|8QC7zXr_>{YP++|Bd*<7L%;qp$!|dTx-O3Vr$kl_blxMZ51Neq%(x9h4W3&;IZ|gt&Y4@K<`n#~5OTHa6BF*Oa9wdO_5a@Em@P24KtLLRYfA%%Fg&I)|C+X6XCrl+y<WsULKNN*0)OObGL&%Z<7=??s)t
x17x6-i<J-)hJYuAp2hdlH_l`-M7f}oxJBD4AJodHh)`Xwtx{>S@u@4w0U19xUrkt+VATiTssrMFDkxU3_tMy$b9<2$CqXoEC?YY`1U@JlXofLR8E^Qyw)!L`gY4J>fS*6ot{uSxGLy=1E|7Du#`)O=iZeWfsehp_nm!Uk5{!y>k+PRs5MjtOmkL~>xpV8v<xlF)+1G^`62G`y;KeM$&l}Cq3OkIVYX9Ir3tyYheLL5%a-0W@7iORm2i;nd*Se+R>uvJm=e<ba;wj=7$<S0;W!;>%LCy`=RKh-3f97V=5fGG{+@P^XcUxZcP#_60MA@*TA=*5sn4LEp!22pd&_T-2)JVcXs{(fUQ2UN_BdB1IO+CNQuq0A#bNUh!N0Al^Ezof!svDZBoz%}5>04Cz}9$#sQBb}7N)sy^mT_p{c=#2V3B!r{^dgMALMLY4!Ets#bf)|avGkcwP~~D*&O--fd61}nSv@OhDJehFLaDC(I*b6=~SaEu0YAy
^T4KTf)dg4wNu)?X1smVht_>z%+H<Gcg3bH5ET8AV5?@`o4W;?b=@6*RR{t}n0Y;hnX2Pk{e<(KN9kw>pqON8vwaTk^(6C9o1A5Dj^|m7b3}xDUpNP%E=<usd&}da8xZHWqCE@W0j3eP>_S1~%lUHnV&tlDPRFz!cilC6BHs`{6`M_!LZAxY3dX)JRkvQ@o?nyz$K?Hbb;gd+$jzlMd5jgo5y>7(g{BU7a*8=*5BY;fDA$yYy=s79QcMkEp6!FKNM|}$BP;oTX4|czN*=WhO=l0f4nrV3l4&m)xFqCqe$U~`$x~jjJtpY_t!<gb6v~dD{L8Mc#|WAO#aVs$z@~R86@{-jNr(NeG%#T}enF5jgR=ShQ18RRad}v<ZaFkcVTQUGN-eAIDswYr<0N&u7vJZO2jiKT(mT<{b43m0LIfunCfw_@<s-4Y9E<35%c0rp^xr6cGMO!Nji19I2N#g|Jy4#eQ%mA@(I(lO{|85oa7us~CD%QE7oGJ=
8nXYqW|Pv;X)~I?C8eTs4PIqZ-b%m%-Iv5ipYuR}|544Gct<z5YaqY5x%*ktMtA30h>)J(>S&4-A7P}>#Yt=`aVrz)(d^#+9VX9<zkZwkF)sHpBt|6Y;<%k3r4dI@Y)<<GfzO-}^cwu_GTG~!yf~nwNkOs`Itczp!QerC<oqPptRsfHSdrE@zl^d_cOHZ~>Pw-j0+cbLw<<a|QsSw43<$)ugo6)mtXN>@L{sKQ*aksuAQ1V4TsE4AXE)1JSgckq(j%cm@phlw!uguF^fs1xGx?dMWkXTCRM+7q89=rQ!}c4&9B&|i#~xg^;v2va2r<Jlw6}0P<*UjtcKA|7LCgfuYt8h$H}kI!XHCWU$X(3BeCo|$B5+dZJP5RURHAX>?Kn8VVxrRg*x+No6TO3VD&wYKr`)CmvYIe(G0^Jd{>_x;5Ro9iH^*a;hfLj8q_7Phx<ov3%Q=cFiix}PTEo*#MSYLu1K^nfIPWMd?(WTZiArMlC&X+!NZSaS
rJXCU`n5!5T+`Am;v-wL1q;yM07ujW$Eyw6xnv=WI$+W6jXMe;Y9W990mA6-P#R7E$dpc4)_XD@AB-{AV8t%O^6rzZOHN1*aQb{x2qgVj!rG_(W*K=|%`uGU)hAjyZ8gJrO2<)9{Ng1We$GP<nX8}CYw!%pN$TY*Ay@kq%xTuf&TRJz4J}ow#CO%q%p8|pib^C<o_o93(j{&4f$O~U6A*q47Ra-s7Y)dZVb#FxRsyu|#-Y+@SX#+*EFX#xX<suwz8FMf&MBLD#)&i@U5`(`FC`wf3pI<J<)qVT?6qI|4W~!x<se|PE;8$pdKP-$Um>N|p!NX$KO0f?sm+(c=*X?#it~dNm!|#7yvn7c=RolXw0&@+_8SCGiOVdnAv*Ofod$P4Z~|0?)uOv@yIt17g|R%b%l^VwcD|M52ADMotjwp5)?s85$cTy`pt%&uNqCXQaqiOptjU6bgBPfS-DTAcVNR?rWq@sS)=9>P$yFdH#!TQYW7qVzQtDjv
Yip^`vxV!*Yn~?|W%@l#EF`^>bMW8^f*6?eP_2;?OE9i@!`7BviJ>tam3cu?)CqADNdaHG-%7_VUMJF-(nsA`8g0(1`&QB?<e=L{Q^`~_6mjzCO7f9U0fk8xixStK(F2&#$^*ldC@9%~+08g^glz=%xFoW#R=Tc)pY~bXK#6${uV5}Wf3}MEgHds_2B$z18U6-Sy5`PESfPrNZ5WkNHxAfwA7iPV(@kr^_g`7y;A4zO;8PXJ=U<l%O#t}k69?oWZaK!bwWKns%{DsiQR+re*NR-hi;^}WW`gVn1MMwJpK)s?FOjG-rPAQV#oO0mY|VK{+!BUk=<5k!j0=GM(QS{8jdggm8vsV?Hr!iHJD%mPv>+$2)R7xNCf^pLadPf75DvWWHz5n2|7FkUNi;Q>w>`!2WzX#orR2o)?=7q;=D7xUCwa1jGFC)C9o7=JOA$AHWc-Ja!BUf5>r^Yf%<R@EL*|2rB;PjtZDU?&QuJEmRro)<_feQ@V4qRL
XP^|;tZ@;4BYZ@L?N@Ur?-pwOH+MlOCso?O((`XuTA7&}aEemu&k<x{|8DY;_?pL6wR|?4gZ$VwZ%UaEA7{yp@xQg(h}07xG`Qja_@q8IpqBow+SJ8g@V{KG#CFxI4s)B$h>-3QJ1?Vk(~F0XxQGUK_w+cCY~){Z`2?0C;rM3tNpRvTA?I{&cLS-=<I)a6Lbj*cu}&#rD;kRZ*2kNU$adM6vVnooSCXqb%z3da-M=E}+K_Cc(FHJvuRB+|6C08X2(w<pJdS@%)T^_vq7wWsdqf2?{7yb;DQU*qd6Q+MOM7N&$Ghsu&6rRtri?7bbiSZeUx0T9Zd=eozwep36<nYB_dS6%mxB51Lc(lxxHIo%bngB5*v)SDxLI+Lar2x_{O8c#TCI~pNZI+E!FIrc(`@j1Y3SMKsFATa2IzuXGWdv;qi~^DEu+dm%73oPbks@#G80^oRGBp%E<**MczLF`N*;IFLpob7dTE49SgJ1tm!q9n9!*$OF$5R_
5wO{M%F&{uF54St6a|MHME0cu3Pn@6{mMKz(&jDRUV>;6Dlm-a8V`uPzwpdPWDo%Yd<M6;Zy$v<serKyBxDuY`G;GwUaZ$%eL~PT6Y&6zH|16C$wPw4iZ9Y_IX*;w>EE1X!So=(KeuPJsBO;mOsH^9a|y^}O=(q!iA|j}OX`wQ^7T+NIX%t$*x5WU5QL5u!7A4;!o+w`a^E36ahS(K;{~zFT+y^J2v~zip6{nf#jpY`UiTRZdV$vN8f}9oTI844TU>8y{G4wx7R>g%)bDJIb$&c6!#i{5O_}T!?Xujax-ND?a|6&S9$fgd<e0R=o%bn$EYze@?X5jU97$2*bvu}6Eeii~KZi<cN{7EiAfE`znvCViroOZh)5j>HI3=rKz}`kKh&_ZpSR9Fk6VE=BM~FdX!kCrrk*@xDx{8Udk7m7oM(ldEz_RH|%CHe-dD__pK!YDH@1AnsERs;nWro2*P&gSKNI^#9?!Z)jyRa!1^Ko#c=zln(uIb=_
_D8m6P+gQbe?y)F0tsT-Bc<sTy!(`kf_wiZ1>~FY(p8y70d_a=d#VQIfMG<uJl~*iVgN!{R-c%sv+$c8GD)3d8pJ4s<FDV)>|Y<`KAitBY}adb6$sRrh3EMVvG4y<s*&@t&{ul%@XsfUeOVPrRU69I0VSWQ+LtsPtq%Y1-s8t((M{lg(%?<NLVuEabIkF9&lZ%Y6Ww_Ihd`71R@LUAs5R^Isz_LWd%$Hz>qE%odFt{p-}z@N>~I6Sl2XO21Od7NS9JaH^nZ`ok-WU<aXvF)BlSd8=aD$HPt!2B5}LS+bA!x5?L>%YLjd+tc<BArG6MyXCwpq94MDETg!~0rQ&gK7T3ch5SCzYJxJQS6cZeE8-8E_|RwvTrQkmbgBcjnQHViDX_rQXeR4~y%2%hBGD4c1FGyxf0w|&8BNe4zvYs#De-$jMBlA`;$yY1*4QwYuJbs6nAD*rWtE0Prr=wB>vq&&6Z#3kklD$d>PBKk%$)ms4b0;)SvO=rml
gRD$km#ia@)I*qm|BhAYlo=KK<pZfn*0>n9>Z;)=&eTFtY4NXEH6<rmkULH7hOwt*CMqaho$;Dm`%c>-tXiOx?OsHee^1)bpXab;UTsaVcM#jz5$|yr#=ZwSZr9C&2_u09;gd+>|Aq5*;T)6|jnYJ@a{fL#j+)@i*W_sB)*CL4E-6IUj66Rg%HD+Ad#>vv_sObdZ2z}T%gGWU$RZGB<G6}APhe@#53j!j*0>eH(c)(Wl_c#M*?!KlCm7?sNuGn$fw8ZM>>XTubGV0zWRVb2LZ9?D`jei45v+*Nt2A8Y^EJ#DzkC_FJb+=8rhle$^*&eebq}QumT+Q=&=u=uh9|_?FxaD+oTi%VMm{LGy(e<;@+F+;gyB$xhe|xzh07aJ%VEW@m~q4GQSS^CbdnIWeX$6eTAcp6jRi$!cLE``zYY_d+Aws=(n6k92lhuS=dn6|F36jVEOrv8Ytvn}HIUcDK;oa8Z0!Op5hB}%o&@~#OL(35!;nWMawRtW
)Y`G}T_DK`LaaFbXwdeTc3SiT8jy<y3=}c<tlnn(1*QlwH1r)(RL$B;rdbrICKUX;ilqEz>enOxaT@dcL6+-lNXBP_d80N{lu#1>4u(C+#qtV;G&c3_x#)nc2FStqn3r*B6Jho3kYhWoYwR2||JOu!#bv**z@8}E+YpF7gUy0FAz@}5)WFo>*BKpAc{#yYo(*q$8$v_hkJC4B|Jek#>=>KIDE{+dDYVR<6m=ZD{s6jKVl7AhpG7It#s|FTi8RyvNE+^#OKTKn10o@Ew2@!JU64w#msn18QU^&$Gue5Du{fJ}5Xwfg0|vke<u>b7K+3^3iJMph-0E_mY1Tk)nq$)IRYkJC@H5ApE~;@*!C0D|ZS=fbd?V1p8q$IhgIp1#<%svilxtshc6HZmo3-DFex$vwmI6rb4X0kpQzJk*Xd*%hoCX66hC7}8Yc_lr`KJ7zGtTuIE95xLcC427hTY|mkj@^tBV7KELRdm=ddAC&c*YeBa`HKzRuHq2
P8EDi49@o3@5%o+jr|5#SjUIS;%tYq?@XY;B@5NctYI5EicOYxh6O)sI+U3;LFaecSEmOHl354@{^yului6D@>$lXnkp&K=vyNf4pE?M%5k8$VTs8^qH@rt_UL<7{DnJvQTnHGt_9w{+h{0bGHSvNSb*V#cqTSL-j%R9-R3YDMHpE;wY6bn>Te`&ICh=|B$%%c%_-OzZ=~-d;0g!kX#$M`EjUy-w8{Jv>B7)xW&;A8<0H<kwylZ#Apma1c_xeB&CnGJm6$~{BT*rtG3rip05k{F3G#mkJB4z1}zHwI@@bF)ZQsQALl5{Jg0}vzrKplTGPRnCk=)>f`Lp@FmmM&*Sl$ZSoDtJtf7X;g~POrfXxOXT-77Yb(B)q!Z{tCehCu-;La5Qu2Ufk3D$Zf*Xgy7b`4E&}$m4X`DY)?{WxhrLFZc0(*lTrOX9}`RS5qBIJXB}Iea?E8T+b4>B<CX1lpw=!187e#3Nt}raDFuGNe|-7|1_QFfuj2)Y
{}{wBN1U8*mo;LJ;tj;j0IC*YV<ieS!gi##o8PJFMy))`wA}frC8R^v>0WZ?>WfT!uq1hIMY<dccDKp$v_DszrkoL66wSPJrtY#^C|eT)-O`r(yKc8P3UmDHWk}C{OXn<*3%y1uDvCm{`~0a(R&8CRO1i>-u(m~<qd<v!UDb&z|G~~9Ujd_L?4-QKJet))^8k8}zW6kJyax-88WTc$>$1I<tAONlWp-byf2MWxIf_a_q~tYVZz_AWE0ka~-BK*x+_l<ca*vR0_jY+4(lgwy7~@|e!z&{Ay}d&*KPv~xY-GE=liw$bj>#qv7dn*19L^&kjvKP%6>nUU&WTA%Pf8>EPgG*mW2dd=)W_xS9kL!vI2+cCG*ibKODCeso~eO1&0k)V^ICj%uPyUpbuonEAGQWUNNu2ZF}b%&9I1xh`lAq=&L5L@ImyHzeC5>zabT=yPIuf5`_oEjGN8m@KY5&w3~<OCkZ=cLahwAGrt|tX%~$tCV*9}g?s)!X
pHGQQ8d+CD1@ScI+V`lgtf3}|sDTe3urA#_uf>gzT8DYUe=AIr90%d^v)QT2$meue<sw{87h5}}Wm8##Y!GGLMrAfA+g!RXeoE(4`x^CA#h#<u@tl|QLX=LF%nIR$>;4)IGWbB>D*c$j^i>et5W)Qx`_m0PLgqRW%Z)S`-CZ!LQ6`asd^c;-v=;vSBLnG+;rU0t9mQ8D2M_B>)ZQD45Uh)94-zLedJPt1vWawmGhMkTK*s-}_$o7Rv9O0S^=vUrL*QqhvKI$t%ai|>75?PVf48hQxac!ftVBO&p#G#0F&pcIf;w4=9(q!!x{zu7;jg{`4#z*k)7ATvLWwsp_Yy29YlqBdTSPQl{1dC;0f-?UT0h$A#T|seCBv51<jSq%d9+5YcP)@~Xg)&MH`5!Mbc68N%h3!xAmTCmhqytdofnqJAsMPY`!|N|2yT9{;ds1vmyW2`9#Q@O9Rmv-5E*>Aeq10Oeulu>i027HKaG3B;Sq9pU)#v4ELzJp
T*=m;Z0#ZXLHDgq^$#dZNKC^Ij93pKZL$#1TuHuua8<~EeEe>q+pep=f-+&dYo7XX3Re-jyeWAN$0t>}f<F^xXwYJuEr-<b%*f=j$t36Al4hiH;QXp=$?RLNr(J^+&Ud6Ss_!w8(f4XyCvtz^se!lC-5Zw(WbXiJG>@~}V6Jka*H6nvi8T&ZO(YN53TO%=XbkT@K?D^suYxm0O0KUX1S^GK8IU4I!;=^4zmM>_ica1D7R~7@3GkJKd9NiT$?wy1Jjj{`WzHfws{=P{R7;k!EYN);;mrD3Kbpw^@}20~tj)AtO2FN>EU+;S0;*tLr~vECsnAE!R3Ho!+%<AX_7%F^dYIjxmqY@zBw??+XJ{UlBj)Yt3OwyV=Q@Y>0V$4^x2Cy(xh~R@0{PIYPd`pcTf8l(JKa~46q<7X@HFLY{Mx*6h_}ED7@C@F9%!ZDNtuCYj~+l;@{$$Uj!&pV^gkh*h*ISV)|d=052~y_2JgMgIn>`@)xBGXN6-{G
A8gRl3lud{%)@cPu`U3VKLE4mn&Opc;(@5>_`!H@KlS$9Lq;hxn}UabFMd#EHe8s6p~kSYs4)CX_eqn40mnJIugYF^UwyU<MY3P>9NZU`vHR=b5&=g`1u;9fsujGwl!g1%6}-TZJx8UJ1fY_>#l?p>%VF~%+@bU>8$M1qSZ+Q1>n~%rw)V&X_PFa&tcsp<pW*jrkF|Y<@h4Sdym;tAn5A?D8@FSOH0%8~g~W*2ctsUgb|_n2!or^X3^OO8!#4pW*9>+Hjfd|a6N@+XBQ}eJH944I>$*HJx;d|Igx|^6=gBWnMQ}W{sD#P9(S6oBNqJS@epjOV7odVZFa#U&*j_8Z&gx6(IrI*XD|q}IYqGPX6|$Bb0E<vMePI0#&tG5*XH{KYP5uhp0iyn3+?X43JLtNf)$E}=>>uyP_G3ZjjKSeynSS1J@J}JZo+lioF}Nbucxxr3<F!(pIZJ>UZDk5gJrI@zs!Tf{#j1U(#luOURN5IaBp)r?1zk?+
<22680;<kI#3#;i4Pmnjtpf{E+P{N!1I*SJX}{N=q~F^*PiYd(6Yc`6tWp9S=g9~Y>9eZ+fetjgazO$>dFz=*yM=-_>*^Jg1tF1{%k=a*j%18#p=p*xIWC*P<<)FMUQV<eZ}KYE@Iw)N26L1c@EQsp_=5m}BzLz=$&4$fyAi%p8hntr{A`#-57?Ftn!jI)_>Y<}>Qm-HZr+ATTz~Sq8jwQeP&(q<Dh%QhQfXq#NaEmo-fCkl6Vl<dQftQV;_?HFAhF8Gq<-rEAx+4|TVy#07s_|tfVK$w^U?hkO@oasLKY2Og@yZ5gAlD4q_Td=+Z@K6gabLB3G!9WYboK9=v@KhNC=)gT!G~XvikHFn4v1rli;qk?|56qU=>>E_lPGTf87$Y7RC%Eo)2x7ejXKI+qL)}J_V$xO`R-`%)KT1HTF}J4eyhij4YX*tiK%`mz4_<!JgO+v`D{@5{t@ch9j;Sq+*5{lX>@vc7NMlRh;3`qdB=2E4K`lM16jH
8be_udaF>$ZYT0tH()nY8bU!F<qb*ECxcknnBC$jzi8}Wx6M6!xSPI9Z})n>t+b5R0zZ%CK)-r(#$3j*(oDZl?cG3(nxTvOB#2bh+<GWO;$`qft?re!d^7-#8iipmx-e^7k+DtUm?kq57nRZM&egx)_35Mmsb%9rD!U4Zg9IfZT|w#ER>b(eL4+pxDStio?gK*Y{zh*#gPNMYKa-s})xu8yZ8nRb$P+Df?CZk+Sr*4~$6J*&C(euG&i*}?zto$pmtX@cy<=dQ&{p7kM>%k=PNoacP-G6p&h70(kY0Zm%_s1z3J5*tg<(R06p7)&<`t83{u6G<!p$e1H{3FIPdLn~=T#dM^?@Mx{f7LEv$Fy0f@j#q0-*dxRf`4nzTM#REU<v>V|SXs6j5TgYu2Jx|BVCe{~q<XszCi^`P8zb0+uiyF8Dhp6?+LIi2RDGDV&=QTfs&hR5ipeZn`d{C{v+xFr=c^JgrVp*YO`AwJbDP%nntfd`OtIr08Rb
cmFet;5XtS@geSlXKn;)JnlCUWxd<YQJ<A<K*!WXg?~GH6RRx^(xV)>#Gr?P&7CvjdzVmNn;KfULVM^3;joJ8agindr3x2DC1{femNJ*l?9OA6NXdA(86~m^tT2JB7ug*CvK2HfX<#~J<)+sj!Wg{r$hyJGAgO|E28<*LxSM`jNe&34aV_;}$h!cw)#VvU6yxcC{`Xk0O6P`qy_6jG&UVW2aDTOc13XB&w_x(OH+5zG(+p@DT`fWiN~bu>myD)zYnu)e2bc`;NU4dfY(zT;wFP5Zyi;?ZYbr=$IN%zcsrnmbp8C|pcR{$I^v+n5T8^2EXdF*h>gt%I+%c$gqhorr6X^PtJw=Or^=WmUVB=;-d=VQ@_daa?c8x{1U1W3&_F0@VuLq&r7`y;iSX}mnRi99o9?(cUmp~(<&L&gCR<`H%-6igxNupVMsm2I3mwxq;MR#aU4@EDCmz@JtSw{y=9Vhb;!ksUD8Z<c}pK;%R3~`Qz&pH+f1@_p(
qo=FpmE$&;3j+18ZkQ~>N9^J?9}@H)l#@J1Y3uU&MWZf#jQ<zLrz*c_e&XmljsZ+M6?H-|z$OL^_Jbha5--XSf%{(ba3*n`A|}J0k?u#{rs)ePtmY*jdf*|)e<!Mau?+0v)X(Krf4Zd3k;IB#b+LP9dy@Ev0fGkx<Nh=$IkQmfzop)Up@*wU3BEI2UiHwe?u6%H%Jgl!u)>P@A1yU)`oMHy{9dhaZqDwwcSvQ+iw^BmHG4~en_CS{2m|%#-YfpPEpUqYky&jUG8`MML*^vtxzv4^W;KewcIq2vKFsjzL2^XxFO}B~#Sp!C^r0<FcFce$ZfV;}wR*hOlm<np)T53r&+pyD(8@V)WgGxR)h<ZNSmb52w}?(ljNk=|P`<@TUdk{E&0K#R_YG=ble>29<rV@KTAixSN8(*fuS7h-l(s&s2Ss=q7XMM-dmw_~SJS?2WFakjJAU#C)}<veBd0BP+o*Y%IPQo5<yOc!3jGe%cd^sI{V8WG%Qm|c
M>gslf+VK?lYlbOWjzjY$A5)G!Ce(cQP@hJqSlmDS>zi`9_xXWhw@xkmk%E^9gKF<b=Svhnym@u8`Jn9zD_LWCbl^w)M4IF4<`;GXEAH8a@;z>OMVa62U^$6HBC`Es;0!eriJEdj(=AbpxXvipAyty(Y7~K5CSE^Ftc{whRM-A&$|m}W4G<qk3t&X^r5xRT!A`-fI)!M(PD%YaLU}1MZ?h!PLm3EVMazZb;HF}%Ns|OmaX>g4kzcNeZEA=p<IaQuQZpt4YvfIW|l47`@JXRq-%4KkdV1&0dT7VgoK{<niXdc_R&5!C-IWto@=4)sx~pZU=pLvT0>>LT2(J(L3Ej7MN-eBs*!=UlxaCH@3fTT7_IonZ0#|vsEnmO{+YP9VrrB_5b9LE*c>9sE*CLGPjdHPq^VBVK`Akpx0kdnu&h<!UVS(Xe~xtwqRg$THY9@OM@j9+4Jj(gFjz96^j8a>JowJ%KT61x1hOq^Q|x(q4wb{>%PQg4bf|;Q
_xMu!h>Rx21-p@C#itT@J&SM6ic}aN*!N}Zh?^)~$I58GzcXm+Imk(GX49exB~feB`?%AM5Kutll()fEJ)ibYG=??cbRzQYMWw6<5W6yBc4cZR7<mO*G+?@U&eKhtfC9N#u;%NWSTCq#t}?o=mGY?y(vZQ^@;#^DUqlWT@JR~*K5k^0cM`|xCZ#vnNrSLt>Uai0BNn#5MiDT~bUp!WE!LnMHN494l4T(EiT!XH1r7rxF<ZBxesD*W0~MSaPzdr(HY2GuZ<E9ONgJR8QgrySoq7|(-lU`K!0{^GB#(F}PNR!mp?&KON7Za!H2c9?zk+lD3*T*5E~Bq5_^{_$b{eUdF8ibs?V%yqwaTT*KDuANDvb4xFWEqll30%ucOp4JzFka&<g6xN$CSz1M}>ZKN@*FU>-3hguoxa5*c$?%H#4alU^=P-&<?b_D%I&o(z}aCfAOdfi8J(+#>z;vg36hHf-zm>nlx3ewf8;&|HyAA7BjiM@s<(=Xtjp_
*kqN>#!Cn+-#<U$E<sM&(;{We;M4L9`TOJH?9J^J>iS?H;DGF~SD0Of#7XvlxtRuTA3<6GGHX~)Wot>dZ;nJ}&>=oh(s($1$~qvrEK8Orenr!UOnvltr@2;bbsXZFwzpaUI%j{EK&;ejt!HULkq%+xNgQ;MNqJp;=@Z@8l1)Y}D*M&XObt_3vDE+nwmuFgH}y2ikVy}XY?)~hgNHZ-@k4>=x=k`hH=OzStlIaOxM8b{iz~|;xP7I*cUw)8d8<;2E79zW4*Zcg+k7Z$%V-JP3y_(I)|5b{;nqBlL)~OhEj)~!x)Ek4=|hVnNd>2fM9ErbMQ>60-w4_KOey4>KEn?zR4H7SOpXicXSd@9pp;i^1srPN3jF*)iM87=*#$q(Qs~=xqQdDLeCq?Gc4g7_#MLtPs+EbDfOoic-If1&zZ>Nr9)O}}BwIQ3$CW%3#w7qM(K3A9joMA+HFn3Z!!1M<SZX<R16n*~#8xMKGuuU4^oh~9Ld|PM+^QJG
M*Ea=GvCPXNvT8>@fcNNOA_9g#!-udNmi`QSjaS5m`T5drPQPW#jGEV=u0Ivpp?90#7oYDQR?)068<(L9(01lr;(UK!@>XRt;$aa?~dH9jGX|ZDs}xtfumOx(Qw~hIU^Xxs&|iZPn?o7m7^SpBCW>=AO&S?NRNReW8$sK0e`n9**4HsOG61jZ3ht-3|1{S0fkr8UN6OeZJ1+-(+K*BhJ-o6{le4a@vjOsFCH)Se$>N8Z#b#C#8IDC#MsEz_MyIf_~^raR3-b~F1>=+#cC3xrc=WOaQRhC1+I7tpTXE5xBlrPw=i=KEN94+Hq;$X|9K*h-t~vH>jbK|HY^NzmY<7*^86I<54@~AQnedB57<*&`ZwEILfq#*=qu#_WQ<8=hNqhir}>6;X$~6OrNFYk&SLn*Ynm^ab*ZNE%Cf^t(Dx=knnS=psfTdzk|gRKrcE6s6lCT+vcd(mf|DO^m!0wyj8gE#ZxNG)!y&|Jgn-#SZC_@-r^Od0AyUo^
AMf69UI~iVU-<8g#cARnp&0~O>bm1sSH2z9{<aK6l8d>@_aZro8YP7lj{j4*YdSd~$vNo!ACMU5bIBvMV`6N0=Ty=O7-Zg>S#8tG&CNS<im+8j5|0o%6=0PW`^qhl)J-xYYMf+j@Jr5JF9zvzY^gb4><>q*kiVWydCUaPfo1mkpguD`06q~hZKdKm=%3PHh8N{~V0hXtL{_L%ScG^{KRoq1mPPm{U$uVfgUmN(wt($0BTm|`E(f4xbS&q(><SB+Y5A46coUV@YNv7VEWd_6e|1vekqfrz11+W4nA1YQX)pab7S?+nPB8G}`8Uuk{c9GS&aF#4LVBfL!0&M&t`-O!vXt#2(c>PglX%SiuJ<$CvBV#3dKHZB61wMEYme1(y0JRZkFoO{;bjZ-H8$AbXT739*YKuF-aG2QWYUKO%Fh-akvRFKNslt}Y~1Hy>v=dcx%NO2S(LiQ5jf0iaoIrJ3$YYHx>faoo9uy)KetK5=jS*E$ew>dhIOyN
Q#Ib#6*;{Oh>}wD@Dv_)A$zX3n&1tSEmwL#z8VY{k`RKN)Cg^u8Mo?OMhJbxSpmI~v|_KaE}jqcf}hl{Gcm?I*ZUoEFk^jXi8K(pfg{IwMyS%x#2!F~Y2eHXPzFO|z1;s4{urCkEc=NF2(l*wh7T<x-W^?Nqf%&lt*U2(zI#7Hw}QBv#z8+7(hwm1#-<j^5QzfhgTErzZWpa`9wv7VNAk74WbQ!wU9KMoaa2;1KsaLF*+Pou<e6mFwWlQeMx5SH{Y1x54Fp0#J&Pn>0k#VS?1DCU`~{x5B+<Ql9%_rTIf{}v-b@0mp`TdEbpcqi^fT)9cf1P)d@T$=aq6=KMKLUjzILmq6MDogKo5b_2ljQ;?;6&yetNIN6a#!iP#dwP*+g5`xinbiWXE$qa@g!c7T977a2nVN(}Xt_>lnT^3VNBYP?S>kVIWnN(|?h>u9oE<&EN4LWWvj5;kNQUHqIy<#Uc-*FJg$te|XS|1-yrr!@~d8>f-S0@S12O
O0Rw}lXARH<K#U3mL`tzjV(3|?1h?s`Q5ew-;$Qfs!YZaldwafIALOQLcjSr4Ly3gIC&H}tXuupg~mm~$XsT1DwU#0IqL39xN+5?TQT=+o46Udoate30+2Cc1+SdL296=qji7%Tk~Pt$@y}{`atAI%w=*a`xKVoq^(~KzMirOKNjF^(bCAas@RaJzx~s{h3P*kH6xQ~~(MsOubOPt&O|kQ@*<8(MM2fa}i_KrB5K#tie1(f8F9sNFM?VU>jiXT*H|bY7qpf%!P_F2Q0|=V<g_<FU2@o^0o`E0SSwM$_>PC%y5Q5*-IMKE$(q-Q!lpLn+in)2zPg^Uk9NqagMi^P&l^6N5)3`edvBbR{D1R7g?|&s8$UUy%4%2f$ct@ROKsb1Bqg|+9O;erqFe)kRe}=OP{LV&60X5%k9TRr}vLAyC&<xu;?&dv?l22R3*68GxPhR1sdy4f8tDRM^hq511F+qC;%M6kdKL<8uI49z;99}g7p`Co3d7)Yh
fM8VJ!z(9tS>dJm72<bbhn2ot^3m`5%oj&}4l8T9KIxH3^@3DxzP5Eo-G{T7Sd9ALXPn$iJ@OD_#=zmv3D+}+tG<r&p+McsK=tWkj(9}4TtfIp3gW+MrD2v1goTEy6bpEY)F{<D#Bt2&sSJNvk%6IGV&)f}py^Njh%XtFQ8=OXe9~QIoAMj>ZsPtg7S3TY?9pl+585hw@m)VVkA6kf*(~0@B8qAQOYbn#1|{r1NdEUY4>W%b<|lnr9JMi<bQ_t4I&I@q*mi;Lf2TIsxs0&x5?ke0kijd_Ija&_vYiL>+%`XyYD>$K0*~iYO_sIe$`#Gq05k!a(mHexexaA>7W?okPCA&Nj{+?Mxem+X?jfxv-E*)AVEt?OUzpJMVWsXyvso_WO0o^3Y2b@N8Smwr4i+42IyJCV?i&YCnxm$%*u$B1XR0Hl>|-AVpI=n5bGcSj26a_=|BNVpufbr$lusLb($Rm@4xL3w9}4~sBSI+3>IR+ZRn>}@5^}wX
mKQbZo&PS)tL&Wz91-Til8=NqKU^9c98*BhV*&6Ml%4)6i>n4Pwq|NS4h=NQqFkb&#}}mC;`rufP5bjuYj#6SgBNxpM|_bJ`uVQyzOY=YmQ0}HbJe=dnNvS#E#kPbY_4}ng8HrAi0+JY)u?^@&mX%Cyx5qiMcCtwL7JnJr{KFm{$OVklKA-{vIp!+IYrA6<#HkAbiJLn?}Y!*E3twG_kaeJ1jii@t*;C9&t>RrGwr8n*z$`Gs~RTFes}M#9>ZkGq^E8|Yx;N(oBu?QBdlHhG~_Fhi9|IOxlR&cec<46_glrPH{_25IfvG<s@a}lwDy`bsh8WyFQYZlK`-^8hDY1$j#!Y^d0bpY!H3W?Q406wI<d#lqiJ_r3Qn5J#~0Z+3^WmAZNYdgyI?W0UC>@+A*{K>NDwx}@`we7AX^dp=?cagfJa`9Wx!D_U63VeEN(IIEHxc2*~~NJSH}!<%l6S&hk>Y}5E4g=Ppu!{I?67Jc95=?`QKrj>2NG=
v;ZsE3^rM*i{JDW{hh3&V7B=YwvZG@uZ*qtg^_42Ydhb3-&w)t;ff5Vf91m4noJx9<gD!n8ewMX;l+|aturDj_z$u&Ag}cJIsH&R$-pQH+NO0?ev&ai=|kcq0MX5yBM!|p{SM_TAQYg4X!D+_UNGP%;)VepISj^g4I;85%=U*nKEsl2C?i1;{ZMI)@<9k#%{Lkc#<j~pMMmXPOrj+0yEtxE;(K=|*r&Z(fLq%hqNDZM1VS0}=(2`rH+MEIWqNH3Y>9s>qGITsZkJS^e<^?ra_JmYicgt7GKjR)uN|l2;kL;;PffVrTn}E#aMXqyr%J&;EAgvZf4lL)Ogq3!2e=+}M`~dySXF>x0?AnNt1BsAvKS<LCT`a5EsDoADPPcE*u^-IX?9BVZByyRqJ12HTrasQBoj^$TvQDLO?7Ws_PjLr1h&0n6(hfoF6IHv(r3o_bse=sVK3vc+P6q=wq=GGgK68v?ok{z1(3enf_x-5!48@jNIG!`Ez_R~
Tw(a2Pjk2SML*9Ofs}E<-*%TE^4f|SW)Iy~7?=_!U(d#K8ZP@Z7iq^=%UEiV80x)t4A{(bZ#}VE#Y{_kum^hy0Sp@vUpO`y)%p5pVuF0h&+M(=R;C_N))X)F;7Z^mj8W8$@FWjR9O~%~bLMiIa-1F2$6C;M9|PfXlf?djttnx+fsy;Dw0I2nLSXwKI^9-G!jmx;Rh+N_gmoWfHpx2u3+A3ZQ}L~>5Tr=a7f-CU*n$Ksv0-cLwP93+{-MnbWHb8JpjxQ{#5HJAe1S)v;`iXu+o`2EA`+S~mB~itJy%CHqP<&5U(M%U3qWqMxl(t0gt$q)CY;-3A?86EV$$y+F`RSB1Uz*bOt0&B_Z{t%f5cx#1<?m@2~RH1emPM|)(yGQfz8q5%}z5Qhjq3|y|%TYZEIR_EU`FQ_@bNa8KgVH{r<^r$XG2x`(VFl3NPrWBtf~^wLw{_`HG{;S&oDRX?1C1ROS+oGNUi0$|@f_nA;XuAsTgTLzDo%T9Pv=
g*Z62P^LD7i@8@LUOkG17?Hfv`n*LybmMRisw^Bc*eJ9YFoZI#wX?g;7yL&1^uiDc4<GHHPGMDXI<Nf6B6Mx=_YlZUa&2;0lj}#M{!L$`-~L*MbF;P^-EmLc?W7wxpK;o%bUPqmno+rIEAg-281t(FQGnBCX}g(@+ij+WH++!0QEzcy%Hwq4NWSAgXhx;p`~FMO&#F^eJFdtQCfndW0CT1Hnq5($Wd`UO0eT|I)RrGPSZJiG#0-&ofHJVeak0lcf<55jCW*eqpH9nJ23)y0e*OyGE09Gy*C<K}c&d~lv0K<c#Tl)Tmx^60YQOS9908l;>F6<uYf@<;f78|~)+O@M_PIcL(B30HoI`1tbZz0CDF0e7#yer{F?x;%my<fBIpTRQE*-h#k_2ByIB#gOicI25ir;v}nhjN2@E&x_s2)hrDEZD6%?oi!<geGg)2a``*BEu`dZkrToGCQQxN<R~)(`uwLiX)#+1GtpdzoM|%J4KBKH&xrZ&urG
Nci|<_+IFh`Uv$TpS6tsF*Y$5Jz1$=Dclh99}XoF*@D?`R<}a!5+602VfYGu#7AJx<S8tL`9u6+fg|KUoNL3C(Dn48N~EVuGA6UcmTH*Xy-xepo+uLlWDg_$Uuyn2$lx{dAak=`h@8t}Iei6y7@#z{QqE1Nk7#hvg?N!w%z>8M0z!`sUX7^aOcdaa)<lA{DBPF(k9*NMzvacj9^syO$C_|G5x47?O%pI4K%o;eZLl}iii(Mwh>Hop_FI@Z2M}gkdd9(1z+#$RK0tr-_hCF?8SL#fQ_Uw_YaZ`Awpw=fx4QoEGeiXS0?y{b=&+#G?8Yx<Hv<d3{2|k3NA*a>ktwz75yw+hqj;;Iy3#XTrxQZ41jg3TgGT!%>l|Rr{wol2E#0f;{HeeAQ9tC;A?O~31%j?aJ3<eqg<G`LhCfRkv!fxE?L{?+35~Lo0^~b$3Aas+Tg*@tit8O)%T1KLB7gIl50*I?&EeM0cN`w*mtlTp)bU+cNE~>kXo^kz
I#ey3sTQ=mospd*+-r@iLAPRR-|m{AWA+MOAlth|enO`5N8C;`z4s^Vv9TzO(773upj<ejJ0I?$^`dkTuWc0kZV}|m%#EFvilvCmZ%UhYG=6JQ0YdpU-qwq%<9t(t{HUMJGuyvE(?)aNNgv`nlMvMT(;83tsaIiWGE2_J5T)A$)m}4?R&s5+JkghgSYOt!yWQwWj^3sc#XE>PZYVJABL6mj{Wc4+^t4^O8aDgNbJk(xO3fzOhg2f`=ngJ+BFSVb^wGK=XkD%2c;UYCW9yQ|iA=ksQsS$IC+pjU6wRt<6MWJ4(ud#$(o{qFUa90c+VDggMgbKSA3NhLal6~+Y=D00mbYhP61BedxeC|OCsihRLC_B8i>{=kl2$*Mn?i6kbDu&KGhUg~RB_T(*u){Wo4l2AH!Z#=yLIbnPGHq6Gw4V19lC;&L$bMBL@Q7cdo+Bte8+pM({ir_H%_v`!ZKG0wufN$Bvc$cJWT@$QV#*PTn5fz^sSP;F|cPz
S014aDa~}=Tg?h`8{1T9$LJ!OXFM;LfP=TL(NmRm$7EW@BdW$ZjLD-E75l84o%wJVRhR4|d)};<%26W^Kc58Nq6P)}t$ELg(q2E~MB6(!b5YkSahynbc)7c;on5k#;V*UjzQU5r?c!;)o*aZ*%;sT2QW)`<(>tZDiKnAzmD%g5i|n!BeK&2E*Oo7zzt$`|E2&Y&V8V{aF~P_XvakE5<0{7NvwIj%aN`&bZ}%vI+<S29fpT)KX{~|Pk51ht?7k5I6ymW>MKC}O>ZD6~l-Z>Q_Q^M3SieX10uBQAMi+q9svfg6DA&j(euShHyRT)KoylltNuCjyAzr7jth5mVg*$+yr(>F*8gBq}0ol2^I6issA<{W?My2vBs~cE7z0DW*@Sd@a=+qJtV18c{Prm4amL$zMNc_wt?K}Gc@SNuknJu|O?=!jO;A}sPl2M?8+0|j1CrD%F0IXmy;g_BlUCN#{JxC1pUjz(fDg15TC2F%~&b@d$Q)Eu`h*<%w
h$KK^N$(Yvb;FoedZIC-v7#;4RUpH;9{+is*88*Kje>2SIl)G86C9}(22X57yOM`tYv|jE>WPj|Jg0lyGX%Q9nv>zV%LxRsfmb*357u3^o%f11`d*AJ8|_^qDtP(_b%Clw^=0~oVs;mHfq2|PU4(LL!xX{BJCSz*)!W|;1UY_D5)(&i!NN2r;bY`R*DxrypkmFqIUR+ZHFe^Jz3(&-@4)?BU~AhRZx6q4Hszl%n$0|*#6`sJh$|>*OMJAMuE<67eRp%C{vW+RUJ;d}(9Y6CjeDhVI(-x=76(1Goosb-5#?b>NQX3O7jJ3q2#GJ3_4_1+^IF2jMl-VQBKxXJd54}&wE3l#l^C4!Ig`{Mc70$Zm67q0Wb!aN!9pRH74jLxBDQS`(Va*J`<1t~IjK6?11RPbO8NA{q8DNGZU})qVCe+g^c}lQ?{(@m)UoK1Ao{L<lwW@*7&~@p<sqvz8x%i7-dy&F!I|+p{<QHKuY6ifR?RDp%4LMDAO6Sa
<$?7L_I}XqaOS#FJ~vVQP6eBusz`1q>f0pQq-qlUyrGv9s9`d=w+H$=fC+beL&|5MvPYv=iG<Q1(y*3yT=&C%$?pLgGyW-$l+G$O!|)U)f~rcE;y`A1)`T~P?Xhssf9dN(7`o7t%8buiHLr-e19cui&QE3>p;B3OSaz=N$7krt(Rw?gDO81XB5bkhtM!m+a4+lOLtzhpJ;-E|B(`HU`2~+uxPd-tQq$Vly~}L(_vFf8(N5l%<uhp#Q7r7b4}6<m{Xw1X0=Kk}$;G2EPjLhB@&(T({0O!R(0=s$hRZ3nhT_E7xUBj6qtL~m$|N!h{s=I@L?(6FDZPD!9d$SsZR3q=?J3_oPf!%$B_!zHkBz%Mnh&BC+N4O397!Yn`MBf3i*GsD$JR*#xZJt+6p6R9=g}89G64T<7*S}34r|9~2M=vp2Bx{W<4b@ojsE>d^y+X3u-Az(AQSj_gW~gzfE%a|Xn*R<oK(Id4~N(pb4AT)XRSW;n--q({T}Ki
JQrIFloHV~c-d&{T*(!P&=M8lN2R%jPPd!ln1F&DDXdzIJA6Fp16tN9YKyH>wl};ba_pS+(tiN9nFlV(V2>lJlu*K(B=b`tqcm-a%jUCa3;nC$FX-?z1%k%*UbzK*9C1B8@6ny`2Vgu&-KVw`vPVItfZ!tZ?z|4Njm6i2kQ)~z_yKJIeDx|edstQYkpI*<-2^h5z@HkVv91R-gZ<6y=yV&IiHrDeAmr#i?~vNn*RszI&pD4P?HM<i|4**h&q~dB=%oDQeRTh&z#W`O{R~@bbLx}4{{k%3jG{~OpM+FK8bdhx4-qw<;na5K2!wnQ)0L_q30k%dMpg$eIumjS(3eBJjggjk*D@?*j$xITuKV#%Is{1OR~58nE-A=sZ;G2{IF`XV2PsrQO*z&S><)^jMAK@SgFD>Ps|E-2KEHuSxpW=_l!sT(Z;aM|oVdFc@Mnn9xUH0`YO@>;7>#reqQG{<Xi4*&6LSp;`9|H=tn*IFqi{C^Pfo06B5bg9
Rr$So;;`>kXWem$0baBBDFIs}=O45IICol*wpvbVn*+QD)4`^`V2F<SWyV|cf&&3YW%B{|*m<|Gfx|D6iFHEKBDu>`@CwJki```jI56buT0|?j7Q75dhxP-~VG&7Fk+K;-i$4ut5y)Z{7F&olfG2?2#F{o?S%e7Zh(V?ym&<A>=~arYewn08l`U#VYP0F!x|$LRS2+H|)h1rLaUfV`7m!m{haXX-0hj>cjlg*kkq1}10wjpci7r*VHm3g;b+04HA1}m&5LLYrcTMlDU>3>On{{~H=lzZ)%CJmf{=n^-8d3QNqct>Tjh2;Qik<~D?M!inETieeI_O#Ii*}MEmn1_QjWL_rKLFcjpkBQ}X$eQi%aMd96i}coFU>Z}lc4O0;#jCpmmL(|U+s1TiDs?2y&C&e_t1SdQ^RzoZ-IrKe*H`)4!=ZhB@3f2zEdIDn-pBjUp%|kY2or05I!W#wjXF@P^J9ga?3I-iMcQjS_y-@LJ4^(fU6p|RD8lU
K%&%QlP2Q5m^}co%$K~1{ReE+7LiS{?S-_kG`npp%QjMgakD$YxT344HM>rV5&#2hrdkwxTvYhh9hc|Nv-D1rkl(Vs3-**~yhHAcG2wgg1P-((AL}SF@qSd7#2O$M5${!=*jFyRk>MsntU29#4W2^3>MB1f(rOp2o@FP-b?)y84K$Fm@{wh{%wSy^#g-op)u<_f#Q~#YL8I2kyDk(vQ#dIag8W<Ixm5BQkK<se@VL=iGTjQBZ|t_E`Dp2oWf{&4j}hDs12o?RwCcW5BQGZ;nx}wr@F91AU+J<7Ah=yemswS45wr%XoKQxXGfAG#VhjyjXvkT?gpZM(t7!RlKblcp<~GOJLimOCSTos!^Qbs+i^Z7kY?F&yuT=T=y>@?GgP7fV?zeH2#QZ(NY)`j>po0$Xy_;z*Mi7|9dIJq|LujcGwa}i?7k;TnYEM7?JUzB+5_BLP&td>Yz>7Pl)>b1Yrp`fEPYd}C#v7rVVP*%07dL?<W}OYYC}G18
gM;F8sCm<0m!q09JlU};!CUZsm;T3cnOhg&t)EuRlld2t2@qV~_%EH!yJr5;?JUj->CB^a+<=fRuPmI<3tUGe)$5Qc4<V`9V^nClX4-d5y!W!a2CWmpRy|$BoXPE!l4gb(Nx%sGyF4agR;G;AvArt|gnOG>_WQuwt?uEDn@Vka9+;0BI@Mz{_8W$80#VXZ2=IA0oRw9>btB8cDbS`8&?+;!9%Ytnc@ae5M89t4y{o)z(4N*zHzzpIaSsG`4jgOn;3tVq=r^voj`?5jgyoL|tmt{H7q=*J#7wY$3E1eNt^Nk5_m&OH{I*lAztjH2LNIb!wKvggAq0$U36$zVZvh#QOPWqTGk}_<C&fdbSny%Bj+lqjMt!0Q&3F?Vdr%Wf)oTMj<Vt9sH;}TFeU0RR(4iT9#q`-UtP-75q{Hm>mnQYNJU~CJc$1Fs^dZowl|weJYEIC#ccfbs`ikTcXsvbi-apD6W&dkNs3o!ASt&@ZRVxa|JymTS$OVh_
hAQ|8yd_sIoNF>zMPJCT(K!?TT*K@b&4XG0LbCGg%MT0RD9VyQr^ptsDXa;HQ)cDXs~+vZ<@T|>k4R`2qj3&H47~&`UByB2anC*Pv@E`x7Ppc8>gO{JsG4()td6v?w9pKO(U%s1>S#Mb6R`+#si<Y?tj>H22cnEZ%jZ~BdXDZS5<E3g5b#O?mq`Q0(j1?a4iHN8yuwEgG(QfV<TG&Ph@mrn>3IE2(oX|EkUR4vFZu0x(<(`84bY=FUKYnmtn?I2mzo>P1$CH<*UL+qo?oXgp+WrI%+s;tN^dKOrG-}iY#uX<uA<ZB`p(O6mY#-&f*-;ZOv;Qt==%|=t^ocY$n?-k#6-K9P3Fg)%%CywQjvs?+@7<_fcyrSjCTthoU^W11CAA+xLKmG*<%JkWt$%94i~|GGyMfYKX>MISVYu-Is%1+7dO&qJt*L0!3Fq{fxWT))<T8tem#$cV<;RB4bO3XSw)oDOJ!hd!C!*l%%k<*iX!I=ldIwxJf6eV
dimp2&Ar$QYIh5~vKoy@A0zgbgki*67W*vY*NvNzd@WsQ>aBcnakRhnwxuJx3y>S3T&6TAcPNx@?2t>3vRzik)A<9m9Bfp_@?i*_B9A7iI=(I&WHYSfCDfVwTnO#dN$MS8^D$X;yU;=ZPGkN<()!AKZ%sm}vEVd3fbhlKmETQMReS_z6CGiG%3in<agNBEanl&Awa0ZRcx+?J7=gbJ%GrN-I{~Jg{YfM%p();<Q`==@oqKYc;-PGS)k!4PWeap#>i6Y@<p8pPINT<vFv??ij8Mt#@}=o6dSB18MYEJ`<*5ROIYbzX+q%9|P{PNO`oSaZ-7W^}LZz9*Tv|=3p;8?GZ${M->t0DH${HiRF{a07Wwo3scyBI9UFEoboZ3HqQeI$VV&l>egV;m<9fqW|_x3SUnmh3Y*-Cd$^W(Ee%6zJU85fH{;K<a8QMTXSVstxgU1}1Pi!wiV5Fw9I(g2C=0-Jl132DncA8eq;RA`9a+*As1$V}!@lwuB#
rG9S`Cxp`sKUIatD6#b(`R<?_?q=q3%<Tg<n+k_&U3ufhvFBKzN=+XTo1u#;kh`jz$fIXt@_0DY1%Vov@s2fM0f5S*Sp%A08(-pHy;%jCBg<2P{F4xSWDFg}iL83GRcf>_?N*7&3^$3Iq$MNRt=-foLYpiZL<sUNZwsm-c=OiZKvJ?J0t}&NCF$f=n?_h2^>i>M+`<;2U`ez03dVc^K`;7RNp)geEvL!^KYISlxMb#DV%E?EIy${)J9X}=ETh?-y(AExb_qniUOs04Yl71C01U2Vrc~AEkhfKa0E@(TvQ}kklJ#EkQ)iBzO|76rj)*nxJ7?v-h$YE3h*w?jN#9Cvmn~Lfdc=W}?&I(Yl1Ck`{mj>SCK4g@-B9Al!uP|Dw89xVxE};FPa-#~l`pcIO;j!CTT!{VV$e!PLH;&!M+whcW)m!`h^M&%ksbQYHf~3NSSA1;{sF{Tsq2go&-dV)?}tefa?h^3z)2+=n%%9Sbn0pAXp6y*rVNYr
4ih6uAvVPbu8U$kMahKFf!&}fTNX)gSGZN=>T{$MS+*_>%K|*e*Kg2U_-lVLXHDz~Q#X)3g22Zo^C@GWoObFCZyl0y%K!7l_q3Sm(M#sZXw~ej8y2xWfAyq-;_hB!nkx;^W;KB_JBBc|hiY=G1e{|0muy+G4IyX1LR#G*ujEQ!d4>Kkeq+n6mQ@9n?oYG0l1YsT&XGk}`sYF;I8Na!-q0Cyc|bht2uI-wiuhIKHfQ5egllCUy-(~FkLY`}6(IAkuiq*XCDzXPGer1lU?^Z!VPwYZCccqr6QwhSDx2t(^g87zOtgIfrX<^B|29bRRzw6R)r9DSR4#){PFG0vhCL#yhC@&dR?yc_!CVFS5pT#`hKfwBy^Q-h1Gi~;m8!-2vxe)%6gBL2!M8_4kf?Y8yWyheVF?MCoT!%}zLGq;6CDVq)J)PO#P-ZvQ0DkxZ&zw~)zOPti;piS*jWgtMBTzkPttf_c^Vk_{Zp|vt+1-OY%0jrB;XpHzpwct
#HjrDKC_!w68_S%4O0TL*eX-U#sa@HFa3h~08zKYG3!8%16?&PEN4e~FU1X=x81$J5@McXc=Pw)`tLY|wWObz!@}YAY>S&EsoSL?GOwON$Wpf9wDx3NkNO3;8=ngN&v=?kVmnc8)Fc}ljiAV+2GQrkgZUd$yV#`)70BC1%@{QSftY`~SX-@g!gEzy0`qRXm_*Ao64~^~+12-u-_2sYHfT#UHRMxhC<)^;kse(_&MVnTb~X!{^KSW!PoE&X9Y;1*C@J)>4-BQ<mhAPl{dc(`SO|Vzvk>*_<~TOMR8?6UVX%irp=4KB7ldsJtNGq?xS<l?bv@Z_A|ggsIHj8M5$Keo^wS-;*_!M#hN2)0#hCVJ^CiPXKE=h;Gn1)oSKEvWDl~zlS-uwg5)(q^c~bW_U3p<Fp<&3nj!U`vvx;!VcA7_y@{BDZ!1A^>A>*oX>&Xd8lswEnXxH0dB_jyobbWPZHnr-SrwDS+&L&qmE6cIoX>=nT<-rfw@(k^r
hgEp5b&K`!3#_d1Q=6y`8EJTIr^r66F&#?gC*hmiY7h0eysl+pUFmUmD6DQUy9`D?cUyOWJR`WgrSP!-a~jdL-{87ST+oAK<gllE;@rWkQE@Q=C@mZBzzRBu%bD!GKqYc$#ps(dHP(gMoKmpn1Fp;>vjc^QaFM5K51k{!l#5~%0H$nm0qVJ<=%fCYdL0q1?3}<<q3`Lq3cR(W%9AT`K{zqxaJ)Srt~D#bYgDO@dYibl9*vgeQmd)BYxdQ`iKbpP_@x^5?KwKO)pr@*lg^d!r$=d;@O2q8+R-TTl*gE~AlphTWx(cZ(by0njTs0q0^w+I`Mb$rbn+EeH!DgMG^43pN0rrFL{kkQw+O$O(f{Hkz7R0{yK3f|eR3)G^qS5%<M4*+$k{(Y{c}IAx24RGNZwEDTqc$XKf48ow-Aqfx?yo%;BpblcKEvy{Px5r4ZR-7&46FuV^I!hS1%&e)pRU|4BK#3=YC8bQr(t0lnpU35?j`)BnCtAX@n8L
-$@%Jl-x)Q=L`8vV1sEOUMJ%V>hbzf_Rlm6Ny53?@#$oFT_*f0`WhGfx=N0bGsvdrNVpmkA(p7ovCbf2*sOXD5D{W~hA=cSGVoYfpTQ=_Ce!XgOY}OdQ`~03*(ksVDB>|k##Hgj$gA2TfQhg@_?EWN8XaRwEJ9Va>n_Iz<TJ9e`t)DhqM%XUSFNwoafT}|@(*cb4Vc$Qs}y;euCYkg5tb`O!{pJ52JZP+C*IR%$I$%6rlyLPW(wcXW8%M>r4$OGoeryd@A)0UPzWGxT&lL4pC4QH!ysKkX}Lu*1wNDZ{*!rIMKmKHb{X5!ix+1{2xM{hA+IuX3xv8Nwa?9ATkw?yJmcpJ2uPY5=dfCZk5AU_LPkkKrVw{Ep5yMHyufv#O{=sEHV;X85bz#c<B@1|GQtV6C?!YdW!uS)nG*`3S77HipoiF<hs(JNist3ntRRDqP|ROqDfHmBQ;~k}PRBbE0O7bz@x&Uf&f5xiB{SdZgOWjp0g`hyAJQt-
RW7Q*>7|UwgCRP4#c`GZ8>m)$!Xm*_nG2T=r!w20obB+iBf3)f$Ma^l>&Ug#_^&eZVbPfb-0-?9y<KN*E4{XLc%9z0DX9Vel?afAg+$0~T^Hh7U|7}93qqA@G`!a+38!t(j@fpH&i85MrQ<{_Z!O&(tm^j_bLjQoP7m43VryuRDsSD1@R8()Zh+iGaWJ*4F(WkRL|v7x&Mbj7yYHhZ8`Etf%*{4Q|2dO+eb>M4m8s8=zxb_qW>Bk7_yRmExrfCCT}=~G8Cz31<MBGAPm=gqsJfV_J(XL`Y2X+VrPv8iqw1o#`J^_)k`T{c+Ij`Z1)7aT_-6k7f1>C(g>GL2^F5$)5oPJGx?@xzM3gcx8p)GAwO2PLSwSSPr-p2h$I%D~^V5suIY06M*=vR>`_a5t6$}cg3Uc6S%SqtXbQ$3|?bH^d#Np$GHIk#)47KcdpT8_o4!9qbV9>cXkBhfeM%oJ%c7(We{WdDWdUj%EvHsg@F(xz$PSkZy-^R7u
1W;{(J|syd=I0Rt9wO9}a2fkS%Y2q*J;Q<&V)tXKehCA8-WHvF>)(<EsJ$GBO*G8x(vCth0Zj1P3M}3v>n^nntp%tlW0lFpDBL#q(!ik_7424S3c9BILQfJlYkKLU2?lcK`%OSmCsg(1gi&AhY}4FD7~?;eOclx#oAP4pyADb}>MKOWpvYHOs*U?BqUt4_cT%UU!4uSURpf!d@U(;}Ul6A_Mqpv5@zMuA+fZ=B!SdHA^W%7-Bb-QT6*%(bi&^<7J1q#C`%HTVbC3N&vYtzNnhxQc%ySLoWNQ{{TQeNQYnh6}VT88u0>X>oSh0b4eVz!5W8!d?W4{$OZ(?2J+k)?*>0~TdN`nDF=af9AeO;+)!^(YB)y!3Yv!t~eM%afuXmS{cfRHD5uCGFDPC(#Q{bwnLo|`ZrGBDp3I#sK~))w>Sa-#GPNdsR5JB$~UPO9xqyC||laKNyCP&rFLXMkDC6+nCJ8u%<|hoLM$ZNMo?KB1pPnHHloVZWt{
4wVRFvzCsvE5aI^enRD%iRUC-bj|vrD#Rg5W#u^$7|k?o)WUkI==N9HD#mYSpFZSw3oYK*l_#GtmyDx}72Ao92hQE!4pex8eZBF@ykQa8E1T)Qde+K{8o)(h#J$6ehK^-7;VB_d2un_`upD7k2R(`I=-YQ|DZbpk@*OZEJrhFb$ut+@jrl-v1;&6E;N=4<|2HXt!0-Nbkt;DYDAS-u*w!ghT~o#H0VP<DgI+z1#sqhtQ<yP1Qs9z<Bu!1X>aAT=N9T1DzRP?7>CjYWlLJU>W6am<DC_J^wR<OEl#Scr3R7jrEFE@SyNE+04RLo!!ht5grC<8%iD$&~6$?q!aw{fuFhB&SNZxv+*cIhdgp_#{${h^GPoEf6I_-%fe@s{meb4VWlt}DP*EIbHG?~K*(4x({TH5%#)+z-i0Bl~nM~_x@Sow$TbLuMVs6Mpqk>KYyLiacr{<CWGAnZHZ_v)RH0Lus3vHoe{>JVGF1zwmsgL_~-D#8aZFND0m
b*q=Wzgs8qFht0iQX_rkiWquF!Wj@5wDaL%5+Evj7B@Ia2%qANHNM5cej9^TZc>D;ySmdT`GA72zmx8e+gsK+FLW>|0(lJ$o=<i(eZ*_NTMf7%U|)e=#iHJ7UC(|CvKR7qID64l#Y-Z<Jr2%=m2d?Kf;ggUw`oQSWf-sxrVb_~C?#SDfN-_hCW~ib%*HW8=(U0hS?#gTWJZI>Mduin@>p@I#Rh5P<*N)TFn=hXlYmLWmO`Z=W#Q1OXJ$QRF1b-@nIiy)z24J2YAZ#Rh#qGuEf^aA-y?4*y4m{Hp_ab4W!_dYQ|@kiCBNjF3FeC&ALPvuNj2w}QRG^XTSZO}Ck69G9qvOJ5s>P|gX>5D%LBFoL-8j9iVam%u77M<AVX;|AFxiZ-6JgZnv$zx(u2fariXQi)DET~gmtQ#6umPspZoSpEvP1~1!MahJLe)Q(=naMwJ!v^Yj>P&Q!_E5TU;-9nJ7m#`#T*#i{*M1F#x4OMzXCf7Z}QqY0bmu
MVwQb7qqctp5eTs#ERK;+?arw`Lf`Y1e6ayC|vh)0c5gy4(k0UrbthQwlYs)W*4v@NtBt}l)q2V2>-tjyzN->X7z*cq_U9WoJveY@R+FjQ16EX+ZF+LtGZhpEQfgqAjsDEK+TS&?#BM8>2D8XwqoOzWOGw4lIlUm3Q;vKLm1$JrhelI(X=Vu?H;XJ65`J%Nh`3RIMw*8J}fOBv5&4=x9cO|fdIS;xWeuR|5L*5z1$8y>|$Dg-$eg%B^;GqhR86BL^1m-()K0)n)Cs2SC5@kS{qi&r+{KDj{-eIy-x5Nh7tJhpz=pCbZPaUNG%y$EUjT3Na^75bE#q)!m)Gci;%L_<Aj!<Ut0b(RGWH?hA1ktTK+gmQq><KA)srGF=?k)$2EJhL`@}LdA#LBF3_03B1#L?-(*%XOo4MUE^M*E=K>*6v;<>PJf8PFg1BOjH;=F2;tP5cz^U|bGhb?n?_xY^YVq+!m)v3<X0z=(C_RC>T-no1yAzZL=HtdK
?Xb#9+LL(FEx1k2H&4I{sfZuq(}%zeN+2c=yPBOUCbasM5`w;XloD#i?#0?o6ap=;v<ub@Iz+Ru<fmP-ohra4nXO<t`TqIUan_flK{FPZB{#Kz2H`aRG70?L5uU;cghU^OpOVgGA1|{wIxGsXCAvpumYYhi_#=nEwF;$XRYi1o`=0q@o%$zqCF3w!kvofvH^Ut7kX$SK<b~9fjY`vt5HVD&WRa-A@mP-`*~*W?{_dyD&fY`$JOPCu=pp%!m@xi<aH|2T<_0=~AW@!fF7vQb%K<wN+c|yCT#WIUv-jMnx>Qs+n4^-?>(j-=IjqbI2Z$7S@1VqKx)f{XaYZK?BTTh3AYMG%Kr-#uj@Csz!mHepP}S_^N}4L7*~XhWr`22<0X&%|Ky<~T;XR;K&*2V|S+6j6aAv=0zD>qrY@u<$5ua<;;firuz8zWmjkLJvcLczIl$df=)YIHrw77}I#4YE-a8zaHlIY3EQel};yRaZuPVJYcBqnciKntoE
ot_(owy^)38p`KbC*`#S1!OpyM91;UmOTI|1<!;HWpHEY)-T@=IiJ)7>C?MtK}#@*USHwm$axK-=^BvarEe}?Ke*Uo!#}MudVTf22iw~W{q$9_LRwRwl!FBlOuBSH0w)X$KFFRyOoWX$eexPAxHa+GIS#CR+{ESDv*=XkqF)MtTcNli|G6LBwRk{w>_z2FAOsP)z7H#q9@g6IQ-23H+dX&HnlU~J)JmTg_q94QYn?loe7C)^PRSey04JG1!@f#Rz;eoxEaCO?D97upa=uM-w7QdjU`&%T4R)wQ%2jBSC7k}?b`}!u(M%&#VB6-spLn;GF|1_heLXwN;ZzV#O;O$Nw*BkJ-qYOr<6WvSmSlZ0Fa7*cpAQT7Q572Pu05w2Q&hN^>CSM8anaJQ;!ZW9$jw|?;mb~!assTD6c=)>#J|=^G*sh)qXyDSz2e%J(grfWjH<Ox;T(CuT2Q{R;k*O&Ckg2k?1VI~N6^_5Lq~+~lqidO!{Oy#{2sLR
Q3HJeq^TbyOzsVK$t`WvpNp+?Wm_P_^r|InlgNRmTO{mKQQIo9LZ(KZZc1MxXE@;R@}?C&SXz@28eSH=h<7#5CaEh!4TI+e)YSJrHH0_hj|8P*Rp4**wloyoR7)W5aOXo9%1`%;b}AUwN6&}Ejmt%GjBYjZ+i&0n&kEKHd3BRJ^n98=KQ4`j=z5T@voY3aJ$>@E_EHPk*m750hk$R%@^=vyBsS5R8>b+vP)hY#VWHZr(}dPN$QdA@Yg>3{XVO-(6wPtMAc2gQkON<IOjhbBcbn<cvX|y1>@>%A>3mKv$=-0!Q4BEU?7Z>jwl(l`!mxVeUN2=jv^>8j@qQ4RrZdUJ!Fc}(45C|brqCzD{tvAnQgmM45k*#4P=jE`r_arLeoh&`d46o7hIalXUbe1ZC>(Fg0e&S5j{;)h-Q-}J2g^*4=Ydv}S)Ertn~j^tFUduJCxGOH&{+XNl~7$N;6TtQ22lahDa{Fpm*_A0-fdT)P}Ni%k$>6PSR<xj
eIRx_MIcqnVPD1;a<8}(x3YF0*<QT>ZX9(EmOg*H*UW=eH<yT51>2J_8cbP3l1RVMId2cMX4c9=CWRm7P1qQ5;q0%5rx*{9i^#;-UUm}xgfh>)As$Tfnoy_m8SYTJB)|Oqsc{N83<xdI(uw~zkwP#fwC#rq`N1A^_~vr^g+b|Luk82>ZDBe1TQJ$si*t2sOvD}6{E?ZoKIsK5NM29{b%e4od>(h+-p&a1O99-c0**Zp?wry{kdnHUead)vsP`y-(7Rqm%`F9CW&ah$ScfH&$k+-3+1m_Cfe1wZaQ-RZ0ocrg3r97h><YA@2BC4(cUzGMt*4Tz-dm8sl9z0NGMPYs@!kQZGYm)a$ivKxgWuRt#W)lw8ylmG7Bu@V`=1DXvHrmavCJRjB$$oVU`Re^T^qu7R|P^p;}aIP-eDPU9E8gwnePwr8r|?5EnWW=<xu|zloH~<A;-3}d}r8-bZKHP<Q|x<>gB7mSgMgY9pPvZH>I8@1jo-lY+)e|
%PG0vu{09-s%*@Vml&4HC=8bwz0zmfBTz!L#`BQBa)inO_phnFU2C&2_oB7<b(p8iKCR&cmo&B5DRrJWE59{<&;2ZHD4oU=^V;*hHS&!Rnuh)<*LGW;D>r?Z&OhlxnF&RF>_%S1cfEKTDrAWKFPl7xjB#aFy7nBz_|IGFE2`<A<X&!gi#~Pf^3J%hQs?$?D&aNpQ3?~rubjc*utdbjO9Wr|C46<H(+E3U@2_f*T#~JO^^|TI6%CLUxLiphQTq7b@l5i+o)TeG;SlUH$V(z^?j5#wWr&@`{V=fgF_LjODdq|0hjiW@fT_>gl83nxw^#=&tio=#3Qr&pm9@9!V3mtjP=b$5FuK)ak9<v9)Y8N_*U;V#^DfNWT-VpT7T1vFE){!xud^wjr4~RzCW?$5wYn~8LmCeTwfa%~C6g%5g+YR3XZnuL9v}rRiaC`vK@?r&(G1apa>v4Q9%W}>O`wntK1Rvcjp=l~YyFJmBc2!erk9^Gb2cbt=yJOj
AZRED33vwMedqno>@q;v9Cscmu92&WADsG@sx6rZP#HecGvFiAXM4BOzGuDS8HVR>oK#94m%{2P={>L=50hSTaBZ35gh#E}sm^XdV4+dm_G_Em64>(H_NGx1rIwvC@cvrHb9FS&)~q(havau=*MquPlYYsvhPQ&Ii#V#&3Rxq!0B@A1zM|Ne{!iq0<*dKMBQc6y-Ge8ZeV@l8D>S@<(ao8ST%gx@wcSJm^36c{yX=Q*_|z=xq9iEZ=>(<XiR$cg5H!T3I!RGsASRtF0$v;(UN4AmIr6)O7*{TD>r<fbj))DC(cy#xl-|iUGWXc!M`|v_&ij2UDvvI@#{5RUxiyTLhVMQd3LxS5bbo(vTVo`Ydie-D+E0MI9Ecq@B$95rFpY$LtTrhTJ))xJa&ZccfeK*Ll)}lQKGQNUBf2T2=I2I=IZo^2heSZ8QfU}%<6uQU>+c`IIfQ>j3YK3c$FFHci7=aite^~!HSk(RvZ#pZEpjOu`uqwV>df6n
tk={caG3`pzO_4GR76~J(JA`cLggBz?Q{^pz5lG<G!2yQ=g|itoGopwvrij;sCN*tIs1<|*Ul;9oYC$Rs?1|G1s}~iscS7!Uei*4+H4#409Ax=a+;B~`h>sV;3}YcVi`&!HQzm_B(I|YqG)7uN&Xr{2!tn3T=JETU}Y;6BJu<ARgCBM{pMo5(*)6>vxh#Ru?KioSJj1KC{jowK<1%}Xe|mCnqT*)B6n<l8r-HL_aJN`3r>wt%mp&Z!Drx`NKV9(<nH&=iEJ=oSq#ZB<^RF_Fqs-jn`_(&A)>9~4CF!U$y>nQBv_#^^N<%$T0sm(z*7CKI2%>nlTnKW-rpsJ3xe+nvnBw2t6(Q|p~kEG3OSRagH_gp%LM}cs|<Y~9%#E5z%X|{YsFL@s~jg{`q;tlsRHjyxaBzqTVO3c4>3`-7bH!?!mYXg5)C^86|Zo3X2=#;k!(0&WGN8kGd&o4eM0@Shgbq8)*^s}(xUo)U|#Hgqax1i6@dIyg#WB^
zbz;789T5iab<GzImd}~ehghQ?ma$^&!Ir?_xlM<f~L@>udHd47kC1eZwh$cxrjv<A<j+d#ns+PzCk91eo@cGCV-vko?9R64EVIR8gFV(x-G&vb-G7Rj^vxEyRMQnK9BeAB8cu?Y{7OSZ3B^VpEamOzp)y*`}}yUz4EiD0FWa~SBA1{@G~3Qy}<h(`P`4ZDXF=(3bRiy(<@(ZP^Gk#HoiPI8JIlso2|h)L3;wsl~Cv6$Ngx7L<*Bd97_21%jH=(A&s>-o}IU-Fk(TM%1%hihFHS}y70W71XflA`#<N##L)Czv&y)Qe1i5%&X7nr!f=st##S~J_UJj;dbVrFrmjYij3$E`K8s>0MwVff9ErhmHQ*xe@tUoXLn?h<aj6>iRKdRPj{;E-1n7XqoVGCj!A(p4J$>kuApN3Gj%QQq{&j1yREB0hQk-5QM@<E$)^83-uM*IpTvOIsDE7QcHZ$-dx1z^{6qI=tIE0cOR1gmp$%xw<P^fX4Q|kl2
%v~4To01Y`v;NYl2%l4cAX?*&Z=tCUhme0O{I#3W^tm2y@xmCE__CO%stw1h6yW`20p?h~bEwA=`<Qc$mKh=f5_^=vc92O1f{!?TH${Z=wMbK2B{<g4z6j%7<DeNNo5zYwT6niB=a+$$qeYeLPR}FpL*w#OuOMRSSSv+xZj~I$p6ri;PT$&Ia_WgFku|`Il!sp0ZebgszfTwoS#^hCO&2p<b2>!)=;}k}7EfX9<TOI#xF|eQYiN!`_B+4$uXiO6X)+a~<9;_ty=`cJ5Kg8R(si?Dzv?`wc<sV$W<)Zdse23~Y8gak$psAUH6L|^`Cp;Sr{12;^sXG>UiukqoC5dr!hmQpWjz%GZF%3UW~zn_z8Q`7!Y&b?+C@Pwu4&}wctK!IZ^53wT5PN$;nxM@Tsq_j%Q*`?D2emozXJxAjM7{+i85-TW&d0OD3h954>+SljNtbEYe<&hQMlue>ru@j5+3wufgnSjC?;@Eczio4<mlg#qZ&%e3=-RQ
dV67XW;x2;2;SXDyf>52nB&RI*aH21lK%x9-uT}R!wK=W7UrjRD0a;wbS!EuCfoX`s%karb?IZrW<JJG&hnUtWrL?nv2&qoVbv24ArW>+)q&#H?hzw|d7x=fqnsKPy>HCL2Tj|R>%7O1%LUT&C!e@+g2j8xOcBN9r?6;ahHAN7EXS#68!sXy=i_772RFPy5~&Wo7TS`+HJWY+FUOoCFSMmxo~54`Q`xf)GFgilJ^4}r+mAk{BSsg9b!?R{XW<Z)K}^(`<!lyEPRW{p0-nH0Iz2~F6k1(1l~_rE2J`9ls1EDeS`vT~e9t8^L@)or1-vr=V!O&oxoozUpUR3P##QwMysQYMd^<51*nt7|Dfa;B3s$rD7&oXas48I>5;nrIyAI?l-Z@D%AowZ%9%71~G%D)+RR>k}bg@{ig+Ktt#b8oc)*0g4ooL5CB{GxlE53sA3O;QH$A~P8*y4c={elWIE=bvW{J+mV_tQ?Gv@9QOlRA(N=4fSF=_Mrz
5HCe2^iK%Uty0-TQ?wn##S8}ImMT}%GePx51bE5%g9H1feIny&W$(*!3v4U2Zu`~hUyfa=Obn=>0l+)Nd&rqv1WW2WWiiq_8EML1=d4|+oG;1|Pb+i^rPm3s91g5ccvMT>o#5jv%Pa;IHB=~qnB?Qy)n^`Yva>`uEsAcUmNRKuCzkTKJ1R5_M&Clx;P$H7tu&>gVGL-6Mw$>jsq=tfz;R5(#b4k7wL!m@n9AQvFuz?r){l~E<5dq1&6bsZ6cyNS6U?j#W&^$Fof6z&i$_gT=e&iP5;;a-pcI1=Rb@XcJwtdYATY%gC4r!ia%bK<)*D=Z@rZ`n0s@tOVY|{_O#G73Fxm>j=Ho;{u87k&zhqq|!5MXo_Cplf-+!JCMf3_M0FRA6CXXtyr@egbO~jE>-dNb}hLAO}Ubvk>{TpbBL7Sjz&}h2u<IuJHHutHTn{5LgcF+lB0qpJYz{qCLH&}USAYKpL?Fcj!vvbsVwe;<`uvzC<_UxLi5T;@v
(RiWI=3+G1_NcMaLj&bY|4@j$AV}s|1rh|%E~YvMg-ofDPa|R#W}e`Phy#xJ7vfgA^?CGk55BmPCxfFxsh(vnazK`#=K^^=E%!zhgueTe?{)|5x!}~yzbqAP?WVc9K;4@GtOO&<G~zm9AmLd}43O$7YO*GPhEDzzfh$rqgWR=C*S!ndgyEGvTO8Y@m=4;{P+O(8Tx=i}B~o^7ZJ^GGed8;x04oUHz7!1YYC!BaSh?eBrwi<<@OGkMu$RuC>{AyzRORFEbbRbXQ8CS_Tqu-DJI}xn`BehXpO$Wq#xtf$@hO{T$;LAM_h7q8Cn@P{=E&i=ixIutTdd-d|Ime^$Ys;l6Bqo;R5gU$G-~vsAe5zMs&1jA0v2&G&d@v^Xc)~`O4Qftodp8plFmX%w}+iZSd=wg@)yvh04s=1u6iJ!yfTEfHiSG1W?DZUUQ|@?ssGsn^6>6%?)rDSncq#*TA7v*5UPK&lu{<kvbD>(9JLlb)a@eC`#{`Z2PO28
gG5NLGF|8sa<edZ43v2|-2S_p>t@ZyM!+(DKtUj3^bh3nmiQ?(RlGV*2a*L6i`1R0a*DZ$PG#;W0hWb`vpnx<mQ)|AV!DWTOO_^7ij2A@;%pybf7TvP0OM9;Ce$x#cx`ZMP*U|GQ$NCQ@sR(mx=IUpk=t*Q+qYdcOjh`+pd3MSblZ^xQK?*%Cdf=~g=;Hv46Y0tWmvA=z7(62t>nVBNsn_vjYn=MC`{NVeC$M$hA3QpC_q6&*_g9zcQ;a>o=aDqzqI*LuNcOkH=DWlye?KpTsdCF)}TQQ^B@<KL@qdtBjFusP%8K)wX)H3qM|F2)d&-32ZgZp?liR_U^B2s(k_w2s;d)j8@%!Y(Zoc9?Jv7=g6*9DMT%2gtJ93}bSvdmHb%2ZgegDXdw;?U1Q|WopCjm&K+bmCLGe|9+aj9vcRQQpxUAhVARvxrrM!u%5F^i>_<N^KDExN07puUlOtH}cT$={npZBIgWJ!?TzlckfgwbEj8)LxiReI>V
*mN44&ZETQBs!b?!v*9L>~Cd6fCnx~x@G!&VUsdd0OICk%3%q|t+Inld1g*)Ej+z;c#Q~&k2E&a+Mc*@StZ}Ec=CRfUXSMs?K)@DFML8d0}b$SIju*ev!@9beG=G{WIFg_TqTQui|w0SuqnYV4WjSuiO3RXq8$0}9Ohy6xakrndl-QP<J_P0tYH4*lgCU9H~ab7PZ&?&?)6$KVRSfy#~b$$%S;YT9w+iRVaQ)50RpvF7W-Ip8_ucOU#A(tN$c#cI-m{6=1ziFoZ${9`ZvcDK*Cr*5{_uTE;VimCXZ3zv>?BfEymY21}$v^7M;|*9?PhP(e>u_RH=;r&_vXUZf3UAf$N0#?+QD`3QKPr_Axt+dQn~?SzYQ~tBeRUIV$}=2Gursb)7!TUqzmPH`(BN9U4QvNTPbv$C|?UL48Qm6h}X(?6jl~!R3=aJb<-ulLL8sb_baKZM=osmpvs1YC|oq4Ki*{837|9FmF@1Z#7kl_AE?Z89a=pHF@nj
Ra>E?hJ#ZTr$L!{W#02`P;hLF`Y-PjO{|iJbiv-*bq$W&5x?67AUJB!M6hBMn2FA=+oA1i6Qfs%Hw5gKQVbs{=npR>taW}!#D*fHQ^!OxDL0XY+t69|8mi@^(Kx_zFn>ZeMiQw<%0U_wu_om@x0vWSf?M#Ez|sBPvxz!HNaE{{?MNmG-XdbK%HBE6Zd|7So|lX1Tm}3}cQw1di~cIZSaV5N$()ZJz60H1+A2Me*Tfyc3e<U)N4&A$$CKyD=y&TII8ROC<`tBlX)gRZFbM?*KbF9z^H~mpF!)>d^PXuZv2(GVSRrgaF9uZzNpveb1WWm*!n3sa0BW4pag=>5qmWBQ`~~2gWuToV=3>q-k7OAoWW?y3aH^a7wUP#jtQi{wpmp}^Qr&SD;dEgSbz-Vb08)%dh5D!uHTotqqvY)I?tcMSb$;^tO=Rn~z75;v1?!S&Jru2k9J5Yx%Q?6IKW{BP5L<`dj%uG#CoCl9OM}p#pMrH^u$k!S`pO7k
;;M!!L&Mj>w1X%7$i13`8L9<~U@D)MiJ28hP|PqI2o=taoJa|IWv$hTxBD@cJAdSIsecxBsl^Cr;towAkLH}Pw1Ca4_;`m6WQx_~{xw1Nh&UdY^FUFqfQ&rKke7#m-;C3|a^^(U|4H>DChP!9aJD(<u}<rfM}GK{(T0?J&Ghq^ay#0feDQ1wEWQY&CatYOx}Yw~k>lOy)Eq;$dK-r(SRvppW)+F=;P2c}>cPx=jhE(EG8AZ^AGcwO&OwO)uu{58Q&q?0MDfnL{kU!lCP^t$+l+)LbL)`B*lQ%uy=9lZDX<N;amyB3gPM5UFv9h+D3Jqmn|-crYOK5aoDAWU(A#6`u*8*-g?(YTdf9G~^|?3G=L(fiQSWQ=*ff-0_+%xqQ_4!&AjMzlsA0pEDOeV!V@LnfpF53bZ;H7>zF;p<$?FUr<6c%LzOl)-i4=sIee%9kK1^z7p)3W9imhphefrs0Qu4Uo0Ao`}E~#b~3P#<<-1nmOR2gebgbPbL
HCG#w%DB14p$FVo)wArtrXasN_-w>O?Aw@NcV5dKRs4mu@lGpZ_Pl>CXPb;Vxl-aHwVzMKY|~P&v+jws;8Fo;jwPE*>e%lRhJqek1ZCd^HB&5Nw%6C|Us<2^RThm<ur8>*fWPV~)%fd+vPGSYTmfq>ZUZfNrE{E07qI>H;}B)WH)KnkaxV0hw0+``jUy_`)8F;6O?mdb=xp2`S2F~~gotVFk0uWg18ttOpU=e<rjM$@C^A&Jfinv!M)jqG$R{?Br-y7tp_Q{&gzypg8H5&)E!tU%Ln<^D26plcr<sILxVX3?+<!hPPKX=|^ZrRN^vh5RvK+epb<VpPLKi{pw@S}Sb!cIh?tsVXk>avDx=p9Y5{k$(lR7e9zvU3ZJkqxiI%s_2CFqsn@o-5AQPV)}X>N^Ne{g<>#k!Pel<LuLugwmGJ5Wj<3X#lG-!#H@0@vs?X=NIrMD}ieN3v$wD*NHy8}ohc-$nGt6BauTH@LO~q`jPa+U9togqv%X
E;GwA<F{2UH#oGA*^`W(XDlO8`actk+`@y0nDQdl1o?n+im+h3jon5{8Oh9AnZT&QDVMs0OAF6>w5l!qU5V1GbyN@y^A+oFH01eNXe^)n)r!wLKcSD6Y86K8sQdu80EE7G$Izp$^heji)ef01Ta83yaq&}T;M8Q{jTj{a)?}aWo;w9%K^8R{?3OKCQG?H^I23Iiuhs(*ii``I7rai{SN3Ns0c7NcYsMx7?GYwt!PUpzNb?wivwACZh?igUh9{WYRR(L-fyq_RXYqUAqF&jF5i4kr_<5K3F@OfsUmlcG__TF-qopuu)HQ0KO5$HWH~^tA%!936!~l{R&F&#?T#2i0o%fe~jpm!QEEFQL{7QF@K_dE0{wp(w-*tE+D4c<7J<y@HBZJK=!H_h+yp9LPIl(^odu5-n@ltR7rZ(DVm~PD*?5!aRECyi_uh*!VR&2iJYnSqQ4aS&ml7SuPIExz)!Hdi8s4o@L4YNKk7XH?$88Dvk<!q;ct}*J>
T~KZcXUV5-&ZPI{N`|irqHA!=-#Sp_gWPcqQO3p&kOZork`0l?{P<?+qO)|iAjHyGZ(-JgM;1yOr73GEv71*2&c3}4tKsHR@YdYl;&pQWos0<O<aH)~C!7B{nDA$0%rhYr<><p26k!2lirKMsf8g7NId%{AsaCdvyx(3rm|WY^@fWVX(+`0z-2Gug3^!Y-n4U$hjMSd`3U$b2R?W$-5T`J9cY<I7oDH9D@!VfoHZG@`<;N56JzC5vC9@THV3i$NKJ%H8Cq)O<P=iPzt1^Ya6IjC!0Cni|;U}cwoGI!7QSCmb>U64kqVJ%q@s#?pulBzFbX`1t`(Q+VmB}ogL_&^0*X1|#z{1iZLhnYIN;!cl?JKOs=S1|-y$4|*TuL6T5_<G8v`N;%mcYrvWn#ihT&H&6zPRJ0Tl<*1jWqky>_W(x*qE)~$d#*gl4_`v!&;uwK@PMT<GWJXo~z`oBoU}o#B2k}5dSMjYo92<I(r4NzgBSiaGzQY>fTK0
sKKWQv#AG1;%WD!;ZXVuPml$|=1QFWGN+IA-&r>PIsQ0YMV|GL=eT}1E=kA8^dl~X*|@7-3$su+uy-idMkEdf(tyLLMgLICZ2m%@++jqYnBg;6K{v%ZhiC6bEB>YMX`k1B-L&J~uQZs-qOfP>r~`mE0%yDR)y*u43h^hE;CZ4dHu;DKwBQ7JwE9t?V(^07(nJ*J8O^L-h3-_ozK9bJ4=R@rZ$xi8+&1D|EE<Zh%BZlf+Kz*52z}aB?HeR18+|F848cpikMEm6mw==mJ*l4#YlR~IOJ>6Mp-UgZG_2;ABWks1c}S0^A!RN{6zk^?!5B1`w4|>u(*h0GdB*cWW1Be3;@$GcAk*ua4{-H$rmH2&gnmuc3=RcZ6c9A@#&H3-F11?Czi|$>#jp@^!ycN^Sb(Fk2hvlPVBWj7>e8YPOC+qF9w)lL@vbKWcQV^*)*9N_mQ>upoj!JaMZiwK^a0MWrTH09FGQkaRth$nHE1|d>WgvOo}9r?nxqC6
eop2i+vt<9g=v(q1P<ynoHWN+&aGch-i53o3>W_WI~xVnTL>Q7a`bYAv~>?6&hMrWq}t-}5K&`H(X$VXghgNN9MJ<jf@y1n_4WS!2V`&xpgRkL9>g~@;Bs5DEWW~aI-1b)l(vf}^7jQG!(p#I+>Z77ToQq<a`vzKQ7LItQL(9q3*(;94^siK$1bReEmy96a~863&#&S3va1zTS9$Uj*}g1fxiS!L+moQx);z5kN+8nH@um1`7&hp-L!0kQfRy6RRQI0qvJ&HE&O7hb^ALJ|SG>7)2X`CZXP>2Qyfm(PC3Q;wU_*#=xr9+<Uv4ql0$;t7z51tBZ(%Bc!h+KqZLO**2gbWezRhKMm=={K@)IR8=QW<m5_MXH#b-xy`k}1zxrGE6Xu);J>6Lus?{Zx=dHPY<s~v*<@(^qw2Gc-$D*80|j}%78rL*JOUvnp<3WSBSz|@<KE}*{E%We!H)c@B>H|K#;<uW7p6A+Fwg=eQ+Yw=`tA#YwyU?n9d
$w?_Cq4rj3DeEYSj{Lyv;+Nr^WwSd^gFU2+$_G9Ov*_}P_CX&%vWfkN#hWG(oL&xo<yc%ivF4EO%fJB*{sT9m^k1_i4cskD#D)E8g7jZPhjv%?5~|ebZos2u9d7#pI`2ADA_HR0L4S{75sQc^L}Ig=KL#{ljQ9`9)(q#cC4a%#?C<+&=3~r|DZQ>bN})@q8l~ME8)z&Mn$6y9)3z^kpN0?HF33g*%Dl^aNi9Gtb*viQW^vPBx*6hA6A&R(%&@!r-UPhO)O`Ha!=V4o%O{5-d%O)LUv07sQCHZ8Dn(M;V?K2ZX+^E5Eo(M^!52Z!M}dcB3y~Z2nL2}WzBu7PIus<sa2YF=kRt4HXFV90k?y#k8Qm^ERM$6RKFdLVv5o39G#X22ZVyp+;rco32=C!+$)cUb#!rE+p1KPXw)R|pg?|Nbn&LxpbRr6Qy>9!&zm;6%CtdP$O_ug&{+u;<qSrEuAW*TximnnBRD=&)fMl3~8Z4y+eF<BJx;LUm
Y3NX*I(;rj(4{t)q7j&lFURwA<=mhc;{VT$4e41)omZ)X@94+G8LYrg;Di{4w!yje&<eRD1XlQ-c@hZ=f=i&@$01Vrbs8WSO@1M{e1xC7f(go7xd<vUs8GY7mCe8WCEyB)hGJoIH<Q>HLbV-HrvfDWPjdPh^*lL(GDbx@y#^yl(v$=De4pPX@jX=kSG;W()MC0PBXe)7y#Q2|@KK{&gPbt^6>t%(9A1umAsXyPf5gvGi1Vf(?)Mdv(Cqr4;&fXNH)?Q&3~W)iDqL*dts)0cW0p>H9)Q?nK8lhL_V{$UM(Z#uih9qsNJ})-9vI(2fUgE-cvBU{%nyZ*#eXn#=Q;9*;cb97XcXZzy`d6q-4Q2&BWkjuSG%i|o9F*QRZvPo_Bbt9WVb52WxPqJ<QwGty<&SCJCBlKo};$KjaqSbCRXKWP1V%?RAUhkIVr*|!Ym~{moqVWAqRS(R2wRPQ}MNnv0c}LmEfKQ3}hT9@RVX65ObE}F3wA9y76oo
X4J*uEhK~7wjm1!`Z@tiQ;$;8$SwgIMf7llLDjAy7HfesGgJryq{tN*$iYDcRX;1Jr5RYrjzZPfhuOif+3SQhy~&sCwbG713MYz}@^ZX3JI9~v^rrq=tLUu(k{!-NI+7L`>u4MLMVX)_>M$RdlX*Q@Y!nQ3J<aGu3|g6-2l#Q&0K>y%sRtJ_18M_l1<}E>#-({`!y^l+xS?}ke6QVuj}yW)dFP-aLrJqgP}UH%=Ic4}2=rh%BcSQlC+zvw%CT(h`tLhK5upjeAe7+bbzyh4+0?bgjA=}<M3HN9NR)1f*82v76T%*K2``tKhmnJM%ES==G^}NBq<nr!CUYnH0dh;v{Q*d=7}wvgQq1E^u|Gf{E2TkgYyEoAz;h$_iFKv!<*ab}aoIDq6a&HZd@?=em>5HXvPgO)A|J+%@qxGetuZo*rUU4#XQ|lLsbPhh5IIyZ>MRDzB0m-#u^&jGLf^hgYkk4#S*ljn(<yj+DlR5z?C~%Hu0)cRg50kJ
_-8e0i$GE^SC(O?{}g~2<<^K93mz9F^6%K9RffsVw`G=(<BF^ax)!6D$mH+P2FdVkjwqrW+v=raURUU762B~0{(K*9hkCN6#wp=FW{f9xm!j~p3}Y6;dQ`+nuj+9(mdsgUK2?pg9I3v12dov^h#TRGI#8V(1RXpVp*Fcm1NR%{Pdw1B3!d%kM=$g=pliYdqD)b31cOs#h@zn(1cT`el7GGf<lT}4;yXYsts_$D!cEf)mA;6HSHw@9vQnc_&SizkjpFM#btbFNPjcqW1UN2Nx1Pj`q9=M1N$?;TE+gWqRGbtXmL#LzY|)AXhj^~Y;2K~pJQ;lVyAYrdS0^L`b00!|YipLY+bw^UbKK~EDs@l9;vP3m(T696-kq2k(%5Jja!z>8X36O_)eiIjBC>ZpA%)>;@XWamSOz;H{5QFX`!zk!UEmOiLFRRcoVC5H#;>O&G9xd5p))GfC{d<^h1G#uV2w#>Nq~AxS+{biG5a^j5>2NmAQ1`C6)eL(
K-OW1;xOC`EA%h^w2=>DoiMe7I(^QA(aCug$FD<2>uYx5Ku*iTaKclF3rrL@atk4*FJzi9UkKnXYo=+7vOek@Ts+GBwfG)hrWY3L!c^1Nc#rt_7nSk_B#u#6wFU7QhPn{2+Cjcj^`)_xr#X2j@a<tS;;M`Z1>TW>1Zrm!cSg8fZUD|Whj+jOi1&wo`Jqt=qYDezJh88v?^&d8IotGOls(eiR$X^e>=lgyGnNY%1`kDpJyKmRht!B4ls?hKo3f%&7eP=h`Fa_zBlBXd_^|xyPYr|{Nx#kd<D?0o<ZF%en@0<KH-gRCNUwXD(#G7mJXKeRF3860ybqT$5C@dN+sMnx&j52S0aU*6dq%Y(`%3_vg0z5EfLF!h+?Gds$x|;m5gqxo$TvcTJ8_j0W4(9Z`IpCa(Zg2Y?F7wc;-M%BIlk$FD<r*Acm3&7`Y+C%96={u4DrFt5X5a8NCjz~!UuOSxS2_8Vj)o6ShiR+Um5l6giN$Q_nyX)aqSVe
W;SQ@0%9fu!(14bmVFJP#@ECS$G-Llin{z@$E~@;D6cZ<w_`<shI8Bp_F<L&;J*SudDNjE8I(50oS<Que{;7bWtgTZE4DZuz_A#BE+45rs<Kpx0NM{u_1Kh#uWL5%Be_nbd5;=ze+zwuODfeT4Pf)MYoQchysGtpvNX7*3U80KBJug?aPL#j)Qsd@?FEQl=!4xUOOT8`G574`8gCR&jiTf}I~}BMbKX$uoJ3Tz1cPj&9}RN}Zw|O^<SAxUDpEir2|}_6Eg&Oj<gm4P6t|Cm!OYJJ9ZZ0$7CN@UQ|{d&JVRgal%=-djL2Pv1P}23G`(sPY2Nl99D1LQRq8_h_V)3@kpP<?<Xh>n*YliKn~5fr>3}$4fAok!4m5IzO|=NcIJK`*G4(GQVH8}F>dtOz+qng7#^r-)Wt^Go3|V>~^}sN6iaqvGbBAV%My}4$a?q{qcqsie@?wXXIteZ$hMsBgg6dce$bee14Oh~}36E%4za5x7Z3?%aSYi{A
4)&26P_JFSYl)T6GQkq>{Flsyq#W@D5p3q}NFAdi!qWJ8#aNE|s5_y(;T_oEJ*Cc7i|JEhwwn%Cxa)W0p@|07+F#$KBiaUjy-ra|w48!;{1PfWcwq5A7wsj!V1Zz>l9njVEEc$yQT`v_wD_KEDiKPX6YnE|!XIBOZ;M&Op1xzIgYriZ@7*qQHvVIIq6N@y<b9CsI>aysGOEs(3SW-m^|)v?oiGM+^e^2xd;lv9MBwOZ^vB1oV1gS?+fC`VK`#pi&<ti{Hx=%U1t|fptvuy5$AzRfBIE*HP?ezfIBH_quvAy~mr#Uhf8-{pa0v=Qk5}j8;KtN&&*1*fRcm3I%c?>MBF$ov3XlH8`w@4s#Gyflt<t4kRyV+BXpy=|-`I#z=Rk?8yBlQ6*v6ZXGOr$*f{8)e3eturEv#-Z+YE+kF~$)DV{0Bv=$T8e#tNa-W7P|2E~2nRK+A|Sy5ORUFuu3TlOWD0DsQHO?n<sZQ%%;97r)!f6|_@POk`s0
K7CZP5aqGRiocQ&n%{NK#p4jjZ7KyPt;bd}2%)e<ZqSgRM`)0(j#I%oXlG|XKUqE;5cYD<o0Y9etQ|akut3|KCY=s!T{~`?V}&y}knY_utx&6w3Z`@lp)M;3QAf)Z;{{^>qTSaiJ|u-XuYBL<Q4)-;lJTb%m45`&OMCU*+-SHBrkRKqv3>W&FbJ<>Ph{3-WR50F5yP}PNLq+1g43M?Mw$1lesS2cHLdz{U9W>|Gmk21gQmW1;nU{KqGsO|&CmBJ^utZovRRrNLKOkaktG{JTc)pyB+_i3iuOw9M>+%?$(2_!6?Pw-tz|;@)ourrG~^1?O#>04dk&U%WTJIjuIeZJo9SY;2WqA(Wr<)K6oP{^$o4>pYN+oVT*$y8iNZyEPU`&E{3|qhX5-G$+ctW?cr);t=PXd52vdH=4mK+@(2~e_ps^S#4(Z)*u=T%krDS2?cd!K04RjyGm2a)=ZAxT*;%E&tt=lZu7O_G&2b(2*Om1uoYNYb2)ZlaM
78kO3PWaeE@<;=+2Ck8y3s%q%{cKEPsY(`!-%lw0Ua=03LD1&9zQ7Mo#I%nL{y-w!RaDfga@o#^w$qeVjls(?dT)bt_|38Xm<HH*1-~{#!CoQjD=QEu-3%^%j`}+mz{Yb-S%^1>H{Lmo`X7;OymSt0A=QbWmtL;SCQPoFB;QirA2q#A)sLw>tki-AGQs8wRxn10lF+Ob>c1ip!T<93>Uk0xC~{oA=xRM}94sg7qC%P%x}Ja*5;jjS@S%q0hwVI~267LAl?F;4%IR}`cFvgNcCqrWgV4n6v5)yC#yU6m=OdSi=7wo*AEg(KhBT4Uya}r&*$mI?;qt~RQfJm%MAnOc`F>nJ{rpBfaj(s^gzbSpJBdRwE<jmmV(-4&Od4>eOlN2?;oMl4O#R!=y7oX_4!*xkS`K+i;@}oZ-57-CtsI<W&jsVP`eZ5OEt_2|I*og!FEL^xI|z$XBem9iMa^9$H&Wm1>sdd7^}_iHXimr#xX1vKJ4mf`V;Q5K
bd?G}sEDzT0?Y5{%VSe__C=p_e#ie{OA<sMM9Y5V8z6H$6%|37l=wI4RWz-7iCw6NFcXbP=B5YccClQP=kg7%K+R6S6+R)qE&O4CIU0b!4mf9+1ymD)igNK{FDIm4>1-&2nz8|UeiSiOQs0O%)Av{6W`j$l<bBduwGmp*3CxWYJl-8G^YBkZ!<He;M|Qm*JYnt~u7V(%D*!E+dS;A`TSqDf6r^MkyJ!*=(l$vCMDK<<{d~V;gSnnGxv9d3wu3_edra<5RZ?XWWGM$PIn~LuX$)4?j>J$s&H5?(p#}X2<9;Fgx$cpB59KQ>`MZk~5*{ql08Gy!x_kKHr3<70qk?CLWwC~wYE%Ol72Ivpxk#h~kz+)ou$snN^XhI2QQHaQ?YHPA;7$j19>)rtL-+*n{LGFB9d{Vs13`}F%m^vsK|?VKdx-eIlkUm#&6Y<vfW_-QoQNaVOH&kn1~svH1`?^RQyC;gCrrg$DbEhAC;b)L52PW#Zzoniu$mhB
y=Ebzek+T~Ac~nH9g8;B78kbEa^i^zb9AQ{XUlTHL^X3Ey3>fDPtsv|!ZGpNruAGJmSONTjkG=+ZeWJIq7f=hLyr0o{0G&GZIHka>2e^(j-pR_q^IFB>)KOWpdT6M@CyWAR0h|X*^;&~0JxE-KKIq?##Jjo$2Y<NzdcsU!D+m4RWib^%#$NMH%GM=0FkGayW56RBsaA*AV_{}LdZE6Gblv_X+l7dzyw_3@=Ffx&)uDZMczk0e_>xM;gn73{uPg`xP%v6Ab}HlBarVArR5ezy(xGqq_-yo)W{1!Y}|})5lzU@WAI8VlDC;Bp<TLvg!sdM4|*2MfOwmevLNy^J9*8A7|6h<SABtVjXOn2l7!%J(RuBjK|3U=u-C$_9b;9JktBqFbdXd@=FZ^uqJjqmv3=17#Dz9<JE_Y39`{iG-2fI|;nV2=h-=b&lhtA6@(6`|s)e0@oW!hb%SR%)DGP<_LyL;?F_MIm>#fw<e87_M6!mueu1~AOOP&>~
heGdRJbs(GKuJI;mQ#{Q#fZUB1Lf6QID6py3LKbT>5gcu1sb(q=D*ENj{e)hV$N3Yoh)Pn*}kr~3~>9|$vBe89|5j4d%-;!`QYfI=Kd&$+e*l6zS~2b*o7D-Z==cO!A_#4*Bi65rYAvUk5vdJ%KD67kB*~oAWVYnrGL!4Y_GW<%+lTMZx91BsHWp#tl!^T`}EjEL=0?sQ#C7$Ea=;azA}`X|Hz4?#q0?mpBUo#5t{hzBwnFl)fyD(QZ^$z!~Y@-kNxILT4;?X6XkmbD^i1$h28g|$17F?MaiJtE5j)ZA5LyyR#4r~+jrE6m=N$#^>YzbZ51z(9Uk+HJX$#<zt4h-jF~!@INf1C7$1_*d8JuO66hfk*Mg}m>aaLUJ;w2{FJC8+{tiqqD<#Q`(_Ht^Fn?@g-V)-2Nl1Gd_&pyVhUm}O<O9{pbPX3_bnIo`ft-vXbdNR8E;>u^0yfnGC9=Of63Q20f~Wgc_ush7Bat4kCXs~w>_dShXmPHL
os72OALDSUSx%BDdpdS``_>M=!ose9c~*6nxrXFdSO3(p6|&jXPc=^5v?D#!gJct9w=tC<$8>f$d4dkKlJDf`pYivHuOHPl=t6*ZV>Aj4S0wzr`<d?xOd;q%hO`|TZt{hSFibxX$KaF}oA?Wn=m1gSn?@GYo`~jN8|J}hUs?NVP}Ew1w;Fv5CrFs&Bs#dQIIt1N{90*J6LaZGG*qhC(DzlUPf-?I-|>kA9m(%X7p{m1ty^~}E58mZ5~^%@_|-GnZDhlkR3U+?jj~!AO}$m^!?KhLmfRr9e@EdFXJh+5VGTwxFwiUD<;di?uqn98S>#)Xis2GNTvw!R6!LqH=#XkueNX;%K9eSSqTdE*<;IeO@QtjAP2_;tTK8!;=xI2VjCoIfx7!W`)YIxt)o3G;LC~cc-7$J99EUho`mj$w7StV_*eVVXTbr>D_z7c9+qhRu1;7!CDGlt9K*0~(;1j*~^62=XKw}4|;7^0!I(lJH#ZhD5G|tN}ORthL
>iKg70uH>v`{TqFQP!X08#e2F*=WJws9z#z3|5&~@ZrHnyq^)Hyt~#o^U}49H%<zIMEHl3Q%|XfCWp)A(>F-+c}k7@u{F^U=JUh^ui7jy@@-pro3l1(-G0~L06^*BM{7?OY2Fs25|`{3XULdB<1J46OHi&7!psPJ_Ag=dT7L}poNv}PZa_Lmz%EuD?>Ik>WFXP808545u+KoP!O0=|xUo>FSh`~O_aha^$szBGTt8AoV@a3LtC;Uta?3jBY|dkYsa=zA##HH~Nm!AynDq4?Y^x8*HIbfCKRjQm5C*8$`bq?pPYB@P0tTVoR@hz6)+Q@I+IygZZb)LpNPl?s)Q2j&%9Y?+K9+OqKsd+sxJ|KaNsCULzieORR;)v>CzNWv`%W>)%CI<~!)8n&0@{^7;`}reO||^}!7AU3^vJ5tZM#+nU`p1XysBMYCBM${(0QfuyUzW{j-yKAAJ|<Izs6z{3~~aH^<G+~Of0qI{|rB0+Pj`qJ{!~qTRMyJ
Xmqy9E<+f$^+#I1(BM&8Sxk^qjBgJTfeZoBfS|R3Kn@k~C5r}WcQKeD8IDboZoOQI5VTsuq;W6KX2kFF8RDa><#Pf`jsbQG1-E$<t8t#bZZIqfndE&VyNG7jve=x8GC53W$0;op${w*TKFHD@p44igaO5pJ&ooDG)PBSy^Q^ay_MvWfM9QlEc9a3#tkY!l6J^Gnkk(>m!(s7qPpVqN0C1Lim`Bh5Evtb8Ju!2~<T)Pa(Z`V%r0XkNZG1>0sAd-RWN;da>}CmdKM|NQFEucliiP>6M8{Gjk8H-={@PfO2KUqYM6MS8pRy;X))K_rg5_zeuFCW=Q`8>t&?XBsfMWxVg}#1=MP6CQ!@Hy6Rtzty%L`LmrTfrTpcmO(Qj~9ImisToh9!wA;;ckD(4W-gF8$RtrVPC@eR~R*G>L@doL=H+V<&9*I$m@s{Ho%QY5qcCCzxqyr77gi-0YhaE7x>|RNBfklo=u!49+sGq<8Jub;l=`nei1`EUv>z
?MgLb1A%G5iYK8g9fRz1MoneWkI82TYJ-p#rK^nR<LNu(B5*=S@ZShkc@6wjRtJgeX)aoBPlx$ybB+~diKHYAh)7fC(L_GNd7tl}53D>nTUjBP!V;Ucn|SHG`wN$?j6CvjZ+RNz3EDgr-}6HD#W7b;DtM^^bdnbt1dykX7UzCPS|kSmtO7kPO9iF_oR)Ibu1$Bdkv)7`Tr){Yvk?_$s^4Po5<y%Js`?(Z?x5szv2Yvt?EICT0pnKu3|xa$y)>j*%-e=KH0^jT4xV*|QIKu1&b}`0L*r+LBKrA}P{u46K_*`U3%`RIktlP1uM5n5H{ZZ!+2stl3!p|sps$Q970QwJ&8fo@hvZPeg(tc=(j;m`{fN0jqCh<CC9Go!g2wD$@(oD<OsdEka5>ofBNRs$A#y;w9OXj3wcG8xJ;FHbH@h65sMGC3s5W*wXdbLMnT=ELR3Zr%%<B<_PA@6QjMc-2VYp1fp-0U-GyY%g=+8y2pb%FcqQu4OuDpZi
4h-XquQ96iR=vr2<lD97y8YNUOi<@PVMF4$+Jb;svn+i`i)7FSZr9X?DPUZQT@!gEwe#?IqxE3_K_@i<J;EI{9puvm6iWo*X7Nx#w`D1Twp-e7TS04>jLb|%4T8xD`1KlzA7BGjdqva8FqHFF<7iFAoYpw9jr0F#`GXg6$SQO3J8J;lluHSjJJ<vp*NHyC@$cSysov_j!GUc}tC6Q7KalYqe6}P-m4l+O>i<4G0=7snD+(y}_CFr3Zx0&`#b^G}#s;{c7m>aMCOZ#ZPdOm8w7U#1soN5wCfI<_dw30i7bh8ZpeJA}h;omHaf--$#6yxOiv|0i5U)s0eN6(=%dirlh+^gVZ_EjyL@*(hp2a~*O<!SaQ2N8-`igcXlzLD|WhnXFM5mQut=y$JKQaN+v#uC-8%o|U$Mv=@_Q)=Z1&}7IbzCVD7xbE|PS}OJK2S9otYm6;G#wQ6s|)s0QLTl_Y|vg1DH$rCg^bnsr=Qv<T>cr_A;vfq;RAjt
j^tyK8s!Cq1a*%RwZpGs3YLV*RzEwU8`_~99xXqXjxqa>I?o{INn9BFlFdym!?Q;T+RqD&5s$WB;v~ksfRFX*oHFCY%6G?}^1;x933d6H|IQT6r?#9#{+XZXhTufUP1%8Ll69$vX!c>AIZ(g!J5QR*DJ;eFk9X4P5i|AD5Gd=^Nrw5!W5QX-MC*Wh(*+X`s{e%!1)-=X$xa}5V*Wj+xpo~M81X-0!$JG}B`1RwKkX3WWt;nx27XJdMI$#3aFv3ptSCSaAOB2yS3}=NyI)kyvS#J_0rE}h`)2;fz-Z;6V;!_frSxYCGks)~z8GMa>h@gya4f(QWY$qs6dSEs&gi6ha*|(1>aKrpnC+#C<&PPLHwQf%SY99*?0%s5u1@nfDwp$wbg8vXK)_vU)yp8-_>K>h5?)lIVmx<aapdjlS{SBNV{9(#?Ld&g2880s64=W82bjMc*Tiq_g>8ViLfFqP1%7iuDR9_enBdMmv<$nw%pThc7UE(Ew-e@z
2f`1q5i3E=m-ETK-KVY7ZB3YGt&|r7j0>%kiH;U0a=>A-xf<Q+Sl@7zy|in5nlbhZD%BmE983!VFWKpDc=;(AIt4!VDa?Y|n(mbp<jzN9SxnXm5hY+r8x%Y38>$_PS1XmZN}2VRhak=o%_Z3j(L#6asX<D*hI}C3k+-V*G2*FqHeD4;|01R_Zz2g`NPGD8d(lQ>DKdWKR&Sx@GPe0%C!fUGuUgz8l(X)H-Ox-J3q}l52;RlEaNe2Ia4}^zExRqh%&4Hhq{7q0J!xLC_({z-#LNYLhAlQtM;4irORLTJ#b1|*M@p*G@BA&|0?8s<^#?(GmmQ$34ctX_)FWgC{HJ<9f~lWc)ThPazaiS*{TwB?iyd3;GFKZ1m|cWMB%c1#fgJv}(p$VZVzR7jsE4k2OxjLv7G~)$EB?b&&?;(4UK{zGLJn}EGts^`O$;lGp}AtOZ6&Qa@bAS?M($7C>O#e*3rK!>c{K~T3NT4KBAz{f9E5}Xu91%k2j(OL
CK;6XNpWeeYx4%f*`M*AKM1#@5uh!-NH@?7Bgl~dufmGxK^y+)!Mt<Z&j}6;VwtInhd(MDbfHvPWuAp3emSlstvV#QdbjGlmnCs2<wQVuobpIi2F3A`73!EX2l?)@j)QgXuEkgn|96=jcm;6F3M;Dnog7SV+1$248=v#*$HiknWSp+yUiCd2zxk~KGl2*de$E#v0Do-4v*d$0K>3R3^oYy2m7-^MnA5t6E5Xf9Z#<lR>8=Zt2|_IsKz&Qg-OQD|it9gnqk1$7^p+Xcj*%9y;c952B>^(k3G1_LxBX{`-bpX2n*~02^lnk%%$q1vhZ_n2!2+~ChZFUc4Eo)bSkowMZ&YE#uD#7vlZ87?b@a){vbU9r%H-GB$ja1f@sVh{$}fov$WHP`Y;6pZ9S~}v?9g^kG%PRBOL^b+PZ?-8q&8jSfA;HS$XN)FDL>DVV#AGuMD9AqC~a~6t*l$N537ABonm<Dz}we3<l4qA<VRUmcHq>kys2c)0qmMK
741~iQOyPWq^fsaR>ji7W!Sa?55VlBaXod)jVm`+$q2J1=pnTWR8W93h$8n>@MR;bWM$cN`4!+dbRhBeasCe?$pA)2GCCfu|Ik>@3=0ITE^3NB3c=ntOKSdnOW*ADileT`%*^u<ve7>yU5tlX8v7nND{Ls%6D9x|c}4<<r<e9ojS_=0IG`E*l)*1)4Mi|g?Txb(9ZNLL)avV&Pba@)vPgV1yMZh?QVQF16-TS29b?1P=k#-#gvyHBNpup2AI3BK;j(ubsar>j`+0L*9a6gLa2XH2gQS@xOp5*;DV-VJLS-pxRc0GF$rAl#&pxjUAq&0U&``QYyX}1B^|o;qf4`UPu$Y!nDQ+WKa(75b5Hb>0>CqhFe_7MaL}r08*5r*!i6WW4wi)C?r|Iu9<eEl7-ftzsiPZ<><S$CLOu8(aM43IN2U7)qBmKw&s>X;=FLSW}tmr_VF(3WyNSfCp(h|jbwUpwdm?FV`V@pRB?_g~AB?5}d&h`ouLg=6I
>(8t^0qny^h;!2`sIJMT?z8?3`mk0p5t6GUOE(r6SArvLUG#|H1Lcs8(_Zn&+Ovi8utwBkfD15bmsV|~m{~>Xt&9s>ndp`-AFo8J6stmK(@B+&LiYkc)}>N{s6y+0?#{&OpOr<E0bHLnYYp}(uq~B7Eq9E~$#2aZIAN->Sy}`26EziB^~ujgjWuqi1bm`eOPm`v&Z_I<wzU+<0v7y(OE1JD4p^Dm29Jn+YN`j3>XE&eQK=}6cZpSAQF<x3QUuZ3@ozN^nLK8irBwFV4MBPIxz*~&|MF=dKZx9iV2}egqs`RpuTI=)-`t!5BU;+}=1tRXD;VL*kGM^OXwr%NuZ^ylUpQ3G%?`~%O5D+#)+RX7V<UEHGOV%Ce7<HsK86r3QEzgP!|q)?<Qtzd$N;#-p@1jKITtd5TF?_63GxQ4YhXxF6=FZ>KYeDyOU`?>@VLgxHzUaj*V1Cr{8Car{f3Y+_#bsP01dB{Vby#BSaGJ@w<B63QtC5RDdi<t
t?fdmK{5Pv75_7b@nPC8kOM)?$wa7I!t{UghOes&-N)q&rLX^Rw-RMKm0CUNBTFyt4V(ZO`qN0E!|>UzZRXlqqQQ4i>=XFR<fY-me@;D2((1otR=w8{W)h~hrXI0RrGl5c<OV#~M%DnD-o$s98^wbjJ6Fai_kNy;gS}lk|EodqpE5$TZ=}Rz_zU9dz~^;aklDaPmEeS=%b`G|s1a63wF!}=G{k9$CS<J(^SQH=D(_zHl>#FJVI5_<t`qTBlpt_Jvn*|PU94dORc56N>u`%tMoTHs7&0VoZ&t+M?}v|rs|Vunb=|DM!LAlWmVm})B4kPnp9Tw2CNfYRmb-1a5s|?u2davA3)gb1imWep57ilkB+v7_F?|gY(q|*u$R#$k>aE@a2Bu$F*>tJOG}ca&XU+%WBTSTx&6>TOEY%Vtx!PQDxDh|Y__kvy<dsjVLNqqUQBw*cx=@B9gOxx~@YLRJy(SXwKtBg3$M*x=@}!)!k5>oJtG4Fz(w!G5
b@nn3l#AKp8*Q)gf(?IqWfDY{9pUTBBD9<*i&Pzn(^;$!M*#_XG+7mvO}e__(Iu*G{P;+(2^MKRV#xTK%k87f^HDn;u6%Qtx|smCWQ~?=KL3^k=T89I2abP6kMejJ1tbs!VEoQyPA<de^UpuO`*1$I4<tR;tKG&nrw~bBH4X=$5-WTl2C@`u>05%hj<XM;q>dCvBN&i6jo|8=CB^t@F7YF!&9hi3TCAl_aHrrVT=CRp+}fShkAeTLag${3a{Q8P(D6^D&t_z37_jCFsi&zM$JyW<2g_u29*yLea2@P896U}C#1+avAv)Eg6V`TczL}Sa)iOymf{oy7kTSUW*;(G3L9R9P>1dXCuy-q$aDMiu_zxsV@f0U@jTtfTGh>$lH9>BhW*c^bm9kZ|$!N~h3sYHDW>9G@6CX}pI^Jw>oY!4^a9w(4xwlo@uIefsDJO*B@|$Az)S3rww2YWVw}J&z&*Cg5HM%*dug;)d-?|dkTX`J1Hv#^w{xMkn
j=z9?*+68m*k^E0T0P;fHr8mVtGiSoT!hID1Z78FcA6OK=Ny`mq#}#9yZ64sKq=`(S)L1^w|wTNcDj0Bt?d4Dy}}JyQA-TKxM!KMi9I@&*=6Dw%e&|GLUNZRe?Kz}H7@@3jLzP%Bq*+7D34xId-;7N|MFfpR|p2DOVOnDzC8VG^%l(a;wGKoxwtSbq^qpVNKpZ%m+jw98uySB&9tzu*%xiq>?-FNZzwB7w)+Xes|Klh!o!??+KBK4UXF63LIWZAiA%(hr{!&KEt#aPdEl!z&RU6GrH1vpetymG-hmU!(}Np7{9{W`?ipE^ngMJeBrl1xU^vDPcNaJo)wt7~Ng%|NBoYq;g`_`Q>~`pQgU^H9T`EN}()r|g04xkTFF`G<TZ6Y5;&$xrok0I7_5~zF7YRuPU7)%zND%=B7v`8NwvgE%z7*e&;~(aX8w?i$##6D5ZxE?E(KeUWJov;bBy*=I^it);I9jd7bC9A{GH`Cz3xGgA0OZEvU!Hlp
>|w$zP?%v3w+QExy&q+ip55h?T1k2L+Z)3$L2+VqQ>ce2K@2i|zxg9go6A|DgfBXOSu*AQQNrD0f+>Aw=|qS#!HWd{0??Zl@p0GDtsx0g{X3+2YWNxVSF4_%iSEf4dL@3D3jBV)l(7|=AdSF1(ihu4tMYD$47_n_T6oFdv%3_sbISHa)O>Uv@;JVU+P1h_N=-sG))Fd;B5h7z%?@59H=tiIOI%M79$H;$7aYG?hvi{lV*}{tH#If~>K2pd5zEOV6~VZRU{);M>_^?3jGclHLBvo0wHg$lzQFYcC3kgM)mZ#*SZ>*yRrHr)i8cGfo>Nr(wvfoPr26R*%X&O0`mR{gyq?m2aFaN^vi{UN<F49xnx~ImnRp+ZVoGV%{r{TDa5MSa;G8CZw<qo>!m2@Aimkt*szfHJ^;FR~DbhTJ@12e|IS<%;)J4>9vZNUnrcA8|SHUFgYJ;V{!+NtU1=b6)-C)8QaY5-x8KKtvQteW`je6AQzH;pylloL2
y0}btuX45o3@vYK7rZL%>{HMInOdGm=r$M!-52XR*;aQjfWwDbx;l#duPyR#K6@&2?#xnnUDBeHIgwwDX#8W^nHKamAFQS#nJcTtP~*f#nhha9&TRf1jn0Nc6MOrN7th4pppqszWdQu5*KkFw^b|yBr5ElA6MKpUz1Sx)B+lfscVE9=FFUw$wMd|SDW&pW4e?XbknGI7#~orbL0lSJ@{OXxW9C(L+o%zFI6X08pI;f6=u$XY!8T=%UCxHtI~VN}<Y~1@4mYj&W*XYfkDEv(r(9@kG{eCzT6q&XLP=5UvjJYJNDMAnleTcC7Y5FA_ck4L`gQI&9i{PhbRvn-uEw4Za87jsjgH1Y-7?h{C{$QeZN5guXRtJX*yj!kT#S``iis6{XSVHVpT6yX%koB1Rg(#gVo>3B#hfE&!G;fuP(O=ZCY`P~4!A@sH)^S#@j+6}E&9mG=Vd<B)HzOg7^k!bo(IFwfF0Sj==IRGb71}n6oDqe@N9QMsDQZk
eb9q8*<+C79{+0Kc=o2>KfVf;2qM@Ydf2j#n&CmV^>rw=((5AyqxY}i%!7+!_pcN^yCJ8&8lCA+2ljT~WKf-ApJ>1z_}$qn>eMn+akl+yhaV>dx`m+|{Rl6Kv9H@lvvYH3eiu_%xqd1fLWfc0GCyDfML=+<4}_E<J(syhAYeu@pLOL{Ite?bw0bkNj5o9#w;Pq#>}Vm&BU&+zbe;|%80fUisIC<~#j^F0rxxDl@PjZ8s>|K)g~m2Pz}dlkaR2l+DKOX*6X(^;D2KoKDSu9}kq2i7llBYu+?q23d*oSFgbZ32%IZgJ8uUW9b>oI)K0gfo7~^#(&62b?6Yk};#)TMOR6RhH9Q$u_o?r_umw0c%3DJ-E-!!RDR$rGrp|W56kmdihR!7`QLD?C&_A2fO>w$_!Z{?GD(X}zxTEzMb8x>T<V(6G=xB=F7=mggj=8B`$;f85oJxWTmrwfRU|A{#r{UU$aL*ZK+jNUH#GdlI6%;w)EktD{eUs!{-
`7FJ|mQyEp@T2XGrH$YW)gE#uLfJXcvwxooabSzGhr(&0O_GbsIA{a4ih`2YgR296E<>&5)!Ds~12E0LbOb}PE-x8XW{z_0HFZO3sBK{}-F&WAl+9YS!G|RH`|u=bfvDh;oc_cL4wnI(z)%OF-hH-uRgF`;vx}b}zlk+$hv<IGlY4m7uw3EG2w)uBQDV+Gz4sQrct3glqvbNkm7tf5OyU)lIdSkTa--&bF;}V<R}1dZDolaz;%N%tJIA~KD?wwNkDFr(DeyG{L38tyjifQ{Qg&y4R&vL%4FynDNs(|^wBMk}A~r)XrBDC^K^%lmF4qc<bMp0WQ`%FBDW1P@h*wbu`vwbmTsT1RLhzJHsZUN+G?D))&$^j#ly2G?J|U~|pm9t}9QmN0dsYeG=j!~zj#IDLA(@ub-Gty|vmbz4I3zU5Ndpk_n0ZE>`F>&hoW%y+ltO>bMVR<iy3TXQPx0As*nn3MTz*)~)prrZ=QSZq8!6mi7*H0l#JBU3
juNe;@)0O$puZH)KvSvc4%jsaXct`9Rpc%EU^fU+4v*sgdBB__wgGnh-}A`;w2C`+Ybp0M-k*xo63^H9gwXHcxSzY8G1o^RKWC1r$At^E{nO_Tm<XbXy-hUiG{mSZ^6=6jCn}Dvl}#^O6eh)4-A0}wx?YC;=S#3H4BnCsmCUIJlJ(0g$gY1;cZqN7qWIw$S@tP)2Z^+M&^?84p&sm3kly4_XvB1-XOY@_pd)F^zi4(jHmhymCT=2hK^aJbCc}vq&l8z$&4mTV+HHJEO)V>_4Z#_q4;$(3tZ2Dn{kR1GC^hTAVS)L2xd<N`HY=fz#3mHkoz7Sqry-c^dq|`sssk7tNde46ba@zNp8PsM9$w;wiu#m0`bGKvKoJ^65TSTa9di$IB_`z>&i?S09?@s6z>i7udN3cE4%lZ7JlP}6lwqvdgGl!$pZ8!*58*1Cz7idz_h2)(=08{FDG=<?q(cgnZ6~5$@%(I1h^zK3?xgtHQL5_1+`JuSa;Bcj
zM|X@Uhw{9A%TEIHkbdUBR;mv${ybtzm6;>?LK1O8C}#FKENH}LHxpPNrgVyQadN?Q-}>AxbmsjsvyD5vp<giyKh}nJw&_3Sq0(U?jP@!;g?D0i@4ws)2YV3DUd?tU(*bll*fx1$Wr0a#it@hE$+AWn^i9tq&zC=;~8h@<Gz88W5Nk=ZB7ED@;O@IrRR*lT;I?EXAI{&V5rN&DEtSyf@EW~2TnrP4~KeC5_(^R-JCbikv3?s>c6>{N*QMANcEq0*iT)*G?YxaS=s)$gdQ-!Mq5c$Au5as*z0L5qj#@GTc>Jgfq^iiW$NCWi#t*(zEk&-O>K$xLNWV(Beg@O(N0pazAlewTzk!U;u)$Hk>C0w#`M41wJHT~bKH$snZ|V6MfY#+DM15cc03q-lltJZcU|k4dYk~VitYA=Gy09Ycsb&LF-w6d!penSO?7u`Zn0RIlf3<4D-qHf`@keg49Loj?8s!90DG8W|G=1&VW%$6{o>G$%i1&`qZ?k+
A6&W=zSA4W+xgiKmvj5;Mzn`eF(A}Mg=eS2U*;wzuE?dRJrS5$M1V48b{Wd`&#7~R-rf*xRk$tGoqWUtb2mLM;swRKmkVlxX{>K8`M0OCvr_Edi}*Fjl(Am0{+TZ9x{WY887R0WKMGfZZxo4_>?mP45LIVJ)Gh{E2J;h;{q*7o4E`)T6B-VI@`k>pS{;|ALdi-PdwF`?4bv2lFZkFhjBl|(NK-ZQ%g8A~=<}TBWP|O~2~xd3UZL)}?j_fV+Xl4Ul7tC-k?!)V#r?_$PcPFgYnO`}mDc`)&~^MLuF#d>#Z4wDB76h>Vn#auH&>RsxJM()?Gn2Jg$004Q6Nbl5R!yn@b7itD5oO(+tj6Dycz2!XZ%@mgwXnU4sT&L>y?m5|If0OXo7FpPZYKr4ICWjxC0Np#nhJzf4dAUlWUNjceY280yED5At20)U?I496*;EPx`*r%i%%&u{#OE)TkURZotPHIe2)cn2~F4E(69Xb?D+-^q@gLg`s%$-
DFc5G9e+rCff1~0o$7$ye8n2JXiIH7DI)U>&6cU-BHJF&4Lu_;820c9c)FJq-T5!I<x%tF<S~rsH2zCk^WlDZGyM2rb(1-=-|aNM9(K8S0y6>u3*^9>c39z%Ue%1RliW>OX`wgY7~JPXuHy)vCPtj_UCG|ZUZg%>I_Wj_j6M564>9VYQ^bNOKKij?QpF$kl&5O9w@*B!o$kUqa8&Fw8bi@(F!G|}>1Y9rVcs&0ovQS0AZxUpb6#)r*8!$-3-<41_Wa1DEeALdBJsGxy(AY^#9e#IJm+SYKU2=Vbk2?)8%d#Kup;N!7l!f72GLjv;rMZ19JEjr$8{d`FjN67aVeu}C8b+NQW}d#Wq_uyQWXb7{%m?c$!%Wn84PSBV663w4uSw!m8jsywBF2j<bNNF&+t%N5k}L^=FZQnyjgiXye0Zc=J}5M)9ce8yhU05Sn~V)tqygUcR_NLhw?0^U^x6dN_}LJ!Vr3^f2|->$T}lySD@(cATV08?vo)>
&zf^8xJ)0ABMzU!iOkxY-;TbpyCH$amCvi<3ZiC+=g%a?`0r-Ipt=*r%-WLQmHd>844&LMW@kM}*K8}fV^@10s7VjrzQ_oIT{3F6$BD)+rP9%&-Ga+2!-y?55=O*&mIR)YzmXeJy-VAxj#wD!Oxs|G9c^uj$PNBqu<BU=%!%Ishj){{rQ3-jolV${V3A|w?Yc`=_;$DZ<7B_;XA4Lr-=(HISa53s9oyW>BeWs!zywf<XkGvCAVdc>akI4kAoqT)R;5Ue?J5~WDq~TGsgQ<qO1$gB7M1a0<;U3<&{Q2rMrzZTTB|4~6}}2{tSRDcDh+r&1e?G){$uJa>Ec|ZG%ezE_Xp!}9F2}(@$0-P0e*WF9sY{Oouf(Ib6sLIrC?%QnLiinbx9-w<T|o|<%}#r&gqfO&KA&!pg@}HC&~4qW}?4NK<>L@9!3Dd{sbsl_I5M?k~DK!zh?opEh~huX<i0NVRvO0hYes|@D%c^xXPXR*Z4QaT*idnV0WM{
lW{6InY25mzsU5NomAPl56(NB1nSg$oKgwLIO@<M>XpNB!%L!<?>(9sQ-9^*ML07YWs$EBNoI!e=BO}m#X|d|wiOOzD%>fG9rRoto@hLx<0JYVUeq2U%G;~mKmuj@iQoM$KxRx^8A7Kf?Wasc`~@|z(X@gDC>b!Qa1B0^^@ZmMA)kZ6CSbQEU9Ie!9;L(j#~4m}ydFq!zx%>I_<;Hi1-%K)=5mcuK-o}lOE1sPphqMT9^14HNW7ZZ<JT~q(qFffWxux*Z(&8XKc3<SQ4E?Z?s}sFU_y<eYk<L>)uuQSYqIqkj)2gpxFZTocxt1RfC0KpKgH_{wm09EOb&g!iy#)u|5U}sqjL1!L-aoGfR#t?@T*g?`S#Oed`-1jYV<2>=P>%aM`GC2XQr!mf^le+;(b9`L+)N+zCdt}G=P}sS7?+d%~;Q}A#pVr(p%Cix&Qz}z6{r{u2s5}N!##?ZEXEeD4%GRjVOCq&}!6EYqQc{(M1x$s&%eX6S4+h
aK20QbFaS7h2j?9Fll}|EG{3P^HaD$-U_*~bYzNxr=DR!Bfk9kXI0DaoV^~|MzP5UVlBVKZ8_8YZ<(FX(EfFaoNR_#K1(K*YANDn!ehj;8;%DMUuFa%`jSap9%E+MupNYr#ftEV&?jC1;9}LH;)QcYYzmnR@(ty2EtAHw7%WCqIR5wT5F%-4HIOzvPGr0_>`N2g6CqBYyfawT_l?=@QaU|=B(T8XkauYdMEUoA3lGjTQLYM1`Ph>qn`@Mj%f#4(Z(hw`f<+=vp*Va`$b#4*D;FRcvY{qbxP8Uwz0lK!;vs66;ag43mdXytP5=r+r$kdloLf7ERfErB5O*2oBJ@yU9^mV|=?9dt!PnHNOS}ake;x?ODaq@p?Py<(aO~Gdo3ozK`b73G>@8LIJa`0jY@)U!6N!;8Sx8h+oLQgcaj~}$BUt95wQaU8t6v%~siZZVfC`gqSa{<8I8`QB%{t@Ju8UwYil7W$*q|v|^Zpmk^!DsZ)w7UKY&$AT
WqUEiw$#W3ORl}L@S&%AI7{1;LNi^LhS^4Rlp_D_NqzL-E}vI_&3`UQM=1uDt2yztazz3958QT(M|i=QvOi<?8D@{!9cPY7K~56@fKmlc^hi!<l3~uX@<!S5V3g0GzyLzIM>*C+K{)H-ok8;pQ&3m)I+-J}&b@#M^eRqHhTq2bO31GG@GFVe(teON%W+qs8)ES3m`%HaTj__HI(Mkqg=_478xkKu%H^U`>sM%KQhKm`yO>>T{hDvxc5gPOWV;imyeLr7vj=$C`c>k&r_wdgn7K+^fa?v`0&@PY{rKEcOQzu5YB42N*$4rp6bD*V1yUSYwRw`W*?<rv97v`yGwzK9?f?J"""

if __name__ == "__main__":
    main()
