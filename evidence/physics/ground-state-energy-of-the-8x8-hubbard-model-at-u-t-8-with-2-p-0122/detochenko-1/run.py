"""Ground-state energy per site of the 8 x 8 Hubbard torus, U = 8 t, 28 + 28 electrons: a proved two-sided enclosure.

Upper bound.  Variational state P (c_1 |D_1> + ... + c_M |D_M>) with M unrestricted Slater determinants (stored below, entries are multiples
of 1/512) and P = projection on total spin 0 x average over the 256 translations and axis reflections.  P commutes with H, so
<D_i|P H P|D_j> = <D_i|H P|D_j> is a finite sum of matrix elements between Slater determinants (Wick's theorem).  Every one of them is
computed in double precision together with a proved bound of its rounding error.

Lower bound.  The state of E_0, averaged over the symmetries, gives one- and two-body functions (W, n) and three-body functions near a site
with (a) linear equalities: particle number, contraction, spin algebra, equations of motion <[H, A]> = 0; (b) positive semidefinite moment
matrices <O+ O>, <O O+>.  The minimum of the energy under (a) and (b) is a semidefinite program.  The program solves it approximately and then
evaluates its DUAL certificate with proved error bounds; the bound does not depend on how good the approximate solution is.

The last line printed is the enclosure of E_0 / 64.  NumPy and mpmath only; one core, about 5 minutes."""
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
G1 = 128 * EPS                    # covers one product of matrices with inner dimension <= 64 (gamma_64) and a few more roundings
G2 = 4096 * EPS                   # covers sums of up to 4000 terms
QRC = 32 * EPS                    # Householder QR: A + E = QR with |E| <= QRC n^2 |A| (Higham, Theorem 19.4, generous constant)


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
    big = lambda x: np.array([[int(v) for v in r] for r in x * 512.0], dtype=object)          # exact: multiples of 1/512
    C, Z = int(c * 2.0 ** 80), int(s * 2.0 ** 80)
    assert Fraction(float(c)) == Fraction(C, 2 ** 80) and Fraction(float(s)) == Fraction(Z, 2 ** 80)
    a0, b0, pu, pd = big(A0), big(B0), big(Pu), big(Pd)
    P = np.concatenate([np.concatenate([C * pu, -Z * pd], 1), np.concatenate([Z * pu, C * pd], 1)])                   # times 2^-89
    S = np.concatenate([a0.T @ P[:V], b0.T @ P[V:]])                                                                      # times 2^-98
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
    Y = P @ X                                                                                                             # times 2^-(p + 89)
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
    fl = l[1] + l[2] > l[0] + l[3]          # use R(beta) = R(beta - pi) R(pi) where the spin-flipped overlaps are the better pivot
    pick = lambda p, q: np.where(fl[:, None, None], q, p)
    Pu, Pd, A, B, C, D = pick(Pu, Pd), pick(Pd, Pu), pick(A, B), pick(B, A), pick(C, D), pick(D, C)
    I, sq = np.eye(N), math.sqrt(N)
    XA, XD = np.linalg.inv(A), np.linalg.inv(D)
    nA0, nB0, nP, nQ, nXA, nXD = fro(A0), fro(B0), fro(Pu), fro(Pd), fro(XA), fro(XD)
    rA = fro(I - XA @ A) + G1 * (nXA * fro(A) + sq)
    rD = fro(I - XD @ D) + G1 * (nXD * fro(D) + sq)
    bad0 = (rA > .1) | (rD > .1)
    rA, rD = np.minimum(rA, .5), np.minimum(rD, .5)          # (such elements are recomputed below)
    kA, kD = rA / (1 - rA), rD / (1 - rD)

    def solved(X, nX, k, R, nR):            # X R for the exact inverse: value, norm, error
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
    f0 = qr * (nXA * fro(A) / (1 - rA) + nXD * fro(D) / (1 - rD))        # trace norms of the relative perturbations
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
        f = np.expm1(nZ * q * (qr * nq + sq * dQ) + f0 + 200 * EPS)        # |det(1 + F) - 1| <= exp(trace norm of F) - 1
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
    size = [math.exp(.5 * (np.linalg.slogdet(x.T @ x)[1] + np.linalg.slogdet(y.T @ y)[1])) for x, y in zip(DA, DB)]        # norms |D_m|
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


# ---------------------------------------------------------------- lower bound: operators and expectation values
class Lattice:
    """L x L torus, its eight point operations, and the two-body function W in momentum space
    W(K; k, k') = <c+_{k up} c+_{K-k dn} c_{K-k' dn} c_{k' up}>, one variable per orbit of the symmetries"""

    def __init__(s, L):
        s.L, s.V = L, L * L
        s.a, s.x, s.y, f = torus(L)
        s.f, x, y = f, s.x, s.y
        s.add, s.sub = f(x[:, None] + x, y[:, None] + y), f(x[:, None] - x, y[:, None] - y)
        s.ops = [f(p * x + q * y, r * x + t * y) for p, q, r, t in
                 ((1, 0, 0, 1), (-1, 0, 0, 1), (1, 0, 0, -1), (-1, 0, 0, -1), (0, 1, 1, 0), (0, -1, 1, 0), (0, 1, -1, 0), (0, -1, -1, 0))]
        r = np.min(s.ops, 0)
        s.reps, s.nidx, w = np.unique(r, return_inverse=True, return_counts=True)       # stars of momenta
        s.wt = w.astype(float)
        s.cos = np.cos(2 * np.pi / L * (np.arange(L)))
        s.sin = np.sin(2 * np.pi / L * (np.arange(L)))
        kr = (x[:, None] * x + y[:, None] * y) % L
        s.phase = s.cos[kr] + 1j * s.sin[kr]                   # exp(i k r)

    def orbits(s):
        V, a = s.V, s.a
        code = np.arange(V ** 3)
        K, k, kp = code // (V * V), code // V % V, code % V
        E = lambda p, q, r: (p * V + q) * V + r
        rep = code.copy()
        for g in s.ops:                                      # point group, hermiticity with real coefficients, up <-> down
            for p, q in ((g[k], g[kp]), (g[kp], g[k])):
                rep = np.minimum(rep, np.minimum(E(g[K], p, q), E(g[K], s.sub[g[K], p], s.sub[g[K], q])))
        u, inv, s.cnt = np.unique(rep, return_inverse=True, return_counts=True)
        s.m, s.nn = len(u), len(s.reps)
        s.idx = inv.reshape(V, V, V)
        k, kp = a[:, None], a[None, :]
        s.P = s.idx[s.reps]
        Gd, Gx = [], []
        for K in s.reps:
            q = s.add[k, K]
            Gd.append(s.idx[s.add[q, kp], q, np.broadcast_to(k, (V, V))])
            Gx.append(s.idx[s.add[q, kp], q, np.broadcast_to(s.add[kp, K], (V, V))])
        s.Gd, s.Gx = np.array(Gd), np.array(Gx)
        s.d1 = np.repeat(s.nidx[a][None], s.nn, 0)
        s.d2 = np.array([s.nidx[s.sub[K, a]] for K in s.reps])
        s.dg = np.array([s.nidx[s.add[a, K]] for K in s.reps])

    def blocks(s, W, n, const=1.0):
        """the four families of positive matrices (P, Q, singlet G, triplet G), index: 4 x stars, k, k'"""
        a = s.a
        P = W[s.P]
        Q = P.copy()
        Q[:, a, a] += const - n[s.d1] - n[s.d2]
        S = 2 * W[s.Gd] - W[s.Gx]
        S[:, a, a] += n[s.dg]
        T = -W[s.Gx]
        T[:, a, a] += n[s.dg]
        return np.concatenate([P, Q, S, T])

    def adjoint(s, X, sign=-1.0):
        """sum over the stars of <X, blocks(W, n)> as coefficients of W and n (sign=1: sum of the absolute values)"""
        a = s.a
        P, Q, S, T = X.reshape(4, s.nn, s.V, s.V) * s.wt[:, None, None]
        b = lambda i, v, size: np.bincount(i.ravel(), v.ravel(), size)
        W = b(s.P, P + Q, s.m) + b(s.Gd, 2 * S, s.m) + sign * b(s.Gx, S + T, s.m)
        q, g = Q[:, a, a], (S + T)[:, a, a]
        return np.concatenate([W, sign * (b(s.d1, q, s.nn) + b(s.d2, q, s.nn)) + b(s.dg, g, s.nn)])

    def canon(s, I, J):
        """code of the spin-summed function E_n(i_1..i_n; j_1..j_n) = sum <c+_{i1 s1}..c+_{in sn} c_{jn sn}..c_{j1 s1}>: smallest one
        over the point group, translations, hermitian conjugation and common permutations of the pairs (i, j)"""
        n, V, best = len(I), s.V, None
        for g in s.ops:
            for A, B in ((g[I], g[J]), (g[J], g[I])):
                for c in range(n):
                    col = s.sub[A, A[c]] * V + s.sub[B, A[c]]
                    code = col[c] % V
                    if n > 1:
                        for r in np.sort(np.delete(col, c, 0), 0):
                            code = code * (V * V) + r
                    best = code if best is None else np.minimum(best, code)
        return best


def cycles(p):
    seen, c = set(), 0
    for i in range(len(p)):
        c += i not in seen
        while i not in seen:
            seen.add(i)
            i = p[i]
    return c


def spin_tables():
    """<c+_{1 s1}..c+_{n sn} c_{n tn}..c_{1 t1}> = sum_p a_p E_n(i; j_p) in a state with SU(2) symmetry.  a_p = sgn(p) sum_q W_pq [t_q(k) = s_k],
    W = pseudo-inverse of the Gram matrix 2^cycles, exact rational numbers"""
    out = {}
    for n in (1, 2, 3):
        P = list(itertools.permutations(range(n)))
        mul = lambda p, q: tuple(p[i] for i in q)
        inv = lambda p: tuple(sorted(range(n), key=lambda i: p[i]))
        G = [[2 ** cycles(mul(inv(p), q)) for q in P] for p in P]
        W = [[Fraction(float(v)).limit_denominator(1000) for v in r] for r in np.linalg.pinv(np.array(G, float), rcond=1e-10)]
        R = range(len(P))
        GW = [[sum(G[i][k] * W[k][j] for k in R) for j in R] for i in R]
        assert all(sum(GW[i][k] * G[k][j] for k in R) == G[i][j] for i in R for j in R)          # G W G = G: projection on the invariants
        for sc in itertools.product((0, 1), repeat=n):
            for sa in itertools.product((0, 1), repeat=n):
                d = [all(sa[p[k]] == sc[k] for k in range(n)) for p in P]
                a = [(-1) ** (n - cycles(p)) * sum(W[i][j] for j in R if d[j]) for i, p in enumerate(P)]
                out[sc, sa] = [(list(p), float(v)) for p, v in zip(P, a) if v]
    return out


def contractions(st):
    """normal ordering of a string of (dagger, spin): (sign, contracted pairs, creators, annihilators), by position"""
    out = []

    def rec(seq, sign, pairs):
        for p in range(len(seq) - 1):
            a, b = seq[p], seq[p + 1]
            if not st[a][0] and st[b][0]:
                rec(seq[:p] + [b, a] + seq[p + 2:], -sign, pairs)
                if st[a][1] == st[b][1]:
                    rec(seq[:p] + seq[p + 2:], sign, pairs + [(a, b)])
                return
        out.append((sign, pairs, [q for q in seq if st[q][0]], [q for q in seq if not st[q][0]]))
    rec(list(range(len(st))), 1, [])
    return out


class Linear:
    """sum of coefficient * expectation value for many rows; terms are (row, coefficient, code, number of pairs)"""
    tables = spin_tables()

    def __init__(s, lat):
        s.lat, s.t = lat, []

    def string(s, row, coef, st, sites):
        for sign, pairs, cr, an in contractions(st):
            n = len(cr)
            if n != len(an) or sum(st[q][1] for q in cr) != sum(st[q][1] for q in an):
                continue
            ok = np.ones(sites.shape[1], bool)
            for a, b in pairs:
                ok &= sites[a] == sites[b]
            for grp in (cr, an):                             # Pauli principle
                for a, b in itertools.combinations(grp, 2):
                    if st[a][1] == st[b][1]:
                        ok &= sites[a] != sites[b]
            g = np.flatnonzero(ok)
            c = np.broadcast_to(coef, ok.shape)[g] * float(sign)
            if len(g) and n == 0:
                s.t.append((row[g], c, np.zeros(len(g), int), 0))
            elif len(g):
                I, J = sites[cr][:, g], sites[an[::-1]][:, g]
                for p, v in s.tables[tuple(st[q][1] for q in cr), tuple(st[q][1] for q in an[::-1])]:
                    s.t.append((row[g], c * v, s.lat.canon(I, J[p]), n))


def moment(lat, ops, anti):
    """rows (mu <= nu, R): B(R) = <O+_mu(0) O_nu(R)>, or <O_nu(R) O+_mu(0)> if anti; ops = lists of (coefficient, [(dagger, site, spin), ...]).
    The matrices sum_R exp(i K R) B(R) are Hermitian; all expectation values are real"""
    V, no, acc, kinds = lat.V, len(ops), Linear(lat), {}
    for mu, o in enumerate(ops):
        for c, t in o:
            kinds.setdefault(tuple((d, z) for d, _, z in t), []).append((mu, c, [q for _, q, _ in t]))
    tri = np.zeros((no, no), int)
    tri[np.triu_indices(no)] = np.arange(no * (no + 1) // 2)
    kinds = [(k, np.array([q[0] for q in v]), np.array([q[1] for q in v]), np.array([q[2] for q in v])) for k, v in kinds.items()]
    for (k1, m1, c1, q1), (k2, m2, c2, q2) in itertools.product(kinds, kinds):
        i, j = (np.repeat(q, V) for q in np.nonzero(m1[:, None] <= m2))
        R = np.tile(lat.a, len(i) // V)
        A, B = q1[i].T[::-1], lat.add[q2[j].T, R]
        ka, kb = [(1 - d, z) for d, z in k1[::-1]], list(k2)
        row, co = tri[m1[i], m2[j]] * V + R, c1[i] * c2[j]
        if anti:
            acc.string(row, co, kb + ka, np.concatenate([B, A]))
        else:
            acc.string(row, co, ka + kb, np.concatenate([A, B]))
    return acc


def local_operators(lat, extra):
    """c_0 and sum_s c+_{a s} c_{b s} c_{0 up} (total spin 1/2), c+_{a dn} c_{b up} c_{0 up} (spin 3/2); the pairs (a, b): all bonds with the
    site 0 and the pairs in extra (a set that is closed under the point group)"""
    f = lat.f
    nb = [f(1, 0), f(-1, 0), f(0, 1), f(0, -1)]
    prs = [(0, 0)] + [p for d in nb for p in ((d, d), (0, d), (d, 0))] + [(f(*a), f(*b)) for a, b in extra]
    half, three, tri = [[(1.0, [(0, 0, 1)])]], [], []
    for a, b in prs:
        half.append([(1.0, [(1, a, z), (0, b, z), (0, 0, 1)]) for z in (1, 0)])
        if b and (a, b) not in tri and (lat.sub[a, b], lat.sub[0, b]) not in tri:         # (a, b) at 0 = - (a - b, -b) at b
            tri.append((a, b))
            three.append([(1.0, [(1, a, 0), (0, b, 1), (0, 0, 1)])])
    return nb, half, three, prs, tri


def commutator(lat, st, nb, U):
    """[H, c.. c] for a string of operators"""
    out = []
    n = lambda a, z: [(1, a, z), (0, a, z)]
    for q, (dg, a, z) in enumerate(st):
        l, r = st[:q], st[q + 1:]
        out += [(-1.0 if dg else 1.0, l + [(dg, int(lat.add[a, b]), z)] + r) for b in nb]
        out.append((U, l + [(1, a, z)] + n(a, 1 - z) + r) if dg else (-U, l + n(a, 1 - z) + [(0, a, z)] + r))
    return out


def merge(const, r, v, c):
    """identical rows (images under the point group) are stored once: constants, row, variable and coefficient of the terms, map row -> stored row"""
    cnt = np.bincount(r, minlength=len(const))
    st, rows, C, T, k = np.cumsum(cnt) - cnt, np.zeros(len(const), int), [], [], 0
    for z in np.unique(cnt):
        g = np.flatnonzero(cnt == z)
        t = st[g][:, None] + np.arange(z)
        u, inv = np.unique(np.concatenate([const[g][:, None], v[t], c[t]], 1), axis=0, return_inverse=True)
        rows[g] = k + inv.ravel()
        C.append(u[:, 0]), T.append((np.repeat(k + np.arange(len(u)), z), u[:, 1:z + 1].astype(int).ravel(), u[:, z + 1:].ravel()))
        k += len(u)
    return (np.concatenate(C),) + tuple(np.concatenate(q) for q in zip(*T)) + (rows,)


class Relaxation:
    """min c.v subject to the linear equalities E v = f and to the positivity of all blocks; v = (W, n, z) with z = the one-, two- and
    three-body functions near a site.  Every eigenstate averaged over the symmetries gives a feasible v."""

    def __init__(s, L, U, N, extra=()):
        lat = s.lat = Lattice(L)
        lat.orbits()
        V, m, nn = lat.V, lat.m, lat.nn
        s.mx, s.N = m + nn, N
        mx = s.mx
        nb, half, three, s.prs, s.tri = local_operators(lat, extra)
        s.norms = [1.0 + 4.0 * (len(half) - 1), 1.0 * len(three)]                  # sums of |O|^2
        acc = [moment(lat, half, 0), moment(lat, half, 1), moment(lat, three, 0), moment(lat, three, 1)]
        s.no = [len(half)] * 2 + [len(three)] * 2
        # equations of motion <[H, c+_0 c+_i c_j c_k]> = 0
        eom, S = Linear(lat), [0] + nb
        rows = [commutator(lat, [(1, 0, 1), (1, i, 0), (0, j, 0), (0, k, 1)], nb, U) for i, j, k in itertools.product(S, S, S)]
        neom = len(rows)
        for q in zip(*rows):                                 # the same term of all rows
            eom.string(np.arange(neom), q[0][0], [(d, z) for d, _, z in q[0][1]], np.array([[o[1] for o in st] for _, st in q]).T)
        terms = [t for a in acc + [eom] for t in a.t]
        s.codes, off = {}, 0
        for n in (1, 2, 3):
            u = np.unique(np.concatenate([t[2] for t in terms if t[3] == n]))
            s.codes[n] = (u, off)
            off += len(u)
        s.nz, n12 = off, s.codes[3][1]
        index = lambda n, c: s.codes[n][1] + np.searchsorted(s.codes[n][0], c)
        s.B = []
        for no, a in zip(s.no, acc):
            nt = no * (no + 1) // 2
            const, r, c, v = np.zeros(nt * V), [], [], []
            for row, co, code, n in a.t:
                if n:
                    r.append(row), c.append(co), v.append(index(n, code))
                else:
                    np.add.at(const, row, co)
            r, c, v = map(np.concatenate, (r, c, v))
            uq, inv = np.unique(r * off + v, return_inverse=True)
            s.B.append((nt,) + merge(const, uq // off, uq % off, np.bincount(inv, c)))
        s.tr = [np.triu_indices(no) for no in s.no]
        s.mult = [np.where(i == j, 1.0, 2.0) for i, j in s.tr]
        # equalities E v = f: dense rows for the part on (W, n), used by the first nx rows only, and (row, z variable, value) for the rest
        Ex, tr, tv, tc, f = [], [], [], [], []

        def add(x=None, z=(), c=(), rhs=0.0):
            if x is not None:
                Ex.append(x)
            tr.append(np.full(len(z), len(f))), tv.append(np.array(z, int)), tc.append(np.array(c, float)), f.append(rhs)
        for j, k in enumerate(lat.reps):                     # sum_k2 (uu + ud) = (N - 1) n
            x = np.bincount(lat.idx[lat.add[k], k, k], np.full(V, 2.0), mx) + np.bincount(lat.idx[lat.add[k], k, lat.a], np.full(V, -1.0), mx)
            x[m + j] = -(N - 1)
            add(x)
        add(np.concatenate([np.zeros(m), 2 * lat.wt]), rhs=float(N))
        ph, a = lat.phase, lat.a
        K, k, kp = (q.ravel() for q in np.meshgrid(a, a, a, indexing="ij"))
        Kk, Kp, ix = lat.sub[K, k], lat.sub[K, kp], lat.idx.ravel()
        for i, c in enumerate(s.codes[1][0]):                # E_1(0; r) = 2/V sum_k cos(kr) n_k
            x = np.zeros(mx)
            x[m:] = np.bincount(lat.nidx, 2.0 / V * ph[:, c].real, nn)
            add(x, [i], [-1])
        for i, c in enumerate(s.codes[2][0]):                # E_2(0 i; j l) = 2 (uu + ud) from W
            j1, i2, j2 = c // (V * V), c % (V * V) // V, c % V
            q = ph[Kk, i2].conj() * (2 * ph[Kp, j2] * ph[kp, j1] - ph[Kp, j1] * ph[kp, j2])
            x = np.zeros(mx)
            x[:m] = np.bincount(ix, 2.0 / V ** 2 * q.real, m)
            add(x, [s.codes[2][1] + i], [-1])
        s.nx = len(f)
        u = s.codes[3][0]                                    # sum over the permutations of E_3(i; j_p) = 0 (three spins 1/2, Pauli)
        r1, r2 = u // (V * V) % (V * V), u % (V * V)
        I, J = np.array([0 * u, r1 // V, r2 // V]), np.array([u // V ** 4, r1 % V, r2 % V])
        perms = np.array([lat.canon(I, J[list(p)]) for p in itertools.permutations(range(3))])
        good = np.isin(perms, u).all(0)
        ix = np.sort(index(3, perms[:, good]), 0).T          # disjoint classes of functions; class k: sum_j cc_j z_j = 0
        g = np.unique(ix[:, 0], return_index=True)[1]
        ix = ix[g]
        s.cls = np.full(off, -1)
        s.cls[ix] = np.arange(len(ix))[:, None]
        s.cc = np.bincount(ix.ravel(), minlength=off).astype(float)
        s.ncls = len(ix)
        assert (np.sort(s.cls[ix], 1) == np.arange(len(ix))[:, None]).all() and (np.bincount(s.cls[s.cls >= 0], s.cc[s.cls >= 0]) == 6).all()
        Z, rhs = np.zeros((neom, off)), np.zeros(neom)
        for row, c, code, n in eom.t:
            if n:
                np.add.at(Z, (row, index(n, code)), c)
            else:
                np.add.at(rhs, row, -c)
        for z, r in zip(Z, rhs):
            g = np.flatnonzero(z)
            add(None, g, z[g], r)
        s.Ex, s.f = np.array(Ex), np.array(f)
        s.Ez = tuple(np.concatenate(q) for q in (tr, tv, tc))
        s.link = slice(nn + 1, s.nx)
        eps = -2 * (lat.cos[lat.x] + lat.cos[lat.y])
        s.c = np.concatenate([U / V ** 2 * lat.cnt, np.bincount(lat.nidx, 2 * eps / V)])           # energy per site
        s.phi = ph[lat.reps]                                 # phi[K, R]

    # ---- local blocks
    def local(s, z, const=1.0):
        out = []
        for (nt, c0, r, v, co, rows), (i, j), no in zip(s.B, s.tr, s.no):
            T = (const * c0 + np.bincount(r, co * z[v], len(c0)))[rows].reshape(nt, s.lat.V)
            X = np.zeros((s.lat.nn, no, no), complex)
            Y = (T @ s.phi.real.T).T + 1j * (T @ s.phi.imag.T).T
            X[:, j, i], X[:, i, j] = Y.conj(), Y
            out.append(X)
        return out

    def local_adjoint(s, F, absolute=False):
        """coefficients of z in sum_K <F_K, B_K> (or a bound for the sum of the absolute values of all terms)"""
        g = np.zeros(s.nz)
        for (nt, c0, r, v, co, rows), (i, j), q, X in zip(s.B, s.tr, s.mult, F):
            Y = X[:, i, j] * s.lat.wt[:, None] * q
            if absolute:
                g += np.bincount(v, np.abs(co) * np.bincount(rows, np.repeat(np.abs(Y).sum(0), s.lat.V))[r], s.nz)
            else:
                g += np.bincount(v, co * np.bincount(rows, (Y.real.T @ s.phi.real + Y.imag.T @ s.phi.imag).ravel())[r], s.nz)
        return g


# ---------------------------------------------------------------- lower bound: approximate solution (nothing here has to be rigorous)
class Solver:
    """alternating direction method for the relaxation; the scaled multipliers of the blocks give the dual certificate"""

    def __init__(s, R, gam=1.0):
        s.R, s.gam, lat = R, gam, R.lat
        m, nn, V, wt, mx, nz = lat.m, lat.nn, lat.V, lat.wt, R.mx, R.nz
        s.ne, s.nx = len(R.f), R.nx
        s.r, s.v, s.c = R.Ez
        nrm = np.bincount(s.r, s.c ** 2, s.ne)
        nrm[:s.nx] += (R.Ex ** 2).sum(1)
        s.scale = np.where(nrm > 1e-20, 1 / np.sqrt(np.maximum(nrm, 1e-20)), 0)
        s.c, s.f, s.Ex = s.c * s.scale[s.r], R.f * s.scale, R.Ex * s.scale[:s.nx, None]
        # normal equations of the momentum-space blocks: 2 x 2 (direct, exchange) plus the coupling to n
        w2 = np.repeat(wt, V * V)
        gd, gx = lat.Gd.ravel(), lat.Gx.ravel()
        cnt = lambda i: np.bincount(i, w2, m)
        s.part = np.zeros(m, int)
        s.part[gd] = gx
        same = s.part == np.arange(m)
        dg, of = 2 * cnt(lat.P.ravel()) + 4 * cnt(gd) + 2 * cnt(gx), -2 * (cnt(gd) + cnt(gx))
        dg, of = np.where(same, dg + of, dg), np.where(same, 0, of)
        det = dg * dg[s.part] - of * of
        s.h1, s.h2 = np.where(same, 1 / dg, dg[s.part] / det), np.where(same, 0, -of / det)
        s.C = lat.blocks(np.zeros(m), np.zeros(nn))
        normal = lambda v: lat.adjoint(lat.blocks(v[:m], v[m:], 0.0))
        Cn = np.array([normal(e) for e in np.eye(nn, mx, m)])
        s.HWn, Hnn = Cn[:, :m], Cn[:, m:]
        s.RWn = np.array([s.hw(q) for q in s.HWn])
        s.Sn = np.linalg.inv(Hnn - s.HWn @ s.RWn.T)
        s.local_inverse()
        s.Rx = np.array([s.hx(e) for e in s.Ex])
        S = np.zeros((s.ne, s.ne))
        S[:s.nx, :s.nx] = s.Ex @ s.Rx.T
        for k in range(0, s.ne, 256):                        # E H^-1 E^T
            g = (s.r >= k) & (s.r < k + 256)
            D = np.zeros((nz, min(256, s.ne - k)))
            D[s.v[g], s.r[g] - k] = s.c[g]
            D = s.hz(D)
            for q in range(D.shape[1]):
                S[k + q] += np.bincount(s.r, s.c * D[s.v, q], s.ne)
        s.Si = np.linalg.inv((S + S.T) / 2 + 1e-9 * np.eye(s.ne))
        s.q4 = np.tile(wt, 4)[:, None, None]
        s.bases()
        s.local_bases()
        s.LC = s.reduce(R.local(np.zeros(nz)))

    def local_inverse(s):
        """the normal equations of the local blocks fall into small groups of variables: inverse group by group"""
        R, V, nz = s.R, s.R.lat.V, s.R.nz
        A, B, C = [], [], []
        for (nt, c0, r, v, co, rows), mult in zip(R.B, R.mult):
            ct = np.bincount(r, minlength=len(c0))
            co = co * np.sqrt(np.bincount(rows, np.repeat(mult, V)))[r]
            st = np.concatenate([[0], np.cumsum(ct)])
            for p in range(ct.max()):
                for q in range(ct.max()):
                    g = np.flatnonzero((ct > p) & (ct > q))
                    A.append(v[st[g] + p]), B.append(v[st[g] + q]), C.append(s.gam * V * co[st[g] + p] * co[st[g] + q])
        A, B, C = map(np.concatenate, (A, B, C))
        lab = np.arange(nz)
        k = R.cls >= 0
        while True:
            new = lab.copy()
            np.minimum.at(new, A, lab[B])
            low = np.full(R.ncls, nz)
            np.minimum.at(low, R.cls[k], new[k])             # a class stays in one group
            new[k] = low[R.cls[k]]
            new = new[new]
            if (new == lab).all():
                break
            lab = new
        order = np.argsort(lab, kind="stable")
        _, first, cnt = np.unique(lab[order], return_index=True, return_counts=True)
        pos, grp, s.hgroups = np.zeros(nz, int), np.zeros(nz, int), []
        for z in np.unique(cnt):
            ix = order[first[cnt == z][:, None] + np.arange(z)]
            pos[ix], grp[:] = np.arange(z), -1
            grp[ix] = np.arange(len(ix))[:, None]
            g = grp[A] >= 0
            H = np.bincount((grp[A[g]] * z + pos[A[g]]) * z + pos[B[g]], C[g], len(ix) * z * z).reshape(-1, z, z)
            h = np.linalg.inv(H + 1e-5 * np.eye(z))
            for k in range(z):                               # minimum on the subspace sum_class cc z = 0, class by class
                c = np.where(R.cls[ix] == R.cls[ix[:, k]][:, None], R.cc[ix], 0) * (R.cls[ix[:, k]] >= 0)[:, None]
                c[(np.where(c > 0, np.arange(z), z).min(1) != k)] = 0
                hc = (h @ c[:, :, None])[:, :, 0]
                d = (c * hc).sum(1)
                h = h - hc[:, :, None] * hc[:, None, :] / np.where(d > 0, d, 1)[:, None, None]
            s.hgroups.append((ix, h))

    def hz(s, b):
        out = np.empty_like(b)
        for ix, h in s.hgroups:
            out[ix] = h @ b[ix] if b.ndim == 2 else (h @ b[ix][:, :, None])[:, :, 0]
        return out

    def rows(s, x, z):
        """E v"""
        y = np.bincount(s.r, s.c * z[s.v], s.ne)
        y[:s.nx] += s.Ex @ x
        return y

    def step(s, mu):
        """H^-1 E^T mu"""
        return mu[:s.nx] @ s.Rx, s.hz(np.bincount(s.v, s.c * mu[s.r], s.R.nz))

    def hw(s, b):
        return s.h1 * b + s.h2 * b[s.part]

    def hx(s, b):
        m = s.R.lat.m
        t = s.hw(b[:m])
        n = s.Sn @ (b[m:] - s.HWn @ t)
        return np.concatenate([t - n @ s.RWn, n])

    def bases(s):
        """symmetry-adapted bases of the 64 x 64 blocks (exchange of the pair, reflections that keep K)"""
        lat, a = s.R.lat, s.R.lat.a
        groups = {}
        for iK, K in enumerate(lat.reps):
            for ty in range(4):
                gens = [lat.sub[K, a]] if ty < 2 else []
                for g in lat.ops[1:]:
                    if g[K] == K and (g[g] == a).all() and all((g[h] == h[g]).all() for h in gens):
                        gens.append(g)
                grp, keep = [a], []
                for g in gens:
                    if not any((g == h).all() for h in grp):
                        grp, keep = grp + [g[h] for h in grp], keep + [g]
                for ch in itertools.product((1, -1), repeat=len(keep)):
                    X = np.eye(lat.V)
                    for g, c in zip(keep, ch):
                        X = X + c * X[g]
                    col, seen = [], set()
                    for t in X.T:
                        q = np.flatnonzero(t)
                        if len(q) and q[0] not in seen:
                            seen |= set(q.tolist())
                            col.append(t / np.sqrt(t @ t))
                    if col:
                        groups.setdefault(len(col), []).append((ty * lat.nn + iK, np.array(col).T))
        s.groups = [(np.array([q[0] for q in g]), np.array([q[1] for q in g])) for g in groups.values()]

    def local_bases(s):
        """unitary U with U* F U real and block diagonal for the local blocks: reflections that keep K, and inversion with complex conjugation"""
        lat, R = s.R.lat, s.R
        inv = lat.sub[0]
        s.lgroups = {}
        for fam, lst in ((0, [None] + R.prs), (2, R.tri)):
            no, pos = len(lst), {q: i for i, q in enumerate(lst)}
            for iK, K in enumerate(lat.reps):
                def rep(g, ph):
                    D = np.zeros((no, no), complex)
                    for i, q in enumerate(lst):
                        t = q and (int(g[q[0]]), int(g[q[1]]))
                        if t in pos:
                            D[pos[t], i] = 1
                        else:
                            D[pos[int(lat.sub[t[0], t[1]]), int(lat.sub[0, t[1]])], i] = -ph[t[1]].conj()
                    return D
                keep, seen = [], [lat.a]
                for g in lat.ops[1:]:
                    if g[K] == K and (g[g] == lat.a).all() and all((g[h] == h[g]).all() for h in seen) and not any((g == h).all() for h in seen):
                        keep.append(rep(g, lat.phase[K]))
                        seen += [g[h] for h in seen]
                D = rep(inv, lat.phase[K].conj()).conj().T
                for ch in itertools.product((1, -1), repeat=len(keep)):
                    Q = np.eye(no, dtype=complex)
                    for g, c in zip(keep, ch):
                        Q = (Q + c * g @ Q) / 2
                    T = D @ Q.conj()
                    C = np.concatenate([Q + T, 1j * (Q - T)], 1)
                    w, u = np.linalg.eigh((C.conj().T @ C).real)
                    k = w > 1e-9
                    if k.any():
                        U = C @ (u[:, k] / np.sqrt(w[k]))
                        s.lgroups.setdefault((fam, U.shape[1]), []).append((iK, U))
        s.lgroups = [(fam + d, np.array([q[0] for q in g]), np.array([q[1] for q in g])) for (fam, _), g in s.lgroups.items() for d in (0, 1)]
        s.lw = [lat.wt[ids][:, None, None] for _, ids, _ in s.lgroups]

    def reduce(s, F):
        return [(np.swapaxes(U.conj(), 1, 2) @ (F[fam][ids] @ U)).real for fam, ids, U in s.lgroups]

    def expand(s, B):
        F = [np.zeros((s.R.lat.nn, no, no), complex) for no in s.R.no]
        for (fam, ids, U), b in zip(s.lgroups, B):
            for k, q in zip(ids, (U @ b) @ np.swapaxes(U.conj(), 1, 2)):
                F[fam][k] += q
        return F

    @staticmethod
    def positive(h, low=0.0):
        w, e = np.linalg.eigh((h + np.swapaxes(h, 1, 2)) / 2)
        return (e * np.maximum(w, low)[:, None, :]) @ np.swapaxes(e, 1, 2)

    def positive_big(s, H, low=0.0):
        out = np.zeros_like(H)
        for ids, u in s.groups:
            for k, q in zip(ids, u @ s.positive(np.swapaxes(u, 1, 2) @ H[ids] @ u, low) @ np.swapaxes(u, 1, 2)):
                out[k] += q
        return out

    def run(s, iterations, rho=0.01, log=None):
        R, lat, m, mx = s.R, s.R.lat, s.R.lat.m, s.R.mx
        Z, Y, FZ, FY = 0 * s.C, 0 * s.C, [0 * q for q in s.LC], [0 * q for q in s.LC]
        for it in range(1, iterations + 1):
            tx = s.hx(lat.adjoint(Z - Y - s.C) - R.c / rho)
            tz = s.hz(s.gam * R.local_adjoint(s.expand([z - y - c for z, y, c in zip(FZ, FY, s.LC)])))
            dx, dz = s.step(s.Si @ (s.rows(tx, tz) - s.f))
            x, z = tx - dx, tz - dz
            B = lat.blocks(x[:m], x[m:])
            H = 1.6 * B - .6 * Z + Y
            Zn = s.positive_big(H)
            du, pr = (s.q4 * (Zn - Z) ** 2).sum(), (s.q4 * (B - Zn) ** 2).sum()
            Z, Y = Zn, H - Zn
            for i, F in enumerate(s.reduce(R.local(z))):
                H = 1.6 * F - .6 * FZ[i] + FY[i]
                Fn = s.positive(H)
                du, pr = du + s.gam * (s.lw[i] * (Fn - FZ[i]) ** 2).sum(), pr + s.gam * (s.lw[i] * (F - Fn) ** 2).sum()
                FZ[i], FY[i] = Fn, H - Fn
            if it % 25 == 0 and it <= 1300:                  # balance the primal and the dual residual, then smaller steps
                pr, du = rho * math.sqrt(pr), rho * math.sqrt(du)
                f = 1.4 if pr > 4 * du else 1 / 1.4 if du > 4 * pr else 1
                if it > 700:
                    f = 1 / 1.4 if it % 100 == 0 else 1
                rho, Y, FY = rho * f, Y / f, [y / f for y in FY]
            if log and it % 500 == 0:
                log("iteration %d: energy per site %.6f (approximate)" % (it, R.c @ x))
        return -rho * Y, [-rho * s.gam * y for y in FY]

    def certificate(s, X, F, stops=(3, 6, 10, 15, 22)):
        """moves the multipliers onto the dual equations and back into the cone a few times; yields candidates on the dual equations"""
        R, lat, m = s.R, s.R.lat, s.R.lat.m
        herm = lambda q: (q + np.swapaxes(q.conj(), 1, 2)) / 2
        for k in range(max(stops) + 1):
            tx, tz = s.hx(R.c - lat.adjoint(X)), -s.hz(R.local_adjoint(s.expand(F)))
            mu = -s.Si @ s.rows(tx, tz)
            dx, dz = s.step(mu)
            x, z = tx + dx, tz + dz
            X = X + lat.blocks(x[:m], x[m:], 0.0)
            F = [p + s.gam * q for p, q in zip(F, s.reduce(R.local(z, 0.0)))]
            if k in stops:
                yield herm(X), [herm(q) for q in s.expand(F)], mu * s.scale
            X, F = s.positive_big(X, 1e-8), [s.positive(q, 1e-8) for q in F]


# ---------------------------------------------------------------- lower bound: rigorous evaluation of the certificate
def negative_part(X):
    """delta with X >= -delta for a stack of Hermitian float matrices: X - u diag(w) u* is small and u diag(w) u* >= 0 for any u, w >= 0"""
    w, u = np.linalg.eigh(X)
    w = np.maximum(w, 0)
    uh = np.swapaxes(u.conj(), 1, 2)
    D = X - (u * w[:, None, :]) @ uh
    au = np.abs(u)
    E = (au * w[:, None, :]) @ np.swapaxes(au, 1, 2) + np.abs(X)
    norm = lambda q: np.sqrt((np.abs(q) ** 2).sum((1, 2)))
    return (norm(D) + 4 * G1 * norm(E)) * (1 + 1e-9)


def certified_lower(R, X, F, mu, log=None):
    """c.v = <X, B(v)> + <F, B'(v)> - <X, C> - <F, C'> - mu.f + r.v for every feasible v, with r = c - B*(X) - B'*(F) + mu.E"""
    lat, G = R.lat, 4 * G2
    m, nn, V, wt = lat.m, lat.nn, lat.V, lat.wt
    n2 = R.N / 2
    C, LC = lat.blocks(np.zeros(m), np.zeros(nn)), R.local(np.zeros(R.nz))
    q4 = np.tile(wt, 4)
    main = -(q4[:, None, None] * X * C).sum() - mu @ R.f
    size = (q4[:, None, None] * np.abs(X * C)).sum() + np.abs(mu) @ np.abs(R.f)
    for f, c, b, (i, j), q in zip(F, LC, R.B, R.tr, R.mult):
        main -= (wt[:, None, None] * (f * c.conj()).real).sum()
        size += (wt[:, None] * np.abs(f[:, i, j]) * q * np.abs(b[1][b[5]]).reshape(-1, V).sum(1)).sum()          # sum over R of |constants|
    # positivity: <X, B> >= -delta tr B ; traces: sum n n', sum (1-n)(1-n'), sum over both spins of n, sum of n
    tr = np.repeat([n2, V - n2, 2 * n2, n2], nn)
    loss = (q4 * tr * negative_part(X)).sum()
    for f, o in zip(F, (R.norms[0], R.norms[0], R.norms[1], R.norms[1])):
        loss += negative_part(f).max() * V * o               # sum over all K of tr B'_K = V sum_mu <O+_mu O_mu>
    # residual, with |W| <= 1, n <= 1, |E_n| <= 2^n
    amu = np.abs(mu)
    rx = R.c - lat.adjoint(X) + mu[:R.nx] @ R.Ex
    ex = np.abs(R.c) + lat.adjoint(np.abs(X), 1.0) + amu[:R.nx] @ np.abs(R.Ex)
    r, v, c = R.Ez
    rz = np.bincount(v, mu[r] * c, R.nz) - R.local_adjoint(F)
    ez = np.bincount(v, amu[r] * np.abs(c), R.nz) + R.local_adjoint(F, True)
    k = R.cls >= 0                                           # any multiple of the relation sum_class cc z = 0 may be added
    nu = np.bincount(R.cls[k], R.cc[k] * rz[k], R.ncls) / np.bincount(R.cls[k], R.cc[k] ** 2, R.ncls)
    rz[k] -= R.cc[k] * nu[R.cls[k]]
    ez[k] += 2 * R.cc[k] * np.abs(nu[R.cls[k]])
    bz = np.concatenate([np.full(len(R.codes[n][0]), 2.0 ** n) for n in (1, 2, 3)])
    res = (np.abs(rx) + G * ex).sum() + bz @ (np.abs(rz) + G * ez)
    err = G * size + G * amu[R.link].sum() * 16 * V + 1e-12   # rounding of the constants; of the link rows; of cos k in the energy
    if log:
        log("dual value %.8f, loss from positivity %.1e, residual %.1e, rounding %.1e" % (main, loss, res, err))
    return main - (loss + res + err) * (1 + 1e-9)


def lower(L, U, N, extra, iterations, log=None):
    R = Relaxation(L, U, N, extra)
    if log:
        log("lower bound: %d + %d variables, %d equalities, local blocks %s" % (R.mx, R.nz, len(R.f), R.no))
    S = Solver(R)
    return max(certified_lower(R, X, F, mu, log) for X, F, mu in S.certificate(*S.run(iterations, 0.03, log)))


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


def main():
    L, U, N = 8, 8.0, 56
    far = [(x, y) for x in range(-2, 3) for y in range(-2, 3) if 2 <= x * x + y * y <= 5]
    extra = [p for d in far for p in ((d, d), ((0, 0), d), (d, (0, 0)))]
    lo = lower(L, U, N, extra, ITERATIONS, log)
    log("E_0 / 64 >= %.8f" % lo)
    DA, DB = determinants()
    log("upper bound: %d determinants" % len(DA))
    hi = upper(DA, DB, L, U, log=log)[0] / 64
    log("E_0 / 64 <= %.8f" % hi)
    print(json.dumps({"interval": [decimal(lo, False), decimal(hi, True)]}))


ITERATIONS = 2500
DATA = """
;yFL(W&i+D6-^-HeUWC+6C+JDZuvXQcjCLWkg*z#Z%{<$;ZNekY*%7M>P(@mr`!gJ)3(#Oy$=3y0n1x-3?LH^jx^XOgup@iExxo!8)2?C1pdx7cTa2A?k@X7;GRB(mlv8}>7#8Uj94S@U>n9QxF<i%
c)f|hjxyR?WU~@>#9_NoVS87@%|(+ICD`}3$K@T6J66TUneEgKq|0=9%D1mf9T#*V(Ijphn6iD9OL2Cejd{jsAp|#{j!j>CKrIEZ`_p7Y(E|kwk2qm(Vel$ukLt4h(Df}^CMUg~LVc5VZ?*r2!c4qu
N<nz&@uaoMO@EzS*8AnScxi4shFrz86~DL0;KA4oOGzX^ug09|8_S+jhwEalLZX|92qo%2|7iSQ{3YKpCZKCarIBUub#G^#Dpq*f8n{3&h@}OXDSs$;0xB*f-?h?=AZG2Xri3M|nkw^N6y!867E2;g
ew}6S_UI?FUym$-c|*lz-1oU-pA+%2&j)Q$T9(pTAm{dzy#0rZl(o}hOUT~{i!MKbA!Q9AICi0dE^h1h>Wpo{G*1`Ui4u-*U_LOeo9+EaqM{&SA)pZWo(<A7ChL!xf&}{`kL0M~9TwZu)G)pNThiH|
Ff>oq6GTj*4T9E$dCg|1v?2*b?}OS;Zb!?j??Gko`JAc`oU!M9YlJBZ_8^xGMlV?5bh!;L-9GO?p#@<*$Wlf^^%xp*w<?`&=uTlW9JJFSV{Z+0{hQ-=ya}@jUrD|3cHS-zt`vbH>!GAKSVKn$!ff&D
p4}~v@ql>xVSM<RZN@K-u*MheQU_l=I5Z-yU`Yl%>j`*-lh=_xiyXkGAa@YoHGv>u$no`{PSoA3w*gJ&M_RcJLFPvN7FlTe#fj5{!sdZU8=7rGDoDrbt$dM&GZnkh^Mnpkd<6SF{luK0O#K!r%u3>d
ji5I&iC@RY0m_GsxOG?&ZNVZ^Ud0MHwrUKm=Qby_%WofpCc;<eF*o0*@=3Tg$G#);9JPv~cW03w(rGWE^1DpoGEK5cAVpZdvJb9=UIT|~L**G|X5clVT?aamKx)UT_6HjX`s!6#Y^{4X*dlFb;^`eD
<(qj}JltfkrnPK&IKH8-th%ZXAL|jS8?knS(!w)hihz~@yTnx}tOv+2DpmKkF=Zs<_$A?sD$E9@LqwcnF4SDM{$}4YY%X0%izuaK=RjEWF5#T-YebP+1LDg)L!0iqr}jUqSOGp=z}I-8D(!dt>drLT
O*rK8bjn-~92=gZq4o5v22@i<E!&MVqq{K{t)cgn*$^O;E+DKb_(1B31MLu+CUKP+@YLH}4233v)WR5+5~AbRMGskxt|HJ$-kOJgL~rMWND#)K642^MrHebVt6R}gl_)%4UD7v)5AD<ZwX|z~{CgKD
d&M7zT?OVmDf@nMX}(Y4ZsISbBf4ydCd}J*yTPsj!!my0*Zw17{6-98U2`{k_&02$1>}}O=OR^hmm=TRJ^@%AtnS-L4@}*2^{km<d#Gn(og~PVXq#ie=2+R}@pN1r7;1q2B{~<jI+M{S&Rq>8X=q`r
(m6!dvxl<B#TqzT4LOL<km43QE+zQp+r?d9_3O!91Dl2;alYqgWh`g6D>7IYIN|b`TW-c)vK*kWPLG*Uird>1Tl#)0A*H`x;hBj@U&;gYzrVoN<#Iv0aOzVf9cZ^^JIF4{<Ek+X;jx?+C1q8#^RAMS
q0Ed+@191tRW*$u6Sjq{z6l@Sg0-QvT%mJQtN}^MC#R|&u>N<p3reF)T*FdIq{}i%P6@B!jC#qHX*K}s?|H}NTl>mGE-PN_NQ+lTb{#uwX?6fn&H=aXzvA)hN@mgAxAs$#VGu3zEuO`9<y@>0XLh?W
3FSrn;BCDhzN7UNK6*;>@pY_Yx{8JO(mzR{jSmhAlTfJpJ`B}3)?(=Bx_h#CE>TkS<p!Vj_+PL-qKVR8!DHHbfrUfStJs7BMQM0~gkvY6-2jcjGe-3P9pRzPHa!sggh*FK(1pSK+=#kt^WR#<%DOwo
t3iJbNZRGDh2f7Kr%;XsY%G3ttLBU2FjkmGC8_LKKVHAOQgi?)qS(RAU>fQwV-I}tbGa$+&t-|~P`FRi{uTRE8@Pm$jS&!jL?wXqD)~e5%-CMdFQRKo!>{Fid+<-)R3`4ZXc<kNQhC;(|B{+r#+60J
c^<5mbmxxGG6)YxS^Uwo7HPt1Q?g*%%4!#gY-{%(bL=dfSo_&=5nc?OyR?HG`->v6>up$bg=BIoGQq(y*G4U;Wo>Vz9X7h=<o}|{2cO07+SbTRsMzjoAba{1b8ugTW<S^2FT{^Hy)+av^9Bu)=g-D6
LR-7`l4P*31*f{9WY_aKqP(miUo>wmjS0^X9=cIAd@*J!<RG;>yL6YzyfXC<k89N*DQgoL_^6>c*F`<JgbnzhSz`Ao_1l#@&Ykqg>6P*DDq^`vZB$x*H~C7CGX6U6wD(L=5=phsU%N%k9>q>GzL09y
SU~stVOhBtT4oD2Bz`Wlb}Tgt3R{X)+yZ3-MWOn2WWPYmAI1TeG|(lZpN9bv5^gs|WNB(aBz#q9zKi0T%GI0o#d`dYMR};J6Eu2@sB5Kfo!k?f{8y(My!;=o1}3gj3#2204?K1O32L7w<Vowi<m6UX
sUIXlb$b)li@JrpCFgbd2m`I<Me$AUuwyC{<LJJG1e#}O`IwLTnVa(F-s*8-Pd$jxX=WaSYD&JVF|wp5Z;y&`u){FECp<Nk{&jS=m-u5}-xzvKw2H86rT@Tsc#jeo)(jc;e6pos_)1eROTJg!mc#A%
;ZYu9F3i2cd8B0hrKu{%EuZgDDo8H&g-B>mJQbbL30uR7LazN$8-SNm69&q8AK)+K8sQ<=C1O?iox;FyjaPzzpxGp7@@*eMyUxIwl3WjMx?n8qNAkPyc)F;uahk6_QT~UX>+7iySY%dS2>FZtP`?E9
aDU`)kUycg@2HyM?(7w-<Oh&h`^!h}{M#<<a96Qey=fGW+b(IkC*p`+6%lFVp}(0bHsu5ctPz;}^k%SLW0{!$TSS_$MD>S?FaU?q<md<B;}5~|ccMd&qAPK}CT>;?WkIb=&zd#h+V`VVf+zkGYpf9r
-pVnr9~_p|vX$7})u*>o$b;4m`i8&LRU~9MbMy)j9f#uP1t?eTJWdM$8Q?p8`gsSY;Y@1MUAX&)vov$Y3~sR>^W^KA-Z;6YKcUchHhL@p^Kqoy0W?VB0`U0g-Y06aJ$dVP+fTv`Hsy9_N(z}B%1OV_
1U_3W0euWE2IJhGJUMq_lyEit9n+4qy<M>sag=61*wA7F8>pTD#cKD2^qcj#8KWw-ytrb=sfGTpiYQTy^V13xA@08=Lrv6toR@*qw8Ylzl4Yy%cB$7vMes~B?|H~;Dq%AsAxMqF?{of?KmY2!UzV;Z
F(n$?Xk13Ypc=~Q_cY8)2}U4zAb;UHU5lBcEEQ-+Xt33G(kE2<U&zukFN%eXa<;yl3uD%fieN|_bP~Ix!rXddd0-{~XRtca67%`;WjG%0SXXFGkCuc>%_wNhwqXxHg(2DqC3p3<TV@%#mihA)k%&TN
w=Rl0-H>PBMt4X6noR-zO93wf0@_8d$}(6lfTpHw4$SI$2FF<tct@&wQ<RSP$~Zg`HCIyWu1Oq%nb(w)-|4DbGY0C6`P?0!n^b>b@u#TF6;S0)w)L~Hc$t+();UOA2}Ek>9z{pgXwOE|78__o=C;a{
oKLc;Y4-z~Ip*czk0HMYx>%-en0P|9m65_GX0!wm6psD3ngasHK~WiBpB<8mGFE}_OIRTfT4oL%2uNE#o84*b<tQ(~ubJbmwS~0RmatA&hy|#}Ez=W=Z{R76(B^Jv$5PoXg$}p!<-4pd{-W@CZ~}zj
>?5wHhkjWLUuytYDPtHLu91Nx-bRR6I{gjXg`PelRcYELP&0FFkU_kZHHh96!a00{G(~jz=8b%j5M{s`UAdGPktI6N4U_dp$NEWg+p8#H6FD%xg6fDEFNmz+zp2{KEcoewgKrvv)D3g@qY-X82de|)
Vd9o*9!Nwh*h5#72CLYbsR0ST3(N$Wi~6aZ<WeFp-mMrRZuA)V^@7|Ea{p!*4-c{c(7;TK1!8PqU8_;^lJP6c?dg$P-*d}`0NdCffniFI+Fz(L3*ueU&FDRiSBXW^`>Fa6iyQ4Jgv{osd^2NIizDpQ
#Xjd;6gmTXuvr?;KS+zxh#_p}S5(~++~Z9h%rU1LgK;LWVKdQ5Qtbxd1k!Q6PyvXMrbKG09xzW*wFOw-V5Sk;S>)*uLi_29ugj0J3g=kxoB<A_49}Wt*2RDDThNSDTwc-Dg~qphW}k3Lf|DIMn%~DO
<5hIsnZ=IFZJY6|`%Cx8y4gKRL$xbN?)s#8&%9CxU!(7_XT{UX@S-+kd%MKVc9lC9htiaPKOUzHCzUAg8erCj=K*;aVl0v`V<h%s2h&#>oPxGAULQ4QCwS^5yBS*#1sAwI<}UyYdLAoo8FD~;qsS{1
hkLA6Lo04V?9Dt3T@j}Ew=m|oqXbO#4f!vPLNd?Y)3IrCuvD}U7$)z1wXoITcVSJ0r8k~%`CZZ)4HM_Hj#OGng2+huHsry>w!PD{7|oOSmb}K99e4Q-T1lF)i{Fx}#GhjDdmY~BJA*<JD^f=5rK0)b
oIhS*E&XE%f@8)R=8o70Kabe{8LC^FJ%7E6uLLVWjV|)2tcCGZPUm4|6#~2vM0;cTSE0f$kigN8HEAYWq3I;{QvDClX|T;V=K|Xv0*W3D4xw0ts?r<|<AHe|VqMS2amn=Zz{_q=VA^?3_jl3H`N@Zz
o00&L&ey7DstnY&<k>$$RRbliO|N9GQrOf$Z?Vkl?97b1GdZ;d7@&SIBlnGGm=kcVGDnFN3pSZ_K3+{?FZmeMY+{Kv=jo(BK$GLl#ms-#yhp!Sr-%(rtnXMKL!E@sYg|9X?r~TZH>jAfUI{QGd2%1-
DUV5-FO$=k_AFNuSG7Pl5g;J^{PZl1P^*j{p(fUpQOEX^&47Yg&DEd-NEV_Gs?d@uMTUHmv=P~mOk}Y_)?c%s<(txl?d>XKtLIP>8SnSczDB3$k|TL{MJhV?kB>5<P_}s1UW}#v$6|&~bw{CfS&xD3
FX5$2Gr{W8gK~74vkD?sv7}LB;?eGgxE_mG9bE;y)$r^-{eeUnm8P#qF~!RP2zR;{bRtcN6>NQX47>#oK-7OGWy*PM@N1N3XJW~AA!KmUYS^re$6KQ$e9;<MP*dz>d^##bv)I)gXp|{G{n8vzJmEX%
gXyzHzJP(7t&iiKA1Y6WEhw_8rbMrPn3s1=KMTuYbc71a(_`n9)7XI3DXx<AbE3j~YPZ{l^Ei0NpAP-!tgyvH)6QXQVm=v>)Q%?(E^V<f$fEiB>y@z4zXGb?_aCR|#H+)jd0M_tDR9fzlk1)Xji;3M
pS`BS2`UGiJ1LqSVNl*ABQ{=?t5s{d;E*O!rAtJ^pT7FP9sYug@WHH;<aqQYfHvAYUG(+>e4)oATf9H<zvuy6#M({6DJy8K7L1cdL|>Aw<UV7%i_kwZGn1$F-gyJk0R_C^NMZts*6W3mHiPzh3%&jO
IOw~cSQ^b13hn$eS`($a5H~{X+sRUibPa1T`@wm2=q55)i{>J3MoGQo^2-ad1cy-`*g3dtnryj3_~wR>pyU#UH`m?TFetc66;VETiN#q|<ma@2Ga!FF`bvr@D$n3mZWEHYn~=DbXJgF=c<RGph=$8+
L=;8X@c-L5SeO<c03DR;ZoASl)ukQtZ7CgH<$LxRmcI1ImG|b*5&VW7edZfkKA-TVS4i02h#?bJ$uk#Z09`^fLPq!JFhA&rok=Khml-jYmhNL!&j**i<5!({_SYLf><<mn3w(w@Z7}zvW;8@yIl}I~
K^!jL^*Ru&&SB{ppN2NcDDaqZD!X!@Ax{3^xW+kw9)DG#n9Mh5Ta<!3zjKgtJW<AHm(R*-UTFT9?F)3}Ard6JXs^2wpSyL%g*^sQb$gaqvL{FmM0HiBNTvt3&3!X-Rr_xD$Y~F}?S^QH-=^oby1syf
*B5$JD0@$E&3WtyPs#JiZ8g=)&sVGWIgBbTFR&<$m?3s5t>{&JCUtTaku_q~gjjcQdAc+{2fMgVyNOkrXjF#iy%p&WqB|&QYKrp8A|^Igde~t;EO9lfJMHojq5It*0^h^b9gq9^CI~pRrUx9wLItb@
{}=ZsWXgS`vZ}N_uoc8nk~(@XSfg@(Oq^+)+Sv%+$1Jql?Ku!Hqe1*F%GFAOoPRy-1mGqTZQei9agR5YH>|?QijcTp=Xa;(<SK8#g7?RBnM~7(FVh;!I=Oj9ziXa~E;Q<)W0UnTK12{o@IsQxU+M)8
r%DX=vcw0u>U+xv__mjFGDBt!WS+q!r6xdL%(!W}&`YmhoIuiwJ;L<{*-3s||HE7BnK}tNO&XB7-sKjaZSx#}75E((Uec$lXTJB4bAG_YpryfIRgVK1vtk_%8+}QkH{%!!P<*e#S~3D&F4#eoZo1tP
aX#B?2E#W{vibei`IDc|ZuOPieJ!OaR%rY$^vD@L2TBXZrP-S<E=D6DB3=WnV`JH4;it<}DAWQhB124{qQ0BIQz~$Go=p|=MET}JBjq5;yF=fGKy#Zx|Nl?)qLah#Qj8j8980_j&B5%tRC*Ct1zO&I
?3cGi%b5o8VGj4?kTPq?hjo09Tvoc@H|)q9p%LGBSM45Kb>2xEoLkx>!L#ycSmiGYN(`1#xx^qmBit2z3z>B3TiZ2FJQ7w{S%?2Dql~49a~K^4@)foC&lL%(;S~dC!j}haSiRbGvMYdnqV?`&K5;$m
QC0p~qv;oiX1_WBU>Nb3t6h30PK*Riq|I|f|8sn`L-PvlM4q`32ZOUz_a|Al35BEnkX4&4$rLPR$6&QgI-mb`L}u<{K7YGO+asL7q~Gj)j&-LwhNar=WVHiZ>C0%37#^AV2Kckw^Ht#&`r=wC>zOnA
4>u>E)iyp88IeZ7`kshcTxLFl(+h$1A63`(%Dd^+#QScc-vuCsE^FSJFNpy#i=t?mXx7Y2>FV09g?WdF0_iw_XIACSS3rAFl`~v?%>x^RXJfiJXYR<J^Utvz*Yg{!7K}J%yXsds64OQ}VCj3L*MUL$
B#uL68sJ4{E7?~6iHxueLv}>w7adHRQiV<?e?5BaIE_KQ=v7@tslBQc2=scXh9~Vv(ta+qJLv>6M=wqh{)obHQpxbfw=YKh%51=ccCNb$0cyIYU=u<V1a%jGHTa!>McEYr9xwJ*#4i`exj6HF+yto5
#yb{Ys8+{M-KnFP3gGsVZf6f3TrdR3gM|H0`)%7u9N2QMghX?J6f_c*NM<DzJ?f(^pc}lW)>Hu&`1oYtz3ONsDVP;&(7T*Yl&o1+?(Ekm5d4PU3bJ@?_n#{6r*nE;o`5qr%HlbdrG(S$%#t{$Ek<6u
yWT-k0{fB-RX55XtrG7zv}|>cosVjwuwOH$93PC`MzSs@x4rJMh?<69^YJmz_K;DbR;Ijom`Y^w(3R{uHs_!^!!l}p?)<@x0uETv6*M0}S8?DK->t&NVgt5%?$|lA6U_9}YyqcUpn$&uWW6Io&)lE3
No66<TI=;w|E|G`LifH=pe@lkY~claEVqbsYG=<~<yHgaNYTPOP%TW&icPwZ;PxK1JJ?kgFRTZ&IahKI3LXMg&<V)vfshsh@{luJJH%Q5b89^AG>`#$Y*bV>Lt`pzu4YOlL;SCQO@S{{c-Ym7Z{S~V
3f2$NLiZzGxtlqCc>h)(O5FNvoiakz1cAvC2SwOW?Tk)<Wx(oI_tEh<HoCcG7~YBm!`?cGS)Ej}ayb|-<-BUBs#J|LWESC03x>)Pkt#8oZE2_XU=bmE*?C|oEGoDOU)?4?1@zSsLKy9-<pgeWO=NuW
X=?NF`Zm8X7S>q%=rn3fSx~~$ugk;-N3^J|4#@ln*k;;pozdKsqiV0ECpK$sHVp4snD^MNiKhNqaeb8@BRdgYA3@#L+wnzOr>qC!Q76QeUsss5QgOr-3OanYLVO3kdrK%-DR*~&kPxz(ViDx*H~~>l
T*fRo)+;;h4%JH3Wx-*u+dp-O{D!aVn0ylJz>Z%aEzGMx<4D*%kjILFfs$(*;R;=LfKr8dC<E^xD;(XDfvM8yk}G}66Y~*|v=tv~9c4K&L&NQxnI(6BR`Mp@07;F>+>vzDLjIMGghVB-zOmJhf(q|(
zfKN8@Nc=icsrHqr9WLp_gS$jNvaL*rNS_u(`!`ZIv_%2&J>?`BZDz9?lL`be`YgJSbSo?ogBxQX&7-brJ2?=3Y+rAvsM6~T7k##R~*NVzMr?FKk}{xIR_d<ImK;yfk#3B!Cw|28hrbh#4-U}z-JB6
4iQKsl;6<Sb?2jaX0kXw{CshXYJ{sAd4kOESTfg~?)vjFr7ZL?)L;cmQN<sPc7)hZJps&HtDt;Xfg;=FfvP^J=O`FPV#G9D&4~QnmJkT753(_cY7?ZyJeZv2KF)LmOts1e`9ZG4emepizB>$dre<}-
FK=N;)|v~z;#qm-@r7Z0Vrh5>dYGbYXOyGgH}GGuzSlA@T~?5R%R_GHaouui6N>v|BDkc>&z=1i_zNhp!|*rn{W*a~O9A<x?vm4FYLL+F)1PV&KJ$BF459qR-zL>=oXq&R3UDXnRZGg;eZc<X@+nR9
Y7oZ4%^Vk`74tdg98uhm#cBuuq$<lcy;awsC|lV^!afwVEni*S;<)0wk8nzjL6pO>;QBCPOtcZ%Xff~TjeX|(^O>93tvhoi%rCWOfK2eD5G<2~+z5jxQhvUvGVyd!?%bXt>y!A;!7JN0G}(rIt!nFv
z7rTfOmmvv9rZ$fCvy<lOD|h!`PBYeN_>>xG1jONm<rjeo|JAtm+{QX8227TzM~&e>#PV#gzA*Lr?#3}etuic_W0B2iQ-&0b?U!snW*Q*%rWg6`szCrX$QMMW2rIfa?}0p`L8l<x+3pdxVJS_nM|C8
N^x&k1=X|p<dF`*{1m&#{V6jcdPCH4^ZsSD6OpG`+}zs~;$WrRe$uBNW=5?)NeZe!K%j~&)BDpcYYAbZXg>jwoZdgepW=k&dMi<^_Iy8jmqvbr5aA)w8!h50{D?h6?3@ft>!^)9AN%@hL=ar@f;t*G
=M-J=)`O&WU=-|%o$}l<5@}~zZ>EqO^U7MrC^`)ayA_Y5*B2M*D`Y<oGZSah4JEFdPeelZbowU}!fJ$Ah=tbHuDqcRGCOkk-(TxBY;Ai5wl;_RAk7DU(5L<=!`ZM&E}gD#97BQqL<4q0*1hIa!vCTb
!gKfFI}{&pQcuY-Hoo#^)$p<WE`+-7nM!L;-l>J!F3OuR$zko|jK&sv*Vob>i_E@gEo|@Rb{G6oUo{jINmN`F)X|rFonBt}bb}S&oBYVOQbw3R63U3nMgym4eCNoTv}NE_8;+oHM!HQwH~{oJiFjzp
jKX`wX0-FmQ6^v;9tpaY{bkNAAE`Q^&}_Q!E)@$tZq&vEUA_~dRD`EiJX>6$@BUtK{*NDHKmSInk6*lT{QQ<KI8p(XRgPkWER#`nh}D~=^2%A1(DjA2y-dS!wrc-dI3@G02kG>$Cy$Cy-VH!BtVI&0
HH*uiaNQ6eid<TLtRH4JRI3H;k}U-?S?kK<9Zm?4F$pJB{zZ>b2LSq=u@Y2=TH^l8?0~H0xZ~B2hrsK~Qc({StIUwS>Ojk;&^7osN(jVj5k*xB#w~7n$%KB3zd;pVIJ}-EuRXkl1q_jnBvyjzR+Ay#
#60?#26hhziqsRg>Dxz3V!Ff$4NT2T7E>ZBvCbjaqEu*#)Uf+)QrrY)7xZO)d<E3-PZd9k;-)@YP&`w3M6cRfgg5ubjqQ}a09hq+4<=ODE1ek+W2W>5d|;`yPRs-Kx8jOI^5Z{TD1Ol~NVD5Hao@;x
fKzLutp@?T$vVKS>Qy+kH@%PGUeTE@%JYQFpmMesL%>l5;s6lsp%Yur?NRP8DIYVR9@Snu;9Q1S_d?DUVU<ZsiC7%1k|B#>J+!a{XV?bRD>!CL(ZLgLK##09n_ar4cTM+gIH-%j=brZ0y8q+tYa%Ou
PK^P&3!U(qKj3oPS!R8l*7&4PBJHp@1tG(h%ezCDYJxgu;su3?d|#$qD$Z1@SGp&EEUUY1AG?PQh#pp}9D)$Q6a%G|AY#6@9Lh6eS!TV1X&l!cTNo|0ey!&ypFkG5&u=ieDw%a#$C2y@ocny$SaeZ{
XtQA6{;plx6eqHKljjV|RlSh+YE$&YoLVcX$xY|NNu@lzkpX<|g=k*pAF?H}I%YKhsokz1unCWEPH#Pw$OZ#E8a~_8mYzbg0C(Hdn8AyA<{eKC@PF8WJ7h<ffa{d1AhSVUs<(LT0<&{<^Sc!Li5r}X
{^RL7vb*}-3+b`-x3>n99<u8;6lC=J;DUn3`-ZlQ`3=J;p}HFtORJy20Vj_fS(388oM-w7O&OsU_ccc-^tYLKZ;}nNJh#nEM$EKby645GPtTlVRyh75H~17&sLW%+(sqP-mN&vCkEDFvV%%Zig)9r=
E);`9@{#_gz3MIdh5DMNX_vBbrLW_2UAN0|k;*pf-}I2vcZHBY)t=>7cSve2<D0YsXASk>1O=3a7R!(=i8TG8lu^98m<_hlIW#AWk}MI%&YBbm9AqZwT<h2X_MFWa=1+zaBN{`Mx+`ZD`6yal(G@?h
oq7o0n<WT2?x_zs<3`92*CCmQ%QCfi+F<7$HwxubMktCZ4jxKQ8tKlgT+W#HfD1k<q8T6fA0;f4E%T`+mIh5YACf76aX|INZfDY5@IACe5VV*q0(5QvwNZbEK3>e?7pQ(L?{z2q{30h>hBW;_Y)B=f
tW+3u?50)PZ#0D0TC)dN9Kw__l=U18L-H}QTcaTOZ^?bYV+k7-a*Hj#Xmh!(?QPN)8(^B%_2VO`6}Oc%Kp-Zm;RKeh+7cn^P86~db^Qq`EpvM&O49{0YM8-fK;Sw7BxWLb2p(JD85AUsQ9kiO!N~!I
(TGB22Fxs>0TZa4?UKxd89x-gVd3Zo^lN8t%7v7q2vOw-r5>3Zk;{8-nOR%5M)PdzrBY1I)-pNNDsdWA)5CBgut0YwT;rpLo$c;?a|mF$6~@3a;Nb*}YW$x&<+a&^IGO{hoQ+`WwI1`lyLdsCv>wwx
6q)y248&Fvvq}DKrS^yOSo0@AtHccM33IVz5+e)kTrB|P`?nHUXXIXNEChf;c{08H4V1sgce(_ZX|0QUkTy>j>rzC!IK)b#jtgZ}<Jz8v*+N&RJAg(}x+aYJXPf{cI4E;jH-g|p{QEIX^1(ah`iLeL
?iX}=%su8j(3_D-G5zWsSdFVh5Jm9K7G4vFi(E?pozXn7^3lAvJ&dk?Hc!K$#F=X!ChW*{m1OW1bk)xm;24T6`l|ilZmcV9Vti_i*r&AW%x9@(U?=Y2*uxY~VasGE)$t79J?efRj6|*anrh**+Z<v&
d@(xStZBW*e}0{xy~0fqvaGOuu(A)M*OsgRv|sfHbm?WSL~>f*=d-+9-$?HF#Lg)!WV}Qz?fgT{Nn6I6KHQnmyxyW+arkF-pzykzY$p|vn(i|>0*8{u4;TGs#;%9j9M#CdMR;`$twvu0p?mU`oyl)0
s5UAm&4>EMx>$uAD3j{KD1H6a3ymE+1d)p$8SGjK#qUqe8AC^4`1^XhqNv4oIx64RO-GC%Lo%gm8aXM34kChrjA{Ntr0SZY#V#%q@tQ&g2lhS|38C9w3h0`HiPf&XzTk6VymuW2pyREb(Dys3I|X0^
53+;eH%#~zf*WrR-3;gXo@KVkBDJ#-`R^^bi)Tz+tHxNd4sP~PF?5S`zWS8jav#D|D^sNHVQVw`D`1uOXZrmiY(24*gS#=%J!@$tURPwS?cYm-D7T7xjGRHV$D2<bYoGh(L83=TAdK*sejYHdjGU3$
*6$|Ob4B%shrf?wG#EaATe)Y-o35Ua&RWExG0K6-2lLTw#WnVzc49;>^(A<TEi|Yli5K5>8aMruZqUXy=)EZxMIoRI3Pm{y=sF~C4#_eXfJ%4E1md{Hzv_#no^cJ<NP(}^t`n1?xF@|J#e{rAUGI-5
{w_<6a))oO6DeajPLEjUPx|zqOP&%y%s1Tw`&IgXpUL&OGT5Nm|87n&*8z@(HMgg+<^&QPN;QI=@hD}?wLso7x)x7pchzf8O2}6^(mm6Xe^)j+&*T95^By;kqPUS)hor=pWUh6FNP{8SA9k2u9b8Xj
gdN5^vG3yGkPL`;Ef`hsD(~^7?eSWm6buiAo&kt8H&JkRnT?vbp$Axf*X{2P!3^|Co)4aQ(!ScnuXZt1CbH(a6`8!eAH+*z&o&k$ZCGfbm69VruFevjRL>uP<H7QP^Z41lhbk}O_@xUbTEN&~8Rz-(
x>gS|>NrxzVukLgqV=}8s#C!%k<Lv+yp4_wPpZ#%H)_|%=kxeN<%`1j$h6?6f#|vXlbq$CS>m%=wJ^5Y#&p<t>%NEZiTBVdiwIUrl+@|r+DCIzPMgJNpAwSseB#`xeYYQDQvRUu)Le>m><A{z$0LRT
2O=glPvzYPI4Z1B$MWQS%p7-jw??lVj^uz^Tf5iiL=K7>;AWt@VLZlXH|^N~E%H&Q#=E2UD#%xkd@v@mF)kx?6rgwau1M3ftA5b5@CHrZ{!Pd73aeF5$m9Xv<*cF_sBgy0670davONd%T3}<~9Fjc$
6feoZvg^aOKt|4@B++tl+VrE}39of-!}P{bgB%&Z+pc2Rcpj}8P(q;>9`ozIHxIa!NL_lt1abG1K--(uVOZm^e(L`TL;*DxqF#cV-?d7bGh~7zvw)b^e_IeMU_TGHmkX#AkTx2M($6Z8sAu&W=u897
$*OkTaSViTC`HOg&ND@FLxN^XQ;jPCF2rZ<M=C!c0d7z00qUjq{qyh?daFOgbiVBw`-)+ewx80Uy=p~qqUrcR+q!MB1gaK*zAV^PgP{e+W<zh(h`D(M#IxA+1<c2cY_r{x^M3nzib@|rmI_n<VmXbb
zPFh>gr-7IFr8ln<W|wvRQty$oYvbIzmj$g{0TW+%Mjl!6^&i~3u$3Sg<xK+96s&R=hX<XJZB#wmqi1ZKf*f@nS=Ggsu2*aLlZVqSR;N`4U8m1-hwg=ARNL~QIeAh^J1QuZdbGM>?m@3C<hbz&j~q*
)re)xyYriqJ8jTu;@5Szv->5e2DajE%R|mlau**x+cc+f8h}Au@z@OCuFuG`t7oq!bos8<D=-I}r#(j2{4L|-kq62S@(JHs`yKfpOh8kE!|bz{6CHi#Z3PiH-VH(Z!!vvGauf`p<RfWRZ!F+_(1ka6
MImw0D9K5a4^$sWyZxg;a>w(+m&fw*;;ijQPgcvh&-*R0N)ouB<2$z_3O5R;u3}prdjW>->rkG4%l{)Q32m<v+X0rK2Ab*i?UO>For7hJAkAbY>>e=UgoIqq<JbnF2_p|GF^-E?{*pXlgafot<ZTrU
x629pIAWw<G309{Ks|6#no9UODzfrEMJLdVgWJFVf_e-3X57Kviz}?3oD(4rztbgE<MJdX#Yu2B>??xtkmE++9vWykz2eT^(Y8-;2Xs3eS}Pu?j?b3iqObZ029?KO$&24%(QHO^!>IV(KmzW5-70bb
jQ)zIrhmH`bRD>{Iw-hau%GD(DLsruB#9MWjqLe+%r5<98-G&WMgaOTzT-}m%}Aq0`&a&`KL*sx*_+2Cxce@DoK!4e?|sx&X74i2`3fWkHqqhjDL3dt2>$0T4VjXwRKT^NuKBbMZS5AH9Hq{Nxqb8}
hqNeNJ?Hij1e)}9aLfI2;~%<mTgv{aqbcCt`@7!5V}7O=!if2DsAY-notr1)LOF;E6<>j5!_?0)$WM%HkO?1xEMy%kprN}aa*k0UDTHv^Ykd~il&9Xg)J@>{H@q}QoQzC5#NNUuoS7J?ap}-x5&L;5
%KwM8_{|P3#OH{TS+*2=;@t)L1S!zIW)+ekbc}2h+e7>`g6`lP`Uz<s&63{Q3MRzN&(}%c_LmB)bQW8L$bXOVw1dx(I|m6Wp6Bw13G=7;tdRe{Y;eEq;i2{;C4YyLuPSLQ86O9^8jPF4yypJnUMj>s
rF5y)+W`<tPdq|z0xbP5fi&El&NWbnUpIg&qykC}3wXugN`d5`n;S24?1Gf3rsdc3N#gR5wk#ud>2N5CMJ%IY@9>9shq;nh$XsGDI3qDKsyN~&zNOfCuU+F1Osw$=|AX7Z!)HbPDeF#D#{ho)jY#8}
!vYAIXS<?UEx!k#cQ-p8YK3AJU8U}3VDt^CM05_p5oM7U*l^|VP2(9hw&Y|%k7-4d4E+623Cxlj!w-<K2E(mGadTg086cA(QeSlXnf<kT7EzM_igY1m$!b~0djJ3at!?+I(&|SZBQ<UIrakhP6*aCD
uT2lggktgdp+?W0;&mkNOQCnhU~Xd-Cjz=UeE+856_mB_T-)j@u1Gt|+=4MFdIF>ZG)$Tfkmo*lS>pN*F&at;5?=WgeT3ActpF5Fa^HlWwdSjtTzF2l5<sp%VLU4qMUzK!`gP8bgySP3nwd%$n~O}I
f;Nt^FPOnI;Et(Er#~QXoKG}Quj>^b)4G?58V%)i_pzVRJc~!XO5)-;nWfg<?MgItAX-e7==B*Dv*TE=P4?h&)<CnP85ILybc?!&ocy|!sp>g%eql>T$ZEamnlL%E=Y-og^c6lqTnh6bs>PY{sJrbR
0jX5B77_Nn<{D#nh79r!c9ah-4TU2Tp27(leKKg+9bYOBz9WWQe#I)8yfw9YfZ8HWpQu__X?)V|eEIwwo5KMPSpJ6Sy3&6XHp@niHC}>q3tnWx)64o&J)^1UVH+<Pk@fiAr=EHGQ#wGtJTz3xRaold
=HH<^cd=L9M|@rt?W{Mn9MBDAS$_Cvx)(=AK>r7{Bu*{0(tm$i=!IH;^LR|IfodeR66aD71R?lcKl8E2iE!|8C>06bmm+#JbZUaE^X(1is#R6P{*~$yuA>uZ&pXagCRz(mXX93MYsi`cBYSHkiv;Vc
!}-yT{!cVE653dnT4WG*il_OgOAO^QE)1Ta($#aCoRC67`9I?^??@^sC|BUV8XN&Gy#0^@l=1|3S@6hq9gF>k&Q4;o+2-(r)Pm3mq?1ak{M^tGcb>u+7v4F9GcA*O3ozb+Cx1$L5>?2Q*I!$gWS;o*
GU#4uJV|WIcbe#VJQCs7(r-4d=o|JlH_d*T?}H#q*3obOoE)Kw2=R#P`x)6ZM6Rnkl<4vS?{4^oldWEqcoOgqhC(z6rj2eNl$$Y?6@mA)39*OHzlH9ECk;0dL?1~v8qQ=A%wC)?NPEJjTlguCW1~ve
<XjQ1<IcfCaOZ?#==ajhM=^KB($W`gzYOquPn|{$*meV`ZsUwR3%yi-owbE89I4KeQFU-5@>gN)i+ICWeSxF~!Sh2Is2!(Wj7sf`?;qA#LVlrE)noI$FIB#H5(Zdt`W>-W1r)P9kjpIDr)O1|0bk&(
A(LP&Bu)AeQ6JBj=bPwq3w-IoZ>T+oIg4eqIaL#;0^o;m?#+k;gG<?AKo4iY#n>8w(y;CprCV5t`aB9rU$7T;rYcS3<Sw}LXT|<2GcV-nKb%sllZ{1sv4jQQtX($-ew|ZKpbU1vc9DijmYMZ}fYRta
(xMUm=T<cWq503b2?17Wg5&kteI8rUa?D0n)8RPMz2I{N`@+@aTdKgti*4n-T}mgd{A^tLif^i~&WowjPL}ej^g@24Y2xi-GVtlCc*&=xSX`_PCNSQRPZuGUfpml;zkGREj^7UntGn>ZCG1$ar`g<E
llls&e$>G5=9f>v+-IE^7z&vT(k=ZuQ}#)}wp=IxK3rqotAdfp3_$J!r5Lypj#2%&+(I&Dz}^!G3!QT~N8iAR@XNsT2B~$E-~ce8{Z%Of_o0WBLR3tvHRsWuFpd9`vi$z<))ZTf|7+$_F!t^c|5?ap
xLms1E&k>1ZaOT*Z;R?+tZ56?Euv&~Am?%F$x>{nCP-tD0w4Fi6LmStv4`rEg8J7JE`=NMI0Z&i`gj0baiFbYIC))*93|Ut0PV)ja*TPaM-HmE)_6YO5qzQvCYn@Lf27l}MHW+YOvb41F8O*B0@dXs
y`VYVl}lFSUEw%JN4=`#+zpIgt{_=H-OUiAPrCM7_fhT%_ic0)D4f!M;$%bfgpwW#3?CC1cD<=M$(K{)uX?wnBhRMj?#^KP=Ee{%5kO1}^D~7zza)KvIaj6nI3WqMYF0hyy)}KyM)(eU(j?ZB3WH><
XbIW6wjs7n@+rWkBwBD&nD%tVG6(c3`e1CL&t#GRkAJ^jac(+<d7+zi9E4+(F3{Znt<%z#fb|FVD_`yLw*Db&yCTS<$~G|v_5<*2)!#eqU~GSuN(BXkBHEY7df6<LoY+#2^nCO~A>g{PKBc|20!`m4
>qe>6A*WkTfR61h=BVrfzB(pcJg0|(0X6mKaQ~5oqggf#OQ0xMTZuv2)B?9DbHB*x$=rm#*c&rB4A+`UN)0pe@j&1ZQxtDAc}++1S0`@2@kFOm25dl`?Mw^<4DzZX@sh<c8j}#`)S}vi|6xI*BFL#&
{{-5e2--@@i(!3@c0O9M^<H<TWfHY{gSkvBzX#{w5IgS~HmQ}zn4aSGA#XWa$ZOxoDd+FYkR#EGKyLNlOZ+BD3y^T++;JtAe1cFBRE+c8GNfSt%|>!Qn*AEuYxLHP;JQsVvaGr>A<HZJ{=-H-I#R;a
*jtuKHSn~Wp);zJ-p}%BvHDy>oK3P3ZSimiNI+@!T#DXHN)j}UTH=f?b1c`#RA?9MMKaVH_xW%+C>kiel(_)EXEBbZn#8|3vE{i&rqq0T$56JhW&=nPk~b0{`pW<}bFnAzX|4==GjDO>FKi1X-Zi}7
{96&c?`ulg9B$2TX1C!h9mK{V60PfMi#i#}0nLvNd-^*Z&&Bchon*;S2@aQ$$+O==T>@Wi+SXJ`w&jDn3=~K;y#p_xp+);jrtmt93a9^;xqP&YG+l&MA7>aS*kN(nMN<U0pYuX%$(gC~P)d+Lej_(O
v-mw07-{!wO0?hJ8&xr?ZfiQUy13hKu|RCW4zU$%EL3SG=~<we<n5FdAFTsBA4y+=nMZ26@gGDX9cK)n7)7J6(Y)U5pA}tjHhXKi*RiJ~M&sfbW-bUJqmmBkiM5Qh?%MEyd{45W^9lpwPqckQVNQ9W
D1=n!TY~K#MXvS`1)I$i2(PV0Jp#XTax@8Fa0Ru(^F3JZnuj?oUZ-EQ%z=Z@1&Jp&66OKxRye(KG;axk6h4#H-?<~_n|J*?`hLuJ&pN|m<(Hs<mOtLzz_7>rC>%qeZI6h)N*#&^fHag_))$u3fvMpm
E`VY&t)=@~W#g7Y(uuU_Kg$1~#GSLsvH-VY|71yOz0aLpwypzXVqx<?<$GIzp2{VZug|$V-(cz(Z88<7dtbR&wF6v(d4&S3kUWRy2OewyPO>0`CJY1^8$<W<8^=prX3plg8OoL4R->5c!w)uL_eCL>
J0$IZnmDR5@ZSRCkvyL}vi%CK$D4!=9{?g|S992VbV~lL<MsCb<zS$}`BDPC5r$B?8*yGUB2G4_4Ob%e>t7`$92{9((oFw&Mgx8pGq}HA4A%BwV}!k|*~h+Zzd;l!&{Ee94^bz#@^kv};Cpem&yQ9}
nk-(`1QVokuBK!ZYC)WAQumL-f{eo#{pFi*M{m{sNzb{3uO8THUR4cYVF$ocyA|Adqc?7qFUN$L4*~N)Ymt1y6LG-(_RC!aZD7@bZhtGNbJ1mcJWr@~m6U4o8PK@Z{nl3;cG3SJECQzgzg^}2jb3^$
sIYq5B19`n7Mg?^0YI03|4K7=KxHxEK<2#Bs1Q|vd@;&A7Zi7p<DxN>T%9`)CJ6(5QxzBlXZ=x<Z%6n!(fU6a=uVg^*fZPH`#gIQak6cksGb}qb_)j-f>MI&?2^OnwxMVVeXp$SVnk|>M7%E($#*U2
k5|OR4uz_(Y~uDPaV3qov#^^n^Z@S0VKLEIAfIlEP8nKuV=}*&bcJbwxY!Y<rJ91?0z!S>QsgoQHG5M?UFr{?rP=lV|KnSv0;EkLh9o?H9v&96mt?>fyA~Zb0O8ag!q`j`$Wqaq-!(4gI#{byD|FN@
S>c;TGG8T&!7N9U)iGX>Lv|PF`4@itw~B!lv4eGB$P=h9y;*5kWR`5`Ikbgq<0P2u1aG)eAZ-4>0~M?}P^SO_n{9iQqiDeJ2{!+O=49*^MbzLKknr>mwd>uW@8h==cqvV=c$rN4!8#nwc(4yCLDmT~
Qz*Gl(-X;&31@!CFP$G28sU>5a7u+X{yN+YJUL=~?uX~$RAFS3-L4g5d}ik8)6*oKCv6(XjY#{XRA#SKITJ6;0KBP7Dz93$@-1@pp~Kz`7@(7Y+ywI1&Z=;4<>zVF#Er08r6Jhvb-v<J>~au2nW%Tl
VH#4*X%AaX4KE1o&nu{r*4|227_sif>Nv4Gp-6oT-X#z<oANjRZM!o8{yf|;{O-p>$jQ^+zJ)S4?nhrA+vyXg>>PEWZp+drsM6!5<2^YJZ_>hCfGqc^B}uK}D<7@YM`j5rw}Yn5V|U+3wmJ?1*z!W|
b^Q1c=kMhg>~y@meK3aJNc4y6`e7z68y5RGKc^x6u=y>RHIw;DvY#P(IFAjSn`094mCGJ40XIZD=Z^R7gI`q>pCgBBjFWd99A`SqO~h3UXBl$Xc#uyVs}^3<9FhwKIdW5?l`{t|*NNGtlj#H|LAykr
5$xwjRpX5sbP@v`CwqYiq^^ce4_q3cjcKSmo?Q|*6)BixwL{gZWPcpf19J5;C=bnY&T)Adz6r2Syhm(5Z6R+B1FL3!O3+&_ZYTc8p+NNBHiE_xZb>zcdYawmyHP7|i-M-Yeim+MCV<?rj&fkzZeJLI
otJdFFRVt1$zPv$LsfZ7vCe#m{D5=FoAjmH5J*0%!VdInW2FS5PsC+XYbG(qs?u^XKA8*m%1`KTL_nN(!sqT5DPt|p&ns<&P(&x1tm5X=6;iU5is;<eqJT{b=OZ3resEUK7)p-Nl?~JtEslLvt&q{0
V5H(r2J*t_@imOIfal8x`aysM*$(>8N?)MP^W*7A*((Q?&1YMWOzq{$M16<_D#!x;TR=(xk8iW%W-J~7>VeYYIqYT4v_mx<lY{|j`{-mqJm_lMmR2ANmuB%$x2;+jsXf0ST{s&sb^YE)vM!ZJ>zAO2
uR2ISk6X~JSSwXY)t>iSNhb4slc0czhma9j)8(4zK8^6ROGc!PT$Bb}6Qh>%*(so!VVt+;L7d#D@orEq&Je97pls-`lho+-8M!0|s9Qe%2BWb@C?E5E5(@34=Y>N}X7lCfqwYSWZ`+qV(Z|}@;(1~o
a1klMrFj+H96974s^EA7VgSzzAsLUDTi|te3OJ8^aNan>t1{^P7mbm(<1E9JP7k2iS8Xli1v@Z!u^3@&?caiJ310JyS)Q3o2mvCVDQpGNiMHwYm_WA427UF&`eVU!1TjEI&vFPRv8CTx_o*|t0C>49
FEXF3VbTrR69@)8hiKP~yAMNJxD;)`Y<}Fv49!NbG+dTy-yFN?lrR}AP<`NioRT}7zH-)#ElV9{RA=5Wlkg$*YMJhRG)Jnxt0HVtIr1pJ)Ye+UECcTv?D%RRwOp*`)fM;IacfnKwO4cIFF>%jY~w^S
*$dMNZ&zSv-M2;dz^r`ODr)p81(U`?H~syabue*efqBzstbA1GUqY%NHd5vijh)ggqoTk@xTq}9&S=Ry@!!qXy)2*gDZrE*e2`Cl5vig;Cj^#)Jl<(Dx>|9ci9MI#iZuR8$&;&Y)9Wb`_)lQ1rkV?}
m+`4Bc6(V>5f7|2Ex`RK2vyUWM)!F_m~mj<!X=l^UQRx*Tqd%K@{d(OND@v*asIHzIh$ff*dwgORhFf6X%qr+qeMge5J+{IQ_UQj8szwZ`g({l-GFzfL7NH_*LuWs^{snivsCgi!W`}-ggsaDH`h}M
I+zDXw#A$@Hc0>AZGvzq5}C{@w2xxc8<Fz-A4UMec=XzbX4Fw;NBaM^Yl7eNTNuzzlPuno7}bfR+jNjyccyp<O4k*#8K0E5<Yh+;uLK@lzZ83a*Gj9H)9`60?{q$ywM}rMw^aeFmVfxMtY%Ij%V(N4
I3Q}gT>1COt&w;k`o+GiS#(!A?vWD~uZMHI>34SOcT9}w%``e4`>@d$GkAOJe9JZF$BKX`BQf9>(kmhm^pPksQ&LCE`K7k&0J;|B@;6E5fo>N5`P?npXierwL)-=x62A!{opy;YCUZgNO`Pg^esrEW
<+f#K1b3(XtW-r}>h_^lGRZQVtVdYyNBsknI7w=4tD*f@xPTb5CPpJ#Mw_bT`To#zqw`@@xkm`3h!>W|@{dzIksBAh8g8s&Q)@zYlr3fHSIaSxu38s#_kFV1i|#h}xALBr)@K*6Owc<K<lGnEX#*ht
H`h3oRvyrr*H=>2vL&deNyI_QPM9jEOs8TiFqcfxi8meVkc|?y<&m_|{L`l771!W|69=2JrMAM43Q<8APL}qbGw7&#AAf4z*Ku<X_#36`JD30pCv=|+W+#BPeT@qrC&;O150K7+ho~Rc`?=)*)hc3H
cV9XY)O$0SwZMOE*Cgq)EqZeh2p}r7^7EsY2)IGe@ET|(mic0<xqDgpoKEuc83WGL9Qkpy@+1V0w}aJ<ICw@L>a}N~GTrd&(uN9S@wr+(6#*#yL=)~?Y(I^-(7>8NVz`y1a6DWWfq+YGM6p(_+!)ry
ay>LyCtsp98nJ|=P@mwkp*#lSu7PF)<ayS$TmN-wqerq&n0c{swv~r2l)GWrXrOE95C&m~crs?cppP%qh|(tG6sQR~NDf9iWuA%*$~*@RKh5s=&?*Dcd^R`cDMxX@89GOeX>3YK`7)e9ExI@gzc`n`
x0YVMA<$OR;x8L8F)a%P4Eq63lyz(2N-(ZZiUNy(45P=xGqe|N%lD-g8I=Z!Bv3X+i+N2N`bg-%?3+p4vc*Y4A`#DBN(N9yF5Sd^8GA5<J${T4s)$Xo7h0FuNeLe8NIc2#ci|)o?+=@Y!ttVLi+Zr2
encxlkEkAj^CJVeDOUN0X;RvV^0KW5Us7hG(;E#hEqHFPyt1D**&$3vKt5mXpsf)>TmYT6gH4l{_vpQQMGFpTGl|jup`nxa`w2#=W1l6SbHB#wnFSQ<KoV%DV%w2*MtL=Nlz$@r0aWwD9CaqB099dt
pqGH*MBwT-_6b1}Hea~4#OaMi>r1<!=-*Onfj%K4a1EuU+{V;sE`cGFlG@by<O3u-eZmboF2%7OJCfQi^2mp9!SrXr;fE(XiOpDvww^btQ;MoY4NeJCE?8n#9S{Eo?+Gj4axS)*;f$ZdK3=2`y$2Ww
!BZN&d?5kr-WliM2PN60d&`Y}rknEL0mgt}xZ90gg$zE$70;~jr9!Tn==|Cl^C9O1h`|%2&(%Prgp-%A(R%dBMS3)645hdzhvt9qTSag1v+AY1s;9-E0OIBz3c3T`PKI$M1cB2G(-tQo5{@HPo}$om
)^)f2*dxDQcGTzx0W2W@S(?F|1q`9K^VKm7`=rw`Hlvho+x^zLFfmJ9`CSNENMdfLAgF?1kotypVZu<Bbe`=aV^XzjmwxnMF7pCY^TT^2SipuyZ&U8)#WyG6i5rfg9ilDcmF?<joCn?OTI2DiOxw$4
?Xj$Wk;=#csk6XAq27cVS!ar|0f!7L#VxHi)Wc;YOkZd9*9NyZ0oms4sCsI5v&sGY_)cvu`Kw3ZKl)K+GCZ703>RGQB)ghVdg;oy%L25|vMrtMEjP4<wtNJjx$*V6ovipNtR3I0a#M8vbPVHYwRe-a
%80FW1FbJT9}j1h_y!XxU(ob(Gf6U^w~N$)bI+zgoC&Bp!+T{YnY<;JvLvryY{^_^GSNmfrT+#qF#cRg<Z6R2Y5tmuzz1swDXH%+L+X=>a{rqJBT+nF59UUa>cQ2lP!F+H{r1p^!}dk-A@D_wZfQ#K
Kg!i#LaK}`8ZQq3j-@8LQ`fC*HA4NqpDpDqt?<=mr-G}#gw!^iduRL}a8o=oIbKy%oh=Xkm{EFrHs4m>0=~()P%z*N?7L<>FJy@3n!CnYT<gnTghg=#i<)4`EZztWI?b`ku49%2+!qr9F){_c-d^D_
VLdSL7km>6MuBzTg+kk$dQThS1<fqebvm>Kdq4u}w`wyrtwS2EMGv-<B~z%qKmL@#dr++^rPPn9C7bpT%C1&uM$@_iwXwZxcRa1VR`MFko;WP9j8VVvvJ7^sJJ2)cV-*B%`*75JK|!?=^8mPwYk1s9
h%uK;Sdd^JWMTTAfl^M0IH7MZ%9gk+k1cKN9#L$SAgvbLzJHiai<9YC=sbtwC>y|Tota@>jl?`~R;2QFWM(2+!#m#G_wn{)eoOUV!i7X*nQh+TY|EC1c)2-~g+ziM{XqlFl9oqH4c6O<L-55sv|rVt
Bu;K5?;EgGrefS(FIwrsjP>3a-WV1}t{N4^Mj96H`pYkKBGI&1yHr$@-|0m757Gr}mJ*l<oZ~_{O>>#Nr42urzbPdiFwZ-Nils&3-ND&sSwE%jEE-`tAv1D476p9y&bo_yHbUPFYJbkQG2X%__LC%B
uRg*YZk}yHu^LfUxPznyug?>Z^~l?#QpbCOy2c25Y@GMuH6`+52$l8o1qh}OVp(k|_h8aC+Mn|BG%#Du?OsaLnWY&qJ9%wfH7rBI!F`W3dX4UXwSUM$Bi^q4X%v)`(S5a&O!7M|Z)xaQm~J_ncXe=Z
!H-GsME+hBJZ#81@MK$M^B{aIu9<hhjvxIEVm#tfdR<^9QP0$&q_wP+gkEc?(ePaH0Wm8C^}tm657H%;g(9C{R8_8I7WSV;&^AXg?eANju)GH{3N*nDCyon_>cqf3M88i8au9XaoDjHmXs_qFPx(a7
vfCdHm0;E7{H>{CesC}^jSZHa4g0poQ&dIWupu;cu%WE@E4m!e$$nqjpDSDAAC78`)A^bgTmp}`d!EuIGgm^y@<u$@Uev^z1GS0_5%D_`K!>7TxW!Yr=@ZOg0X4B2th;b%GthCq#*od=heR;#i~OOz
({lkcC0}ZJ(WL49c`2oIh)b)EX<>jgG*D@D7p=U<`RNBTyfe>CX$~PwU?jWOG)AG$nHFQP{pR1;>e%10(tFqlBhk3cCBc~&_!+FDer1ME+^pdp>9~kx+?M4iuhJ>2Pv3Oztx~>RZ$1kASaU#p$K&y}
)`$=knAsBZIVM-jPJNVk0bME0K}!i0)<B_wqE4K-|88%waY&motz02tA5F|OmoqYL^pV!Pw74f^^8ef5`jQCVa4jSe9ar!<s-?Z5IB3Xr0nF<k9rA9%RfSFZJqPtAa-!s2*zd;~LR29myVJSryY4hz
>hX|08N@2OG<mqH>7kJc@Zyq9s-^BK>H#o)h+U-#K+CLDdb>pUL`sUS93DAJx-#RtP^KtMJ*vyfbJxj{>Y{O}yK(q~B8{J^K0OkOh1N+iiPO<hh|sg{Zxin5-F~@Et7a<z;PeWKV~;oB$|@Vpng7a0
d?_*?&|Z>3py_YRb3T4#n_Sf5x{DzythBD1l7Ys}a^M(6eahF(ml0(=U#=Lr*642_68vl7#tLa9PH+$)4MQLaya?F^o`J}dW}frdxo&XsWJt}2AoTd}o3r{<;*icSTf=Zpc%H0|Tw!59g$7(?DVp7D
o#TDk*e$c|<rma^5QB6w#T*ohH?FaBEYr@iL8?p)SaHTE5htn=s%9qn6scug2R6>V?+FU<k~Y3sxl1#col{}R4wFP#3(PTzlC?Ziim&t|;zCQ$$VFX27H+=uB=U-O=tRa|J*c)&JK0Fva`O*f!_m-I
i)Q*ND~-cUzrRj@Zw8ikM?zA3!8;+H#C~q#MND-2^-m!sLfy+U<*n9QJ#yGe-36uh`cI&wNK)#Gnzmu~NCxXOuZ#~;g=^L1`*=&-Qe>kUpS-WD({Lji+E1LT$13~)kq<gI!uK7ECUH<uN%>bt(?PRT
AV3^Ktt~yt*z(V!WzofhFivi3{Jde^{B=!TfenYDjdypyKdzT?blJGyp7f=mXAt~o55e>v({mrVskPIiE|eSx0IT4bXn2rK5{GI%cz(L4KYv{O{?}6`k%t%3Xaf!R{BSS=!2GA5rY*5naXdCQN#sf0
8?mj}<0#z+t*({Kgfl#W@lN~prrnt}b4|A>!y1KeZ*BSNh1ov4ICX@61@KlipAkUb&|0ws-3E@&Sd1|N22y-U>*zI|T<B+c_@Y?d>#B;LYm53kNJ;$8d5rczEbkH($tV?a7az}lH1>&+((6oNuu{kT
;k&lH#VU*7`RwEkcicIzqp(^Qhs@@xJ39_Bu=*gc+Gyt_UmEz}=IYMmuFN=OXMy^ZcMX`R3?^)vOHN<o$mY2rLoR4>P)XgbR0~xD?E-0mmo6AVb*A%ZF5X#}UK*lUGa+>pcZAP@VK|kVVTtPcAh#R+
<-P_W`zh_@dBvlbn(L4O#hit>MaWb7JDBN>{}v-}wdWMlN9nmh)H}Z_2;7s9fcS4x@LKb2ur<6&{BAq$T+dF|Lr!&o>tc8as?3$eNotM^P$d<%IG!9wF8+|pmubrgtt1Tx;e3L<y-8`;rCyK^D=no9
x}C&W)T&oj1nb{34|OnZa5Ncxoxp`>`AWGR7xb)7;TQX12Sm7Lo2-85N&TsTK)#yhK|Fpduee`3a55Q|pk)9OnoTb3DXd@@;l>qCUDH`>E4%(O<)Zb4nX(iGMK1g69iGTk^TdV2BG}>3(s!u2X4Z`=
?XQhbRnZBjB~}?#$B*xGclWLGpM$slf5TP&0}N0uO@DNH)|wzkfImc3$nVVzSxjEo2g2JRc$8OIizAGqh|nqaQJneaw=n_1&|1hjf|iT^^eEFUsNF8M(N|-T(pj3OVRhFrA!7D3EbbQ*chRVx+iPd_
oP6^=%b$N6NnzEH$+z6Ph0|l{efbQRIu}45cc@f9-m5uw4LI5cM#00b(--Kl8f#Z&1IBjs(YjQs5H-h)PK$GsWu&Z|mRxFWPL7r{4xM>wgem|(rLxE<2b#H1j&VE6xYzgLR@JCxjc{|2u&?MG<BQO?
WA}5+-srXfqQYUyp8)V91=#6GPdniHb}c=#pm&RS-aW%**zPW{o=Ag@GN|%K3|M{)G$WXk@&ksUy!#%eNnd`|Mm>2-y8{ROQI3Tk01VDPN_iIw;$3uozGW;Pu3}K4yDH&UbZP0B@0`i^7FJr2WR|Z_
_YZq*RGfIqMFi*IqxctW<&_?e0B-b%Wi*MncKF2(wPzUjnD@or&)dOHST2^PYPS<JyNLy~Vg_@&5DYEl;k;j{g1`((8}zw5gR`dR<mv<JRmbcoo5^AJW2HP0Akc-!PkPyg#C(UXHVs9;tmL@jy;+A;
q6ITv#bI;5qAC0INUN>wMp@thOyhbPaF^^sH)Yp4berr!ZZV1+KtID4!fU7@=4_f-#XZLhZBrHTNIZKs0p$K*2vZqEV>}#r%s4#dE(N<*vqLoCin)NP*95b^8Cn>GMcCD5emy1W&QQDbr?k@P`>BcY
P0YU0tN5;Rk_QEs0n@>cFjZ{bQ7&*|rl6RX)`3sslhAY~a7@L`rJLLt)d$eMa{hEN<&A~3r#k-h(67z=V=7$O)|cxZm;?Xo=h*SP>ckYJ_4uVZ4YNMrthhTRFkfp@r{~(1m<fE9&>PC7V^AR|o71*w
?EN5pmen-t+hnKg1d65mNJkzH)d-VnFXfP0gvxEhm#+S>V)v%^)+`)sjx@-YEalNQ#Z9{&Ii)vX<5ZrgVM!INXWc?s9%nZq-Uo|S0$Rrw;=Um)OkHSd9ahFKPpZ9^EAQ0#Y$(?kJ(uSArRcSe5s|bU
7F+o=@Z;S}qV-|Exg^W|PX(7vdziege;g!C=EXU%)zY9DG|EfZwtN=mEP40TCY;aym}Kbg-Im!&uK(7eI}{+<sAf|duo(>fdvaJL!GQYU{@BvVc5g4BC2rQgTIZUdSZ`Wr-*=501~Cucxr4U?T(?xC
LuuydJR_Js=0q$b49O0n+6OscZzj<kZfu?Pgh8BEf(sJHk7RHU5{U3fJTsm-V?r<0h99<*CWh3$vH;*h+>kja`idAU?Q!wod3Q7|$SrQlQxchs<sA8Fi?vB+!R-trxJ6kYevRZ3g;RzEZoD0tsZFuy
HFp{`H@X*Z{GBTjHKE{5w=><OvOgDuFa^!w(ueu}pZB3kP+#^>$V4qr+;@%g%it>a2a(&K3$Bp3N~+qTwJggQ*XcV1S;8~^w6{EI*Dd20G}+V05-av*ld5G-#g`1z`L#v`XhXW1LRqLQqfATycBBVY
$&4uOc;(2wYeC1VUu74Q%9pJyPUk-eW{HPLs{4VY<S&ts;ro)908{W&b~DF3U*+AFmw+*gk$fO@o?^($nrWRq@6if1Z@jOJQk(@AlS3BsBoGtKgM$S;De_e=+LvHnuv`?VQfXQH-71=)YvvUPh?PbB
9R~jOPv$+<Hsq>;gAM|ibRYaqRrzIgu55>bkLO%PO-h3Hr;abKfK{eez4z7oy~XFMp$vSm=aW(ocZor2LFQ9ApdJYb$+Lor<%A-%eAJwC&qB0w#RyPRA57T|kHCUc)*A6<o7I9aHy|;Fe?O=e2wBI>
%>*vIkTA0gq>98PeC3-;n5aQRB$&&`?)?Vsy3j-i<0d6~X7Y#aKC=15nW_m+Yy4p>j_FM@XlfKxb^Bkgi?C1iyg|YkGHlO`q{22xusj2zzyBIyl@(eax3^rm74Z}mW=v7cj!m#j0UDZgyT<#boi+>+
b&Cj|bT%|%oAg$Q`W^F}?SWL4H~_~uk^)2U9$rg!#4Ejw393!Nlop+s>ZS=_dw=GRV;kqlC_7;rjbO2MrF~dn2khjY{k3Mr<)#dTgCCk$h}v`sxzXGphIn92oS(k8tH{ZK!hx>J^q+U6!JHlV{rg_&
wr%^lFS?<WIKar1$ss7*ALDl^^D(>YbQE8``Id9CM$cfTby*X^tVIR!Y1C{`oDQb8!GLH-1Vcgg8h=X}uN%z*%@uxgaGDg%ZCcUr$#&*fXoMS9hDc81McFR)i+@!~#zDk`f`n1*lz?*H+FRKX`(hR7
lAf~4r`GbdFzNkZj&qqTo1#ILRj%MxfhO;%#<NmimzF*6w5-)9q}kP~G4;!|FLw3!1L@``y-U@NA6>CZTGVQ4g1y->Ha-~Q=Wz+XN2CIRM%a=wo3V4TkIQgHDjEm$l_;z9+=FoNl`Azy0SJCuBAEHV
eUR;+ZLCfh+4JT5=&Mn0!`;nc8|-1K{YVc5AIcCdHiiJPL&Kf}=t6BOBh&mEOe}@J)hz=z#r>3KI`>m?m6MpEnNZq<LYEI0iwc1331@^soK!m22JFqqG_)9lNfhX7DnS*k-CJcb$CM$^ea$8Lwg>cl
sHDp2eN_lHIl{L`uW{JSo>GUwyobP%EV}WG-0l$KA#@(y5b*0`fFdgg8%*Sn^92X*7aGKUIvi1YD3@du8WPy=-cvo?BZ$A9H%IRxI_G02iiAIQD;hqD9h)LK*O%!e&cirtE~7N3r#8>J3>x}gF3c+W
*_W{O22i^(i8e#9EM@H;MNvKKf;WKN8j7v$SUd{^k^0>?-PMnZMuj6o(Rm~Wk@$2{2dH7+*5XpthBYNFyK`R_{<tIWjTxHmtKpf~lalZU9yBKJdb!{FM~vPONV_KHFSHYRM*KARH1(CRfq6^3?NmAc
#%75%uneHaa`|_L_38Kjkc-AGWE$#xduBcACRbKG-e&o(Uu%M@_#-<EOsHloUki-k`B3P?vjBRD^78a*c1|j(!?-D_OR70f8*L+$x)#JO4-c+)p-mh2CZ(%VYU!Pz4cjwj!C|9s=mj|D3&)F}pT#+A
=J54PZxyl6-+t3QygfiY(x>oJTvy%ZgAcz+>7?)Csp3RpG^%2}-;%pn)l#I#(ABaG##zE_PYf8hgazoe_|JUMZ<e=!tr6{El<{goa8nz{h_$Fo^87C_5B2~y)!j2ozm+dIkq~m835=>3=IE<xPxTa&
Ia=wdt3x;D1`k2oP(DC5=~Yosg2rK>BT|k;LvoYZkw)Ja&!x4&k#4Ii^1Lh0w6|)AKJz^_R7Hdy$$4#K=Wz5TL6z9!`zK+$lRl-)A1M7WT1b2l?b?57uGvZ43;2q`Rps<|tnS6el7anaFP{&D4jDA@
j{2(xqO1X`euNk{@XFHG!21T;p29bqJ2~03a6<lm(O3QZ$;pA8biBkn$3Wfh&469En6GTS6FBF%duOV2e;S`k8J!J?Iwi6Be4d+Kn=SbMVEqz2b<|GVzP7uCKD5BCK?cgYD1hp-lg!#|IB)y6NF|VI
ZfjKyUTnj~)zWq}P~&F1tT5+1Tg?E+^%$!|JH}&VY!Sy~V^gJOg~Nv1TFJ8Y(X4mPCYhEW63=nQ2P=|OD`@l)#^KXMqpn4otO{#&OdUev)CzC>faQXgut$nXcsZa|8kZpRv;C~58PpA?-1O#wuAg+(
otd6xI_DyOxbf}zs})QeUL=2Kk|rOTVq{H2f|zbq%8W0%AYe1cuxLgo20iKst7n}Oj0byBi4`{Y<wK^o^0pMi)I=w8B008@jpq!5-FD$cAZ&(DUTLVm`Y!mED>Wk9!EC5)GTr|t!%*`3R=tqD1n23^
l!x);|7^Qsw$4SAm#93H6d}i{s`6Fs|BgFhlAkam9u##zYNtOL59GyE9xI#8!+1tX-ka<wRja+(t4MBK@%0jVV$r>Nz(0SljUzFE;O|O?@*vzYKk5tVC($)9q<HJh@s>>(kkPYfh&`vfZ9@N@X&@Jm
$c@$5nf#qq4V~cl&8`XqavH=?ilrEF&w-Tlx2TlzLY<@m@MO>}wl$6!b@5ZBp4{zcTft$Le{|IIf~w%F@1KNy=V2seR&1BATa$*k(3Kt(`%DC;$-4f|h!6$KX&>L5`&#Y_^}Dr5v&zy^%u~L4LZ<vX
_pnU{30x`6^w}izK7im#$X7TF7OM!L!gF|XJiGxA-{WDXNx!`Ct)m_axztzsk6`s^g8oEw0SBtf3f8yGo1z)vMgqhDd*K}U@tEt;f+yJ+`<oO7A#3MLE_ZFUV$H=6N+COT=p#O^DWnjGNpT~ODK_M{
L~;P5^zQ#JblKXla4}x&i_B-}Ik}O>>9YhwlWs}M+Hpgi>OR<<DUyXG^!-2{z)$@40&=7jr_7s(kAkyjyw|TPc#VGxCgxl*6uI;wlQ;KaED9v#9)FDH5zM<A4(PolJkV{kr4qmV(@|vi?lkw99PJ0<
|9^=?{Mt#`<{`soWi3FXgl4DAP@YdV83#DlFVxY~=`yT&$@`fAjl1d4nuu=cSxqg!yiX7xDlJK)0A53~F?6JP-F1?e9d}ZR-sRgWtK%Qa2KCE*MCGbzoumGH=$Bn^w;GK58@G77KRC~yJEVmM%j}d!
_^?kPv|yq-PaUjbE|4A%1};$8T|CqNQp7yjFk*MvEL&_r!P=c?+g3+4xqLX*PX0T6Teg{P^3KwSfCc_FG7_{qVRrzbJn3ZI7MApvw(tF?IuRx5(U5gN;*IXBw!Y5KOUPA=s^B?E5MJVL(9Ce1)8<Nq
lEv}rDx{adpA!;=WV8q1HbF`|50ooEzwX(i#QeA3q(Wz-!~P(@5_dga#kD3Xu|bcMcL>J(PgE2QmdG{Jn!=nbFPQ$P>W5`X4N6Y@d&RnKM0?fSeq4czE7h_i*)t6u5(~6ts8r(qKpZnZnuk1bXn%T~
9kwq?w1<Pcy}}T#ppndx1`Xp@gVm7K!>*SBG;K;WLbe`eDW<-vqsr~7wl}@jxh-SB7Hr-sKjZ`+XYo8aRgJ%?4?=%VnyXjH{$<3@KmMIjPb5cE2;Ge5as#uX)pr#xS+vX~Cu}<Z|0{dg#}Jnb4H~J1
dgRU_A?(azW6Jp;kr|2fZb`ijO|lfMA&l=bS!zNyg}(Qz{8D2NPcb$9W;&YVE<TQ>e1J{?E>^99%vS~Y#aP$n9Vcld8`rX>wq)g&57^IpOS+TA;9Ubj^x9Rk{EWmNQ`lQmR}<wV@<Qtry$bs;T|ZC;
F3!>0JbOIM{>n0fU*3hEW(fxB2XM1wcD1H--j%&b!|0e}rQOVowP`*axn`LX8|T{H^|+ZeL&BgA%@(~vmq+LW4^`&Nsr&${@$0jmw6*90ZYzM{>0e0Yr`{1(0n5lZ6e7I5`SDLs2DJkIrB_hoCW?Lt
iPE#uRIGYo5s12#t9|X`L$NYo5|4C09olw0KXE&K0!SL{NzR0(BKKV6w#{oN>l#qHNjf>tw?V7wv=DqB7<FD{<>>G=p2QDS@qupUe=+qbt0Yl(XlI&gjqpne2+7A3E^~z*kSi*VUpY!>5<Kow$JQJ3
{tpzJS>kK>DZAISsI81{i=!M4;W_)9w;HfkWdZr|*O`sqO(mG$hS(BqRx+=5R$vde;LR=eaD}S9d%a*ar#OoCBfSAS`eZF?8mGZOmVQh;yk2)sg)_fW!T-I1Yi=Qm;uSlxv}^0b(bDZx`l;4D!UHWS
TTOq?QUfT+&y(QR;^^|*`*<6A{*L5Y+dsw^faG0VhJ3=E#0_APL#BQn*rpT@2jcx6mq$u(GvlLucN(XyU=`f}2p~CXoP#tU-<X}j8m697*<_Tttz+wEV1*0KTu&wv>d&%BW?uQ)g)1l@rX-86=kDVc
Ml*bKPL!&s)EX@s$8VVsbcu9Ih<|P<0f$1Z^p$@H?x1p=Q4kizGypI#3PWcZIA>;YJr%CajvVhX)+p(Di62R{rz^vWcN%+egZMMD^Z1g7={uiVz$Z2N8BH1j0d)Sv@f2vyOE6FSJY@Lchfuc}0Ulg3
F-U#(tMzatoPKuQ@7>4#pW89qDnGTkdniNY<z+`JSkT&%uoPBk3g7Sd`sbUEy*vU%^fPYD@yEgm43HSdYKCaQmA&h5$SeZBK@UE|tnN-si)yM-gTD}NrdZ1cKqi;hWH*=T=VF&S3JO@02G+F6T0gEB
>=hK8Rwe84q_G}*e@#YC?|hR2?M*h_KT%aw7<SG0N)5}Z2eiAI+xFt*hkz6Z&;ykUF&PbgW`@AcVMc)o1;99aRRA}uSMI{21${K+h+mp&s!O_#V{@iTW5T==Q!YMi^U|K-tGLU|L(va`)q9u)6QgEa
3bfDDKLifMg4J+=p|}uWjj`|RX9(@{5LN=vLk=7@E0zo5+}vtoiFE?xA6ujJDtKc78dw87k==h?2$*l*GffD2G`dR#pM-a0)pAeoTlq0JP`0?JeUI7O6|L9H6T*kz)DVB1ch`$H6!29$^H3Nb@w5N0
yTaa;i)LXsR_Qpe^KNK~Zdd5*58hPqR8+yW8M5fS$NNad!%VqM8yL*C!k@iXbd%IyVVjtNntYy%7P-!0H7iwIo4lX=44y(7J3O2}J+@ravb#nB>QU=QQrMc}p$UsLeDA*P-dQ^OLLY;8A0CmLID%A4
f7}nEW$m4;Vub#WGf@qde^1{`PCDw9NtdpF{&ShXbcgl}-)GHvH#B%d9!nFZc~Cwgh8Ei45qBO>W7!Cc`F3Dg02S%ZVzLN<eOy4pk74m&%`epgCU?1Px7Ii{{l*r_=y-}eKt)<LPYgeED1EhiEeU<r
cNyN;<Wl<=Hm_YVUmKMEyyBDo8Ll5+mf+qVehH*Z`4{&EIf!Id&_XR=Q9L01j_uPRVwIFs%UNwaT;|n%JbNo3HAwCsXMQG6S!~fBRi{+n2F+|2&F%QRjEb5~4I(2O9hKKvfq6jx6jfDBL~Mt;O=w}|
WO@s#zJ4w8evh_E8E^~5Js+*_J~fL1@jQu5ejD&PGU-g~duO+^_mXTJ2TKs(8}J%%2A*CvA>^mlaS3}_73nUbbEWQqmnnCR=@f#1_7nyMJDe6V!j?a@e}Gv6*Z8t8>4?qRg&w`k56p`Pl&ixV|IGw_
rZc4j%Z2O*8s=)uf{jiw3p<WTL`uP2KoDaa%|IxdcvLS9Q7Z4P=JU`_0z_K~*3gZ~QmkFr=%(7&M5VdX#~>r#S{({wqUh=w<X*E5k{q<bgWn+}610TlEiF&9Cf!T1#vb#p3deMuzWcx-T%it1;vV1I
t%;4aoiP*x=RV?7Z=1vY*r8IZO`9}_9249p#cR{S2tS&wp3$xOCa!33vTUIV0Db*g<#N4EThSnv?|Lk$o@R|m9Ci$JPa#rx#iuxdyKk{Iv8q3{(%=BGo92XQiwOi)<$Ieqx#q)f@27KA$h!kznC>w8
z3*#4-bUPnxOf;VIE%<j1SCb21A$fjwEZ9Sc#Y&FBn~>CtYxZt*W7IHTIj8VO6MSU>Ck_J%lN{{63vRYtC0&CPF-N48TS&)*13ykD!*JbdsuvO$z2yLf27N1_BS{jWNfBbrM|fwRqb(0dhg;Py)135
<2!m<nf*}+d-{ZJ2ghJ+vVvDjDAj`1VsmZ#GW8>7G?wF{P~C>ao{=C$BHwV|TfHSNz6-nJr`du0JAD5dEsg~qFidyce-DhpWgu^-7$Na&F%3)l<SQBZZ^G&jcE)(A`Bw5pRAGPCvWFO>@KJR+ynrEm
8O75bAZ3xmYu~p0i$FeDX#K;#kde=Y=70Q<0*<KA#+18nK5+o0&)<un61-yJhffOXkWRCiLNK0Yi7M(d0#ZDfU^bX7B&o73BG~nAl~iA*m*f6<=_?bl$lpw&{j^&1$_c_m(bv=b-BHwh3-zR=;CjA;
kJotMLnu-#EA&*}TmlCQrJsn352Dsrfmrh2FP<zWSUyU>xzuJ>5W;q2P#9(DI-2R|6}aZyt3K!vdxHy1G_6>al%R)&QDVazFcS%d1fRmlk2P`T0dD)LTV#l2Ns9oMEF+uEz%{3jLKqU?%W^SWs=&Ny
H&@ihH1z7FHze=y{ahya5wfA`oOPc+$=O)O#%mJj9ag(Z4i6Lx_z-}<&Xo!g{%C*%Bc-Lb<vj3}j=0!KBx{OKI0v?|XToE@?68FXJ#J`QI^#E~ETFU7p4YQKZ3bkJMAQ7v4&%1w5FdaiAv0y1gW0>$
w=!jSNlvWdja^Rik}Xhe3Fjf`zCXHxp{FmA5^KQfGNnT$>_g$egSTT)&r?l!`AIFMg6Od?Rrf{Iw~v2i`ii;Z?_iSzx2yftb}z_sTt1kDK|@KsW1aA8GeHa_&yyltJ#h#x!tfx++(zvkPPq=!oT|SZ
Zb;BPO8;N-{wLfvK?eBSY?qAcY6S(bHA(r!(Ol9IO_*}IfRKOo?M^<5dj(0t@CAj@l00t$i#nA>7r};c->GG{RPuRR+D%0l@S}*!%?RHfrDnr7^3^-e6IyeA2Js|@e;)KH=(yN5{aw#?Zo=sA9fU$;
j2a@D$@L_EGfn3p&YT?w;9CAKI=fNuPn&c;i<%??aFKx_bc1YHg@(!i(U%UjBBR&77yW@Dl6kFs+j-z8)nDLTpl%%YL2M%rqWbq)!o)3YKo_Oo9COhy&sY3M<8kULnv=P5pg9m(R*M6~Hz|XNJ=k2|
>oGnHXuXQ(__lp$fd=bP@nPg7Cio`Q&Ci5x>i06&I&G~l_4)Y!6uZF_N}r6viQ!5WH2q80s3Wf?fYDXHsJ)~tzT17lkiG&@;#8YACx?XBndLZ()xAw{p|BHLv*RQI2_iCoo8$?Lvpk9@2hG4X$C>uD
j{mqOZ3VtDGkH>jeTQt<KCQcppg5k^O*FH(WFoXkrMcYDv9bf8^$~-&2Yd7UU2+eF6TBWGPI>aDZDhYu{>G@QP7@2t%Tc^Ujm1-PIhs5FD^mXu4y=Y;S2kA28Ett?$KT%xE@tmT;dB?BUVR)T+oiD|
>OcC>6B`rc<7Z70-={|MPuE*gOSbvPw2HDSIPXG_9XQfK(vl9&SXn|NL6(;0gnMdq%P{QMIW1sOpHVQjc_sn>j@bDWXtqgJI5USt44n^2Dx7!hHHI-QEEF)BAnky(Z~E2B8p9hO(et2(ogEl6!fDXD
z?x)Z#BG=(HGDLQ;ie7B#LkYqzoPeGPYTwEGB^sjR4;<%t|7EYLO?A;%}uFVr8Ta(IT&icMv1M41C+&vf@$3Io~Qh<h7V@EA>#r%9W}IXc>^MLW^d(ymuxU$yX3K0%*qk!0Uqf)UiD%(+b?@B3{fxw
_ouW`6%;{<=y8GsdXRwa7ITJmsp}7ToTIZ)^a*&p5fWNTuxH`B2i+!jQB3>FWK0k=_Rt_qABBzvbQ339b{90h%u%SGqmXtGJLe3TgH`<xdR(SOvNW=0kz{p8wO7w<toHwPhcsu);j}<fmC*S=_=RLZ
%#A;?YmWU+2v^gta$k5vwg;AH#wc$$@tP96K|mQKdU(7(OtJ_q8=X6Nj*A4+QbGm0<3q%Jh?TaKQ!M&zL7zRxaiF%HkJ&LB`_!<vz}Zl(8YCs?pe*TrMRgeGIOu2=O{y-8i2bJ9_;@z71NzHob?SCo
i!ixl9HiQ`=iLvAGttOb0*RT^7PV+CZ#dG3JA;0}?o<ya<=(|#5||cz#LS6ku@rPOi-muC_%1?xi@1VN8KEEk>M%*j-b4WK3W*FE$Aa08ksSr-8sW4s>OJ>vmt{8ZS&;?Xy`#yKhw9q75$;f!qdK7t
EByY0Z*OCoLx~i#dxC%OSFeU(IJZg~^)){lhL1KdHO1p_9UXKgz;0h31?y`$DXW0}2~jq`2`zk+p}X{6u6)Iv*YYtULyer!m5F+k=H{tp007h@X#DMRhFM*VBAV{*?z?gzcj}M3$cnr9nRRUmPwd<#
PD?mSI8P*@r4@jtf~-=|nr24CKv+~1n*ce_O-ce5aY`3X5A(B?EgHYPmewU5*rk*)v?7kFpb_F&+kGKk$`y<h1-5Vn>FSUQDF#fTQlPbC`NP#5-yC@Z<%=_lGoD=FlEiQ|xygD3ujYrVQ%B0X(Tjc6
tE}FUto98y+lm9QX^moWRK&qjasSznU;e3RmQ60(We`9VrtvMJUoIESm`TkrDKfnvJ5q}?uu>KF_y12qA2?fYTbeuxi|Wv?Uh71_TjI-|Vgq`$K8aX9tREqu{f-aX%7(UaBM!G@>@!70dvCLIvSsy{
IilQhOF7NdHQZlLa;s*Otl{|E@*_AzR)H+0q!59i<ztY-IWFu!Pk%S4;O^?0<LHEITS{+Q8ukt%Ik21*J`IK&=Uk625ZOpGXw|LFoXa%B`81xCv##Nywwd*@_aLX8BhKv^rGg;OSF$TWWNVdT1f|4D
f3T4WkjXi#+H7axMU9Z?guIM(u<1S_yNjgS)=|}gv|wjl&e^*`z6ARgc>AkUSf030pPF_h$L%&z*4b2J7#yjnI$Lc(Tme;n4&5`a0{ABULj_V$Cwu7wAGXrp!-C`_gBZdJqqn-k4GB-fXQZ9jH+*de
FD;b?<JNO<mm}{~8m;0yD_u_ZHx_EiF7q+tZ}cCI9t_TTznlmUSNUyt!tE6<WN!(?V!Fpo-9^Zj7l*1ib*9=#Ce!rdh_gbDF<GFkrL%U;4P?A=tkpr3PnJ%N6n{|`C2SgK3iZxI;S){5*oa4Oay4+$
IrMBYp&i>lhQ4Nb73W?#MJ7N)T}(9jD3*Zw&i9ax4J~mgMe;Ah`PwvB?<CLBXFu_*s{SH{GUQ{RIk`nV^zA+ppQy^W^<?cnl5lrvHiS=R`HJz%7B4Ht&IXPYV6SHQzi`BCuo<4qYlyAXSvg}wj$`Yk
NS9cnZ<Qd01WQf%FS|Ly*G&o%W{WsgNXn|uWbnu2?FW=@ScbyeO90%$&dO@up0T6cw;E@_ivf*q<39SNQRlEuOVm5bSBx&k;8*~c4B`0*%Ny2btTr}Do}(*lamq@_1W55PKwn)nJq@TuiYToMp!=@A
K>hV!y`gi#hI@4I*B~S{7+gt$?0=2>hF4m+v{H{B$}<1fgJ;qzaIh|tue?L@HB_GPJo1FErvVwvBOM*X9MK9m&bIIqny6`FQ@s66!a2__&;b|WpVh<k39%eTftK(3{jfD`B}AVBfXK{Pg1KJLBC6O<
Q9(8Gx#oG5=2*^Re<OS8{)1EWAodFVkSFb7P;@Qi;2oiNHRS4r8uVW>I6!q9P@-^$nq0Yi8C<O0P}^&FD70?`URm^|_c*nYfyV$s%|$7L0-WWjh>oG4_BV-JR^Q6;R@51`bGmMT2pu)X>s!3R#D6<2
3UC@fU*gDCo>x=Co1JacYF->*p1PXqZcO$OAZG4|7ZaHFw$EGYrg9)<TUHR&Vos0HJHMBVVidD`N7?A#>&%AlW`|9i0d`e}(j#ZS;5pzA`^RK8yayGc%j8Me*oI{Z#KDUE;+bSjdo2Nf8B-QaB8J})
D49qM;nMshdZG?LI2+m)f6I^QdR~<*HqKs#VfeyAbHPX|kI49)n^nd`1GDDe@VPcBanW<7C4Uf~n>-M6<CIB(ZhuW%nMQ>sM(OR}MsgyJ-G+x*h@z_C@z!ZL>|f(_Z8yth*AxhbzlODzgI4qc%C+Vh
h{;RCLUC%>4*-j%0AJ@>rs*41pAb)-`8kLm&@5!zH0tVo|EC7}t=U0V8x2Zopw_r2*RIo2=LG+bn$`xgkfr4Zpvl?<-L=(Ri^MvhGUdgnGnS1}Xfc{cR_Duybqj@LkiwW6xZ7{YA9R$-mv{}nlx_3x
=)tf5*95n)1_0A2e!vzZO<mHXHNrcu`Z9h+9jAZg%~z0UE?q!)RH`vZ59nIdQnG>bq5kPpepajS!<mu>m&wjkm2v!>WLqtKYkQ>E*O$?*@{ZRT&@bV}cwR{qUkbB~^?(Z0FNRY?WVRg^PKAonU3v+2
Tq3*sYWnvB#PSQC8(p=ucvS-%48K><6^DDO=yUaj6NDji)3Su#h-SFTrrCNS<_R;3ld3&7O$2Mq6tkKdEu<`@=qOty4}5F)Ly1)_(EL26=L38kU*m{k&_qqOd&dXY>?jS5oQR@@qH}zl>vX_3>_ujb
uSQ}XszK)BiG(M#ZCKcMX#+<XkF0W5*F(PzRVL4x+(X5XRL8Xax9@5S$<y(%|4Ppmh4%ei>)BfC6a|Vihu5EJ?sc6@LffXW*=64cAryhhgV`M?^&Na8CXr-`+i$c`FyV!!4%ji{`#6z;$Rjk0ZTGR|
^Ny9Rbq<{$K!+G9;FB#ipr96vq2y-oy&QX2(u7Xq!vwGWx`g<W!EUKSJ_li^^3qlE48xUkL%O^Vr7;M62l9)Qhx4H_#e(m(_TqWH3U&Y{L|DcMojT|&1sIZ>(||s)8u9SYiTYlm00uby-@SQ;BP`6N
yf23W^&)FoDiOMLN4U}vjZj0UXu;ZczxOdtRA<(1sxK9cpTO9G_89SYH&M6I9hGY9hmT>X_bSxIVNo9mccuD|>SEGAzk!m=F(v!l0Ob&==CG}UHn|+h={0)YQ10M5WR;+Ns7&b0?UH4X15R9>nv>6K
5`)10fS)B>?Rx@6KFKqT{|_#?D-foW`QwoUi<CnfwpDGe<GPXIC)df@vklZ(8lrb0p-D+<vi0zV;eu`t=Qp~qS@c<58rGzL>p2N7ck)n@Yec3I9b*Eq<o{Kk73g(0BREzw-YSs=!N|AuyC7YlW8qZP
gu2L-h+wEbQ@2=oXyELlR$adeIaemjxuahpky^E@i!q$0O5?GgL3n|lC(qM9X?#X<Je{I654LM(PCv;Yf$C8w0>#N&185GwR~dS$ASl6VNM*FRmqJh+ONMLODt1&&#^LIl-GaMNiXOQre7ktAU#nNR
Kz!e1a2c&!<%!HS*}K!{?#$|&c^qAl^xIh-J1;)-*!M{O9k)EYI?oR;IEBkW5>uZ%-VOJWtV|XiHf(`nhhFq9zNKAGR(3?e5?*KjBPbO$!8@|4Yy7fPau{O(=d06k>-mCMK^#7O@ahwf#aZOU2P(MQ
V}C#C)*Q=di2~=VMDvAj7zP;kVoE~M9L-gNEW+-VHae{dG0X|==k20Q6B))Se1j+BY}TF<e$?HrT8am$6Ps{xDA;w#br--8Ja7n@gi@@;Am#re021`sqZ7k9|ICwG>v(<l*Qv@up6ko|zSXnQ%*ndL
Y$P_KXEedvS_fDa3&4VLshM|J<Z<aRM^sAXz6zPM+@HE|f>_b1MvSuD2W#&6;<1^oO|r)@xvwfbtl>(hTL#PS0Q7V27ki;@wKHO@a@WEt$m}W&1-+nmvJ%jgSx~b$#RMDaM%*zsxB|$8pPJYLj6EQ_
eG)kHl|lRM`Ra+|-A{TB6!U$(1ByMBxq26A#dARi7=lnu=s;=URs{k7W@uFk56T0edjSBy%=UaBu9(?G5pGqZvgh>9HC>_t!eby4!&5LkZj3+op9i#xD+PMWa$F<D33NhY2mS;Y(4Mb3;nFWc>^@(M
CcvULLKI{;gAQ`QjxqDM&-Y9O&f`^%or}iQ$lATGn?UGv+@k8RZ;4**LUewP4&#9WVuL$PWe)T#qX|WRqNuWekxhGUFU|K`lt$Hp$aO7>vaNB)BowoOJCL83$_{|+8%agVe1^tUD#)qXxQofeVxV}k
pu1kB?&nG!Tpn|Z-(|{@#=9s&c8LQ-5)vbpkSG9cuX_>X`7D`xoN|K^FAg>fU$#WYg|z{)CCKmktU<rm{ybx)s`6PbM1mz{+Kj|*XKphyq&uCl6QJYO9Keg0V9KQuXH>1ky9FF6J3gYCzb-WPJ<eL4
!v9L79dCkq9x%%ti+uYWAznY)`Z{d~?J75=mlz@qL^3HR#eu8_r~?^jK(uK6bkQ5~SdW~1B!%>gF>mHGp|9gOK9!8*hLFt)h*tG@|EM=2hu<|3zX*7W4H(^2?f1k$K-wX<QW4X*PC&}v;WKpNw-bFh
%4W{rF194o|LC9sS$a7X(=wyMs5GahW;XwOJoc|#R|PnLdK!ObWJ^WBz<%_vOISV-&bg%^+1(%ZslEvDKi7JroqD8O)>V=G%a<x-A-2Z*b~GM9^1y%g<|c#YQUaB&<x9#t_Sc<9c^NJ9KU2_grZd${
9Jh8dl$Yx;8P>|VIV}k#t_U--0K2@+Qo(#T^umiUBqFY3HPk`*L~B+3C#Y`*u?G7<c&xUK*St{fDq7mdF@BX7RK!Sno`qu{9U^`N?B3(ww-WKBd;9-coWh#j#H3=aoLyJ5b)9H-hsdnI^l{Am`P|Zq
$x?Yi?v(g(uXbW1r7QCW%t8#$-@rF^zN$8LE@9|=vZse-u?WM((!@o;--3^+50+}_>z$0a`<j!&BssxN_?tdu>uvnhppmX>Ic*YrYF2+BDd(Cd3a^dEL49)08Uq565KitK3=2j95GXkoMKC`HaE^)H
dJo(XaR(<I*QbKT%1XYWg9b=XAws(_jr0MEGl`g+tea2aDyhI`h7eX7hd3eQ7Jr6o<U)H}=DpV4E$DBPau;37BN<A#U<A@5DiURCuez3oEZK=glj50<0+0%h8r+nBJlUPgj5DA@*kYbe|4oo28u4wa
1TtWkr4%A11w-9(M2GF?pVLm{yb7fo%eLRY5gC^c=RjsoJndFJw6&Uw6MSb5!m>5H8oG^G(zW|mFIgzCV0}DPTnk-tN^+=C1ro#*e0y_R_D9-x;Tbw|G*Jtl>Bk|vLqHw=NO>KM;gs*!ASb+Dqw10n
qm!w3s#(tgVOWLOqHa-iLA2$Fe(%N37=#_X?WuA?)6cg`foP85#4*?WLNk3J_$1I-bJ%uKmK?n<4D{EU*~hM^Jm$P3otjsRsfyc?C_-g3Q75F*0}{(GaW9mvwV>2nTVBb(s?A7hg6?-&Jc4mpcmiSJ
S&Psay#u644xI^Sr*~Pl-MHGyhT*UaoEGo5y3luxc>v7#^Q9HiMinMJXf-H=a+}I-pTWG<>w80Ewb6`+l%Q=dF_a8P&4C6wNB2C^Vukl$hR(5;ZB3Qe^Hzoh4`n{iNvE#=Oeq55cnSCeu?9bl%2GdV
cvX66-Xn^xEq+kFj3?o$U^%^mTktrd5Y^A$-FkjDK4pVafF~Kc@tx|9F)S+vx09+H*pd3-tHRkxy#IyU@78|0BCQW>0l?8YeqqrUF#JI4f%<N<b(HA?rj4a3jXu?nVRJnBin75y(+`W&c`@AF%pE@$
n4%nDf32rpCY}5vti-$F*eHgwv%iHK76^kM=sMEMH~07qmg76j9saKo+JUK1MxRX-+?37n*MZD6T<JRA%hN4H<Hw1b+qu#DF4}f*RBQQ!q$f{CvaJ9jR0u+Kt$2y#tP91}Rm~*P8LlMxwsjps2vo@L
A#H-fWv1-cEceCUJpk88evo@d!P%q{<VN&1I<ssyXUzVG93X4*R`Q!JL*hEw>5=BB;>9RY#f4^p=#=;6VT(GWcoRdmD)#^~{L`?;!7z#t$(SwtR6bxq(NX)w%R6DR>FI_txjN4k+G!yqR6A$>^lc&{
DfU1jpC6#LATH`TyziYd4yYzS352$j+{G69PquN4l0HY+*?A}kqD46~Y-}PSO1@J;wg(~Ang@_@8L#gPLnG;SLei{#e=J=EJ%=e)g%=2N>A1vithMKQ{O{oTiq~3cocv?-_#Xl%Y&aj~yDk8x4d$(i
K+#^bG>d>x!wVu&b7Hqbc}aWhGZde%xOuys8m4z!<qkjsBKUL4a4%Kg(w%4JlXxCiviaX-^x4(?XjCUgN~JJ?3BVHw;M5#PNx^<8rf4=(L@lZtD1m200Qr?JW9&S<ot4~q74u^~%cA)V3(G?z*C3a$
fc!cpQRu^ISz5!FA5pc`pa*!xf-`@*(xxt|no)?&&_ow-PABwSG7+u^<&>z}`?TO!m;Q}j?&o-H%^m<6N5SMG$k6J@Trh&XNot0vp|o0>DgA$Bi9S-}bpU}^yFfAAQI5zjg+x@*E3aFSja>u&LEHcy
fcMaqMRiYC1ODt}sIYw{EC?1>=n1+LJnZB-`hYq}IKXg5KCt(bVp>ZAAkb8$D_VTT!%&ad6Eap<yxRnFT#su3I&Con-8-||6K_Z29yUQNwy#516H}r$Z*f7R^0#^W+oYctIob(zSsU_!IjgG5WSkgi
g%9nH;EImvI~wKFYr#%=JX8YuxEnc@6p1e9IBzu`a={3rAWUQvJ8L~id7UfNmLh}}Ogc+H$-ll%y7)N%g_j8(RR7)yy=P-IgNAgeNw=>0zHZFHR1~XCYi3wNp>wuP9K+wq4vzjo6qbFi&xQ12l_8xD
LJO}`F+l@#Le4lmtVD5Z`xlHP+xGt^<aT74F?D7lAjs4zFYVDcJH!G(FDC;T7S#s<kNuz`_aXEejan`k?;~yh8}1g?fs3z6#7r9)mQ^|j^<4Z1D-MzUR6==^)2nb0Q|+Aw3St%`p1=P!#P)cxFS9~L
8+xL8t(CWz!y^c?uuC0s3F_w#l&hlqGca!g6(uj&z=l_oqO~7IlT*@k7s7sGg3OGxmL=6<8pbO7E}J~g;6}>Z+CKUv7Aft*wf0^$SnpeE7V*?y?R=g^d<Mf;b>*<>-xewwJf!1Z3l6D?m^H<adO+~~
4}t|elI29psUA8aqvl8K8}G<OXuqi*vAq<Im4L5|-DdL7I5<z)x8A_nMRoXARFuWWc_7=Ugn)tJAMGnFPe+=q!>oZTdrT;nE%jN@<ydk6A@7!Fali~L*C)>)9%})%2j8wlz#=34df3qrcRl%10J7>W
HLs7w4SYXJ+3ev5>Lsm%nCcL>M@07=D>Sw0p9*6-lw(MafH(OX34FpK@WjcD7Jq>_@O(Hwn)n~~Y}|Funy>LV1GRC<Vdl{&QJE4h?cTJU!P8a^9l)MxZsXe0h!8GISZ)?q@VD_(O9%wp{NYgS%26!g
(<echk06CdBW0|NWh$Xp<d8d*KLyk>qv^utta@c+etUn9hO0ULq5bo#MS!1Kgd%}T@BCF=@4j?S-yz#c4o9JLlO>?M!viJ^2Olxr&lWN1kjbAb<coo0OQMC@vGCC*zCZI_ck3oChHv_I?|T={jbVN;
6V>6xvW+b5>FRxsgR<QZ3iFI`6*yzjA}c|D+K+!PTLL`b)>~Tm;l!1p3+DwBTA<XV5p^V}ccVp!ai9H5-^=*xJzd3AMioKG{{=tkn7kee`1+Xmc8Xm&_-5rLZcDwp%8<Z$pXRt{ffiY0qL%(u5<BZ!
7BzfDDT4b3O5I4SwuiYHhCx9Q>Z1%n?LoMnN90=ABQh01S~>YZFKz_ucF0y2&KL42#Xj+NfxC+WSfdFgB}|=)O{FG}W<_huSIid&%`W%(JG_xmmQ{8YUk*Cjx^OiMo*_@6z6nHJQG&2z)}9=~vEW2f
1gg!1>(r*um5xj7y8Ad5&5=@VQ&kE!l!YV`t?($>#Z*^*Do2FC?y~)fGH|PTVQJQ@K_uY6n^3h8uv)phKMT<f#@cdbbM)c(vGc$t{gL>SvHVnL0ZqKWgn;JpPNHA04xD8_BDRAJ=xrUoSS90G*1I-{
<`-J_Dv$||E1_<?l%>D*Y}Y4t(-*W>69IxlLC0XKy22aG2Fkl%$D}ZMTUdYU<EVew>+cI1KeOkEhc-Hz>GA=RKCF6BoVY)2i-{noxoHHmu|=lX8iup~XT3g9aI$6ft~}#ALAsc+53RYp_T@mq7u$PK
f|}ctO8mrPEhv17ytfJV;g9T0!t96Wbj3IlwEJ!^KfD8ug;72QWks-do@e^n@t-YcSjl!(c%;4C;W7x@QtVtzD&rn6-?%NyM9UL>=@QN$3uvn0Liqas12UuXNELRN_ma@{2-wtv?^#n~2tBQz%C6X&
e@t_OhaHolmEMMslam$M7ykcDdmPU($Y&CQ#v9XkMc)N2OrT^1_l2`#LTV%nG@xM1-N1i72A5M)2gN3OitmW(AaQ*)4w)l2@6oyj509>Id~^`ot9GLP=R?zAW|}&ll@Ar}Pj0RIdT`j>x4U;Fb%wbG
>T8fnWDduK?TukLOT^d^@AV{f16-G0J2!})LCgr5p!2nPYg_Kc8YZk*W&b%5xck?#P3#y|viuh6U;98`v$bDQqSP}<{mJw(k*f=R9y@Mkc48bjTJks-V>N@kd=1$LHMn_UV@i253Uey>`%G>e-|S4r
{d%mi5c^5T&!$wk{<OuN%GWVExNHq*YM|Uza4M`v(!qKP_`b7;5#}rqpVs`8t}6xO698p_NzU5OHV6P^t^@D25!ywX?aPXLd>aD_A^~`5%a}SGpL^&|eTwSJ<3;2Ipw=BDwH`d|zGId&8Zuc_g!L*L
Q4PM(PQtuAL=U^fyDA<l&t4_g%0N}u&1*YVQaJ<VUfte^)HYZtnzoP~3v;RK9nAhCAlF^P-U>BSyja{Oo;W4)p4PhWN`jUggJBPSTO0I7+=6SYH(yS^_04rygu;tb8yA3?tYhyZFmPH9qku)Fl?mvY
m=^y;d)tC+ObGEKLC3)*eoTbVRY_^|K5LQ=?t*as5+#4k_W$N5GEw6Qk9a)5^pMb|Qh`5`tWo&<kwLcL*+t0j3{h5KXH?ra1^|3l7frQs7G6QQL?4q`wPFX1fa@q<{7Ne1J8Q)x)69QPX&#oMRqO&9
+<K$FCmKEH_u$N0g`|$YJyB6kM|K*RIEAVxOO~BJ0iy@XmxQ3j0t?nJ5D{W+MyQ40mo|`&I+TGf??8o!F^(J@%78?=gY&Jf)>9^nYm9!3+|QZEwz=hu`J{m5hM&nRX@<7wNvmD4pjfW5-=Ok2U^t-n
nDzcMgsQpxbKsj4U(G!0Ebg@VMRW6d03NbOe~HA?RC<7zxrN8}#fSh8=e=4A-F4Y;oQnW!mlz#W7}PKK<EMZ|{vMFGHuY+3rwI)$EL|=1Tn0%L2>AkTbniVECxlV}^SHn~-V)xjntDP8ZHxjvXD$id
0IA-3w6y&l@XiE_ejcDzB<c#=h!iN>K}>pOfrCdO%ntxh=^Ki#SU0dP0FTjUsSm?!*aIZM<CiDaMyZ(I)G(x<G%(Bmc54u(KFvL&NHJRc%9xk$T`k4q-#|wG(-xWUMQk<j;kDj_r|{2~!;k+OGi--f
Q3qTB5#n-}tie`E7xMCvlD&a(%MgPjEB$Cw)Pu|Sy-0}LkZ%LIbyFsJ{I*A#k2me==8D@*{T|MNykofR?8v;?WF%G`#{Nkd3L)ew9wRH@6A?gi&F)~HeN>F6H~13Uuw~$7f1uXo@0*_l<<kW4%XUm{
E;*q4sqJYzSC2YHwK<werLSc8v5NL|XBQ{eOW5z9KR4^L5ED-pXXC0nk&29Cd>oo=yudkhMZLc?DDjtKENSeA_hZ7HH~HpoR*?6F#U*pU#u_#5Vr#TnWXm}?p!^5i4udR;U{NYu<V9qE-x}X#O#36)
;SSOjV!lGEQwYXe@>;c_eVGsNrgTC;M^3g$bJvJNMvBgcYu1*LOwf=N&dc-#uf`?*I!6_(fhL5HlJsG#7}JjYf8Tz!1WekAO9wK*I;C;znXvvnvSRAGE=v4AAlUcSJ((~@m3q>{04xxgV_r~$Fz21v
%6zBO2ZP*UnH*Nc$C%UMMuc<P54<At1x6|GpM`x$LLmp|!9pfeP7<WdxF4PgVT#5>f1tmC0j3NccMUh*RD<IFaI@y$#|6iew_T|<^lA36EFE2l!iOph28T(Sjp6FzONLitPH#*Tb@+t-T4^>k-=9g`
oFO%XtGim+<FjBlk%vhxC_m7w*LBJJG5%>vg3r#+?hGs)L(2uR@`g1`XBnFP=4-rQmS6_+G>rRlDcLs=K3P@!PDZb>ueE)dIFfBWu|(HuP(8_%)$j!8+=SvBdOxMhk1vIu8IwXrPtN6o%nOhYO@TLs
np4y!d<MpG#!ccGItoy#En+|CBucJ}r;4-_SGox%I@xfHF4Pk$@Z>UbBQ!^ptB^a@A9l8Ej}P2<{qQ<*hm3&T*c6PmLgRmK%@pDhZ#vwB;vsdVSVaEKTa}K?BDD7~()+_+nDIl=GjvU_*TC=+#u|O)
WX%mDfzH-ERk^5a`$8;7b$#fv^hDhz2H0XD6N&8YE*a%}#GPcmU$IsQK%=Wj0FrrnkMJL{qm=uWLXVo(ZxcqSb#YqnRo|ZM-Zpbyj}eH_L&g|)v+GR(9+#b7SpZ3ejdW(r{yS_ILt_T*v|M{vYvN|Y
=^Q{LyS3s^%my%w4{jqGJIS{IL=|$8{n_@AtVh@`Ow07=(<BkpiXMv}EHOSR(}!>6&PzF^RoA@n$i>h}jB(gQ%_4|a?jx5zo_hqnVAC9Gqo~iv!zCm7`?ZS?yjj^{_<UN#BH!cSMEn|qGok8TyAI^S
S4Ckv7}e(ED_Xw^Bt(^meK3yYecop*&ok7XJ1Z(~Tp2v#xNK6*j9dSk>i0fNhfYolSCW`n3yONHS;cuXlb*R&MOwI3p3xtx9S|sm#`yR_qU{C`pcohvC+nSoj3k{V>v~RkqPYEr6IJaZuQ0!cDsF%%
g~bVl2J*|DK2n;F@3unMvUL44*5&(nFs0N`%Q1|2oIlBr^z?@9PG-?LTIiCB4c&ekBepG8n0h<&`hz<R>4A|lP>{d;I+6eI$+IabEX0WeooD{TF7+F8BqGnAoPlp|lTLj$Z;hfB8zUb>s%|3tjI9VT
saVJS4v8VcoLg})Y8|ab<qCb)Kg1JR`)U`nyWzm!GIZ5GxMOVYTxSC;LR0(Ar^)Wo(t^LYd2Ue3dfghx8(9{1wuUk2Ph8f+Sz=5@jg93OE#2Ji3IR3aB_`Hx^q!WFmK?-^O5XL}nq^ND?L)t|j7P86
cYcqv!4V?hzyt4ymP5GxlCAKa`5OcPuryAUK&B)uQX=MTCvkeqN@4$<aO~8o(SlGXnS}l7V~WezWoY>ly+L`k*A5G2eff8+^!qu}3Qv}SpX!*WOJPr8Z*!T!o5uneqUhx{v~YT(b+o1J?<Len0EyM;
A+}*r1$a+*zEl$o3w@rouBmofQ)xxtu!DAyWC@Rs(ExB`gidu*l)8Dw!IlB<+6h}ZPpHQBcMUGx&HFPWlnmhDR-p&<SLju(S9jVl2>UUAaS_27=EGn^XhAy(3#8E|wBevam~lxl5eD-_@Jr5Y$dRVF
z3V&fr-IR^@Bzp(dnP~|fdU8c{Re=)BH;L*9;`ad?QOHnd83w6(3nsTuC7t%W#%cG2hOm}_-7&yt$Vc_)agbZ6q0x>qV>RZyz~(@Ae5>W0oz~sML`HI?>yVyh2&9<%hCj;dhMbUh51bDXyb<6n@;PN
C&C?|O?!y@^CbyQ($8B|j|uj7MMLH?dJ~vwYO{#J=r#LvZr*c7YX>(D_R6?-M5u}l%<$H?iw|v_a*D49BkXN<Nwlvw{d8)c0q^Tu`E3)+>L(HMls%0Lb-lZ}2?;leY9x3KAL}3Ns5nZ}<pJ9Z<{I$p
ISo1p;Nfp9lKoOh>jFHo{p!;Z>gc!(_F*Yjv!(+M3hX4=-IO;E5UYGbnfWB$SGrxZO)n>|?|7bxi9c<s6>96EF$9j{)eVW(^8f~Uc9ZkpEj@}CG<oJ7r!Ksh58g%0kg@3{NF~aLSa2U<cAZ&ZDL2my
wlTp{?$aTVcA=68By2cn@IWhxi3hYXnsLzB9Vyzr8bw6efr$~NqKh$PTKVL0&F>dkuewAm%CoGyeM{V)z-Ox%21Tr6uS1apc_c8ya$ub4dO_r$SR+oX;0A<x97-hOLL^TQFEu>YKa{hFrFDI&!<qzk
zWGyZ!71kksr4uz(F9DAD#^=D?u*&8E_~77KTr5@g8l&;>9D3n#mF;{Cy6UfKAKrG(7ti7o|&T{e>lKQWZk4alC}rzcYK$)zQ3y6Y3E@Wnc0QAvQvnHuR~F}5Zw(PP;`FaSs`!|Z8mP?(&=Z!P)$>C
1o4dV*iWBxhHjQZ2M`;Tp+XmyyWuq?-<X34(W~eYu}?vJFIJk0R(}$txV(etAN0BZn)#G}eI3S)Co0Ii%l1+tU5q6%5{c}`D|0E_eWExN$zrpmQ(H2kOPf&Zkq|tpi}E#JZuh~Vo2oA5`A<0Vz=s#v
wHnnHmg382?0;H{*T<;v&43C1p#Fn$S&<dkLA>8b9JBRB7dz;#a;{v*W&`5R{a|F|X^w7QO_g?F#cXBvNQP)wp0!zs^AF3x&(Z?sf)KMDFt3cj41RwM0+|m(jc6EFNYA|`i4M5b7i^u-;eo!=%!7{6
?Ef!C1JfDj+3J0+(0((zzPDw8T@w@qK2dO&4XHv?lw;ropM&VtTS}eiMCb&*M0yAfv(_bJUR^dW^R;E?HoPSlwgVnMK+4XU(p3(f-rgubv)rd1$AC|LAXK6^g<HfNOG3v8mvA+-j&4@S7J_?V;y!!e
wNoxH1<neq0-^0-+FXAYTB7`X{`i@WBlMyfrMF@^$&rpQ)hQpoO+o1Jkep8b;$Yf6a?hcoi!<G=0Zc^CwpISQdd{*;hzSUc^Q<E!9#+FWnNo^oR7AE(5%6S>v$a590z#a1G$!`YDa{SRWOF?dRVZ+{
!$CakFogO^=u%ToS{HoGS47*Y0%tjK#3<`uN+$|H>hkL!ZLK9d^scy>JL(PEGzK~e9v*=T`=;qTSKqfjKPw4st!3sbo-L<07Tvxyyf6FUn^+k?O-T}$k|;KS@l=%~Cq)7i^&pNrqxG%<jC1g-gA0}}
SDLxdvNGr%d3U_I1$WNWn)dKj42zaKMmGxqZikrf)U#-KA~ChK$jpnV(qo^oiZ)=gh{H4uY<0+O4=pp0q8NOhT>lDs94+8J6sHB;^&oW<W2{`Jjtqi*S_4l21arwetS9w_X=tpm-C-;wD1x>_`#1`C
0B!-owtf&v-CPkp>n2ZclY;m{DLU|Sr@v2P=uEZeH|}oI%EEW5wpSRo-xvRPWo)6vYzg+5DCJJL_)yww?)~r1VK~+sptkd2EjC<^>ccNYr4=>`q7HZ@y5T*CCZ-xXa|b}H4dt_gf*+1XL8isGM%5Qd
KMEoZFvnzL0>{?RI^|j%4q|@}gXnE}<WZ_szHvjQ_^|We$$AYclTCHv)etc)OK)LSYSJA_CaY>1M*FO&_}y;-agsgAqz(JrebEaT<ho^XYxrmQ;qZM)TMb;`QwP*$>xj$sK8Wn?^OdgJsVO1hHuIK3
w$4sxTWB3TIa9j5<JVj;V3*67H4>=Q!tS_?0Cn$h!1NLGqwUef5}?*m3CxmM?FLhm3uQ3G7a+lNwrzeqahr4p5EuUE(a1A{weci1uv9x?k0ILcra&%yx?pO9`pg2OtS&f%WF06bNIN#QW(c)#42KPI
HxhrthI`x%{C5nY&g&%*2Evw^>>8^PSzezi_jIN4$Ui46!kSEC=%{x4=vTZ~2HIYw%+8}5nKnaD;KErLF?z;2MhMmc%6HBYGC1$|J5vojh;A>G%_8BPxScq&WNZ!Yiv|0w^n!$ADeM7u%H~zi+Zc@x
!&FnbDJpl*vO!x^g}Hp~etW<nm{jTiwvaOFbZ^him3pXq!IeE8#G+kW%>I>EN}}<lBGrQ!`H4xFk)NWfh2z+@RfqqGUsGpua8mj-X5~OI>pAF}bY}QSU>i!n=ZrKkYo)?a0HGb-DOB>)IR4VWv3B!X
q5bJeL*P~<<bz%iGVUz^2Gt0;e?zZf@xW9g%t^vVG{D{y{=YW4;Ijf{IEwc{*C8Xz?)D%AJLYb^YEYALQ`+u+uLT@q04Dr;{e|h*Qz^kfkX+rABFxaKOvl&(jh`FqZtO2qyOUV2REF7%B5>ZY$U2e$
YV>DlLNyp#TEsGemGFz|yr;sMzi`e$7gbl_5oOf!HWI4J)KwI|*Hf_EWt)L&NH_K0kmr+4J?>3!9XOUnvroW-5#C`UNe0|M@A$Dk)Zl8-jV;wAL-$X0@~oDEL}DlNU+ItS5~MC37E?^f=L3Mbkj>=h
q|lCb4_S<WVmB8>8gW}8d!C$Yf2rn6mY^saSlqpzqoa-Rl`404r}n@YX{5}hSxwzb>8qzQ<a1}<lSL<Cn$%f(-EQ<RT<I<cJ5%hO36n8|8$oDb>xN$z^L>WF%ACSizvN{#ANr|hZ(Y46e4rw%UQDv^
$s5}D^?GDZkexhk^KXNK3^|-zoB2g-Kg1h;X3dK#lGw~1HLBdXv@aWO)lI)hrQeZ8qs{PFPPX}9=!MumJ&F3r&D7ca7UlTum)_M5+o$d$Tzk%9W_A2%Y6hp2I^A+b`h;{Cl-Xd%hRvmPf^}_}k`j$)
m?&v9di@B-?g193^fbt@<FB0275h9xRNq4v|FQPu3mCR&546C`3**Dpo;1~dvf!q&UzV#F30N)W%MJfd`?jSF=51TT49*HOk-(qF<*wK$){WmM5<4K7`oyA^4lQ(K1QCGmR-C%|^Yrv}{y>00xVuPJ
AoD~YMt4SopalpJ!mDOvDdiEtxd)4ZK{2EW52KR4EKX)!qFKq472Nw=%F@g&fWCv3taADNDA%`eBi(lZM<$st#u4c2z&*|$hVMd?w7K<#R&_H%2f>=ER7-Cuck~HJUI-E=RBSOmZ`Jm@bL0|%T=o^A
ds81kkM2W>83Gmp;aHERVsymVQ#qmGRW;aM$cudn9G9ZbQ(%v~`VrTwjC2sfraB!EUdxLnH)g+MK%RSA1^G-SQ|q+PU?`frkk>f*ch1=K&9o4TTn;E6Jp=&wKb`rI9zYmGcRMT8Fh!kGXr~e%4ww6Z
)K|;=b>A6^d!j<Y*B?%hDM(Nazx()(wuUjcK*U-<@qYHuboN{h3I&)0^Dsia+u_!vTT^DeWGD@&%Nf}2@RASdz6Yp}bIj2`W9Lic%T}F=Jtd)j^^@bepTz5Vv|^tZ%W5X$E8vh3IJMFn4>iP(IIa)y
Ot`@3ZrUG*+}8uBSR{UR*NA``U4Gm5O>s2iY<Ffm=7&m@^4dDjfuX`V&>$C&BrS~AFn-WQB<QicO61gu4b1T=V1O*5BCukvT=KI?4G#i-q(!GRB^ds>Y(8udr)ii}ZR!(?RT#H}dhV28-z~+rnP&n+
QdbOwF)!A|EJ3?@%+eFC6`%;-%6nZ-$uS@<=}Nw>aWZ449s~LZ`LHF=Ulcx%ORCxbF7dZcTaVX9YUCPOd!ad+e>aO5>EbV)Rd58zlxwoySN(XRmB#AZx`5J0egmfH&=^z7VTXVduS{<*v-o&<NRwv&
MaPy7$m}W=$$QL)g~I)_plRO}6o(W#Z|8#eBOFaX=>BCR3pynHqfmDbUS0Z{)*1Kx#d4RCic9A$^-LE8qF!?}_a!2dkgX;%NB8&_+T((5BO}@W$BOIElF{zN(3Z{Xw1+Q2WeUm%5NK=z<Nzc^N3{g2
T^f@+#Yg?gyTI}NG6e<d0FQ|`=U*TJ(w}qzH>VkoMB{<vb^Gt>Pp-5@6Xo%1*h{-(<;~NEbHrv^&k6eB&h!3qOokmx8+=70n4#4QDUY=xD~>2AN4?+a>@XI6$T$=c$XL?gQ<fKjJ=`T{{^v__&gEc0
TW2H{q+@%y5v4l-wA^_4-u0s5nLs;g2pb!ANUxLsnB(N3MA0cOg9_AkbdV#o$Sx^1Ppi8=A`(pj$X{RKf`g#l-sNwVh~hkGy7KU=9F;U$0cyh75=FxIYgOYT1r?Pc{C3iy%bv4h<W$;bf9|d)F)2{T
T-Tvpp3N$*ypSTw6LiQpFwN-%438JgS@A6nt?b@*>aX#<xNKre3)cx=bAheq@Va-p&p*YtxOE0!+Pa+X)NB}sd{ftuJrexn0zVsQR>Mf1O!C@)s~6;xDYbi{k-V)h>K=nF&y$C?T|0rK!n$1^=qJOT
dtGgxm*u|_!`0aFu=J~t2iMR&SJ6(hu2M?;2YnP~^dB9I7gtZ7hp>14WhLswf-jc4ule%WLWO(4*r075vRHT16>Q%08^@iLDcyb)eU0b#Ke?zmo%I}+`&k1YF4B3&w7h8YkA0n6Y~QOK?Bxw(jT6bD
^XJUmg#ZSf$<|}_($_T`n$O4Wn(@>_Vu(tP;{@inZ)Yu2E~}<ipu7EvSj|NL%103>QYFwaK6JREYuX72*{b{k8~<Ve1Rk%>pAkxvDa~1~-h8bZTT7aZWpco)>;ZVrZkdV0>p3M}W|Njl@5wa%StslQ
HeUlW9e?{G4Cf6-B9|m8C`aOM8l@(jria+8^%PoE#V<($>-EgePOxF|9|<?2Jk<;gK!Ze5A;;1CT8k4ns{=!e({1`XH>CpSdbo{OF`1Vm#K7|M8$lmGP%J=<I8p97m}(&N#icvAT2Y16byV(IEG(VX
-@Xchz&PcprF`i6ni)7q`WQQs23Jv?l&TF3!gK={*`m(H?ukq)Ufc$fM_l5fw#pEbxu*nBbQz3`Ih3BhxzkHBEEPUcIJe~`$wG+4gE|r}_d6zc&^8GcSm|`~mX7r!_@Gi=C@5CjbO<ru7eh)S7$OSY
TEU@F3B%Ryo71Tfu8$Dc*56V7^hqOIz<neUqjMdXnXq(vR=-X!8B^P(I8Kh(eC0-)aB%u~0rOcwzA+lqYfOS;|81f15zHa4Uf*cYk&fO3_Bjob;i5<=!@jES@TMq7n{rNwP171NX_*R&KojQ5S;k~M
sguBfjZ+pWR?U--+bwwxDFtPT0=HMnm*f!*k9y4dE08?i%Qu=^G=64HvOJ-!h&Z5mZ-`-$KPq`@r(xifMogk8fplHGMN6IP61AH9VOdNWoW=7|b-ph+d|_ehw$an)K1J%iB0NSv?P7m3v5r-m7XiMo
gna>lN2^#f_g~qiRD9G+RE`2)qX+d+b+7PxB0UVUI;S**&z#@4ElhiS#T4tX3|&3S24MP0cG!H287*W*bUVD3=~ar{UJ%J=0b7yHjl%2&B-7OQh?JEtu8I?j29nFJO6)!%41B+v9g5i0=)THgD#8-m
r5-_=^pHcC`|hN9@q3@mEeeq=^N5JU8r94ro;{ikPq(<*J`9M?@ZG?LD=OWF3FXPFQzYl=qIOP}>jEm&(@g%=Kgs98O*EWjLVcZlUycEk|GYQnX#CrTY8WIh)g<K|?PJEwaJs1bjS0Z>Bk=yy0A4l_
E?=yxiXq;Tut#5e>6arkb*7J#u|Y)q_e-HTeg$*tC^n1oNr4|6G)Jp~U6AS^M-X{d_t9R(qq><PyLER*`1o0Ulc+C_`MJ}&nSb4liSNx81mB+%_#Xwc+wAwvVUQ>*Wl53!(+?w_DmzoJm?umb*8X8O
xIPigm85D@wIa5EvV*U&MQ_g{c346JkBO%J70pdXryN|P$u4j-JVj52O2@@Ji0t;xAA5dq@5q&<QHlcgawNgF5&QJGyc5E|K7w7CObz1H%NPrE(5I6!Lc^5CWT<8ge-hMz#38Juu*Bm&@EmgOB8Z6t
Ni~gm31(NH&MFjsiJ+3;7lpY}&Prq59&^Up@kp>!22awaxuCIvFYmI+-JG5kUA`~Ii%&z9ImlFoBmHaMSZo3e5@Ydo9yB^49R|2=A*mTHawvodIEJ>Y;Sl;TFvA56B|64V8YJJa@~a=(Z4F7q_MrDG
T9U_Q96ozmQUlRCtdiO8`8aHFE8NYU{ft!jjkt;&$ip5O7_6;9QI^W6W=Wn6B%nLR=FLTQ8lAKPRP`?M4UUAMC6|6bC0+YdM{R4l1z^0!qKgRSZ@H2owNt7B7kI)og7^YA6laF&bvH!jUQZ`r-g)kX
{h(a%vM6l6D%E@%gj!p#8gN+HIpI5uiLHhPj*KnxVT8QE63^YpJ`b99*Rt!}C2xEbp8~nm`FtJ*_qj+A{TApccOiVks?>fD6hMG3EOC94SNaANo|9GLl*r|Zt3Dc7;J6F~t!eE@9W<u?8;FI7elmg-
t%Gr7hM1BFRGDs3x^%mBO2d31wj_-<5CJ%i?xuRpwWE38Mzivd`rzh+2=Zz}<4LE9HktpKMyivF!rqo-cmOLF{-Xjr0ZgXbwM>bKDw+4ayji!R3e5p6a|kW1-QG~=A!Zuv&BCpjv7$^_O~$}XPGXEk
W>KpLQcC{g9jGC6Z`vL*@f~F?!IEc9mG{4PoF%dpx^76(Bfheas;3X`BnVOmMj5M;s>nukyI6}~8e{yQL=op9n)$Hwpd%YSb$Yg~yf(^JR^Pd^#p7!%*&C4kxe8NLaJy~Rhh|?A1ZpAa>%Nkr;gNeT
KS!D1xL_u=e>(|9s>B_JgQg~(n6M^Sn?abB2lQUP#*1(3YY2|Wz|Gah8l_a{mj%4}HUnx2ksVS;udPwlS=lqA>(cN&gFnxju`J=R&X{}ikWcF+KC$EwlpWWTZrmgC(L2!{3GfQ&_M+syN-mi1v;s9~
M$2UEiF#ikmdr+KedkJ=$<K}rEfs<t+pT5&3Jykd`IKIOBB$h6W)6X!q9&P`GR@!VM6ujUO-A;Zr2%gi=}(k1BA`DzKqx`cN$5ajrlFsPGeiPbr`!t8Wg`zy!1r0fP1mlzc^bk*SrOhtNd4G$7;QQ1
uHN$NwPWpK0KT2O)Te2m3;ddXnT@HyZT92UW0WAYq@B2jTC?E?YHLMw02B;*3vCnoHP>@=1`?Eejt;=V3MF{)eMP1^-=82_$w!hIUFRV673(dp9|EggpXd1hM*!}1D1jn$%*p_BIecTPL;vFcgwPZ0
Rs5sl;<ywk-2)MtjS{p--dh&ZvCKPS+cgobqaZb?IZl;VUH)cE0^ddIGX76Ra*j=rxXUvhm@-g`{{}B*Ma>b;gYYihbSQbC8lGs62u1C0)PPVm$aT&|UlFsGhKoF{DSmaBLXks_0)EvT5s!!T##1?;
d?`OeLRc4MM#Y}Nwy_2_Kyx@(8<&k$x-K)+sPcI#O*W}`&P{f^^)YIXpMdmYQA)@Wxw0~dzJ6hcR6a^xN$+L=q&}+J8*byZ)hhho;GYQVfTE0|Rz{N?=NI6Tv64sU`^`Gro2~#hcUuslM!Amx@f-ks
QAOF4yzqcj7y?XK&>UHllA(~)dyUL(hHN?O+a}d&kOoP3B>CZcY}AzE^!y-Bm2Tf`KUIusZGRl`bayWM7Vo!y@E;vxqM{vo(({U$t32jP6(<4`nzFt9QLDv@U?>Fqno?5+SX3$jj?ke)ON}Wg<nXBx
(v}#S1T$RuBQ)t&ckt=9BtCJ|$S4<5X6b5IOy}!kVv>quM*Nyd4hEL51l_em@^b$<6X)nx>$Ybxk!S+5ARNja{|4>@*p`R^5vb1m{fi3OOj!q1qrX1!CS(zU!^fkuQp9)a$bknGU!opc+W&U3HLA!#
`Xu?-LAe{UI9p=p-OsFF4cr3gy>4A5_5eOP?5!gV{aMSqhFcZEG1aiRQu~QsW^=ck9?&o?Z;R;DEq8<;5rWp&U5!=;L`l4#^K9}UQTq_R<eQYmqa~#J^$X5Gw<q6)fhFIm{cU5<g9+0s^y1<-dwhge
K=G&X!>@^((hWd4W6e#SM!b(Fqu~gi>JZr4iHi33SR5}&wSZ~=G4n#@e<Hd^WBc|2{xTKwzFzSNvGV)c%tPC)QW(5H9-xG4HFj1GH{?zGFU*Q4YBg}!$G5KO=k0tlm-Fa^vwaox`%J>`i3T{^RM3hW
E+b#M__|z!*KhHYlU1*cCL|Sis?a=E9T>{;xQ<G*YoQ4X0_5lMP@Xx@q!E?|_%pd+vo&}TXp`%+Uo*W++eo6G2%${E5uA8N<a2-66nG-O2iB56yZw*Va`d2W5{2Z)f7nwO8mNz>nHBs6{2%T;=W8<q
JkS0(SCg?Soo$6~Q77(DQA^<1q{Cs-O!b$$pO47VPP0P)4qQ(U$HMfRh6Ja$Es;+T`CMPV8nU*P!kh`WNs2{ho;0uc;G;*v8h!X5_<HUIQkCGpkvZ%0)Y$wywD<siTlBC2ucdvIm!$!Js`n3ys36W|
Yw|sS8Mg!%NE>AtT6xv|*F~V|sbkkQK=cYfwP)3Z(Y9}oSNk-ZRQwi0aN4a1UBA4%0S+bzezi$v{;IYE_PQ4q#f64Bng@(r#wOdRBJ6uE>}6J{jg_o&&-*85adru`a9cvjFTocv-GWzkw$1$;9!e7~
cj7(Dt#`md@}I3BbnJVQWX%p;CQrLl_GSQjCwYDNic!Wiqg~mXH-zCa2oL}U>Nas+`9k=IlG}G$_2x1W(Dd2p^3QcjFM?xo7l0W07IwJLgKkDxL8^ex3wK-qdvDF_4pTPNpu;_*O6bDP^F!JQULA{f
VJ9Y`K@^Q2EWzK|2~T{&DB7|j&efswja|0v{BIG~NI|yB-9x{9B7lSiRiYytqN_=v+GmBNx!vj^D%tux>{1F*Jgef++L@OF9LkiDyp2n0q}?Dt1j!Hy;f^DO!?-QNt{T`6msJTp%8d5n@;ydz_y^)F
8(<v9QxrtOFsQYZSkrH&_0@X9Z`^f3yp);dsr0|vWmXhZMvb{CURny0KV!s#-a#~`EaG=_dUF}gA1(Ct)8LjSz37?sjqv}$XV~aMR(6Pei^N_lS^0@u#(wccNu_go@T^SF`*nS{OH_Q+rUud_lcmC6
M0r-_oU%f&exTH;-r9U2s1!9X1N63)lK%wmSiDZbo_OE=1{g^X%fwJ4?+ha?%KE)9%nDRUZk4=aTCJE$R%5GC`+b;8g+y%{xhz|amD?{EMZz?t)|mO2*67{aw2F#l$kr0>3o0p#@t)hlOiU6wB*A8!
0tvc#grjhNiprw$sP~n~&2S{8je=CL-*<-i+!nzYcuCQLr~)2ECbW#BfqX}QhvZtxewP;SQ>b2;r8!#Rc0wlTJ61(ppc>rNh@BjNtzg5Uil^`s&YT|zGvOCI3xp1TC`EoSB$vsW*8w<-HrRP`2==WR
z1cwnR`EBb1WLT155qFaP0I)Y-(bv9<R5HdCxG#m8IiuenjonCWpZw|Ohv1%x{XG85nYu}lZ0OO$9w<ugR6Gzt2nYC77s#v)v~GPzPBuZ3O(eZ*x!Xc*lcH({4oLIO(l#)XFGLEl{3GfG}<hNS5siA
8f{p#pAWpJPBc5U)?du_ZRVO$8Wx)<LV}bU+WBYMX!o<!g>}ZusXf?DwX0PPW7>p<2To0wmWi6_Ov_I??}KByt>3c_&loTA3`Bl2S0Fp=99oM&#pM1*BM&yn_3L=pP8MvaZL~g`*uCfD>wJEzq6{lQ
YMOd^eg}6@W{PbDg;-jRQ1w}y9#|QF4A04f<)$5k=)r$t9++ZRLb}1%EC1AMSSO_#6Ixw0*h+lYaiD#M2nSufrGa80Xu0pAI*LIah67dD@|HASnP&@blHXh6DjW|iZb)U<d&ikaiXM2{qZo;yPebXs
6-0~f(YvmV)#vuiGpBLPRjVfYpHz*KV32w)_Kw8LdBUKTcK$ujJprLsERi6k5*Kh>IwEWINh#FzIi4IIb&c`<tfi=jt@o}JB~-uvt4Q%8KYFm{W;mr(urjh%bD-Y;kt5fk*-YkaTK<yKLPHv82Z0pp
T5g=dx&btWT#@n)YBiI`5Ct(qsUeix48}gPG@BsF?JucG{T{jZh{n9lylZAw9dpgzW``$oJMP=>pJ!7Nzb%@TdslKzZ-|W`4LpJYJwLp*{9QEcTF>P1b|aFwG2}H_YSv%0RSE__(!l2vAEN>n6hMMD
YpzSB4C4odcxN%@kPsckv1a?Ve1^LX#VG0)`UaX)O^+3j9DMog{a`ktE2OwpvgdI9t?EN-X~Sf8nvHmy?k`&H8t$FzRhhUtgUWoYRBYZ`NO;N(&v<yG>NdY(#a$6qH(QR=&hKjskzbY`e!oOYxXvjg
FuNHdgqhSZl{lJy`65+^<uhQs_nh0+FYcgaB*F>imFnoFX)YPJ#?#kTNfnjAFKB=xgq38F4Z!r<(ohg56DtXT$Vm1~0{J><XBo}_h@=!Lg53X}{yQ`NF9O?qRYI)aI!Dl%1{NHVTc6ke2}#CfXiwzE
3Ry#Te#Iy_4nzvR6ZZP?%&PVfBcl3=>`<d)9&M0P68Nra8l&zq0fvcC@H3-gW3*qm1a!}|6ZV>(*AhgYt%q-zTxuk1Uu9K7B+*DP#DE3??SR`F7Vc7d(GiGyL5!rR&Jd&TLCwZpuW7$(?~xeL0W(&g
P<@v>HaKgBw5c%5ZoU!MZ&Lh$c#RPcQ-@$e?BF=LfRby|SgRq{>?n>2k|W$O2HBPVqcYF=$kOmb(j})`7Wr)X5>05&L6Mxg{YSLq(&tsbGlt*nPYcu{OIOqEBuT~*Mu0p>)7F4xNP4J}1XyVdg{qK_
jIeZyZ^Se)?);HIwDEsAB?3@_UBdI4ax(joz;_l3JN)LYW)D0s)M8ErCNG0lJm4A`uJnFk{A6p<0I?A*TuaErfJNhykLTxfJ~&#8(0E9kB61`2tB>4<G?qO+I>mmXcN>7Fm;<2}8iV}e5P8;6n=Fcg
25W~%nSh0@h;QT~7%Zff115iBwHi{jLw7C1iQOve8?dK=7~iIKfF~1Sojn%E8LCH?+{)xjq|c^aks3iGiJ8C|&9TbuXZdrIB2}TF&<aEA)KVqJ<Htr1ZFSFX6b*@<3_s7EUA}p;GOD%`G#p*n+1mBF
5Sy^Y&oGHD483Id%}~l<_M~gc=2Y<aM*s_ci(^a*q>wLyesy3jEu2g-o0bv1Nq=SODC6wf&=bQY_4U>!t(Y@lJlaJu_7)o8lA^nl8^+7=oh#{&A`2kI4o<k0Yu3r@NQ*4hrJ?iNwCNkI&acaoZEtQ3
W_uDv8qPpo3BBT9eeex03i4>d?QVBd*EC;$=gj)Wk~4Bh!6SHoOZoJ)`Di;vy!g1=f_&?W0?#}pq2|eFivkMj<+aU$!Zpd!P0zfdwSNpSz@qp;&G#6q)Ci7#@u$Yfm&|E=RFu2~z;u(qd6mEehKj6z
XXTm5pnkD4PiNm9Q<uFB`9exHb_sQH<vsLeVSCWOA-Tg*=POu3G5ZARSHw8+p06f$cQYFANL7w-=q?NJOehmt*Y~-Cb-Tft82hqBeLb@ePu*qTl+n42P~Mg}kE0VH{=M#0Yl6@rO}TuK&VU%2h{+rb
x0+8hwIlnpjrb-S=+LClN97c$2@-K(lkgm}C<Hu8Rv4xb`fv`U$Wgt`FU?IhL7`|WPzK7bh?`frr@#W&JtIQ4+RGo)QM|6wT=af$6_sZX9L*Ay*6hfp67owI>%NnX_QHYSKiy4e8vb=%K=deZ=xIUZ
%uJDL4ZGDx^{Q}`wM`)aevC@n^k$aM=^Om$19<3Pw-EItUY3UW&sIU$WW#-tv~o|HHPNMCGbTnGa8NS@_k^$e^m4Gqjd)s4tp<|L1TOV@6%>7{*+fpXg6p+>9g%2j34nZ<)W>Tbk2C4JW;<&sXbcPd
e|T6<Cj2^NOXN{!U6=QcZ3@koGBpc9NW)<r|7yMW!3`lS5^<?ag@D&Hlj8Y@30!XuMV+Ur(qlmuKQ$n7adhc10O_R+*cJ-BX~`OO(>=IhH<Kt^^0P_o`BlsxP?I?%r*7O4A2b-*@Y)&D!lA(YdzFhm
775?(pxusqbW%+Vv3AIo2uN=I1M;FIQ5pK&5Coi5+p^5aWa?^qf6$@xS!MmH^<7n$QI3F;XdLFi+`q9%^1#bOO`8=9ni3fiXjD>Ra3Bh?oiq%%xA?Aa&1n{Rhbt$U5yxD=Zx}^*fOnYx`44+$cb`0&
O~eSax;A~0-OSkpg*|zOkz#nwb(^t3usqhrcPDwL?ZYr^@R%s_jOJ~TbuS`RT=6z}H!l%Z4r%71TyqGAkB77FE(qN-il$#i9752I6J8HRdYNz4QkkPY?Q3~UTf*8dS<;q~#2Ea)cdIAbAshY9sLx~m
VPlv}aLYi_ctgj09F#Lv2eaP%IAMwQclVtpbJ|YJ($7!_HuPb-3%OD6mT>b6X+Qp+Qi7UTg&ga`jlvNZfZ~nQfGY+GM=>NO<6f=?*5sPrJTF3sywvpqiuIZ7WX3O4sz%ZJmtt9X<OR-B!pVx=Z`$3s
bhC9sjyEQ4KcO_GwsN=pO;z*3&j;PZe3J-I0ZhT#Vic6ZmUnO}A#vB*$WsI_FYe4W4CqxPv?NjixPNF^{rqtt=^DNuDRH5cyYs(;r-{hOK{;+ZJoz__E7kN|$z5Lw&VKU+J+S&Z8147df_@s8fv6Sb
#>+xy(JPP`TH$sxFW^HR)KfbjS>ciimo6UWS_#IxrQ-)230MPAG2P>F$HhrvnH1Wa{+DWqq??2>py8$QVZE#>c#ctlUp8!$9v!tKwA3hj&{ls|#*kYHm=?J#z764xd+F6QQp<gNphcNAILGH;^3fHO
`0YH-7yRBBy90U&dRBk-Fia$*n<x!W{sk&2TuU9Y8=e}JrQ?L9TWI`%{<f{>oED1Q(nh0scjH`2UNIXC1QQ?C4U(93VD*LkbAyFt#vu*ZlX!;?-Es;#D0+Y4mfR4wcD<@a8IENhZ3A9K&S4Q&u3hhn
X=oIb1LZc|7ZJt6A<~ufk?b@AqnZN>v=T)_`*?H!T%Mc51@nd#c|Wy@Cu{QZcXSl1oOySaZFD1rvy)x@dO6KfTzI@y8e>!e>tJEf9;~FMNA;l6z#vkZLfWGJZaCO5OEWhtc!6M9D`~OdzjcjC<;YZc
_a1G_vvnCQ{^5W+M~El>9~uhJOF3sa<&G}|@^|YJg$KR1euJ_qY+?ohAQMEUUth)*B$p3Gf}E;kC88yz%v9l?ZDs`hA_bdyvx{ej64;uiIRt*-YK5w7&qVQ!9hL8u!&@4#RuC-r$4Ck-qPZi;*=meM
5)^l<ejDazxmRFh{sKwq9w9o|ATzr|^qVaXrS$!N`Hl1)yv?f(<Co^ojE#I@@zonH{VAiUN-(0{1gJ2m+v%CVb4vM`_t$<j3LY9w*?+;_RWy@~2U)(S@C@IFUb*!0>I!q2DecIYhTCQ%4yK`M+p0~3
)^?4@jf3A(XV#KZ#ED^F4w|g`Fjre==yj}x6F`~J1TncD77<Bu;4(@!IOM>)_r`;tvpXmpko0GutCO*ZB<dTF3N1pC&uN&NdK;Gx7Qy9Li6dP4+Q0W`xM)fxjF2rU`bKh@6QD@5FY?`eBkV4wsSmFX
mu$VGcCris!<6caG#Itybra9sZ7fLxD8Q$(rR=g3VYu?Ss9ILxV8PdiJ(3%m>3aA!ANQ4WWTM2QM~%%_g8x1R+pU;wZpP>U8wgDtnt$C&z!F=<1>awuOR%Zdp?gf-O18tKP{F`zt~}lwSrh^4jm$2D
;#LwW;yW85GLyh>;h*GF9J`R~SH~33U8>OFPI+-mhdNl5OaLNvzTVwtcdqQtmS7?95>EVCn*wiTT1-#<oGFvuPX1j@O;F4+#C|1|)fRf;qKY~(3@WnJ59CpRv^)k?qlf06fDh|zzUTIb7hX?xR%Btg
7{HBmAyyZXn6Fo%MtN^`>TF30+@srU$eh&{bEonl=0=llKjRob!qS{F?tEr%mE+L+hbk1=LJhr=OVCnuyFdy_#usx%CXePg+uX2(W$)fD8?rQtn^XCEwD=5v3lr$3u!%oabqR(jWL279y=}_nYf8!I
cgL}YJ*1b{r}dV%%K)j@>Z{BkH0u!k%2UF?JxAv13@nF&Yrn$Ucgx+%DCE?UQC`bhum$Pp?0jO)F_&>_mJh{JxX-m^3cuKrGe5q9$?zwvxn}QzZFp)8v7L5xa>=6b`p?cczv`6F0M4La!RS%(b0R+0
a3)_{c=Ew2`(3xyuuYoYBUSyUY=yjRXWKa?QxMYCrw~K_^{9}nq|<JIQr>Dx*ant){Ht<SyFt5oRE4{`Q|ALFW>H_-LElIj0~O9({0HxLNlyMr?yCVn1k(mtcpvO(B1PBhT^t*LcLql^YMfYtA+}Sj
`R1`lxaJE~-)c?}hhg|i0v>OVj0S=jzF{Xqj?Yx`Ad<qlXV^MUZSk;zS@5e=vK$#LE2s>jJ%^F_et8_hm6pcS;+sQ)E&b4W(zg?5Jm<l4?6rm!=^c^E{%Lg*X!7{xP=68}r)FE37ym|d<l!xs%c7e+
=&~1zY<g`i1YKUs;C4dtl4eO(rDTB}S&*^-pHfrU!#}}+yq2FJo3ukYf)+E6Cw{X2FB(DLKxlO96eEj)0pR?o{S08<+~F(=edN7$knj`8E~t{sqJ5kcEZ?wkba_Slh;<(Cquyz|1q>#TD0cH7BtQ-`
DX+W_DuFx&?W+N139+olXUqu~m=yh81t2}LBChiF8J?;JZa0E)mARjda?yZsnA8mqYhJ8_-`u0;2%z^Xcj)SB(HfMG2ZSWc*67Xsrq(Tp11PYo;S*Q@*e&q9yN64(_O~V7H6eUSZLQR|!)GyE)Eg?k
a0oPQk&@7rbL&<9?lg$LCRA^W*DyAUwRj$m9?dtLC)M0DSSMkn28FDM|6hz|3}iMsUGM>Ve_eP;1|c`X!f$y;o4^}2rV!x1b=8|(1Q%|{$KmPw8HVl$2Z694&ZuD1xH{oA$4S_>d=_cCc}+>8N!%$B
dZWUs9ge_<#U`Z2NXwcX%Sfq8t&4ZF_ByUC-v5|T`b&$#wRGw-0>B*RcM_(C!DsIf)1;RdK-4J6XQ|#{CVcl@0TJdnSwnNYB!B#FW?#I@SW)(T=CehW@|SFT*DF%Q=ktnG_^h0&u(6%)U;FAhr&15C
n76K%Nj|r*#@sIBd}IE*K;hr_<VnmmD3Q$*35MbcAOnq>V3%~+>AUiYL(SjE+WO%U7hs><3m*GHcJ%b)?+H#TkiT@~5j?dY<fZ4rWn|@)1LVZiiS4jx-OoNx+xMMeGy#7mY*b#xXW_78zvKLcRFS9y
o{GYnFb`o|^}y#$;l=+g+p!H-$m^c8geD_}<Of!uGZ=4L`BovYJa6K{Y~$n=VlA0q97P0y?|>k)g&95+br)gincG`iko|~VOtxdH4>y-ZB67E~b|0h&urTtX&5$9OALL7BzBnt99=4e*CPH+_01j+!
eOW8k3F@io>wwOM^ZJ_7zX>eUhj)LuaU>8Hy82aA_I^z6##q3XR#Gjy9xmdkcixg|*!4gOM-sONQbk$PNHBq;#MiR+fk#&HJ%5{ZShbYr%Tsj{M59;h>YowZgl@Ea!Q(>ILR<`<k#PyJ4s$GJ=2tAQ
U2mM~eoVBd$LJajl1jdm9pauHhBSv|f2Zk5Rd9RW%Mm~eHxE8vFzr#-wBv};5l~+~=ZhN^wLlaxTlC_YfO}w2a$K|O*5O6>v86Vp35x`1XHX$SN5HUywCP28<}kHBm~bG`8NOB46rRYy@1ZlSNQ7xs
exFHd<aoKZRG%&pLe{^<If8#YqUG;_lDJ^Lh;GNH6U!!$B1F=;1+CdnyOKd>TZicP8N*y&u~)JdnKih?Bt#l*24#-8n-9YyAHP7}dgGgebO2-`cLWf$2<M+tlLr9e`CiNpvJt>GV%TQs`g!yojT2`W
FQVSrCe*)BTD*iN=Y19cUo)3xFGx&%xjX|`4$)O|pCmLPxMumi$4TpLEj(bas7hY%*!)GBu%sZObg#6i7jN)=7zpa{Uw|mbGs|OeDDhtIOq~Rl6^|Dx)mz-+oc#o=_e#@_41_i*i&4sjuZl*0;ECMZ
5Qb-Z%}ZiS0xTsODF9>qw$^baz`~gqu&i0&PpWSpgZ5=l)L2}|F%h9<$yfdtGM51RIJ4EtSB>Dx*C^pxo*8@R>q7Q<mQahfAY%t*%<9Hs3<9-O+bJwgj}qC3wWfcXvjEMoW?xVKoi(he<S_ImY=?Fk
5Tq611PjdT!{m1a^Q(w9+=W^vt<(}{&+tTwJzF~(fy}_8e5vGB(mhVd#n*tER_;?!rf2O`(ASy2aM5d<DxI@3g5cL5xX`W-KYUsg;fdAZyOY7BIeizmo*|f$Jz%}DqzMAoR7w1%xI$zT8LC6O><Fkm
z0jPChuow$7Ot59Ks3nwp*CzoEQ|z&Ez6SOpt@?m@-|<5vPtD6WRj`kNTtKN^!=f=3@#&;j#oSyOpMf)?{PpVT0h5^7P(Xhz`1O2N4f+<L-gygXnP;lc=<NSw6X?G9zln5P(oF^zg|bVVT@EsGxJiF
ff=?FvhJNQ!VP&Ro`ldd2Nzwa@ndnHx*y0Lt~Vlp^M0X{QpebRRPcp^Y8z|CYGq6%2de+J`m8JWUYiZ}nbiE7vGXNwP`4z1DjL)i+l{5F3e!tv2e{8q{!?0cBBH8hi6j%%0$J2up8<fU4+?dP={T1_
)f;EX2Kk6;LDC5w@-+}z36w<})nV6^L!&V9(t~Vy!xJ+^ffD!umRp#)@XlwSX%q!uE_)j(d4I}Y(v*YF$4(A*b1^i`V2%K=u2#&GhUx0oysY^TJ>u^7FdM6;4iBC_O{y{HL>-mNYp$>v@fK=MM5SFa
h^dDK3nr2l+Uwl6)17(Y+U2GVC_PI!67o=-UVF23^D{-hguT$dxoW0yDT4J8`#C2NaMJ2Ivau2RJ%FOj@E${_JtHF@*WNhdp_>NE2hhzdxb2R%71o9XG}XW(PLlB3bIw!!76|})dgbMaim}p6A`Wn=
gz+JndvT+!EavhE3{W@K4ciMatc^}%dS#E9NJz5?AD%w}zu$zBE?swjbR=X2B&%NOiSUhYwSW&^d7v_g@tQF7wfV<ye^m6Ec4W`=m{$R_^vb1gBoWt`u8Xj)ppZ%Mg-CHD!}^(fp@45o>9MT?CIv}#
v(zTTM(IN8p*wY)SoTrndR#H9y$Ptc^Fc~k>YPZ_@sYH<bCk%g3NX;H0vm*JPl(i;{WP9k2K_x|kaeh`19H-{Kk`QF+@n)NH~8xf>mIUaY@C>&?7KjdOm$hXDs`4sn&mUkTj@JjUA7pxW4)Kz!YpjC
&nzAw5h<p`El5`O6Vm%GUurEfzDFKJY4m7EShvqy6VPQf&g5YgA?9%GzzK!2bn))U?d?FSK!HMsi>f5fH8HpcTpDU+P)>!}O1`>+K2D?<T`S@;sKu*Leg7w!$V{h3|8Qu{RFrHN(DZ66=ULW-(!qJa
6y5T<@2yI`$}z;OL_t*?#wrv6!YSjo?I?Z3&?dIEAz13+Gjy!7QKg$|l0IJx>u2F`j~a6yb?n)a6yowACFQhY6fRSUH-ky5^j;sWHq>8SJa;!I_Xrl(;@|;jnGp50o@6Ch+FGKh24A^E#=>jJs5m1t
@+>6)Hc0CYtVmAkS5PGHP2A6$+~U3HL5*G-=<><FGxA04*X!B?;y=Pq=l0PoohkUiW>2sZ9CPzL^n>$aeWp%Z?N=7cW&K&n$Yu}z^r&qnvrMjTBT1&6Vao-;<9R=`8oYdzin^0bHHFs;*`Xu^AK`>h
cdLd|6C8!ILON&fUn)LAK%t~zBMp->EUZbqvbxqc1>xHW;~W$&e%!F94RwM>R%F73f04H|Ix+lPN}dQ}ad@yU9*IC)9FH%Jd2rcf3O98cHHMj$3)Tva6k*5Jofn_RMQQPXU$WQw%@jOt%_A&<Wuj~`
rpM8FfOX%5w;<D-x5sa=JE`-gFOoq|_W$Yj7tp*t5fM+HctImfzu0XGRA`LJ;xCu)(eJD_a$kziLmTHBsZMug^iSROR2kzLqT^Wn^|dO3MpnEh)7hiiIJtWCHI;{ffMMP!*H}NHRnW8efU(Z$2F}1K
kRFS2Qk;O-UzNj{ql;U^GEz?*<F9K@jlL*cTG;{eY~k{Qhspk{@-_UK8SZ0sEoq#1X{{6J<7A6UmCF@r;aoY>MyK-|e@cq3D~t&)kW81JWy0{FaU8agNIvvC<a|0XOk2$Tk1;rBq3XgbI9~uAx{=>K
Qen4l<rFew(+<k>@e@{>3n(V_@tcUi|E8*0D0ziA(qLty5vJZE1!jC@^5Ucx3lt>VZLS2VmwROI#+4t9k7?YIpJdN|bAtzQ=V>07!SqeYa_`)ts@~g;Dar49#ZAziev-#`pvmc@+PmMjK${~0Hpx*V
bA3K|<7fzdWv^A9S<N+z;60u&gLg~T$zp&demwV}5j(?=+irNU6A{*a7Cc#no4<sa1Pltv@UP<TR52&r8q=@3)$UoYX7DT=4<fd=p@|#P7EVusIvhvmJ^9Xn;Y8pV0y@rR6F?*Cy<>FH-Nb{e2>|<7
9s4NemJnu7r(3m)2z_oG`=#`8xChO>+1N-9m2r&0sSlv>_ea_1HvGIx+3(G$eNU6(B1hWFiqX&i_g`HqhX&oSJbk;)PaG{7uSZ^zRPZEK0CT4@x1_3;dH;^IoI}j}Wai4z9pndN%OYeaUQCmjno~qN
P1=O*YKglsWwU_?I*(<^$=ce-$-#cvsI+o0>nuf&M}g4@;zXOpdGRW<ShKXBj2v+HgOQM!;vhH%X67~}C=ouZzz|0<bSGoX^hx?)6SoaLQ6vyO$ndp!@=8T5QBvxQ{&V&oI%|kq&wpZlIpxiv((XUm
RJ71>JR^Gt{n9Ak!0@@u&gKr>3`CjiEYbWfcBmaMxEm~Y?hwBjU$b_n+yj8?W6Y_n=-2vqvX>s3d*d?L$R(Q8Lj*d&?a2U3b$>3ye7TA}3dk(lTRy9wD8*aLN#9SU<<KiEXmEGI*(_2gdXHd10@15Y
h7&(O{3r?zdl5EWC{xPS)~>DQcA2B+Z7s`5pmi2;CNkh9h0E<P8x^Z&`z7F+WY=sU4(bj_9ufYi*2=lWdB~E8f;}o9=lA8dHv~$IoVT;sxV!C~r~GQr;Q0Aa;x(#VdT>+GmYri9KK!=0THV5xx%M<O
U7M<&`4jR8bzo~oDk;iQ4BjA)u5*P(-&tr0fAY)Gq6S-E*)TbH)Xye9nY7y8gp*E*Us(znY{!xj?9IMHVZc|-i|7sQz?Al@nCMB;WlBvB+PWNHNcKy4INW=TJ+;mcn9(UPW9k#<f|RJ)lQv+NixpvI
(`7O5A<8hN+YwtukCgpv&=#%}gDkffdudH&e^(B@{YQMRXh=e&7In=?f)~Lu!6iS`5@Hln$wp{e3IHX+&O^D7+C{!Cuu8b=kig@~r4e}DrJZucqo@(i7Sl!5?}hWl(g_hw$jz8IA}}c+e#<Nk2fx3D
sfpvY;XSt(n7cANISRG?8#d*DtM@Dl+ic^tVs#Rz;(xdp0#Q<eq0%dNDZw1GjP~yrjeiR2<q#_*8t>=r-+sR*bl5buld5UkYP%HzhGvpf*s*9;`S0JPk`8f5j1oT5!8>u&Vrt-=NL#7P=hjD%!>)4G
+6zH|&DeU^)4LY61<v|Mb4Ty(p4Br*GZ-K|!QOAaC>fiQapG|vH~JkR3u~Y{g2oGbPFTgRcig;9To9QuEPY+z+nhkivA>D*$0UhnXgSz@(|CL&4jjb(92w@46?af$vuwGQB&bro_0U2lTb|cMw&pIj
JV}0he@-;;*na0aQ^9vizciS~oUUwJo@b$&r?~{O^XkRAr+c+(ys+FXy8qz6s9<C^lZAdqIw6@-3)ncmy1NKNHhfb`)#b$QLl-fWk-cv;+{;7iAtcVS=RRtfzAu{iWI<AKPQT4wzYEXHgPG|BM|Z)*
padFdDY@UH!0{RI>uSkw4VOB+-z#oEBjS5v^!(h-+!+lZBHGbO%zjnbtm6p{h+^SDs`$Os19yqAT903c`9iUUXD8Z;M54?;*=wZ@U-M-7Vc-iZnxVASwDE_avK$BDV6n=SO6Q1#NFy5l(kt3p!iTU_
aW!l&VeN+<*<T@6GK>d_@g$BqJqKX-`S!^F(x2_<Ln0*k@NNd}>=ol7Hq+-v72p{6hQL<QjM-O(!xoXIjDcK+AxEXc+E*KqkE@zKtF9&Q4@<vdn$|Xj<j0#WLbP9R@rO73J~BfKcZiJS!w-58vEe39
ANG820fto0GoFTi^6b!+onbE^RHh3WDq5JgIZ&-PMH&6~M(o9Y^&W=_oTYR;5dh;It1f+3mg)jv%5l;h`pdU(t#X?FrYt3<e9it5{GK~8Ix>@9f?=y>1gln<4RWLNoVF8BEt>LB`JPv4G^cu_0*j0X
5f8w0Mfy%SjQWWtWBEY3p-~!)=y_0803rUp^_FM>%~Ov6W1Y>f*{Q-X?woVo-f-v;T$E!QT{sqcl~X~O-E1&lwZl)<)wOnVasRMm99g#jzuY2kWy^tc+l-WgYpNDLMot7yDr2|1bXOIPs%$xXQ_c#8
2W&#ji96(||7nv`rpf%4jKw#T^36Kyzve~UBa#fm;H{jnGtf@(dN-juIj(rTQxc#FRJ4Vmfo3o{_skz8VoV-nqqXa?I#o7V?qw8ti!RTth8c&@Q_|L!QRmTd=CbUii*|SPBu5n#&49d>2;;|Sa(}pI
L-)2)pmoY(14pOqCuSW<QKz&U@z?Oifa9??TD77%P1qr%sjRlPDwg7i{Hwa}WgCP~zPBY3uv!o9n(o%($gH!rgq|u~%A|Qf>TK7!Z~Ma(ZNpc6<Srd_6Z%$>b`p5=n00YAk9_zXXq%=(bM5jpsXYO8
x^TyFWe50J>yV{%v&#EL-&KIDxzkMTqAo=$H9toab!Of+omJFq`!xi)Zyb+&eCkf&;E)#N)*K4wMhZ>2$lK|XsIRSUCp_JgGiG)(d8kfEN`UvK#r1DCZbgWZ`k;CjU}$ZLcQ>|<d9|-Hl<MVZ%j+x5
)yUm1bepj)D&Uj+-R1XOs9^p(xJg)Z`3-0atV||Uy-#y_fa2HQ7g**t8u^d@^HMk+jrG=JEubB4aB3g#bIxKmVs!%13qq8hQ?Lc7LlxF(3%_ZdqO^|J?oRB7=h;4Erh?6bA|j<U%*NVyY#GF0*wg{?
tthA31jE(FzsDK-ddYEWJ)RViC|dZ@pWTBhlwp~LRGyuygI}(UFSZ3po&*nUq>Iu`^>CZ^>+qY$NtOmGR$K%=Cp!wD)>rB4UhaN88;}PlO^dtM`)7eA_NImIeUvH!_#Rq@d!zE3`~zzR1K|a^KG2T1
VnDNf^I+E$B9hb!h>qOeI@jK0ux5prv|wdqfvwO^h)$+j$th54@|g9={;$M;tLv4}w&nq749kttb?~4EHrUtoSI-iaa%(Ke&)7k2QmE>w6A}<Da(ei^%$75GlB4TzVZ=?kPm#o}owcO{J$!<-xbJeB
`@CpJRNd?4PZ61?1sx#2@OG;dS*-G2c5^ous1*OH8pyt+%~S>(NFrfy$wBccLypa0&`KQ+Drq8e@%!(E_4YP#?%lwjZ`k@HnvR8u3*p>`%GbXH-s5FXDD!aJfDHU9l^^%=(w=$IaZ1(QW_eBCG-%za
{STeiI9urD4p%Lay*Dp`Whh7X0dTj!1wiQ<=&}dt)9#ABPC_&a(g?{{Wy8PSap~QZDXA`V2<|jT4+n~-xD4Oju;*JDEI78QuRXpI2^obV97MCb=AbE-vXZbYo2Lw!YmZ4OC$1oT^m;0{p`By}RX+b3
FB@fwi~$qL>nCwE<)ZG5k29Zy={;J>sg5kyAB%fS=8TviYBz55_Kf?K@Z26DpG#P!U}?m2C(dLI88W(3k-sG0@+T7Ns;ldU&*u+}xj3DF9h6l7z*I>grxWQS8&TuEUG|=7(&xoe4KbuIqg>sKP2e}U
vuAKWa_`}Ii(l2t@lS<c;9;4F76(Zjxp!_I^yk&i7CqtqmU?Q%;&@yd5|S3acHij-%vD0XUmoj@SYTYmu#iPOZ1j3%ABeVWem;Gong*dhmkbfm7wGU~6W>(8dmA|UuXFuQjgVyy1qC|EX|e|ZT<xA=
G;$p5ftDPk*8N9jl^;k4n9Xi`I?zq>M4c=w;qwkq!r+Jdd66$5S6^GE@Y^*_E3|>S+4T*%IxoR=h~Abm0mec<eOP_z4{c~)^6(jdp6zcn548hrA;a*Wk0>3&F&P)_c@dfXz`}_z$5?i8TZHB={1L`c
!m2OZde!bR>_NLozZF@c6=PGcIWTsZAJ2^dBroYYQx!qW&+{Hxircc>QzU^NkA#+}m15SewOYN+{U4(RB>o5qA+HQs$ET#G7JgdFe_Y{1M4*=w5n0N}^{c2<cpx?MiLv^>$*8ff%QnFIFwIE7eZOMd
Bo?fIs;HT^qwXK1#<|Uc;4S&S<8>5%t_KUVft9*!(&Ym>3{%fLd>9md8SFsl80>+0voyDQ=ZQmPloE4wmFmt$^F~A5rX!1j^bsiE8v*RMpC7s*e1i2V?O&SPBLL?!1p8y;>;Qt}&mOcy9R+852mAqJ
34Q$HqPdh^oG-;R=(|urM00}cH%o}qyMYd48knmXR6bmmdBI+eHRT?ufWjEmdW|zz#~eZwY%;UUzYjO)slW-iTXPJDi7Crrtk3R#LpGo%f98ly2l5rA_JqUT;GK1ozMLxAb%;)kDjJRL#v#pKS}<U^
IQy(tS)4wU6<o-#-Y*@gm=Kh*wd%Gd+;Tb@{kP03_a?>1S_Ee}`xd+DF7H5BCIk&!95EI;L-hDFsFsEq2Q-~&{E(}TqT?Z1nzMtk!h3Lf3Es}cIts)eFOuZtf$9jf&JPHCCF1h;hdKrANVd2sc)r%i
R&g`RY=y<A^RwvD<5++o|NgFEb7(}b>fykClvbh{^*7D@o5Z~5v+h`))}3InaG;dbZSw-$Yh7X4_*hb>N5n$$&BM2L_P^1jZOZC%P$|<YoEkJF90WqfkNSP@Kd#T{*yK^|*917@=^Pg+f4ryHpsBa|
m*<OU=%>pUj@4X#zQ2+|Ar4gXv9A7TA>&t`aTPnKx6AT_Ulx(gP329%^P0y8!99>7EOtLPH)cR333H2D|I>tnT(LVc?buGJo)~~EPvOH)ZCww=4@j%VI2I(w9xtpfiw5XPn2QI_z|-qN83AnMgwH8U
?iS;Fn?Ibpbo7|giEj8~f%6oqX<G1JaWmYk8boCWw@>sm@&Iu67XixP4djjK_xOWs^45!xt9QvyeU!EMJ!tsV?sjXfBQrpC%WC1blkdQ$?^VCP4ESvb^f&I=wLQ(NRpNs3|H>|{n*^Xz`5>)UOhmi(
*Bc@!t}q)rz$;tHjz#NJa6TlMoJV+jDc2jJN*f+KC&Rlyt21S3NVhZybTRLhaxGW!=eV;$t?~1y-Gu1O(Qd(>Z4(*Dsu0SCPQ^^f%YfXBr$Io^rl#jZ12Snfu-aG$DUc~0LE;qU0b*ksB=2=+t9VwD
nbUv9WiCh-pUa$ER|V#ZZJu(GSLm+&&U?QDCI=HPZmeS~THF|CARlfIdg|kSoS8;Dx`o~Ou2rhKLRGybn{?Odp_>TKP{OTNs1+&<Q=7oj*Y<q_hpF_#*((^;?(g!_)2(eL{h)0!hF{1J4NlggYm+}S
2I8C97w!2Bk0fQ;5=t@HNI`E^frFu4rFbm>prDd$bI6`CwlDN9FKv9LtQMlz0=%o?V=JEP9An@-u&D`eV9a#`Xn#RW?i8jO<@p^Irqk~%O5Iib=34&s4dv_*=to;9OogqDdB1JOwk8Oh_rf)ro|V+M
v}f-1MEVFV7=Q4tfT^;VPc}B2ON?Kjw8eHr3l~2yWJiWfVenMSa#sZ(Pw_ZNs~6VHQMt)qGaOQPEl?G@WGeuu>?+1U9HvvuRHgOzSd-z~L>ik-N^+A1B)z&#N<LJH)T$lBnH7dQsTJ8`V9ihH<*dZP
@XiwHinkiEBidgWIHvR3q4COy1<O$p7RJy%8#`$<l#CH3Tz7;vU$^IS^D@R#pW>LD6e~AigS#v?^)_{P^eQijt0SMTS7=fn?P#_>Ynafw?y8Cro;4PooaRhO7ycbUd999co%ll+0=)CYl$PBYfG*Uz
ZM?lGGNCVssp_8#?#gz{<0#lk^c$~<%O*IZvS+WT>FiE8W+hv50~v%#4lSH+DECHemdBf4RHTA0jn1>7aMI*R^YpLv>*uRf3aQHq=yho&82C*EP06Cmfr2ViR$k_}40O`=n6kzPkqupA#9Jdy`RV;q
4rVeL$4+@sJkY*%;LMGqRhgstO49NEW6wB|{aBse6H2M_6yJ1ypu+q13e8^h?Bxw$c|_L0^YvbO@dL_}`bZkm`qd5{Oz4X^syVeUXcjU3pU>M{7FDt=7FrqSqA6CrcO6S~!7@8vQ5uG~4L0R1evJ&5
|2(J%RW{0CvbBO598lKgVvV?&>Ysx1lMhD672-c0<=>fSnacfvnX2y1!-`o%b*oN?S0gs3mFC1aL4xd9Q!8~_yh8xr%}!~T8hz7Y21)D3N@VvH5Mae$42^-j4>g{c6)(cu+i!^%ojsNJ`NqigglhF{
IV{`?4=3KKz@06D>^h>Tr5*d18{rb>UHv>9mf=m)LG>Z|W1DZ1M@ZA1KfZ?zD!NEolzCucYq{QRej!D1?$E1ov4^Sx3$CYn<@VDR=DB2RVYJ#Ba;y7nEs6i>QehZ*kd-<fx4hk=u6I4)S(N`An9xDJ
OX4)7vWWuMub=4ut?|Isv5+59mXM-&a6hBwE;z}Z3S__Wg0?7c5z}0vhxq-@?j$inaEETqS^#H4;u;nWJZ;gKq$)%(UbfO7Z`-;$$R=QV^Ak)=OF*vkT7ML_%J1$gn%^3LsqL4n!b|?$Me19fq!+jL
N97|3ydY&o=;0LkZL>O)jU2yQ=tSmAHyvw4Ad}gyV=%iATd7MGEHLLsMR-Wv9Zafc*1>)WvicE^d%}&rgJlkGBIDFsjSC1kFyz<p4Xs_)cPp(4!x1>@wGB5=*D%~UM*{BTe2^Ak*8uh~L-4@PZRh^m
{il_N)+hr;SIlbUqQnt5oOBg3h5DwC2uWF!Os4+FLKMTG`oodwL|!a8OntvoAA^=q^$&BSA=vUGYM1|~vLLbvP{sO<WEuD2dl;qaj`lY8lsU;QUkEfHW&D0toeOd*DeOJ6IPV&1y;tlg2&y8;wDq3s
TmIpE+UZmk{*0el^IFNkQ~9>nn)URsTcKJ@Q#!>IEM<hGSw(4nw#|R{<IG~LbX?@XDX3E5x}e=XP^~S*`I$4lsjL}tQVyvP^E3Cz+G=&`#LFxin$kmsR*SmBGzNsv#kRED##pwT@=LFfwI`%z;7)^3
TN1d4!|>hAkqG9=8Nr_w)b_13rS^cF#bfQeKL@iv)a<QPPeHlEBkbJIS0VNIh7jU8p<#ndq+*AkECyk6rVEYb2W;prqJ-TdPlS6q<|y;CGWr^K49H8}6Ehx`GulznymygAcA&>M(ZSRZ*LM+2L~ACg
k&h;oiv%~9CHrA9>g?2fG<%+qtSi^VWe4m^ydfgMWr){=htoE!yS|p+S^x8OkUWBurB(+FS9vQ1_wZ$U+{cVv$p&vo`1SCVn%J8Y#%wFCat`5VfTP@qFsrKLT_hX&gQ8Y3=$%>_y9NpIX|$tO=~KSL
NrZO)vdi=t8aLqv=kq7K4lE>izIPD^Bd^E|74fRfzHIzWQ;z-O-}{ntj}^B)e!>+Q0$ND>b!U?HGJB>uomNsQfAzkixSFzCJ^--q#}a<MZ`(w&Tki=W690Y&QVSsQ{7ehz`?J&hhr4Um<r94((*Wf-
JWOf|v7DX;E+mxLy^4u`@T4Ey#Mo)B#-(DuEE;!$mti8ei~kf8Qllim-X4Tc?L1b#CwaFA_^Jk<D5q5R->ZM+km<m+`Y=I(V{kTbDxYX1a-4?5?v4wg5<#o6r!rwwaiprBkZN}(dQeCs4~6LEqD4}#
46}8LK9Y^L)C#(My_f?8I2~z%%&<TJ%rn@oR+RD*!WJ%lcLi0KlKK8C&=i`IH^6E%<x8nh2#3DpHhB2n{-Sq~*9c8>E6Vn1_sl3dNU0gsdh;7ru@~M4t?<<OB!g{fUm9t^5?L263%P(19_RvcT0(7j
hY*`3C5R$Z|4{HQ7a>NFVsI=!8mQn^`d<r!99pG}L_8~?Gp<RPBQt&|*NmM&0*{ZA7o#Hf;FvfcwH^50s3Zo2w>8Au9L-L5xc1E-7z86nk#Q-{XBCglp-!N=Dox;?Bf3HUf<yrws*U_2Pp+_?^0o6O
5&?1i8?juIvZ>vcmnqQZ?~XZ(;;N*0cy?6P)1S&+%h*jnBOfnY62X6-u~Km3EeMm?$^wHa|CxvKQnNRfT>Yjc$b48C{ozT<{^?>n(Ymk&#)sO`>(73y`gB(F*m)en)s^f4uw6V7$7$9=P&vGgW=KRl
ju)OLy*A{Q;dDmIiYu!YX`6H$p29K+2Vz+1QW+)5Am_%@$>HzS5oQ<qVvSPyms!ru%hE?4c(=_fAc_ETk(o#-XhT&Q#xnOhoKQ$k8HX%Rqebt=qdik!ei^OxLSZ{YuxA=mZJ)*Zro!#*V?)E45kV3s
@=vTxzx-N)-pg*r!D+Cwi9w6Xjs0?#v+^7nHIl2oW4`U*5;e|B+xfY(CWVhc`YyPKx5b{w?Ln}~|7sG&Ab&N_f{d;2k4;n6zy4h?tJK~m9O=@xddv@+?Lm5M@O1L>KrYh*2cSDt44*n?amarc77-|r
uDmsp(K?&jb@<3a;>g$|WXW?rxK9!;MoNo0-19xOF1N?c1_>NOgsbdSBL`02_`=5$b|<Hk{$4MJs!fGgj)+EXLVA7GN`cRrX!b8>6BV5Z`&>CEiW`5JNM`%xo<9>>Py%A-DU-(pD?BJ_fZmYPb<51B
qkMzs6VQ<h++-n211(3;AU%*PF`nC3T_ckvIeOE7K2ZXbu=g5N(51Sh(1mE+GWMz0zS59>0E9+^DF?Q3dMb53yy<<6Fq`XodZUjGPIT`D+t_wyTppYz4k_ai%RZwp0}1VmBhf-!;>lc(AVIe9N?|Uu
-^YcLd8TfJH5hi>C}@!U+*<2~5__I<LdxrmKsTGW_yjngiB8_NVhq3Nv2W9;Eyb^R&PUGw^5MdCm)~xIW_3DH>(_ty=A;<GInYqlsiU2xU63J_rk%NZ@$teDjhO#Z7@s$-CiljqJo}L&_crI*^4O+H
yf+-do_mGMYeP%qRV5U|lEFR*I|-E)_864icaa_lmL{)Kp)8r3CcmMl97^O<7m`^Sg<>5rXp9e)&nt$^M8IfP{-1`RufE5{`<6!lmp)cm<kMEiNYr5JV%$W}n*ztgX6T^4V_{EsN%?Qx+v|x3AnQZr
d5u^%@eMqQN%Psf$TE~|#0|Z?2|YF<7Sxx=ejSS;IDu|Zer=^qd^Q}0nYacYWO<k8D1*L&uwX;Ew<_q?;cR8k(i$*^QT`N}k>>=>^+Q&xhpswEtCXiixb9??w;|LGUQkyM1Nbg*uc@$QHN`vQB$FRV
?CDgbKm$S5|7WlzVAw673}da2|E7Q2f47ik)RT_JH~bI7O;KUM$tey%*gl`LO_0x7cM0@cI?W3ahv`Y!Pd(?ZY`SG`5dBNk`;*gJaw}q>teMBnk8$5+Uho8r#&A>ewIOzRx$Qz-{agHqW8gI|tj#ce
mqD*fv^O)+OS=H{A6H#Z68a=ay&kPpXND+g%SA7=-<N9IiU-L{K0C<N#UlVdqRF4dD-}jKc%=ik_)e4;L9$50E%fpNf38+lgxq;R;PL^BxZD*9sd%yUO_C(m{NRvq^AQh<RB@%@hy={@=)Im1Jm0QU
M>cV<)Pk76BQ%2qAku>3=&P_hfgT=WYTIx7&ZdZ0hE;U0W6ix|WMK+S_Pg|s^d^$Q9C}F)s2gU+M^C2%J=Bu%JY_gr^+p5xuRa_Qt#1%WPq@sh*=A!;00>rub1^rf`W_MZxCQoahPxHBXz)UJX*8~-
bXp?7()TMc#hbY9rM8ZQ)yHqRIf(zqvfKp;`R?F;R=trTzB>ihiCS^*Z=Fo(RsgXcicgr}m}s;0pa&fJw9r|{2EWkB!_nM(x!KAH8IMA7y-uO*I)nm~DKiXT4xD#7Hn8G`dW24!VXsE1nB4utK`~d!
0|V&qFjad!FC$34yNVJkMHclI62SF1;oF7?1LCjXn+*4|8^Dh{L08*EAE#(`I~THh@f>t{${=0EH8YAgSJ-yiI#LO9bF!lmuF->6srz;^?Fvctp2=Qoy{xJdjx5~+tbyK!&^_qkw_M%$A1qC%0ckII
)CiK!QJf2Ltlb5{iHKF|w4n@2y~N+KAVg#gzA#7D2vura2AGvq9sdm|yFk3;vJyN~W2N$q=%XJ#u<BO3u0iEvG_4M3-RXw5N*tnfUnzhsistAf51PKsU&uK#@+z>>5-0*3b;#y$ycj4hUzS{%QL=sN
zPI#IBSt>Pv=((oZx^5Gzd~v5ODl3itjL3tn~We--u?D?xn1=1HR-}Z*&#3ou6Co>v(%2RTOU9ID!{BBH250<5VhUgR&yBH+j(c=-b|~z6f>F=?e&e!+6jWZX<IjL<>{Q57Ot$MZ%=kUuxm^D91|V&
WEv3WitQwLGabR<&dPgeR&X_m$wx^q0zeUI8!e7cnoYx?!tKlmocBCthlh5PTcG;0EYU_n64N3zE$|GhCif(gs+l)YSlF9pxc$2RN<h;S2Zr@Jy&P1+T$r7pevLzs?Kn-^TW$s@yVa(0pm(Sth6X{N
Cmo3D_K3616;>)C1;1$(^qzH!O~_qu``2O7>Xg)OX2|fJ2iRC3FrSt<^WcJtfWU|kR6V#tY~@{QoV%2&eIF;P;yZ7w^nj$5Hk_o;6c}XUN6)`$ce*4^)+Ut2qIYGs@b=4v;Ec04o5CRJg3OLS!ZxJ(
SLBvHa*@4&Dlq|bg^B>;1ibi06i+})$}V2IAQfux`@7S(Px8c)a2%FsA{1KT_Q3qJ!~p6>Y1GE!(-EaotJbVx)GVoE!4OnjV&PNYXYHodx>Gn#d1`Z%7&q^PfxlljsZO@k#pWphS<B<j+Kz&THAqLg
sa)Xb&o>ZzlNOcuHrvE~-Z}|3ZF*a{RD8{j%+^9UV8i=@9@Y4H=EQ;Baf7^;_}_pyrx?Vb^LSB(RGkTBqqLK;FNXn|l!ms$1ac4;hMNJB^RINzsV%%{10wuRj{#6WCII!IWn24z9s6D*8H<ORL3VAt
>dp?&l*fAI9@?m7c^IybO~}p2-4}E>S~9{`uHw7+inxps%+2|knY{!$H1YCGqR-{Lv3VmZu*E$ku%~%6m!n=Wp@oyc$mp+O!>|ah#VmhkJOZm=0Z3fX&#7=V?;Jf7!S8lTEY67$^5e*FYcycr*v5F}
L*<*kpF|WUMLrss5~^mc7!&{QztbosbZHrjRTmbB3`&5d%~;tRbSSw17m&y^3*zG<eB=7L{*JsI?$7iW94_Q@bQ8vBu*-z}zI}dvtMfFEins>j`+8P*NNcJU>~;eF$Nfb$cT_Yu3sYbtoXz28<m%x|
%fv6>nzf~|UnjNu&(x$f4@@QQFn`PMIQ+m<ZTxSgZ%nJXcn#JUVIC;dy1fkn$K#qat7o<<z@u>p<UaT95s}Z#8y1IimI5Hm7v^?M!j0S@8Ua}LWSiEeo^pOq{gk)Ja6!YFc#EkCt5LhY9HgU5`j<XQ
)C6|m>r~T_E~bkY`kLZy&pUvW|Kif6v%Y2|g)*let4}o~7YpWD4m@@nx7?o0D@wr|^+Gg>*K$Iyz=a=4Qm)CP$e(yi7&Q17&%h_3oi_4Gg!=pusdAgZd7=WkWv&w#Nf2l=BMN1T^Y|7)_C~5dLVmkp
#~77q<6mPHRn|upQZY^X<nc-kaC$b;i{c7lj8tjPaKqA@jhtUA2?v~KrMa@IlW#oqW1})^hm6*!JK4nsc=QwtE_x9|M?rHVau8wT{pbx=;w;M~s(3e(6K5AzV^3tecz=q$e}1$jHGjN|r=P_JYOiMT
IAbiwH!|%9%NI~^^x0fCeIA-gwcP&RkaIx!81(p`CbfrH4I!e4LV~T3j_;+NeKl{<;dhO{RWUZ}+g=Jn`^ZQLY8J+(O{NBv0K=K4K{Y=wvW6Jm(d54Xk*uF$fBbzYt9vbatq{+ETW#^9ZYDquu7*xz
(5;cX=&;lHxvmIf8oka+4Q3Ezmm8Im4Qi^HB78ytv6`Rdsa>hMXX>nzr#FAK8ymEYepZxJj~|Fn(+gW}Y>7Ki*FfEn!dQ6Kyd*sD&qLAd-Xt_}mrnNX2|A@LmK%p)IfC;u0-nJ$HRQiiROzP{>Pb1k
X`;S9%_;^yE>J>c{|wzi05q%4I=UaFA}ke`(bx@ZkdZr`zdPZ;pB^(gVwKN_x7Q}}P`9CZ5_VgazkW|L?iea0rL`2H2;P##onxs28t4U`000"""

if __name__ == "__main__":
    main()
