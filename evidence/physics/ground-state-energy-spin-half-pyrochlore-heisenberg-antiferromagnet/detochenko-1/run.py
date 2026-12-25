#!/usr/bin/env python3
"""Lower bound for the ground-state energy per site e0 of the spin-1/2 Heisenberg antiferromagnet on the pyrochlore lattice.

Certificate (proofs in README.md).  In the ground states of large periodic lattices, averaged over all symmetries,
  (1) sum_{ab} conj(Z_ab(k)) <A_a(k)^+ A_b(k)> >= 0  for local operators A_a and every matrix Z(k) >= 0,   A_a(k) = sum_R e^{ikR} A_a(R),
  (2) <V^+ [H, V]> >= 0  for V = sum_R sum_b f_b e^{ikR} h_b(R),  h_b = sigma_i.sigma_j on the bond b,
  (3) expectation values of products of an odd number of spins vanish (time reversal).
All expectation values are linear in the coefficients y_w of the pairings w of <sigma sigma ... sigma>.  The numbers DATA (matrices Z of finite
range, vectors f) make the coefficients of all y_w in (1) + (2) cancel except for the energy 9/4 y_nn, so that e0 >= -constant - corrections.
Linear algebra: exact integers.  Z(k) >= 0 for all k: Cholesky factors on a finite grid of momenta + a positive-definite weight function."""
import base64, itertools, json, math, sys, time
from fractions import Fraction
import numpy as np
import mpmath

T0 = time.time()
def log(*a): print("%6.1f s " % (time.time() - T0), *a, flush=True)

# ------------------------------------------------------------------ lattice
# sites: integer vectors v = (v0, v1, v2, v3) with sum 1 and exactly one odd coordinate, v = 2 x + e_i; translations: 2 x with sum x = 0
def neighbours(v):
    """the other corners of the two tetrahedra {2 x + e_j} and {2 (x + e_i) - e_j} that contain v = 2 x + e_i"""
    i = [c % 2 for c in v].index(1); out = []
    for s in (1, -1):
        for j in range(4):
            if j != i: w = list(v); w[i] -= s; w[j] += s; out.append(tuple(w))
    return out
OPS = [(p, s) for s in (1, -1) for p in itertools.permutations(range(4))]                  # point operations v -> v[p] and v -> 2 e_0 - v[p]
def image(g, v): p, s = g; w = [s * v[i] for i in p]; w[0] += 1 - s; return tuple(w)
def shift(v, R, s=1): return tuple(a + s * b for a, b in zip(v, R))
def translation(v): c = tuple(2 * (x // 2) for x in v[:3]); return c + (-sum(c),)            # 2 x for v = 2 x + e_i
def normal(sites):
    """sorted tuple moved so that its smallest site is one of e_0, .., e_3; the translation; the sorting permutation"""
    p = sorted(range(len(sites)), key=lambda i: sites[i]); R = translation(sites[p[0]]); return tuple(shift(sites[i], R, -1) for i in p), R, tuple(p)

# ------------------------------------------------------------------ integer tensors: component m = 0 of all spin-S tensors in n vectors
I3 = np.eye(3, dtype=np.int64); ez = I3[2]; EPS = np.zeros((3, 3, 3), np.int64)
for p, s in (((0, 1, 2), 1), ((1, 2, 0), 1), ((2, 0, 1), 1), ((0, 2, 1), -1), ((2, 1, 0), -1), ((1, 0, 2), -1)): EPS[p] = s
Q2 = 3 * np.outer(ez, ez) - I3
O3 = 5 * np.einsum("a,b,c->abc", ez, ez, ez) - sum(np.einsum("ab,c->" + s, I3, ez) for s in ("abc", "acb", "cab"))
TEN = {(1, 1): [ez], (2, 0): [I3], (2, 1): [np.einsum("abc,c->ab", EPS, ez)], (2, 2): [Q2],
       (3, 0): [EPS], (3, 1): [np.einsum("ab,c->" + s, I3, ez) for s in ("abc", "acb", "cab")], (3, 2): [np.einsum("abe,ec->" + s, EPS, Q2) for s in ("abc", "acb")], (3, 3): [O3],
       (4, 0): [np.einsum("ab,cd->" + s, I3, I3) for s in ("abcd", "acbd", "acdb")], (4, 1): [np.einsum("ab,cde,e->" + s, I3, EPS, ez) for s in ("abcd", "acbd", "acdb", "cabd", "cadb", "cdab")],
       (4, 2): [np.einsum("ab,cd->" + s, I3, Q2) for s in ("abcd", "acbd", "acdb", "cabd", "cadb", "cdab")], (4, 3): [np.einsum("abe,ecd->" + s, EPS, O3) for s in ("abcd", "acbd", "acdb")]}
TEN = {k: np.array(v) for k, v in TEN.items()}
GRAM = {k: np.tensordot(t, t, (range(1, k[0] + 1),) * 2) for k, t in TEN.items()}
def mult(n, S): return len(TEN[n, S]) if (n, S) in TEN else 0
_act, _prod = {}, {}
def action(n, S, p):
    """integer matrix D with T_mu(sites permuted by p) = sum_nu D[nu, mu] T_nu (verified exactly)"""
    k = (n, S, p)
    if k not in _act:
        T = TEN[n, S].reshape(mult(n, S), -1); X = np.transpose(TEN[n, S], (0,) + tuple(1 + i for i in p)).reshape(len(T), -1)
        D = np.rint(np.linalg.solve(GRAM[n, S].astype(float), (T @ X.T).astype(float))).astype(np.int64); assert (D.T @ T == X).all(); _act[k] = D
    return _act[k]
def matchings(q):
    if not q: return [()]
    return [((q[0], q[i]),) + r for i in range(1, len(q)) for r in matchings(q[1:i] + q[i + 1:])]
def product(na, nb, S, pat):
    """[(pairing, C)] with <O_mu^+ O_nu> = sum over pairings of C[mu, nu] y(pairing), O = phase * sum_a T(a) sigma^a1 .. sigma^an, phase = 1 (n odd), i (n even).
    Positions 0..na-1: sites of A, na..: sites of B; pat[j] = position in A of the site B_j or -1.  Common sites: sigma^a sigma^b = delta_ab + i eps_abc sigma^c"""
    k = (na, nb, S, pat)
    if k in _prod: return _prod[k]
    com = [(i, j) for j, i in enumerate(pat) if i >= 0]; out = {}; la, lb = "abcd"[:na], "ijkl"[:nb]
    for eps in itertools.product((0, 1), repeat=len(com)):
        b = list(lb); ops, args, keep, site = "", [], "", []
        for n, ((i, j), t) in enumerate(zip(com, eps)):
            if t: ops += "," + la[i] + lb[j] + "uvwx"[n]; args.append(EPS); keep += "uvwx"[n]; site.append(i)
            else: b[j] = la[i]
        for i in range(na):
            if i not in pat: keep += la[i]; site.append(i)
        for j in range(nb):
            if pat[j] < 0: keep += lb[j]; site.append(na + j)
        if len(keep) % 2: continue                                                          # odd number of spins: zero by time reversal
        W = np.einsum("Y" + la + ",Z" + "".join(b) + ops + "->YZ" + keep, TEN[na, S], TEN[nb, S], *args)
        q = (sum(eps) + (0 if na % 2 else -1) + (0 if nb % 2 else 1)) % 4; assert q % 2 == 0; W = W * (1 - q)          # i^(number of eps) * conj(phase A) * phase B
        for m in matchings(tuple(range(len(keep)))):
            l = list(keep)
            for x, y in m: l[y] = l[x]
            C = np.einsum("YZ" + "".join(l) + "->YZ", W)
            if C.any(): key = tuple(sorted(tuple(sorted((site[x], site[y]))) for x, y in m)); out[key] = out.get(key, 0) + C
    _prod[k] = [(p, C) for p, C in out.items() if C.any()]
    return _prod[k]

# ------------------------------------------------------------------ words = pairings of sites up to the space group
KEY = np.array([1 << 20, 1 << 10, 1], np.int64)
def canonical(Xs):
    """for every list X of 2 m sites (pairs X0 X1, X2 X3, ..) the smallest image under all operations and translations, as a tuple of m integers"""
    out = [()] * len(Xs)
    for n in {len(X) for X in Xs} - {0}:
        l = [i for i, X in enumerate(Xs) if len(X) == n]; X = np.array([Xs[i] for i in l], np.int64); assert abs(X).max() < 200; best = None; r = np.arange(len(l))
        for p, s in OPS:
            Y = s * X[:, :, list(p)]; Y[:, :, 0] += 1 - s; k = Y[:, :, :3] @ KEY; o = Y[r, k.argmin(1), :3]; k = k - (2 * (o // 2) @ KEY)[:, None]
            c = np.sort((np.minimum(k[:, 0::2], k[:, 1::2]) << 31) + np.maximum(k[:, 0::2], k[:, 1::2]), 1)
            if best is None: best = c; continue
            d = c != best; f = d.argmax(1); less = d.any(1) & (c[r, f] < best[r, f]); best[less] = c[less]
        for i, w in zip(l, best.tolist()): out[i] = tuple(w)
    return out

# ------------------------------------------------------------------ sets of sites carrying the operators, closed under the space group
def make_sets():
    o = (1, 0, 0, 0); d2 = lambda x, y: sum((a - b) ** 2 for a, b in zip(x, y)) // 2; ball = {o}
    for _ in range(2): ball |= {y for x in ball for y in neighbours(x)}
    gen = [(o,)] + [(o, x) for x in ball if d2(o, x) in PAIRS] + [(o, x, y) for x in neighbours(o) for y in neighbours(o) + neighbours(x) if len({o, x, y}) == 3] + FOUR
    return sorted({normal([image(g, v) for v in t])[0] for t in gen for g in OPS}, key=lambda t: (len(t), t))

def commutators():
    """entries D_ab(R) = <h_a(0) [H, h_b(R)]>, H = sum S.S, h = sigma.sigma on a bond: list of (a, b, R, sites of the word, integer c), D = sum c y / 2"""
    out = []
    for b in BONDS:
        t = SETS[b]; acc = {}
        for j, i in ((t[0], t[1]), (t[1], t[0])):
            for k in neighbours(j):
                if k != i: c = (k, i, j); p = sorted(range(3), key=lambda q: c[q]); u = tuple(c[q] for q in p); acc[u] = acc.get(u, 0) + int(EPS[tuple(p)])     # [H, h_b] = (i/2) sum chi(k, i, j), chi(x, y, z) = sigma_x.(sigma_y x sigma_z)
        for u, sg in acc.items():
            if not sg: continue
            for a, R in {(INDEX[q[0]], q[1]) for x in u for y in neighbours(x) for q in [normal((x, y))]}:                                                # bonds with a common site
                A = [shift(v, R) for v in SETS[a]]; both = A + list(u)
                for pr, C in product(2, 3, 0, tuple(A.index(v) if v in A else -1 for v in u)): out.append((a, b, tuple(-x for x in R), [both[i] for q in pr for i in q], -sg * int(C[0, 0])))
    return out

def loops(p, q):
    """number of closed loops formed by two pairings of the same sites"""
    n = 0; left = {x for e in p for x in e}; f = {x: y for a, b in p for x, y in ((a, b), (b, a))}; g = {x: y for a, b in q for x, y in ((a, b), (b, a))}
    while left:
        x = min(left); n += 1
        while x in left: left -= {x, f[x]}; x = g[f[x]]
    return n

def weight(d):
    """positive-definite function of the distance d (unit: bond length), 0 for d >= 2 RADIUS, 1 for d = 0: autocorrelation of sin(pi r / RADIUS) / r on a ball"""
    if d == 0: return 1.0
    x = math.pi * d / RADIUS; return (1 - d / (2 * RADIUS)) * math.sin(x) / x + (1 - math.cos(x)) * RADIUS / (math.pi ** 2 * d)

def stars(N):
    """one q of every orbit of momenta k = 2 pi q / N under the 48 point operations"""
    q = np.array(list(itertools.product(range(N), repeat=3)), np.int64); pw = np.array([N * N, N, 1]); best = np.arange(N ** 3)
    for p, s in OPS:
        M = np.zeros((3, 4), np.int64)
        for j in range(3): M[j, p[j]] = s
        best = np.minimum(best, (q @ (M[:, :3] - M[:, 3:]) % N) @ pw)                         # q.(s R[p]) for R = (R0, R1, R2, -R0 - R1 - R2)
    return q[np.unique(best)]

def positive(rows, S):
    """proves P(k) + shift >= -error on the grid of momenta for the spin S; returns the error (operator norm)"""
    n = int(OFF[S][-1]); X = {}; B = np.zeros((n, n))                                       # B: sums of absolute values, for the rounding errors
    for a, b, R, Z in rows:
        if not Z[S].any(): continue
        d = math.sqrt(sum((sum(v[j] for v in SETS[b]) / len(SETS[b]) + R[j] - sum(v[j] for v in SETS[a]) / len(SETS[a])) ** 2 for j in range(4)) / 2); assert d < 2 * (N - RADIUS) + 1e-12
        f = 1 / (weight(d) * 48 * 2.0 ** PZ)
        for g, im in zip(OPS, IMAGES):
            (a1, Ra, pa), (b1, Rb, pb) = im[a], im[b]; R1 = tuple((g[1] * R[g[0][j]] + Rb[j] - Ra[j]) // 2 for j in range(3))
            z = f * (action(len(SETS[a]), S, pa) @ Z[S] @ action(len(SETS[b]), S, pb).T); o = (slice(OFF[S][a1], OFF[S][a1 + 1]), slice(OFF[S][b1], OFF[S][b1 + 1])); X.setdefault(R1, np.zeros((n, n)))[o] += z; B[o] += abs(z)
    half = sorted({max(R, tuple(-x for x in R)) for R in X}); U, V = np.zeros((len(half), n * n)), np.zeros((len(half), n * n)); zero = np.zeros((n, n)); G = np.zeros((n, n))
    for i, R in enumerate(half): H = X.get(R, zero) + (X.get(tuple(-x for x in R), zero).T if any(R) else 0); U[i] = ((H + H.T) / 2).ravel(); V[i] = ((H - H.T) / 2).ravel()          # Hermitian part of sum_R X_R e^{ikR}
    for a, t in enumerate(SETS):
        if mult(len(t), S): o = slice(OFF[S][a], OFF[S][a + 1]); G[o, o] = np.linalg.inv(GRAM[len(t), S].astype(float)) * float(SHIFT[len(t)]) * (2 * S + 1)
    bound = np.linalg.norm(B + B.T) + np.linalg.norm(G); half = np.array(half); worst = 0.0
    for i in range(0, len(STARS), 16):
        ph = (2 * math.pi / N) * ((STARS[i:i + 16] @ half.T) % N); A = ((np.cos(ph) @ U) + 1j * (np.sin(ph) @ V)).reshape(-1, n, n) + G
        L = np.linalg.cholesky(A); D = A - L @ np.conj(np.swapaxes(L, 1, 2)); worst = max(worst, float((np.linalg.norm(D, axis=(1, 2)) + 1e-12 * np.linalg.norm(L, axis=(1, 2)) ** 2).max()))      # LinAlgError if not positive
    return worst + 1e-12 * bound                                                             # entries: relative error < 1e-13 of the sums of absolute values


# ------------------------------------------------------------------ data
PAIRS = (1, 3); FOUR = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))]                                    # squared lengths of the pairs (unit: bond), four-site sets
N, RADIUS = 96, 94                                                       # grid of momenta, support of the weight function
PZ, PF = 38, 40
SHIFT = {1: Fraction("3.8e-8"), 2: Fraction("3.8e-8"), 3: Fraction("3.8e-8"), 4: Fraction("3.8e-8")}
WAVES = [((0, 0, 1), 32, [5481997, -10201268, 15572487, 5479316, -15893661, 10411664, -15677608, -10439114, -5371219, -5496451, 10270131, 15935565], [0, 2291309, -3497739, 171429, 0, 0, 2611719, -583843, 1206430, -307408, -1710892, 891251]),
         ((0, 0, 1), 32, [-5880850, -11005368, 16799965, -5880030, 17050034, -11169184, 16664547, -11142239, -5794597, -5866663, -10916658, 17008902], [0, 1824117, -2784560, 98200, 0, 0, -3605069, 544105, 960443, 286484, 2361619, -830589]),
         ((0, 0, 1), 32, [-7714588, -14211244, 21693814, 7693990, 22366493, -14651904, -21559497, 14547819, -7482570, 7659785, 14123255, -22207604], [0, 3190622, -4870563, -563381, 0, 0, 5953830, -707448, 1679941, -372489, -3900252, 1079937]),
         ((0, 0, 1), 32, [232695238797, 233406970687, 233406970687, 230766479105, 232695238797, 232695238797, 232165228162, 233168518376, 233406970687, 233168518376, 232165228162, 233168518376], [0, -4346277034, -4346277034, 29898265502, 0, 0, -15696528005, -11408160590, -4346277034, -11408160590, -15696528005, -11408160590]),
         ((0, 1, 1), 32, [434846111717, 434846111717, 436828344867, 432752208834, 436828344867, 434846111717, 435536953559, 432752208834, 434846111717, 432752208834, 432752208834, 435536953559], [0, 0, -8284842498, 42622372354, 8284842498, 0, 34571716462, 42622372354, 0, -42622372354, -42622372354, -34571716462]),
         ((0, 1, 2), 32, [-10946019, -10478105, -9866941, 10937384, -10634041, -10946019, 10153018, 10693957, -10478105, 10594718, 10271176, 10765449], [0, 2206033, 4358866, 434695, -2249248, 0, -3880486, 544584, 2206033, -1552168, -3783950, 679213]),
         ((0, 1, 2), 32, [7963326, -8825053, -16985481, -7960956, 17066762, 7963326, -16422274, 8205454, -8825053, 7318321, -7280623, 17224491], [0, -1851743, 4184543, 194264, 1052041, 0, 4763404, -3739126, -1851743, -5268084, 3226002, -3055127]),
         ((0, 1, 2), 32, [-12263714, 12221187, -10141429, 12076282, 11988410, -12263714, -11572097, -12335487, 12221188, -11707796, 10339655, 11833892], [0, -2610912, 6106191, -2135904, -1105130, 0, 3321123, 2002500, -2610912, 4370557, -6594711, -305272]),
         ((0, 1, 2), 32, [5361654, -5186405, 21197577, 5318207, -22234633, 5361654, -21807479, -5266277, -5186405, -5355798, 5174059, 22838883], [0, 1338095, -9088144, 681180, -5432381, 0, 6951516, -977550, 1338095, 68633, -1405861, 3212028]),
         ((0, 1, 2), 32, [16786567, -15800314, -6697077, 16065720, 7844510, 16786567, 6059009, -15405223, -15800314, -14193412, 12980513, -6872620], [0, 3115599, 2671565, -4866361, 1827306, 0, -5306957, 4694253, 3115598, 7609464, -10644016, 2180637]),
         ((0, 1, 2), 32, [10533531, 10336943, -20104713, 10500369, -20994592, 10533532, -20450225, 10469559, 10336943, 10370465, 10020689, -21241981], [0, -1741563, 6865427, 835189, -3434863, 0, 5861694, 523222, -1741563, -1529342, -3246703, -334383]),
         ((0, 1, 2), 32, [-14137865, -13571169, 25360351, 14130719, 27437867, -14137866, -26066607, 13873466, -13571168, 13743721, 13227084, -27877878], [0, 2964518, -11756042, 449462, 6108377, 0, 10520494, 701363, 2964518, -2018693, -4992344, -2043487]),
         ((0, 1, 2), 32, [4480516641, 4523664274, 4548695632, 4364883316, 4536800230, 4480516641, 4537398435, 4518841708, 4523664274, 4475857461, 4419652146, 4515470669], [0, -83058221, -173896853, 1011347124, 90177624, 0, 51997801, 224737083, -83058221, -661163461, -736005621, -575670656]),
         ((0, 1, 2), 32, [-14909351, -14840028, 0, 13791224, 0, 14909351, 0, 14090820, 14840028, -14847220, -14909286, 0], [0, 2458668, 0, 5664881, 0, 0, 0, 5265005, -2458667, -2414856, 44005, 0]),
         ((0, 1, 2), 32, [17160906, 16934209, 0, 16242042, 0, -17160906, 0, 16275502, -16934209, -17146881, -17125797, 0], [0, -3868310, 0, 5540107, 0, 0, 0, 6069536, 3868310, -2777719, 1097169, 0]),
         ((0, 1, 2), 32, [18418664, -18114977, 0, 18357892, 0, -18418664, 0, -18341762, 18114977, 18168450, -17532589, 0], [0, 3018414, 0, 1494991, 0, 0, 0, -918137, -3018414, -2677805, 5644069, 0]),
         ((0, 1, 2), 32, [-24233972, 23206910, 0, 24227383, 0, 24233972, 0, -23769211, -23206910, 23547476, -22599434, 0], [0, -5278778, 0, 565090, 0, 0, 0, -1204485, 5278778, -3455802, 8749343, 0])]
DATA = r'''
0|R7aWGe%X6%YdhWMpMDLDv8O0|RAbWSx<4761bSWn^VRc^v=%0|RAcV*_d%00095WMpK!0c=+t0|I1ZWs^BR00095WMyP}9;*NV0|I1YWNqp$TL1$BWMgK~85sZo0|I7ZWSRP40009TWMpKF*@K!N0~%ywWPeWv*8c+<Wn^SZTq*ni0~%#xWIrS;>huE%WMpLm+fjo5
0|{hgWHg^QAOHgiWMyP^X>9-i0|{khW2k#00009CWn^Tvx=9=W0|{kgWGT@b0009HWMpIj000000}f<lV-H|i>i+`{WMyN=B@^ub0}f?mWB>pF0009HWn^RVuas=-0|jJcWe+mJ>i+`;WMpJjhv**w0|jJdWLQ0c00098WMgG9JhK1)0|jJbW|CLJ|NjFXWMpIj00000
10G~#WAE~$|NjFXWMgCi0000010H2$WJ%w10009XWn^Qc3jhEA10H2#Wc{(q9smP4WMpKMlPVMfeWav90DYvSLI49eWMpLu%R~SG0KicI0KHK&0009xWMpGFGD-jciv-~Q|F_yH0RRIyWMyN#cA5YGs~!IS|FI<20RRIyWn^TO!JYa4h|OR3|A@_B_x}SpWn^Q`+UI)z
4AlvI|5q><WB~(1WMpIp<IorZUNn;62xezm)b;~IWMgEHXLhjv33Q^1|Kv7c?*9WrWMgGk+${nC-X(_x0JJSC`~L$&Wn^S!ztIB#Vka&7{}LK}0{{a<Wn^O*;64NZCu(Z`|Ad9{{{I6*WnyH8-|_+gIvZgB|1u0?{r>|)Wn*MQai}-}V{tA)01EIEmi_}nWn*J6Bgp~)
5`Y{3|CJ)K{r>|;WMpK>S1O7ClGAi}{>WD<iU0#gWMpHF^2GlCT9NJj|K5jy0ssR?WMgEc^KJkDrX&ac|D^M70009=Wn^R^@sj=jR4r`*0R8<@1ONj^Wn^QB9zp^DdV#$B|NG;n1ONj^Wn*Nrh5fhxXj4_`|71(NjQ;~gWMpJ6H3Lfklk37Y|1LEHO8^5!WMyRF=h*)L
c0rT;|KF(F0{{a>Wn^TN1Cap$9aKgA{|n8?0{{a>Wn*Oj?*Bdj*Hf34|CoQ9&Hn>TV`XIR{9=g!!z8^Q`ytu(zyt$KV`OBcN-h8YtigQ!|Dyv;1ONjmWMpK%cHiRvzINZ@|GswL;{O9FWMpNCMVkNryD2yS|55ZX0{{alWn^To1m?c~t_0@3|D-4>uK)uwWMpIo7e`0{
r3T$T0hBETjs62NWMpGBa7nZOB}ed!{}r@h?f(NZWMyNWcO(7(U&>?z0BNT30009rWMgCm<PHD-tVQ?&051P~{r>|pWMgH*p+*1yjM2ja03Iin{r>|tWMpKK7eFZi^5V9o{xdJ{JpcnXWMpGdTDb!NnM}p}|Ir~5|NjFvWMyOYV)z39gpOGJ|EW=U|NjFvWMgEw)MW$!
Ld9DA|G=Iv0RRIwWMgFj6NsAsgzAwn|3A_&c>n`cWMpIqJHO5U2Rpyb{{R30000L&zs>&u000000000002&%(WMnh5lr8|4V#R_4o5Pf|02&%(Wn@c2Dfa(O=o$V0#OJ*J{~8))V`Lu5Q2GDW8glgh78@-A02&fxWMmU6Y+L}v{T0^;qC13&0U8oyWMllHv-ST{(;)u;
AM~C6{~8ixWn+4Zwe<gZg+^ro<~#TT02&fyWMp9+iS+-l{Qv&{Cj^uJ{~8iyWMhM84Ceo=+$L=NahOB}02&fyV`P&*e)j*e&G!HQ;8e8!{~8HoWM#h2VE_Lw0!HEgLM0;o{~8HoWMp45WdH!wdE)>7;{#~`02&EoWn|+awg3MsIk)-$X=6qJ02&EpWMppt_W%DQ>;47+
+#{9%02&EnWo5~7f&c*aWDWrUb#~(a{~8EnWn}VGbpQW@P|xH4NDWH;{~8EnWMqfcQ~&^pPxk-+aCBV&02&BoWMpVM`~Uw2KE?(BDQ%Ph02&BmW@KX0c>n-kDir|$Zt3p-{~8=*V`N|Gj{g5XPPpX%YrF6K{~8=*WMpF*&;S72(pU8VP^IJo02&-+V`TVm{{R0s_d5pw
6p54o02&-)WMq%MivR%1`C|b9aN*<s{~9G^WMoy-XaE4QQuPY}#Z%=102(D^WMg5fj{pFm<(~iln4seS{~9G@WMr!O=l=ibP&oYmS-OD#{~9G@Wn=|&!T<lBO(XgLb_YcO02(D@Wn*fsX8-{7ETaGbywKqP{~9D@WMnH`Di8o>i?bU0uGV;+{u(4?WMfMNPyYYUwX+HU
Ya{{y02(A@Wn`6nHU9qv^r!;>$8G=r{~9D^WMtymH2(ia(MACP5sm!+{~9D^WMjGUCjbA;+5rCl9%}yo{~9D>Wn>p_^Zx%a=R5%bQ-}Zn02(A?WMuP8d+Gne5NuTdo}(t*{~9D?WM#C8>-hf*XCMFoo5<<|02(A?Wn+yi{{H`==w<x>fyn~^02(1=WMta#90vd%{o=Cy
xOW0i{~94=Wn>PuCIA0w)At4dNTC1#02(1>WMqIB8vp;wrR@Fx2^atW{~94>V`Qh4k^lccU3mZi2<-m<{~94<WMm{a&HMi-)hqx2kf!Sa02&}<WMs8iK>z?ai!BTQ7|qxM02&}<Wn>lZ{r~^}HT(bnD+mDq02&}<Wn+S0v;Y8GQn&yAn-<~!{~91;Wn|@Y^Zx(Pki_}_
Q#G9b{~91;W@Gm-YXAUafsX(H`qJ(H{~82jWMo)10{{R300000okF`202%~jWM!Gt0{i~}00000sdiNV{~82jWn@6MJ@fx=ccFU$cPiBa02&QsWMrTxZ}$HH00000|Ge7m{~8TsWn>~k?*0ErF9iSqVcY`%02&ZvWMt(V;{X4WqbmUb`2y1a{~8cvWMcvn{r~^#W(fcQ
MH~PC02&ZvWn-y&dH?{V_O<{2Kzi-}{~8cvV`Pe6_W%FN`3wL6>zP~t02&ZwWMj=)h5!I3&XoWFa~k3Q{~8cwV`Mjvz5oBk(9QY()s{s702(-CWMlvU0000{<GOADuN*~@{{R300065?l=lCtOO*Ei8aQNRV*mgE004$IX#fCv$(H~B000000C58N|Nn6U`2YVJIAmpH
Ot=96085$J1ptDBF9HB2C9wkl#HRoM|ND&p|Nj~|WMyN?N+tjRn=F<T0Qqgz8UQUmcE<nIc@Y2rc;*rS02(-CV`Q=y|NsA?<o5so2GHUD|9z0j|Nlt39{>RO)bIcQ8aQNQWi$Zw|NmYw2LS-&Vjlnh4879-|EBF8000O1@c;iBIAvpG!H^*U0PAWq<^Pc6Aw&Qr4lC#X
@crZe|BBoV000_8WMpKUD=#$wGIv5h002{H@B(HT1$O-vC>wVGb=+h4{~AMNWMlII>i_>=iaP)Rm;~kk068il001Qa|Ns9sjsO4v8bf4dWS9qS|NmJ0#{d8RpEUpf(2^Db01DFu008JK0000QLu6%RK;&8f|9obf|NqClLjL~`a^V30KNki70If6t000_8WMgDUldl8-
&GQle|H3#e001NqY5)M~@Uj2@M_(}e{~AMNV`TyXS^xk6<tP9EG>MV`07Z&m|NqEq0ssI6f^7f*8bf7dWU3QA|NlvbQvd)Rh>-vPi>7M;0F9vk|Nr5-0000QLuF)RhU-KB{{o{+005kp)Bpc<&^-VE?z#W}|J%3#000_8WnyH$q6Po}cS~dc|6nt}|Nk5Bh5!I;&Hw-Z
_k#fd02)JOV`MK)3jY5!U@R^GW=CBH0OkA6%m0g02><{neV+gS8bf7cWB;w}|Nm;=ZvX%1o+<zTRwo|-0ORHV|Nr~C0000QLt|uQ-hn^=|7mA|0RTujJ^}zH$U^=9OUKRs|8vRw|Nk08V`OC%7Z?BkL$y}`07wI{0RWG~K>q*M{>}gYl2ZHs{~AMMWn>o{3H|@x9D^1B
YMzl50K;&#{QtbNS^xkE+XDaq8bxGeWW=HG833)@aDV>1l-xrBqa4-k|LEyqzW+W=^g{p|MPy}UDl}RD{}Y+A|NlkpPX7OcVl@E($a4Pw|EY}s|Nk0AWMgE(avJ~tIp;P0|NceL0RU@Oq5uCbOGy9#6~npz{~ASQWMrSOYXAQV-}eCkul(x$|A6BH002Pz`TzfiM+E=?
8bxJeWcR|P{{P(>B?tg$f2QyM?R7Ku|A@89|No?vGXMY@MPp=SHN4~i0KIO9|Np{DR{#K3K4$;`e8!0X|0tjZ000_AV`XG*77_mc7;CNE|E7g>?f{m#8XEr)6D2?ZnJ|m}{~9V}WMlvU0002F$|Pz42+n5|00_=!6ad^xW(fdCYBTNs8Y*ODW&7m?003X0u>b%vtM>o@
mnFOY|2oj`|Nnw3@c;iBDr9A3u&Dt604`4A6aYvg4H*F6pj^uT!sihH02Ue(000^)Wn^Tg2HpSvQ;R3%|6DPX=KnGxqCWsY0uulLjhzwz02(S~V`KmT0000??~wlgW}oBz|7M@#{r?gz0002nrT_o`8Y*LCWK|ss006w+8UOzdw&wr;)|3SR06GWp|Np>G9{>OvDr042
0000004tj<;QtUhlnek6I+P3mge3<60Qt1>|Nj~^WMpJ`UP34UFP|Pu09pkB&jN#LIY0ef7`15tc**1i02(x8WMhG!?*sryn3@0o-Q#Zn0DtV#|Nn3+vH$-O{4o3f8Z=~OWK@<=|NkgtrvLviHgy00_;wrt0HBTq002Z80000QG-PFBmQ3dV|IcJ~003(b%m4u3-~Ipp
MfLyx|KzFw000^^WMyN07AF4xdcgP1|IPAw@&7MhyE*{)bP)gm;9Z{o{~9!9WMqBkA^-mZO0@t0!eaLR|Bi*L002K>{{R0BzyJUL8Z>2OV$t{K|Nocjy8r*)rBna^Z6M44|2q2r|Np9}0000QG-YICc6!nM|J--4FaV@$KL!B2YPie){^JS&0Arz?|Nj~^Wn*L$ZDarc
sJDp#0E*ah|Nk5wGynja;{X5vUeW*n02(x9V`E_W3jhF(>=Xb0Y0{nl|FI+C0039F|NsA(cmV(a8Z={MWC%42|NkWG6aWA@WY7QrPVX82|2)pk|NlZL`~UwMG-G6C>((v*|CjFt000-P#{d8m)Exi+X9&*!|AkEZ|Nj~^V`XFy?9}}Kq`&wU0AAB67yxDCVfz0ta$5iZ
SwI8;02(x7Wn*L`G5`Q{H`4$B4D3$;00!Mi|Nqs}|Ns9ygaH5m8bD-YWnmgJ*Z(?mlS%+6I{!WWfUa`S0vJbbkpG}A-~|90KxAWNYg1PL|GY@a008fT`TqatZPow))1H$5|C}If000_5WMpMGOS%96M{`5}{{-<V0sve4dj9`<o%;X(^ydHn{~ADKWMnqKQ~m!mZTMOK
?!S$?0j}k<w*Lb>_iF%VL<O4v8bD=ZW$Rhp0082!%K!jlc;Em3l%}%(|97AP001f2|Ns9QKxJcOiO8`508)+8JOJg>XutpR@?i)7Qh-4K0Guqd|Nk05Wn^R0W)1)VlU6|i0JGVJ{{Ogj!vFuI#{K{Q@OuIP02)ALWMsn70002k<4XVlKg%iq{~V|W006uZ{{R1(XaWEL
8bD=YWg3*80066casU9}EeQbtZm6gJ{}^}v|NmIU0000QKx1QN!+h%i0H`n(003Q1`~LrU7~22<bQCuL0GA#6|Nk05V`FBN#nAu&7Y+gd010mo|NjYj$p8R@sWt!rf=2uQ{~ADJWM%3kG6MiVV;&a(?=vX+|E`?c7yx}!p#T4VNdy1@8arfUWP%V`4gl>Wbol>T$2qwF
Qi0P90C3+Q`v1}9PZIzdJ7i>IwOJbf|K%BT{{JbbXaE4`Due(3anU&d0Q)z}|Nk00WMyR5?hXI{uYVB#|HWP800413q5uC&mH+?%Af^8Q{~9}FWn=uSDE<HFU)eVRK0HL+|5c&J832hyjQ{^rrELHJ8arfTWF?>k006^DfdBtJ^#TC^*nsT*|DWIf|Nj%t|Ns9QJ7r{K
p!g2||A9_R004wBng9RKKcN5s6O{r00D+|a|Nk00Wn^QIs!09+v?#~T|I;mo9{_Fdb>{yOyN&<<BJpeh02(`GV`QYHVE_L~XsrMMJ$Eqw|7P6U004n(`~UwdAOrva8arZTWQ1b-|Nn*VOaK7hykh_V5Vf@c043S}|NmF6|Ns9QJ7Z*IRr)pr04zgU0010JVgLWC8khh8
sRSPd0B%LG|Nk00V`OErWKRG9^6ESQ0CUUx|NqS%0ssJ0h>-vP^LPRP02(`EWn^_VGyeZS;Y;@a8ti#C0Ew6((f<GvQ~&_>tPB7E8arcUW4Hbt0091`#sC0CHTeJkaPNQs0D2Gq|Nq<^0000QI%H&IQunb90J_yL{{M1V<gNerWV9IojKVzm|5WK{5C9rFWMpNIjS2t&
cIHC=|6|#o{{Kp6{{R5()&BqgO6C9m{~9`EWMlk$5&!@8(`x_!1CM<G0Dy7J|Nn%7O#lFiz_tJX8aiZUWOMHt|Nrb5fd2oc=2`&&MDKe4{|SWv002^w{{R0PI%H*IKUQ4*|7CLB5&&U)!~g%bq6HTKw%B|B|5UGj000^~WMgGP#})tpUk{4^|80nx0022+O#lCf&;S4b
m9YQ+{~9`FWMmq>2mk-X$L|0DPrDNT|KXib001sz0ssKL#{K{Q8aicUV}X){{r}KZ0`vcsA`txlh&|is|A#Mq|NjdfegFU(I%Q*IG?`@o|6p;2000L7TL1r;cB=pYm(%<I|0|aR000^~Vr6C2{}})PXAd<10KMYP|NmRgN&o=pQ~&?}=-L1O{~9`DWMuHCf&c)Km?{7O
X=42U|129L002dbh5!F$4h8@K8aiWSWsj!>1OSY|UjP94DVhKO0XK3008;WF1^|a&#Q*;qI%8#IqOG|8|Ajz^`2TP8)h__k*ZtQ2ynko_0QPkY000^~V`XJh84Lgb=_k_w0QH02006RRiU0rCzyAOKj@bYI{~9@DWMr*<3l9L&a#R2R>imzU|MHM-7yuoM4Eq0-0!|YE
8aZTSW1$ij|No5`fB*k9#&7@t7(dPb|Ea|~007<#%K!fwIb>yIjUOHV|E2_s{{MwQF#rHADjxs<S&shy|661J|Nj~}WMyN0>oooUdDrMS04ULW+y93MSsDPJG>ZTK1T1X;02(=EWMrJX1pogSw=@9&tKqo*|NLH~006H;0ssJGzy1IJ8aZWTWA9Q{{r@N%6VCr+E-D`Y
=YZtq|E!CR|NlnlYybcnIb~yHL@{mu|Ia19|NjQ{Apii-<HG;|+oAja|B3?y000^}V`OCi8M6QY8#P)005j6E|Nk9_fB*pIc$5GC+{6I@02(=CWM%owvH$=$JYoO<FCN4H|A2>E007=flmGvg>j3}&8aZQSWE&(S0RXFu#kc<w-{rvplr_3h{#WAuYXD-{`}zMGP-A3e
KSk@<|A_SNMF6vCjw}5@GM?iCAu+6c|A-DD1ppdQV`OBgF)0845aGoC|KuZ!|NowLn*adOXo&y+u2XUV02)wZWo7TessI2bM~wgfXd6ZX0M3p*{{NKP`v3pbF8}}l8c<_pWbT2(0070{hsXcki&;ScICdZL|4R5u005;+rT_mLP-J9fei!Kg04hd*004{|(f|MD0k!}C
KluRw0M?cN|Nk0LWMpI{yQTvG+N?s$0cf7?BmP?$2}uBIZ%lvyovxgO{~AzaWn-Yq`2YW$%(wpk$)|<^0Kffi0024b{{R1GJplj!8c<|qWK6~H|NpDH{r>-w*j51muR%Qk0Cz(F|Noa70RR9RP-J6eo1UEj07|sZ003vgzW@InypR9?;H>`t|Kza%000_LVq|3`mh1ok
`oIwY0Ms7({{M4G;s5{<r%3<+mA?G{{~AzYWM)SY)Bpf5d+-1M;yfDv|Fcib0093NNdN#r_x%6=8c<?oWeMW%0sta>W)uJ(Qe_?hRmW@c|Nmi>|Nqhd0{{RTQDkIfYb1sK|4s$VssZz+{6PLc#_>u3QjP{}0DQp#n*SP6WMpFxN*DtGWE}zK|IHKqApkE?Wy=4;)s6rE
C_)7Q02)zbWn^{I4*&qNLFxYgh=f=H09Xu2005Dx{r~^kmjVC)8c}3rV}6_1|NnrrU;qH)(9-|^nkviy0Gby5|Nk&X0ssISQDkFeHtxXy0MN590RU+tyZ-+_wABCr8#(*`{}HwT000_MVr69eP{05HjAnHI|By+~|NlhYR{#J~75o4H(#Ze-02)zaWMpv=8vXy@rWODH
qPK4W0GpKE{{KU;0{Z{ur40Z88c}0pWf}cb|NmIvng9O*T`vFtDJJs&|NH`z|NjD(YXATmQDbCdj#l0P0AZvA0004k3jhEz5BvZBIMO-*0CpAo|Nk0MV`XIK!LI=To`5^T{}0oQLjaM#3H1Mc(?I|LT?DlM{~A$aWn+!s+yVf<s{a@O7w+}m|3}zrGyqAZjsO43WCZ{K
8ct+nWB>pF000XoY8?OzCu$u4v`5E(03*Nz_WvWm1or<LPGn?diK7Al01-ew|NqSX8Ug^L^Z)+;hYtV$|Nl(@000_JWMyPnE&%`l@Bt?P03f8e|NkBF1^)k(W&i*G!NC6i{~AtYV`M|#0000vPv!srKn}zI|2a+=002l^|NsB{`Tzg`8ct$mWU1-=|Nmr>^Zx%jw)_A8
0C7|R0F}xA|Nq9O0000QPGe+by_6OJ0ECq$0RW&0MgRcG{$Bt9b;<Sq|M;H}0stCLV`XFj00000YnE#+0Be?OE&z7Z%qai_ECB!j1S|mn02)qXWo2oP{{R2hjMe}E6CGpz|9^yp007Di|Ns9cSO5S38cSqkWO?I0007tFH$ebid6q^1#X<NA0q7b7?EfAq4($ILOJrnY
3gr9${{-Wa0RVl}SpWZ;QSko%H&y@u001!m|Nk0GWMyOk00000000000JBUc0RT<2+5Z1WRR910a#jET{~AkVWn%yU0000000000r8LX{09(s5|Nn0@0000Xng9R)8cSqjWE%zq006I|bN~PXQ=b3-NK+#K0O~vc|Nrsf0000QOJihY0000000000001m5_W%FX(Fp(m
i|Kp+|LQCV0RS3HV`OCj00000000000L>@G|Nk@CIsgD>QUCw|G+Y1w{~9P{WMsl><p2Nx000000000000000002rvd;I^GVP69P8YpCBWxz_0|Nj600000000000000000N=$X006z^+W-F=C}d<~vsM@a00000000000000000000#)c0A0KzBY|Nj~&WMyO|GE4pc
2(p9^0E&7J0swSjSQY@ncYXi=X%v0{02(M{WnyaC3IG6-aiRbKu!=ST00U+}|NpMG{{R0U-~a#r8YpCCW6}I*{{QF%bNK(!O{y;dTAyOo{{wk#002Sy2LJ#XC}m@0;9Nle|II9T007B1LjV8l&$9pki(vcz{|vMP000^&Wn*KE#TNhogy^3C|G8s|006R+Y5)JjXaE2I
t=Iqm{~A<eWMoV-Xa4^!zi0mcEx%{}|9e_`)&FRyhU@>BS9ufwXsCwk|Cm>K6aWAK0001uUEKKp1Wa-K{{&2N{Qm?@as2-TOmY1GUR?zM02)+eWn_aN6aoP1=NbY4O#~tW0G4ds|NsBH&;S3PP#ypP!p_tg0L%J)8332ejTr#OJOBUxnH&QE0JL!d003=pX#fCE0%QOH
dDUqE02)+fV`Lb_8UX<K{|*5F`2P+80J`R)^Z$<z{{R0CTuuxCj}QL;{|#JD3;+NC0001)_%r|jTA%;_|J(dF003H_|NsBn{5Ajp6)*w-02)<fWMrLY4gdest>^y#)2-+J{{R30000FO;{X2z6XO5>7z}9(02mBu3jpttwG03=Kd=A))!3{5|JB&5|NoK>A_oAH4k8Bt
378)T02)<eWMnEf1pol5vM2xms<J2m000000089s-2eZ2PYD1390Vf(0EV#k|NjiH@&Eswz#ISo=>Hl30NgD5|NrR!8UO&?Ec^fefDHQo{|O0XWMrp84gdg*^PvC$xmg4N00|RhWMbn+|NsAjn>_#kH5vi{00|RhWMjdr1pokiN(le}?&1Le00{_WWn*&j0{{SHm|Fk<
L?Z(L00|LfWnyb@|Ns9Ci*^72V_O6O00|LfWMi$O0RRAF;TZq`r$qt)00|ppV`LSg2mk<9KaT(aihu+F00}2#WMkH4{r~?3a`6BE6!QH4{|P5!WMr66{{R0c=JEgk7J~o)00|{zWMkKG|Ns9jc;^5AaFhQ3{|O~yWMl8M|NsA*?)LxxP$2*S00|~!WMjP7|NsBVs0RQ5
!gBuq{|P2!WMuge0RR9Z3<m%J1UUcz00|~zWMn&z{{R0osPX^*Lr(wz00|;wWMczN0001n%nASi^@;xf{|O>wWMnB60001VJqrK;{0sm900|;wV`RqN|Ns93O#lD@$tnN<00|;vWMrrA{{R1LJ?{Vig4O^3{|O&tWMkvx{{R1EaR&eZ1b6=b{|OIdWMba{0002?0RR91
>Hh!!{|OIdWMgZd0ssKpBLDyZ)EWT*00|FeV`DxC0000>5C8xG^Y;J${|OmnWMc;Y0ssIfz4rhAvCsei{|OmnV`E<n|Ns9__45D!0CoTX00}r`WMf!M1ONalUfcix6-u)I|D@jI{r^EH@&EtJWhDRr2{>eAWG|Kg002TT<^BILd>Q`#s*(i$|385L|Nk1w|Ns99IAmmE
Kyv^90B2+Z000Km`v3nwGywnrS1$kn009#K000R%WMyOHx&HtEFQNwk00&L@|Nmh4^8f$v{r~^}4Eg{6{|Pu`Wnw~T0002z#|{7hE4Ky!0L_!>|Nm1g0001V3jhEB2{>e9W7+Ee|No@V2LJ%6<M03f1BnL!0E@-{|Nqz@00009IAmjFVKo2%07GyJ006p>7XSc*rPKfa
#^C+`|JU{a000R%WMgFsa{vGT62Jfe05(Mc001G!0RRBf_W%F?Lj3>#{|Pu{WMi*=0001#z!?AlrFIbj0D500004UL|NsAhDF6Tf2{>hBVpFUD0068jlK=ov0j&T4H~{GW|E-4q|Nl>l|Ns99IAvpFBV7Ri0P?_n001^OE&u;Zy?6isIDG*C0H8zv|NjX%Wn*NafdBvi
s&N1R|99a6003B%0RR9a|NsC0=mP)%00}r_WMtey0002A@`wNcc=FKy|4H%D|NnSn0ssK9-1`6j2{>b9Wn^#w004d)1^@sZQ~v+|Yo-1F|55b+|Nra*00009IAdjGSD*j?|3hB>|Nrrm`~UylJ^ugyNdy1@09ph9000RsWMpG-4gUZCaj-T2|L)-{|Nnc>9RL3|sq6p$
&3qyN00}K*WMrWx{{R2n1=;`q{o%L&{}@UG0RWDU5&!^AFcSa(2`yx0V`Pf||Nlj_8~^~<RrUY>JPQK=07vit|Nn;o00009Eo5V3<N^Qy0H!?*008L?|NsA;7ybYLpVR;U|GE?a000RsWMgE^HUIzs4oM3D0Duui004t0#{d6M|NZ~}yygG^00}K*V`bxN|Ns9g%l`lW
H`e_B|CDeC002_`|Ns9q{Qv*|2`y!0V=AHm008;7VE_OwI)?xNPRj=W|L!>d|NkTl|Ns99EoEe4z}5f%|12m5002R}0{{SN?g9V+r1by)|Cbj4000RsWn*K5RR90~8whm(00o8S{{LP>tpETYn*jg-zYqWa{|PN+V`M|)0001Z-unOlX-x$H07~Ko0095`|NsAq{Qv*|
2`yt}WVh1*0052<vH$=U63PGnS^~8H|DAFI001q+`v3n4En{S5RxSVl01eIj|Njb4{r~?1Lj?c;PvQUn|KSY)000RsV`XG6N&o-<sHX)005Q(||NoLG{r~?@>Hq)##s>fZ00~26WMjTl=l}nH;P3wbv_lE|{{yd(1OP>+m;e7P$NT^P2}5LLWSk%c00047Bme+7Ql$U@
62wpc|MtZN000ER|Ns99Lu6xPyXW!$|E4+&|Nn`D3jhFCY5)NMqiX;F0K82Z000R?WMgGu)c*hf|N8*|0MU*P008dT^#A`p1poj563hSp{|Q57WMfPI1ONc4u>Jr4&1(bz0JCuX|Nk52|NsBS>i_@$2}5OKW0A!G008nM0{{RaasvPWOUwQL|4sG(|NqhO|Ns99LuF%P
CrbbS|K`;H|No!S1ONc-GXMYpH}wDi|Hk<L|NjX;WMpI7PU!#tk_#&T|Fv8&`~TJHUjzUPF_{1VTaNqx{|P^2WMm`h`v3nS9vA=s@ujf<01T{K|NlMt1pokxz5oCJ2|r|FWweI?006?+?En8@r1by)WsnR20Fnp*003|A|Ns99KV)NLH8ubM0CutX|Nr<?6#xL(@BRP(
_4fb&|DpE&|NjX;WMgFiGVlNYg63QR08XeQ001IQd;kC2paK8@^e+Jb00}>2V`a^W+5i7^n8N)3UZ5oZ|J=@`0swpF|Ns9b^8Nq+2|s0IV+ryE001hc{Qv(BIs5<rV|xSu0CDL5|Njv1|Ns99KV@WM=XL-90N7~o|Nkp=0{{T=g8={l!o&an|Ec}||NjX;WnyIVEdT%j
Yzq1R|MqqS005$$2mk<Z_5c6>hw}gb{|P^3V`J@f6#xLg8$tj7fezpQ|J9nl001?r|NsA1p925@2|s0HWJ2%(004WL@c;h=I{E+qDHII=0D|)W|Nn5>|Ns99KVxKMw0RQ%0Q@QL|NpU$^Z)>jNC*G_3O^YD0BT_X000R;V`OE>#sL5TI8gil|MI5*007c$|Ns9m_W%F?
m-hev{|P^1Wn{C(0000ReEt9b8Z-U>|JRWL000p3|Ns95_5c6>2|r_FWuGMe|NqA{>Hq)I?g9V+F=7({02u}V000u?|Ns99M`UDUFq+E$|G>2j0067p;Q#=P`%?e^Rpb2s{~#3c|NjX`WMpLIGwlEWds*NB0A=hu|NjJ7A^-q{uKNG~&Ugg?00~EAWMY|I|NsB}GXVeq
VOjY9|KnT=005af00029+yDRn2}fjOV?D6`|No`;5dZ)u8ukDG-OK?10P6n#|NqAa00009M`UAU%>?cL|K)VP004bBI{*KO;0gc$t9|tU|Jjra000R`WMgGCmH+?%5~2tI0H$g9|NmT2{Qv)I7XSbNmi7Pt{|QHBWMi(J0ssI_n*IO(Y{&or0H93$|NkIY0001izyJUL
2}fmQVhMu+003Va{r~@!lm-9*@KO2y|JG#y003;T|Ns99M`dGU%%UX#078yB0|37wOa1>exyk?l(M1FR02m7V|NjX`Wn*OaZT<iM&ieuY0Lt|J|NqEW1polF4FCWDHvj+t00~E9WMhVd<^TWi^8)|?9!(qp02_Mm{{J|1=KufGVgLXD2}fgOWVG}!002S8<^TW;I&=H~
R3_jA0NojD004<|{r~?7M`L7V#l`&p|MQ6q000Lq`2YXe9|QmZ8bJU608#h<|NjX`V`XE6NcR8#%cS!E|BO`j|Npot4FCXun*aa+6T|=i{|QH9Wn@V3`~UwFmIwd<Xm|bp|K^AO|Nmw#0002W@c;k+2}WdOV+vXG|Nps%9{>P~V#WXfZ_|qZ{~53T|Nqlt@&Eq`Mr34U
mtf}q|Mt}5004)PF8}}FgDwC7l+ybD|IBj*000R_WMgA0mHz+#Z&wNc0K0qj|NoAy0{{SK@Bjb*s1N`E00~B9V`K|%?f?HEXTtyhKvPuz|H<U+|No63^#A{Nv<m<L2}WdNWq;uT006Kj4FCY)`}6<*sSy7E|Ais|002wx|Ns99MrCAUUm^nl0N+6R|NmsZ1pokUi~Rrp
$5;RW0CmIv|NjX_Wn^L}CIJ8dd(Qv=|MSEI0079e^Z)<vaR2}S&7}YT{|QEAV`G#uAOHZH-ZujP6kkyN|1w#^005XV1ONcW4E+E92}WgOWTj#M|NlOe0{{R3f&c&iR#XB204f0h002w|00009Mq*@TABO+`|Fg{i001+i82|txr{e$rY6t)T0L=>k000R_V`O8Bx&HtE
WG5H^0O7{@|No*l0{{RL9033Tr27B={|QE8WMsN?4*&q8Roegmmfi{g0L{av|NnfI`~Uy4DFgrj2}WaNWdms5|NmDKD*yk$d4vK0>y706|0pv8006|`|Ns99Mq_1T;92|s|6+Ig|Np!$`~UxjQwjh8nX&)?0CVI2|NjX_V`XId@B07$w2lz~0M@Ad|NofN{{R15Gynhq
Jp2Fu{|QE8V`X-J|Ns9TRQCV>5sCl+0H)CQ|Njvi0000``2YX^2}NXNV=>X<|NozqDgXdSh_(O#j|^u2|0rJm|NmFN^8fz{MPy`TgSztn|7x$70075XhyVXFR09A2fzJ8={{$)q000R^WMyO3QUd@0nMVEp|JKL-|Nm*t{Qv*X7XSbN#_|9E{|QB8WnxeN|NsAFO#=V`
$jbo$0DQ;$|NnR!0000s=l}oz2}NXMV-bV>|Nplv1^@uMJpKRwk#_$7{~^Nv|Nrzp00009MPy@SZkO!;|6c~o005+sIsgArMgRZ*E~@kY|A!C^000R^WMgIei2wipio*y1017nt|Nnnm{r~?d5C8xGi2?us00~89WMiJ#0ssI+=KBBtFcby=0343{|Nq)f0001g$^ZZV
2}NaOVv6ek0059?|Ns9I><0h<bM^E8|9fKq006J6|Ns99MP*}S_0b>z0LJ8D0ss>h8vg&~M6dt=x-A6&04f;!|NjX^Wn*MJV*mgDpGpG&05r@0|NnTc0{{T|1poj500;m800~86Wn>|y0RRB;@A?1#CZrAk0N9)D|Nqs~|NsAP_y7O@2}NUMW0Cdz|Nl|n8UO$;E${#T
ZOIG(09iKy002VJ|Ns99MPp=S!7~~F0NF7*008oF#sB|72l)U00h0g!|9|fT000R^V`OEg_xu0<o|p~*0K-uC|Njj`|NsAANB{r;#{>WX00~87Wn(}70RRBBL-YUtK>{lQ01K1I{{M{k^Z)-3IsgCw2}NUNWUM;l|No=}VE_MLbFcvb!u#3%|2j4W008{I|Ns99Ok-tZ
RZS2802TT>|No;#?*jm^y{P;D%DaC606<>+|NjY0V`XH)T=M__R%Gq}|LrD}|NqjJYXATO;Q9am9^L={{|QWEWMdU1{r~?C?(+ZtsT=+O|FyCh006%;0RRAK2LJ#62~1;TWE1t#|Nqs;*8l(^of-fCG`2+m0KYd1003hj^Z)+|Ok-qaEgS&=05szP002xp@&EtHD-Qqw
94r6;08PRF|NjY0WMyM20Q~>|aaRBU0LJzF|Nk>h|NsA!G5`PoG35XM{|QWFWn%C{{{R1X+2{ZN0$L6L05K{5|NmGv0001*2><{92~1>TWRFkz|Nk|X`Tzfcr2_x}bd>l1|J<|x|NrSv00009Ok`wZBzzD60B11T{{KV9AOQg1)Sv(VjJSXQ|9O>r000S0WMpJ|TpIuY
ZwbBq|JyLg0RSEJWB>oW<pcl#PEGs&{|QWDWn^fO^Z);g-~IppK)}TQ|9H(a0RY#j<p2NWj{pDw2~1*TWtE2i|Nr7k{r~?%75)GJb?*TH0RIjE006c1|Ns99Ok!qaCItWg|J{rK|Nn3Z{Qv)Cz5)OMZWRCk0QU9&|NjXpWMpHcVfFw2G4%TY05clI{{NRTlmGvm<>&wZ
alaw}00}B&WMtdE|NsA`Yw7?0G<snF{}=RX0RXIj69527suBPI2`Xe{VqwSs|Nl&k0{{T8lmq|(#5Dc?|Ie`h|Ns9b00009Dr9A2%?tnl066dq004GF1pokci|7CUEZYD7|CcKO000RpWMyIqn*aa*`Zx{%06|>w|NrhA0ssJn+yDRnJ?{Vi{|PE&V`Sgr|NsAx>-_)!
YE~cs0Nvp_004jJ|NsAoM*si-2`Xh|W0l$g007ayWB>rpOj7^=7xX^=|Nl4t|NkW5{{R08DrID1lBWOv|9I7p0034+#{U1C$ix5u)$9NO0D*`9|NjXpWn*JUVgCRBq>&8(00ijs|NmOj|NsAH0{{R3JrMu^00}B%WMotl0RR9V@U;K{32Vat|D-jk|NnG(0ssKH4Ez88
2`Xb`WzoL>|Nnw*`~Ux*mizzzrD+5J03z=H|Nkom00009Dr042u&Dq4|M*1&003oK{{R2<z5W0HJ>&oX|AY?!000RzWMpFi00000crWe&0Eo~L{{H{~00010v&jGdRkO(d{|Pi?WMt`~3IG7?ASwU=SQWDX02=s0|Nros1pojb_W%F?2{dG6Vvm#R|NsB9|Nj5izZC!g
_{04G0IN~}006iw82|tYG-PFCu=@W0|3VS~002w&3jhH5x$*!1<oW;q|3KOQ|NjXzWMyLW68ZoCa)1p006J{#|Nrc={r~?m*8l(iptb-1{|Pi@WMcpT0000`?f(D&uo3|P00000004U7|NsAb;s5{t2{dJ7VWhzR|NoiY0RR9ku>t@9T`K<n|4#M)|NrLo|Ns99G-YFA
=Mw+`0RQ6y007F01ONa?T>k(6GW!4j|0(zX|NjX<WMgCo;vWD2pYM17|LvU>1OO|&g!}*MmTmw5k;M4_{|P{3V`X!0_y7MG^&J2JPQ6Y4|KX0T002#h`v3p@;Q#;s2|#3HW9E1T002mJ_y7N%Mf3mvuMZml09_0L005#G|Ns99KxAZO+OH)50HF=O{QstnwE_SP^*I0k
Mh64{0FM{^|NjX<WMpHLy!!wDrIiBz{~qoG0RZ@8@c;j=A@u+Mx3LQV00}^3Vr4(;`2YVx7a0Hmok08l|H0<_|Ns4d00030&j0`a2|#6IWVI{*|Np#12><~5pZNd(v=9FO{{waa0082w|Ns99KxJcN`L*%?|G6kZ|NnaFwg3RiD$)P{@Z$Ra|MC_E000R<Wn^N_rvU%}
Z;1W>|EaD4006GV0RRAQAOHXW<L>|e{|P{4WMcxP{r~?4y7>S9^ne2Z0G(j{|Nnah0002G0{{R32|#6HWPAVr|Nj!q>Hq(_g9-ouSE33408Tmp002bo|Ns99Kx1QNQQznP|5}vl|Nj%10{{P_0s{d6u6*YI|6x}E000R<V`F9~@&5n+m16q;|M&|8002Ag{Qv)s2LJ#7
^Y;J${|P{2WMsv>0000rmGA%mhouhy06zcv|Np<y|Ns9W8~^|S2|#0HWjH$i|NkcN{{R0?js5@stNj1}|L+<A002n#|Ns99J7i>IuTa(h|73|5|NqN@%K-pfrF#GWJ9Ya1|0#C!|NjX)WMpJ0dg=fFnsns=0QR;o|NoPW761Uuf&Bmfn7#u500}!}WMVzV|NsB4e-;1$
zBTCo|MQao002`N0002w-~a#r2|HwEV{Nqo005*H4*&oh)bs!U*N^)D|NIO9002Jz|Ns99J7i^IDwqHN|B`hJ001G%_y7NPoels1LjeE)05$Ue|NjX)WMgCX@c;k+K7s=P0Cijd001`I0RRAVDgXcg?(zTs{|P%}V`R@j`v3o{y8r+G0G{su|G3f>0014x0002oV*mgD
2|HzEW3KW1|Np~M2LJ$>jrsrofnWgu0QXh^003vi|Ns99J7r{Ih(IO)0DY2B0{~~cNB#dQzTf}=Em8si02T55|NjX)Wn*J0qyGQ@m&5)4|EgaC007!w_y7MALjV8(gV6u~{|P%|WMkt@<NyDhQV9S6;R6@}0N#J@{{PE==KudnUH||92|HtCWJqu?000uL#sC1S-KG2g
pPRx20QhEW005pa{r~?7J7Z*J_IdpO{|@^K004E^|NsA14*&oEAyEJT04MPO|NjX)V`XC%M)?2#zJc-o{|0~g|Nk{l4gdfgng9R*zRUmr{|P%|Wn|d9{Qv*mwFdwIGr{=(|NTA$003+o0000m|NsC02|8qCV-KtC|Nr_9^8WuV;o<=RE^na!|AQU-|NjH7_y7M1I%H&I
XS?eE|2=!40002GU;qD;pcDWA%O?E)|H$tH000R(WMpE`?EnA(fFKkA06~N6|NkVs{Qv*bz5oCJ*DwG800}x|Wn;3(|NsA#Srz~Q^giwX|I^w2|Nk=t0000Y1ONa42|8qDVq4+=|Nk<d_5c6D0}ucJ&u0bz06otC|No0600009I%H#H2+H~Y|ARvW0038u|Ns9KOacG^
l)?Z20CR2s|NjX(Wn^RihWh{iGl2pC018I|008_0{Qv*SPyhe`e$fB_{|P!}WMVu=BLDzfd{6=aZ*V&P|3ZDn004*o0ssIzNB#f*2|8tCW7Aju|Nn%%0{{SDrUU>0)y(Yw|E4_v0086C|Ns99I$~sH$7cWl04V?h001-&761TD<mdnYKi&WT|4Ie`000R(V`O9Fd;b6b
J+>PF0JLiN|NoT50{{TGLjeE)>DmAP{|P!{WMrGp3jhF%cf$YwP6EjP|BhAt|NjN-`~UxqjspMy2|8nBW#szY|NlBKMgRXc`<MX$U3B36|113h0048$|Ns99I%8#HK!yDO|6cp@|NmzG1poj<*9QOqH@5%)072sa|NjX(V`XH11^xg3|2z-?0ODo+|NrWx`v3oiA^-pY
I|Tp$00}x{V`b1a|NsB({r3O=G^6_e|9=$x|Nkfj0001N{Qv*|2{~kBV?j^k|NoLr7XSYvS)Ty_RMMsY{~6`^|NlT2^#A_}Ib>vH_<rgC|Hb;%002Z5KmY&ImInX;wV3?>|BS^0000R&WMpEKGy(tsw0su;09@PU|No(E0{{Sd`2YX^1or>`{|Px{Wn=e?|Ns9}ju!v`
2zKTF{~tU6008+S0002}?f?J(2{~kCVy+wh|NpFd0{{TmQw#tAl1BXh|D_B7008Rq|Ns99Ib>sG1`_%I|L1r9|Np!^{Qv(&5E1|Y*3kd}0F-6_|NjX&Wn^O%EB*ifOT7dD0LhX4|Nnj|{r~^8MgRZ+(AWR}{|Px|WMZ(vAOHZL&q)ISs7q1(|2{g{002i%0ssKG=>7ly
2{~nBV|=&(007rw{{R1Qc?19eSNHG#|H(}N007y^|Ns99IbvmGH2(nr06sSR|NoH16953dGw1*Ri1Gjb{~!PW000R&V`O7K<^BKvdnFhE0D+M7|Nk_i0{{TdKmh;%pVt5X{|Px`WMs#982|t<#~=UzNY3T||HDb)|Nqyz{r~^Numb=92{~hAWzwnq|Nm~v4gdhUxcmSA
B8&h3|AATn007YW|Ns99Ib&sGsoews0Ag6^|Nl5}C;<R5-P->DY&G=%|5+&j000R&V`XIE?&JUewVXu%|2!Ri0sxUY|NQ@3BLn~dfY$&2{|QiIWMm2H<NyDomx2HQGVqrI06=b4{QvRHi~s<-0`C9+2~cBXW$V83|NrE1|Ns9f&V~Q~wP1As00*S`|NnS000009P-A3c
0#gA102Jx-|NmT#^#A{QiXH#}t2_Y!0F4L#|NjY4V`XF>*#H0kc%1(K|3G%`|NlVk2><|xEdT%j#@YY>{|QiIWn<%X|Ns9Ki~s-t1vCf%08hy0|NpG40000pZ~y=Q2~cBWW!S^{|Noh%8UO$Z9s~dYy<Y79|C_A<002k6|Ns99P-J9e^vojw0Cpyn{r?!c<N*L#V_pCM
aZd#R0Q(L5|NjY4WMpH*#tr}gBBYM~|Aj|t0RSQTf&c&M%76d=icEU|00~fJV`PnO_y7NG*z*7Xbp#0j0MSJH|Njrv|NsA3RR9102~c8WWrLsW|Nrn)@&ErL!p8ppUpYYm09otg|Nqu+00009P-0|eLcIR}|C<8;|No3@{Qv*XssaE2M-c!30LJkD|NjY4Vr6BES^xk4
CT9Ns|EoXz|NmjF0RR9Q5&!@IPxt@-{|PW;WMixRo&WzqLVo}MDUgc+0DT5S|Nrlz2LJ%e*y#WN2{2@2WShPe006{83;_W8*#rOoYb{Fv0Lq4c|NjKCdjJ3lFl1z6VQK&W|L~9m003Iv`v3n+g9QKpT{Qpz0D$5D|NjXvWMyMsa`^xMcLD7G|L@@(000560000ax&QzF
mQnx!00}T;V`B=30002nLID5(tbYgq0FB7`|Nr+W0002f@Bjb*2{2@1WQP>^|NkQv1ONa9s__5+av>T3087>Y006sQ|Ns99FlA(8y{{Jl0A%xC0ss|JApZZy8lV6G=-31R0H|C0|NjXvWn^OZU;+RDJw^Wi|8fTi008h*`2YVsUH||9t-AmJ{|PW<V`CtX0{{RlWBvdC
Y5oNO0E~10|Nj**0001><^TWx2{2=1W7ucw|Npya{Qv*spkDz1H?*Vv|2*pC|Nn7?00009Fk@t7Tb?NZ07wJB004vr0{s7r3|9mIH*9_Y09GIV|NjXvV`OFQSp5J0lKTt*0ACII|NpfB0ssI{VE_OC4eS5^{|PW-Wn)>1`2YX%%=!QS6h!C$|MdAD003{b0000?w*UYC
2{2=2Wcb(o|NrJ71^@t;GWY-gn4SXw0Fpfb000T_|Ns99FJxq62nNRg|F<NI|Npy-RsjHtB%c5OQ$+;;0Q~vt|NjXuWMpJB1R4MU_Y4RD0EL$V|Np80QUCyXpp*aqLepjd00}Q-Wn)G8`Tzf8>-7Ks3#$<T0IwVc006Sc|Ns9cLjV8(2`^-0WXB8n|Nk2T0001Cas~hZ
nsEmJ08H`#000n3|Ns99FJ)w7a10j!02FyE0{~mUU;Y15(Xs#la=QZn0NaZE|NjXuWn^Mj?*IS*f<^@Z0N;}T|Nnsx`TzgnYXATMW3m7L{|PT;V`CVU0ssK2Ed2lfBpnF=05GKb|Nm7z0001j-T(jp2`^$~Wkint|Njd40ssIl{SyEH=@aSy|8D#L|Nk!x00009FJok5
A{YMu{}(0^002QR{r~?iYy<!R1u6jm0EzAY|NjXuV`OBECk_Aro}Hlo|Cwn#000vDfB*mIef$6aM)m^$00}Q+WMu^F*#G}`KP><MpRa}j0N5(y{Qq`>0ssIGumAu52`^)1W5$mB|NmOD_y7NO69oVOFFOSQ0Nkwr002MT|Ns99FJon7`yu`R|9LME001w=_5c6pg#rKo
c~JlW0OaHU|NjXuV`F8ZTL1t5ec$!}|LKGS007~`^#A`c2><{9Dgpoi00}N+WMflPy#N2D?Q;MB6Q5E60QHiI|Nq7`0{{T&J?sDf2`*%0WKzQy008yO{{R51#u)$qEFnYy0GjWU|Np$SW&i*QE@Wk6_96cN|MEle|Nn`Y6953RssR81#ialL|4Uf_000RtWMyJAhyVZp
1j7OV0Q9W@004Wh|NsBQJpcdzGu{9H{|PQ+V`Sv?_y7MzZTtWKpEm#i0F6Nx004>C0001>VE_OB2`*)1W36-;004w`C<6dE3T6HOIux@20EXNH004Az{Qv(6E@fn5c}@WU0AJ7j|Nq|E2LJ%7m-qkwe_j9p02R9b|NjXtWn*L4`T_s|tH1#O0Kt|5003?9`~UyJMgRZ+
j@bYI{|PQ)Wn>T^0ssK?0R8{}{5=f-03HeM|Nj{2|NsA1|NsC02`*z~WBp+J|NroB4gdhtApZaVIzI#e0In(l002AO|Ns99E@Nb53DX(?06x?N004mm1poksbjtt#xqAKo|Dv)3000RtV`ODy7ySSKqQ?>d0NJzg|Njm&1ONbCYXATMMeP6o{|PQ*Wn%!}|NsAB!|wn8
<b50g06UxB{{JW`^#A_}9RL6T2`*!0WUF%F|NnDSM*sgM273Ykscr!M|59WG008Q&|Ns99Ph@0c7r7Gv0H>y}{{K{jNC5z{6q*13+VGSA|F%nJ000S3WMpJZKO_JEs^!!C{~AN60svL!JOBR$5d;7LPf+~-{|QfIV`R-v+W-G0O}GF65{FU!|Ct&x0|40q1ONc}3jhEB
2~T8WWmmoc006AB0RRBX8vp<QyQBjE09p<J001HO|Ns99Phw<c6uA2T|G~HG|NjH71^@uvn*;y=>lpz60I|>i|NjY3V`O6xvH<`9R~zyF|IqLJ|NntJ7XScxEdc-k8VLXY{|QfHWMuX{$p8QRqXYo})HzE3{~gNE|NlAf1^@u~Hu?Ym2~T5WWp1Vl003?h5&!@aq*?#}
cWtl$0HE^v|NrLa|Ns99Ph(|cUIzgH0A}(4008%q0001E5$*r~FQNbd01<Kj|NjY3V`XH%G5`Pn?ilm`{|4;!|NqFJ6954HIsgCw{nG#c{|QfHV`RO70RR9^RQ~_}kV5_c{{kZi004CM|Ns9&|NsC02~T5VWfG48001kx6#xJX)cXGa>zxPz0I~-3|NoOX00009Ph(?d
{$>CF|NY7O|NkZK00029F8}}lpAG;301os2|NjY1WMpGUh35bN8;wH&00Ek@{{NqJr2qenV`cyV^Ujn1{|QZGWMlvU0000000000VR**=|DT6B0RT|Z{r~@AT?7CC2~A{UWYWV2005~r2><|jR`>t^Ain+o{|Pz(006`O|Ns99O=4taEhqs10I`Du0079e?*IP~Ckp@o
W7Gft|6mva000S1V`O9i000000000009ap)005|<bN~N=rTqW@{<H=F00~WFWn%=_{{R0N2o3-MBC-4b|7Muw|Nl5@|NsBnwg3PC2})#SV}j8A|NqSiqW}Oq0Z9M=CbwDs|9W5&005k!6951SN@QeYAWQ!L{}TeA|Noq1ga7|}e(3-J)5`w;|9cky|NjX}WMyOLUH||9
C*c490O(=-|Np+>|NsAj1ONa4fARnS{|QQDWn!E7|Ns9?4*&oEciapB0KEJ6|Njf||Ns9l3IG5A2})#RWERN)008gS1ONcwgarTqp=<B||7;il001Z8|Ns99N@8SXLBaq3|GKR9|NnoK0ssIh6#)PM6C?lt0Bh0z|NjX}Vr68E8UO$QMZx<2|7P_3|NqJQ0ssJs+5i9l
R1g3F00~NCWMeyt|NsBHULgPglZ!t90H$UP003bl0002O+W-Im2})yRWCL6T004T2sQ>?u0tNs8LvNn|0CU~`|NoJ4`~Uw5N@HYYGll>E|CC8!0RR(kVgLViHcS8idv^c-|7!&S000R}V`XD682|tP;R-YW0BBQR|NkMCJ^%oPSpNV2<GcU>00~NCWn>1L|NsAkvX1}%
m{=|W01~}b|Nq^%0RR9^_5T0=2})yQW$pn0002jf1ONcdfcF3Y+X(sp|AFxT|NnXS|Ns99Nn~VWZDH;I|C%-x0RYp1(Ek4c>7@Vvy9;Lk0CFdj|NjX|WMpJGQ|ABw2)K&^04fmg{QvP_OaK2Kko^DuPniP%00~KCWn&t-`2YX)U;Y384?O_@09suF005KO|NsB0MgRZ+
2}xvSVhm3w008S!WBvbYoy`CMsQfwu0K3Zn|NjYA0ssIBNn~SWW&#HQ00!$0003RE?En8OW%vL8ph^G$0P4K||NjX|Vr67}-T(jq9Etw_|I=OY|Nl{$1^@td;Q#;sy(R$w00~KBWMe~+0{{Sz<N^Qy$5rwF|1O#n000B<{{R1SKmh;%2}xsQWNhy-005YiB>(@zZNmTn
VVx!b0G#vq|NlxK1pojENn>PXAol<N|Gydh|Nm*b`~Uxu!VUlc4!r;W|0h2H000R|V`XE@L=FG|O93JP03_O7005h5=>PvhBLV;bdqMpF{|QNBWn?CU@c;kZ(Nq8bL?!$G|3!_p003lz|Ns9KyZrzE2}xsRVzK@L0027y?EnAt=KlZx<oOi<0MiHn004>w00009Nn>VX
6zlx||CK%W|Np4Q`v3nZz6bySnEC(z|5_0M000R|V`gFpxBvhD(<}Y||FlpA008%S3IG7<4*&oFb@KoJ{|QKBWMiKM<NyC^CHVjV5IXbz|GDMJ|Nkc3W&i;2rj!5w2}opQWad2Q|NrWPkOBbr0`2_&fcQxN{|J!$|Nnu~0{{RCNMvPVWeoxV08^<H000y}=>PvLNBjT(
k^TSw|L{lv000R{WMgE9PzL}2VL1i>0N!2n|Njd#`v3pIQ~&?~bFKgX{|QK9Wn|(Y{{R071NZ;`gvs^){|5FD001n~|Ns9XCIJ8d2}omPWb+6y000{QH~;@gWyJshW6}=*0H`zh|NqJY1pojEHe_UD5Ty(N06j9B|Nlp0aR2}g**X9Kqmlgo|B6`w000R#WMpJy8tec6
uswzV0GQ2{|Nrs9_5c5D8T|kM2lN8~00}l^WMaVN0000bm>K{8)92~`|Bt8q|NpP!|NsBS7XSbN2{vS9W5b{Q|NlzL5&!_uAnpJEHM;%(|Jx7%005cx|Ns99He_XDoNE97|H1M7|NpzY2><{D>jVG*#p?h6|7i*U000R#WMgBatN;K1?)V-603ccS|NpI&{Qv*>Edc-k
q1gZb{|Po^V`V$X-T(h?i$eeZ<5sc(02*t={r{Bk0ssIk(EtDc2{vV9W8i}Q|NpVO1^@uI;rjponOFw^0QDdM008vf|Ns99K4fEL0000003E~$000000002vJNEzoy{-ZP0HLV<|NjX-WMgHBV+sHOGiw<D03LgW|NmV%fB*n*`T76<zcBy+00};1V`FGI1pokNk^lez
^K|h4|Io7?007HO0RRAY2mk;72|i?GWMS?d005{cll}jM<K+PWAn0BH{|+Gq006ZZ`~Uw5K4fHLv7q|@|E?<M{{JbL4*>wpEAjvT!npJQ|Ihjh000R-WMX6v)d2tiLv;cG0N{K0|Nm*I3IG5z%m4rX2?78B00};1VrKmk|NsA6W&i*GTJQS*{~pW)006}m0002+>i_@$
2|i_GWB>pF003E82mk;800000r>6J+|4J_a003L)|Ns99K4oNM3k(1M|I3E_|Nk590001#5&ZxES_l9D0NMor000S8WMpGreGvcvgQ*$-0A08e0037#DFOhDG8F;<W<du40JIV}0sseN`v3o24AuYtX&Vp#0FA{D007ZC0ssKF0}%iKe`Nvy09aN7000S8WMpK0e*ypi
S1JPl0NShq002Ru1^@uofCvBpYB2%;08FO)|Npa?{r~^xh7SM$d6fVE|9jZ~|Nmd_|NsBKNb>*xlydU_|6$4U|Nl5RWMpKWTn7LE2f`Bt0Ksu0006;pA^-rvaUuW!2f`Bt0Ksu0006;pA^-rvaUuW!2f`Bt09lks007gq+yDR5wcG#yS(Hcs0OW80001~GWMpIvR|fz9
K>gGQ0NJfF{r}`_DgXf4tup=pK>gGQ0OV{c0087{DgXfFY$^Z%zOg+2|Mu6j005N3aR2|5!*Kuq_Sdrj0575d001~cWMpLX)87C8dTUw$0Leuy4*(gLSnL0Jo`3@Y*e68+06>p``~P1Yegy!y&<+OxP4o5l|Mp870sseG^#A~nEvEYa>k32v|H*Iu|Nl5cWMgDR{Qv*}
_NBD!|7X`_{r`Wwy%7LWMGx)&o7ryt|3#H+5da`u%<TUGUU>cg2hySu0Hx>u|NqbD|NsA;8vp<Ri7fyC00sU3|Nl5YWMpJU6XXB?9Vcx6|9DdQ4glazXzTyu#wP;+otBgW0EeN|`Tsvmk_7;WZ%GCK!=?ZD|7Rc?0sub+^#A})`K9{*5idjk|0r_)|Nl5YWMgF{+TH*E
*-mH>0A|*r0szoo>G1!do9_((3ZB6M08{*Q^Z#2TR6PJD^$Z691XaDo|B1QO|NjB05dHr@D%Ah~yc!Vw|FypV|Nl5eWMpKJ{vrSX{{RU8{{Y9O{r?A9lL7#*lXV&ZhG)Ov{~7970RWFc0t5i9bYuGeDoWA?04yCk2LSu?R{8%%BVYXgz3b}&0Ek`w|Nl5eV`XHJ*Zcqf
2~rXQ0Ewdy^Z&GtOb!6JBPa&|mprJ)|GWvyIsm=+djS9s_eS&o$)$b{0E1+%`2QC7NB{u0wx|ODL3-Q&|CO@;|Nl5OWMpG7O921?0PzU^|1kdI^8YFYw+H|@K6C^CX7Mcf|8n!P2>{L%&;$TikSqEB@np~m02EgD{Qu0@D*yl@eG&!$JjAE}|H+j9|Nl5OWMpK@a~1#q
b|UHz04I@A@&DBZt^xo!v!M<EZ!<{q|2}Xs0RTfl=sE!LcU8y#R?FxI03<#d0|5NX5dHrN0vrPXmK6~F|N6cE|Nl5JWMpIj00000Bq)yn0OkR?|NkdE=>Gp|hF$*uf10}h0Ns)U003%+UH<=nn!5l1-I4<U0K^Fb003faA^-q)?EC-!Jtw>W|89N%|Nl5JV`O9i00000
DWT&2|858U2LKFzLHGafK<NJeH&X=&0Px~A_y6xe=>GpVQw0bB@ZvW2|5^|L000I0|Ns9?-~a#r^$P$102crN001~IWMpL7bNc`PflgQf01%_E{r^@X^8NqF>#zO)rpMd>01xk||Ns1Eko^B`Z5{#uf48Rp|AVCi004Q_U;qH{So#0|6{S7@|2+c#|Nl5IV`ODGm<#{_
dS40x04o9p^Z%^%QVsxALTmv5{|I^V|5zD%4*=8KGzkE$O}oPX*2#K501Rdu0{{SY)c^kwq8kGMb{W+F|CgHo|Nl5sV`O9i00000z6x9a{{<zb^#8i^NC^PI;bj5<^$AS=|4C8b0sz3_WdZ>82~7U~Nm1Vd0Dt;2{{Jz}5dZ)K3z`D}on_qr{|?aq|Nl5sWMpIj00000
3<ByL0Jm5I<o}SG`vU;$Vi5-bJT$@i{{Z{N008S^5eEP~G{O1*0Q<!N0GM#p0RZ;VJ^ugE9#{PT6<mY^0Bzg<|Nl5nWMpKtF#!Mo<yE->02?eM0RYz{h5-QH23`OFuS7Bc0OeJ=0RXQ=G5`Roi!}fM8!RLN0I>VG|NrAhx&Qy;3XT8(ZM=;D03MY9001~nV`OB&`Tzg_
*8(5_05_!N|NnaY%>Vz(GWh@h&p^ok|Ia|k|NqwlAOHY*{LKIVH>BnN|0&%6|NpK>0002IO#lD@Dct}6|9uJo001~jWMpJB(Ek7bnG3%F0GSKF004}pfB^v9;syW!9xWaK0GSKF0015>9smH`;syW!nG3%F07anO|Nm@#-2eYi;zj@fPvS-Z0Fg}q001~jV`OB|1ONa4
rvdZ-|EB@-|Nn*g@c;j(0rUU=h57LR|EB@-|Nn*g@c;j(0rUU=rvdZ-|27T)008Cq|NsBx`2YX^<@o>q|2P2v001~tWMpIj000000000000000000B3!vFvSs>1*P0000004}Y-001~NlK=lWG?M@S{Z%~w{{R30000B3!vFv{G?M@SF0H@-05~*~|Nj600002}RXqRy
{Z%~w|2Q;~|Nl5NlK=lMt-t^PBP|jD0J^2y|NkQ`5&!@Kxb6S{{Es9600Ow}|NkQ`5&!@rEfN3#x~1Fy|NM_60008G?f?G*xb6S{j|cz&0FMX&0055&0000uRAgjj0000000&0^008;8|Ns9AJ`(@{ZwD9v0Pg?-008}o_x}HPlKTGtQ>Xy{|MtP`|Nrj*0ssJS2N(bV
car-4|NV*g{{K^`0RR6000000qm$?V|D%)V|NjUG<N*K(2;>0(KyJ(d03*%+|NmFg|NsA>Bme*a&EEh30CLj+005`u0000Z&Hw-Zpd<hQ09Vrg|NnB+0002Z-v9srr{w?u06+cz|Nkuj0000j00000I8<b0V*mgE000$K|NsB%s{jB1YODkR0QrFV|Njlq^8f#31pfd3
iwXSy|2OIh005R#`~Uw9(enTQ`GEQV|BDIy|NmtK{{R0s>Inb<000000Mx(h|Nqp#>;L~|cK`qXW_JJo|5!m0002q*|NsAe^8f$;0^|Sx|DOl|004LX|NsAH=l}ozN&El*{{rLx|NnjR|NsAY{{R2~p9lZ|0A}a^|NoHz00014|NsC0S^xk4|2R}+Wn(Q?{Qv)Ajr;%q
wbS|k|MPSt005W*%>DntAmjc2;3XCS09(5H|Nrbb9s&S9?$rPPD&PA805BA`0svip)&KvYBme*ZcFq?4|Fn<_002ZbbpHS8Qkee#eH#D(0H+uH|Nk8xhyehOQ~&?~{~-MT|J1zu|NqWr00008`2YX^ZzBBv{|D;-|Nk!P0RRBoO#%P_>KFh30DIH_|NoWx0RR9{{{R2~
(*pni06qf%001~uWMpKCu>b%7cTWHR{{R30000W}0000A^8f$<0000002HmK003rU0097IVgLaERkZp4|5i~4001N44*&pNjqLva&AIjd|NDl^{{L1{2LJ$7wE6%4-5>D(|6Psj{{Q=i%l`k(x%K}4?R@?J{~vSx|NrPu{r~^*Gc^DJI+8U20N3g?008t41pol_4+Q`K
Fkl4$03Mi?|NrlTmH+?mf|dXO8UFwO{~7-O|Nnmb|Ns9uRb*skW}pB6{{R30005d`0002l0S*8FuJix@|9)cQ|Nnrz{r~?+Ea3nDePs3j{}bW$|NkT*0001K2@wDQ6XEs${{R30005Wv?*IRQy#4?GuJix@|AU(f007wm4gdhS(;ol;f}I=y05=-|008&)|NsBFAOHXW
HyZ!|05>53006ll0002k#Q*>Qg#-Wq0F%f6|NrqH0001F@Bjb*v=;yX07(D;|NpH300019|NsC0I8|h1V-9Nn|Nki}0000!X#fBK%t6`z|41Xw|NnN6{r~@N?#ciE8rb>&{|aLi008v8761VEY#{&u+?oCV|88Lq0086O0{{RWT?qgH7|{s;00#va005D$1pokBLj?c;
gx&Z5|N1@w003JY0000_EdT%jvkL$K0FfsE0036}|NsAf8vp<Rk)r?q|2mNW|Nrvu|NsBOkN^Mw=l}o!0215(|NoZ$|Ns9}{{R2~A_4#a060}-Wn%yU0001f0ssI2g8l#h|Kddf008B^3;+Nb<NyEws~!9Q|3wf2004+A>Hq)YMF9W+s~!9Q|3wf2008B^3;+Nb<NyEw
c+(aD0O%?H|NoY2@c;j5&-VZSmTU0;|7p+m|Nj600000@1ONa4SP=jK0Era<000)!|NsA8&Hw-Zb?X2B|4jq{000)!|NsA8&Hw-ZSP=jK0Era<004FB|Ns9+0RR91SpWb3{~iAS|Nl5uV`O9i000000000000000003k+s{sIHH>&{v0000004@Kd0RVU^2LJ$gDhB`n
WH+k;04@Kd0RVU^2LJ$MH>&{v000000EpH2|NkxjqyYeAH>&{vh}HQ2|716-0RV{A`2YU^00000Tm=9C07v!z|Nq?b|NsA71poj5M;ZVC0NnEb|NmSC000171poj5M;ZVC07v!z|Nq?b|NsBo^8f$;rvLx|0H*)|000X9|Ns9(Lu6!RcY2})00`NCE&zX0N(=x|Rt3@j
e^N>e00`NCE&x$h1=0UeRt3@jQC0=f|1CIiP5_^P^aB9Pr(ysA%co)h0H1*L0|4QB0000(KV)QNH_TcF03)~U0{{ai?h61HM(Xtc119bZ0HLikSpbXHuC4zUM(Xtci`K5K{~k+5P5|%b;0FMvBvSwYrX*7U0BmY3006400000(M`UDV<<z$W05iR3`~R{q90LG+kL3UV
zKwtT{{o<v001++XZ!yGpq2mt0wrk!0J1O~0|2Y8&;I`ry%quhDt`k307R4-|NntL0000(M`LAV%~E&-06lTE3jj(P8nFLLEOk`?hN%Yw0GJbx_5VF_v<m>36OZ-(zbB+i07@Aeu>aJthX4N|IR^j$h6mL5{|gmz004y*0000(Mr34U=(MW?0CX=G`~Qc=q5}YQr9=P!
R{n|m|5u)?0049^7yJKLo~r-=Ors$K0Efn+0{~hY(Ek6SbQS^t0sjL500nUw|No;+0000(Mq_1U8@B)e0A8Bj|NoR>{{R2Oya50J>;C`$|KeyN003T^-v9sNXdwUqRdxXY0F+_=|Nrpp|NsC0{{R2~q2vGn01*@b004&q0000(MPy`T1Jr;906~ec_W%BSsRaPXQyl;R
4d_Go{|V&q{Qtm^D*FEpsaF61kCh?{0H+0m0{}2UK>h!%KK}y%n_X`L0Gw&O{r?)J0000(MPp@TYc=Wu0K0@m{{N{jiU0t6gDwC6Bhm8z|Jx>{1^_g4D)|4Brqciaz+qhl0PNUQ`~UFNZ~_3o>gfOfL`rP^|ExG0006&I0000(Ok-taW{2bR|K7-%1_0Xth3@||e0mcA
DT;>`04SJ8X8%+rW2XR-TSDyr<_BSw0NveZV*j~5!R-H9JC*<d4*t~s|Lsge003!f0RR9)Ok`waOeDwt|1QHK2>`^VJ@@}hVub+!eck>w00pLp#sBvV+z9{%0~y8t8`Y;j09p%u_Wv6wlM(>zR3z^Iot7K{0J(hb{{QtP0000(G-PCCd1!(J0P<fB0|0Z53=9A<)lc>R
bB+uQ02W>cRsf!{h_C-K)lc>Rp0S9p|NE*YOaKI^x(5K#XL0}l(r0o203Z<u008I=0000(KxAWOb5|Gl|GAX=1pre=!0P|CqwW^~f^0k&0JvxMU;n3lLaP87j%@4y7dCU30Gxl+U;k4or|<s^bL0R3*I*6*|8GMM000ap0000(KxAZOFM4hK|F~XL{r{+kE&>1t<OBZy
A^>6d|0;Ws1^{{w)Bpbq>n;8N#(S9q01k^R0080d2m$~CS`_~OIeE(c|BM3`0sz7|0000(I%H&IZbWng0Eoe-{{Q`KDgXa4JP!Z>ZDeHr|LgN;`Tw$YpZx!ex=;ZCy2O$O0Lmaz0|2jI)&KuAZG-^;!14Y6{~D+k007QG0000(I%8#IJAD2B|J--7|NkzG@&Er<Cky}p
N5lpI0NFc4008`|w*UV#d{6)YkSY)W0CBMK|Nl8A|Ns92Hvj+t!ixX^0Q)Zi008*+|Ns9(Ib>vH>`#RQ0BJHf{{OEV=>PwUs-yq^C=5vc|8Wpr{QphveE0uYPEG*;3q4r`06AWF2LM|E*Z==C1r-7SbY1@c|9A=?003lB0000(P-A3esjQ~=|GMI&1puVl_3r;(X@L^}
RR~KJ08SD2Y5#Mqv7i8+E)4DekuB4Z0N7sRX8)GC&+Px*pTPhCG)Ce6|CSOA003Ji0000(P-A6e($oL{|9b}l008%O{r~@)FTDT%aHy^S|1LO1007?v0000b*#Q6mJk|dH|B%v9004A?|Ns9Ac>n+aTG0Rh|DERk|No=(|Ns9(P-J9e6=|^k|JYHk2>`aeu=f9bYt#V%
8ov!S07h^N#{c?GEeZe^qm0G>aNvhO0Qg)S_W#zalM(>Lz$5PeQ@0!e01s{M{{KxF0000(Fl1z8+9`?y0EKbF{{J%I4gdc<E4csw*3v}&{~CpO`TxIkQT_i^G>`!Rg2sgg01pRC0szMI)c^ks9)$q_e%$^4{|Aj0001XF0000(Fl1$9qKb?G0AaAwGXUvDGROZs`OgUe
^NUjm0LK;V_y5<(i2(ra5nRXrjr7|+0ER%G_WzGT9034Xyzc)0Q+JaR0JXa#?*AVW0000(Fk@w8Pep480A6E;6#z{m>S_NbWS^h_N7}mu0K?QC@BgkwITHXP_N(mw>`M!g00utTX8)pM;r{>9GYkL#NWIYP|866}002EE0000(FJxq7k@J%S0Nm3s{{N2*eE<L|r4#@E
HZ_a=|5G`B{r^&)!uS7!dmaJ+kShxV0586P2LQtU*8l$wTNMHT?0f$I{}D4E006v80000(FJxt8ObfvR0HTF@C;%@yEz<wtd6x(P=S_hJ0I08-`2Vf9g#iGhG{@5agSOBz0IM6i_x~?p@Bjeq>Ky<7Y{Zri09=7g@&6|h0000(FJon7gM|bD0P;+&|Nn8R3IG5eAo~CR
d_DR9|6BD+004v@y8r*OxlaH9!=3W~{|g!k001vV0001?%K!iW^^pMp0J$sx008L&0000(E@Wh6YhRKB0O>MK{{IWCDF6VtziI#f7!FMS|KA&@{Qvy?Rrmj6d1nCt&$R0U0DiEm2LQE+*Z=?6`4j>GJ)i#n{{r700022t0000(E@Wk7VR3)~0QU{D695jm;_3f#C9wkl
awV|?0HKdv{Qv9x$N&Hix#H>nZu+zs0HKdv{Qt8lcmM$KeUAVCX(`JG0H;`{`2X_;0000(O=M(b;%Y(x00R=M`~Rg;aRdNxZtMU6WwwXt|ASxJ6ab}BaRdO|b1WJFWwwXt{{s@M`~QDQruhFwYRd-zJxq@O|FmX!003eP0000(O=DzbCJqDu0GaqI007GD`Tze5iPZo9
&QS~i01JuK|Nqyu_y7N>LGb_onfNLI0M1bi001Hf0002G$N&HUCdmK)|F|#!007(t0000(Nn~VXLGvg90I1^V`~T}CGz0+PAi)3tyF=#Z|9(oo6#(lbGz0)OS)LjIyF=#Z|ES{V`~N_jruhFj5X%Puh*XaM|M^gO003JO0000(Nn>SXtzE1E0P*Y7|Nkjmod5u7;Lrd6
?ot^50Nk9f|Nkjmod5t1^@{)i?ot^50P*Y7|Nna8;Q#;FO#1)-uFxa^00w&c|Ns4c0000(NMvMWt`{o-078@B`~Ue0Jp=%(jm`i7n`rFk{}fxf6#)4PJp=&8Pm~$}n`rFk|3Z`B`~L`-ruhFS7|RC$(NB*5|B_F5005mA0000(NMvPXnoR%z08};r006E+0000>MgRZ*
R5kzr082&x|NpK+0002i5&!@IR5kzr08};r007b*0001hz5oCJuOt8f0D!&!|Nlq=0000(NMmJW6T#mA06iZJ003^SH2?rGeck{6Js%7J05E;s|Nm~SH2?tn$T$E1Js%7J06iZJ007!H@c;jXVg3LAp=S~R0EJ=w|Nm$|0000(He_UETey`00E~#6|NlV-9{>P;?}z{Z
e(#6?06_*H004}LoB#jo<n90el#z%40PE!K|Njz;`TzfpM;ibD5{vo&|6eWZ|Njk#0000(K4fEMI4l|c|8>EU|Nq4@*9HIrJsbG{9~>b5{}{4H0RS-0QvUy|K|lZi;h<#%0B!hN{QvWoYyJPHni~KBpVx2#09D55|NjI^0000(RAgji*kFPG|Nkd-|Nk{-i2wgYFbVzt
9Xg!+|C+9k|NkEtxBUNUl;;2c&F}F4|F9q_@c%TkW%B=@65jv-IHr#B|L_6Q0075E0RRA<NL&j5)9!Z*03j&n00240L<<1b?8g8AARhVu{{`ry{r`ET?*0GqkkSADP7d$=|DY_=|NlRZ8~^|uXCnXr!vWs^|60pM002qd-2eaDjzj<erB?s{|Kj%l|Nn&Q|NsB%6#xJL
LsVpBWe+<G0068!3jhF0RSy6F5EmK%08C2z|Nk8i@BjbvhAsdA|C}5E0Nq|U001u6>i_>i`V0U7OKlJU0Hr7=006`<I{*MOl@|a2_4?`m|2={K|NqNZ6aWC|j;sIwGkVDX|D{2_|NnIx00002?*IS)@fQF90A_~$|Nj+?{r~^8ZT<iM?y3L(|GWwS005`2|Ns9wrvLx{
x%&S9|1($r|Nrd)0001i|NsC0*Z=?k07Fz{WMkF<1^@uGRtEq8mAL`{0N7Is005@FE&u@M<}LsLJre)_|MbrQ005II&;S3k3k?7O<ERS&0O6t{0061(2><{(mH_|&yr}N~|Ly+v|Npc~&Hw+n;>Q2~3T^xU|Il^&|Nl&+CjbBx2><{9jc5J;|8SH2|NnCX0000@5C8xG
M{@oD|K98W|Nkv!|Ns9jNB{r-AP)cl0PXPq|NlQk|NsB}{Qv*|tN;K1|K|Vz002W&WMyOo?kfNQK`1K#03N+7004sgH2?t7QXBvP>wfb8|EDp2007-+7y$rK3$OqH9$6p&0Ar~j006R|5&!^p+Cc#T_F`WF0CN{`0RaCm$p8P7oaF!iV|xVv0P!?N007VAz5oBO!Vdrd
tf&6}{{qJT|NlkK{{R2w!65(uGW8(<0PFc7000vH;Q#+15#j&;88PAi{{%W40su)j90CA@(;ET+;rajn|EB~1000LA0000(RAgmiwxu}$0Oc=F006?=MgRbxw*&wHIo`Vg0KxsZ0RYL-0ssIVpZ)*;ynJN-|3+F4005d3#{d6$4$c4nY$Xx^0Aw8s000_MIRF65E&2cd
Hk=3l{}CYu|Np&V{{R1~#{d8S;`-140G%`d003b(0RRAsD**riVtfDq0EUkM001p`0RRB8eF6XgIeq*8{}#ym|Nn)b0RRBGwE+MC6+rs`{|^BG0083v00029_5c6>LsVpDV~A)F003Re3IG6&Dh>buqL}{w|Iv61007!n4*&q$DG2}oH@*S@06Ta0|Nm`w0ssIV#OVM3
Qug!z|4=3W|No=F{{R1jWCs8M&hY>M0J7Ea|NnF1?EnANX7d04<2w8Q{~<>Z000CB0000H4FCWDi~|4w0DlMo003$9|Ns9B2mk;8W%d96|8%kc|NkPa|NsAX`v3p`<NE*q|6Py&|NoBv|NsAP00000MF0Q*07Fz{V`MLw5dZ+&yAJ>WCsh&v0I!51004zj1ONd3xY+;y
PI3eQ0E*e#|NqSa{Qv*<LJR-^9q9T0|8kP>|NrW$0002WTlD|`Hevz*06aqB|NmRC2><|1Tp0iWb6)@e07hvT008mL{{R0rN&Wx-mh=Dr|KC;p|NkEj0001?R{j6~5(xkR0GV3<|NrV80001RM*si+E)W0!0MSYR|Np@U0000t0RR91t^fc3{~Q1S002W&WMgG9;}rk^
u0R$50GYxP002^TBLD!2PXGV_5S-Zm|Gv)x006Rj*Z==#Gz0(uO&=Qo0KM@5000w-=>PxisQ3T>2lD9u|5yb4|Nl@7(f|KE90LFV0E#I90H^>A008uFB>(_|90C9UGC}?S|Ai0$006-}{r~^C{r~^}<U;-b|F;1E0078v|NsBZ5C8xG^<V%0|H>8s0032D|NsB;3;+NC
IsgCv|FHl6|Nl||0000(RAppj+9{*}09BQy001)enE(K1dkz2q(O3BY|Md0M|Nqr(#{B;>B$fRC6w0#v|M#f{003%g^Z)-p*6jcPsCiWI|IZL-@c$y`NbvuPkIeu7+d%>V0OOHJ005nbe+>ZR@RAJx1Pgx+09)h#|NjU$0000{69E7Ko8}Y%0JYT?004lb761Txod5s-
;v@h70KS|5|NrSs0002Y*#H0k(M13N02TlM006`O|NsBy00000LsVsCV`}A#001A>hX4SG35x&#k)HJb|7d&F{QsA|&;0)uD)#^X+H>~*{~FUQ0|5MS5&!_=TZ8cbxnH92|4K^l|Nk<H;{X3y{ecev2Ws#C|7=}U4FC#dDh&Yr<_7=()omUC01u(S^8Y&Q|NsB-#S{Pl
36K^50Cp7s0009L0RR9~T^0ZUH_-q8{~bF3004*)0001A8UO$Q<Iw;A|2-oB007Va|NsBI{{R2~2?78B07Fz|Wn-VH5&!_EwG99OYN-qW0HRO?005)^DF6Um4le)zsvi3P|Go?T|NpTT)c^l=^!@+;gvay$|DKKS|Nntl|NsBurvCr`?tK3L|9$ZJ|Nmg<)&Kty>(BrH
;V%OK0G9v!|No0KG5`Rw7XSbN-uVCj|Mvj^007qI|Ns9#@c;k+o8<rh|F{tV005}9|NsBmv;Y79`tAS!|E2B!|NqgO|NsA>|NsC0E&u=k0BQgL002W&Wn*NM7MlP7;0&4o05H#*007iLy!`(vfbjqS*mO(-0O*JC|NlsJO9KGCK>z>$G87K*|H{to|Nkxy)DHk<{Ote#
W`ffX00RjE007OzzzqNmFbe<xh+Jp#|D7EP008PMYV!Y@5&ZxEP_h&N04fCl007WJ761Tp^#A|=t0fiy03|*F0090i0000y`2YX^009610IdH1|Nmw8|NsBF8~^|SEdT%i|3U!(001HW|Ns9(RAXdhLR$O(|JPgn|Nrr3`~UymozwsS>$cAS|LE5H|Nm`|(EtDVr~d!{
IS2Uv{|R{Z|NkTT3;+Nsg!BLZ?i>IB0K)kM002_Q0ssJp3K;+ZqIL}c0Au6~007Mx5&!^rjr#xp#lQal{{ig%|NjNq{r~?x0ssI2rr!Pk{}})O|NoQz|Ns97GXMYo{5${u|B&zh|Nn0x|Ns9K0ssI28Vmpc09^q9005x>|NsAR{{R2~LsVmAWsvLp|Nmk0{r~^=Qvd(}
&;Zf@{|rRV|Nl1G{{R1!g3SN_|MdI+|2fJH006Fy<p2MgZteg7t@Z{00Nu9t|Nmh|`Tzg^)BFGbXXP*e08Lsc002jN`2YXW7byS$Ff9fE0C=7J|No`n{r~^c%l-fV8V&#e02;*o|NpBD0000Q@&Et-Y(oG4|NJ}u|No@^|NsBtX8-^H|K<Px|6UdV004ym0001L00000
n*RU)|3g$`Wn`-7KmY*tZbJY7ka{%$08_gH{{PJH{{8=bw*deEf~Fq+|Nj5_|Nog@{r~^UgUA2>dJW3||K7(5001!P%>Vyk8wvmb`SAY#|6CGi0RZEBYXJbG+5P|j@bgOn0F)jA001s20ssJ^mjM6(AfEvM05)m>008pY0RR9=X8-^Is?z`f09+aS|NjmD`v3ngfdT*k
xS{#~|1fv~007~b0RRA-{Qv*||NH;{|C0j%002W&V`XJ|&kX<oD@6<d07+U8006;z*8l%|UfKWul!N^L|4Av~|Nr1z{{R0jD*6BapEwf$0Pye)000~$0ssJTp#}f|?N0sw|Bs3L|NrXLDF6V@#v}j$z)}SO0HhZq000bc{r~?sW(5EM@(=(30Q?95005Ey|Ns9s4FCWD
D+&Mr04M_h007s!|Ns92#sB~RasU7S|AVUk|Nnpc|NsBj1^@s6IsgCw07U=*007$m|Ns9(RAXjjxEl-r0Lj@4005Qh4gdh@z4HJ6-;3}6|1duR003_Q^#A{HrvU%}kBS8V05lQ|005m|6aWBZegFUeU(W*o0RG1N|Nnv)0001T3K9SS1+WtU0MuFi|NqWf6aWBmPX7P@
zP0rK|L*?(|Nr6&0002V1poj58w3CV0JQY~|NjpD|NsA+!vFvO^R)l}|DE*z|Nro+|Ns9M2mk;88u<VJ|8oHV006cC0000#{{R2~MMY#}WK$r40swCYEENDDmAUHwq2Q4O03nsR>i;*nCnW$OmAUHwq2Q4O03nsR>i=&BEENE9Nc{x>$6EpY|HoSa{r{=i$N~T&LI3~&
MMY&}WTH(E005Ncj{*SN9*_P1j`&vq0IoFA?*H_lZxR679*_P1J>LBf0IoFA?*EkLj{*Q`@Fx2IOC_HL08Q#S000bG$p8O52mk;8MNDI5WFKsh{{LaUqW=F$XD$E#yevun|ATCU004`aF#`ZeXD$E#tN3jI0E29U003dVqW=FTA`$=qcBX9r0A)9T|NqiBn*aY_EC2ui
MLJ|;WO&)f004EdE&u@UZVLba_p!bI|L<-K003YVRR93*ZVLba_p!bI|L<-K004EdE&u=??*;$>aftl?|8a=?|NnkJ3IG7oNdN!<MNng8Wh^}?{r@qh!v6oUd71zK!D%i3|KW5Y|NoF=)&>BT$Ugc14i#Sj0A{;&0|3F-BK-gOvLpZi`YQYX|8Qm@{{QWI6aWB9M*si-
MLuL>WeX+&{Qtlfzz6_y_l~vy(MTsw0IaT5`2T44+eZL%_l~vyS#*~I0IaT5`2WBbzz6`M5%UWGrj3XH|F~d<^#21Ma{vHJ3;+NCMLuL?WTCd-|Nk~P{2u@_Nq61<#GYpb05eH<-TzXKD<uFqUD5jg#GYpb06AUJ`v2`1<NyG>dQJ5Io2xzx0Gq2m3jm{{F!le<3jhEB
MJQxsWZ8iH|Nqf93jhFfbMpWHe)87;|8sNl|Nk*!4*&p%f++w1e)87;|A&Gp002`K1^@s;F#!MozUu$~|Gw(~|Ns9p|NsBs^8f$;MO0*DWKHg||Njr}zW@IZ?!N#3OJpSm0IShV007RH)B69b(M$jU&X?2r{{R300068p6#W0{X|4bOy6rXu0P1P3006q}HUt0w00000
{Hj_30606K|NoE-asK}}JD~snkPLDD{{R30003nJQvm>VWAp$2Mkh`I0Ci*Y|NllOP5}Vr$?pIEKE0*>|LUCf|Nrj?!2bX0oc90!?+3vC|Lx5X008O!|NsBZ4*&oFVe<d~|3y?}WMw_(2LJ$NLka)@k{JX504tUO002550RRB}*#rOp;8P?30JRw(006856952{WBLF8
E?WEl|5#lF001L}z5oBw^s)c{H*C-U|7D-}|Nm@!{r~^i=lTEtc*80H02vrA004uhCjbB<{Qv*|fbReQ|Lphw|Nqh+0{{RgBLe^cEkFYR0JRYS000md0002*^8f$;5~ltC|8aQz|Nk3;{r~^h0ssI2jQ{`t{}})P002c)WMyQYnSTHP?els70RPE<002N6+5i6sDc1l0
AyokY088G{^Z(ebq4WO<`>6B(v}_~*0P^K2001ez`v3m~J|zkOAv$0R0BN&73IN$=3;+OBD)s;WA&v9@{~ORT{r}I<IQ{<|zcc;+Ctd&m0Q{E!|NoiY|Ns93ujv2({P5}j|Np+||Njij|Ns9>fB*mhS_=RG0P;B(002|w6#xKdCKmtza{&MV06PKz0024u|Ns9*RAggh
cy|T>09`f)008>02mk;L%@zOv0mu&k0RFoF|Nn(s5dZ+WvG)J}+%W_I0II<X001ThIsgD8)FuD`qber=05hvJ004Cp1poj_LIMB)E+EGL|Govs|NoZ#*8l%R&bR;ntk(1Y|Bv|s005=*|NsBL(E<PfhuQ!C|Df;!005E@0001u+5P|jX$1fP0K?w>|Nq$i|NsAt+x`Fl
%<2FC|1|*s008R#|NsAK|NsC0MO0;EWN7s?002!$D*ymC{4)RmLz(*j|GuLQ001|83;+OrcY6Q-qB&vz{~-*2|NrpM^#A`~E%^Wc36Bf_0Ct}p001_0RsaAiGa>*0^3DnX02Ac~001kV_y7MB1)2Z=URG%U0O~@X005sX{{R1W?)?A%O4<GY{}R#%006Gm2mk=il?MO-
7FYlP085+z005?s0002>QUL$}_;CRM0GE*g005Hy|NsAN|NsC0p#cB@07X<~V`QhZ6aWB2@D%_6L+}*<0RIlu003j`2><|oRVn}fW9$h40De^||Nj600000dgfIXAk0$^C01(@>|NoCC0000G+qD1x000000KhpU007O;{Qv*n$pZiY&CmS*|K7<1000000001quC4z6
C%zH@0OHH7{{JVw5&!_=%dP(Za$phw0QYbX006gf|NsA*b`Aglw{idf|C)9V004ih|NsB^|NsC0U;zLC0I>f5|Nli)Wn*POm<|8{KA#W(0P!~s004tE{Qv(qC;|WgEsO;K0JG)p|NpuE{{R1ZhxGsd)}HnM|7)cM004#P{r~?m&cOfw@lVMA{}_(R|NlS~1^@uoO8o!-
y%_-j07a}o003dYF#rIz2{`}&M&kef|2zKw|NqkN|Ns9@<p2Nwj_v>d|5)Jv|NmAF0001`0RR91M*{!=0M!5g|NjL50002P{Qv*|C;$Ke01p5F001@s0000*RAysjeGUr%07AMD001{C4gdg%VEh07g2Vp*|Ab=x|Nj!O_W%EdnFIg;2s!Ql|A%b*|Npb{{Qv)ZC=vhw
1{&4>|1a;#|NppB&Hw*2WCQ>Jh#~?20CA=C|NkjbDF6UVb1VP=-7Yf#0FC?q|Nk8X0000L?EnA&kN*Gv|FaAL000OJ0002u^8f$;aRLAU0Cfcb000o~|NsBi@Bjb*67m24|3Co%007+n|NsAa00000MO0&CWYUuo002oq6952sI1vB<tmxtY{~!SA|Njmr^8f#V=<Wai
kHP=|09uj)0069YHvj-xI4J-Ctuzw=0GVee005Q>0{{R*y8r+HQPS4`|BZ^#|Nomv0RR93de;B{#k>Ik0JqBd|NqxY0{{T6L<0Z-p6&nt|GG#6005Zd|NsAK@c;k+%Uk{b|9W)&|Npb~|Ns9TY5o8IG5`Po0A~jP000mH0001}|NsC05dZ)H07X<|Wn_4XNB{s%3`hU~
P7Fu@0RK381^_=|Wd;C}PXGV_KVoGD0FqAt000000000YT8jGrOgE+a|3c*a|Nl%krTYIu<oy5t0000005;iu0RUxxg8={lDfj>XWq*SK001fX|Nj600001p()9oTFIM#b|HKIZ001vm^#A|F2><{9N`e3X|CId-004B43jhF3_W%F?bdL)F08RG)|Ns760000-00000
;r{>s|B(Oy002}}WMpLbDF*-mM2rRi07Q%i002ac1^@u}DF*-mM2rRi07Q%i002ac1^@u}DF*-mFMw(Q0AZOj005t6&Hw*lnKA$XpJvVf{{R30003c`G5`QCfNB5$VVN=j0AZOj000000001=X3hWqpJvVf|6!Rj001w5Y5)KL00000VVN=j0H0>f|Nmi`G5`Q!nKA$X
00000055=Q003c`G5`Q!nKA$XpJvVf{{R30003c`G5`Q!nKA$XFMw(Q0AZOj000000001=X3hWqpJvVf|6!Rj003c`G5`QCfNB5$@OuLQ0E~(O004}N0RRAuiU9xsjEVsO0Pwc||No4N0RRB-djkLfjEVsO0E~(O008i||NsAtiU9xsjEVsO0E~(O008iN0{{T<w*UYC
jEVsO0E~(O004}N0RRAuiU9xs@V5W||L}VQ004}N0RRAuiU9xsjEVsO0Pwc||No4N0RRAuiU9xs@OuLQ0E~(O008i||NsAtiU9xsjEVsO0E~(O004}N0RRB-djkLf76kwR08ak@|Nl<@|Ns9^{{R2~76kwR08ak@|Nl<@|Ns9^{{R2~76kwR08~|EWMt-|0001#(*OVf
l+yqJ0F=`J008Eq0001#(*OVfl+yqJ0F=`J008Eq0000000000Gv)sO|1;(O|Nn(P>i_?RKI;GfS7YV>|1;(O|Nj600002Z8UX+Rg+A*4|5sz>|Nn(P>i_@9=>Px!I2Ql_0RJBV000000002Z8UX+RGv)sO|IHc!007Mz0RR9100000S7YV>|Ajv4|Nn(P>i_>Z7XSbN
{~rJV05}%_007Mz0RR9100000Gv)sO|NkEV001}_0002U=>Px!%^Cp!05j$O|Nj600002qivR!sii7|F0E&bF008i>`Tzg$ulfJ~My>h(|B8eF007>L0001rga7~l@UQv*|3<C(|Nro>`TzfA`~Uy{W&8jC|4j%0007>L0001rga7~lii7|F0E&bF004@F0002qivR!s
My>h(|M0K*|Nro>`TzfA`~Uy{O$Y!00A>6C|Nn}F0002qivR!sii7|F08I!0003qC|NsAG`~Uy{ii7|F0E&bF007>L00006|NsC0IRXFx00#g6|Nl7x00006|NsC02LJ#6|GWSH|Np!H|NsBH|NsC0
'''

if __name__ == "__main__":
    np.seterr(all="ignore"); mpmath.mp.prec = 200
    SETS = make_sets(); INDEX = {t: i for i, t in enumerate(SETS)}; BONDS = [i for i, t in enumerate(SETS) if len(t) == 2 and t[1] in neighbours(t[0])]
    OFF = {S: np.r_[0, np.cumsum([mult(len(t), S) for t in SETS])] for S in range(4)}; COUNT = {n: sum(len(t) == n for t in SETS) for n in (1, 2, 3, 4)}
    IMAGES = [[(INDEX[q[0]], q[1], q[2]) for t in SETS for q in [normal([image(g, v) for v in t])]] for g in OPS]
    log("sets of sites per cell", COUNT, "operators per spin", {S: int(OFF[S][-1]) for S in OFF})
    # ---- data
    raw = base64.b85decode("".join(DATA.split())); at = 0; rows = []
    while at < len(raw):
        a, b, *R = raw[at:at + 5]; at += 5; R = [2 * (x - 100) for x in R]; R = tuple(R + [-sum(R)]); Z = {}
        for S in range(4):
            na, nb = mult(len(SETS[a]), S), mult(len(SETS[b]), S); Z[S] = np.array([int.from_bytes(raw[at + 5 * i:at + 5 * i + 5], "little", signed=True) for i in range(na * nb)], np.int64).reshape(na, nb); at += 5 * na * nb
        rows.append((a, b, R, Z))
    # ---- pairings of eight sites: the Gram matrix 3^loops has the eigenvalues 0, 30, 120, 210, 945, hence |y| <= sqrt(105) 81 / 30 < 28 for the solution of least norm
    M4 = matchings(tuple(range(8))); G4 = np.array([[3 ** loops(p, q) for q in M4] for p in M4], np.int64); E4 = G4
    for x in (30, 120, 210, 945): E4 = E4 @ G4 - x * E4
    assert len(M4) == 105 and not E4.any()
    # ---- linear part: exact coefficients of the words, units 2^-UNIT
    UNIT = 80; coef = {}; err = {}; words, vals = [], []
    for a, b, R, Z in rows:
        A = SETS[a]; B = [shift(v, R) for v in SETS[b]]; both = list(A) + B
        for S in range(4):
            if Z[S].any():
                for pr, C in product(len(A), len(B), S, tuple(A.index(v) if v in A else -1 for v in B)): words.append([both[i] for q in pr for i in q]); vals.append(sum(int(x) * int(y) for x, y in zip(Z[S].ravel(), C.ravel())) << (UNIT - PZ))
    for w, c in zip(canonical(words), vals): coef[w] = coef.get(w, 0) + c
    log("rows %d, words %d" % (len(rows), len(coef)))
    D = commutators(); W = canonical([d[3] for d in D]); place = {b: i for i, b in enumerate(BONDS)}
    for q, L, re, im in WAVES:
        cs = [(mpmath.cos(2 * mpmath.pi * m / L), mpmath.sin(2 * mpmath.pi * m / L)) for m in range(L)]
        for (a, b, R, _, c), w in zip(D, W):
            i, j = place[a], place[b]; u, v = cs[sum(x * y // 2 for x, y in zip(q, R)) % L]                          # Re(conj(f_a) f_b e^{ikR}) D_ab(R)
            coef[w] = coef.get(w, 0) + int(mpmath.nint(((re[i] * re[j] + im[i] * im[j]) * u - (re[i] * im[j] - im[i] * re[j]) * v) * c * mpmath.mpf(2) ** (UNIT - 2 * PF - 1))); err[w] = err.get(w, 0) + 1
    const = Fraction(coef.pop(()), 2 ** UNIT); nn = canonical([list(SETS[BONDS[0]])])[0]; coef[nn] -= 9 << (UNIT - 2)
    rest = sum((abs(c) + err.get(w, 0)) * (1 if len(w) < 4 else 28) for w, c in coef.items()); rest = Fraction(rest, 2 ** UNIT)                 # |y| <= 1 up to three pairs, < 28 for four pairs
    cost = sum(SHIFT[n] * COUNT[n] * 3 ** n for n in COUNT); log("constant %.10f, shift %.2e, residuals of the words %.2e" % (const, cost, rest))
    # ---- positivity
    STARS = stars(N); log("momenta: %d orbits of the grid %d^3" % (len(STARS), N)); worst = 0.0
    for S in range(4): e = positive(rows, S); worst = max(worst, e); log("spin %d: positive on the grid, error %.1e" % (S, e))
    extra = Fraction(worst) * 42 * sum(COUNT[n] * 3 ** n for n in COUNT)                                                  # 1 <= 42 (Gram matrix)^-1
    low = -const - cost - rest - extra; lo = Fraction(math.floor(low * 10 ** 10), 10 ** 10); assert -Fraction(3, 4) < lo < -Fraction(3, 8)
    log("e0 >= %.10f" % lo)
    print(json.dumps({"interval": ["-0.%010d" % (-lo * 10 ** 10), "-0.375"]}))
