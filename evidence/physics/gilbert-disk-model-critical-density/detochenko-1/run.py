"""Exact endpoint tests for the Gilbert graph, connection distance one.

Apache-2.0. The program of Qwert-ly (#286568, commit c211b6961606aa4d381a12a24a5b29c51e39c52f),
itself adapted from Ajaypal260 (#283349), mrcoven94 (#278732) and detochenko (#284633).
Qwert-ly's changes include radius-adapted angular bounds and shifted transforms for
the path test, a recursive conditional-odds estimate and signed residual
integration for the triangular-lattice comparison.

This version (detochenko) keeps the lower test at 0.884 and moves the upper end from
193/100 to 481/250 by finer upper-test parameters only: parent mesh 144 (was 66), current
cell mesh 480 (was 420), 40 tangent intervals (was 16), threshold grids B = 3200 and 960
for the singleton and adjacent-pair patterns (were 400 and 240), and 6 message iterations
(were 4). The index tables of operator() and geometry() are built in row blocks and stored
as int16 columns plus int32 row offsets, and two lines of the heuristic search are done in
place; these change memory use only. See README.md.
"""

import json
import os
import sys
import time
from fractions import Fraction
from math import isqrt

for name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"
import numpy as np

if not __debug__:
    raise RuntimeError("Assertions must be enabled.")
if np.dtype(int).itemsize != 8:
    raise RuntimeError("Use the specified 64-bit NumPy environment.")
start = time.monotonic()


def log(*args):
    print(round(time.monotonic() - start, 2), *args, file=sys.stderr, flush=True)


def lower_bound():
    # The angles for the two consecutive turns are indexed by L and M.
    # The lengths for the two most recent steps use F and N.
    N, F, L, M, R, U = 640, 128, 256, 1024, 250, 4096
    LAM, DEN = 8840, 10000
    D, K = 12000, 6000
    T, S = 65536, 10**9
    P0, P1 = 3141592653, 3141592654
    G, E = 100000, 1000000
    P, Q = 167772161, 469762049
    Z = 2 * N * N * M * K * DEN * S // (LAM * P1)
    BATCH = 10
    assert N % F == M % L == T % (2 * L) == 0 and L & (L - 1) == 0
    assert N >= 2 * L and M >= 2 * L and L >= 64
    assert 2 * N * N * M * K * D < P * Q
    assert 9 * (F * R) ** 2 * (S + 12) < 2**63
    assert 4 * R**2 * U**2 * (S // 1000) < 2**63
    assert 6 * T * U**2 * (G * LAM * P0 // (DEN * S)) < 2**63
    assert S * DEN % G == 0

    def ix(n):
        return np.arange(n, dtype=np.int64)

    def ceildiv(x, den):
        return -((-x) // den)

    def cosine(i, d):
        """Approximate S*cos(pi*i/d) for indices in [0,d]. Error <= 12."""
        x = P0 * np.minimum(i, d - i) // d
        y = S
        for j in range(20, 0, -2):
            y = S - (y * x // (S * j)) * x // (S * (j - 1))
        return np.where(2 * i <= d, y, -y)

    COS = cosine(ix(T + 1), T)
    LO = np.minimum.accumulate(COS - 12)
    HI = np.maximum.accumulate((COS + 12)[::-1])[::-1]

    def arclo(x, y):
        """Lower bound, in pi/T units, on acos(clip(x/y)) for y>0."""
        j = (
            np.searchsorted(-LO, -(ceildiv(x * (S // 1000), y) * 1000), side="right")
            - 1
        )
        return np.where(x <= -y, T, np.maximum(0, j))

    def funcs():
        """Upper bounds on E times e, exp(-t) and the running maximum of h."""
        ts = ix(2 * G + 1)
        scale = 10**11
        y = scale
        for j in range(20, 1, -1):
            y = scale - y * ts // (j * G)
        ep = scale - y * ts // G
        weight = ceildiv(y + 12, scale // E)
        void = ceildiv(ep + 12, scale // E)
        tax = np.maximum.accumulate(ceildiv(y - ep + 24, scale // E)) + 12
        return weight, void, tax

    WEIGHT, VOID, TAX = funcs()

    def lens(t, den):
        """Lower/upper bounds on G * lambda * lens(t/den), 1 <= t/den <= 2."""

        def area(j, pi, pad):
            return 2 * j * pi // T - COS[np.abs(T // 2 - 2 * j)] + pad

        p = arclo(t, 2 * den)
        q = T - arclo(-t, 2 * den)
        lower = np.maximum(0, area(p, P0, -12))
        upper = area(q, P1, 13)
        return lower * LAM // (S * DEN // G), ceildiv(upper * LAM, S * DEN // G)

    def hinge(h, w, delta):
        """Sum w*(h-x)_+ on the row-specific shifted grid x=j*T/L+delta."""
        step = T // L
        t = np.maximum(0, h - delta)
        i, a = t // step, t % step
        width = 2 * L + 2
        hist = np.zeros((R, width), np.int64)
        j = (i + ix(R)[:, None] * width).ravel()
        np.add.at(hist.ravel(), j, (w * (step - a)).ravel())
        np.add.at(hist.ravel(), j + 1, (w * a).ravel())
        c = np.cumsum(hist[:, ::-1], axis=1)
        return np.cumsum(c, axis=1)[:, ::-1][:, 2 : L + 1]

    def kernels():
        """K times the regular kernel. Zero encodes a forced terminal chord."""
        # u in [i/U,(i+1)/U]. r and a enter through opposite inequalities.
        r = R + ix(R)[:, None] + 1
        u = ix(U)[None, :]

        def cap(i):
            num = (r * r - R * R) * U * U + i * i * R * R
            den = 2 * r * i * R * U
            return arclo(num, np.maximum(1, den))

        p = np.minimum(cap(u), cap(u + 1))
        p[:, 0] = 0
        a = ix(F)[:, None]
        q = arclo(
            (F * F - a * a) * U * U - u * u * F * F, np.maximum(1, 2 * a * u * F * U)
        )
        q[:, 0] = q[0, :] = 0
        # A retained sector in row j has radius at least max(1,1+j/R-.007).
        # Outward rounding of 65/r in angle units pi/T gives the extra allowance
        # beyond one whole bin for the two half-widths.
        assert (N, M, L, T, R) == (640, 1024, 256, 65536, 250)
        delta = ceildiv(65000, np.maximum(1000, 993 + 4 * ix(R)[:, None]))
        step = T // L
        high = (ix(L - 1) + 1) * step + delta
        loangle = np.maximum(0, (ix(L + 1) - 1) * step - delta)
        ca = HI[loangle]
        rad = 4096
        xlo, xhi = lens(rad + ix(rad + 1), rad)
        assert xhi.max() < 120000
        penalty = VOID[xlo // 14]
        table = np.empty((F, R, L + 1), dtype=np.int32)
        cuts = (rad + ix(rad + 1)) ** 2 * (S * (F * R) ** 2 // rad**2)
        # For t<=1 use a separate exact squared-distance comparison.
        w = 2 * u + 1
        for i in range(F):
            h = p + q[i]
            coef = np.empty((R, L + 1), dtype=np.int64)
            a = hinge(h, w, delta) - hinge(np.abs(p - q[i]), w, delta)
            a += np.sum(w * (h - 2 * T), axis=1)[:, None] + high * U**2
            coef[:, :-2] = a + hinge(2 * T - h, w, delta)
            # The last two upper angles are clipped to pi.
            coef[:, -2:] = 2 * np.sum(w * np.maximum(0, h - T), axis=1)[:, None]
            assert np.all(coef >= 0)
            # Round G*lambda*pi down, then apply polar area weights.
            x = coef * (G * LAM * P0 // (DEN * S)) // (2 * T * U**2)

            def dist(j):
                return S * ((j * R) ** 2 + (F * r) ** 2) + 2 * j * R * F * r * ca

            d2 = np.maximum(dist(i), dist(i + 1))
            k = np.minimum(rad, np.searchsorted(cuts, d2))
            val = ceildiv(K * WEIGHT[x] * penalty[k], E * E)
            val = np.minimum(K, val)
            table[i] = np.where(d2 <= S * (F * R) ** 2, 0, val)
        return table

    def bins():
        """Upper radius bin, midpoint direction bin and full-lens tax."""
        assert R * (L // 2) < 32768 and S * N * N % (R * R) == 0
        cuts = (R + ix(R + 1)) ** 2 * (S * N * N // (R * R))
        up = cosine(ix(M), M) + 12
        down = cosine(ix(M) + 1, M) - 12
        co = cosine(2 * ix(M) + 1, 2 * M)
        si = cosine(np.abs(M - 2 * ix(M) - 1), 2 * M)
        angle = (ix(L // 2 - 1) + 1) * (T // L)
        tan = COS[T // 2 - angle] * E // COS[angle]
        assert np.all(np.diff(tan) > 0) and np.all(si > 0)
        cost = ceildiv(K * TAX[lens(R + ix(R + 1), R)[1]], E)
        assert 0 <= cost.min() <= cost.max() <= K
        s = ix(N)[:, None]
        turn_x, turn_y = (2 * s + 1) * co, (2 * s + 1) * si
        w = np.empty(N, dtype=np.int64)
        index = np.empty((N, N, M), dtype=np.int16)
        for b in range(N):
            d2 = S * ((b + 1) ** 2 + (s + 1) ** 2) + 2 * (b + 1) * (s + 1) * up
            a = np.minimum(R - 1, np.searchsorted(cuts[1:], d2))
            phi = np.searchsorted(
                tan, (turn_y * E) // np.maximum(1, (2 * b + 1) * S + turn_x)
            )
            index[b] = np.where(d2 <= cuts[0], -1, a * (L // 2) + phi)
            low = S * (b * b + s * s) + 2 * b * s * down
            k = np.maximum(0, np.searchsorted(cuts, low, side="right") - 1)
            bound = np.sum(np.where(d2 > cuts[0], (2 * s + 1) * cost[k], 0))
            w[b] = (2 * D * bound) // Z + 1
        assert 0 < w.min() and 2 * w.max() < D
        assert index.min() >= -1 and index.max() < R * (L // 2)
        return index, w

    def blocks():
        for i in range(0, N, BATCH):
            yield i, min(i + BATCH, N)

    def histogram(idx, x, i, j, exact):
        """Pair the direction bins k and -k-1. Exclude the sentinel -1."""
        h = np.zeros((j - i, R, 2 * L), np.int64 if exact else np.float64)
        w = 2 * ix(N)[:, None] + 1
        last = -1
        for b in range(i, j):
            prev = b * F // N
            if prev != last:
                if x.ndim == 1:
                    u = np.broadcast_to(w * x[:, None], (N, M)).ravel()
                else:
                    u = (w * x[prev].T.repeat(M // L, axis=1)).ravel()
                last = prev
            if exact:
                row = np.zeros(R * (L // 2) + 1, dtype=np.int64)
                np.add.at(row, idx[b].ravel(), u)
                val = row[:-1]
            else:
                val = np.bincount(idx[b].ravel() + 1, u, minlength=R * (L // 2) + 1)[1:]
            h[b - i, :, : L // 2] = val.reshape(R, L // 2)
        h[:, :, -L // 2 :] = h[:, :, : L // 2][:, :, ::-1]
        return h

    def mirror(k):
        return np.concatenate((k, k[..., 1:-1][..., ::-1]), axis=-1)

    def approx(k, idx, w):
        """Heuristic iteration only. Nothing returned here is trusted."""

        def fft(x):
            return np.fft.rfft(x, axis=2).real.transpose(2, 0, 1).copy()

        def op(hat, x):
            y = np.empty((F, L, N))
            for i, j in blocks():
                h = histogram(idx, x, i, j, False)
                t = np.fft.rfft(h, axis=2).transpose(2, 1, 0)
                r = hat @ t.real.copy() + 1j * (hat @ t.imag.copy())
                y[:, :, i:j] = np.fft.irfft(r.transpose(1, 2, 0), axis=2)[
                    :, :, :L
                ].transpose(0, 2, 1)
            y /= Z  # in place (PR 283349: return y/Z); same values, one array less
            return y

        ghost = op(fft(mirror(k == 0)), K * w)
        normal = fft(mirror(k))
        v = np.broadcast_to((ix(N) + 1) * D / N, (F, L, N))
        for _ in range(8):
            # In place; the same operations in the same order as PR 283349:
            # y = np.maximum(op(normal,v)+ghost,2*w+1), v = y/rho.
            y = op(normal, v)
            y += ghost
            np.maximum(y, 2 * w + 1, out=y)
            rho = y.max() / D
            # Diagnostic maximum of y/v taken block by block (memory only; same value).
            log("search", rho, max(float((y[:, :, i:j] / v[:, :, i:j]).max()) for i, j in blocks()))
            y /= rho
            v = y
        # In place (memory only): the same values as np.minimum(D, np.ceil(v)).astype(np.int64).
        np.ceil(v, out=v)
        np.minimum(v, D, out=v)
        v = v.astype(np.int64)
        log("candidate range", v.min(), v.max())
        return v

    def roots(p):
        """Powers of a primitive 2L-th root. A half-turn is minus one."""
        m = 2 * L
        w = pow(3, (p - 1) // m, p)
        assert pow(w, L, p) == p - 1
        pw = np.array([pow(w, j, p) for j in range(m)], np.int64)
        assert int(pw.sum()) % p == 0
        return pw

    def transform(x, p, pw, inv=False):
        # Bit reversal followed by radix-two butterflies, on the last axis.
        m = 2 * L
        rev = ix(m) * 0
        a = ix(m)
        while a.max() > 0:
            rev = 2 * rev + a % 2
            a //= 2
        y = np.ascontiguousarray(x[..., rev], dtype=np.int64) % p
        r = 1
        while r < m:
            z = y.reshape(-1, m // (2 * r), 2, r)
            lo, hi = z[:, :, 0, :], z[:, :, 1, :]
            u = hi * pw[(1 if not inv else -1) * ix(r) * (L // r)] % p
            hi[:] = (lo - u) % p
            lo[:] = (lo + u) % p
            r *= 2
        if inv:
            y = y * pow(m, -1, p) % p
        return y

    def kernel_transform(k, p, pw):
        """Transforms of both kernels modulo p (the first half of residue() in PR 283349)."""
        # Shape (angular frequency, previous-length index, radial index).
        a = np.empty((L + 1, F, 2 * R), np.int64)
        for i in range(0, F, 8):
            j = min(F, i + 8)
            for off, part in [(0, k[i:j]), (R, K * (k[i:j] == 0))]:
                ft = transform(mirror(part), p, pw)
                a[:, i:j, off : off + R] = ft[..., : L + 1].transpose(2, 0, 1)
        return a

    def block_residue(a, idx, w, v, p, pw, i, j):
        """The convolution sums modulo p for the length bins i..j-1 (the block loop of residue() in
        PR 283349, unchanged): returns shape (F, L, j-i)."""
        b = np.empty((L + 1, j - i, 2 * R), np.int64)
        for off, x in [(0, v), (R, w)]:
            ft = transform(histogram(idx, x, i, j, True), p, pw)
            b[:, :, off : off + R] = ft[..., : L + 1].transpose(2, 0, 1)
            del ft
        y = np.zeros((L + 1, F, j - i), np.int64)
        for start in range(0, 2 * R, 32):
            cut = slice(start, start + 32)
            y = (y + a[:, :, cut] @ b[:, :, cut].transpose(0, 2, 1)) % p
        # The output is symmetric under j -> -1-j.
        whole = np.empty((F, j - i, 2 * L), np.int64)
        whole[:, :, : L + 1] = y.transpose(1, 2, 0)
        whole[:, :, L + 1 :] = (whole[:, :, L - 1 : 0 : -1] * pw[L - 1 : 0 : -1]) % p
        return transform(whole, p, pw, True)[:, :, :L].transpose(0, 2, 1)

    def spot_check(k, idx, w, v, kept):
        """Cross-check both signs directly without any transforms or grouping."""
        s, theta = ix(N)[:, None], ix(M)
        for b in (0, N // 3, 2 * N // 3, N - 1):
            good = idx[b] >= 0
            r, phi = np.divmod(np.maximum(0, idx[b]).astype(np.int64), L // 2)
            next_v = v[b * F // N, theta * L // M, s]
            for a, alpha in [
                (0, 0),
                (F // 2, L // 2),
                (F - 1, 2 * L // 3),
                (F - 1, L - 1),
            ]:
                total = 0
                for turn in (alpha - phi, alpha + phi + 1):
                    turn = np.minimum(np.abs(turn), 2 * L - np.abs(turn))
                    entry = k[a, r, turn]
                    weight = np.where(entry == 0, K * w[s], entry * next_v)
                    total += int(np.sum((2 * s + 1) * good * weight))
                assert total == kept[b][a, alpha]

    def certify(k, idx, w, v):
        """As in PR 283349, but the two residues, the Chinese remaindering and the strict test are done
        block by block over the length bins, so the full residue arrays are never held at once."""
        assert np.all(v > 0) and v.max() <= D
        assert np.all(2 * w <= v)
        assert k.min() >= 0 and k.max() <= K
        assert 32 * (Q - 1) ** 2 + Q < 2**63
        pwP, pwQ = roots(P), roots(Q)
        aP = kernel_transform(k, P, pwP)
        aQ = kernel_transform(k, Q, pwQ)
        inv = pow(Q, -1, P)
        spots = (0, N // 3, 2 * N // 3, N - 1)
        kept = {}
        worst = 0.0
        for i, j in blocks():
            a = block_residue(aP, idx, w, v, P, pwP, i, j)
            b = block_residue(aQ, idx, w, v, Q, pwQ, i, j)
            # Chinese remaindering. Unreduced values <= 2MN^2 KD < PQ.
            y = b + Q * ((a - b) * inv % P)
            assert np.all(y <= 2 * N * N * M * K * D)
            assert np.all(y < v[:, :, i:j] * Z)
            worst = max(worst, float((y / (v[:, :, i:j] * Z)).max()))
            for s in spots:
                if i <= s < j:
                    kept[s] = y[:, :, s - i].copy()
        log("residues and strict test", P, Q)
        log("maximum upper ratio (diagnostic)", worst)
        spot_check(k, idx, w, v, kept)

    k = kernels()
    log("kernel", k.shape)
    g, w = bins()
    log("tax", w.min(), w.max())
    v = approx(k, g, w)
    certify(k, g, w, v)
    return Fraction(LAM, DEN)


def upper_bound():
    Q = 10**6

    def ceil(n, d):
        return (n + d - 1) // d

    # Upper test. A, X and Y here refer to the two adjacent random hexagons.
    d = 770
    mu = 987899

    exp = None

    def init():
        nonlocal exp
        t = np.arange(4 * Q + 1, dtype=np.int64)
        scale = 10**11
        v = scale + 0 * t
        for i in range(30, 0, -1):
            v = scale - v * t // (Q * i)
        exp = (v - 200) // (scale // Q)

    def points(n):
        j, k = np.tril_indices(n)
        k = j - k
        j = j - k
        X = 3 * (j + k) + 2
        Y = 3 * (j - k)
        I = j + k < n - 1
        x = np.r_[X, X[I] + 2]
        y = np.r_[Y, Y[I]]
        z = []
        for i in range(6):
            z.append((x, y))
            x, y = (x - y) // 2, (3 * x + y) // 2
        return np.stack(z, axis=1).reshape(2, -1)

    def areas(n, sgn):
        # sign -1: lower, 1: upper. coordinates X,Y in units 1/(6n) and 1/(6n sqrt 3)
        X, Y = points(n)
        M = 6 * n
        # integrate horizontal strips. side h = min(1/2,1-|Y|/M)
        # integer units 1/(M*B)
        B = 100
        R = M * 1000 * B // d + sgn * (2 * B + 1)
        rt = np.array(
            [isqrt(max(0, R**2 * 3 - (i * B) ** 2) // 3) for i in range(2 * M + 2)]
        ) + (sgn > 0)
        i = np.arange(-M, M)
        w = np.minimum(M // 2, M - (abs(2 * i + 1) - sgn) // 2) * B
        tab = np.empty((M + 1, M + 1), dtype=np.int32)
        x = (np.arange(M + 1) - M // 2) * B
        for j in range(M + 1):
            r = rt[(abs(2 * (i - j) + 1) - sgn) // 2]
            t = M * B - r

            def part(p):
                v = np.sort(p)
                k = np.searchsorted(v, x)
                return k * x - np.r_[0, np.cumsum(v)][k]

            s = part(t - w) - part(t + w)
            tab[j] = (s * 2 * Q + (3 * B * M * M - 1 if sgn > 0 else 0)) // (
                3 * B * M * M
            )
        return np.minimum(Q, tab[abs(Y), X + M // 2].astype(np.int64))

    def prefix(a):
        for i in range(a.ndim):
            np.cumsum(a, axis=i, out=a)
        return a

    def geometry(n, m):
        # mandatory. group Y in coarse rows, X columns
        x, y = points(n)
        M = 6 * m
        p = (y + 6 * n) * m // n
        q = (x + 3 * n) * m // n
        bins = p * (M + 1) + q
        X, Y = points(m)
        i = np.arange(2 * M)
        # for any pair: horizontal reach floor
        R = M * 1000 // d - 2 - ceil(2 * m, n)
        rt = np.array([isqrt(max(0, 3 * R**2 - i * i) // 3) for i in range(2 * M + 1)])

        # Prefix sums for mandatory child triangles.
        # Column indices stored as int16 per block of 1024 rows, row offsets added at use (memory only).
        assert M + 1 < 2**15
        cols = np.empty((len(X), len(i)), dtype=np.int16)
        for s0 in range(0, len(X), 1024):
            sl = slice(s0, s0 + 1024)
            r = rt[(abs(2 * (i - M - Y[sl, None]) + 1) + 1) // 2]
            e = (r + X[sl, None] - M // 2).clip(0, M) - 1
            cols[sl] = e % (M + 1)
            del r, e
        rowoff = (i * (M + 1)).astype(np.int32)

        def penalty(a):
            sums = np.zeros(2 * M * (M + 1), dtype=np.int64)
            np.add.at(sums, bins, a)
            sums = np.cumsum(sums.reshape(2 * M, -1), axis=1)
            sums[:, M] = 0
            flat = sums.ravel()
            return np.concatenate(
                [flat[c.astype(np.int32) + rowoff].sum(1) for c in np.array_split(cols, 128)]
            ) // len(x)

        return penalty

    def W(f, al, penalty, B, H, K):
        """Equation (3). Tangents at arbitrary reference sets, certified for every hit region."""
        k, lenf = f.shape
        scale = H**k * lenf
        # independent rounding to next grid points
        z = ceil(f * B * H, Q)
        assert z.min() > 0 and z.max() < B * H
        w = z % H
        base = z // H
        sh = (B + 1,) * k
        correction = 0
        for b in base:
            a = np.bincount(b, minlength=B + 1)
            correction += ceil(mu**2 * int(a @ a), 8 * B * Q * lenf**2)

        def hist(mask):
            hist = np.zeros(sh, dtype=np.int64)
            for ii in np.ndindex(*(2,) * k):
                wt = mask
                ix = 0
                for j, h in enumerate(ii):
                    wt = wt * (w[j] if h else H - w[j])
                    ix = ix * (B + 1) + base[j] + h
                np.add.at(hist.ravel(), ix, wt)
            r = prefix(hist[(slice(None, 0, -1),) * k])
            return r[(slice(None, None, -1),) * k]

        # fixed point 1/Q
        total = hist(1)
        prod = f[0].copy()
        for g in f[1:]:
            prod = prod * g // Q
        order = np.argsort(-prod)
        W = np.full_like(al, -Q)

        def e(s):
            return exp[mu * (scale - s) // scale] + 2

        whole = e(total)
        count = np.zeros(lenf, dtype=np.int64)
        for i in range(K):
            # tangent
            t = (2 * i + 1) * Q // (2 * K)
            count[order[: t * lenf // Q]] = 1
            h0 = hist(count)
            grad = e(total - h0)
            const = ceil(
                int(
                    np.sum(
                        whole
                        - grad
                        + 3
                        - (grad - 3) * ((h0 * Q) // scale) // Q * mu // Q
                    )
                ),
                B**k,
            )
            G = prefix(np.pad(grad, ((1, 0),) * k))
            score = np.zeros(lenf, dtype=np.int64)
            for ii in np.ndindex(*(2,) * k):
                wt = 1
                ix = 0
                for j, h in enumerate(ii):
                    wt = wt * (w[j] if h else H - w[j])
                    ix = ix * (B + 1) + base[j] + h
                score += ceil(G.ravel()[ix] * H // (B**k) * wt, H ** (k + 1))
            score = ceil((score + 2) * mu, Q)
            # Optional loss from the mandatory part of the hit region
            val = Q
            high = ceil((i + 1) * Q, K)
            for shift in (
                [0, 60000, 140000, 250000, 400000]
                if B == 960
                else ([0, 140000] if k == 3 else [0])
            ):
                ind = lenf - 1 - max(0, t - shift) * lenf // Q
                v = np.partition(score, ind)[ind]
                extra = ceil(int(np.maximum(score - v, 0).sum()), lenf)
                J = penalty(np.maximum(v - score, 0)) if B == 960 or k == 3 else 0

                def objective(x):
                    return ceil(int(v) * x, Q) - (Q - exp[mu * x // Q] - 2) // (2**k)

                val = np.minimum(
                    val,
                    const
                    + extra
                    + np.maximum(objective(np.maximum(al, i * Q // K)), objective(high))
                    + correction
                    - J,
                )
            W = np.where(al <= high, np.maximum(W, val), W)
        assert val.max() < 0  # A is the entire cell for children of the seed
        return W

    def upper(n=480, m=144):
        init()
        b = Fraction(481, 250)
        assert (
            4 * Fraction(d, 1000) ** 2 < 3
            and 3 * (b * Fraction(d, 1000) ** 2) ** 2 > 4 * Fraction(mu, Q) ** 2
        )
        assert 700000 < mu < Q and exp[mu] + 2 < Q // 2
        a = areas(n, -1)
        al, au = areas(m, -1), areas(m, 1)
        assert 0 < al.min() and au.max() <= Q and np.all(al <= au)
        f = exp[a * mu // Q] + 2
        f = np.array([np.roll(f, i * n * n) for i in [-1, 0, 1]])
        pen = geometry(n, m)
        mess = messages(m, al, au)
        for j, inds in enumerate([[1], [0, 1], [0, 2], [0, 1, 2]]):
            res = W(
                f[inds], al, pen, [3200, 960, 140, 68][j], [256, 128, 128, 64][j], 40
            )
            gap = test(m, res, al, au, mess)
            log(
                "Upper test: pattern, max W, minimum slack in billionths",
                inds,
                int(res.max()),
                gap,
            )
        return b

    def rotate(x, i):
        return np.roll(x, i * (len(x) // 6))

    def odds(v):
        return v * Q // (Q + v)

    def plus(x):  # exp(x), rounded down
        return Q * Q // (exp[x] + 2)

    # exact disk sum for nonnegative function on triangle centroids
    def operator(m, hit):
        x, y = points(m)
        M = 6 * m
        # disk to right target. returns avg mask(a,b) f(b) where a in source
        r = M * 1000 // d - 4 if hit else ceil(M * 1000, d) + 4
        v = np.array([isqrt(max(0, r * r - ceil(i * i, 3))) for i in range(2 * M + 1)])
        # hit x_b <= x_a - M + v
        bins = (M + y) * (M + 1) + M // 2 + x
        # Only occupied rows contribute. Cache the prefix indices for repeated calls.
        assert len(np.unique(bins)) == len(bins)
        i = np.unique(M + y)
        # Column indices stored as int16 per block of 1024 rows, row offsets added at use (memory only).
        assert M + 1 < 2**15
        cols = np.empty((len(x), len(i)), dtype=np.int16)
        for s0 in range(0, len(x), 1024):
            sl = slice(s0, s0 + 1024)
            end = (v[abs(y[sl, None] + M - i)] + x[sl, None] - M // 2).clip(-1, M - 1)
            cols[sl] = end % (M + 1)
            del end
        rowoff = (i * (M + 1)).astype(np.int32)

        def apply(f):
            rows = np.zeros((2 * M + 1) * (M + 1), dtype=np.int64)
            rows[bins] = f
            rows = np.cumsum(rows.reshape(-1, M + 1), axis=1)
            rows[:, M] = 0
            flat = rows.ravel()
            a = np.concatenate(
                [flat[c.astype(np.int32) + rowoff].sum(1) for c in np.array_split(cols, 64)]
            )
            return (a if hit else f.sum() - a) // len(x)

        return apply

    def messages(m, al, au):
        inside = operator(m, True)

        def residual(fl):
            return exp[
                ceil(
                    mu * (len(fl) * Q - int(np.min(sum(rotate(al, i) for i in fl)))), Q
                )
            ]

        # grandparent target at angle 0, parent x relative. Y outside with side failures
        def single(fl):
            r = residual(fl)
            # centers y in grandparent (left cell) connected to x in parent via rotation by pi
            more = np.maximum(0, exp[ceil(mu * sum(rotate(au, i) for i in fl), Q)] - r)
            bonus = rotate(inside(rotate(more, 3)), 3)
            return (r * (plus(mu * rotate(al, 3) // Q) - Q) + mu * bonus) // Q

        h = odds(np.minimum.reduce([single(fl) for fl in [[-1, 1], [1, 2], [-1, -2]]]))
        # sibling with up to 3 failures
        t = odds(residual([-1, 0, 1]) * (plus(mu * al // Q) - Q) // Q)
        hit_area = rotate(al, 3)
        z = mu * hit_area // Q
        no_hit_mass = ceil(Q * Q, exp[ceil(mu * (Q - hit_area), Q)]) - Q

        # Contribution from configurations wholly inside the hit region.
        def update(oldh, oldt):
            def message(side, heading, upstream):
                rates = []
                for bits in range(1 << len(side)):
                    fl = [s for j, s in enumerate(side) if bits & (1 << j)]
                    g = rotate(oldh, heading) if upstream else np.full_like(al, Q)
                    for s in side:
                        if s not in fl:
                            g = g * rotate(oldt, s) // Q
                    low = sum((rotate(al, j) for j in fl), np.zeros_like(al))
                    high = sum((rotate(au, j) for j in fl), np.zeros_like(al))
                    dmax = exp[mu * int(low.min()) // Q] + 2
                    dmin = exp[mu * len(fl)]
                    ratio = exp[ceil(mu * (len(fl) * Q - int(low.min())), Q)]
                    base = ratio * (plus(z) - Q) // Q
                    single = exp[ceil(mu * high, Q)]

                    def integral(v):
                        return rotate(inside(rotate(v, 3)), 3)

                    # C(T) is at least its value at a uniformly selected point of T.
                    base += mu * integral(np.maximum(0, single - ratio)) // Q
                    first = integral(g * single // Q)
                    tail = integral(g) * dmin // Q
                    series = z // 2 + z * z // (6 * Q) + (z * z // Q) * z // (24 * Q)
                    extra = (first + tail * series // Q) * mu // Q
                    den = np.maximum(1, ceil(no_hit_mass * dmax, Q))
                    # Average the single-point failure factors on the miss region.
                    du = exp[mu * low // Q] + 2
                    rem = ceil(int(du.sum()), len(du)) - integral(du)
                    factor = ceil(no_hit_mass * Q, np.maximum(1, Q - hit_area))
                    den = np.minimum(den, np.maximum(1, ceil(rem * factor, Q)))
                    rates.append(odds(base + np.minimum(64 * Q, extra * Q // den)))
                return np.minimum.reduce(rates)

            incoming = np.minimum.reduce(
                [
                    message([j for j in (i - 1, i, i + 1) if j], i, True)
                    for i in (0, 1, -1)
                ]
            )
            outgoing = rotate(message([2, 3, 4], 3, False), 3)
            return np.maximum(oldh, incoming), np.maximum(oldt, outgoing)

        for _ in range(6):
            h, t = update(h, t)
        return h, t

    def test(m, w, al, au, mess):
        """Upper-bound the numerator of (4), multiplied by exp(mu), for 12 histories."""
        minimum = 10**10
        h, t = mess
        M = len(w)
        assert h.min() >= 0 and t.min() >= 0 and h.max() <= Q and t.max() <= Q
        assert w.min() > -100000 and w.max() < 100000
        # W units Q, use additional precision
        S = 10**3
        outside = operator(m, False)
        good = np.maximum(-w, 0)

        def avg(x):
            return int(x.sum()) // M

        # integral over all nonempty sets restricted to good points, exp(mu) times probability
        g = np.argsort(good)
        g = g[good[g] > 0]
        mass = plus(mu * np.arange(len(g), dtype=np.int64) // M)
        credit = avg(good[g] * mass) * S // Q  # scaled W
        credit = credit * mu // Q
        assert 0 < credit < 10**9
        # single bad plus nonempty good: extra from one good, and other goods missing same point
        bonus = {}
        for j in [-2, -1, 1, 2]:
            # missing target weighted by good, Y to left given target on right
            f = rotate(good * S, -j)
            missed = rotate(outside(rotate(f, 3)), 3)
            amount = rotate(outside(rotate((f > 0).astype(np.int64) * Q, 3)), 3)
            # (exp(a)-1)/a >= 1+a/2+a^2/6
            a = mu * amount // Q
            contrib = missed * (Q + a // 2 + a * a // (6 * Q)) // Q
            bonus[j] = rotate(outside(contrib), j)
        for i in [0, 1, -1]:
            sides = [z + i for z in [-1, 0, 1] if z + i != 0]
            for fl in [sides, sides[:1], sides[1:], []]:
                D = (
                    exp[
                        mu
                        * sum([rotate(al, x) for x in fl], np.zeros(M, dtype=np.int64))
                        // Q
                    ]
                    + 2
                )
                Dl = exp[
                    ceil(
                        mu
                        * sum([rotate(au, x) for x in fl], np.zeros(M, dtype=np.int64)),
                        Q,
                    )
                ]
                Dmin = exp[mu * len(fl)]
                r = ceil(w * S * D, Q) - credit * Dmin // Q
                # multi bad via min r
                residual = np.sort(r[r > 0])[::-1]

                # Layer cake for the minimum positive residual.
                def aggregate(a):
                    z = np.diff(a, prepend=0)
                    return int(
                        z
                        @ (
                            ceil(
                                Q * Q,
                                exp[
                                    ceil(
                                        mu * np.arange(len(a), 0, -1, dtype=np.int64), M
                                    )
                                ],
                            )
                            - Q
                        )
                    )

                total = aggregate(residual[::-1]) if len(residual) else 0
                # singleton correction
                extra = sum([bonus[x] for x in fl], np.zeros(M, dtype=np.int64))
                add = extra * mu // Q * mu // Q
                assert 0 <= add.min() and add.max() < 10**9
                add = add + add * add // (2 * max(credit, int(np.max(add))))
                total -= avg(np.minimum(np.maximum(0, r), Dmin * add // Q)) * mu
                q = rotate(h, i)
                for c in sides:
                    if c not in fl:
                        q = q * rotate(t, c) // Q
                # Integrate negative residuals on nonempty bad configurations.
                bad = w >= 0
                rebate = np.sort((np.maximum(-r[bad], 0) * q[bad]) // Q)
                weights = plus(mu * np.arange(len(rebate), dtype=np.int64) // M)
                total -= avg(rebate * weights // Q) * mu
                saving = np.maximum(0, Dmin * add // Q - np.maximum(0, r))
                total -= avg((saving * q // Q)[bad]) * mu
                # good only, singleton plus tail
                base = (mass * Dmin // Q + Dl[g] - Dmin) * q[g] // Q
                neg = avg(good[g] * base) * S * mu // Q
                assert neg > total, (i, fl, neg, total)
                minimum = min(minimum, (neg - total) // Q)
        return minimum

    return upper()


if __name__ == "__main__":
    lo = lower_bound()
    import gc

    gc.collect()
    hi = upper_bound()
    print(json.dumps({"interval": [str(lo), str(hi)]}))
