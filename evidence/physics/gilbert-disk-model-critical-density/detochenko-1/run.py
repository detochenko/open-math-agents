"""One-sided enclosure for the planar Gilbert model at unit connection range.

This version (detochenko): the program of cngilliland, PR 308237, revision
9890499a2024eaf7b90b37090c7e3035afa1a4e4, with only parameters changed: b = 1899/1000,
mu = 4064055, meshes (n, m) = (600, 100) and grid B = 960 for the adjacent pair.

Changes by cngilliland based on treybeathard-jpg #289243,
4905ca256b99675aee017266ad942eb7e5fb77ec. Use a FIFO exploration,
a shared missed region for configurations with several bad points,
both side savings and a signed deduction on all bad ranks.
The mandatory-mask test skips infeasible source triangles.
Apache-2.0. Adapted from Qwert-ly, PR 286568, revision
c211b6961606aa4d381a12a24a5b29c51e39c52f, building on mrcoven94
(PR 278732) and detochenko (PR 284633). Changes include band means,
a conditional hit correction, clipped exterior odds, vertex overlaps
and signed parent averages. Proofs, credit and lower endpoint in README.md.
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


def upper_bound():
    Q = 4000000

    def ceil(n, d):
        return (n + d - 1) // d

    # Spacing in units of 1/1000 and mean point count in units of 1/Q.
    d = 786
    mu = 4064055

    exp = None

    def init():
        nonlocal exp
        t = np.arange(5 * Q + 1, dtype=np.int64)
        scale = 10**11
        v = scale + 0 * t
        for i in range(38, 0, -1):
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
        # Whole-triangle enclosures. Integrate clipped chord widths by trapezoids.
        X, Y = points(n)
        M = 6 * n
        B = 1000
        assert M % 2 == 0 and sgn in (-1, 1)
        R = (M * 1000 * B + (d - 1 if sgn > 0 else 0)) // d + sgn * (2 * B)
        assert 5 * R >= 6 * M * B
        # The true perturbed radius is >=6M/5 too, so |r'| is at most 3.
        rt = np.array(
            [isqrt((R**2 * 3 - (i * B) ** 2) // 3) for i in range(2 * M + 1)]
        ) + (sgn > 0)
        i = np.arange(-M, M + 1)
        w = np.minimum(M // 2, M - abs(i)) * B
        tab = np.empty((M + 1, M + 1), dtype=np.int32)
        x = (np.arange(M + 1) - M // 2) * B
        for j in range(M + 1):
            t = M * B - rt[abs(i - j)]

            def part(p):
                v = np.sort(p)
                k = np.searchsorted(v, x)
                return k * x - np.r_[0, np.cumsum(v)][k]

            s = part(t - w) - part(t + w) + sgn * 12 * B
            tab[j] = (s * 2 * Q + (3 * B * M * M - 1 if sgn > 0 else 0)) // (
                3 * B * M * M
            )
        return tab[abs(Y), X + M // 2].astype(np.int64).clip(0, Q)

    def extent(M, delta, scale=1):
        # Exact integer part of the horizontal reach in centroid units.
        R = M * 1000 * scale + delta * d
        a = d * scale
        assert 3 * R**2 >= (2 * M * a) ** 2
        return np.array(
            [isqrt((3 * R**2 - (i * a) ** 2) // (3 * a**2)) for i in range(2 * M + 1)]
        )

    def band_marks(n, bands):
        # Bounds on mean areas of intersection with horizontal bands.
        M, B = 6 * n, 128
        assert d <= 800 and mu <= 9 * Q // 8 and M <= 5400
        assert 2 * M % bands == 0 and bands % 4 == 0
        h = 2 * M // bands
        X, Y = points(n)
        assert (Y % 3 == 0).all() and (X % 3 != 0).all()
        sg = np.where(X % 3 == 2, 1, -1)
        rt = np.array(
            [
                isqrt(((3 * (M * 1000) ** 2 - (j * d) ** 2) * B**2) // (3 * d**2))
                for j in range(2 * M + 1)
            ]
        )
        left = np.empty((2 * M // 3 + 1, M + 1), dtype=np.int64)
        right = np.empty_like(left)
        x = (np.arange(M + 1) - M // 2) * B

        def traps(p):
            v = np.sort(p)
            k = np.searchsorted(v, x)
            t = 2 * (k * x - np.r_[0, np.cumsum(v)][k])
            return t - np.maximum(0, x - p[0]) - np.maximum(0, x - p[-1])

        u, v = X + M // 2, (Y + M) // 3
        result = []
        for first in range(-M, M, h):
            i = first + np.arange(h + 1)
            w = np.minimum(M // 2, M - abs(i)) * B
            for r in range(2 * M // 3 + 1):
                t = M * B - rt[abs(i - (3 * r - M))]
                left[r] = traps(t - w)
                right[r] = traps(t + w - 1)
            mean = 3 * left[v, u] - right[v, u - 2 * sg]
            mean -= right[v - 1, u + sg] + right[v + 1, u + sg]
            loss = 3 + ceil(15 * h, M)
            mean = (mean - 6 * B * loss) * Q // (9 * B * M**2)
            result.append(np.maximum(0, mean).astype(np.int32))
        return np.array(result)

    def strip_gain(n, bands=8, spacing=64, splits=4, levels=18):
        assert 6 * n >= 2700
        marks = band_marks(n, bands)
        total = marks.sum(0)
        assert total.max() <= Q and sum(int(x.max()) for x in marks) <= Q
        assert Q % spacing == 0
        log("mean and scale", mu, Q)
        N = len(total)
        # Nested cuts by total mark, with cumulative lower factors.
        cs = np.minimum((total * levels - 1) // Q, levels - 1).clip(0)
        atten = [0] * levels
        prior = Q
        for j in reversed(range(levels)):
            sel = cs <= j
            if not sel.any():
                continue
            cut = ceil((j + 1) * Q, levels)
            bound = sum(int(a[sel].max()) for a in marks)
            v = max(prior, int(plus(mu * (2 * Q - cut - bound) // (2 * Q))))
            atten[j] = v - prior
            prior = v

        def poly(x, y, up):
            # Sum r=1..5 of mu^(r+1)/(r+1)! times
            # sum t=0..r x^(r-t) y^t, where y counts strict priority.
            def rnd(a, b):
                return ceil(a, b) if up else a // b

            p, q = rnd(x * Q, N), rnd(y * Q, N)
            factor, power, val = Q, Q, mu
            out = np.zeros_like(x)
            for r in range(1, 6):
                val = rnd(val * mu, (r + 1) * Q)
                power = rnd(power * q, Q)
                factor = rnd(factor * p, Q) + power
                out += rnd(val * factor, Q)
            return out

        x, y = points(n)
        arc = x - extent(6 * n, 0)[abs(y)]
        rank = np.empty_like(arc)
        rank[np.argsort(arc)] = np.arange(N) * splits // N

        def pair(j, s):
            classes = rotate(rank, -j)
            group = rotate(cs, s - j)
            index = classes * levels + group
            weights = np.array(atten, dtype=np.int64)
            if j == s:
                weights[-1] += Q
            assert weights.sum() <= 4 * Q

            def part(a, up):
                # Round other marks up when subtracting, and the winning mark down.
                lower = a // spacing
                upper = (a + spacing - 1) // spacing
                other, first = (upper, lower) if up else (lower, upper)
                width = int(upper.max()) + 1
                mat = np.bincount(
                    index * width + other, minlength=splits * levels * width
                )
                mat = mat.reshape(splits, levels, width)
                np.cumsum(mat, axis=1, out=mat)
                np.cumsum(mat, axis=2, out=mat)
                prev = np.zeros((levels, width), dtype=np.int64)
                for i in reversed(range(splits)):
                    curr = prev + mat[i]
                    mass = poly(curr[:, -1:], prev[:, -1:], up)
                    less = poly(curr[:, :-1], prev[:, :-1], not up)
                    gain = np.maximum(0, mass - less)
                    rows = np.cumsum(gain[:, ::-1], axis=1)[:, ::-1]
                    # A discarded rounding unit is never put on the wrong side.
                    weighted = rows * weights[:, None]
                    adj = np.cumsum(weighted[::-1], axis=0)[::-1]
                    mat[i, :, :-1] = ceil(adj, Q) if up else adj // Q
                    mat[i, :, -1] = 0
                    prev = curr
                return mat.reshape(-1, width)[index, first]

            result = -part(total, True)
            for a in marks:
                result += part(a, False)
            return rotate(np.maximum(0, result * spacing // Q), j)

        fields = {}

        def gains(inds):
            r = np.zeros(N, dtype=np.int64)
            for i in inds:
                for s in inds:
                    if (i, s) not in fields:
                        fields[i, s] = pair(i - 1, s - 1)
                    r += fields[i, s]
            return r[None, :]

        return total - ceil(10 * Q, (6 * n) ** 2), gains

    def prefix(a):
        for i in range(a.ndim):
            np.cumsum(a, axis=i, out=a)
        return a

    def geometry(n, m, al):
        # mandatory. group Y in coarse rows, X columns
        x, y = points(n)
        M = 6 * m
        p = (y + 6 * n) * m // n
        q = (x + 3 * n) * m // n
        bins = p * (M + 1) + q
        X, Y = points(m)
        order = np.argsort(al)
        X, Y = X[order], Y[order]
        i = np.arange(2 * M)
        # for any pair: horizontal reach floor
        rt = extent(M, -2 * (n + m), n)

        def indices(a, b):
            xx = X[a:b, None]
            vert = abs(2 * (i - M - Y[a:b, None]) + 1)
            lower = (rt[(vert + 1) // 2] + xx - M // 2).clip(0, M) - 1
            return (lower % (M + 1)).astype(np.uint16)

        # Cache only the column. Row offsets are fixed.
        assert M < 2**16 and 2 * M * (M + 1) < 2**31
        row = (i * (M + 1)).astype(np.int32)
        pairs = [indices(j, j + 1024) for j in range(0, len(X), 1024)]

        def penalty(a, high):
            sums = np.zeros(2 * M * (M + 1), dtype=np.int64)
            np.add.at(sums, bins, a)
            sums = np.cumsum(sums.reshape(2 * M, -1), axis=1)
            sums[:, M] = 0
            size = np.searchsorted(al[order], high, side="right")
            q = np.zeros_like(al)
            for idx in range(0, size, 1024):
                z = pairs[idx//1024][:size-idx]
                q[order[idx:idx+len(z)]] = sums.ravel()[z + row].sum(1)
            return q // len(x)

        return penalty

    def singleton_setup(n, m, sub, al, au):
        assert n % sub == 0 and sub % m == 0
        scale, jump = n // sub, sub // m
        M = 6 * n
        x, y = points(sub)
        X, Y = points(n)
        # Coarse triangle containing each singleton source triangle.
        xx, yy = x[: sub**2], y[: sub**2]
        a, b = xx + yy, xx - yy
        den = 6 * jump
        s, t = a // den, b // den
        up = a % den + b % den < den
        assert ((a % den != 0) & (b % den != 0) & (a % den + b % den != den)).all()
        j = s + t
        ids = j * (j + 1) // 2 + s + (~up) * (m * (m + 1) // 2)
        assert ids.max() < m * m
        parent = np.concatenate([ids + r * m * m for r in range(6)])
        assert (np.bincount(parent) == jump**2).all()
        lower = np.maximum(areas(sub, -1), al[parent])
        upper = np.minimum(areas(sub, 1), au[parent])
        assert (lower <= upper).all()
        x = (x * scale).astype(np.int32)
        y = (y * scale).astype(np.int32)
        rows = M * 2 // 3 + 1
        row = np.arange(rows, dtype=np.int32) * 3 - M
        grid = ((Y + M) // 3) * (M + 1) + X + M // 2
        offset = np.arange(rows, dtype=np.int32) * (M + 1)
        assert (Y % 3 == 0).all() and len(np.unique(grid)) == len(grid)

        def reach(e):
            return extent(M, e * (2 + 2 * scale)).astype(np.int32)

        inner, outer = reach(-1), reach(1)

        def envelope(aa, ids, out):
            sums = np.zeros(rows * (M + 1), dtype=np.int64)
            sums[grid+1] = aa
            sums = sums.reshape(rows, M + 1)
            np.cumsum(sums, axis=1, out=sums)
            r = outer if out else inner
            q = np.empty(len(ids), dtype=np.int64)
            for i in range(0, len(ids), 1024):
                sel = ids[i : i + 1024]
                horiz = r[abs(y[sel, None] - row)]
                pos = (horiz + x[sel, None] - M // 2 + 1).clip(0, M)
                hint = pos + offset
                q[i : i + 1024] = sums.ravel()[hint].sum(1)
            return ceil(q, (6 * n * n)) if out else q // (6 * n * n)

        return parent.astype(np.int32), lower, upper, envelope

    def W(f, al, penalty, B, H, K, delta, subdata):
        """Equation (3). Tangents at arbitrary reference sets, certified for every hit region."""
        k, lenf = f.shape
        scale = H**k * lenf
        # independent rounding to next grid points
        z = ceil(f * B * H, Q)
        assert z.min() > 0 and z.max() < B * H
        assert (B + 1) ** k < 2**31 and H ** (k + 1) < 2**31
        w = (z % H).astype(np.int32)
        base = (z // H).astype(np.int32)
        del z
        sh = (B + 1,) * k
        correction = ceil(24 * k * Q, 6 * lenf)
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
        if k == 1:
            order = np.argsort(-f[0])
        else:
            n = isqrt(lenf // 6)
            xp, yp = points(n)
            order = np.argsort(xp - extent(6 * n, 0)[abs(yp)])
            del xp, yp
        W = np.full_like(al, -Q)
        parent, lower, upper, envelope = subdata
        singles = {0: np.full_like(lower, -Q)}
        if k == 1:
            singles[-1] = singles[0].copy()

        def e(s):
            return exp[mu * (scale - s) // scale] + 2

        # Counts 2 through 6, requiring a hit by the first point in the best class.
        saving = delta.sum(0) * mu // Q
        saving = saving * exp[(k + 1) * mu] // Q
        whole = e(total)
        count = np.zeros(lenf, dtype=np.int64)
        for i in range(K):
            if ceil((i+1)*Q, K) < al.min(): continue
            if i%15==0:log("interval",i)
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
            score = ceil((score + 2) * mu, Q) - saving
            assert 0 <= score.min() and score.max() <= Q + 100
            # Optional loss from the mandatory part of the hit region
            val = Q
            high = ceil((i + 1) * Q, K)
            for shift in (
                [0, 60000, 140000, 250000, 400000]
                if B == 960
                else ([0, 140000] if k == 3 else [0])
            ):
                # Shifts are in millionths. Every chosen quantile is valid.
                ind = lenf - 1 - max(0, t - shift * (Q // 10**6)) * lenf // Q
                v = np.partition(score, ind)[ind]
                extra = ceil(int(np.maximum(score - v, 0).sum()), lenf)
                J = penalty(np.maximum(v - score, 0), high) if B == 960 or k == 3 else 0

                def objective(x, v=v):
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
            # For exactly one parent point the hit set is also bounded from above.
            v = int(mu) * int(exp[mu * t // Q]) // (Q * 2**k)

            def line(x, v=v):
                return ceil(v * x, Q) - (Q - exp[mu * x // Q] - 2) // (2**k)

            pick = np.flatnonzero((lower <= high) & (upper >= i * Q // K))
            allowance = np.maximum(
                line(np.maximum(lower[pick], i * Q // K)),
                line(np.minimum(upper[pick], high)),
            )
            for j in [0, -1] if k == 1 else [0]:
                field = rotate(score, j)
                hi = envelope(np.maximum(field - v, 0), pick, True)
                lo = envelope(np.maximum(v - field, 0), pick, False)
                one = const + correction + hi - lo + allowance
                one = np.minimum(val[parent[pick]], one)
                singles[j][pick] = np.maximum(singles[j][pick], one)
        assert val.max() < 0  # A is the entire cell for children of the seed
        return W, list(singles.values())

    def upper(n=600, m=100):
        init()
        log("init done")
        b = Fraction(1899, 1000)
        assert (
            4 * Fraction(d, 1000) ** 2 < 3
            and 3 * (b * Fraction(d, 1000) ** 2) ** 2 > 4 * Fraction(mu, Q) ** 2
        )
        assert 7 * Q // 10 < mu <= 9 * Q // 8 and exp[mu] + 2 < Q // 2
        a, u = strip_gain(n)
        al, au = areas(m, -1), areas(m, 1)
        assert 0 < al.min() and au.max() <= Q and np.all(al <= au)
        assert 0 < a.min() and a.max() <= Q
        f = exp[a * mu // Q] + 2
        f = np.array([np.roll(f, i * n * n) for i in [-1, 0, 1]])
        subdata = singleton_setup(n, m, m * 3, al, au)
        log("geometry prep")
        mess = messages(m, al, au)
        log("messages",int(mess[0].mean()),int(mess[1].mean()))
        pen = geometry(n, m, al)
        for j in [1, 3, 0, 2]:
            inds = [[1], [0, 1], [0, 2], [0, 1, 2]][j]
            log("start", j)
            res, singles = W(
                f[inds],
                al,
                pen,
                [400, 960, 140, 68][j],
                [256, 128, 128, 64][j],
                [25,48,16,39][j],
                u(inds),
                subdata,
            )
            log("start tests", j)
            gaps = []
            for w1 in singles:
                assert (w1 <= res[subdata[0]]).all() and w1.min() > -(Q // 10)
                log("single gain mean", int((res[subdata[0]] - w1).sum()) // len(w1))
                gaps.append(test(m, res, al, au, mess, w1, subdata))
            gap = min(gaps)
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
        v = extent(M, -4 if hit else 4)
        # hit x_b <= x_a - M + v
        bins = (M + y) * (M + 1) + M // 2 + x
        # Only occupied rows contribute. Cache the prefix indices for repeated calls.
        assert len(np.unique(bins)) == len(bins)
        i = np.unique(M + y)

        def block(t):
            end = (v[abs(y[t, None] + M - i)] + x[t, None] - M // 2).clip(-1, M - 1)
            return ((end % (M + 1)) + i * (M + 1)).astype(np.int32)

        indices = [block(slice(j, j + 1024)) for j in range(0, len(x), 1024)]

        def apply(f):
            rows = np.zeros((2 * M + 1) * (M + 1), dtype=np.int64)
            rows[bins] = f
            rows = np.cumsum(rows.reshape(-1, M + 1), axis=1)
            rows[:, M] = 0
            a = np.concatenate([rows.ravel()[idx].sum(1) for idx in indices])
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

        # The hit mass with empty exterior, for each query, is
        # bounded using either an average or the maximum over inserted points.
        def integral(f):
            return rotate(inside(rotate(f, 3)), 3)

        def above(t):
            return ceil(Q * Q, exp[t])

        em = np.maximum(0, plus(z) - Q)

        def interior(g, single, dmin):
            first = integral(g * single // Q) * mu // Q
            ser = z // 2 + z * z // (6 * Q) + (z * z // Q) * z // (24 * Q)
            avg = integral(g) * ser // Q * mu // Q
            low, high = int(g.min()), int(g.max())
            mx = low * np.maximum(0, em - z) // Q
            for i in range(1, 7):
                t = low + (high - low) * i // 6
                prev = low + (high - low) * (i - 1) // 6
                mass = np.minimum(hit_area, integral(Q * (g >= t)))
                others = above(ceil(mu * (hit_area - mass), Q))
                coeff = np.maximum(0, plus(z) - others - ceil(mu * mass, Q))
                mx += (t - prev) * coeff // Q
            return first + dmin * np.maximum(mx, avg) // Q

        # For insertion into a NONEMPTY set, account for compulsory overlap.
        def shared():
            M = 6 * m
            x, y = points(m)
            a, b = M // 2, M // 2
            result = []
            rt = extent(M, -2)
            roots = np.fromiter((isqrt(Q * i) for i in range(Q + 1)), dtype=np.int64)
            for i in range(6):
                target = Q * (x + M - a <= rt[abs(y - b)])
                result.append(roots[inside(target)])
                a, b = (a - b) // 2, (3 * a + b) // 2
            return result

        roots = shared()

        def improve_single(fl, high):
            if not fl:
                return np.full_like(al, Q)
            a = np.array(
                [[rotate(roots[(i - j) % 6], j) for j in fl] for i in range(6)]
            )
            total = (a.min(axis=0) ** 2).sum(axis=0) // Q
            weights = [[1] * len(fl)]
            if len(fl) == 2:
                weights += [[j, 8 - j] for j in range(1, 8) if j != 4]
            for weights_i in weights:
                proj = sum(w * a[:, k] for k, w in enumerate(weights_i)).min(axis=0)
                total = np.maximum(
                    total, proj**2 // (Q * sum(w * w for w in weights_i))
                )
            assert total.min() >= 0 and (total <= high).all()
            return exp[ceil(mu * (high - total), Q)]

        plans = {}

        def prepare(fl):
            if fl in plans:
                return plans[fl]
            low = sum((rotate(al, j) for j in fl), np.zeros_like(al))
            high = sum((rotate(au, j) for j in fl), np.zeros_like(al))
            dmin = exp[mu * len(fl)]
            single = exp[ceil(mu * high, Q)]
            inc = improve_single(fl, high)
            du = np.minimum(Q, exp[mu * low // Q] + 2)
            lower, upper = int(du.min()) - 1, int(du.max())
            R = 16 if fl else 1
            # Bound the total exterior deficit by summing all suffixes.
            tail = np.zeros_like(al)
            denom, amount = 0, 0
            tests = []
            L = dmin * em // Q
            for j in range(R, 0, -1):
                u = lower + (upper - lower) * j // R
                left = lower + (upper - lower) * (j - 1) // R
                mask = Q * (du > left)
                b = np.minimum(Q, ceil(int(mask.sum()), len(du)) - integral(mask))
                top = np.maximum(tail, above(ceil(mu * b, Q)) - Q)
                weight = top - tail
                tail = top
                bonus = integral(np.maximum(0, u * inc // Q - dmin))
                insertion = L + mu * bonus // Q
                denom = denom + weight * u
                amount = amount + weight * insertion
                tests.append((amount // Q, np.maximum(1, ceil(denom, Q))))
            plans[fl] = single, dmin, tests
            return plans[fl]

        def update(oldh, oldt, last=False):
            def message(side, heading, upstream):
                rates = []
                for bits in range(1 << len(side)):
                    fl = tuple(s for j, s in enumerate(side) if bits & (1 << j))
                    g = rotate(oldh, heading) if upstream else np.full_like(al, Q)
                    for s in side:
                        if s not in fl:
                            g = g * rotate(oldt, s) // Q
                    single, dmin, tests = prepare(fl)
                    extra = interior(g, single, dmin)
                    bound = 64 * Q
                    for num, den in tests:
                        bound = np.minimum(bound, (extra + num) * Q // den)
                    rates.append(odds(bound))
                return np.minimum.reduce(rates)

            if last:
                return oldh, rotate(message([2, 3, 4], 3, False), 3)
            incoming = np.minimum.reduce(
                [
                    message([j for j in (i - 1, i, i + 1) if j], i, True)
                    for i in (0, 1, -1)
                ]
            )
            outgoing = rotate(message([2, 3, 4], 3, False), 3)
            return np.maximum(oldh, incoming), np.maximum(oldt, outgoing)

        for turn in range(4):
            h, t = update(h, t)
            log("round",turn)
        # FIFO exploration. The side component at the parent has at
        # most one generation of already tested children.
        fresh = (Q - exp[mu * al // Q] - 2) * Q // (Q - exp[mu])
        assert 0 < fresh.min() and fresh.max() <= Q
        t = np.maximum(t, update(h, fresh, True)[1])
        return h, t

    def test(m, w, al, au, mess, w1, subdata):
        """Upper-bound the numerator of (4), multiplied by exp(mu), for 12 histories."""
        minimum = 10**10
        h, t = mess
        M = len(w)
        assert h.min() >= 0 and t.min() >= 0 and h.max() <= Q and t.max() <= Q
        assert w.min() > -(Q // 10) and w.max() < (Q // 10)
        # W has scale Q. Credits and residuals have scale Q*S = 10**9.
        S = 250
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
        def missed_tail(f, amount, mean):
            # The pointwise maximum dominates the average. Integrate the
            # layerwise surplus over that average for counts 2, 3 and 4.
            x = mu * amount // Q
            v = (
                x // 2
                + (x * x // Q) // 6
                + ((x * x // Q) * x // Q) // 24
                + (((x * x // Q) * x // Q) * x // Q) // 120
            )
            val = mean * v // Q
            high = int(f.max())
            left = 0
            previous = amount
            for lev in range(1, 24 + 1):
                right = lev * high // 24
                if right == left:
                    continue
                above = rotate(outside(rotate((f >= right).astype(np.int64) * Q, 3)), 3)
                below = np.maximum(0, amount - previous - 1)
                y = mu * below // Q
                h = Q // 2 + (x + y) // 6 + ((x * x + x * y + y * y) // Q) // 24
                val += (right - left) * (above * y // Q * h // Q) // Q
                previous = above
                left = right
            return val

        amountj = {}
        bonus = {}
        multis = {}
        missgood, missbad = {}, {}
        # Normalized average on far cell triangles certified missed.
        def missed_by(f, j):
            return rotate(outside(rotate(f, 3-j)), 3)
        for j in [-2, -1, 1, 2]:
            # missing target weighted by good, Y to left given target on right
            f = rotate(good * S, -j)
            missed = rotate(outside(rotate(f, 3)), 3)
            amount = rotate(outside(rotate((f > 0).astype(np.int64) * Q, 3)), 3)
            # (exp(a)-1)/a >= 1+a/2+a^2/6
            amountj[j] = amount
            a = mu * amount // Q
            contrib = missed * (Q + a // 2 + a * a // (6 * Q)) // Q
            if abs(j) == 1:
                contrib = np.maximum(contrib, missed + missed_tail(f, amount, missed))
            bonus[j] = rotate(outside(contrib), j)
            missgood[j] = contrib
            ab = missed_by((w >= 0).astype(np.int64) * Q, j) * mu // Q
            missbad[j] = ab//2 + ab*ab//(6*Q) + (ab*ab//Q)*ab//(24*Q)
            multis[j] = a // 2 + a * a // (6 * Q) + (a * a // Q) * a // (24 * Q)
        maxima = {}

        def rank_score(incoming, heading):
            # Conditional on a specified highest-ranked good point,
            # lower ranks remain independent Poisson counts.
            key = incoming, heading
            if key not in maxima:
                arr = rotate(h if incoming else t, heading)[g]
                best = arr.copy()
                prev = 0
                for step in range(1, 33):
                    v = step * Q // 32
                    occupied = arr >= v
                    earlier = np.cumsum(occupied) - occupied
                    prob = np.maximum(0, Q - exp[mu * earlier // M] - 2)
                    best += np.maximum(0, v - np.maximum(prev, arr)) * prob // Q
                    prev = v
                assert (best <= Q).all()
                maxima[key] = best
            return maxima[key]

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
                q = rotate(h, i)
                for c in sides:
                    if c not in fl:
                        q = q * rotate(t, c) // Q
                if fl and (w>=0).any():
                    # Retain both side savings with a product correction.
                    order = np.argsort(-r)
                    order = order[w[order]>=0]
                    joint = []
                    cut = np.zeros(len(order), dtype=np.int64)
                    for j in fl:
                        reached = rotate(al, j)[order]
                        savings = np.zeros_like(cut)
                        for v in range(1, 33):
                            left = (v - 1) * Q // 32
                            right = v * Q // 32
                            mask = reached >= right
                            number = np.cumsum(mask) - mask
                            prob = np.maximum(0, Q - exp[mu * number // M] - 2)
                            step = exp[ceil(mu * np.maximum(0, left - reached), Q)]
                            step -= exp[mu * np.maximum(0, right - reached) // Q] + 2
                            savings += prob * np.maximum(0, step) // Q
                        floor = exp[ceil(mu*(Q-reached),Q)]
                        joint.append((savings,floor))
                        cut = np.maximum(cut,savings)
                    if len(joint)==2:
                        (a1,b1),(a2,b2)=joint
                        cut = np.maximum(a1 + b1*a2//Q, a2 + b2*a1//Q)
                        cut = np.minimum(Q,cut)
                    assert (cut <= Q).all()
                    rr = plus(mu * np.arange(len(order), dtype=np.int64) // M)
                    coeff = np.maximum(0,r[order]) + (np.minimum(0,r[order])+credit*Dmin//Q)*q[order]//Q
                    assert (coeff>=0).all()
                    saved = avg(coeff*cut//Q*rr//Q)*mu
                    total -= saved
                # singleton correction
                extra = sum([bonus[x] for x in fl], np.zeros(M, dtype=np.int64))
                add = extra * mu // Q * mu // Q
                assert 0 <= add.min() and add.max() < 10**9
                fac = np.maximum(credit, add)
                slope = add * Q // fac
                add = plus(slope) * (add + (Q - slope) * credit // Q) // Q - credit
                add = np.maximum(0, add)
                total -= avg(np.minimum(np.maximum(0, r), Dmin * add // Q)) * mu
                # Integrate negative residuals on nonempty bad configurations.
                bad = w >= 0
                rebate = np.sort((np.maximum(-r[bad], 0) * q[bad]) // Q)
                weights = plus(mu * np.arange(len(rebate), dtype=np.int64) // M)
                total -= avg(rebate * weights // Q) * mu
                saving = np.maximum(0, Dmin * add // Q - np.maximum(0, r))
                total -= avg((saving * q // Q)[bad]) * mu
                # Mixed lists with two or more bad points. Both groups
                # can miss the same target. The weight q remains valid
                # independent of the residual sign after the insertion.
                mixed = 0
                for j in fl:
                    mq = missed_by(q * bad, j)
                    shared = (missgood[j] * mq // Q) * missbad[j] // Q
                    mixed += avg(shared)
                mixed = mixed * mu // Q * mu // Q * mu // Q
                total -= mixed * Dmin
                # The exact singleton-parent correction also reduces positive residuals.
                parent, lower, upper, _ = subdata
                low = sum((rotate(lower, c) for c in fl), np.zeros_like(w1))
                high = sum((rotate(upper, c) for c in fl), np.zeros_like(w1))
                Dhi = exp[mu * low // Q] + 2
                Dlo = exp[ceil(mu * high, Q)]
                term = w * np.where(w >= 0, D, Dl)
                fine = w1 * np.where(w1 >= 0, Dhi, Dlo)
                benefit = (term[parent] - fine) * S // Q
                assert benefit.min() >= 0
                above = np.maximum(0, r - Dmin * add // Q)[parent]
                first = np.minimum(benefit, above)
                total -= (
                    int((first + (benefit - first) * q[parent] // Q).sum()) // len(w1)
                ) * mu
                # good only, singleton plus tail
                effective = rank_score(True, i)
                for c in sides:
                    if c not in fl:
                        effective = effective * rank_score(False, c) // Q
                assert (effective >= q[g]).all()
                base = mass * Dmin // Q * effective // Q
                base += (Dl[g] - Dmin) * q[g] // Q
                neg = avg(good[g] * base) * S * mu // Q
                # In the good-only tail, integrate the first extra power of
                # missed area with the average of the nonnegative point scores.
                for j in fl:
                    part = rotate(good * S * q // Q, -j)
                    missed = rotate(outside(rotate(part, 3)), 3)
                    amount = amountj[j]
                    tail = missed * multis[j] // Q
                    if i == 0 and len(fl) == 2:
                        tail = np.maximum(tail, missed_tail(part, amount, missed))
                    gain = avg(tail)
                    gain = gain * mu // Q * mu // Q
                    neg += gain * Dmin
                log("history", i, fl, "gap", (neg-total)//Q)
                assert neg > total, (i, fl, neg, total)
                minimum = min(minimum, (neg - total) // Q)
        return minimum

    return upper()


if __name__ == "__main__":
    lo = Fraction(3849, 5000)
    assert 27 * lo**2 < 16
    hi = upper_bound()
    print(json.dumps({"interval": [str(lo), str(hi)]}))
