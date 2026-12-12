"""A continuous interval cover for periodic sinks of the classical Henon map: no sink of least period <= LIMIT in Q.

Extension of the verifier of PR #262446 by jaykobdetar (Apache-2.0), commit 580e1dd0399076a7eb34b14b2664dcfb03ef92fa,
which builds on the maximum-amplitude tangent observation of PR #242178 (laurilehtinen). Every exclusion test (relax,
arc, strip/mark, the weighted residual test and its integer version exact, the periodic folding) is theirs. Changes:
  * projection(): the weighted residual sum is evaluated in double-double binary64 with an explicit error bound
    (weighted_residual), instead of extended precision, after a binary64 first stage with an a-priori error bound
    that decides most columns; the program needs only IEEE binary64;
  * arc(): the same IEEE operations in the same order, written into reused buffers (bitwise identical results);
  * groups are kept as lists of column chunks (no hstack copy of the whole window), and the residual is evaluated in
    blocks of 4096 columns (memory only; columns are independent);
  * WINDOW = 101 (instead of 97), LIMIT = 103 (instead of 102), BATCH = 4000; all three are heuristic choices.
See README.md for the error analysis of the residual and the checks of these changes.
"""

import json
from collections import defaultdict

import numpy as np

WINDOW = 101
LIMIT = 103

BOUND = 1.33
minimum, maximum = np.minimum, np.maximum
ARCPAD = 8.0e-15

RADPAD = 5.0e-16
SMALL = 1.0e-190
BATCH = 4000


def pick(lower, upper, t):
    ids = np.flatnonzero(t)
    return lower.take(ids, axis=1, mode="clip"), upper.take(ids, axis=1, mode="clip")


def relax(lower, upper, alive, count, forward):
    # Propagate the delay equation and its signed square roots. Coordinates
    # are in reverse order if forward is false.
    for i in range(1, min(len(lower) - 1, count + 1)):
        lo = lower[i]
        hi = upper[i]
        lp = lower[i - 1]
        hp = upper[i - 1]
        ln = lower[i + 1]
        hn = upper[i + 1]
        if forward:
            z = 1 + 0.3 * hp
            t = 1 + 0.3 * lp
            xlo = t - hn
            xhi = z - ln
        else:
            z = 1 - lp
            t = 1 - hp
            xlo = t + 0.3 * ln
            xhi = z + 0.3 * hn
        rlo = np.sqrt(maximum(0, (xlo - 1e-14) / 1.4))
        rhi = np.sqrt(maximum(0, (xhi + 1e-14) / 1.4))
        lo[:] = maximum(lo, np.where(lo >= 0, rlo, -rhi))
        hi[:] = minimum(hi, np.where(hi <= 0, -rlo, rhi))
        alive &= (lo <= hi) & (xhi >= -1e-14)
        # Clipping protects even the discarded columns against overflow.
        minimum(lo, BOUND, out=lo)
        maximum(hi, -BOUND, out=hi)
        min_square = 1.4 * maximum(maximum(lo, -hi), 0) ** 2
        max_square = 1.4 * maximum(hi, -lo) ** 2
        if forward:
            ln[:] = maximum(ln, t - max_square - 1e-14)
            hn[:] = minimum(hn, z - min_square + 1e-14)
        else:
            ln[:] = maximum(ln, (min_square - z - 1e-14) / 0.3)
            hn[:] = minimum(hn, (max_square - t + 1e-14) / 0.3)
        alive &= ln <= hn
        minimum(ln, BOUND, out=ln)
        maximum(hn, -BOUND, out=hn)


def arc(lower, upper, alive, forward):
    # Enclose the previous variable by me + slope * (x-m) +- rad
    b = 0.3 if forward else -1.0
    s = 1.0 if forward else -0.3
    slope = 0.0
    offset = (lower[0] + upper[0]) * 0.5
    rad = maximum((upper[0] - lower[0]) * 0.5, 0.0) + RADPAD
    m = (lower[1] + upper[1]) * 0.5
    r = maximum((upper[1] - lower[1]) * 0.5, 0.0) + RADPAD
    for i in range(1, len(lower) - 1):
        B = b * slope - 2.8 * m
        A = 1 - 1.4 * m * m + b * offset - 0.7 * r * r
        E = abs(b) * rad + 0.7 * r * r + ARCPAD + 6.0e-15 * r
        lo = lower[i + 1]
        hi = upper[i + 1]
        span = (abs(B) * r + E) * (1.0 + 1.2e-15) + 2e-15
        if forward:
            lo[:] = maximum(lo, A - span)
            hi[:] = minimum(hi, A + span)
        else:
            lo[:] = maximum(lo, (-span - A) / 0.3)
            hi[:] = minimum(hi, (span - A) / 0.3)
        alive &= lo <= hi
        # In the following pass only columns with ok=True matter.
        minimum(lo, BOUND, out=lo)
        maximum(hi, -BOUND, out=hi)
        next_mid = (lo + hi) * 0.5
        next_rad = maximum((hi - lo) * 0.5, 0.0) + RADPAD
        # Pivot only when useful. The other choice is a constant enclosure.
        take = (abs(B) >= (0.125 if forward else 0.0375)) & (E < abs(B) * r)
        recip = 1.0 / np.where(take, B, 1.0)
        mid = m + (s * next_mid - A) * recip
        take &= abs(mid) < 2.75
        slope = np.where(take, s * recip, 0.0)
        offset = np.where(take, mid, m)
        rad = np.where(take, (E + 2e-15) * abs(recip) + 6e-15, r)
        delta = abs(slope) * next_rad + rad + 5e-15
        lower[i] = maximum(lower[i], offset - delta)
        upper[i] = minimum(upper[i], offset + delta)
        alive &= lower[i] <= upper[i]
        minimum(lower[i], BOUND, out=lower[i])
        maximum(upper[i], -BOUND, out=upper[i])
        m = next_mid
        r = next_rad


def strip(lower, upper, b, c):
    # A t_{i-1} = J t_i +- E. Keep it homogeneous even at a vanishing pivot.
    A, J, E = 1.0, 0.0, 1.0
    for i in range(1, len(lower) - 1):
        V = c * A
        T = b * J + V * (lower[i] + upper[i])
        W = (
            b * E
            + abs(V) * (upper[i] - lower[i])
            + 1.5e-14 * (abs(J) + abs(A) + E)
            + SMALL
        )
        drop = W > abs(T) + abs(A)
        J = np.where(drop, 0.0, A)
        A = np.where(drop, 1.0, T)
        E = np.where(drop, 1.0, W)
    lose = abs(A) < 1.0e-80
    den = np.where(lose, 1.0, A)
    q = J / den
    r = E / abs(den)
    pad = 2e-15 * (1.0 + abs(q) + r)
    return np.where(lose, -1.0, maximum(-1.0, q - r - pad)), np.where(
        lose, 1.0, minimum(1.0, q + r + pad)
    )


def mark(lower, upper, mark_index, alive):
    l0, h0 = strip(
        lower[: mark_index + 1],
        upper[: mark_index + 1],
        0.3 * (11.0 / 6) ** 2,
        -1.4 * 11 / 6,
    )
    l1, h1 = strip(
        lower[mark_index:][::-1], upper[mark_index:][::-1], 1 / 0.3, 1.4 / 0.3
    )
    lower[mark_index] = maximum(lower[mark_index], (0.55 * l0 - h1) / 2.8 - 1e-14)
    upper[mark_index] = minimum(upper[mark_index], (0.55 * h0 - l1) / 2.8 + 1e-14)
    alive &= (l0 <= h0) & (l1 <= h1) & (lower[mark_index] <= upper[mark_index])


def contract(lower, upper, mark_index, rounds, count=7):
    for _ in range(rounds):
        if not lower.shape[1]:
            break
        alive = np.ones(lower.shape[1], bool)
        relax(lower, upper, alive, count, True)
        relax(lower[::-1], upper[::-1], alive, count, False)
        arc(lower, upper, alive, True)
        arc(lower[::-1], upper[::-1], alive, False)
        if alive.sum() * 1.35 < len(alive):
            lower, upper = pick(lower, upper, alive)
            alive = np.ones(lower.shape[1], bool)
        mark(lower, upper, mark_index, alive)
        if not alive.all():
            lower, upper = pick(lower, upper, alive)
    assert ((lower <= upper) & (lower >= -BOUND) & (upper <= BOUND)).all()
    return lower, upper


def bisect(lower, upper, peak, origin=False):
    x = np.arange(lower.shape[1])
    lo = lower[peak, x]
    hi = upper[peak, x]
    m = (lo + hi) * 0.5
    if origin:
        m = np.where((lo < 0) & (hi > 0), 0.0, m)
    assert ((lo <= m) & (m <= hi)).all()
    left = lower.copy()
    right = upper.copy()
    left[peak, x] = m
    upper[peak, x] = m
    return np.hstack([lower, left]), np.hstack([upper, right])


def gather(parts, n):
    if not parts:
        return np.empty((n, 0)), np.empty((n, 0))
    if len(parts) == 1:
        return parts[0]
    x, y = zip(*parts)
    return np.hstack(x), np.hstack(y)


def selective(lower, upper, mark_index, rounds, depth, width):
    finished = []
    n = len(lower)
    for _ in range(depth):
        if not lower.shape[1]:
            break
        scaled = (upper - lower) / width[:, None]
        peak = scaled.argmax(axis=0)
        use = scaled[peak, np.arange(len(peak))] > 1
        if not use.any():
            break
        if not use.all():
            finished.append(pick(lower, upper, ~use))
            lower, upper = pick(lower, upper, use)
        lower, upper = bisect(lower, upper, peak[use])
        lower, upper = contract(lower, upper, mark_index, rounds)
    finished.append((lower, upper))
    return gather(finished, n)


def widths(n, mark_index):
    a = np.arange(n)
    w = 10 * np.exp(0.63 * maximum(-1.4 * a, -0.38 * (n - 1 - a)))
    w[mark_index] = 1.2 * max(
        np.exp(-0.54 * mark_index), np.exp(-0.19 * (n - 1 - mark_index))
    )
    return w


def fit(lower, upper, mark_index, cyclic):
    """Choose test multipliers. Correctness holds for any finite choice with the right support."""
    n = len(lower)
    c = (lower + upper) * 0.5
    # Multiplier alpha[marked]=1, cancel the other linear terms approximately
    # by solving the tridiagonal equations, with arbitrary fallback pivots.
    v = np.zeros_like(c)
    w = np.zeros_like(c)
    w[mark_index] = 1
    order = (
        range(mark_index - 1, mark_index - n, -1)
        if cyclic
        else [*range(mark_index - 1, 0, -1), *range(n - 2, mark_index, -1)]
    )
    for i in order:
        den = 3 * v[i + 1] - 28 * c[i]
        den = np.where(abs(den) < 1.0e-10, 1.0e-10, den)
        v[i] = 10 / den
        w[i] = -3 * w[i + 1] / den
    a = np.zeros_like(c)
    a[mark_index] = 1
    for i in reversed(order):
        a[i] = v[i] * a[i - 1] + w[i]
    assert np.max(abs(a)) < 1.0e50
    assert cyclic or ((a[0] == 0) & (a[-1] == 0)).all()
    return a


# ---- double-double residual (replaces the extended-precision sum) ----

SPLIT = 134217729.0  # 2^27 + 1


def two_sum(a, b):
    s = a + b
    z = s - a
    e = (a - (s - z)) + (b - z)
    return s, e


def fast_two_sum(a, b):  # requires |a| >= |b| or a == 0
    s = a + b
    e = b - (s - a)
    return s, e


def split(a):
    c = SPLIT * a
    hi = c - (c - a)
    lo = a - hi
    return hi, lo


def two_prod(a, b):
    p = a * b
    ah, al = split(a)
    bh, bl = split(b)
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def dd_add(xh, xl, yh, yl):
    sh, sl = two_sum(xh, yh)
    th, tl = two_sum(xl, yl)
    c = sl + th
    vh, vl = fast_two_sum(sh, c)
    w = tl + vl
    return fast_two_sum(vh, w)


def dd_mul_d(xh, xl, y):
    ch, cl1 = two_prod(xh, y)
    cl2 = xl * y
    th, tl1 = fast_two_sum(ch, cl2)
    tl2 = tl1 + cl1
    return fast_two_sum(th, tl2)


def weighted_residual(a, c):
    """a, c: (n, k) float64 arrays (multipliers, centres). Returns (S_hi, S_lo, eps) per column with
    |sum_i a_i F_i(c) - (S_hi + S_lo)| <= eps (rigorous, see module docstring)."""
    cp = np.roll(c, 1, axis=0)   # c_{i-1}
    cn = np.roll(c, -1, axis=0)  # c_{i+1}
    # F_i in double-double: 10 + 3 c_{i-1} - 10 c_{i+1} - 14 c_i^2
    t1h, t1l = two_prod(np.full_like(cp, 3.0), cp)          # exact
    t2h, t2l = two_prod(np.full_like(cn, -10.0), cn)        # exact
    sqh, sql = two_prod(c, c)                               # exact
    t3h, t3l = dd_mul_d(sqh, sql, -14.0)                    # rel. err <= 2u^2
    fh, fl = dd_add(t1h, t1l, np.full_like(c, 10.0), np.zeros_like(c))
    fh, fl = dd_add(fh, fl, t2h, t2l)
    fh, fl = dd_add(fh, fl, t3h, t3l)
    # T_i = a_i F_i
    th, tl = dd_mul_d(fh, fl, a)
    # pairwise (tree) summation over rows
    while th.shape[0] > 1:
        n = th.shape[0]
        if n % 2:
            th = np.vstack([th, np.zeros((1, th.shape[1]))]); tl = np.vstack([tl, np.zeros((1, tl.shape[1]))]); n += 1
        th, tl = dd_add(th[0:n:2], tl[0:n:2], th[1:n:2], tl[1:n:2])
    S_hi, S_lo = th[0], tl[0]
    # dominating absolute sum: sum_i |a_i| (10 + 3|c_{i-1}| + 10|c_{i+1}| + 14 c_i^2 + 1), rounded up by 1 + 1e-12
    B = (abs(a) * (11.0 + 3.0 * abs(cp) + 10.0 * abs(cn) + 14.0 * c * c)).sum(axis=0) * (1.0 + 1e-12)
    # each T_i: at most 6 double-word operations (16 u^2 each) on quantities bounded by |a_i| B_i; the tree adds at
    # most ceil(log2 n) <= 8 levels of additions on partial sums bounded by B. Total relative factor
    # (6 + 8) * 16 u^2 < 1.8e-30; charge 1e-27.
    eps = 1e-27 * B + 1e-290
    return S_hi, S_lo, eps


TWO_STAGE = True

# ---- arc with the same IEEE operations as #262446, outputs in place ----


def make_arc(BOUND, ARCPAD, RADPAD):
    c1 = 1.0 + 1.2e-15

    def arc(lower, upper, alive, forward):
        b = 0.3 if forward else -1.0
        s = 1.0 if forward else -0.3
        ab = abs(b)
        thr = 0.125 if forward else 0.0375
        n = lower.shape[1]
        f8 = np.float64
        # buffers
        B = np.empty(n, f8); A = np.empty(n, f8); E = np.empty(n, f8); T = np.empty(n, f8)
        U = np.empty(n, f8); R7 = np.empty(n, f8); aB = np.empty(n, f8); span = np.empty(n, f8)
        nm = np.empty(n, f8); nr = np.empty(n, f8); recip = np.empty(n, f8); mid = np.empty(n, f8)
        slope = np.empty(n, f8); offset = np.empty(n, f8); rad = np.empty(n, f8); delta = np.empty(n, f8)
        m = np.empty(n, f8); r = np.empty(n, f8)
        take = np.empty(n, bool); tb = np.empty(n, bool)
        # offset = (lower[0] + upper[0]) * 0.5 ; rad = maximum((upper[0]-lower[0])*0.5, 0.0) + RADPAD
        np.add(lower[0], upper[0], out=offset); np.multiply(offset, 0.5, out=offset)
        np.subtract(upper[0], lower[0], out=rad); np.multiply(rad, 0.5, out=rad)
        np.maximum(rad, 0.0, out=rad); np.add(rad, RADPAD, out=rad)
        np.add(lower[1], upper[1], out=m); np.multiply(m, 0.5, out=m)
        np.subtract(upper[1], lower[1], out=r); np.multiply(r, 0.5, out=r)
        np.maximum(r, 0.0, out=r); np.add(r, RADPAD, out=r)
        first = True
        bs0 = b * 0.0  # b * slope with the initial scalar slope 0.0 (keeps the sign of zero)
        for i in range(1, len(lower) - 1):
            # B = b * slope - 2.8 * m
            np.multiply(m, 2.8, out=T)
            if first:
                np.subtract(bs0, T, out=B)
            else:
                np.multiply(slope, b, out=B); np.subtract(B, T, out=B)
            # A = 1 - 1.4 * m * m + b * offset - 0.7 * r * r
            np.multiply(m, 1.4, out=A); np.multiply(A, m, out=A); np.subtract(1, A, out=A)
            np.multiply(offset, b, out=T); np.add(A, T, out=A)
            np.multiply(r, 0.7, out=R7); np.multiply(R7, r, out=R7); np.subtract(A, R7, out=A)
            # E = abs(b) * rad + 0.7 * r * r + ARCPAD + 6.0e-15 * r
            np.multiply(rad, ab, out=E); np.add(E, R7, out=E); np.add(E, ARCPAD, out=E)
            np.multiply(r, 6.0e-15, out=T); np.add(E, T, out=E)
            lo = lower[i + 1]
            hi = upper[i + 1]
            # span = (abs(B) * r + E) * (1.0 + 1.2e-15) + 2e-15
            np.absolute(B, out=aB)
            np.multiply(aB, r, out=span); np.add(span, E, out=span); np.multiply(span, c1, out=span)
            np.add(span, 2e-15, out=span)
            if forward:
                np.subtract(A, span, out=T); np.maximum(lo, T, out=lo)
                np.add(A, span, out=T); np.minimum(hi, T, out=hi)
            else:
                np.negative(span, out=T); np.subtract(T, A, out=T); np.divide(T, 0.3, out=T)
                np.maximum(lo, T, out=lo)
                np.subtract(span, A, out=T); np.divide(T, 0.3, out=T); np.minimum(hi, T, out=hi)
            np.less_equal(lo, hi, out=tb); np.logical_and(alive, tb, out=alive)
            np.minimum(lo, BOUND, out=lo)
            np.maximum(hi, -BOUND, out=hi)
            # next_mid, next_rad
            np.add(lo, hi, out=nm); np.multiply(nm, 0.5, out=nm)
            np.subtract(hi, lo, out=nr); np.multiply(nr, 0.5, out=nr); np.maximum(nr, 0.0, out=nr)
            np.add(nr, RADPAD, out=nr)
            # take = (abs(B) >= thr) & (E < abs(B) * r)
            np.greater_equal(aB, thr, out=take)
            np.multiply(aB, r, out=T); np.less(E, T, out=tb); np.logical_and(take, tb, out=take)
            # recip = 1.0 / np.where(take, B, 1.0)
            T.fill(1.0); np.copyto(T, B, where=take); np.divide(1.0, T, out=recip)
            # mid = m + (s * next_mid - A) * recip
            np.multiply(nm, s, out=T); np.subtract(T, A, out=T); np.multiply(T, recip, out=T)
            np.add(m, T, out=mid)
            # take &= abs(mid) < 2.75
            np.absolute(mid, out=T); np.less(T, 2.75, out=tb); np.logical_and(take, tb, out=take)
            # slope = np.where(take, s * recip, 0.0)
            np.multiply(recip, s, out=T); slope.fill(0.0); np.copyto(slope, T, where=take)
            # offset = np.where(take, mid, m)
            np.copyto(offset, m); np.copyto(offset, mid, where=take)
            # rad = np.where(take, (E + 2e-15) * abs(recip) + 6e-15, r)
            np.add(E, 2e-15, out=T); np.absolute(recip, out=U); np.multiply(T, U, out=T); np.add(T, 6e-15, out=T)
            np.copyto(rad, r); np.copyto(rad, T, where=take)
            # delta = abs(slope) * next_rad + rad + 5e-15
            np.absolute(slope, out=delta); np.multiply(delta, nr, out=delta); np.add(delta, rad, out=delta)
            np.add(delta, 5e-15, out=delta)
            li = lower[i]; ui = upper[i]
            np.subtract(offset, delta, out=T); np.maximum(li, T, out=li)
            np.add(offset, delta, out=T); np.minimum(ui, T, out=ui)
            np.less_equal(li, ui, out=tb); np.logical_and(alive, tb, out=alive)
            np.minimum(li, BOUND, out=li)
            np.maximum(ui, -BOUND, out=ui)
            m, nm = nm, m
            r, nr = nr, r
            first = False

    return arc


arc = make_arc(BOUND, ARCPAD, RADPAD)


def projection(lower, upper, mark_index, cyclic=True):
    if not lower.shape[1]:
        return np.zeros(0, bool)
    a = fit(lower, upper, mark_index, cyclic)
    R = (upper - lower) * 0.5 + 5e-16
    # hat(Y), a rounded linear coefficient, and a conservative upper bound
    # on the linear term at every site (unchanged from #262446).
    p = np.roll(a, -1, axis=0)
    q = np.roll(a, 1, axis=0)
    c = (lower + upper) * 0.5
    Y = 3 * p - 10 * q - 28 * a * c
    aa = abs(a)
    pad = 1e-13 * (aa + abs(p) + abs(q))
    Rsum = ((abs(Y) + pad + 14 * aa * R) * R + 4.0e-17 * aa).sum(axis=0)
    k = a.shape[1]
    keep = np.ones(k, bool)
    if TWO_STAGE:
        # Stage 1: S = sum_i a_i F_i(c) in plain binary64. Each term has at most 8 roundings and the column sum at
        # most n - 1, so |S - S64| <= gamma_(n+8) sum_i |a_i| (10 + 3|c_(i-1)| + 10|c_(i+1)| + 14 c_i^2) < e64.
        cp = np.roll(c, 1, axis=0)
        cn = np.roll(c, -1, axis=0)
        S64 = (a * (10 + 3 * cp - 10 * cn - 14 * c * c)).sum(axis=0)
        B = (aa * (11.0 + 3.0 * abs(cp) + 10.0 * abs(cn) + 14.0 * c * c)).sum(axis=0) * (1 + 1e-12)
        e64 = (2.0e-16 * (len(lower) + 10)) * B + 1e-290
        v = abs(S64)
        thr = (Rsum + 1e-100) * (1 + 1e-12)
        # proved violation: |S| >= |S64| - e64 > thr (both sides rounded in the safe direction)
        out = v * (1 - 4e-16) > (thr + e64) * (1 + 4e-16)
        # certainly satisfied: |S| <= |S64| + e64 <= Rsum, where the double-double test below keeps the column too
        inside = (v + e64) * (1 + 4e-16) <= Rsum * (1 - 4e-16)
        keep[out] = False
        todo = np.flatnonzero(~(out | inside))
    else:
        todo = np.arange(k)
    # Stage 2 (or the only stage): double-double with a rigorous error bound eps (see weighted_residual), in blocks
    # of columns to bound the memory of the temporaries; columns are independent, so this changes no value.
    for j in range(0, len(todo), 4096):
        ids = todo[j:j + 4096]
        s_hi, s_lo, eps = weighted_residual(a[:, ids], c[:, ids])
        # fl(|s_hi + s_lo| (1 - 4e-16)) is a lower bound of |s_hi + s_lo|; the exact sum exceeds it minus eps.
        value = abs(s_hi + s_lo) * (1 - 4e-16)
        keep[ids] = value <= (Rsum[ids] + eps + 1e-100) * (1 + 1e-12)
    return keep


def exact(lower, upper, mark_index):
    if not lower.shape[1]:
        return np.zeros(0, bool)
    a = fit(lower, upper, mark_index, True)
    assert ((lower <= upper) & (lower >= -1.34) & (upper <= 1.34)).all()
    scale = 1 << 61
    left = (lower * scale).astype(np.int64) - 1
    right = (upper * scale).astype(np.int64) + 1
    c = (left + right).astype(object)
    r = (right - left).astype(object)
    a = (a * (scale / np.max(abs(a), axis=0))).astype(np.int64).astype(object)
    scale *= 2
    assert isinstance(c[0, 0], int) and isinstance(a[0, 0], int)
    Y = (3 * np.roll(a, -1, axis=0) - 10 * np.roll(a, 1, axis=0)) * scale - 28 * a * c
    # Exact integer constant and radius of the weighted equation.
    score = abs((10 * a * (scale * scale) + c * (Y + 14 * a * c)).sum(axis=0))
    spread = (abs(Y) * r + 14 * abs(a) * r * r).sum(axis=0)
    return score <= spread


def _iter_chunks(groups):
    """Pop the groups one by one and yield (mark, chunk lower, chunk upper, total columns of the group)."""
    for mark in list(groups):
        chunks = groups.pop(mark)
        total = sum(cx.shape[1] for cx, _ in chunks)
        while chunks:
            take = [chunks.pop(0)]
            width = take[0][0].shape[1]
            while chunks and width < BATCH:  # merge small chunks into about one batch (bounded copy)
                take.append(chunks.pop(0))
                width += take[-1][0].shape[1]
            x, y = gather(take, take[0][0].shape[0]) if len(take) > 1 else take[0]
            del take
            yield mark, x, y, total


def _iter_sorted_chunks(g):
    for mark_index in sorted(g):
        for x, y in g[mark_index]:
            yield mark_index, x, y


def grow(kmax=WINDOW):
    """Cover the marked phase. All extension choices and cuts are heuristic."""
    ratio, nrounds, depth, bias = 4.65, 2, 3, 0.68
    lower = np.array([[-BOUND], [-0.555], [-BOUND]])
    upper = -lower
    mark_index = 1
    for i in range(3):
        lower, upper = bisect(lower, upper, i, True)
    lower, upper = contract(lower, upper, mark_index, 4)
    groups = {mark_index: [(lower, upper)]}
    for k in range(len(lower) + 1, kmax + 1):
        parts = defaultdict(list)
        for mark, x, y, total in _iter_chunks(groups):
            for a in range(0, x.shape[1], BATCH):
                left = x[:, a : a + BATCH].copy()
                right = y[:, a : a + BATCH].copy()
                if total < 800 or k < 55:
                    prev = np.full(left.shape[1], (mark * ratio < k))
                elif mark <= k / 6:
                    prev = np.ones(left.shape[1], bool)
                elif mark > k / 3.4:
                    prev = np.zeros(left.shape[1], bool)
                else:
                    coef = fit(left, right, mark, False)
                    prev = abs(coef[1]) > bias * abs(coef[-2])
                for before in (False, True):
                    t = prev == before
                    if not t.any():
                        continue
                    pos = 0 if before else k - 1
                    at = mark + int(before)
                    X, Y = pick(left, right, t)
                    X = np.insert(X, pos, -BOUND, axis=0)
                    Y = np.insert(Y, pos, BOUND, axis=0)
                    X, Y = bisect(X, Y, pos, True)
                    X, Y = contract(X, Y, at, nrounds)
                    if k >= 15:
                        X, Y = selective(X, Y, at, nrounds, depth, widths(k, at))
                    if k >= 78 and X.shape[1]:
                        X, Y = pick(X, Y, projection(X, Y, at, False))
                    if X.shape[1]:
                        parts[at].append((X, Y))
        groups = {at: P for at, P in parts.items()}
        if k in (54, 80, kmax):
            print(
                "Window",
                k,
                "columns",
                sum(a.shape[1] for P in groups.values() for a, _ in P),
                flush=True,
            )
    return groups


def folded(lower, upper, mark_index, p, idx):
    n = len(lower)
    # Intersect every group of repeated variables. New sites can have either sign.
    a = np.full((p, len(idx)), -BOUND)
    b = np.full((p, len(idx)), BOUND)
    for i in range(n):
        t = i % p
        maximum(a[t], lower[i, idx], out=a[t])
        minimum(b[t], upper[i, idx], out=b[t])
    a, b = pick(a, b, (a <= b).all(axis=0))
    return a, b, mark_index % p


def around(lower, upper, mark_index, t):
    # Copy both ends to allow changes to propagate across the seam.
    p = len(lower)
    w = min(t, p)
    idx = np.arange(-w, p + w) % p
    left, right = contract(lower[idx], upper[idx], mark_index + w, 1, 2 * w + 2)
    lower = left[w:-w]
    upper = right[w:-w]
    maximum(lower[:w], left[-w:], out=lower[:w])
    minimum(upper[:w], right[-w:], out=upper[:w])
    maximum(lower[-w:], left[:w], out=lower[-w:])
    minimum(upper[-w:], right[:w], out=upper[-w:])
    return pick(lower, upper, (lower <= upper).all(axis=0))


def remove_periodic(lower, upper, mark_index):
    # Each box bounds one full cycle. Work on the two ends together.
    small = []
    for i in range(24):
        if not lower.shape[1]:
            break
        if i % 2 and i < 18:
            lower, upper = bisect(lower, upper, (upper - lower).argmax(axis=0), True)
        lower, upper = around(lower, upper, mark_index, 14 if i < 6 else 24)
        if i % 2 and lower.shape[1]:
            lower, upper = pick(lower, upper, projection(lower, upper, mark_index))
            if lower.shape[1] and i >= 3:
                narrow = (upper - lower).max(axis=0) < 1e-7
                if narrow.any():
                    small.append(pick(lower, upper, narrow))
                    lower, upper = pick(lower, upper, ~narrow)
    if lower.shape[1]:
        small.append((lower, upper))
    a, b = gather(small, len(lower))
    return a, b


def last(lower, upper, mark_index):
    for i in range(12):
        if not lower.shape[1]:
            break
        if i > 0:
            lower, upper = bisect(lower, upper, (upper - lower).argmax(axis=0), True)
        for _ in range(4):
            lower, upper = around(lower, upper, mark_index, 32)
            if not lower.shape[1]:
                break
        if not lower.shape[1]:
            break
        lower, upper = pick(lower, upper, exact(lower, upper, mark_index))
    return lower, upper


def matches(lower, upper, p):
    n = len(lower)
    gap = n - p
    if gap <= 0:
        return np.arange(lower.shape[1])
    q = (gap - 1) // 3
    i = np.flatnonzero((upper[q] >= lower[q + p]) & (upper[q + p] >= lower[q]))
    # Enough to test a few overlaps here as folding tests all of them.
    for a in range(min(gap, 6)):
        if not len(i):
            break
        k = (q + a + 1) % gap
        i = i[(lower[k, i] <= upper[k + p, i]) & (lower[k + p, i] <= upper[k, i])]
    return i


def batches(g, p, anchor, chunk=6200):
    parts = []
    count = 0
    for mark_index, x, y in _iter_sorted_chunks(g):
        idx = matches(x, y, p)
        start = 0
        while start < len(idx):
            take = min(chunk - count, len(idx) - start)
            a, b, k = folded(x, y, mark_index, p, idx[start : start + take])
            parts.append(
                (np.roll(a, anchor - k, axis=0), np.roll(b, anchor - k, axis=0))
            )
            start += take
            count += a.shape[1]
            if count == chunk:
                yield gather(parts, p)
                count = 0
                parts = []
    if count:
        yield gather(parts, p)


def exclude(g, p):
    anchor = min(21, p // 3)
    n = 0
    finals = []
    for lower, upper in batches(g, p, anchor):
        n += lower.shape[1]
        lower, upper = remove_periodic(lower, upper, anchor)
        if lower.shape[1]:
            finals.append((lower, upper))
    lower, upper = gather(finals, p)
    f = lower.shape[1]
    lower, upper = last(lower, upper, anchor)
    if lower.shape[1]:
        raise ArithmeticError(f"{lower.shape[1]} candidates unresolved at period {p}.")
    return n, f


def main():
    if not __debug__ or np.finfo(float).nmant != 52:
        raise ArithmeticError("Assertions and binary64 required.")
    np.seterr(all="raise", under="ignore")
    assert 100 * BOUND.as_integer_ratio()[0] >= 133 * BOUND.as_integer_ratio()[1]
    g = grow()
    assert sum(a.shape[1] for P in g.values() for a, b in P) > 0
    count = fine = 0
    for p in range(1, LIMIT + 1):
        n, f = exclude(g, p)
        count += n
        fine += f
        if p % 10 == 0 or p >= WINDOW - 2:
            print(
                "Through period",
                p,
                "folded",
                count,
                "sent to last stage",
                fine,
                flush=True,
            )
    print(json.dumps({"interval": ["0", "1/" + str(LIMIT + 1)]}))


if __name__ == "__main__":
    main()
