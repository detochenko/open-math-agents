"""Combined certificate for the critical intensity of the planar Gilbert graph.

The last line prints the interval [883/1000, 49/25]. It combines two programs that are kept verbatim
below, apart from the constants named here, and each runs in its own namespace so that their global
names (N, M, Q, log, ...) do not collide:

* LOWER: the lower test of Ajaypal260, PR 283349 (Apache-2.0), with LAM = 883 instead of 882 and the
  finer grids M = 1024, U = 2048 instead of 768, 1024. lower_bound() repeats its __main__ block.
  Two rewrites change only memory use: certify() works block by block over the length bins
  (same arithmetic per entry), and approx() updates in place (same operations, same order).
* UPPER: the upper test of mrcoven94, PR 278732 (Apache-2.0), with hexagon spacing 0.77, mean 1.006392
  per cell, tested intensity 49/25 and parent mesh 120, as in the previous version of this pull
  request. Only its upper() is called; its own lower test (862/1000) is superseded and not run.

README.md gives both arguments, the changes and the checks.
"""
import gc
import json
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

LOWER = r'''"""An integer certificate for the Gilbert graph with connection radius one."""
import json
import os
import sys
import time

# Single-threaded vector search. The final test uses integer operations only.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import numpy as np

# The angles for the two consecutive turns are indexed by L and M.
# The lengths for the two most recent steps use F and N.
N, F, L, M, R, U = 640, 80, 256, 1024, 200, 2048   # PR 283349: M = 768, U = 1024
LAM = 883  # thousandths (PR 283349: 882)
D, K = 12000, 6000
T, S = 32768, 10**9
P0, P1 = 3141592653, 3141592654
G, E = 100000, 1000000
P, Q = 167772161, 469762049
Z = 2*N*N*M*K*1000*S // (LAM*P1)
BATCH = 16
assert N % F == M % L == T % (2*L) == 0 and L & (L-1) == 0
assert N >= 2*L and M >= 2*L and L >= 64
assert 2*N*N*M*K*D < P*Q
t0 = time.monotonic()


def log(*args):
    print(round(time.monotonic()-t0, 2), *args, file=sys.stderr, flush=True)


def ix(n):
    return np.arange(n, dtype=np.int64)


def ceildiv(x, den):
    return -((-x)//den)


def cosine(i, d):
    """Approximate S*cos(pi*i/d) for indices in [0,d]. Error <= 12."""
    x = P0*np.minimum(i, d-i)//d
    y = S
    for j in range(20, 0, -2):
        y = S - (y*x//(S*j))*x//(S*(j-1))
    return np.where(2*i <= d, y, -y)


COS = cosine(ix(T+1), T)
LO = np.minimum.accumulate(COS-12)
HI = np.maximum.accumulate((COS+12)[::-1])[::-1]


def arclo(x, y):
    """Lower bound, in pi/T units, on acos(clip(x/y)) for y>0."""
    j = np.searchsorted(-LO, -(ceildiv(x*(S//1000), y)*1000), side='right')-1
    return np.where(x <= -y, T, np.maximum(0, j))


def funcs():
    """Upper bounds on E times e, exp(-t) and the running maximum of h."""
    ts = ix(2*G+1)
    scale = 10**11
    y = scale
    for j in range(20, 1, -1):
        y = scale - y*ts//(j*G)
    ep = scale - y*ts//G
    weight = ceildiv(y+12, scale//E)
    void = ceildiv(ep+12, scale//E)
    tax = np.maximum.accumulate(ceildiv(y-ep+24, scale//E))+12
    return weight, void, tax


WEIGHT, VOID, TAX = funcs()


def lens(t, den):
    """Lower/upper bounds on G * lambda * lens(t/den), 1 <= t/den <= 2."""
    def area(j, pi, pad):
        return 2*j*pi//T - COS[np.abs(T//2-2*j)]+pad
    p = arclo(t, 2*den)
    q = T-arclo(-t, 2*den)
    lower = np.maximum(0, area(p, P0, -12))
    upper = area(q, P1, 13)
    return lower*LAM//(S*1000//G), ceildiv(upper*LAM, S*1000//G)


def hinge(h, w):
    """Sum w*(h-x)_+ over u. Evaluate at x = j*T/(2L), 0 <= j <= 2L."""
    # All breakpoints are nonnegative. Interpolate the threshold on a
    # half-step grid, then take two discrete antiderivatives.
    step = T//(2*L)
    i = h//step
    a = h-i*step
    hist = np.zeros((R, 4*L+2), np.int64)
    row = ix(R)[:, None]
    np.add.at(hist, (row, i), w*(step-a))
    np.add.at(hist, (row, i+1), w*a)
    c = np.cumsum(hist[:, ::-1], axis=1)
    return np.cumsum(c, axis=1)[:, ::-1][:, 1:2*L+2]


def kernels():
    """K times the regular kernel. Zero encodes a forced terminal chord."""
    # u in [i/U,(i+1)/U]. r and a enter through opposite inequalities.
    r = R+ix(R)[:, None]+1
    u = ix(U)[None, :]
    def cap(i):
        num = (r*r-R*R)*U*U + i*i*R*R
        den = 2*r*i*R*U
        return arclo(num, np.maximum(1, den))
    p = np.minimum(cap(u), cap(u+1))
    p[:, 0] = 0
    a = ix(F)[:, None]
    q = arclo((F*F-a*a)*U*U-u*u*F*F, np.maximum(1, 2*a*u*F*U))
    q[:, 0] = q[0, :] = 0
    upper_bin = np.minimum(2*L, 2*ix(L+1)+3)
    loangle = np.maximum(0, 2*ix(L+1)-3)*(T//(2*L))
    ca = HI[loangle]
    rad = 4096
    xlo, xhi = lens(rad+ix(rad+1), rad)
    assert xhi.max() < 120000
    penalty = VOID[xlo//14]
    table = np.empty((F, R, L+1), dtype=np.int32)
    cuts = (rad+ix(rad+1))**2 * (S*(F*R)**2//rad**2)
    # For t<=1 use a separate exact squared-distance comparison.
    w = 2*u+1
    for i in range(F):
        h = p+q[i]
        coef = hinge(h,w)[:, upper_bin]-hinge(np.abs(p-q[i]),w)[:, upper_bin]
        coef += np.sum(w*(h-2*T),axis=1)[:,None]+upper_bin*(T//(2*L))*U**2
        coef += hinge(2*T-h,w)[:, upper_bin]
        assert np.all(coef >= 0)
        # Round G*lambda*pi down, then apply polar area weights.
        x = coef*(G*LAM*P0//(1000*S))//(2*T*U**2)
        def dist(j):
            return S*((j*R)**2+(F*r)**2)+2*j*R*F*r*ca
        d2 = np.maximum(dist(i), dist(i+1))
        k = np.minimum(rad, np.searchsorted(cuts, d2))
        val = ceildiv(K*WEIGHT[x]*penalty[k], E*E)
        val = np.minimum(K, val)
        table[i] = np.where(d2 <= S*(F*R)**2, 0, val)
    return table


def bins():
    """Upper radius bin, midpoint direction bin and full-lens tax."""
    assert R*(L//2) < 32768 and S*N*N % (R*R) == 0
    cuts = (R+ix(R+1))**2*(S*N*N//(R*R))
    up = cosine(ix(M), M)+12
    down = cosine(ix(M)+1, M)-12
    co = cosine(2*ix(M)+1, 2*M)
    si = cosine(np.abs(M-2*ix(M)-1), 2*M)
    angle = (ix(L//2-1)+1)*(T//L)
    tan = COS[T//2-angle]*E//COS[angle]
    assert np.all(np.diff(tan)>0) and np.all(si>0)
    cost = ceildiv(K*TAX[lens(R+ix(R+1), R)[1]], E)
    assert 0 <= cost.min() <= cost.max() <= K
    s = ix(N)[:,None]
    turn_x, turn_y = (2*s+1)*co, (2*s+1)*si
    w = np.empty(N, dtype=np.int64)
    index = np.empty((N,N,M), dtype=np.int16)
    for b in range(N):
        d2 = S*((b+1)**2+(s+1)**2)+2*(b+1)*(s+1)*up
        a = np.minimum(R-1, np.searchsorted(cuts[1:], d2))
        phi = np.searchsorted(tan, (turn_y*E)//np.maximum(1, (2*b+1)*S+turn_x))
        index[b] = np.where(d2 <= cuts[0], -1, a*(L//2)+phi)
        low = S*(b*b+s*s)+2*b*s*down
        k = np.maximum(0, np.searchsorted(cuts, low, side='right')-1)
        bound = np.sum(np.where(d2 > cuts[0], (2*s+1)*cost[k], 0))
        w[b] = (2*D*bound)//Z+1
    assert 0 < w.min() and 2*w.max() < D
    assert index.min() >= -1 and index.max() < R*(L//2)
    return index, w


def blocks():
    for i in range(0, N, BATCH):
        yield i,min(i+BATCH,N)


def histogram(idx, x, i, j, exact):
    """Pair the direction bins k and -k-1. Exclude the sentinel -1."""
    h = np.zeros((j-i,R,2*L), np.int64 if exact else np.float64)
    w = 2*ix(N)[:, None]+1
    last = -1
    for b in range(i,j):
        prev = b*F//N
        if prev!=last:
            if x.ndim == 1:
                u = np.broadcast_to(w*x[:,None], (N,M)).ravel()
            else:
                u = (w*x[prev].T.repeat(M//L, axis=1)).ravel()
            last = prev
        if exact:
            row = np.zeros(R*(L//2)+1, dtype=np.int64)
            np.add.at(row, idx[b].ravel(), u)
            val = row[:-1]
        else:
            val = np.bincount(idx[b].ravel()+1, u, minlength=R*(L//2)+1)[1:]
        h[b-i,:,:L//2] = val.reshape(R,L//2)
    h[:,:,-L//2:] = h[:,:,:L//2][:,:,::-1]
    return h


def mirror(k):
    return np.concatenate((k, k[...,1:-1][...,::-1]), axis=-1)


def approx(k, idx, w):
    """Heuristic iteration only. Nothing returned here is trusted."""
    def fft(x):
        return np.fft.rfft(x, axis=2).real.transpose(2,0,1).copy()
    def op(hat, x):
        y = np.empty((F,L,N))
        for i,j in blocks():
            h = histogram(idx,x,i,j,False)
            t = np.fft.rfft(h,axis=2).transpose(2,1,0)
            r = hat @ t.real.copy() + 1j*(hat @ t.imag.copy())
            y[:,:,i:j] = np.fft.irfft(r.transpose(1,2,0),axis=2)[:,:,:L].transpose(0,2,1)
        y /= Z      # in place (PR 283349: return y/Z); same values, one array less
        return y
    ghost = op(fft(mirror(k==0)),K*w)
    normal = fft(mirror(k))
    v = np.broadcast_to((ix(N)+1)*D/N,(F,L,N))
    for _ in range(8):
        # In place; the same operations in the same order as PR 283349:
        # y = np.maximum(op(normal,v)+ghost,2*w+1), v = y/rho.
        y = op(normal,v)
        y += ghost
        np.maximum(y,2*w+1,out=y)
        rho = y.max()/D
        log('search', rho, (y/v).max())
        y /= rho
        v = y
    v = np.minimum(D, np.ceil(v)).astype(np.int64)
    log("candidate range", v.min(), v.max())
    return v


def roots(p):
    """Powers of a primitive 2L-th root. A half-turn is minus one."""
    m = 2*L
    w = pow(3, (p-1)//m, p)
    assert pow(w, L, p) == p-1
    pw = np.array([pow(w,j,p) for j in range(m)], np.int64)
    assert int(pw.sum()) % p == 0
    return pw


def transform(x, p, pw, inv=False):
    # Bit reversal followed by radix-two butterflies, on the last axis.
    m = 2*L
    rev = ix(m)*0
    a = ix(m)
    while a.max() > 0:
        rev = 2*rev + a%2
        a //= 2
    y = np.ascontiguousarray(x[...,rev], dtype=np.int64)%p
    r = 1
    while r<m:
        z = y.reshape(-1, m//(2*r), 2, r)
        lo, hi = z[:,:,0,:], z[:,:,1,:]
        u = hi*pw[(1 if not inv else -1)*ix(r)*(L//r)]%p
        hi[:] = (lo-u)%p
        lo[:] = (lo+u)%p
        r *= 2
    if inv:
        y = y*pow(m,-1,p)%p
    return y


def kernel_transform(k, p, pw):
    """Transforms of both kernels modulo p (the first half of residue() in PR 283349)."""
    # Shape (angular frequency, previous-length index, radial index).
    a = np.empty((L+1,F,2*R), np.int64)
    for i in range(0,F,8):
        j = min(F,i+8)
        for off,part in [(0,k[i:j]),(R,K*(k[i:j]==0))]:
            ft = transform(mirror(part),p,pw)
            a[:,i:j,off:off+R] = ft[...,:L+1].transpose(2,0,1)
    return a


def block_residue(a, idx, w, v, p, pw, i, j):
    """The convolution sums modulo p for the length bins i..j-1 (the block loop of residue() in
    PR 283349, unchanged): returns shape (F, L, j-i)."""
    b = np.empty((L+1,j-i,2*R), np.int64)
    for off,x in [(0,v),(R,w)]:
        ft = transform(histogram(idx,x,i,j,True),p,pw)
        b[:,:,off:off+R] = ft[...,:L+1].transpose(2,0,1)
        del ft
    y = np.zeros((L+1,F,j-i), np.int64)
    for start in range(0,2*R,32):
        cut = slice(start,start+32)
        y = (y + a[:,:,cut] @ b[:,:,cut].transpose(0,2,1))%p
    # The output is symmetric under j -> -1-j.
    whole = np.empty((F,j-i,2*L),np.int64)
    whole[:,:,:L+1] = y.transpose(1,2,0)
    whole[:,:,L+1:] = (whole[:,:,L-1:0:-1]*pw[L-1:0:-1])%p
    return transform(whole,p,pw,True)[:,:,:L].transpose(0,2,1)


def spot_check(k, idx, w, v, kept):
    """Cross-check both signs directly without any transforms or grouping."""
    s, theta = ix(N)[:,None], ix(M)
    for b in (0, N//3, 2*N//3, N-1):
        good = idx[b] >= 0
        r, phi = np.divmod(np.maximum(0, idx[b]).astype(np.int64), L//2)
        next_v = v[b*F//N, theta*L//M, s]
        for a, alpha in [(0, 0), (F//2, L//2), (F-1, 2*L//3), (F-1, L-1)]:
            total = 0
            for turn in (alpha-phi, alpha+phi+1):
                turn = np.minimum(np.abs(turn), 2*L-np.abs(turn))
                entry = k[a, r, turn]
                weight = np.where(entry == 0, K*w[s], entry*next_v)
                total += int(np.sum((2*s+1)*good*weight))
            assert total == kept[b][a,alpha]


def certify(k, idx, w, v):
    """As in PR 283349, but the two residues, the Chinese remaindering and the strict test are done
    block by block over the length bins, so the full residue arrays are never held at once."""
    assert np.all(v>0) and v.max()<=D
    assert np.all(2*w<=v)
    assert k.min()>=0 and k.max()<=K
    assert 32*(Q-1)**2 + Q < 2**63
    pwP, pwQ = roots(P), roots(Q)
    aP = kernel_transform(k,P,pwP)
    aQ = kernel_transform(k,Q,pwQ)
    inv = pow(Q,-1,P)
    spots = (0, N//3, 2*N//3, N-1)
    kept = {}
    worst = 0.0
    for i,j in blocks():
        a = block_residue(aP,idx,w,v,P,pwP,i,j)
        b = block_residue(aQ,idx,w,v,Q,pwQ,i,j)
        # Chinese remaindering. Unreduced values <= 2MN^2 KD < PQ.
        y = b + Q*((a-b)*inv%P)
        assert np.all(y <= 2*N*N*M*K*D)
        assert np.all(y < v[:,:,i:j]*Z)
        worst = max(worst, float((y/(v[:,:,i:j]*Z)).max()))
        for s in spots:
            if i <= s < j:
                kept[s] = y[:,:,s-i].copy()
    log("residues and strict test",P,Q)
    log("maximum upper ratio (diagnostic)",worst)
    spot_check(k,idx,w,v,kept)


if __name__=='__main__':
    k = kernels()
    log('kernel',k.shape)
    g,w = bins()
    log('tax',w.min(),w.max())
    v = approx(k,g,w)
    certify(k,g,w,v)
    print(json.dumps({'interval': [str(LAM)+'/1000', '3372/1000']}))
'''

UPPER = r'''"""Rational certificate for the planar Gilbert graph. See README.md for the two tests.

This is the program of mrcoven94 (PR #278732, Apache-2.0) with the upper test run at a smaller
hexagon spacing: d = 0.77 instead of 0.85, Poisson mean 1.006392 per cell instead of 1.238870,
tested intensity 49/25 instead of 99/50, and parent mesh m = 120 instead of 84. Nothing else is changed."""

import json
import os
import resource
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from fractions import Fraction as F
from math import isqrt

import numpy as np
from mpmath import iv


def log(*args):
    print(*args, file=sys.stderr, flush=True)


if not __debug__:
    raise RuntimeError("Enable assertions to run the verifier")
iv.dps = 35
Q = 10**6
PI = 3141593


def grid(n, fun, scale=Q):
    values = []
    for i in range(n + 1):
        a = fun(iv.pi * i / n) * scale
        v = int((a.a + (iv.mpf(1) / 2 if a.a > 0 else -iv.mpf(1) / 2)).a)
        assert a >= v - 1 and a <= v + 1
        values.append(v)
    return np.array(values, dtype=np.int64)


def ceil(n, d):
    return (n + d - 1) // d


# tabulate eta and h at grid intervals
def tables():
    """Upper enclosures of e and the running supremum of h, in millionths."""
    u = np.arange(20001, dtype=np.int64)
    # Q times 100000, x=u/10000
    scale = 10**11
    v = scale + u * 0
    for i in range(18, 0, -1):
        v = scale - (u * v) // (10000 * (i + 1))
    eta = (v + 10) // (scale // Q) + 1
    h = eta - (scale - (v * u) // 10000 - 10) // (scale // Q)
    return eta, np.maximum.accumulate(h + 101)


def kernel(lam, c, A, I, D, R):
    """Radial slicing about A. Table axes are distance, earlier step, and turn."""
    # angular unit pi/T
    T = I * 256
    cos = grid(T, iv.cos)

    def arc(n, d, up):
        t = n * Q // d
        if up:
            return np.searchsorted(-cos, 1 - t, side="right")
        return np.maximum(0, np.searchsorted(-cos, -t - 2) - 1)

    r = np.arange(R, dtype=np.int64)
    a = np.arange(A, dtype=np.int64)[:, None]
    # Z half arc upper, a=a_lo,r=r_lo, decreases as r or a increases
    Z = arc(
        a * a * R * R + r * r * A * A - A * A * R * R,
        np.maximum(1, 2 * a * r * A * R),
        True,
    )
    Z = np.minimum(T, Z)
    Z[0] = T
    Z[:, 0] = T
    gap = np.arange(4 * I + 1) * 64
    tab = np.empty((D, A, 4 * I + 1), dtype=np.int64)
    eta, h = tables()
    loss = []
    for j in range(D):

        def edges(d, x, up):
            return arc(
                (d * d - D * D) * R * R + x * x * D * D,
                np.maximum(1, 2 * d * x * R * D),
                up,
            )

        H = np.minimum(edges(D + j + 1, r, False), edges(D + j + 1, r + 1, False))
        H[0] = 0
        # upper half arc via crude denominator or maximum between endpoints
        U = np.minimum(
            T,
            arc(
                ((D + j) ** 2 - D * D) * R * R + r * r * D * D,
                2 * (D + j) * (r + 1) * R * D,
                True,
            ),
        )
        total = ceil(lam * PI * int(U @ (2 * r + 1)) * 10000, 1000 * Q * T * R * R)
        loss.append(h[total])
        # outside Z, arc centered opposite Z half width T-Z. distance of centers beta
        L = T - Z
        width = np.maximum(
            0, np.minimum(2 * np.minimum(L, H)[:, :, None], (L + H)[:, :, None] - gap)
        ) + np.maximum(0, (L + H)[:, :, None] + gap - 2 * T)
        area = np.einsum("ari,r->ai", width, 2 * r + 1)
        val = lam * 31415 * area // (2 * T * R * R * 1000)
        tab[j] = eta[val]
    return tab, np.array(loss)


def lower(lam=862, c=450000, A=48, I=96, N=480, L=576, D=192, R=288, iterations=8):
    assert N % A == 0 and L % I == 0
    tab, loss = kernel(lam, c, A, I, D, R)
    assert iv.pi > iv.mpf(31415) / 10000 and iv.pi < iv.mpf(PI) / Q
    assert np.all(tab >= c) and tables()[0][11000] - 2 > c
    assert 2 * (Q + 2) * N * N * L * 32004 < 2**63
    # phase midpoint and bounds
    T = I * 256
    co = grid(T, iv.cos)
    cos = grid(2 * L, iv.cos)
    sin = grid(2 * L, iv.sin)
    # phi from atan table
    tan = grid(I, lambda x: iv.sin(x) / iv.cos(x) if x < iv.pi / 2 else iv.mpf(1000))
    # group in phi bins of pi/I; d bins of width 1/D
    P = I // 2 + 1
    U = I * 256
    # midpoint angular error <= pi/(2L)+asin(1/N); use pi/(2L)+1.01/N
    err = ceil(U, L * 2) + ceil(101 * U, 314 * N) + 2
    # d error (absolute)
    de = ceil(Q, N) + ceil(PI, 2 * L) + 8
    ar = np.arange(A)[:, None]
    alpha = np.arange(I)[None, :]
    M = np.empty((A * I, D * P), dtype=np.int64)
    for j in range(D):
        dmax = Q + ceil((j + 1) * Q, D)
        for p in range(P):
            v = 0
            for sign in [1, -1]:
                mid = (2 * alpha + 1 + sign * (2 * p + 1)) * 128
                mid = U - abs(U - abs(mid))
                lo = np.maximum(0, mid - 256 - err)
                hi = np.minimum(U, mid + 256 + err)
                angle = ceil(hi, 64)
                k = tab[j, ar, angle]
                # max |C-Z|^2-1 at corner
                inside = True
                for a in [ar * Q // A, ceil((ar + 1) * Q, A)]:
                    d = dmax
                    inside = inside & (
                        a * a + d * d + 2 * a * d * (co[lo] + 1) // Q < Q * Q
                    )
                v = v + np.where(inside, c, k)
            M[:, j * P + p] = v.ravel()
    assert 0 < M.min() and M.max() <= 2 * (Q + 2)
    w = np.arange(N, dtype=np.int64)[:, None] * 2 + 1
    x = w * cos[1::2]
    y = w * sin[1::2]

    def bins(b):
        X = x + (2 * b + 1) * Q
        # Upper corner for all extensions with d>1
        r2 = (
            (b + 1) ** 2 * Q
            + ((w + 1) // 2) ** 2 * Q
            + (b + 1) * (w + 1) * (cos[:-1:2] + 1)
        )
        dd = np.maximum(0, np.searchsorted(bound, r2, "right") - 1)
        p = np.searchsorted(tan[:P], y * Q // np.maximum(1, X), "right") - 1
        # possible d>1 only, X positive apart from near zero b
        mask = r2 > N * N * Q
        return np.where(mask, np.minimum(D - 1, dd) * P + p, D * P)

    bound = ((D + np.arange(D + 1, dtype=np.int64)) * N) ** 2 * Q // (D * D)
    del tab
    assert D * P < 32768
    idx = np.empty((N, N, L), dtype=np.int16)
    for b in range(N):
        idx[b] = bins(b)
    assert idx.min() >= 0 and idx.max() == D * P
    # mass s ds dtheta, theta positive
    # Normalize candidates, leaving four units of slack near b=0.
    V = 32000
    v = np.full((A, I, N), V, dtype=np.int64)
    tax = np.repeat(loss[np.maximum(0, np.arange(D) - ceil(2 * de * D, Q) - 1)], P)
    tax = np.append(tax, 0)
    cost = np.array([np.sum(tax[i] * w) for i in idx])

    def scale(z, den):
        return ceil(ceil(z, 2 * N * N * L * den // 100) * lam * PI, 100000 * Q)

    floor = scale(cost * 2 * (V + 4), c)
    for it in range(iterations):
        q = np.zeros((N, D * P + 1), dtype=np.int64)
        for a in range(A):
            z = np.repeat(v[a].T * w, L // I, axis=1)
            for b in range(a * N // A, (a + 1) * N // A):
                np.add.at(q[b], idx[b].ravel(), z.ravel())
        assert v.min() > 0 and v.max() <= V + 4
        out = np.einsum("ik,jk->ij", M, q[:, :-1]).reshape(A, I, N)
        out = np.maximum(scale(out, Q), floor)
        if np.all(out < v):
            log(
                "Lower test: iteration, minimum slack, maximum weight",
                it + 1,
                int((v - out).min()),
                int(v.max()),
            )
            return F(lam, 1000)
        v = ceil(out * V, int(out.max())) + 4
    raise ArithmeticError("No strict supersolution")


# Upper test. A, X and Y here refer to the two adjacent random hexagons.
d = 770
mu = 1006392


def init():
    global exp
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
        tab[j] = (s * 2 * Q + (3 * B * M * M - 1 if sgn > 0 else 0)) // (3 * B * M * M)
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
    def penalty(a):
        sums = np.zeros(2 * M * (M + 1), dtype=np.int64)
        np.add.at(sums, bins, a)
        sums = np.cumsum(sums.reshape(2 * M, -1), axis=1)
        sums[:, M] = 0
        ans = []
        for j in range(0, len(X), 1000):
            t = slice(j, j + 1000)
            r = rt[(abs(2 * (i - M - Y[t, None]) + 1) + 1) // 2]
            e = (r + X[t, None] - M // 2).clip(0, M) - 1
            ans.append(sums[i, e].sum(1) // len(x))
        return np.concatenate(ans)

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
                    whole - grad + 3 - (grad - 3) * ((h0 * Q) // scale) // Q * mu // Q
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
            if B == 240
            else ([0, 140000] if k == 3 else [0])
        ):
            ind = lenf - 1 - max(0, t - shift) * lenf // Q
            v = np.partition(score, ind)[ind]
            extra = ceil(int(np.maximum(score - v, 0).sum()), lenf)
            J = penalty(np.maximum(v - score, 0)) if B == 240 or k == 3 else 0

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


def upper(n=560, m=120):
    init()
    b = F(49, 25)
    assert (
        4 * F(d, 1000) ** 2 < 3 and 3 * (b * F(d, 1000) ** 2) ** 2 > 4 * F(mu, Q) ** 2
    )
    a = areas(n, -1)
    al, au = areas(m, -1), areas(m, 1)
    assert 0 < al.min() and au.max() <= Q and np.all(al <= au)
    f = exp[a * mu // Q] + 2
    f = np.array([np.roll(f, i * n * n) for i in [-1, 0, 1]])
    pen = geometry(n, m)
    mess = messages(m, al, au)
    for j, inds in enumerate([[1], [0, 1], [0, 2], [0, 1, 2]]):
        res = W(f[inds], al, pen, [400, 240, 140, 68][j], [256, 128, 128, 64][j], 18)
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
    i = np.arange(2 * M + 1)

    def apply(f):
        rows = np.zeros((2 * M + 1) * (M + 1), dtype=np.int64)
        np.add.at(rows, bins, f)
        rows = np.cumsum(rows.reshape(-1, M + 1), axis=1)
        rows[:, M] = 0
        ans = []
        for j in range(0, len(x), 1000):
            s = slice(j, j + 1000)
            end = (v[abs(y[s, None] + M - i)] + x[s, None] - M // 2).clip(-1, M - 1)
            a = rows[i, end].sum(1)
            ans.append((a if hit else f.sum() - a) // len(x))
        return np.concatenate(ans)

    return apply


def messages(m, al, au):
    inside = operator(m, True)

    def residual(fl):
        return exp[
            ceil(mu * (len(fl) * Q - int(np.min(sum(rotate(al, i) for i in fl)))), Q)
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
    mass = plus(mu * np.arange(len(g)) // M)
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
                    mu * sum([rotate(au, x) for x in fl], np.zeros(M, dtype=np.int64)),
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
                    z @ (ceil(Q * Q, exp[ceil(mu * np.arange(len(a), 0, -1), M)]) - Q)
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
            # good only, singleton plus tail
            base = (mass * Dmin // Q + Dl[g] - Dmin) * q[g] // Q
            neg = avg(good[g] * base) * S * mu // Q
            assert neg > total, (i, fl, neg, total)
            minimum = min(minimum, (neg - total) // Q)
    return minimum


if __name__ == "__main__":
    lo = lower()
    hi = upper()
    log("Peak RSS (KiB on Linux)", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(json.dumps({"interval": [str(lo), str(hi)]}))
'''


def load(source, name):
    """Execute one of the programs above in a fresh namespace and return that namespace."""
    namespace = {"__name__": name}
    exec(compile(source, name, "exec"), namespace)
    return namespace


def lower_bound():
    low = load(LOWER, "lower_test_pr283349")
    k = low["kernels"]()
    g, w = low["bins"]()
    v = low["approx"](k, g, w)
    low["certify"](k, g, w, v)          # raises unless every inequality (2) and (3) holds strictly
    return f"{low['LAM']}/1000"


def upper_bound():
    up = load(UPPER, "upper_test_pr278732")
    return str(up["upper"]())           # asserts every pattern test and returns the tested intensity


if __name__ == "__main__":
    lo = lower_bound()
    gc.collect()
    hi = upper_bound()
    print(json.dumps({"interval": [lo, hi]}))
