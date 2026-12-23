#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Two-sided bounds of the largest Lyapunov exponent of the Lorenz system (10, 28, 8/3). README.md has the proof.

The program encloses the return map of a thin strip in the section z = 27 with two derivatives (interval Taylor steps on
Lohner sets, a separate treatment of the origin). All points whose last returns were not too close to the cut lie in thin
tubes around four curves, one for each pair of sides from which they came. On these curves the return map and the return
time are enclosed by Taylor series. An explicit piecewise polynomial density on the curves is almost invariant. How far it
is from the invariant one follows from its residual, the errors of the tubes and the decay of the iterates of the transfer
operator, which is bounded with weights for the variation of densities and an Ulam matrix. The exponent is the
quotient of the means of log|ds1/ds| and of the return time. No stored results are used; every assertion is part of the proof.

By detochenko. The flow enclosures and the saddle estimates are those of the previous version of this file (commit
48589746d83f479b5535858be2679abb27278b2f, PR 321036), which adapted rongou's PR 297962, commit
803bc03df950e01fb8b1f76c99aa6b3944915b91; the curves, the tubes and the Taylor series of the returns are those of
detochenko's PR 329212, which adapted magnusbjorklof's PR 324851, commit 0414457a, and rongou's PR 298029, commit
3e8ed3a7002a29cc18284a9d08eb0ad31b923131; all in lefttosolve2/open-math-agents under Apache-2.0. New: four curves instead of
two, cells down to 4e-13 from the cut, the explicit density and everything after it.

rongou's program was modified from 7fff-zip, PR 295020, Git blob 043608ce89589aafc637f259ab76df86f03291fe, under Apache-2.0,
and this one from jaykobdetar, PR 266324, Git blob f310323d52195f444855e1b13b2b5bd744847289, under Apache-2.0. That program
was adapted from the flow verifier by skippyssk, PR 239302, Git blob e6757618e46ae52a707bf95eae8d08655d756dec. Changes on this
way include crossing guards, strict trapping, fixed ribbon data, interval and derivative checks, time gradients, localized
two-sided transit estimates, arrival slopes, transverse Taylor bounds and a collar overlap.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
  os.environ[_v] = "1"
from fractions import Fraction
from types import SimpleNamespace as NS
import json
import math
import sys
import time
import numpy as np

# ---- Interval arithmetic: every operation is done in double precision and then moved outward.
# For finite |z| <= 1e300 and z = fl(r) rounded to nearest, |z - r| <= 2^-53 |z| + 2^-1075. The slack
# d = fl(|z| 2^-51 + 2^-1000) is at least 3.99 * 2^-53 |z| + 0.99 * 2^-1000, hence fl(z - d) < r < fl(z + d).
_ETA = 2.0 ** (-51)
_TINY = 2.0 ** (-1000)
_MAX_SAFE = 1e290

def _fresh(x):
  return type(x) is np.ndarray and x.dtype == np.float64

def _slack(x):
  d = np.abs(x)
  if _fresh(d):
    d *= _ETA
    d += _TINY
    return d
  return d * _ETA + _TINY

def down(x):
  d = _slack(x)
  return np.subtract(x, d, out=d) if _fresh(d) else x - d

def up(x):
  d = _slack(x)
  return np.add(x, d, out=d) if _fresh(d) else x + d

def _shift(x, sign):
  """x moved down (sign < 0) or up, in place: only for arrays nobody else holds"""
  if not _fresh(x):
    return down(x) if sign < 0 else up(x)
  return np.subtract(x, _slack(x), out=x) if sign < 0 else np.add(x, _slack(x), out=x)

class I:
  """Interval or array of intervals [l, h]. In an operation with a plain number or array the latter is a point.
  The ends are never replaced after construction; X[i] = v writes into the arrays."""
  __slots__ = ("l", "h")
  __array_ufunc__ = None

  def __init__(self, l, h):
    self.l, self.h = l, h

  def __iter__(self):
    return iter((self.l, self.h))

  def __len__(self):
    return len(self.l)

  def __getitem__(self, i):
    return I(self.l[i], self.h[i])

  def __setitem__(self, i, v):
    self.l[i], self.h[i] = _pair(v)

  def __neg__(self):
    return I(-self.h, -self.l)

  def __add__(self, b):
    bl, bh = _pair(b)
    return I(_shift(self.l + bl, -1), _shift(self.h + bh, 1))
  __radd__ = __add__

  def __sub__(self, b):
    bl, bh = _pair(b)
    return I(_shift(self.l - bh, -1), _shift(self.h - bl, 1))

  def __rsub__(self, a):
    return I(_shift(a - self.h, -1), _shift(a - self.l, 1))

  def __mul__(self, b):
    if not isinstance(b, I):
      p, q = self.l * b, self.h * b
      return I(_shift(np.minimum(p, q), -1), _shift(np.maximum(p, q), 1))
    p, q, r, s = self.l * b.l, self.l * b.h, self.h * b.l, self.h * b.h
    if _fresh(p) and _fresh(q) and _fresh(r) and _fresh(s) and p.shape == q.shape == r.shape == s.shape:
      hi = np.maximum(p, q)
      np.maximum(hi, np.maximum(r, s), out=hi)
      np.minimum(p, q, out=p)
      np.minimum(r, s, out=r)
      return I(_shift(np.minimum(p, r, out=p), -1), _shift(hi, 1))
    return I(down(np.minimum(np.minimum(p, q), np.minimum(r, s))), up(np.maximum(np.maximum(p, q), np.maximum(r, s))))
  __rmul__ = __mul__

  def __truediv__(self, b):
    return self * _inverse(b)

  def __rtruediv__(self, a):
    return _inverse(self) * a

  def map(self, f, *a, **k):
    return I(f(self.l, *a, **k), f(self.h, *a, **k))

  def copy(self):
    return I(self.l.copy(), self.h.copy())

  def transpose(self, *a):
    return I(self.l.transpose(*a), self.h.transpose(*a))

  def mid(self):
    return 0.5 * (self.l + self.h)

def _pair(x):
  return (x.l, x.h) if isinstance(x, I) else (x, x)

def _inverse(b):
  """1/b; not a number where b contains 0"""
  l, h = _pair(b)
  zero = (l <= 0.0) & (h >= 0.0)
  return out(1.0 / np.where(zero, np.nan, h), 1.0 / np.where(zero, np.nan, l))

def pt(x):
  return I(x, x)

def pm(r):
  return I(-r, r)

def out(l, h):
  return I(down(l), up(h))

def grow(X, r):
  """X widened by r on both sides"""
  return out(X.l - r, X.h + r)

def scale(c, X):
  """c X for c > 0"""
  return out(c * X.l, c * X.h)

def mag(X):
  return np.maximum(np.abs(X.l), np.abs(X.h))

def fin(X):
  return np.isfinite(X.l) & np.isfinite(X.h)

def hull(a, b):
  (al, ah), (bl, bh) = _pair(a), _pair(b)
  return I(np.minimum(al, bl), np.maximum(ah, bh))

def meet(a, b):
  (al, ah), (bl, bh) = _pair(a), _pair(b)
  return I(np.maximum(al, bl), np.minimum(ah, bh))

def where(c, a, b):
  (al, ah), (bl, bh) = _pair(a), _pair(b)
  return I(np.where(c, al, bl), np.where(c, ah, bh))

def _many(f, xs, **k):
  xs = [_pair(x) for x in xs]
  return I(f([x[0] for x in xs], **k), f([x[1] for x in xs], **k))

def stack(xs, **k):
  return _many(np.stack, xs, **k)

def cat(xs, **k):
  return _many(np.concatenate, xs, **k)

def izeros(shape, **k):
  return I(np.zeros(shape, **k), np.zeros(shape, **k))

def ifull(shape, v):
  return I(np.full(shape, v), np.full(shape, v))

def nans(shape):
  return ifull(shape, np.nan)

def matmul(A, B):
  """product of 3 x 3 (or 2 x 3) and 3 x k matrices"""
  p = A[:, :, :, None] * B[:, None, :, :]
  return p[:, :, 0, :] + p[:, :, 1, :] + p[:, :, 2, :]

def matvec(A, v):
  p = A * v[:, None, :]
  return p[:, :, 0] + p[:, :, 1] + p[:, :, 2]

def rdot(a, B):
  """row vector times matrix"""
  p = a[:, :, None] * B
  return p[:, 0, :] + p[:, 1, :] + p[:, 2, :]

def dot(a, b):
  p = a * b
  return p[:, 0] + p[:, 1] + p[:, 2]

def bracket(v, below, above):
  """the two floats next to the float v that satisfy the exact tests below(l), above(h)"""
  l = h = v
  while not below(Fraction(l)):
    l = float(np.nextafter(l, -np.inf))
  while not above(Fraction(h)):
    h = float(np.nextafter(h, np.inf))
  return I(l, h)

def ratio(num, den):
  q = Fraction(num, den)
  return bracket(num / den, lambda x: x <= q, lambda x: x >= q)

def root(n):
  return bracket(math.sqrt(n), lambda x: x * x <= n, lambda x: x * x >= n)

SIGMA = 10.0
RHO = 28.0
BETA = ratio(8, 3)
Z_SEC = 27.0
_INV = izeros(25)
for _k in range(1, 25):
  _INV[_k] = ratio(1, _k)

def _cert_ln2():
  s, p, ninth = I(0.0, 0.0), ratio(1, 3), ratio(1, 9)
  for k in range(24):
    s = s + p * ratio(1, 2 * k + 1)
    p = p * ninth
  return scale(2.0, I(s.l, up(s.h + 1e-17)))

def _cert_pi():
  """Machin: pi = 16 atan(1/5) - 4 atan(1/239)"""
  def atan_inv(m, n):
    s, p, im2 = I(0.0, 0.0), ratio(1, m), ratio(1, m * m)
    for k in range(n):
      t = p * ratio(1, 2 * k + 1)
      s = s + t if k % 2 == 0 else s - t
      p = p * im2
    return grow(s, up(p.h / float(2 * n + 1)))
  return scale(16.0, atan_inv(5, 16)) - scale(4.0, atan_inv(239, 6))

LN2 = _cert_ln2()
SQRT2 = root(2)
PI = _cert_pi()
_INV_FACT = izeros(17)
for _k in range(17):
  _INV_FACT[_k] = ratio(1, math.factorial(_k))

def _exp_point(x):
  """exp of floats: x = k log 2 + r, Taylor polynomial of degree 14 in r and remainder"""
  x = np.asarray(x, dtype=np.float64)
  k = np.rint(x / 0.6931471805599453)
  r = x - k * LN2
  s = _INV_FACT[14].map(lambda c: np.full_like(x, c))
  for j in range(13, -1, -1):
    s = s * r + _INV_FACT[j]
  rmax = mag(r)
  p = rmax
  for _ in range(14):
    p = up(p * rmax)
  s = where(rmax <= 1.0, grow(s, up(3.0 * up(_INV_FACT.h[15] * p))), np.nan)
  k = k.astype(np.int32)
  return I(np.maximum(0.0, down(np.ldexp(s.l, k))), up(np.ldexp(s.h, k)))

def _log_point(x):
  """log of floats: x = 2^e m, m sqrt(2) = (1 + u)/(1 - u), atanh series in u and remainder"""
  x = np.asarray(x, dtype=np.float64)
  pos = x > 0.0
  m, e = np.frexp(np.where(pos, x, 1.0))
  y = m * SQRT2
  u = (y - 1.0) / (y + 1.0)
  u2 = u * u
  s = _INV[17].map(lambda c: np.full_like(x, c))
  for j in range(7, -1, -1):
    s = s * u2 + _INV[2 * j + 1]
  s = scale(2.0, u * s)
  um = mag(u)
  p = um
  for _ in range(18):
    p = up(p * um)
  s = grow(s, up(up(2.0 * p) / down(19.0 * down(1.0 - up(um * um)))))
  return where(pos, s + (e.astype(np.float64) - 0.5) * LN2, np.nan)

def _monotone(f, l, h):
  r = I(f(l).l, f(h).h)
  return r.map(float) if np.ndim(l) == 0 and np.ndim(h) == 0 else r

def iv_exp(l, h):
  return _monotone(_exp_point, l, h)

def iv_log(l, h):
  return _monotone(_log_point, l, h)

def iv_tan_deg(deg):
  r = pt(float(deg)) * PI / 180.0
  r2 = r * r
  s, c = _INV_FACT[13], _INV_FACT[12]
  for k in range(5, -1, -1):
    s = _INV_FACT[2 * k + 1] - s * r2
  s = r * s
  for k in range(5, -1, -1):
    c = _INV_FACT[2 * k] - c * r2
  rm = mag(r)
  p = rm
  for _ in range(13):
    p = up(p * rm)
  return grow(s, up(_INV_FACT.h[15] * up(p * rm))) / grow(c, up(_INV_FACT.h[14] * p))

# ---- The Lorenz field, its derivatives and Taylor coefficients.
_PA, _PB = np.array([0, 0, 1]), np.array([0, 1, 1])  # second derivatives are stored for the pairs (0,0), (0,1), (1,1)

def field(X):
  x, y, z = X[:, 0], X[:, 1], X[:, 2]
  return stack([scale(SIGMA, y - x), scale(RHO, x) - y - x * z, x * y - BETA * z], axis=1)

def jacobian(X):
  J = izeros((len(X), 3, 3))
  J[:, 0, 0] = -SIGMA
  J[:, 0, 1] = SIGMA
  J[:, 1, 0] = RHO - X[:, 2]
  J[:, 1, 1] = -1.0
  J[:, 1, 2] = -X[:, 0]
  J[:, 2, 0] = X[:, 1]
  J[:, 2, 1] = X[:, 0]
  J[:, 2, 2] = -BETA
  return J

def second_forcing(M):
  """D^2 F (M_a, M_b) for the three pairs of columns a, b of M"""
  R = izeros((len(M), 3, 3))
  a, b = M[:, :, _PA], M[:, :, _PB]
  R[:, 1, :] = -(a[:, 0] * b[:, 2] + a[:, 2] * b[:, 0])
  R[:, 2, :] = a[:, 0] * b[:, 1] + a[:, 1] * b[:, 0]
  return R

_U, _F = 2.0 ** (-49), 1.0 + 2.0 ** (-43)

def coefficients(n, m0, r0, products):
  """Taylor coefficients 0..n in time as midpoints m and radii r, arrays (3, n + 1, columns, boxes). Column 0 is the
  state; the others solve the variational equation, with the products x_I z_J, x_I y_J of columns as additional terms:
  products = list of (columns they belong to, I, J). Here a >= |m| + r and w >= r + g a, so that for sums of less than
  g 2^53 - 8 products |sum of products - sum of m m'| <= sum (a w' + r a'), including all rounding errors"""
  e, B = m0.shape[1:]
  terms = (n + 1) * (1 + (e > 1) + max([0] + [len(range(e)[j]) if isinstance(j, slice) else len(j) for _, _, j in products]))
  assert terms < 500
  G = (terms + 9) * 2.0 ** -53
  m, r, a, w = [np.empty((3, n + 1, e, B)) for _ in range(4)]
  def put(i, k, mid, rad):
    m[i, k], r[i, k] = mid, rad
    a[i, k] = (np.abs(mid) + rad) * _F
    w[i, k] = (rad + G * a[i, k]) * _F
  for i in range(3):
    put(i, 0, m0[i], r0[i])
  def add(q, c, form, i, f, j, g):
    s[q, c] += np.einsum(form, m[i][f], m[j][g])
    t[q, c] += np.einsum(form, a[i][f], w[j][g]) + np.einsum(form, r[i][f], a[j][g])
  for k in range(n):
    s, t = np.zeros((2, e, B)), np.zeros((2, e, B))
    f, g = slice(0, k + 1), slice(k, None, -1)
    for q, y in ((0, 2), (1, 1)):  # products x z, x y
      add(q, 0, "jb,jb->b", 0, (f, 0), y, (g, 0))
      if e > 1:
        c = slice(1, None)
        add(q, c, "jb,jcb->cb", 0, (f, 0), y, (g, c))
        add(q, c, "jb,jcb->cb", y, (f, 0), 0, (g, c))
      for c, i, j in products:
        add(q, c, "jib,jib->b", 0, (f, i), y, (g, j))
    (x, y, z), (X, Y, Z), (rx, ry, rz), c = m[:, k], a[:, k], r[:, k], 1.0 / (k + 1)
    b, S, t = 8.0 / 3.0, np.abs(s), t * _F
    put(0, k + 1, (y - x) * 10.0 * c, (10.0 * (rx + ry) + _U * 10.0 * (X + Y)) * c * _F + _TINY)
    put(1, k + 1, (28.0 * x - y - s[0]) * c, (28.0 * rx + ry + t[0] + _U * (28.0 * X + Y + S[0])) * c * _F + _TINY)
    put(2, k + 1, (s[1] - b * z) * c, (b * rz + t[1] + _U * (b * Z + S[1])) * c * _F + _TINY)
  return m, r

def columns(n, cols, products=()):
  """`coefficients` for intervals (boxes, 3, columns), the result with the axes (order, box, 3, column)"""
  X = cat(cols, axis=2)
  m = X.mid()
  m, r = coefficients(n, m.transpose(1, 2, 0), up(np.maximum(m - X.l, X.h - m)).transpose(1, 2, 0), products)
  return out(m - r, m + r).transpose(1, 3, 0, 2)

def taylor(X, n, M0=None, H0=None):
  """Taylor coefficients 0..n in time of the flow from X, of its derivative from M0 and of its second derivative
  from H0: a list with one to three members"""
  cols = [X[:, :, None]] + [A.map(np.broadcast_to, (len(X),) + A.l.shape[1:]) for A in (M0, H0) if A is not None]
  k = len(cols[1].l[0, 0]) + 1 if M0 is not None else 1
  T = columns(n, cols, [(k + q, [1 + a, 1 + b], [1 + b, 1 + a]) for q, (a, b) in enumerate(zip(_PA, _PB))] if H0 is not None else [])
  return [T[:, :, :, 0]] + ([T[:, :, :, 1:k]] if M0 is not None else []) + ([T[:, :, :, k:]] if H0 is not None else [])

def horner(C, h, n):
  s = C[n].copy()
  for k in range(n - 1, -1, -1):
    s = C[k] + s * h
  return s

# ---- One orbit in double-double arithmetic: numbers hi + lo, from error-free sums and products (Knuth, Dekker, Veltkamp).
def two_sum(a, b):
  s = a + b
  t = s - a
  return s, (a - (s - t)) + (b - t)

def two_prod(a, b):
  p, c, d = a * b, 134217729.0 * a, 134217729.0 * b
  x, y = c - (c - a), d - (d - b)
  u, v = a - x, b - y
  return p, ((x * y - p) + x * v + u * y) + u * v

def pair_sum(a, b):
  s, e = two_sum(a[0], b[0])
  return two_sum(s, e + (a[1] + b[1]))

def pair_times(a, c):
  """times a double c"""
  p, e = two_prod(a[0], c)
  return two_sum(p, e + a[1] * c)

def pair_mul(a, b):
  p, e = two_prod(a[0], b[0])
  return two_sum(p, e + (a[0] * b[1] + a[1] * b[0]))

def pair_over(a, k):
  """over a small integer k"""
  q = a[0] / k
  p, e = two_prod(q, k)
  return two_sum(q, (((a[0] - p) - e) + a[1]) / k)

def pair_dot(a, b, k):
  """sum of a_j b_(k - j) over j = 0..k"""
  f, g = slice(0, k + 1), slice(k, None, -1)
  p, e = two_prod(a[0][f], b[0][g])
  e = np.sum(e + (a[0][f] * b[1][g] + a[1][f] * b[0][g]), axis=0)
  s = np.cumsum(p, axis=0)  # one term after the other
  t = s[1:] - s[:-1]
  return two_sum(s[-1], e + np.sum((s[:-1] - (s[1:] - t)) + (p[1:] - t), axis=0))

_V = 2.0 ** -94  # every operation above has an error below _V times the sum of the moduli of its terms, for k < 24

def fine_step(states, h, n):
  """The Taylor polynomial of order n at the time h of the flow from the points states[0] and, if given, of its derivative along
  the vectors states[1]. A state is a pair x, low (|low| tiny) for x + low; so is a result, with an enclosure of the rest as low"""
  assert n < 24
  B, L = len(h), len(states)
  hi, lo, r, a = [np.zeros((L, 3, n + 1, B)) for _ in range(4)]  # |exact - hi - lo| <= r, a: upper bound of the modulus
  def put(l, i, k, v, rad):
    hi[l, i, k], lo[l, i, k] = v
    r[l, i, k] = rad * _F + _TINY
    a[l, i, k] = (np.abs(v[0]) + r[l, i, k]) * _F
  for l, (x, low) in enumerate(states):
    for i in range(3):
      put(l, i, 0, two_sum(x[:, i], low[:, i]), 0.0)
  for k in range(n):
    f, g, c = slice(0, k + 1), slice(k, None, -1), 1.0 / (k + 1)
    for l in range(L):
      terms = []
      for j in (2, 1):  # the coefficients of x z and x y, the bounds of their errors and of the sums of moduli
        v, e, q = None, 0.0, 0.0
        for y, z in ((0, l), (l, 0))[:l + 1]:
          w = pair_dot((hi[y, 0], lo[y, 0]), (hi[z, j], lo[z, j]), k)
          v = w if v is None else pair_sum(v, w)
          e = e + np.sum(a[y, 0][f] * r[z, j][g] + r[y, 0][f] * a[z, j][g], axis=0)
          q = q + np.sum(a[y, 0][f] * a[z, j][g], axis=0)
        terms.append((v, e, q))
      xz, xy = terms
      at = lambda i, q=1.0: (q * hi[l, i, k], q * lo[l, i, k])
      u, v, w = a[l, :, k]
      p, q, s = r[l, :, k]
      put(l, 0, k + 1, pair_over(pair_times(pair_sum(at(1), at(0, -1.0)), 10.0), k + 1), 10.0 * c * (p + q + 4 * _V * (u + v)))
      d = pair_sum(pair_sum(pair_times(at(0), 28.0), at(1, -1.0)), (-xz[0][0], -xz[0][1]))
      put(l, 1, k + 1, pair_over(d, k + 1), c * (28.0 * p + q + xz[1] + 6 * _V * (28.0 * u + v + xz[2])))
      d = pair_sum(xy[0], pair_over(pair_times(at(2), -8.0), 3.0))
      put(l, 2, k + 1, pair_over(d, k + 1), c * (3.0 * s + xy[1] + 6 * _V * (3.0 * w + xy[2])))
  s, rad, m = (hi[:, :, n], lo[:, :, n]), r[:, :, n], a[:, :, n]
  for k in range(n - 1, -1, -1):
    s = pair_sum(pair_times(s, h), (hi[:, :, k], lo[:, :, k]))
    m = (m * h + a[:, :, k]) * _F
    rad = (rad * h + r[:, :, k] + 3 * _V * m) * _F
  e = out(s[1] - rad, s[1] + rad)
  return [(s[0][l].T, e[l].transpose(1, 0)) for l in range(L)]

def known_shift(Q, r):
  """r = shift + rest for a set x + Q r: the float vector Q shift and the (tiny) enclosure of the rest"""
  low = np.einsum("nij,nj->ni", Q, r.mid())
  return low, r - matvec(frame_inverse(Q)[0], pt(low))

# ---- A priori enclosures over a time step [0, h]: Y with g(Y) inside Y, by widening Y until this holds.
def picard(g, Y, n, widen, least):
  ax = tuple(range(1, Y.l.ndim))
  for _ in range(n):
    Z = g(Y)
    ok = np.all(mag(Z) < _MAX_SAFE, axis=ax) & np.all((Z.l >= Y.l) & (Z.h <= Y.h), axis=ax)
    Y = where(ok.reshape((-1,) + (1,) * len(ax)), Z, grow(hull(Y, Z), widen * np.maximum(Z.h - Z.l, least)))
    if np.all(ok):
      break
  return Y, ok

def _start(Y, least, part=1.0):
  return grow(Y, part * np.maximum(0.5 * (Y.h - Y.l), least))

def tube_state(X, h):
  T = I(0.0, h[:, None])
  return picard(lambda Y: X + T * field(Y), _start(X + T * field(X), 1e-9, 0.5), 8, 0.35, 1e-10)

def tube_first(Y, h):
  J, T = jacobian(Y), I(0.0, h[:, None, None])
  one = np.broadcast_to(np.eye(3)[None, :, :], (len(Y), 3, 3)).copy()
  return picard(lambda M: one + T * matmul(J, M), _start(one + T * J, 1e-6), 10, 0.5, 1e-8)

def tube_second(Y, M, h):
  J, T, F2 = jacobian(Y), I(0.0, h[:, None, None]), second_forcing(M)
  return picard(lambda H: T * (matmul(J, H) + F2), _start(T * F2, 1e-8), 10, 0.5, 1e-8)

def product_forcing(D):
  """sum of x_i z_j and x_i y_j over i + j = r for the orders r = 2..p of the columns D (orders 1..p) in the field"""
  p = D.l.shape[2]
  R = izeros((len(D), 3, p - 1))
  for r in range(2, p + 1):
    a, b = D[:, 0, :r - 1], D[:, 1:, r - 2::-1]
    x, y = a * b[:, 1], a * b[:, 0]
    for i in range(r - 1):
      R[:, 1, r - 2], R[:, 2, r - 2] = R[:, 1, r - 2] - x[:, i], R[:, 2, r - 2] + y[:, i]
  return R

def tube_products(Y, D, h):
  J, T, zero = jacobian(Y), I(0.0, h[:, None, None]), izeros((len(Y), 3, 1))
  total = lambda G: product_forcing(D + cat([zero, G], axis=2))
  return picard(lambda G: T * (matmul(J, G) + total(G)), _start(T * product_forcing(D), 1e-8), 14, 0.5, 1e-8)

# ---- Lohner sets. A set is the list [x, Q, r] for x + Q r, then [M, S] for the derivative M + Q S and
# [H, T] for the second derivative H + Q T; x, Q, M, H are floats, r, S, T intervals, one entry per box.
def rowsum(A):
  return up(up(A[:, :, 0] + A[:, :, 1]) + A[:, :, 2])

def frame_defect(Q):
  """bound of |Q^T Q - 1| in the row sum norm"""
  return np.max(rowsum(mag(matmul(pt(np.swapaxes(Q, 1, 2)), Q) - np.eye(3)[None, :, :])), axis=1)

def frame_inverse(Q):
  """enclosure of Q^-1 for nearly orthogonal Q, and where it is valid"""
  QT, e = np.swapaxes(Q, 1, 2), frame_defect(Q)
  ok = np.isfinite(e) & (e < 0.01)
  f = up(np.where(ok, e, np.nan) / down(1.0 - np.where(ok, e, 0.0)))
  return grow(pt(QT), up(f[:, None, None] * np.max(np.abs(QT), axis=1)[:, None, :])), ok

def new_frame(A, rad):
  """orthogonal frame from the columns of A, longest edge first"""
  B = len(A)
  order = np.argsort(-(np.linalg.norm(A, axis=1) * np.maximum(rad, 1e-15)), axis=1)
  b = np.arange(B)[:, None]
  v0, v1 = A[b, :, order[:, 0:1]][:, 0, :], A[b, :, order[:, 1:2]][:, 0, :]
  norm = lambda v: np.linalg.norm(v, axis=1, keepdims=True)
  along = lambda v, e: np.sum(v * e, axis=1, keepdims=True) * e
  n0 = norm(v0)
  e0 = np.where(n0 > 1e-14, v0 / np.maximum(n0, 1e-30), np.array([1.0, 0.0, 0.0]))
  u1 = v1 - along(v1, e0)
  n1 = norm(u1)
  other = np.where(np.abs(e0[:, 0:1]) < 0.8, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
  other = other - along(other, e0)
  e1 = np.where(n1 > 1e-14, u1 / np.maximum(n1, 1e-30), other / norm(other))
  e2 = np.cross(e0, e1)
  Q = np.empty((B, 3, 3))
  Q[:, :, 0], Q[:, :, 1], Q[:, :, 2] = e0, e1, e2 / np.maximum(norm(e2), 1e-30)
  return Q

def hull_of(s):
  return s[0] + matvec(s[1], s[2])

def hull0(s):
  """hull that also contains the center"""
  return s[0] + matvec(s[1], hull(s[2], 0.0))

def mhull(M, Q, S):
  return M + matmul(Q, S)

def push(M, Q, S, st, G=None):
  """the pair (M, S) after the step st; G is added to the derivative"""
  D = matmul(st.DPhi, M)
  if G is not None:
    D = D + G
  M1 = D.mid()
  return [M1, matmul(matmul(st.Qi, matmul(st.DPhi, Q)), S) + matmul(st.Qi, D - M1)]

def lohner_matrix(Q, M):
  Qi, ok = frame_inverse(Q)
  assert np.all(ok)
  return [M.mid(), matmul(Qi, M - M.mid())]

def orders(p, first, last):
  """products of the lower orders for Taylor coefficients in a parameter: orders 1..p - 1 are the columns from `first`
  on, their orders 2..p started from 0 the columns from `last` on"""
  return [([first + r - 1] * (r < p) + [last + r - 2], slice(first, first + r - 1), slice(first + r - 2, first - 1, -1))
    for r in range(2, p + 1)]

def step(s, h, n, var=True, D=None):
  """One Taylor step of order n and size h (per box): new x, Q, r in .s, derivative .DPhi (only if var), tube .Y. If the
  boxes depend on a parameter and D holds the coefficients of orders 1..p of this family, also .G: what the products of
  lower orders add to the coefficients .DPhi D"""
  x, Q, r = s[:3]
  h = np.broadcast_to(np.asarray(h, dtype=np.float64), (len(x),))
  X = hull0(s)
  Y, ok = tube_state(X, h)
  st = NS(ok=ok, Y=Y)
  if not np.any(ok):
    return st
  fine = n > 14  # for the thin sets r is a tiny known shift with a far smaller uncertainty, which stays in r
  if fine:
    low, r = known_shift(Q, r)
    states = [(x, low)]
    if D is not None:  # the same for the first derivative along the family
      low, rest = known_shift(Q, s[4][:, :, 0])
      states.append((s[3][:, :, 0], low))
    states = fine_step(states, h, n)
    x1, c = states[0]
  else:
    c = horner(taylor(pt(x), n)[0], h[:, None], n)
    x1 = c.mid()
    c = c - x1
  one, hm = pt(np.eye(3)[None, :, :]), h[:, None, None]
  p = pt(h)
  for _ in range(n):
    p = p * h
  st.p = p[:, None, None]
  if D is None:
    J = horner(taylor(X, n, one)[1], hm, n)
  else:
    m = D.l.shape[2]
    products = orders(m, 4, m + 3)
    one = one.map(np.broadcast_to, (len(x), 3, 3))
    C = columns(n, [X[:, :, None], one, D[:, :, :-1], izeros((len(x), 3, m - 1))], products)
    J, G = horner(C[:, :, :, 1:4], hm, n), horner(C[:, :, :, m + 3:], hm, n)
  if var:
    st.Mt, okv = tube_first(Y, h)
    if D is None:
      CY, MY = [a[n + 1] for a in taylor(Y, n + 1, st.Mt)]
    else:
      Dt = matmul(st.Mt, D)
      Gt, okg = tube_products(Y, Dt, h)
      Dt = Dt + cat([izeros((len(x), 3, 1)), Gt], axis=2)
      C = columns(n + 1, [Y[:, :, None], st.Mt, Dt[:, :, :-1], Gt], products)[n + 1]
      CY, MY, okv = C[:, :, 0], C[:, :, 1:4], okv & okg
      st.G = cat([izeros((len(x), 3, 1)), G + st.p * C[:, :, m + 3:]], axis=2)
    st.DPhi = J + st.p * MY
    ok = ok & okv & np.all(fin(st.DPhi), axis=(1, 2))
  else:
    CY = taylor(Y, n + 1)[0][n + 1]
  err = c + p[:, None] * CY
  JQ = matmul(J, Q)
  Q1 = new_frame(JQ.mid(), 0.5 * (r.h - r.l))
  st.Qi, okq = frame_inverse(Q1)
  r1 = matvec(matmul(st.Qi, JQ), r) + matvec(st.Qi, err)
  st.s = [x1, Q1, r1]
  if fine and D is not None and var:
    # |D^2 Phi [a, b]| <= 2 h exp(2 rate h) |a| |b| for the flow Phi over the time h, from W' = J W + D^2 F [M a, M b]
    rate = np.max(rowsum(mag(jacobian(Y))), axis=1)
    ok = ok & (up(rate * h) < 2.0)
    bend = up(2.0 * h) * iv_exp(0.0, up(2.0 * up(np.where(ok, rate, 0.0) * h))).h
    big = lambda V: np.max(mag(V), axis=1)
    m1, e = states[1]
    e = grow(e + matvec(st.p * MY, D[:, :, 0]), up(up(bend * big(matvec(Q, r))) * big(D[:, :, 0]))[:, None])
    st.first = m1, matvec(st.Qi, e) + matvec(matmul(st.Qi, matmul(st.DPhi, Q)), rest)
  st.ok = ok & okq & np.all(fin(r1), axis=1) & np.all(np.isfinite(x1), axis=1)
  return st

def step_orders(s, h, n):
  """step of a family of orbits: s = [x, Q, r, M, S], and M + Q S are its coefficients of the orders 1..p"""
  st = step(s, h, n, True, mhull(s[3], s[1], s[4]))
  if np.any(st.ok):
    st.s += push(s[3], s[1], s[4], st, st.G)
    if n > 14:
      st.s[3][:, :, 0], st.s[4][:, :, 0] = st.first
    st.ok = st.ok & np.all(fin(st.s[4]) & np.isfinite(st.s[3]), axis=(1, 2))
  return st

def step2(s, h, n):
  """step with first and second derivatives"""
  st = step(s, h, n)
  if not np.any(st.ok):
    return st
  x, Q, r, M, S, H, T = s
  h = np.broadcast_to(np.asarray(h, dtype=np.float64), (len(x),))
  Mh = mhull(M, Q, S)
  Mt = matmul(st.Mt, Mh)
  Ht, ok = tube_second(st.Y, Mt, h)
  G = horner(taylor(hull0(s), n, Mh, izeros((len(x), 3, 3)))[2], h[:, None, None], n) + st.p * taylor(st.Y, n + 1, Mt, Ht)[2][n + 1]
  st.s += push(M, Q, S, st) + push(H, Q, T, st, G)
  st.ok = st.ok & ok & np.all(fin(st.s[6]) & np.isfinite(st.s[5]), axis=(1, 2))
  return st

def sel(s, i):
  return [a[i] for a in s]

def put(s, i, new):
  for a, b in zip(s, new):
    a[i] = b

# ---- Crossing of a surface g(X) = c, g linear; "up" says in which direction the flow crosses it.
def height(X):
  return X[:, 2]

def past(v, c, up_):
  return v.l > c if up_ else v.h < c

def locate(s, h, n, g, c, up_, full, var, below=None):
  """Crossing within one step h: .ok, time interval .dt from interval Newton steps, the set .s (with derivatives if
  full gives them) at a time .at in .dt, and a tube .Y that contains the path during .dt"""
  b = step(s, h, n, var)
  L = NS(ok=b.ok.copy())
  if not np.any(L.ok):
    return L
  speed = g(field(b.Y))
  L.ok &= past(g(hull_of(s)), c, not up_) & past(g(hull_of(b.s)), c, up_) & past(speed, 0.0, up_)
  if below is not None:
    L.ok &= b.Y.h[:, 2] < below
  L.dt = I(np.zeros(len(h)), h.copy())
  for k in range(5):
    if not np.any(L.ok):
      return L
    t = np.where(L.ok, L.dt.mid(), 0.0)
    b = step(s, t, n, False)
    L.ok = L.ok & b.ok
    if not np.any(L.ok):
      return L
    L.dt = meet(L.dt, t - (g(hull_of(b.s)) - c) / speed)
    L.ok &= L.dt.l <= L.dt.h
    if k < 4 and np.any(L.ok):  # the speed during the new bracket only
      b = step(s, np.where(L.ok, L.dt.l, 0.0), n, False)
      Y, ok = tube_state(hull_of(b.s), np.where(L.ok & b.ok, up(L.dt.h - L.dt.l), 0.0)) if np.any(b.ok) else (None, b.ok)
      new = g(field(Y)) if np.any(b.ok) else speed
      speed = where(ok & b.ok & past(new, 0.0, up_), new, speed)
  if not np.any(L.ok):
    return L
  L.at = np.where(L.ok, L.dt.mid(), 0.0)
  b = full(s, L.at, n)
  L.ok = L.ok & b.ok
  if not np.any(L.ok):
    return L
  L.s = b.s
  b = step(s, np.where(L.ok, L.dt.l, 0.0), n, False)
  L.ok = L.ok & b.ok
  if not np.any(L.ok):
    return L
  L.Y, ok = tube_state(hull_of(b.s), np.where(L.ok, up(L.dt.h - L.dt.l), 0.0))
  L.F = field(L.Y)
  L.ok = L.ok & ok & past(g(L.F), 0.0, up_)
  return L

def derivative_tubes(L):
  """enclosures of the first and second derivative during L.dt, by Gronwall from their values at L.at"""
  Q, M, S = L.s[1], L.s[3], L.s[4]
  L.half = up(np.maximum(L.at - L.dt.l, L.dt.h - L.at))
  L.J = jacobian(L.Y)
  rate = np.max(rowsum(mag(L.J)), axis=1)
  a = up(L.half * rate)
  L.wide = a >= 0.5
  L.ok = L.ok & ~L.wide
  rest = down(1.0 - np.where(L.ok, a, 0.0))
  largest = lambda X: np.max(mag(X), axis=1, keepdims=True)
  M0 = mhull(M, Q, S)
  L.M = grow(M0, up(up(np.where(L.ok, a, np.nan) / rest)[:, None, None] * largest(M0)))
  if len(L.s) == 7:
    half = L.half[:, None, None]
    L.Mt = M0 + pm(half) * matmul(L.J, L.M)
    L.F2 = second_forcing(L.M)
    H0 = mhull(L.s[5], Q, L.s[6])
    e = up(up(rate[:, None, None] * largest(H0)) + largest(L.F2))
    L.H = grow(H0, up(up(half * e) / rest[:, None, None]))

def surface_derivatives(rows, L, F1, DF1=None, gt=None):
  """derivatives of the coordinates of the crossing point; a function in rows applies the projection along the flow
  followed by one coordinate; gt = gradient of the crossing time"""
  Q, half, D, D2 = L.s[1], pm(L.half[:, None]), [], []
  for row in rows:
    q, j = row(Q), row(L.J)
    D.append(row(L.s[3]) + rdot(q, L.s[4]) + half * rdot(j, L.M))
    if gt is not None:
      f = row(DF1)
      U, a, b = rdot(f, L.Mt), gt[:, _PA], gt[:, _PB]
      v = row(L.s[5]) + rdot(q, L.s[6]) + half * (rdot(j, L.H) + row(L.F2))
      D2.append(v + b * U[:, _PA] + a * U[:, _PB] + a * b * dot(f, F1)[:, None])
  return [stack(D, axis=1)] + ([stack(D2, axis=1)] if D2 else [])

def cross_section(s, t, h, n, c=Z_SEC):
  """crossing of z = c downwards, step started at time t: x, y, time, then the derivatives that s carries"""
  k = len(s)
  L = locate(s, h, n, height, c, False, {3: lambda *a: step(*a, False), 5: step1, 7: step2}[k], k > 3)
  if not np.any(L.ok):
    return L
  x, Q, r = L.s[:3]
  dz, q = pt(x[:, 2]) - c, [L.F[:, i] / L.F[:, 2] for i in (0, 1)]
  L.center = [x[:, i] - dz * q[i] for i in (0, 1)]
  L.P = [Q[:, i, :] - q[i][:, None] * Q[:, 2, :] for i in (0, 1)]
  L.out = [L.center[i] + dot(L.P[i], r) for i in (0, 1)] + [t + L.dt]
  if k > 3:
    X = stack([L.out[0], L.out[1], ifull(len(x), c)], axis=1)
    F = field(X)
    L.ok = L.ok & (F.h[:, 2] < 0.0)
    q = [F[:, i] / F[:, 2] for i in (0, 1)]
    derivative_tubes(L)
    rows = [lambda A, i=i: A[:, i, :] - q[i][:, None] * A[:, 2, :] for i in (0, 1)]
    more = []
    if k == 7:
      more = [-L.Mt[:, 2, :] / F[:, 2:3]]
    D = surface_derivatives(rows, L, F, *([jacobian(X)] + more if more else []))
    L.out += D + more
    for d in D:
      L.ok = L.ok & np.all(fin(d), axis=(1, 2))
    L.ok = L.ok & fin(L.out[2])
  return L

def no_return(Y, before, leaving=False):
  """no crossing of the section z = 27, xy < 72 during a step with tube Y that started below height `before`"""
  p = Y[:, 0] * Y[:, 1]
  ok = (Y.h[:, 2] < 27.0) | (before <= 27.0) & (p.h < 72.0)
  return ok if leaving else ok | (Y.l[:, 2] > 27.0) | (p.l > 72.0)

def step1(s, h, n):
  st = step(s, h, n)
  if np.any(st.ok):
    st.s += push(s[3], s[1], s[4], st)
  return st

def carry(s, n, hit, shapes, last, turn, tmax, alive=None, g=height, c=Z_SEC, up_=False, leaving=False, careful=True,
          steps=350, least=1e-4, twin=None, tighten=None, move=None, twin_move=None, first=0.015625, calm=0.0):
  """Follow the boxes of the Lohner set s, with order n and steps halved on failure, until hit(run, set, step, boxes)
  gives their crossing of g = c. A box looks for the crossing once turn(phase, X) has brought its phase to `last`.
  careful: a step that may cross before this is noticed is refused. leaving: the path starts on the section and
  must not meet it again. calm: below this height z the steps are twice as long, if
  that works. twin: a second set, for the box centers, used by tighten to improve the first."""
  B = len(s[0])
  s = [a.copy() for a in s]
  alive = np.ones(B, dtype=bool) if alive is None else alive.copy()
  R = NS(ok=np.zeros(B, dtype=bool), t=izeros(B), h=np.full(B, first), wing=np.zeros(B, dtype=np.int8))
  clean, before, zmin, phase = np.ones(B, dtype=bool), np.full(B, 27.0), np.full(B, Z_SEC), np.zeros(B, dtype=np.int8)
  move = move or {3: lambda *a: step(*a, False), 5: step1, 7: step2}[len(s)]
  wait, pace, most = np.zeros(B), np.ones(B), np.full(B, 2.0)  # a step is R.h pace, pace <= most
  def halve(i, least=1e-4):
    most[i], R.h[i] = np.where(pace[i] > 1.0, 1.0, most[i]), R.h[i] * np.where(pace[i] > 1.0, 1.0, 0.5)
    pace[i] = 1.0
    alive[i] &= R.h[i] >= least
  R.out = [nans((B,) + sh) for sh in shapes]
  for _ in range(steps):
    a = np.flatnonzero(alive & ~R.ok & (R.t.h < tmax) & (wait == 0.0))
    if len(a) == 0:  # all boxes that have come to the crossing are treated together
      j = np.flatnonzero(wait > 0.0)
      if len(j) == 0:
        break
      L = hit(R, sel(s, j), np.minimum(R.h[j] * pace[j] * wait[j], 0.03125), j)
      wait[j], k = 0.0, j[L.ok]
      if len(k):
        R.ok[k] = L.valid[L.ok] if hasattr(L, "valid") else True
        for A, w in zip(R.out, L.out):
          A[k] = w[L.ok]
      wide = getattr(L, "wide", None)
      if wide is None:
        wide = np.zeros(len(j), dtype=bool)
      alive[j[~L.ok & wide]] = False
      halve(j[~L.ok & ~wide])
      alive[k] = False
      continue
    now = R.h[a] * pace[a]
    st = move(sel(s, a), now, n)
    ok = st.ok
    if twin:
      tw = twin_move(sel(twin, a), now)
      ok = ok & tw.ok
    halve(a[~ok], least)
    if not np.any(ok):
      continue
    i, new, Y = a[ok], sel(st.s, ok), st.Y[ok]
    if twin:
      tw = sel(tw.s, ok)
      tighten(new, tw, st.Qi[ok], i)
    X = hull_of(new)
    v, ready = g(X), phase[i] == last
    cross = ready & past(v, c, up_)
    touch = ready & (v.l <= c) & (v.h >= c)
    wait[i[cross]], wait[i[touch]] = 1.0, 2.0
    adv = ~cross & ~touch
    if careful:
      bad = adv & ready & (Y.l[:, 2] <= Z_SEC)
      halve(i[bad])
      adv &= ~bad
    j, X, Y = i[adv], X[adv], Y[adv]
    clean[j] &= no_return(Y, before[j], leaving) | (not careful and not leaving) & (X.l[:, 2] > 27) & ((Y[:, 0] * Y[:, 1]).h < 72.0)
    before[j] = X.h[:, 2]
    put(s, j, sel(new, adv))
    if twin:
      put(twin, j, sel(tw, adv))
    R.t[j] = R.t[j] + now[ok][adv]
    pace[j] = np.where(X.h[:, 2] < calm, most[j], 1.0)
    low = X.h[:, 2] < zmin[j]
    zmin[j[low]] = X.h[low, 2]
    R.wing[j[low]] = np.where(X.l[low, 0] > 0.0, 1, np.where(X.h[low, 0] < 0.0, -1, 0))
    phase[j] = turn(phase[j], X)
  R.ok &= clean
  return R

# ---- Coordinates: u, v along the eigenvectors at the origin, s, t along and across the strip of the section.
SQRT1201 = root(1201)
LAM1 = scale(0.5, SQRT1201 - 11.0)
LAM2 = scale(0.5, -11.0 - SQRT1201)
C1 = 1.0 + LAM1 / 10.0
C2 = 1.0 + LAM2 / 10.0
C1MC2 = SQRT1201 / 10.0
GAMMA = 10.0 / SQRT1201
AUX = -C2 / C1MC2
AUY = 1.0 / C1MC2
AVX = C1 / C1MC2
AVY = -1.0 / C1MC2
ES_X, ES_Y, SP_X, SP_Y = ratio(117, 125), ratio(-44, 125), ratio(44, 125), ratio(117, 125)
ES_MID = np.array([117.0 / 125.0, -44.0 / 125.0])
SP_MID = np.array([44.0 / 125.0, 117.0 / 125.0])

def u_of(X):
  return AUX * X[:, 0] + AUY * X[:, 1]

def v_of(X):
  return AVX * X[:, 0] + AVY * X[:, 1]

def uv_to_xy(u, v):
  return u + v, C1 * u + C2 * v

def xy_to_st(x, y):
  return SP_X * x + SP_Y * y, ES_X * x + ES_Y * y

def st_to_xy(s, t):
  return SP_X * s + ES_X * t, SP_Y * s + ES_Y * t

def poly(c, x):
  r = pt(_pair(x)[0] * 0.0 + float(c[0]))
  for a in c[1:]:
    r = r * x + float(a)
  return r

def lohner_box(Q, x, y, z, project, rz=None, low=None):
  """Lohner set for the center (x, y, z), x and y intervals, and the edges that project(a, b, e) gives in the
  directions of   directions of the first two columns of Q; e is what the rounding of the center leaves. With `low` the center is
  (x + low[0], y + low[1], z) for floats x, y"""
  if low is None:
    xm, ym = x.mid(), y.mid()
    ex, ey = x - xm, y - ym
  else:
    xm, ym, (ex, ey) = x, y, low
  r = [project(a, b, a * ex + b * ey) for a, b in ((Q[:, 0, 0], Q[:, 1, 0]), (Q[:, 0, 1], Q[:, 1, 1]))]
  e = frame_defect(Q)
  assert np.all(e < 1e-12)
  pad = up(up(3.0 * up(up(e / down(1.0 - e)) * np.max(np.abs(Q), axis=(1, 2)))) * up(mag(r[0]) + mag(r[1]) + 1e-15))
  z = np.full(len(xm), z) if np.ndim(z) == 0 else z
  return [np.stack([xm, ym, z], axis=1), Q, stack([grow(r[0], pad), grow(r[1], pad), izeros(len(xm)) if rz is None else rz], axis=1)]

def frames(ax, ay, bx, by, B):
  """matrices with first columns (ax, ay, 0), (bx, by, 0), (0, 0, 1)"""
  Q = np.zeros((B, 3, 3))
  Q[:, 0, 0], Q[:, 1, 0], Q[:, 0, 1], Q[:, 1, 1], Q[:, 2, 2] = ax, ay, bx, by, 1.0
  return Q

def box_uvz(u, v, z):
  um, vm, zm = u.mid(), v.mid(), z.mid()
  c2 = C2.mid()
  nv = math.hypot(1.0, c2)
  e, f = 1.0 / nv, c2 / nv
  du, dv = u - um, v - vm
  return lohner_box(frames(e, f, -f, e, len(um)), *uv_to_xy(pt(um), pt(vm)), zm,
    lambda a, b, r: r + ((a + b * C1) * du + (a + b * C2) * dv), z - zm)

def box_st(s, t):
  sm, tm = s.mid(), t.mid()
  ds, dt = s - sm, t - tm
  return lohner_box(frames(*SP_MID, *ES_MID, len(sm)), *st_to_xy(sm, tm), Z_SEC,
    lambda a, b, r: r + ((a * SP_X + b * SP_Y) * ds + (a * ES_X + b * ES_Y) * dt))

def ribbon_frame(slope, B):
  """frame with its first axis along the ribbon of the given slope"""
  n = np.hypot(1.0, slope)
  c, d = 1.0 / n, slope / n
  return frames(c * SP_MID[0] + d * ES_MID[0], c * SP_MID[1] + d * ES_MID[1],
    -d * SP_MID[0] + c * ES_MID[0], -d * SP_MID[1] + c * ES_MID[1], B)

def box_ribbon(s, rib, dt):
  """box |s - center| and t - t0(s) in dt, sheared along the ribbon"""
  sm, dm = s.mid(), dt.mid()
  ds, dd = s - sm, dt - dm
  T = poly(rib["t"], sm) + dm
  tm, m = T.mid(), poly(rib["dt"], sm)
  bend = up(0.5 * mag(poly(rib["ddt"], s)) * up(mag(ds) * mag(ds)))
  e = T - tm
  rest = out(down(e.l + dd.l) - bend, up(e.h + dd.h) + bend)
  ax, ay = SP_X + ES_X * m, SP_Y + ES_Y * m
  return lohner_box(ribbon_frame(np.polyval(rib["dt"], sm), len(sm)), *st_to_xy(sm, tm), Z_SEC,
    lambda a, b, r: r + ((a * ax + b * ay) * ds + (a * ES_X + b * ES_Y) * rest))

def section_matrix(Q):
  """derivative with respect to (s, t)"""
  M = izeros((len(Q), 3, 2))
  M[:, 0, 0], M[:, 1, 0], M[:, 0, 1], M[:, 1, 1] = SP_X, SP_Y, ES_X, ES_Y
  return lohner_matrix(Q, M)

def left_st(D):
  """derivatives of (x, y) -> derivatives of (s, t)"""
  return stack(xy_to_st(D[:, 0], D[:, 1]), axis=1)

# ---- The flow maps between the section, the wall |u| = 1/2 and the lid z = 5 of the cylinder around the origin.
def full_turn(p, X):
  """phase 1: below 26.5, phase 2: above 27 again"""
  p = np.where((p == 0) & (X.h[:, 2] < Z_SEC - 0.5), 1, p)
  return np.where((p == 1) & (X.l[:, 2] > Z_SEC), 2, p)

def rising(p, X):
  return np.where((p == 0) & (X.l[:, 2] > Z_SEC), 1, p)

def to_section(n):
  return lambda R, s, h, j: cross_section(s, R.t[j], h, n)

def starts_down(s):
  return field(hull0(s)).h[:, 2] < 0.0

def points(x, y):
  """Lohner sets for the points, or small boxes, (x, y) of the section"""
  B, r = len(x), izeros((len(x), 3))
  if isinstance(x, I):
    r[:, 0], r[:, 1], x, y = x - x.mid(), y - y.mid(), x.mid(), y.mid()
  return [np.stack([x, y, np.full(B, Z_SEC)], axis=1), np.broadcast_to(np.eye(3)[None, :, :], (B, 3, 3)).copy(), r]

def return_first(x, y, n, tmax, steps=350):
  """return of the points or small boxes (x, y) to the section, with first derivatives in (x, y)"""
  s = points(x, y)
  s += [s[1][:, :, :2].copy(), izeros((len(x), 3, 2))]
  R = carry(s, n, to_section(n), [(), (), (), (2, 2)], 2, full_turn, tmax, starts_down(s), steps=steps, least=1e-5)
  return dict(ok=R.ok, x1=R.out[0], y1=R.out[1], tau=R.out[2], DR=R.out[3], wing=R.wing)

def return_state(s, n, tmax):
  """return without derivatives"""
  R = carry(s, n, to_section(n), [()] * 3, 2, full_turn, tmax, starts_down(s), steps=400)
  return dict(ok=R.ok, x1=R.out[0], y1=R.out[1], tau=R.out[2], wing=R.wing)

def _rk4(f, w, h):
  k1 = f(w)
  k2 = f(w + 0.5 * h * k1)
  k3 = f(w + 0.5 * h * k2)
  k4 = f(w + h * k3)
  return w + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)

def _flow(w):
  """right hand side for x, y, z and any number of tangent vectors, in floats"""
  x, y, z = w[:3]
  r = [10.0 * (y - x), 28.0 * x - y - x * z, x * y - 8.0 / 3.0 * z]
  for k in range(3, len(w), 3):
    a, b, c = w[k:k + 3]
    r += [10.0 * (b - a), (28.0 - z) * a - b - x * c, y * a + x * b - 8.0 / 3.0 * c]
  return np.array(r)

def time_gradient(x, y, tmax):
  """approximate gradient of the return time in (x, y), a mere choice of coordinates in return_second"""
  B, dt = len(x), 0.005
  w = np.zeros((9, B))
  w[0], w[1], w[2], w[3], w[7] = x, y, Z_SEC, 1.0, 1.0
  todo, phase, g = np.ones(B, dtype=bool), np.zeros(B, dtype=np.int8), np.zeros((B, 2))
  for k in range(int(tmax / dt)):
    i = np.flatnonzero(todo)
    if len(i) == 0:
      break
    a = w[:, i]
    b = _rk4(_flow, a, dt)
    hit = (phase[i] == 1) & (a[2] >= Z_SEC) & (b[2] < Z_SEC)
    p, q, j = a[:, hit], b[:, hit], i[hit]
    e = p + (Z_SEC - p[2]) / (q[2] - p[2]) * (q - p)
    fz = e[0] * e[1] - 8.0 / 3.0 * Z_SEC
    m = np.abs(fz) > 0.001
    for c in (0, 1):
      g[j[m], c] = np.clip(-e[5 + 3 * c, m] / fz[m], -20.0, 20.0)
    todo[j] = False
    j = i[~hit]
    w[:, j] = b[:, ~hit]
    if k > 5:
      phase[j] = np.where((phase[j] == 0) & (w[2, j] > Z_SEC), 1, phase[j])
  return g

def drift(base, C, r, p, q):
  """mean value form: base + sum over the box edges j of (C_0j p + C_1j q) r_j"""
  for j in (0, 1):
    base = base + (C[:, 0, j] * p + C[:, 1, j] * q) * r[:, j]
  return base

def return_second(s, n, tmax, basis):
  """return of boxes with first and second derivatives in the basis (B, 2, 2) of the section. Derivatives are taken
  along the flow-corrected directions basis + c F; the values at the box centers improve them (mean value form)."""
  x, Q, r = s
  B, b = len(x), basis
  assert np.all((r.l <= 0.0) & (r.h >= 0.0)) and not np.any(r.l[:, 2]) and not np.any(r.h[:, 2])
  det = pt(b[:, 0, 0]) * b[:, 1, 1] - pt(b[:, 0, 1]) * b[:, 1, 0]
  regular = (det.l > 0.0) | (det.h < 0.0)
  det = where(regular, det, 1.0)
  inv = ((b[:, 1, 1] / det, -b[:, 0, 1] / det), (-b[:, 1, 0] / det, b[:, 0, 0] / det))
  C = izeros((B, 2, 2))
  for i in (0, 1):
    for j in (0, 1):
      C[:, i, j] = inv[i][0] * Q[:, 0, j] + inv[i][1] * Q[:, 1, j]
  c = time_gradient(x[:, 0], x[:, 1], tmax)
  c = np.stack([c[:, 0] * b[:, 0, k] + c[:, 1] * b[:, 1, k] for k in (0, 1)], axis=1)
  def first(F):
    M = izeros((B, 3, 2))
    M[:, :2, :] = b
    for a in (0, 1):
      M[:, :, a] = M[:, :, a] + c[:, a:a + 1] * F
    return M
  X = hull0(s)
  F, J = field(X), jacobian(X)
  Jb = [b[:, 0:1, a] * J[:, :, 0] + b[:, 1:2, a] * J[:, :, 1] for a in (0, 1)]
  JF = matmul(J, F[:, :, None])[:, :, 0]
  H = izeros((B, 3, 3))
  for k, (i, j) in enumerate(((0, 0), (0, 1), (1, 1))):
    ci, cj = c[:, i:i + 1], c[:, j:j + 1]
    H[:, :, k] = cj * Jb[i] + ci * Jb[j] + pt(ci) * cj * JF
  M = first(field(pt(x)))
  twin = [x.copy(), *points(x[:, 0], x[:, 1])[1:], M.mid(), M - M.mid()]
  def tighten(new, tw, Qi, i):
    M, H = mhull(new[3], new[1], new[4]), mhull(new[5], new[1], new[6])
    A = matmul(jacobian(hull0(new)), M)
    M0 = mhull(tw[3], tw[1], tw[4])
    C1_, r1, c1 = C[i][:, :, :, None], r[i, :2, None], c[i]
    N = stack([drift(M0[:, :, a], C1_, r1, H[:, :, a] - c1[:, 0:1] * A[:, :, a], H[:, :, a + 1] - c1[:, 1:2] * A[:, :, a])
      for a in (0, 1)], axis=2)
    N = meet(M, N)
    k = np.flatnonzero(np.all(N.l <= N.h, axis=(1, 2)) & (np.max(N.h - N.l, axis=(1, 2)) < 0.9 * np.max(M.h - M.l, axis=(1, 2))))
    N = N[k]
    new[3][k] = N.mid()
    new[4][k] = matmul(Qi[k], N - N.mid())
  s = [x, Q, r] + lohner_matrix(Q, first(F)) + lohner_matrix(Q, H)
  R = carry(s, n, to_section(n), [(), (), (), (2, 2), (2, 3), (2,)], 2, full_turn, tmax, starts_down(s) & regular, steps=260,
    twin=twin, tighten=tighten, twin_move=lambda s, h: step1(s, h, n))
  x1, y1, tau, D, D2, gt = R.out
  gt = gt + c
  xc, yc = nans(B), nans(B)
  i = np.flatnonzero(R.ok)
  if len(i):
    mid = return_first(x[i, 0], x[i, 1], n, tmax, 260)
    ok = mid["ok"]
    i = i[ok]
    xc[i], yc[i] = mid["x1"][ok], mid["y1"][ok]
    DR, C, r = mid["DR"][ok], C[i], r[i, :2]
    N = izeros((len(i), 2, 2))
    for a in (0, 1):
      for k in (0, 1):
        N[:, a, k] = drift(DR[:, a, 0] * b[i, 0, k] + DR[:, a, 1] * b[i, 1, k], C, r, D2[i, a, k], D2[i, a, k + 1])
    N = meet(D[i], N)
    ok1 = np.all(N.l <= N.h, axis=(1, 2))
    D[i[ok1]] = N[ok1]
    N = meet(tau[i], drift(mid["tau"][ok], C, r, gt[i, 0], gt[i, 1]))
    ok1 = N.l <= N.h
    tau[i[ok1]] = N[ok1]
  return dict(ok=R.ok, x1=x1, y1=y1, x1_c=xc, y1_c=yc, tau=tau, gtau=gt, DR=D, D2R=D2, wing=R.wing)

def _wall_set(z, v):
  """boxes on the wall u = 1/2, derivatives in (z, v)"""
  s = box_uvz(pt(np.full(len(z), 0.5)), v, z)
  M = izeros((len(z), 3, 2))
  M[:, 2, 0], M[:, 0, 1], M[:, 1, 1] = 1.0, 1.0, C2
  return s + lohner_matrix(s[1], M)

def wall_to_section(z, v, n):
  R = carry(_wall_set(z, v), n, to_section(n), [(), (), (), (2, 2)], 1, rising, 2.0, careful=False, steps=200)
  return dict(ok=R.ok, x1=R.out[0], y1=R.out[1], tau=R.out[2], DR=R.out[3])

def wall_to_section2(z, v, n):
  """the same with second derivatives; first derivatives improved by the mean value form"""
  B = len(z)
  s = _wall_set(z, v) + [np.zeros((B, 3, 3)), izeros((B, 3, 3))]
  R = carry(s, n, to_section(n), [(), (), (), (2, 2), (2, 3), (2,)], 1, rising, 2.0, steps=220)
  x1, y1, tau, D, D2, gt = R.out
  i = np.flatnonzero(R.ok)
  if len(i):
    zm, vm = z[i].mid(), v[i].mid()
    c = wall_to_section(pt(zm), pt(vm), n)
    ok = c["ok"]
    i, dz, dv, N = i[ok], z[i[ok]] - zm[ok], v[i[ok]] - vm[ok], c["DR"][ok]
    for a in (0, 1):
      for k in (0, 1):
        N[:, a, k] = N[:, a, k] + (D2[i, a, k] * dz + D2[i, a, k + 1] * dv)
    N = meet(D[i], N)
    ok = np.all(N.l <= N.h, axis=(1, 2))
    D[i[ok]] = N[ok]
  return dict(ok=R.ok, gt=gt, x1=x1, y1=y1, tau=tau, DR=D, D2R=D2)

def section_to_lid(s, n):
  """from the section down to z = 5: u, v there with first and second derivatives D, D2 in (s, t)"""
  B = len(s[0])
  def hit(R, s, h, j):
    L = cross_section(s, R.t[j], h, n, 5.0)
    L.wide = None
    return L
  R = carry(s + section_matrix(s[1]) + [np.zeros((B, 3, 3)), izeros((B, 3, 3))], n, hit,
    [(), (), (), (2, 2), (2, 3), (2,)], 0, lambda p, X: p, 1.5, c=5.0, leaving=True, careful=False, steps=150)
  X = stack(R.out[:2], axis=1)
  D, D2 = [stack([u_of(A), v_of(A)], axis=1) for A in R.out[3:5]]
  return dict(ok=R.ok, u=u_of(X), v=v_of(X), t=R.out[2], D=D, D2=D2)

def section_to_wall(s, side, n, basis):
  """from the section past the origin to the wall u = side/2: z, v there with derivatives in the basis of the section"""
  c, up_, B = 0.5 * side, side > 0, len(s[0])
  def hit(R, s, h, j):
    L = locate(s, h, n, u_of, c, up_, step2, False, 27.0)
    if not np.any(L.ok):
      return L
    x, Q, r = L.s[:3]
    fu, X = u_of(L.F), pt(x)
    qz, qv, du = L.F[:, 2] / fu, v_of(L.F) / fu, u_of(X) - c
    Qu = u_of(Q)
    z = x[:, 2] - du * qz + dot(Q[:, 2, :] - qz[:, None] * Qu, r)
    v = v_of(X) - du * qv + dot(v_of(Q) - qv[:, None] * Qu, r)
    L.out = [z, v, R.t[j] + L.dt]
    X = stack([*uv_to_xy(ifull(len(j), c), v), z], axis=1)
    F = field(X)
    fu = u_of(F)
    L.ok = L.ok & past(fu, 0.0, up_)
    qz, qv = F[:, 2] / fu, v_of(F) / fu
    derivative_tubes(L)
    L.wide = None
    rows = [stack([-(qz * AUX), -(qz * AUY), ifull(len(j), 1.0)], axis=1),
            stack([AVX - qv * AUX, AVY - qv * AUY, izeros(len(j))], axis=1)]
    gt = -u_of(L.Mt) / fu[:, None]
    D = surface_derivatives([lambda A, p=p: rdot(p, A) for p in rows], L, F, jacobian(X), gt)
    L.ok = L.ok & np.all(fin(D[1]), axis=(1, 2))
    L.out += D + [gt + 0.0]
    return L
  M = np.zeros((B, 3, 2))
  M[:, :2, :] = basis
  R = carry(s + [M, izeros((B, 3, 2)), np.zeros((B, 3, 3)), izeros((B, 3, 3))], n, hit,
    [(), (), (), (2, 2), (2, 3), (2,)], 1,
    lambda p, X: np.where((p == 0) & (X.h[:, 2] < 15.0) & past(u_of(X), c, not up_), 1, p),
    3.5, g=u_of, c=c, up_=up_, leaving=True, careful=False, steps=250)
  z, v, t, D, D2, gt = R.out
  return dict(ok=R.ok, gt=gt, z=z, v=v, t1=t, Dzv=D, D2zv=D2)

# ---- Small helpers for tables of boxes: dictionaries whose entries are arrays or intervals with one row per box.
def top(x):
  return float(np.max(x))

def bottom(x):
  return float(np.min(x))

def nonzero(X):
  return (X.l > 0.0) | (X.h < 0.0)

def mig(X):
  """smallest absolute value, for intervals without 0"""
  return np.minimum(np.abs(X.l), np.abs(X.h))

def positive(X):
  """|X| for intervals without 0"""
  return where(X.l > 0.0, X, -X)

def span(X):
  """hull of all rows"""
  return I(np.min(X.l, axis=0), np.max(X.h, axis=0))

def pick(q, i):
  return {k: v[i] for k, v in q.items()}

def join(qs):
  return {k: (cat if isinstance(v, I) else np.concatenate)([q[k] for q in qs]) for k, v in qs[0].items()}

def ranges(lo, hi):
  """all pairs (i, j) with lo[i] <= j <= hi[i]"""
  n = hi - lo + 1
  i = np.repeat(np.arange(len(lo)), n)
  return i, np.arange(len(i)) + np.repeat(lo - np.r_[0, np.cumsum(n)[:-1]], n)

def tiles(a, b):
  """product of the subdivisions with edges a and b"""
  m, n = len(a) - 1, len(b) - 1
  return I(np.repeat(a[:-1], n), np.repeat(a[1:], n)), I(np.tile(b[:-1], m), np.tile(b[1:], m))

def halve_boxes(X, Y, w, rho):
  """halve X where it is at least rho times as wide as Y, otherwise Y"""
  wide = X.h - X.l >= rho * (Y.h - Y.l)
  x, y, v, x1, y1, v1 = X[wide], Y[wide], w[wide], X[~wide], Y[~wide], w[~wide]
  a, b = x.mid(), y1.mid()
  return (cat([I(x.l, a), I(a, x.h), x1, x1]), cat([y, y, I(y1.l, b), I(b, y1.h)]), np.concatenate([v, v, v1, v1]))

def subdivide(what, X, Y, w, test, rho, batch, first=0):
  """test(depth, X, Y, w) returns which boxes are good and a table of their data; the others are halved, at most 4 times"""
  found = []
  for depth in range(first, 5):
    if not len(X):
      break
    rest = []
    for i in range(0, len(X), batch):
      x, y, v = X[i:i + batch], Y[i:i + batch], w[i:i + batch]
      good, data = test(depth, x, y, v)
      rest.append(halve_boxes(x[~good], y[~good], v[~good], rho))
      if np.any(good):
        found.append(data)
    X, Y, w = cat([r[0] for r in rest]), cat([r[1] for r in rest]), np.concatenate([r[2] for r in rest])
  assert not len(X), f"{what}: {len(X)} boxes left"
  return join(found)

# ---- The strip |t - t0(s)| <= t_pad of the section. Its polynomials are a numerical fit; nothing is assumed of them.
def make_ribbon():
  t = np.array([7.277836659452493e-14, -6.209990948479493e-13, -1.5578487810532076e-11, 1.0635090663043704e-10,
    1.531288729204207e-09, -8.700986741110202e-09, -5.654427954138663e-08, 1.08314886631709e-07, 3.5900824206817547e-06,
    -3.822955195269262e-05, 0.0005937049980031528, -0.01159958439677311, 0.25520718269433473, 3.062406321713752])
  ms = np.array([1.009484598411163e-10, -8.015693419632227e-10, -9.960894195889635e-09, 4.152704449900807e-08,
    6.191759845523316e-07, -2.255245240803845e-06, 3.892129966759361e-05, -0.0009269316222670909, 0.007178952331328148,
    0.011834334933723767])
  R = dict(t=t, ms=ms, s_gam=0.05698579882486854, s_min=-9.75, s_max=9.45, t_pad=0.003, dt=np.polyder(t), ddt=np.polyder(t, 2))
  for a, b, j in zip(t, R["dt"], range(len(t) - 1, 0, -1)):  # the derivatives must be exact in double precision
    assert Fraction(a) * j == Fraction(b)
  for a, b, j in zip(t, R["ddt"], range(len(t) - 1, 1, -1)):
    assert Fraction(a) * j * (j - 1) == Fraction(b)
  e, pad = np.linspace(R["s_min"], R["s_max"], 2001), R["t_pad"]
  s = I(e[:-1], e[1:])
  assert top(mag(poly(R["dt"], s))) < 5.0 and TAN_U.l > 0.03
  assert np.all(down(poly(t, s).l + poly(t, -s).l) > 2.0)  # the strip and its mirror image are disjoint
  x, y = st_to_xy(s, poly(t, s) + pm(pad))
  assert np.max((x * y).h) < 72.0  # the flow crosses the strip downwards
  return R

# ---- Cones of directions in the section.
TAN_U = iv_tan_deg(4.5)

def cone_slopes(m, tan):
  """slopes of the directions within the angle around the slope m"""
  p = m * tan
  return I(((m - tan) / (1.0 + p)).l, ((m + tan) / (1.0 - p)).h)

def in_cone(X, m, tan):
  """is the slope X within the angle around every slope of the interval m?"""
  lo, hi = (m.h - tan) / (1.0 + m.h * tan), (m.l + tan) / (1.0 - m.l * tan)
  return (X.l >= lo.h) & (X.h <= hi.l)

def along(J, m):
  """J (1, m)"""
  return J[:, 0, 0] + J[:, 0, 1] * m, J[:, 1, 0] + J[:, 1, 1] * m

def mat2(A, B):
  return A[:, :, 0, None] * B[:, None, 0, :] + A[:, :, 1, None] * B[:, None, 1, :]

def cone_basis(sm, rib):
  """basis of the section from the directions of the strip (slope t0') and of the stable cone (slope ms)"""
  m, q, B = np.polyval(rib["dt"], sm), np.polyval(rib["ms"], sm), np.empty((len(sm), 2, 2))
  for i in (0, 1):
    B[:, i, 0], B[:, i, 1] = SP_MID[i] + m * ES_MID[i], q * SP_MID[i] + ES_MID[i]
  return B

def in_basis(B, x, y):
  """coordinates of the vector (x, y) in the basis B"""
  det = pt(B[:, 0, 0]) * B[:, 1, 1] - pt(B[:, 0, 1]) * B[:, 1, 0]
  return (B[:, 1, 1] * x - B[:, 0, 1] * y) / det, (B[:, 0, 0] * y - B[:, 1, 0] * x) / det

def to_st_basis(J, B):
  """derivative in the basis B -> derivative in (s, t)"""
  c = [in_basis(B, *e) for e in ((SP_X, SP_Y), (ES_X, ES_Y))]
  return stack([J[:, :, 0] * a[:, None] + J[:, :, 1] * b[:, None] for a, b in c], axis=2)

def inside(s1, rib):
  return (s1.l >= rib["s_min"] + 0.02) & (s1.h <= rib["s_max"] - 0.02)

def residual(rib, J, s1, t1, sc, tc, change):
  """t1 - t0(s1) on the image (s1, t1) of a box, and whether it is within the strip: mean value form around the image
  (sc, tc) of a point. J: derivative; change(a, b): variation over the box of the function with gradient (a, b)"""
  m = poly(rib["dt"], sc)
  a, b = [J[:, 1, k] - m * J[:, 0, k] for k in (0, 1)]
  far = np.maximum(up(s1.h - sc.l), up(sc.h - s1.l))
  bend = up(0.5 * mag(poly(rib["ddt"], s1)) * up(far * far))
  r = meet(grow(tc - poly(rib["t"], sc) + change(a, b), bend), t1 - poly(rib["t"], s1))
  return r, (r.l > -rib["t_pad"]) & (r.h < rib["t_pad"]) & (r.l <= r.h)

def check_image(rib, s, dt, s1, t1, J, sc, tc, x):
  """Do the boxes s, t - t0(s) in dt land inside the strip, and is the unstable cone (4.5 degrees around the strip) mapped into
  itself? df: |ds1/ds| for the directions of the cone. (sc, tc): image of the box centers x; J: derivative in (s, t)"""
  s0, t0 = xy_to_st(pt(x[:, 0]), pt(x[:, 1]))
  ds, m = s - s0, poly(rib["dt"], s0)
  d = mag(ds)
  rest = grow(dt - (t0 - poly(rib["t"], s0)), up(0.5 * mag(poly(rib["ddt"], hull(s, s0))) * up(d * d)))
  r, ok = residual(rib, J, s1, t1, sc, tc, lambda a, b: (a + m * b) * ds + b * rest)
  vs, vt = along(J, cone_slopes(poly(rib["dt"], s), TAN_U))
  ok &= inside(s1, rib) & nonzero(vs)
  df = positive(where(ok, vs, np.nan))
  return NS(ok=ok, cone=ok & in_cone(vt / vs, poly(rib["dt"], s1), TAN_U), df=df, spread=df.h / df.l)

def area_change(X, x1, y1, tau):
  """upper bound of |det| of the derivative of the return map: ratio of the speeds through the section at the box X and
  its image, times exp(-(11 + 8/3) tau)"""
  F = mag(X[:, 0] * X[:, 1] - BETA * Z_SEC)
  return up(up(F / mig(x1 * y1 - BETA * Z_SEC)) * decay(down(11.0 + BETA.l), tau.l))

def decay(rate, t):
  """upper bound of exp(-rate t)"""
  return iv_exp(0.0, up(-down(rate * t))).h

def rectangle_covered(za, zb, va, vb, z, v):
  """is [za, zb] x [va, vb] covered by the boxes z x v?"""
  cuts = sorted({za, zb}.union(x for x in np.r_[z.l, z.h].tolist() if za < x < zb))
  for a, b in zip(cuts, cuts[1:]):
    i = (z.l <= a) & (z.h >= b) & (v.h >= va) & (v.l <= vb)
    at = -np.inf
    for l, h in sorted(zip(v.l[i].tolist(), v.h[i].tolist())):
      if l > max(at, va):
        return False
      at = max(at, h)
      if at >= vb:
        break
    if at < vb:
      return False
  return len(z) > 0

# ---- The cylinder |u| <= 1/2, |v| <= 0.08, 0 <= z <= 5 around the origin.
def saddle_cylinder():
  """Invariant cones and rates for the passage from the lid z = 5 to the wall |u| = 1/2. The stable manifold of the
  origin is a graph |u| <= psi there. Written for the quotients of a tangent vector or of the tangent plane of the flow
  surface; the constants k1, k2 (plane), cv, cz (vector), Ka, Kb, Kc (second derivatives) bound them, and every
  assertion says that the vector field points into the corresponding cone at its boundary."""
  ru, rv, rz, eps, Sv, Sz, k1, k2, cv, cz = 0.5, 0.08, 5.0, 0.005, 0.08, 0.006, 0.35, 0.25, 0.12, 0.28
  Ka, Kb, Kc, g, G = 2.5, 2.0, 1.5, GAMMA.h, GAMMA * rz
  assert ((LAM2 + G) * rv + G * ru).h < 0.0  # |v| decreases on |v| = rv
  # the stable manifold follows u = -eta(z) v, eta from its series; residual of the invariance equation
  gap, d12 = LAM1.mid() - LAM2.mid(), LAM1 - LAM2
  a1 = GAMMA.mid() / (gap + 8.0 / 3.0)
  a2 = 2.0 * GAMMA.mid() * a1 / (gap + 16.0 / 3.0)
  a3 = (2.0 * GAMMA.mid() * a2 + GAMMA.mid() * a1 * a1) / (gap + 8.0)
  e = np.linspace(0.0, rz, 51)
  z = I(e[:-1], e[1:])
  eta = z * (a1 + (a2 + a3 * z) * z)
  slope = a1 + (2.0 * a2 + out(3.0 * a3, 3.0 * a3) * z) * z
  eta_max = top(mag(eta))
  psi = up(up(eta_max + eps) * rv)
  c12, u2, v2 = C1 + C2, I(0.0, up(ru * ru)), I(0.0, up(rv * rv))
  q = C1 * u2 + c12 * pm(up(ru * rv)) + C2 * v2
  q0 = C1 * I(0.0, up(psi * psi)) + c12 * pm(up(psi * rv)) + C2 * v2
  gz = GAMMA * z
  res = (d12 - scale(2.0, gz)) * eta - gz - gz * (eta * eta) + BETA * z * slope - slope * q0
  assert np.all(((d12 - 2.0 * G * (pt(1.0) + eta_max + eps)) * eps - top(mag(res))).l > 0.0)
  # slopes Sv, Sz of the stable manifold in v and z
  ac, a2c = float(mag(c12)), 2.0 * float(mag(C2))
  zu, zv = up(up(2.0 * C1.h * psi) + up(ac * rv)), up(up(ac * psi) + up(a2c * rv))
  assert ((d12 - 2.0 * G) * Sv - (G * (pt(Sv) * Sv + 1.0) + pt(zv) * Sz + pt(zu) * Sv * Sz)).l > 0.0
  assert ((LAM1 + BETA - G) * Sz - (GAMMA * (pt(1.0) + eta_max + eps) * rv * (pt(1.0) + Sv) + G * Sv * Sz + pt(Sz) * Sz * zu)).l > 0.0
  # rate mu of the distance u - psi_s(v, z) from the stable manifold
  Juv, Juz = up(g * rz), up(g * up(ru + rv))
  Jzu, Jzv = up(up(2.0 * C1.h * ru) + up(ac * rv)), up(up(ac * ru) + up(a2c * rv))
  L1 = I(down(LAM1.l - Juv), LAM1.h)
  mu = grow(L1, up(up(g * rz * Sv) + up(Sz * up(up(C1.h * up(ru + psi)) + up(ac * rv)))))
  # the plane spanned by the flow and an unstable vector: growth omega, cones k1, k2
  Dz, Dv, Dvz = I(down(down(LAM1.l - BETA.h) - Juv), up(LAM1.h - BETA.l)), up(LAM1.h + LAM2.h), up(up(LAM2.h - BETA.l) + Juv)
  omega = grow(Dz, up(up(Jzv * k1) + up(Juv * k2)))
  assert ((omega - Dv) * k1 - (pt(Juz) + pt(Juz) * k2)).l > 0.0
  assert ((omega - Dvz) * k2 - (pt(Juv) + pt(Jzu) * k1)).l > 0.0
  udot = grow(L1 * ru, up(Juv * rv))  # speed |u'| at the wall
  fall = BETA * rz - q  # speed |z'| at the lid
  assert mu.l > 9.0 and omega.l > 6.5 and udot.l > 4.0 and fall.l > 6.0
  # an unstable tangent vector: growth nu, cones cv, cz
  nu = grow(L1, up(up(Juv * cv) + up(Juz * cz)))
  assert ((nu - up(LAM2.h + Juv)) * cv - (pt(Juv) + pt(Juz) * cz)).l > 0.0
  assert ((nu + BETA) * cz - (pt(Jzu) + pt(Jzv) * cv)).l > 0.0
  k1_rate, k2_rate = down(omega.l - Dv), down(omega.l - Dvz)
  k1_eq, k2_eq = up(up(Juz + up(Juz * k2)) / k1_rate), up(up(Juv + up(Jzu * k1)) / k2_rate)
  # |mu - LAM1 + (1 + psi_v) GAMMA z| <= H, and omega - mu + BETA has over the time T an integral of modulus at most A + B T
  H = up(Sz * up(up(C1.h * up(ru + psi)) + up(ac * rv)))
  E = up(g * up(k2_eq + Sv))
  A = up(up(up(Jzv * up(k1 / k1_rate)) + up(Juv * up(k2 / k2_rate))) + up(E * up(rz / BETA.l)))
  B = up(up(H + up(Jzv * k1_eq)) + up(E * up(q.h / BETA.l)))
  assert k2_rate > 0.0 and A < 0.12 and B < 0.04
  # variation of the plane along the vector stays below Z_eq, against the term bnd that makes 1/|ds1/ds| monotone in the core
  f = max(up(up(g * cz) + up(up(ac + up(a2c * cv)) * k1) + up(g * cz * k2)), up(up(g * up(1.0 + cv)) * up(1.0 + k2)),
    up(up(up(g * cz) * up(1.0 + k2)) + up(up(up(2.0 * C1.h) + up(ac * cv)) * k1)))
  rows = max(up(Dz.h + up(Jzv + Juv)), up(Dv + up(Juz + Juz)), up(Dvz + up(Juv + Jzu)))
  drift_ = down(down(nu.l + omega.l) - rows)
  Z_eq, bnd = up(f / drift_), down(omega.l / udot.h)
  assert drift_ > 3.0 and down(bnd - Z_eq) > 0.5
  # second derivatives of the surface v = V(u, z)
  lv, lu = up(LAM2.h + Juv), down(LAM1.l - Juv)
  da = up(up(lv + up(2.0 * BETA.h)) + up(up(3.0 * Jzv * k1) + up(2.0 * Juv * k2)))
  db = up(up(up(lv + BETA.h) - lu) + up(up(2.0 * Jzv * k1) + up(2.0 * Juv * k2)))
  dc = up(up(lv - down(2.0 * lu)) + up(up(Jzv * k1) + up(3.0 * Juv * k2)))
  assert da < -5.0 and db < -15.0 and dc < -25.0
  ab = up(up(2.0 * Juz) + up(2.0 * Juv * k1))
  fa = up(up(2.0 * g * k1 * up(1.0 + k2)) + up(a2c * up(k1 * up(k1 * k1))))
  fb = up(up(g * up(up(1.0 + k2) * up(1.0 + k2))) + up(up(ac + up(a2c * k2)) * up(k1 * k1)))
  fc = up(up(up(up(2.0 * C1.h) + up(ac * k2)) * k1) + up(up(ac + up(a2c * k2)) * up(k1 * k2)))
  assert down(-da * Ka) > up(up(ab * Kb) + fa)
  assert down(-db * Kb) > up(up(up(up(Jzu + up(Jzv * k2)) * Ka) + up(up(Juz + up(Juv * k1)) * Kc)) + fb)
  assert down(-dc * Kc) > up(up(up(up(2.0 * Jzu) + up(2.0 * Jzv * k2)) * Kb) + fc)
  return NS(ru=ru, rv=rv, rz=rz, psi=psi, ratio=up(eta_max + eps), Sv=Sv, k1=k1, k2=k2, cv=cv, q=q, mu=mu, du=pt(ru) + pm(psi), omega=omega,
    udot=udot, fall=fall, k1_rate=k1_rate, k1_eq=k1_eq, H=H, A=A, B=B, Ka=Ka, Kb=Kb, Kc=Kc, Z_eq=Z_eq, bnd=bnd, drift=drift_, da=da,
    Juv=Juv, Juz=Juz, Jzu=Jzu, Jzv=Jzv, Ka_eq=up(up(up(ab * Kb) + fa) / down(-da)),
    wn=up(up(up(-BETA.l + up(Jzv * k1)) + up(Juv * up(k2 + cv))) + up(Juz * cz)))

# ---- The collar 0.00025 <= |s - s_gam| <= 0.3 and the core |s - s_gam| <= 0.00025 around the point s_gam of the
# strip whose orbit runs into the origin.
CORE, COLLAR = 0.00025, 0.3

def core_entry(rib, sad):
  """From the core to the lid; time T spent at least in the cylinder and the part of the wall that is reached"""
  e = np.linspace(rib["s_gam"] - CORE, rib["s_gam"] + CORE, 9)
  s = I(e[:-1], e[1:])
  R = section_to_lid(box_st(s, grow(poly(rib["t"], s), rib["t_pad"])), 10)
  assert np.all(R["ok"])
  u, v = top(mag(R["u"])), top(mag(R["v"]))
  assert u <= sad.ru and v <= sad.rv and R["u"].h[0] < -sad.psi and R["u"].l[-1] > sad.psi
  far = up(u + sad.psi)
  T = max(0.0, down(iv_log(*pt(down(sad.du.l / far))).l / sad.mu.h))
  z_out = min(5.0, up(up(sad.rz * decay(BETA.l, T)) + up(max(0.0, sad.q.h) / BETA.l)))
  rate = down(-up(LAM2.h + sad.Juv))
  assert rate > 0.0
  v_eq = up(up(GAMMA.h * sad.rz * sad.ru) / rate)
  v = max(v, v_eq)
  gone = iv_exp(down(-up(rate * T)), 0.0).l
  v_out = min(sad.rv, up(up(v * decay(rate, T)) + up(v_eq * up(1.0 - gone))))
  # the unstable separatrix of the origin leaves through the same part of the wall
  assert v_out >= v_eq and z_out >= up(sad.q.h / BETA.l)
  return NS(sad=sad, s=s, lid=R, T=T, z_out=z_out, v_out=v_out, k1=min(sad.k1, up(sad.k1_eq + up(decay(sad.k1_rate, T) * sad.k1))))

def collar_to_wall(rib, depth, s, dt, w, n=8, L=None):
  """the boxes s, t - t0(s) in dt on the side w of s_gam -> wall, all reflected to u = 1/2"""
  side = int(w[0])
  B, L = cone_basis(s.mid(), rib), L or box_st(s, poly(rib["t"], s) + dt)
  R = section_to_wall(L, side, n, B)
  ok, D, D2 = R["ok"], R["Dzv"], R["D2zv"]
  if side < 0:
    R["v"] = -R["v"]
    D[:, 1], D2[:, 1] = -D[:, 1], -D2[:, 1]
  return ok, dict(s=s, dt=dt, wing=w, B0=B, x=L[0], X=hull_of(L), z=R["z"], v=R["v"], t1=R["t1"], gt=R["gt"], D=D, D2=D2)

def wall_table(rib, core, q):
  """The map wall -> section with two derivatives on boxes that cover the exit of the core and the images q of the collar"""
  zs, vs, z_out = [], [], core.z_out
  e = np.r_[np.linspace(0.0, z_out, 161)[:-1], np.linspace(z_out, up(max(z_out, top(q["z"].h)) + 0.05), 481)]
  for a, b in zip(e, e[1:]):
    V = I(-core.v_out, core.v_out) if a < z_out else I(np.inf, -np.inf)
    i = (q["z"].h >= a - 1e-9) & (q["z"].l <= b + 1e-9)
    if np.any(i):
      V = hull(V, I(bottom(q["v"].l[i]) - 0.001, top(q["v"].h[i]) + 0.001))
    if np.isfinite(V.l):
      c = np.linspace(V.l, V.h, 3 if V.h - V.l > 0.018 else 2)
      zs += [(a, b)] * (len(c) - 1)
      vs += zip(c, c[1:])
  def test(depth, z, v, w):
    R = wall_to_section2(z, v, 8)
    s1, t1 = xy_to_st(R["x1"], R["y1"])
    D, D2, inner = left_st(R["DR"]), left_st(R["D2R"]), z.l < z_out
    ok = R["ok"] & inside(s1, rib)
    i = np.flatnonzero(inner & ok)
    if len(i):
      zm, vm = z[i].mid(), v[i].mid()
      c = wall_to_section(pt(zm), pt(vm), 8)
      r, fits = residual(rib, D[i], s1[i], t1[i], *xy_to_st(c["x1"], c["y1"]), lambda a, b: a * (z[i] - zm) + b * (v[i] - vm))
      ok[i] &= c["ok"] & fits
    vs, vt = along(D, pm(core.k1))
    ok &= ~inner | nonzero(vs) & in_cone(vt / vs, poly(rib["dt"], s1), TAN_U)
    ok &= s1.h - s1.l <= 0.16
    return ok, pick(dict(z=z, v=v, x1=R["x1"], y1=R["y1"], s1=s1, t1=t1, gt=R["gt"], tau=R["tau"], D=D, D2=D2), ok)
  return subdivide("wall", I(*np.array(zs).T), I(*np.array(vs).T), np.zeros(len(zs)), test, 1.0, 450)

def core_exit(rib, core, W):
  """From the core over lid, cylinder and wall to the section: cones and expansion"""
  sad, s, R = core.sad, core.s, core.lid
  W = pick(W, W["z"].l < core.z_out)
  assert rectangle_covered(0.0, core.z_out, -core.v_out, core.v_out, W["z"], W["v"])
  Du, Dv, cu = R["D"][:, 0], R["D"][:, 1], cone_slopes(poly(rib["dt"], s), TAN_U)
  du, dv, w = Du[:, 0] + cu * Du[:, 1], Dv[:, 0] + cu * Dv[:, 1], pm(sad.Sv)
  u1, v1 = bottom(du.l), top(mag(dv))
  # the distance w = u - psi_s from the stable manifold increases along the curves of the cone
  assert u1 > 0.0 and np.all((du - w * dv).l > 0.0)
  fu = up(up(LAM1.h * sad.ru) + up(sad.Juv * sad.rv))  # |u'|, |v'| at the lid
  fv = up(up(abs(LAM2.l) * sad.rv) + up(sad.Juv * sad.ru))
  q = up(v1 / u1)
  assert up((up(fu * q) + fv) / sad.fall.l) <= sad.k1 and q <= min(sad.k2, sad.cv)
  # |ds1/ds| >= pref exp(omega T): from the lid and from the wall, there in the unstable directions (1, k1)
  low = along(W["D"], pm(core.k1))[0]
  assert np.all(nonzero(low))
  core.pref = down(down(bottom(mig(low)) * down(sad.fall.l * u1)) / sad.udot.h)
  # at the wall: unstable direction (1, k1), its curvature Ka, and the curvature after the map to the section
  Ka, k = min(sad.Ka, up(sad.Ka_eq + up(iv_exp(0.0, up(sad.da * core.T)).h * sad.Ka))), pm(core.k1)
  x, y = along(W["D"], k)
  a, b = [W["D2"][:, i, 0] + k * W["D2"][:, i, 1] * 2.0 + I(0.0, up(core.k1 * core.k1)) * W["D2"][:, i, 2] + pm(Ka) * W["D"][:, i, 1]
    for i in (0, 1)]
  assert np.all(x.l > 0.2)
  core.K = top(up(mag(x * b - y * a) / down(x.l * down(x.l * x.l))))
  core.C_wall = up(max(0.0, top((a / x).h)) + up(up(sad.Juz + up(core.k1 * sad.Juv)) / sad.udot.l))
  core.lid_data = NS(cu=cu, du=du, dv=dv, u1=u1, v1=v1, fu=fu, fv=fv)
  core.s1 = span(W["s1"])
  # at the distance r from the cut the return time is at most time + log(1/r)/mu
  core.time = up(up(top(R["t"].h) + top(W["tau"].h)) + up(iv_log(*pt(up(up(0.5 + sad.psi) / down(u1 - up(sad.Sv * v1))))).h / sad.mu.l))
  core.df = down(core.pref * iv_exp(*pt(down(sad.omega.l * core.T))).l)

def core_monotone(core, K):
  """In the core 1/|ds1/ds| increases away from the cut, along unstable curves with |t''| <= K: the term bnd of the cylinder
  dominates the changes in the cylinder and at the lid (Z) and at the wall"""
  sad, q, (D, D2) = core.sad, core.lid_data, [core.lid[k] for k in ("D", "D2")]
  u1, v1, fu, fv, fall, l1, l2 = q.u1, q.v1, q.fu, q.fv, sad.fall, LAM1.h, abs(LAM2.l)
  d2u, d2v = [D2[:, i, 0] + D2[:, i, 1] * q.cu * 2.0 + D2[:, i, 2] * (q.cu * q.cu) for i in (0, 1)]
  u2, v2 = [up(top(mag(x)) + up(top(mag(D[:, i, 1])) * K)) for i, x in enumerate((d2u, d2v))]
  det = D[:, 0, 0] * D[:, 1, 1] - D[:, 1, 0] * D[:, 0, 1]
  sq = down(u1 * u1)
  uu = up(up(top(mag(q.du * d2v - q.dv * d2u)) + up(top(mag(det)) * K)) / down(u1 * sq))
  # first and second derivatives of the surface v = V(u, z) at the lid
  Vu = up(v1 / u1)
  Vz = up(up(fv + up(fu * Vu)) / fall.l)
  a, b = up(sad.Jzu + up(sad.Jzv * Vu)), up(l1 + up(sad.Juv * Vu))
  uz = up(up(up(sad.Juv + up(l2 * Vu)) + up(b * Vu) + up(a * Vz) + up(fu * uu)) / fall.l)
  zz = up(up(up(sad.Juz + up(l2 * Vz)) + up(up(sad.Juz + up(sad.Juv * Vz)) * Vu) + up(up(BETA.h + up(sad.Jzv * Vz)) * Vz)
    + up(fu * uz)) / fall.l)
  assert uu <= sad.Kc and uz <= sad.Kb and zz <= sad.Ka
  Z = up(1e-12 + max(up(up(a / fall.l) + up(u2 / sq)),
    up(up(up(b * Vu) + up(sad.Juv + up(l2 * Vu))) / fall.l + up(up(up(fu * v2) + up(fv * u2)) / down(fall.l * sq))),
    up(up(up(a * Vu) / fall.l) + up(v2 / sq))))
  Z = up(sad.Z_eq + up(decay(sad.drift, core.T) * max(0.0, up(Z - sad.Z_eq))))
  wall = up(up(core.C_wall * up(fall.h / sad.udot.l)) * iv_exp(0.0, up(sad.wn * core.T)).h)
  assert down(sad.bnd - up(Z + wall)) > 0.0


def certificate(q, i, df, s1, J, D2, tau, gt, x1, y1):
  """what the later steps need of the boxes i"""
  return dict(pick({k: q[k] for k in ("s", "dt", "wing", "B0")}, i), s1=s1[i], gt=gt[i], df=df[i], J=J[i], D2=D2[i], tau=tau[i],
    det=area_change(q["X"][i], x1[i], y1[i], tau[i]))

def beyond_wall(rib, q, W):
  """Composition of the maps to the wall (table q) and from there to the section (W): the hull E of the entries of W at the image
  of each box, derivatives, time and its gradient; ok: the image is covered, cone: the unstable cone returns into itself"""
  n, D = len(q["s"]), q["D"]
  E = {k: nans((n,) + v.l.shape[1:]) for k, v in W.items()}
  ok, cone, cu = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), cone_slopes(poly(rib["dt"], q["s"]), TAN_U)
  dz, dv = along(to_st_basis(D, q["B0"]), cu)
  kv = dv / dz
  for k in range(n):
    z, v = q["z"][k], q["v"][k]
    i = np.flatnonzero((W["z"].h >= z.l) & (W["z"].l <= z.h) & (W["v"].h >= v.l) & (W["v"].l <= v.h))
    if not len(i) or not rectangle_covered(z.l, z.h, v.l, v.h, W["z"][i], W["v"][i]):
      continue
    ok[k] = True
    for name in E:
      E[name][k] = span(W[name][i])
    a, b = along(W["D"][i], kv[k])
    cone[k] = np.all(nonzero(a) & in_cone(b / a, poly(rib["dt"], W["s1"][i]), TAN_U))
  gt = q["gt"]
  for a in (0, 1):
    gt = gt + E["gt"][:, a, None] * D[:, a, :]
  a, b, H = D[:, :, _PA], D[:, :, _PB], E["D2"]
  D2 = H[:, :, 0, None] * (a[:, 0] * b[:, 0])[:, None] + H[:, :, 1, None] * (a[:, 0] * b[:, 1] + a[:, 1] * b[:, 0])[:, None]
  D2 = D2 + H[:, :, 2, None] * (a[:, 1] * b[:, 1])[:, None] + mat2(E["D"], q["D2"])
  return NS(ok=ok, cone=cone, E=E, J=to_st_basis(mat2(E["D"], D), q["B0"]), D2=D2, tau=q["t1"] + E["tau"], gt=gt)

def collar(rib, core):
  """First returns of the collar, composed of the maps to the wall and from the wall (table W)"""
  s_gam, pad = rib["s_gam"], rib["t_pad"]
  def first(depth, s, dt, w):
    ok, q = collar_to_wall(rib, depth, s, dt, w)
    ok &= (q["z"].h - q["z"].l <= 0.11) & (q["v"].h - q["v"].l <= 0.03)
    return ok, pick(q, ok)
  zones = []
  for r0, r1, n, m in ((CORE, 0.005, 74, 4), (0.005, 0.05, 65, 2), (0.05, COLLAR, 70, 1)):
    r = np.geomspace(r0, r1, n + 1)
    r[0], r[-1] = r0, r1
    zones.append((r, np.linspace(-pad, pad, m + 1)))
  q = []
  for side in (-1, 1):
    S = [tiles((s_gam - r)[::-1] if side < 0 else s_gam + r, t) for r, t in zones]
    s, dt = cat([x[0] for x in S]), cat([x[1] for x in S])
    q.append(subdivide("collar to wall", s, dt, np.full(len(s), side, dtype=np.int8), first, 0.35, 250))
  q = join(q)
  W = wall_table(rib, core, q)
  core_exit(rib, core, W)
  def compose(depth, q):
    w, R = q["wing"], beyond_wall(rib, q, W)
    c = return_state(points(q["x"][:, 0], q["x"][:, 1]), 10, 4.0)
    sc, tc = xy_to_st(where(w < 0, -c["x1"], c["x1"]), where(w < 0, -c["y1"], c["y1"]))
    x1, y1, s1 = [R.E[k] for k in ("x1", "y1", "s1")]
    chk = check_image(rib, q["s"], q["dt"], s1, R.E["t1"], R.J, sc, tc, q["x"])
    ok = R.ok & c["ok"] & (c["wing"] == w) & ((x1 * y1 - BETA * Z_SEC).h < 0.0) & chk.ok & (R.cone | chk.cone)
    ok &= chk.spread <= (1.28 if depth < 3 else 1.42)
    return ok, certificate(q, ok, chk.df, s1, R.J, R.D2, R.tau, R.gt, x1, y1)
  def again(depth, s, dt, w):
    good, q = collar_to_wall(rib, depth, s, dt, w)
    i = np.flatnonzero(good)
    good[i], data = compose(depth, pick(q, i))
    return good, data
  ok, data = compose(0, q)
  found = [data]
  for side in (-1, 1):
    i = ~ok & (q["wing"] == side)
    if np.any(i):
      found.append(subdivide("collar", *halve_boxes(q["s"][i], q["dt"][i], q["wing"][i], 0.35), again, 0.35, 10 ** 6, 1))
  return join(found), W

# ---- The rest of the strip: direct returns.
def bulk(rib):
  s_gam, pad = rib["s_gam"], rib["t_pad"]
  def test(depth, s, dt, w):
    sm = s.mid()
    far, L = np.abs(sm - s_gam), box_st(s, poly(rib["t"], s) + dt)
    i = far >= 1.5
    if np.any(i):
      put(L, i, box_ribbon(s[i], rib, dt[i]))
    B = cone_basis(sm, rib)
    R = return_second(L, 8, 3.5, B)
    flip = lambda X: where((w < 0).reshape((-1,) + (1,) * (X.l.ndim - 1)), -X, X)
    s1, t1 = xy_to_st(flip(R["x1"]), flip(R["y1"]))
    J, D2 = to_st_basis(left_st(flip(R["DR"])), B), left_st(flip(R["D2R"]))
    chk = check_image(rib, s, dt, s1, t1, J, *xy_to_st(flip(R["x1_c"]), flip(R["y1_c"])), L[0])
    ok = R["ok"] & (R["wing"] == w) & np.isfinite(R["x1_c"].l) & chk.cone & (chk.spread <= 1.28)
    assert np.all((R["x1"][ok] * R["y1"][ok] - BETA * Z_SEC).h < 0.0)
    q = dict(s=s, dt=dt, wing=w, B0=B, X=hull_of(L))
    return ok, certificate(q, ok, chk.df, s1, J, D2, R["tau"], R["gtau"], R["x1"], R["y1"])
  S = []
  left, right = [s_gam - x for x in (7.0, 4.0, 2.0, 1.0, 0.55, COLLAR)], [s_gam + x for x in (COLLAR, 0.55, 1.0, 2.0, 4.0)]
  for side, e, n in ((-1, [rib["s_min"]] + left, (363, 363, 375, 313, 238, 188)),
                     (1, right + [rib["s_max"]], (188, 238, 313, 375, 575))):
    for a, b, k in zip(e, e[1:], n):
      s, dt = tiles(np.linspace(a, b, k + 1), np.linspace(-pad, pad, 3 if k == 188 else 2))
      S.append((s, dt, np.full(len(s), side, dtype=np.int8)))
  return subdivide("bulk", cat([x[0] for x in S]), cat([x[1] for x in S]), np.concatenate([x[2] for x in S]), test, 0.7, 650)

# ---- Families of orbits that start on a curve: Taylor coefficients of orders 0..p in the parameter of the curve.
def smul(a, b):
  """product of truncated power series, the order is the first axis"""
  r = a[0] * b
  for i in range(1, len(a.l)):
    r[i:] = r[i:] + a[i] * b[:-i]
  return r

def moved(X, D, T):
  """coefficients (order, box, 3) of the family after the times T(xi), T[0] = 0, for a family with the coefficients X, D"""
  p = D.l.shape[2]
  C = columns(p, [X[:, :, None], D], [([r], slice(1, r), slice(r - 1, 0, -1)) for r in range(2, p + 1)]).transpose(0, 3, 1, 2)
  def at(T):
    R = C[p]
    for k in range(p - 1, -1, -1):
      R = C[k] + smul(T[:, :, None], R)
    return R
  return at(T) if isinstance(T, I) else at

def cross_orders(s, h, n, c, up_, E, back, below=None, fix=None, delay=None):
  """Crossing of E[2] = c for the family s: L.X = coefficients (order, box, 3) of the crossing point, L.T those of the time since
  the start of the step. E: three linear functions, back: the point from their values. fix may improve L.s. Before the
  projection the family is moved by the times `delay` (order, box), which makes L.T small; this is then undone"""
  L = locate(s, h, n, E[2], c, up_, step_orders, True, below)
  if not np.any(L.ok):
    return L
  (x, Q, r, M, S), g = L.s, E[2]
  p, dz, F = M.shape[2], g(pt(x)) - c, L.F
  q = [e(F) / g(F) for e in E[:2]]
  X = back(*[e(pt(x)) - dz * a + dot(e(Q) - a[:, None] * g(Q), r) for e, a in zip(E, q)])
  if fix is not None:
    fix(L)
    M, S = L.s[3:]
  D = mhull(M, Q, S)
  if delay is not None:
    D = moved(hull_of(L.s), D, pt(np.r_[0.0 * delay[:1], delay[1:]]))[1:].transpose(1, 2, 0)
  half, J = up(np.maximum(L.at - L.dt.l, L.dt.h - L.at)), jacobian(L.Y)
  rate = np.max(rowsum(mag(J)), axis=1)
  a = up(half * rate)
  L.ok = L.ok & (a < 0.5) & past(g(field(X)), 0.0, up_)
  rest = down(1.0 - np.where(L.ok, a, 0.0))
  big = lambda V: np.max(mag(V), axis=1)
  D0, D = D, D.copy()
  for m in range(p):  # the coefficients during L.dt, by Gronwall from those at L.at, and then twice from the equations
    f = big(product_forcing(D[:, :, :m + 1])[:, :, m - 1]) if m else 0.0
    D[:, :, m] = grow(D[:, :, m], up(up(half * up(up(rate * big(D[:, :, m])) + f)) / rest)[:, None])
  for _ in range(2):
    D = D0 + pm(half[:, None, None]) * (matmul(J, D) + cat([izeros((len(x), 3, 1)), product_forcing(D)], axis=2))
  at, T, f = moved(X, D, None), izeros((p + 1, len(x))), g(field(X))
  for m in range(1, p + 1):
    T[m] = -g(at(T)[m]) / f
  R = at(T)
  R[0] = X
  if delay is not None:
    T = T + pt(delay)
  T[0] = L.dt
  L.ok = L.ok & np.all(fin(T), axis=0) & np.all(fin(R), axis=(0, 2))
  L.X, L.T = R, T
  return L

def curve_set(C, A, h, point=None):
  """Lohner set around the points (s, t)(xi), |xi| <= h, of a curve and its coefficients of the orders 1..p at all of them.
  C, A: the pairs s, t of coefficients (order, box) at xi = 0 and at all |xi| <= h; point: (x, y, low) as in lohner_box"""
  p, B = len(A[0].l) - 1, len(h)
  def project(a, b, r):
    q = pt(np.ones(B))
    for k in range(1, p + 1):
      q, (u, v) = q * pm(h), st_to_xy(*[x[k] for x in (A if k == p else C)])
      r = r + (a * u + b * v) * (I(np.maximum(0.0, q.l), q.h) if k % 2 == 0 else q)
    return r
  x, y, low = point or (*st_to_xy(C[0][0], C[1][0]), None)
  L = lohner_box(ribbon_frame((C[1].mid()[1] / C[0].mid()[1]), B), x, y, Z_SEC, project, low=low)
  x, y = [z.transpose(1, 0) for z in st_to_xy(A[0][1:], A[1][1:])]
  return L + lohner_matrix(L[1], stack([x, y, izeros((B, p))], axis=1))

def around(C, A, h):
  """Coefficients of the orders 0..p (first axis) at all |xi| <= h from those of the orders < p at xi = 0 (C) and that of order
  p at all |xi| <= h (A), by Taylor's formula"""
  p, R, power = len(C.l) - 1, C.copy(), [pt(np.ones_like(h))]
  for k in range(1, p + 1):
    power.append(power[-1] * pm(h))
  power = [I(np.maximum(0.0, x.l), x.h) if k % 2 == 0 else x for k, x in enumerate(power)]
  R[p] = A[p]
  for k in range(p):
    for m in range(k + 1, p + 1):
      R[k] = R[k] + math.comb(m, k) * ((A if m == p else C)[m] * power[m - k])
  return R

def curve_returns(C, A, h, n, m, side, point=None):
  """Returns of the points of a curve given as in curve_set. For the image (s, t), reflected to the strip, and the return
  time: enclosures (order, box) of their Taylor coefficients at xi = 0 in S[0], T[0], tau[0] and
  at all |xi| <= h in S[1], T[1], tau[1]. The orbits of the points xi = 0 are followed together with the boxes, with order m
  instead of n, starting from `point` (see curve_set). side = -1, 1: first to the wall u = side/2 and then
  from there to the section; 0: directly"""
  B, p = len(h), len(A[0].l) - 1
  ok, wing, plane = np.zeros(B, dtype=bool), np.zeros(B, dtype=int), (lambda A: A[:, 0], lambda A: A[:, 1], height)
  S, T, tau = [[nans((p + 1, B)) for _ in (0, 1)] for _ in range(3)]
  def leg(j, A, Z, c, up_, E, back, below, *a, **k):
    """one leg of the orbits j: boxes A, centers Z"""
    H = h[j][:, None]
    def tighten(new, tw, Qi, i):
      N, C = mhull(new[3], new[1], new[4]), mhull(tw[3], tw[1], tw[4])
      first = lambda X: cat([izeros((1,) + X.l.shape[:2]), X.transpose(2, 0, 1)])
      M = meet(N, around(first(C), first(N), H[i])[1:].transpose(1, 2, 0))
      good = np.all(M.l <= M.h, axis=1) & (np.max(M.h - M.l, axis=1) < 0.9 * np.max(N.h - N.l, axis=1))
      good = good[:, None, :]
      S1 = matmul(Qi, M - M.mid())
      new[3][...], new[4][...] = np.where(good, M.mid(), new[3]), where(good, S1, new[4])
    def hit(R, s, h, i):
      z = sel(Z, i)
      C = cross_orders(z, h, m, c, up_, E, back, below)
      if not np.any(C.ok):
        return NS(ok=C.ok)
      def fix(L):
        st = step_orders(z, np.where(L.ok, L.at, 0.0), m)
        L.ok = L.ok & st.ok
        tighten(L.s, st.s, frame_inverse(L.s[1])[0], i)
      L = cross_orders(s, h, n, c, up_, E, back, below, fix, np.where(C.ok, C.T.mid(), 0.0))
      L.ok = L.ok & C.ok
      if np.any(L.ok):
        L.out = []
        for x in (C, L):
          x.T[0] = x.T[0] + R.t[i]
          L.out += [x.X.transpose(1, 0, 2), x.T.transpose(1, 0)]
      return L
    R = carry(A, n, hit, [(p + 1, 3), (p + 1,)] * 2, *a, move=step_orders, twin=Z, tighten=tighten,
      twin_move=lambda s, h: step_orders(s, h, m), g=E[2], c=c, up_=up_, **k)
    X, T, Y, U = [x.transpose(1, 0, 2) if x.l.ndim == 3 else x.transpose(1, 0) for x in R.out]
    R.X, R.T = [X, meet(Y, around(X, Y, H))], [T, meet(U, around(T, U, h[j]))]
    return R
  def last_leg(j, A, Z, *a, **k):
    return leg(j, A, Z, Z_SEC, False, plane, lambda x, y: stack([x, y, ifull(len(x), Z_SEC)], axis=1), None, *a, **k)
  def store(j, R, w, before=(0.0, 0.0)):
    ok[j], wing[j] = R.ok & (w != 0), w
    for i in (0, 1):
      a, b = xy_to_st(*[R.X[i][:, :, k] * (1.0 * w) for k in (0, 1)])
      S[i][:, j], T[i][:, j], tau[i][:, j] = a, b, before[i] + R.T[i]
  start = [curve_set(C, A, h, point), curve_set(C, C, 0.0 * h, point)]
  for w in (-1, 1):
    j, c = np.flatnonzero(side == w), 0.5 * w
    if not len(j):
      continue
    turn = lambda q, X: np.where((q == 0) & (X.h[:, 2] < 15.0) & past(u_of(X), c, w < 0), 1, q)
    back = lambda z, v: stack([*uv_to_xy(ifull(len(z), c), v), z], axis=1)
    R = leg(j, *[sel(x, j) for x in start], c, w > 0, (height, v_of, u_of), back, 27.0, 1, turn, 3.5,
      leaving=True, careful=False, steps=500, calm=12.0)
    k = np.flatnonzero(R.ok)
    if len(k):
      j, A = j[k], []
      for X in R.X[::-1]:
        X = X[:, k]
        a = box_uvz(pt(np.full(len(j), c)), v_of(X[0]), X[0][:, 2])
        A.append(a + lohner_matrix(a[1], X[1:].transpose(1, 2, 0)))
      store(j, last_leg(j, *A, 1, rising, 2.0, careful=False, steps=500, calm=12.0), np.full(len(j), w), [x[:, k] for x in R.T])
  j = np.flatnonzero(side == 0)
  if len(j):
    A = [sel(x, j) for x in start]
    R = last_leg(j, *A, 2, full_turn, 4.0, starts_down(A[0]), steps=700)
    store(j, R, R.wing)
  return NS(ok=ok, wing=wing, S=S, T=T, tau=tau)
# ---- Four curves t = T_b(s), b = 2 i + j: near them arrive the points that come from the left (i = 0) or from the right (i = 1) of
# the cut and whose previous visit was left (j = 0) or right (j = 1) of it. They are Chebyshev sums in (s + 0.12)/9.54, with
# exactly these decimal numbers from a numerical fit; nothing is assumed of them, nor of CUT.
ARRIVAL = np.array([[
    2.311186290056419, 3.067745271970374, -0.797766334811862, 0.250117221063544, -0.090612606941397, 0.036713323284208,
    -0.016102660622728, 0.00746184011742, -0.003594842793185, 0.001791072332094, -0.000912622204981, 0.000475983225917,
    -0.00025174503416, 0.000135502990743, -0.000073592075466, 0.00004053062213, -0.000022452793855, 0.000012582859641,
    -0.000007078506366, 0.000004021221244, -0.000002290054196, 0.000001315198408, -0.000000756524953, 0.00000043835833,
    -0.000000254254587, 0.000000148415022, -0.000000086687615, 0.000000050916762, -0.000000029917972, 0.000000017665675,
    -0.000000010433613, 0.000000006188809, -0.000000003671571, 0.000000002186446, -0.000000001302214, 0.000000000778162,
    -0.00000000046506, 0.000000000278753, -0.000000000167103, 0.00000000010043, -0.000000000060368, 0.000000000036368,
    -0.000000000021913, 0.000000000013229, -0.000000000007988, 0.00000000000483, -0.000000000002922, 0.000000000001769,
    -0.000000000001072, 0.000000000000648, -0.000000000000394, 0.000000000000237, -0.000000000000144, 0.000000000000085,
    -0.000000000000052, 0.00000000000003, -0.000000000000019, 0.00000000000001, -0.000000000000007, 0.000000000000002,
    -0.000000000000002], [
    2.31118628988394, 3.067745271941256, -0.797766334504508, 0.250117221135008, -0.090612607157876, 0.036713323204789,
    -0.016102660503796, 0.007461840177381, -0.003594842842738, 0.001791072298891, -0.000912622190184, 0.000475983239644,
    -0.00025174503688, 0.000135502986536, -0.000073592075355, 0.000040530623079, -0.000022452793756, 0.000012582859488,
    -0.000007078506393, 0.000004021221266, -0.000002290054187, 0.000001315198407, -0.00000075652495, 0.000000438358332,
    -0.000000254254585, 0.000000148415023, -0.000000086687613, 0.000000050916763, -0.000000029917972, 0.000000017665676,
    -0.000000010433611, 0.000000006188809, -0.00000000367157, 0.000000002186446, -0.000000001302213, 0.000000000778162,
    -0.000000000465061, 0.000000000278753, -0.000000000167103, 0.000000000100431, -0.000000000060368, 0.000000000036368,
    -0.000000000021914, 0.000000000013229, -0.000000000007988, 0.00000000000483, -0.000000000002921, 0.000000000001769,
    -0.000000000001071, 0.000000000000648, -0.000000000000393, 0.000000000000238, -0.000000000000143, 0.000000000000086,
    -0.000000000000052, 0.00000000000003, -0.000000000000018, 0.00000000000001, -0.000000000000006, 0.000000000000002,
    -0.000000000000002], [
    2.311665679257523, 3.068476768921933, -0.797492242645458, 0.250082677071891, -0.090700206164521, 0.036679450464804,
    -0.016104403613583, 0.007461453793204, -0.003597502347944, 0.001789487593899, -0.000913168125003, 0.0004756650008,
    -0.000251965880695, 0.00013538749989, -0.00007365130114, 0.0000404960689, -0.000022472500017, 0.000012572183245,
    -0.000007084413409, 0.00000401788653, -0.000002291908547, 0.000001314172945, -0.000000757097422, 0.000000438038644,
    -0.000000254432383, 0.000000148316, -0.00000008674292, 0.000000050885923, -0.000000029935202, 0.000000017656056,
    -0.000000010439014, 0.000000006185792, -0.000000003673285, 0.000000002185487, -0.000000001302775, 0.000000000777849,
    -0.000000000465258, 0.000000000278646, -0.000000000167184, 0.00000000010039, -0.00000000006041, 0.00000000003635,
    -0.00000000002194, 0.00000000001322, -0.000000000008006, 0.000000000004826, -0.000000000002936, 0.000000000001768,
    -0.000000000001083, 0.000000000000648, -0.000000000000401, 0.000000000000238, -0.00000000000015, 0.000000000000088,
    -0.000000000000057, 0.000000000000033, -0.000000000000022, 0.000000000000013, -0.000000000000008, 0.000000000000005,
    -0.000000000000004], [
    2.311665755843321, 3.068476894220692, -0.797492178899669, 0.25008268784535, -0.090700217632336, 0.036679439800394,
    -0.016104407637874, 0.007461453354891, -0.003597502229726, 0.001789487476688, -0.00091316830192, 0.000475664901184,
    -0.000251965920521, 0.000135387480739, -0.000073651313394, 0.000040496061501, -0.000022472503998, 0.000012572181108,
    -0.000007084414625, 0.000004017885831, -0.00000229190895, 0.000001314172712, -0.000000757097565, 0.000000438038556,
    -0.000000254432445, 0.000000148315959, -0.000000086742954, 0.000000050885898, -0.000000029935227, 0.000000017656037,
    -0.000000010439035, 0.000000006185774, -0.000000003673303, 0.000000002185474, -0.00000000130279, 0.000000000777839,
    -0.00000000046527, 0.000000000278636, -0.000000000167194, 0.000000000100382, -0.000000000060418, 0.000000000036344,
    -0.000000000021947, 0.000000000013215, -0.000000000008012, 0.000000000004821, -0.000000000002941, 0.000000000001764,
    -0.000000000001087, 0.000000000000646, -0.000000000000404, 0.000000000000237, -0.000000000000152, 0.000000000000087,
    -0.000000000000059, 0.000000000000032, -0.000000000000023, 0.000000000000012, -0.000000000000009, 0.000000000000005,
    -0.000000000000004]])
CUT = (0.05698501188645576, 0.0569850118751889, 0.05698662001827554, 0.05698662009881261)
INNER = 4e-13  # the cells leave out |s - CUT| < INNER

def target(b, side):
  """the curve near which the points of the curve b on the given side of the cut (-1, 1) return"""
  return 2 * (side > 0) + b // 2

def arrival_curves():
  """The sums as polynomials in x around 62 points m, s = m + 5/32 x: enclosures of their coefficients (curve, point, order), from
  exact integers: z = (s + 0.12)/9.54 is (a + 125 x)/D there, and u, w run through D^n times the Chebyshev polynomials of z"""
  D, N, rows = 7632, ARRIVAL.shape[1], []
  digits = [[round(c * 1e15) for c in row] for row in ARRIVAL.tolist()]
  for j in range(62):
    a, u, w, total = 250 * j - 7579, [1], [0], [[0] * N for _ in ARRIVAL]
    for n in range(N):
      for t, row in zip(total, digits):
        for k, x in enumerate(u):
          t[k] += row[n] * D ** (N - n) * x
      y = [a * x for x in u] + [0]
      for k, x in enumerate(u):
        y[k + 1] += 125 * x
      u, w = [(2 if n else 1) * x - D * D * z for x, z in zip(y, w + [0, 0])], u
    rows.append([stack([ratio(x, 10 ** 15 * D ** N) for x in t]) for t in total])
  return NS(m=(10 * np.arange(62) - 307) / 32, w=5 / 32, C=stack([stack([r[b] for r in rows]) for b in range(4)]))

def near_point(P, s):
  """the point m next to s"""
  return np.clip(np.rint((s - P.m[0]) / (2.0 * P.w)), 0, len(P.m) - 1).astype(int)

def cells_between(P, b, side, x, y):
  """Cells s = c + d exp(xi), |xi| <= h, c = CUT[b], from s = x to s = y, where x is the end near the cut"""
  c = np.array(CUT)[b]
  u, v = np.abs(x - c), np.abs(y - c)
  Q = dict(b=b, side=side, c=c, d=side * np.sqrt(u * v), h=0.5 * np.log(v / u) + 1e-8 + 2e-16 / u, near=x, far=y, lo=np.minimum(x, y),
    hi=np.maximum(x, y), piece=near_point(P, 0.5 * (x + y)))
  U, V = [c + Q["d"] * iv_exp(z, z) for z in (-Q["h"], Q["h"])]
  assert np.all(np.where(side > 0, (U.h <= x) & (V.l >= y), (U.l >= x) & (V.h <= y)))
  return Q

# (x, w, p, n, m): for the cells up to the distance x log(far/near) <= w, the order p of the series in xi, and the orders n, m in
# the time of the boxes and of their centers
ZONES = ((1e-7, 0.08, 8, 16, 23), (1e-4, 0.08, 10, 14, 20), (0.03, 0.07, 12, 14, 20), (0.3, 0.025, 10, 14, 20),
  (6.0, 0.035, 10, 14, 20), (7.8, 0.02, 10, 14, 20), (99.0, 0.007, 10, 14, 20))
TOP = 12
ENDS = (-9.6509, 9.3046)  # near these points, the first images of the cut, the cells are small

def pair_poly(b, s):
  """T_b at the points s = (hi, lo) in double-double arithmetic by Clenshaw's recurrence, and a bound of the error"""
  z = pair_over(pair_sum(pair_times(s, 100.0), (12.0, 0.0)), 954.0)
  assert np.all(np.abs(z[0]) < 1.002)
  u = w = (0.0 * z[0], 0.0 * z[0])
  a = np.array([[round(x * 1e15) for x in ARRIVAL[i].tolist()] for i in range(4)], dtype=float)
  big = 0.0
  for k in range(a.shape[1] - 1, -1, -1):
    c = pair_over((a[b, k], 0.0 * z[0]), 1e15)
    y = pair_mul(z, u)
    if k:
      y = pair_times(y, 2.0)
    u, w = pair_sum(pair_sum(y, (-w[0], -w[1])), c), u
    big = np.maximum(big, np.abs(u[0]))
  assert np.all(big < 20.0)
  return u, 1e-21  # 61 steps with errors below 20 _V 20 each, and an error of step k grows at most by U_k(1.002) < 400

def curve_point(b, c, d):
  """the point (s, T_b(s)), s = c + d: doubles x, y and enclosures of the rests"""
  s = two_sum(c, d)
  t, e = pair_poly(b, s)
  x = pair_over(pair_sum(pair_times(s, 44.0), pair_times(t, 117.0)), 125.0)
  y = pair_over(pair_sum(pair_times(s, 117.0), pair_times(t, -44.0)), 125.0)
  return x[0], y[0], (out(x[1] - 2 * e, x[1] + 2 * e), out(y[1] - 2 * e, y[1] + 2 * e))

def make_cells(rib, P, lo, hi):
  """Cells that cover [lo, hi] on the curves b except |s - CUT[b]| < INNER. The ends of the core are ends of cells"""
  R, r = [], 0.0095 * 1.7 ** np.arange(8)
  for b, c in enumerate(CUT):
    for side, end, e in ((-1, lo, ENDS[0] + np.r_[0.0, r]), (1, hi, np.r_[ENDS[1] - r, ENDS[1] + r[0], hi - 0.02])):
      a = np.r_[c + side * INNER, rib["s_gam"] + side * CORE, c + side * np.array([z[0] for z in ZONES[:-1]]), e, end]
      a = a[(side * (a - c) > 0.99 * INNER) & (side * (end - a) >= 0.0)]
      a = a[np.argsort(np.abs(a - c))]
      for x, y in zip(a, a[1:]):
        u, v = abs(x - c), abs(y - c)
        n = max(1, math.ceil(math.log(v / u) / next(z[1] for z in ZONES if u < 0.99 * z[0])))
        e = np.r_[x, c + side * np.geomspace(u, v, n + 1)[1:-1], y]
        R += [(b, side, *z) for z in zip(e, e[1:])]
  return cells_between(P, *[np.array(z) for z in zip(*R)])

def poly_series(C, X):
  """power series of the polynomials with the coefficients C (box ..., power) at the series X"""
  R = X * 0.0
  for k in range(C.l.shape[-1] - 1, -1, -1):
    R = smul(X, R)
    R[0] = R[0] + C[..., k]
  return R

def curve_series(P, b, piece, S):
  """t = T_b(s) for a series S of s, from the coefficients at the given points m"""
  X = S / P.w
  X[0] = (S[0] - P.m[piece]) / P.w
  return poly_series(P.C[b, piece], X)

def in_core(rib, Q):
  a, z = [rib["s_gam"] + w * CORE for w in (-1, 1)]
  assert np.all((Q["lo"] >= z) | (Q["hi"] <= a) | (Q["lo"] >= a) & (Q["hi"] <= z))
  return (Q["lo"] >= a) & (Q["hi"] <= z)

def cell_series(Q, P, p):
  """coefficients of the orders 0..p in xi of s and t on the curves, at xi = 0 and at all points of the cells"""
  R = []
  for E in (pt(np.ones(len(Q["d"]))), iv_exp(-Q["h"], Q["h"])):
    S = stack([Q["d"] * (E * _INV_FACT[k]) for k in range(p + 1)])
    S[0] = S[0] + Q["c"]
    R.append((S, curve_series(P, Q["b"], Q["piece"], S)))
  return R

def sup_series(C, A, h, k=0):
  """bound for |xi| <= h of the function (k = 0) or its derivative (k = 1) with the coefficients C at 0 and A at all points"""
  p, s = len(C.l) - 1, 0.0
  for j in range(k, p + 1):
    s = up(s + up(up(math.perm(j, k) * mag((A if j == p else C)[j])) * up(h ** (j - k) * (1 + 1e-14))))
  return s

def cell_returns(Q, P):
  """The cells, some of them halved, with the data of their returns (S, T) and of the return time: S, tau: coefficients c_k in xi, the
  value at each xi is a sum of c_k xi^k with numbers c_k in them, and the derivative one of k c_k xi^(k - 1); J, S1, S2: ranges of S
  and its two derivatives in xi; dist, turn: bounds of |T - T_i(S)| and of the difference of the slopes, i the target"""
  done, low = [], 0.0
  for x, _, p, n, m in ZONES:
    q = pick(Q, (np.abs(Q["d"]) >= low) & (np.abs(Q["d"]) < x))
    low = x
    for _ in range(6):
      C, A = cell_series(q, P, p)
      R = curve_returns(C, A, q["h"], n, m, np.where(np.abs(q["d"]) < 0.03, q["side"], 0), curve_point(*[q[k] for k in "bcd"]))
      ok = R.ok & (R.wing == q["side"])
      f = lambda X: pick(X, ok)
      g, S, T, tau = f(q), *[[x[:, ok] for x in X] for X in (R.S, R.T, R.tau)]
      i, j = target(g["b"], g["side"]), near_point(P, S[1][0].mid())
      Z = [t - curve_series(P, i, j, s) for s, t in zip(S, T)]
      full = lambda X: cat([X[0][:p], X[1][p:], izeros((TOP - p, len(i)))])
      done.append(dict(g, S=full(S).transpose(1, 0), tau=full(tau).transpose(1, 0), J=S[1][0], S1=S[1][1], S2=2.0 * S[1][2],
        dist=sup_series(*Z, g["h"]), turn=up(sup_series(*Z, g["h"], 1) / mig(S[1][1]))))
      if np.all(ok):
        break
      b, side, x0, y0 = [q[k][~ok] for k in ("b", "side", "near", "far")]
      z = 0.5 * (x0 + y0)
      q = cells_between(P, *[np.r_[u, v] for u, v in ((b, b), (side, side), (x0, z), (z, y0))])
    assert np.all(ok)
  Q = join(done)
  Q = pick(Q, np.lexsort((Q["lo"], Q["b"])))
  Q["S"], Q["tau"] = Q["S"].transpose(1, 0), Q["tau"].transpose(1, 0)
  return Q
# ---- How far the images of the curves are from the curves, and tubes around them that contain all later returns.
def transfers(rib, q, near, low=None):
  """On the boxes q: bounds of the change of the image, of log|ds1/ds| and of the time when t or the slope m changes at fixed s.
  With T_i' - t0' and T_i'' - t0'' at most `near`, per change of t: E = |t1_t - T_i' s1_t| (distance from the image curve), A =
  |s1_t|, K = slope of the image minus T_i', C = log|ds1/ds|, G = time; per change of m: D = slope of the image, M = log|ds1/ds|;
  F = |det|/|ds1/ds|. low(h, u): lower bound of |ds1/ds| if its changes per change of t and m are at most h, u"""
  m, B, J = cone_slopes(poly(rib["dt"], q["s"]), TAN_U), q["B0"], q["J"]
  (a, b), (c, d) = in_basis(B, SP_X + m * ES_X, SP_Y + m * ES_Y), in_basis(B, ES_X, ES_Y)
  h0, h1 = [a * c * q["D2"][:, i, 0] + (a * d + b * c) * q["D2"][:, i, 1] + b * d * q["D2"][:, i, 2] for i in (0, 1)]
  x, y = along(J, m)
  u, v = J[:, 0, 1], J[:, 1, 1]
  slope, bend = grow(poly(rib["dt"], q["s1"]), near[0]), grow(poly(rib["ddt"], q["s1"]), near[1])
  if low is None:
    low, E = mig(x), mag(v - slope * u)
    assert np.all(nonzero(x))
    K = mag((h1 - y / x * h0) / x - bend * u)
  else:  # the slope of the image is in the cone
    low, E = low(mag(h0), mag(u)), np.full(len(m), np.inf)
    K = up(up(mag(h1 - cone_slopes(poly(rib["dt"], q["s1"]), TAN_U) * h0) / low) + mag(bend * u))
  assert np.all(low > 0.0)
  return dict(E=E, A=mag(u), K=K, D=up(q["det"] / down(low * low)), C=up(mag(h0) / low), G=mag(q["gt"][:, 0] * c + q["gt"][:, 1] * d),
    M=up(mag(u) / low), F=up(q["det"] / low))

def near_strip(rib, P):
  """bounds of |T_b' - t0'| and |T_b'' - t0''| in the strip"""
  e = np.linspace(-1.0, 1.0, 41)
  x, r = I(e[:-1], e[1:]), []
  s = P.m[:, None] + P.w * x
  assert s.l[0, 0] <= rib["s_min"] and s.h[-1, -1] >= rib["s_max"]
  inside_ = s.l < rib["s_max"]
  for k in (1, 2):
    c = stack([P.C[..., j] * float(math.perm(j, k)) for j in range(k, P.C.l.shape[2])]) / P.w ** k
    y = c[-1][..., None]
    for j in range(len(c) - 2, -1, -1):
      y = y * x + c[j][..., None]
    r.append(top(np.where(inside_, mag(y - poly(rib["d" * k + "t"], s)), 0.0)))
  assert r[0] < 0.07  # the directions of the curves are in the cone
  return r

def box_height(Q):
  """half height of the boxes around the curves in the core"""
  return np.minimum(1e-8, 0.8 * np.abs(Q["d"]))

def inner_boxes(rib, P, Q, W, near):
  """For every cell in the core: what `transfers` needs of boxes |t - T_b(s)| <= box_height that cover it"""
  found, tube = [], box_height(Q)
  for side in (-1, 1):
    c = np.flatnonzero(in_core(rib, Q) & (Q["side"] == side))
    lo, hi = Q["lo"][c], Q["hi"][c]
    for _ in range(4):
      s, b, d = I(lo, hi), Q["b"][c], 0.5 * ((lo - Q["c"][c]) + (hi - Q["c"][c]))
      # the box is given by its shift from the point (c + d, T_b(c + d)) of the curve
      ds = I(down(down(s.l - Q["c"][c]) - d), up(up(s.h - Q["c"][c]) - d))
      m = pt(two_sum(Q["c"][c], d)[0])
      dt = grow(ds * poly(rib["dt"], hull(s, m)), up(tube[c] + up(near[0] * mag(ds))))
      x, y, low = curve_point(b, Q["c"][c], d)
      L = lohner_box(frames(*SP_MID, *ES_MID, len(d)), x, y, Z_SEC, lambda a, b, r: r + ((a * SP_X + b * SP_Y) * ds +
        (a * ES_X + b * ES_Y) * dt), low=low)
      ok, q = collar_to_wall(rib, 0, s, pm(np.full(len(d), rib["t_pad"])), Q["side"][c], 20, L)
      R = beyond_wall(rib, q, W)
      ok = ok & R.ok
      q = dict(cell=c, s=s, B0=q["B0"], s1=R.E["s1"], J=R.J, D2=R.D2, gt=R.gt, det=area_change(q["X"], R.E["x1"], R.E["y1"], R.tau))
      found.append(pick(q, ok))
      if np.all(ok):
        break
      c, lo, hi, z = c[~ok], lo[~ok], hi[~ok], 0.5 * (lo + hi)[~ok]
      c, lo, hi = np.r_[c, c], np.r_[lo, z], np.r_[z, hi]
    assert np.all(ok)
  return join(found)

VISITS = 6

def reach(Q, goal, J):
  """the cells y on the curves `goal` that meet the images J of the cells x: x, y and the first position of each x. Points in the
  gaps count for the cells beside them, on both sides"""
  J = grow(J, 3 * INNER)
  a, z = np.zeros(len(goal), dtype=int), np.zeros(len(goal), dtype=int)
  for b in range(4):
    o, k = np.flatnonzero(Q["b"] == b), goal == b  # the cells o are in the order of s
    assert np.all(J.l[k] > Q["lo"][o[0]]) and np.all(J.h[k] < Q["hi"][o[-1]])
    a[k] = o[0] + np.searchsorted(Q["hi"][o], J.l[k], side="left")
    z[k] = o[0] + np.searchsorted(Q["lo"][o], J.h[k], side="right") - 1
  x, y = ranges(a, np.maximum(a, z))
  return x, y, np.flatnonzero(np.r_[True, x[1:] != x[:-1]])

def tubes(rib, core, P, Q, boxes, inner, near):
  """A point is good if its last VISITS visits were not in the gaps |s - CUT| < INNER of its curves. Then it lies in one of the tubes
  |t - T_b(s)| <= rho, and its unstable direction has a slope within delta of T_b'; b = 2 i + j for the sides i of the last and j
  of the visit before. rho, delta: a value for each cell, 0 where no good point is. Also the shift kappa of s1 in the tubes and
  the changes of log|ds1/ds| and of the time"""
  n, central, S = len(Q["d"]), in_core(rib, Q), I(Q["lo"], Q["hi"])
  v = transfers(rib, boxes, near)
  V = {name: np.zeros(n) for name in v}
  assert bottom(boxes["s"].l) <= bottom(S.l) and top(boxes["s"].h) >= top(S.h)
  for k in np.flatnonzero(~central):
    i = (boxes["s"].h >= S.l[k]) & (boxes["s"].l <= S.h[k])
    for name in v:
      V[name][k] = np.max(v[name][i])
  c, tube = inner["cell"], box_height(Q)
  slope = down(mig(Q["S1"]) / up(np.maximum(np.abs(Q["near"] - Q["c"]), np.abs(Q["far"] - Q["c"]))))  # of S on the cells
  for name, x in transfers(rib, inner, near, lambda h, u: down(slope[c] - up(up(h * tube[c]) + up(0.2 * u)))).items():
    np.maximum.at(V[name], c, x)
  dist, turn = Q["dist"], Q["turn"]
  # everything in the strip and in the cones: |T_b - t0| from the middle of 16 parts of each cell
  e = np.linspace(0.0, 1.0, 17)
  x = S.l[:, None] + (S.h - S.l)[:, None] * 0.5 * (e[1:] + e[:-1])
  y = curve_series(P, Q["b"][:, None], Q["piece"][:, None], pt(x)[None])[0] - poly(rib["t"], pt(x))
  gap = up(np.max(mag(y), axis=1) + up(near[0] * up(S.h - S.l)) / 16)
  assert np.all(gap < rib["t_pad"])
  off, m = up(gap + rib["t_pad"]), mag(poly(rib["dt"], S))
  cone = up(up(up(TAN_U.h * up(1 + up(m * m))) / down(1 - up(m * TAN_U.h))) + near[0])
  assert np.all(cone[central] < 0.2)
  rho, delta, goal = off, cone, target(Q["b"], Q["side"])
  for _ in range(VISITS):
    kappa = up(V["A"] * rho)
    # t1_t - T_i' s1_t = det/(ds1/ds) + (slope of the image of the curve - T_i') s1_t
    e = np.minimum(V["E"], up(V["F"] + up(V["A"] * up(turn + up(V["K"] * rho)))))
    r, d = up(dist + up(e * rho)), up(turn + up(up(V["K"] * rho) + up(V["D"] * delta)))
    lost = central & (rho > tube)  # only the strip is known of their images
    x, y, _ = reach(Q, goal, where(lost, core.s1, grow(Q["J"], kappa)))
    x, y = x[rho[x] > 0.0], y[rho[x] > 0.0]
    new, turned = np.zeros(n), np.zeros(n)
    np.maximum.at(new, y, np.where(lost[x], off[y], r[x]))
    np.maximum.at(turned, y, np.where(lost[x], cone[y], d[x]))
    rho, delta = np.minimum(rho, new), np.minimum(delta, turned)
  assert not np.any(central & (rho > tube))
  return dict(Q, rho=rho, delta=delta, kappa=up(V["A"] * rho), log=up(up(V["C"] * rho) + up(V["M"] * delta)), time=up(V["G"] * rho))
# ---- An explicit density on the four curves, its residual and its averages.
def tmul(a, b, e):
  """Product of functions of |t| <= e given by coefficients (order, box): the value at every t is a sum of c_k t^k with numbers c_k
  in these intervals. The powers above the last order are put into the last coefficient"""
  n, P = len(a.l), a[:, None] * b[None]
  R = izeros((2 * n - 1,) + P.l.shape[2:])
  for i in range(n):
    R[i:i + n] = R[i:i + n] + P[i]
  z, E = R[2 * n - 2], pm(e)
  for m in range(2 * n - 3, n - 1, -1):
    z = R[m] + z * E
  R[n - 1] = R[n - 1] + z * E
  return R[:n]

def tshift(c, x):
  """the function c(x + t) of t for a polynomial c"""
  R = c * 0.0
  for k in range(len(c.l) - 1, -1, -1):
    S = R * x
    S[1:] = S[1:] + R[:-1]
    S[0] = S[0] + c[k]
    R = S
  return R

def tpoly(a, z, e):
  """sum of a_k z^k for point coefficients a (order, box)"""
  R = z * 0.0
  for k in range(len(a) - 1, -1, -1):
    R = tmul(R, z, e)
    R[0] = R[0] + a[k]
  return R

def tsup(f, e):
  """upper bound of |f|"""
  s = mag(f[len(f.l) - 1])
  for k in range(len(f.l) - 2, -1, -1):
    s = up(up(s * e) + mag(f[k]))
  return s

def tpoint(f, t):
  """the value at t"""
  R = f[len(f.l) - 1]
  for k in range(len(f.l) - 2, -1, -1):
    R = R * t + f[k]
  return R

def tlog(f, e):
  """logarithm of a positive function that is close to f_0"""
  R, v = f * 0.0, f / f[0]
  v[0] = v[0] * 0.0
  r = tsup(v, e)
  assert np.all(r < 0.2)
  for k in range(9, 0, -1):
    R = tmul(R, v, e)
    R[0] = R[0] + ratio((-1) ** (k + 1), k)
  R = tmul(R, v, e)
  R[0] = R[0] + iv_log(*f[0]) + pm(up(r ** 10 * 1.01) / 8.0)
  return R

def tint(f, e):
  """integrals over |t| <= e"""
  s = I(np.zeros(len(e)), np.zeros(len(e)))
  for k in range(len(f.l)):
    p = pt(e) * ratio(2, k + 1)
    for _ in range(k):
      p = p * e
    s = s + (f[k] * p if k % 2 == 0 else pm(up(mag(f[k] - f[k].mid()) * p.h)))
  return s

def evaluate(c, k, x):
  """float value and derivative at x of the polynomials with the coefficients c[:, k]"""
  y, z = np.zeros(len(k)), np.zeros(len(k))
  for a in c[::-1]:
    y, z = y * x + a[k], z * x + y
  return y, z

def preimages(Q, S, b, side, y):
  """float: cell, xi with S_b = y on this side of the cut, |ds| and |ds/dy|, and whether y is in the range; S: float coefficients.
  Below the range S is continued by the power law of the saddle"""
  k = np.flatnonzero((Q["b"] == b) & (Q["side"] == side))
  k = k[np.argsort(np.abs(Q["d"][k]))]
  a, z = [evaluate(S, k, w * Q["h"][k])[0] for w in (-1.0, 1.0)]
  c = k[np.clip(np.searchsorted(a, y, side="right") - 1, 0, len(k) - 1)]
  x = np.zeros(len(y))
  for _ in range(9):
    v, dv = evaluate(S, c, x)
    x = np.clip(x - (v - y) / dv, -1.2 * Q["h"][c], 1.2 * Q["h"][c])
  d = np.abs(Q["d"][c]) * np.exp(x)
  g, p = d / evaluate(S, c, x)[1], BETA.l / LAM1.l
  start = a[0] - evaluate(S, k[:1], -Q["h"][k[:1]])[1][0] / p  # S at the cut
  low, u = (y > start) & (y < a[0]), np.maximum(y - start, 1e-300)
  e = np.abs(Q["d"][k[0]]) * math.exp(-Q["h"][k[0]]) * (u / (a[0] - start)) ** (1.0 / p)
  return c, x, np.where(low, e, d), np.where(low, e / (p * u), g), (y > start) & (y < z[-1])

def mesh(Q, S):
  """ends of the pieces: small near the first images of the cut, where the density has weak singularities"""
  k = np.argmin(np.abs(Q["d"]))
  image, small = [evaluate(S, np.array([k]), np.array([0.0]))], 0.006
  image = [image[0][0][0] - image[0][1][0] * LAM1.l / BETA.l]
  for j in range(22):  # they arrive at the curves 0 or 1, 2, 3, 3, ...
    s, b = image[-1], (0, 0, 2, 3)[min(j, 3)]
    k = np.flatnonzero((Q["b"] == b) & (Q["lo"] <= s) & (Q["hi"] >= s))[:1]
    image.append(evaluate(S, k, np.log((s - Q["c"][k]) / Q["d"][k]))[0][0])
  image = np.array(image)
  x = [image[0] + 0.002]
  while x[-1] < image[1] - small:
    s, later = x[-1], image[image > x[-1] + 1e-9]
    r = np.min(np.abs(image - s))
    x.append(s + min(0.7, max(0.6 * r, small), max(0.375 * (later.min() - s), min(small, later.min() - s))))
  x[-1] = min(x[-1], image[1] - 0.002)
  assert x[-1] < bottom(Q["J"].l[(Q["lo"] == Q["lo"].min()) | (Q["hi"] == Q["hi"].max())])
  return np.array(x)

DEGREE, ROUNDS = 8, 200

def density(Q, S, x):
  """Float: coefficients H (curve, piece, order) in (s - m)/w, |s - m| <= w, of an almost invariant density and its parts
  q (curve, side, piece, order), what comes from the two sides of the curves; H on the curve 2 i + b: q[2 b, i] + q[2 b + 1, i]"""
  n, M = DEGREE + 1, len(x) - 1
  m, w = 0.5 * (x[1:] + x[:-1]), 0.5 * (x[1:] - x[:-1])
  z = np.cos(np.pi * (np.arange(n) + 0.5) / n)
  T = np.polynomial.chebyshev
  to = np.array([np.pad(T.cheb2poly(np.eye(n)[k]), (0, n - 1 - k)) for k in range(n)])
  to = np.einsum("km,kj->mj", to, np.linalg.inv(T.chebvander(z, n - 1)))
  y, from_, H = (m[:, None] + w[:, None] * z).ravel(), {}, np.zeros((4, M, n))
  for b in range(4):
    for i in (0, 1):
      ds, g, ok = preimages(Q, S, b, 2 * i - 1, y)[2:]
      s = CUT[b] + (2 * i - 1) * ds
      p = np.clip(np.searchsorted(x, s, side="right") - 1, 0, M - 1)
      ok &= (s > x[0]) & (s < x[-1])
      from_[b, i] = p, np.vander((s - m[p]) / w[p], n, increasing=True) * (ok * g)[:, None]
  H[:, :, 0], weight = 1.0, np.where(np.arange(n) % 2 == 0, 2.0 / (np.arange(n) + 1.0), 0.0)
  for _ in range(ROUNDS):
    H /= np.einsum("bpk,p,k->", H, w, weight)
    q = np.array([[np.einsum("mj,pj->pm", to, np.einsum("ij,ij->i", V, H[b][p]).reshape(M, n)) for p, V in (from_[b, 0], from_[b, 1])]
      for b in range(4)])
    H = np.array([q[2 * (g % 2), g // 2] + q[2 * (g % 2) + 1, g // 2] for g in range(4)])
  return NS(x=x, m=m, w=w, H=H, q=q)

def averages(Q, S, D, guess):
  """For the density h = D.H on the curves and P h, the image of its part outside the gaps |s - CUT| < INNER: residual >= the integral of
  |P h - h|; mass: for every cell a bound of the integral of |h|; I: the integrals of h, of h (log|S'| - guess tau) and h tau
  over the cells; variation of h"""
  n, M = len(Q["d"]), len(D.x) - 1
  # float: the cells are cut at the ends of the pieces of h and at the preimages of those of q
  k, x = [np.arange(n)] * 2, [np.log((Q[e] - Q["c"]) / Q["d"]) for e in ("near", "far")]
  ends = x[0], x[1]
  for b in range(4):
    c = np.flatnonzero(Q["b"] == b)
    j = np.clip(np.searchsorted(Q["hi"][c], D.x), 0, len(c) - 1)
    u = (D.x - Q["c"][c[j]]) / Q["d"][c[j]]
    ok = (Q["lo"][c[j]] < D.x) & (u > 0.0)
    k, x = k + [c[j[ok]]], x + [np.log(u[ok])]
    for i in (-1, 1):
      c, y = preimages(Q, S, b, i, D.x)[:2]
      k, x = k + [c], x + [y]
  k, x = np.concatenate(k), np.concatenate(x)
  x = np.clip(x, ends[0][k], ends[1][k])
  o = np.lexsort((x, k))
  k, x = k[o], x[o]
  j = np.flatnonzero((k[1:] == k[:-1]) & (x[1:] > x[:-1]))
  k, a, z = k[j], x[j], x[j + 1]
  x, pad = 0.5 * (a + z), 4e-15  # more than the errors of the logarithms
  e = up(np.maximum(up(z - x), up(x - a)) + pad)
  # s, S and their derivatives as polynomials in t = xi - x
  C, d = Q["S"][:, k], Q["d"][k]
  N = len(C.l)
  y = tshift(C, x)
  dy = tshift(cat([stack([C[m] * float(m) for m in range(1, N)]), izeros((1, len(k)))]), x)
  E = iv_exp(x, x)
  exp = stack([E * _INV_FACT[m] for m in range(N)])
  exp[N - 1] = exp[N - 1] * iv_exp(-e, e)
  s = exp * d
  s[0] = s[0] + Q["c"][k]
  near = np.where(D.x < ENDS[0] + 0.2, 5e-7, 1e-9)  # the parts end so close to the ends of the pieces
  near = np.r_[near[0], near, near[-1]]
  def value(F, y):
    """the function with the pieces F at y; F, y: the numbers of the pieces are chosen by the values at t = 0"""
    p = np.searchsorted(D.x, y[0].mid(), side="right") - 1
    out_, ends = (p < 0) | (p >= M), np.r_[-np.inf, D.x, np.inf]
    lo, hi = ends[p + 1], ends[p + 2]
    first, last = [tpoint(y, u) for u in (-e, e)]  # y is increasing or decreasing
    assert np.all(np.minimum(first.l, last.l) > lo - near[p + 1]) and np.all(np.maximum(first.h, last.h) < hi + near[p + 2])
    p = np.clip(p, 0, M - 1)
    z = y.copy()
    z[0] = z[0] - D.m[p]
    z = z / D.w[p]
    return tpoly(np.where(out_, 0.0, F(p)), z, e)
  b, i = Q["b"][k], (Q["side"][k] > 0).astype(int)
  f = tmul(value(lambda p: D.H[b, p].T, s), exp * np.abs(d), e)
  r = f - tmul(value(lambda p: D.q[b, i, p].T, y), dy, e)
  residual, w = 0.0, e * 2.0
  for m in range(N):
    residual = up(residual + up(np.sum(up(up(mag(r[m]) * w) / (m + 1))) * (1 + 1e-10)))
    w = up(w * e)
  # the images of the cells begin at most at low
  low = top(Q["J"].h[np.abs(Q["near"] - Q["c"]) < 1.01 * INNER])
  for p in np.flatnonzero(D.x[:-1] < low):
    y = I(D.x[p], min(D.x[p + 1], low))
    z = poly_value(D.q[:, :, p], (y - D.m[p]) / D.w[p])
    residual = up(residual + up(up(np.sum(mag(z)) * (1 + 1e-10)) * up(y.h - y.l)))
  # The function h is the sum of two q. Next to the ends of the pieces the wrong neighbour may have been taken
  g = np.arange(4)
  z = mag(pt(D.q[2 * (g % 2), g // 2]) + pt(D.q[2 * (g % 2) + 1, g // 2]) - D.H)
  residual = up(residual + up(np.sum(up(np.sum(z, axis=(0, 2)) * 2.0 * D.w)) * (1 + 1e-10)))
  jumps = []
  for F in (D.H, D.q.reshape(8, M, -1)):
    F = np.concatenate([F[:, :1] * 0.0, F, F[:, :1] * 0.0], axis=1)
    m, w = np.r_[D.m[0], D.m, D.m[-1]], np.r_[D.w[0], D.w, D.w[-1]]
    at = lambda p: poly_value(F[:, p], (grow(pt(D.x), near[1:-1]) - m[p]) / w[p])
    z = mag(at(np.arange(M + 1)) - at(np.arange(1, M + 2)))
    jumps.append(z)
    residual = up(residual + up(np.sum(up(up(2.0 * near[1:-1]) * z)) * (1 + 1e-10)))
  L = tlog(dy, e)
  L[0], L[1] = L[0] - iv_log(np.abs(d), np.abs(d)) - x, L[1] - 1.0
  tau = tshift(Q["tau"][:, k], x)
  # the parts overlap by at most 3 pad at both ends, and next to the ends of the pieces f may be wrong
  lost = up(np.sum(up(2.0 * near[1:-1] * jumps[0])) * (1 + 1e-10))
  def integral(X):
    y = tmul(f, X, e)
    return total(tint(y, e)) + pm(up(total_up(up(6 * pad * tsup(y, e))) + up(lost * top(tsup(X, e)))))
  one = L * 0.0
  one[0] = one[0] + 1.0
  I_ = [integral(X) for X in (one, L - tau * guess, tau)]
  mass = np.zeros(n)
  np.add.at(mass, k, up(tsup(f, e) * 2.0 * e))
  # in the gaps
  p = np.searchsorted(D.x, CUT) - 1
  assert np.all((D.x[p] < down(CUT) - INNER) & (D.x[p + 1] > up(CUT) + INNER))  # each gap lies in one piece
  assert Q["lo"].min() < D.x[0] and D.x[-1] < Q["hi"].max()
  z = [mag(poly_value(D.H[b:b + 1, k:k + 1], (grow(pt(CUT[b]), INNER) - D.m[k]) / D.w[k])) for b, k in enumerate(p)]
  gap = up(2.0 * INNER * total_up(np.ravel(z)))
  scale_ = 1.0 / (I_[0] + pm(gap))
  mass = mass + lost + gap * (np.abs(Q["near"] - Q["c"]) < 1.01 * INNER)  # the gaps are added to the cells next to them
  c = up(scale_.h * (1 + 1e-12))
  v = up(up(2.0 * np.sum(np.abs(D.H[:, :, 1:]), axis=2)) * (1 + 1e-14) + up(jumps[0][:, :-1] + jumps[0][:, 1:]))
  # everything for the density divided by its integral; the residual with the gaps moved as P does
  return NS(residual=up(c * up(residual + 2.0 * gap)), mass=up(c * up(mass * (1 + 1e-12))), g=I_[1] * scale_, tau=I_[2] * scale_,
    variation=up(c * v), scale=scale_)

def total_up(x):
  """upper bound of the sum"""
  return up(math.fsum(x))

def poly_value(F, z):
  """polynomials with the point coefficients F (curve, piece, order) at the intervals z (piece)"""
  R = izeros(F.shape[:2])
  for k in range(F.shape[2] - 1, -1, -1):
    R = R * z + F[:, :, k]
  return R

def total(X):
  """sum of many intervals"""
  l, h = math.fsum(X.l), math.fsum(X.h)
  return I(down(l), up(h))
# ---- Bounds for all unstable curves in the strip: weights for the variation of densities, and what the replacement of the return map
# by the maps S_b costs.
BEND, ZONE, GAP = 17.0, 0.3, 1.1 * INNER  # bound of the curvature |t''|, half width for the density at the cut, gap for the true points

def over(q, w):
  """for every cell the maximum of w on the cells that it reaches"""
  return np.maximum.reduceat(w[q[0]], q[1])

def beside(w):
  """maximum of w on every cell and its neighbours"""
  return np.maximum(w, np.maximum(np.r_[w[0], w[:-1]], np.r_[w[1:], w[-1]]))

def dual(phi, g, q, most=4000):
  """w >= phi + g over(w)"""
  w = phi.copy()
  for _ in range(most):
    v = up(phi + up(g * over(q, w)))
    if np.all(v <= w):
      return w
    w = np.where(v > w, v * (1.0 + 1e-9), w)
  assert False

def strip_bounds(rib, core, boxes, Q):
  """For all unstable curves over the cells: g >= 1/|s1'| and, outside the core, dg >= |(1/s1')'| from the fifth visit on (derivatives
  by s along the curve); to: the cells that can be reached, for `over`"""
  q, n, central = boxes, len(Q["d"]), in_core(rib, Q)
  m, J = cone_slopes(poly(rib["dt"], q["s"]), TAN_U), q["J"]
  a, b = in_basis(q["B0"], SP_X + m * ES_X, SP_Y + m * ES_Y)
  h0, h1 = [a * a * q["D2"][:, i, 0] + a * b * q["D2"][:, i, 1] * 2.0 + b * b * q["D2"][:, i, 2] for i in (0, 1)]
  x, y = along(J, m)
  x1, low = x, np.maximum(mig(x), mig(q["df"]))
  assert np.all(nonzero(x))
  sq = down(low * low)
  X = dict(g=up(1.0 / low), A=up(mag(h1 * x - y * h0) / down(low * sq)), F=up(q["det"] / down(low * sq)), h=up(mag(h0) / sq),
    u=up(mag(J[:, 0, 1]) / sq))
  # from the third visit on all points are over the cells
  assert np.all(q["s1"].l > Q["lo"].min()) and np.all((q["s1"].h < Q["hi"].max()) | (q["s"].h <= Q["lo"].min()))
  # curvature of the image <= A + F curvature
  assert top(mag(poly(rib["ddt"], q["s"]))) <= BEND  # of the initial curves t = t0(s) + const
  assert max(core.K, top(up(X["A"] + up(X["F"] * BEND)))) <= BEND
  V = {k: np.where(central, {"g": up(1.0 / core.df), "A": core.K}.get(k, 0.0), 0.0) for k in X}
  lo, hi = np.where(central, core.s1.l, 0.0), np.where(central, core.s1.h, 0.0)
  for k in np.flatnonzero(~central):
    i = (q["s"].h >= Q["lo"][k]) & (q["s"].l <= Q["hi"][k])
    for name, v in X.items():
      V[name][k] = np.max(v[i])
    lo[k], hi[k] = np.min(q["s1"].l[i]), np.max(q["s1"].h[i])
  x, y, first = reach(Q, target(Q["b"], Q["side"]), I(lo, hi))
  bend = np.full(n, BEND)
  for _ in range(4):
    new = np.zeros(n)
    np.maximum.at(new, y, up(V["A"] + up(V["F"] * bend))[x])
    bend = np.minimum(bend, new)
  return NS(g=V["g"], dg=np.where(central, 0.0, up(V["h"] + up(V["u"] * bend))), to=(y, first), central=central, bend=bend,
    log=iv_log(*pt(top(mag(x1)))).h, tau=top(q["tau"].h))

def model_bounds(Q):
  """The same for the maps S_b; also S2 >= |S''/S'|"""
  u, v = [np.abs(Q[k] - Q["c"]) for k in ("near", "far")]
  u, v = down(np.minimum(u, v)), up(np.maximum(u, v))
  low, second = down(mig(Q["S1"]) / v), up(mag(Q["S2"] - Q["S1"]) / down(u * u))
  assert np.all(up(1.0 / low) < 1.0)
  _, y, first = reach(Q, target(Q["b"], Q["side"]), Q["J"])
  return NS(g=up(1.0 / low), S2=up(second / low), dg=up(second / down(low * low)), to=(y, first),
    len=up(up(Q["hi"] - Q["lo"]) * (1 + 1e-15)))

def cut_density(B, Q, mass, off):
  """bound of the sum over the curves of the suprema of the densities in |s - CUT| < ZONE. mass: of the cells for a density at the
  distance off (integral of absolute values) from the invariant one"""
  zone = np.abs(Q["d"]) < ZONE
  size = min(down(np.max(Q["hi"][k]) - np.min(Q["lo"][k])) for k in (zone & (Q["b"] == b) for b in range(4)))
  back = lambda w: up(2.0 * up(top(w[B.central]) * top(B.g[B.central])))
  # with the weight 1 for all cells this shows that the variation stays bounded
  assert back(over(B.to, dual(np.ones(len(zone)), B.g, B.to))) < 1.0
  w = over(B.to, dual(zone * 1.0, B.g, B.to))
  c, k = up(up(w * B.dg) + up(zone / size)), back(w)
  assert k < 0.1
  return up(up(total_up(up(c * mass)) + up(top(c) * off)) / down(1.0 - k))

BACK = 4  # the variation is followed over BACK - 1 visits with the estimates for the tubes

def good_bounds(B, M, Q):
  """What good points need: their last VISITS + BACK visits were at least GAP from the cuts. shift: |ds| for which S_b(s + ds) is the image
  of the point; ratio >= |(derivative of the shifted point) - 1|, g >= 1/|s1'|, to: the cells that good points reach"""
  shift = up(Q["kappa"] * beside(M.g))
  assert np.all(shift <= np.minimum(np.r_[1.0, M.len[:-1]], np.r_[M.len[1:], 1.0])) and top(shift[np.abs(Q["d"]) < 2 * INNER]) < GAP - INNER
  x = up(Q["log"] + up(beside(M.S2) * shift))
  assert np.all(x < 0.5) and np.all(B.g < 1.0)
  _, y, first = reach(Q, target(Q["b"], Q["side"]), grow(Q["J"], Q["kappa"]))
  near = np.abs(Q["d"]) < 1.0001e-4
  other = np.zeros(len(near), dtype=bool)
  np.logical_or.at(other, y, np.repeat(~near, np.diff(np.r_[first, len(y)])))
  return NS(shift=shift, ratio=up(x * up(1.0 + x)), g=np.minimum(B.g, up(M.g * iv_exp(x, x).h)), to=(y, first), near=near, end=~other)

def per_mass(G, Q, M, c, mass, off, cut):
  """bound for the mean of the function c of the cells over the good points. Next to the cut it uses the density; to the cells `end` one
  only gets from there"""
  near = up(up(c + over(G.to, c * G.end)) * M.len) * G.near
  far = c * ~(G.near | G.end)
  return up(up(cut * max(total_up(near[Q["b"] == b]) for b in range(4))) + up(total_up(up(far * mass)) + up(top(far) * off)))

def map_error(B, M, G, Q, mass, off):
  """integral of |m - P m| for the mean density m of the true points"""
  cut, edge = cut_density(B, Q, mass, off), np.abs(Q["d"]) < 1.2 * INNER
  bad = up(up((VISITS + BACK + 1) * 2 * GAP) * cut)
  parts, w = [per_mass(G, Q, M, G.ratio, mass, off, cut), up(2.0 * bad)], beside(G.shift)
  ends = lambda w: up(2.0 * cut * top(w[edge]))  # jumps at the ends of the good pieces: at the gap of the same visit
  for j in range(BACK - 1):
    parts.append(ends(w))
    v = over(G.to, w)
    a, core = up(v * B.dg), up(v * G.g) * B.central
    parts += [per_mass(G, Q, M, a, mass, off, cut), up(cut * max(total_up(core[Q["b"] == b]) for b in range(4)))]
    w = up(v * G.g)
  parts += [ends(w), up(2.0 * cut * up(up((VISITS + 1) * top(B.g[B.central])) * top(w)))]  # and at the images of earlier gaps
  v = over(B.to, dual(w, B.g, B.to))
  a = up(v * B.dg)
  parts += [up(total_up(up(a * mass)) + up(top(a) * off)), up(up(2.0 * cut) * up(top(v[B.central]) * top(B.g[B.central])))]
  return total_up(parts), cut, bad
# ---- Decay of the iterates of the operator P of the maps S_b. P moves a density by S_b outside the gaps |s - CUT[b]| < INNER, and puts
# what lies in the gaps on the curve 0 with a constant density on an interval of length 10.
STEPS, BLOCKS, FIRST = 5, 7, 85  # one Ulam matrix for so many steps, its power, and the steps before it

def smoothing(Q, M, L, end, phi, every, weight, narrow):
  """For L steps of P: W, c with sum_j weight_j (integral of phi_j over |d P^j u|) <= W (variation of u) + c (integral of |u|), where phi_L
  = end, and phi_j = phi for the j < L that every divides, and 0 else"""
  zone = np.abs(Q["d"]) < narrow
  first = np.abs(Q["near"] - Q["c"]) < 1.01 * INNER
  size = [down(np.max(Q["hi"][k]) - np.min(Q["lo"][k])) for k in (zone & (Q["b"] == b) for b in range(4))]
  W, c = end, 0.0
  for j in range(L - 1, -1, -1):
    w = over(M.to, W)
    a, G = up(w * M.dg), np.zeros(4)
    for b in range(4):
      k = zone & (Q["b"] == b)
      G[b] = up(up(total_up(up(a[k] * M.len[k])) + total_up(up(w * M.g)[k & first])) + up(4 * INNER * top(W)))
    c = up(c + max(top(a[~zone]), top(up(G / size))))
    W = up(up(M.g * w) + zone * G[Q["b"]])
    if every and j % every == 0:
      W = up(W + phi * weight[j // every])
  return W, c

def ulam_cells(Q, width):
  """partition of [lo, hi]; width(s): the length of the part at s"""
  x, hi = [float(np.min(Q["lo"]))], float(np.max(Q["hi"]))
  while x[-1] < hi:
    x.append(x[-1] + width(x[-1]))
  x = np.array(x)
  return x[0] + (x - x[0]) * ((hi - x[0]) / (x[-1] - x[0]))

def ulam(Q, M, S, x):
  """The parts of the lengths of the pieces of the partition x of the four curves that STEPS steps bring to the pieces: matrix (goal,
  start), and a bound for the error of its columns (sums of absolute values)"""
  m = len(x) - 1
  cuts, name = [x] * 4, [np.arange(m) + b * m for b in range(4)]
  err, r = 0.0, 1e-14
  for _ in range(STEPS):
    new, label, worst = [], [], 0.0
    for b in range(4):
      z, l = [], []
      for side in (-1, 1):
        g = target(b, side)
        y = cuts[g]
        c, xi, ds, _, ok = preimages(Q, S, b, side, y)
        k = np.flatnonzero((Q["b"] == b) & (Q["side"] == side))
        far_ = k[np.argmax(np.abs(Q["d"][k]))]
        ok &= np.abs(xi) <= Q["h"][c]
        c, xi, y0, ds = c[ok], xi[ok], y[ok], ds[ok]
        e = mag(tpoint(Q["S"][:, c], xi) - y0)
        worst = max(worst, top(up(e * beside(M.g)[c])))
        i = np.flatnonzero(ok)
        # intervals between the preimages, from the gap to the end
        end = (Q["hi"][far_] - CUT[b]) if side > 0 else (CUT[b] - Q["lo"][far_])
        assert i[0] > 0 and np.all(np.diff(i) == 1)
        z.append(np.r_[INNER, np.clip(ds, INNER, end), end])
        l.append(name[g][np.r_[i[0] - 1, i]])
      new.append(np.r_[CUT[b] - z[0][::-1], CUT[b] + z[1]])
      label.append(np.r_[l[0][::-1], -1, l[1]])
    cuts, name = new, label
    err = up(up(err + worst) + r)
  R, bad = np.zeros((4 * m, 4 * m)), 0.0
  for b in range(4):
    y = np.sort(np.r_[cuts[b], x[1:-1]])
    mid = 0.5 * (y[1:] + y[:-1])
    j, l = np.searchsorted(x, mid) - 1, name[b][np.clip(np.searchsorted(cuts[b], mid) - 1, 0, len(name[b]) - 1)]
    part = (y[1:] - y[:-1]) / (x[j + 1] - x[j])
    np.add.at(R, (l[l >= 0], j[l >= 0] + b * m), part[l >= 0])
    lost = np.bincount(j[l < 0], part[l < 0], minlength=m)
    bad = max(bad, top(2.0 * lost + 8.0 * err * (np.bincount(j, minlength=m) + 4) / (x[1:] - x[:-1])))
  return R, bad
# ---- The distance from the invariant density, and the exponent.
def weighed(B, M, Q, D, A, W, off, cut):
  """bound for the integral of W over |d(m - h)|, m the mean density of the true points and h the explicit one"""
  v = over(B.to, dual(W, B.g, B.to))
  a = up(v * B.dg)
  s = up(up(total_up(up(a * A.mass)) + up(top(a) * off)) + up(up(2.0 * cut) * up(top(v[B.central]) * top(B.g[B.central]))))
  for b in range(4):
    k = np.flatnonzero(Q["b"] == b)
    i, j = np.searchsorted(Q["hi"][k], D.x[:-1]), np.searchsorted(Q["lo"][k], D.x[1:])
    s = up(s + total_up(up(A.variation[b] * np.array([np.max(W[k][max(u - 1, 0):v + 1]) for u, v in zip(i, j)]))))
  return s

def contraction(Q, M, S):
  """For L = FIRST + STEPS BLOCKS and densities u with integral 0: |P^L u| <= k |u| + (integral of W over |du|), and the variation of P^L u
  is at most (integral of V over |du|) + c |u|; |.|: integral of the absolute value"""
  x = ulam_cells(Q, lambda s: 0.006 if s < -8 else 0.02 if s > 3 else 0.036)
  R, err = ulam(Q, M, S, x)
  X, q, m = R, [1.0], len(x) - 1
  for i in range(1, BLOCKS + 1):
    if i > 1:
      with np.errstate(all="ignore"):
        X = R @ X
    assert np.all(np.isfinite(X))
    q.append(min(1.0, top(np.sum(np.abs(X - np.mean(X, axis=1)[:, None]), axis=0)) + 1.01 * i * (err + 1e-10)))
  half = 0.5 * (x[1:] - x[:-1]) * (1 + 1e-9)
  i, j = np.searchsorted(x, Q["lo"], side="right") - 1, np.searchsorted(x, Q["hi"], side="left") - 1
  half = np.array([np.max(half[max(u - 1, 0):v + 2]) for u, v in zip(i, j)])
  W, a = smoothing(Q, M, STEPS * BLOCKS, half, half, STEPS, q[BLOCKS - 1::-1], 0.8)
  W, b = smoothing(Q, M, FIRST, W, W, 0, [], 0.1)
  V, c = smoothing(Q, M, FIRST + STEPS * BLOCKS, np.ones(len(W)), W, 0, [], 0.8)
  return NS(L=FIRST + STEPS * BLOCKS, k=up(up(q[BLOCKS] + a) + b), W=W, V=V, c=c)

def exponent(rib, core, boxes, Q):
  S = Q["S"].mid()
  D = density(Q, S, mesh(Q, S))
  A = averages(Q, S, D, 0.9)
  guess = float(0.9 + (A.g / A.tau).mid())
  A = averages(Q, S, D, guess)
  core_monotone(core, BEND)
  B, M = strip_bounds(rib, core, boxes, Q), model_bounds(Q)
  G, C = good_bounds(B, M, Q), contraction(Q, M, S)
  off = up(1.0 + total_up(A.mass))  # bound for the integral of |m - h|
  for _ in range(5):
    err_, cut, bad = map_error(B, M, G, Q, A.mass, off)
    f, w = up(err_ + A.residual), weighed(B, M, Q, D, A, C.W, off, cut)
    off = min(off, up(up(up(C.L * f) + w) / down(1.0 - C.k)))
  # g = log S' - guess tau on the cells and 0 in the gaps: its sum over J steps lies in [lo, hi], and the integral of g (m - h) is at
  # most (hi - lo)/2 f + (integral of g P^J (m - h))
  u, v = [np.abs(Q[k] - Q["c"]) for k in ("near", "far")]
  tau = tpoint(Q["tau"], pm(Q["h"]))
  g = iv_log(*Q["S1"]) - iv_log(down(np.minimum(u, v)), up(np.maximum(u, v))) - tau * guess
  size, far = mag(g), np.abs(Q["d"]) >= ZONE
  near = up(max(total_up(up(size * M.len)[~far & (Q["b"] == b)]) for b in range(4)) + up(2 * INNER * top(size)))
  a, z = up(up(C.k * off) + w), up(weighed(B, M, Q, D, A, C.V, off, cut) + up(C.c * off))
  best, hi, lo = np.inf, np.zeros(len(u)), np.zeros(len(u))
  gap, c = [0.0, 0.0], np.array(CUT)[target(Q["b"], Q["side"])]
  meets = (Q["J"].l < c + 2 * INNER) & (Q["J"].h > c - 2 * INNER)  # these cells reach a gap
  for j in range(1, 6 * C.L + 1):
    x, y = over(M.to, hi), -over(M.to, -lo)
    new = up(g.h + np.where(meets, np.maximum(x, gap[0]), x)), down(g.l + np.where(meets, np.minimum(y, gap[1]), y))
    gap = [max(top(hi), gap[0]), min(bottom(lo), gap[1])]
    hi, lo = new
    if j % C.L == 0:
      s = up(up(0.5 * up(max(top(hi), gap[0]) - min(bottom(lo), gap[1])) * f) + up(up(a * top(size[far])) + up(z * near)))
      best = min(best, s)
      a, z = up(up(C.k * a) + up(top(C.W) * z)), up(up(top(C.V) * z) + up(C.c * a))
  # bad points: after a gap none of the next visits is in the core
  c = B.central * 1.0
  for _ in range(VISITS + BACK):
    c = over(B.to, c)
    assert not np.any(c[B.central])
  most = up(iv_log(*pt(up(core.s1.h - core.s1.l))).h + core.time)
  gaps = up(up(2.0 * GAP * cut) * up(most + up(1.0 + up(-2.0 * iv_log(*pt(GAP)).l) + top(size))))
  assert core.sad.mu.l > 1.0
  others = up(bad * up(max(B.log, B.tau) + top(size[~B.central])))
  good = per_mass(G, Q, M, up(Q["log"] + Q["time"]), A.mass, off, cut)
  err = up(up(up(top(mag(A.g)) + best) + good) + up(gaps + others))
  mean = down(A.tau.l - up(up(up(off + bad) * top(tau.h)) + good))
  r = up(err / mean)
  info = dict(residual=A.residual, tubes=err_, distance=off, k=C.k, density_at_the_cut=cut, center=guess, mean_time=mean,
    parts=[float(x) for x in (top(mag(A.g)), best, good, gaps, others)], radius=r)
  print("#", " ".join(f"{k} {v}" for k, v in info.items()), file=sys.stderr)
  return down(guess - r), up(guess + r)

def certify():
  """interval that contains the exponent"""
  t = time.time()
  def done(name):
    print(f"# {name}: {time.time() - t:.1f} s", file=sys.stderr, flush=True)
  rib = make_ribbon()
  core = core_entry(rib, saddle_cylinder())
  boxes, wall = collar(rib, core)
  boxes = join([boxes, bulk(rib)])
  done("strip")
  P = arrival_curves()
  near = near_strip(rib, P)
  with np.errstate(over="ignore", invalid="ignore"):  # boxes that failed; they are halved
    Q = cell_returns(make_cells(rib, P, -9.67, 9.42), P)
    done(f"{len(Q['d'])} cells")
    inner = inner_boxes(rib, P, Q, wall, near)
  with np.errstate(invalid="raise"):
    Q = tubes(rib, core, P, Q, boxes, inner, near)
    done("tubes")
    lo, hi = exponent(rib, core, boxes, Q)
  done("exponent")
  return lo, hi

if __name__ == "__main__":
  if not __debug__:
    raise SystemExit("run.py must run with assertions enabled (without -O)")
  np.seterr(over="raise")
  lo, hi = certify()
  lo, hi = math.floor(lo * 1e12 - 1.0), math.ceil(hi * 1e12 + 1.0)
  assert 0 < lo < hi < 10 ** 12
  print(json.dumps({"interval": [f"0.{x:012d}" for x in (lo, hi)]}))
