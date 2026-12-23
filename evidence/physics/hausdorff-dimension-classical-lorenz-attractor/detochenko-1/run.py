#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Two-sided bounds of the Hausdorff dimension of the classical Lorenz attractor (10, 28, 8/3). README.md has the proof.

The program encloses the return map of a thin strip in the section z = 27 with two derivatives (interval Taylor steps
on Lohner sets, a separate treatment of the origin). All points that have returned 12 times lie in thin tubes around two
curves, one for each side of the cut from which they came. On these curves the return map, the return time and the cost
(41/3) (return time) + log|ds1/ds| + (a coboundary) are enclosed by Taylor series of order 6. For the points that will take
the same next 20 to 45 branches this gives bounds of the cost, and then two matrix inequalities are tested. No stored
results are used; every assertion is part of the proof.

By detochenko. The flow enclosures, the saddle estimates and the covering and crossing arguments are those of the previous
version of this file (commit 1bbc9f81209b32d11159b7bbd5bc5e15f3e551cb) and of magnusbjorklof's PR 324851, commit 0414457a, both
in lefttosolve2/open-math-agents under Apache-2.0. New: the two curves and their neighbourhoods, Taylor series of the
returns along them, the coboundary, words of adaptive length on both curves, the passage through the gap at the cut.

Modified by magnusbjorklof from rongou, PR 298029, commit 3e8ed3a7002a29cc18284a9d08eb0ad31b923131, under Apache-2.0.
Changes include a graded exact grid, a separate arrival grid, longer variable prefixes and separate handling of
degenerate intersections in the two graphs.

Modified by rongou from jaykobdetar, PR 266785, Git blob 2fd916d146fa4f0684ebfe7ddec60b0a772d6628, under Apache-2.0.
Changes include variable word lengths, incoming edge costs, tapering, signed interpolation, integrated saddle rates and
parts of rongou's PR 297962, which was modified from 7fff-zip, PR 295020, Git blob
043608ce89589aafc637f259ab76df86f03291fe, under Apache-2.0: arrival slopes, transverse Taylor bounds, a collar overlap,
signed and convex inverse estimates.

7fff-zip's program was modified from jaykobdetar, PR 266324, Git blob f310323d52195f444855e1b13b2b5bd744847289, under
Apache-2.0: tapered inverse tests for return images, localized two-sided transit estimates.

Both programs of jaykobdetar were adapted from the flow verifier by skippyssk, PR 239302, Git blob
e6757618e46ae52a707bf95eae8d08655d756dec. Changes include crossing guards, strict trapping, fixed ribbon data, interval
and derivative checks, time gradients, inverse interpolation, multilayer anchor estimates and weighted word graphs with
a covering test and a separate crossing test.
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

_G, _U, _F = 2.0 ** (-46), 2.0 ** (-49), 1.0 + 2.0 ** (-43)

def coefficients(n, m0, r0, products):
  """Taylor coefficients 0..n in time as midpoints m and radii r, arrays (3, n + 1, columns, boxes). Column 0 is the
  state; the others solve the variational equation, with the products x_I z_J, x_I y_J of columns as additional terms:
  products = list of (columns they belong to, I, J). Here a >= |m| + r and w >= r + _G a, so that for sums of less than
  120 products |sum of products - sum of m m'| <= sum (a w' + r a'), including all rounding errors"""
  e, B = m0.shape[1:]
  assert (n + 1) * (2 + max([0] + [len(range(e)[j]) if isinstance(j, slice) else len(j) for _, _, j in products])) < 120
  m, r, a, w = [np.empty((3, n + 1, e, B)) for _ in range(4)]
  def put(i, k, mid, rad):
    m[i, k], r[i, k] = mid, rad
    a[i, k] = (np.abs(mid) + rad) * _F
    w[i, k] = (rad + _G * a[i, k]) * _F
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
  c = horner(taylor(pt(x), n)[0], h[:, None], n)
  x1 = c.mid()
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
  err = (c - x1) + p[:, None] * CY
  JQ = matmul(J, Q)
  Q1 = new_frame(JQ.mid(), 0.5 * (r.h - r.l))
  st.Qi, okq = frame_inverse(Q1)
  r1 = matvec(matmul(st.Qi, JQ), r) + matvec(st.Qi, err)
  st.s = [x1, Q1, r1]
  st.ok = ok & okq & np.all(fin(r1), axis=1) & np.all(np.isfinite(x1), axis=1)
  return st

def step_orders(s, h, n):
  """step of a family of orbits: s = [x, Q, r, M, S], and M + Q S are its coefficients of the orders 1..p"""
  st = step(s, h, n, True, mhull(s[3], s[1], s[4]))
  if np.any(st.ok):
    st.s += push(s[3], s[1], s[4], st, st.G)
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
          steps=350, least=1e-4, twin=None, tighten=None, move=None, twin_move=None, first=0.015625):
  """Follow the boxes of the Lohner set s, with order n and steps halved on failure, until hit(run, set, step, boxes)
  gives their crossing of g = c. A box looks for the crossing once turn(phase, X) has brought its phase to `last`.
  careful: a step that may cross before this is noticed is refused. leaving: the path starts on the section and
  must not meet it again. twin: a second set, for the box centers, used by tighten to improve the first."""
  B = len(s[0])
  s = [a.copy() for a in s]
  alive = np.ones(B, dtype=bool) if alive is None else alive.copy()
  R = NS(ok=np.zeros(B, dtype=bool), t=izeros(B), h=np.full(B, first), wing=np.zeros(B, dtype=np.int8))
  clean, before, zmin, phase = np.ones(B, dtype=bool), np.full(B, 27.0), np.full(B, Z_SEC), np.zeros(B, dtype=np.int8)
  move = move or {3: lambda *a: step(*a, False), 5: step1, 7: step2}[len(s)]
  def halve(i, least=1e-4):
    R.h[i] *= 0.5
    alive[i] &= R.h[i] >= least
  R.out = [nans((B,) + sh) for sh in shapes]
  wait = np.zeros(B)
  for _ in range(steps):
    a = np.flatnonzero(alive & ~R.ok & (R.t.h < tmax) & (wait == 0.0))
    if len(a) == 0:  # all boxes that have come to the crossing are treated together
      j = np.flatnonzero(wait > 0.0)
      if len(j) == 0:
        break
      L = hit(R, sel(s, j), np.minimum(R.h[j] * wait[j], 0.03125), j)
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
    st = move(sel(s, a), R.h[a], n)
    ok = st.ok
    if twin:
      tw = twin_move(sel(twin, a), R.h[a])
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
    R.t[j] = R.t[j] + R.h[j]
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

def lohner_box(Q, x, y, z, project, rz=None):
  """Lohner set for the center (x, y, z), x and y intervals, and the edges that project(a, b, e) gives in the
  directions of the first two columns of Q; e is what the rounding of the center leaves"""
  xm, ym = x.mid(), y.mid()
  ex, ey = x - xm, y - ym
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
  """from the section down to z = 5: u, v there with derivatives D in (s, t)"""
  def hit(R, s, h, j):
    L = cross_section(s, R.t[j], h, n, 5.0)
    L.wide = None
    return L
  R = carry(s + section_matrix(s[1]), n, hit, [(), (), (), (2, 2)], 0, lambda p, X: p, 1.5, c=5.0, leaving=True, careful=False, steps=150)
  X, D = stack(R.out[:2], axis=1), R.out[3]
  return dict(ok=R.ok, u=u_of(X), v=v_of(X), t=R.out[2], D=stack([u_of(D), v_of(D)], axis=1))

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
    2.5, g=u_of, c=c, up_=up_, leaving=True, careful=False, steps=250)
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

def nothing(n):
  return I(np.full(n, np.inf), np.full(n, -np.inf))

def cover(H, j, X):
  """H[j] becomes the hull of itself and X, also when indices repeat"""
  np.minimum.at(H.l, j, X.l)
  np.maximum.at(H.h, j, X.h)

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
  surface; the constants k1, k2 (plane), cv, cz (vector) bound them, and every assertion says that the vector field
  points into the corresponding cone at its boundary."""
  ru, rv, rz, eps, Sv, Sz, k1, k2, cv, cz = 0.5, 0.08, 5.0, 0.005, 0.08, 0.006, 0.35, 0.25, 0.12, 0.28
  g, G = GAMMA.h, GAMMA * rz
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
  return NS(ru=ru, rv=rv, rz=rz, psi=psi, ratio=up(eta_max + eps), Sv=Sv, k1=k1, k2=k2, cv=cv, q=q, mu=mu, du=pt(ru) + pm(psi), omega=omega,
    udot=udot, fall=fall, Juv=Juv, k1_rate=k1_rate, k1_eq=k1_eq, H=H, A=A, B=B)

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

def collar_to_wall(rib, depth, s, dt, w, n=8):
  """the boxes s, t - t0(s) in dt on the side w of s_gam -> wall, all reflected to u = 1/2"""
  side = int(w[0])
  B, L = cone_basis(s.mid(), rib), box_st(s, poly(rib["t"], s) + dt)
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
  u1, u2, v1 = bottom(du.l), top(du.h), top(mag(dv))
  # the distance w = u - psi_s from the stable manifold: derivatives along the curves of the cone and in the direction t
  assert u1 > 0.0 and np.all((du - w * dv).l > 0.0)
  core.most, core.side = up(u2 + up(sad.Sv * v1)), top(mag(Du[:, 1] - w * Dv[:, 1]))
  core.du = I(u1, u2)
  fu = up(up(LAM1.h * sad.ru) + up(sad.Juv * sad.rv))  # |u'|, |v'| at the lid
  fv = up(up(abs(LAM2.l) * sad.rv) + up(sad.Juv * sad.ru))
  q = up(v1 / u1)
  assert up((up(fu * q) + fv) / sad.fall.l) <= sad.k1 and q <= min(sad.k2, sad.cv)
  # |ds1/ds| >= pref exp(omega T): from the lid and from the wall, there in the unstable directions (1, k1)
  low = along(W["D"], pm(core.k1))[0]
  assert np.all(nonzero(low))
  core.pref = down(down(bottom(mig(low)) * down(sad.fall.l * u1)) / sad.udot.h)
  core.s1, core.legs = span(W["s1"]), down(bottom(R["t"].l) + bottom(W["tau"].l))
  core.df = down(core.pref * iv_exp(*pt(down(sad.omega.l * core.T))).l)

TIP = 0.0003, 0.0825, 0.0835

def tip():
  """s at the first return of the unstable manifold of the origin. Until u = 1/2 it lies in the set b1 u^2 <= z <= b2 u^2,
  |v| <= a u^2: near the origin it does, and the flow points inward at the boundary"""
  (a, b1, b2), u = TIP, 0.5
  r, e, rate = pt(a) * u, up(pt(a).l * u) * mag(C2), BETA + 2.0 * LAM1
  assert ((1.0 - r) * (C1 - e) - b1 * rate).l > 0.0
  assert (b2 * rate - (1.0 + r) * (C1 + e) - 2.0 * b2 * b2 * GAMMA * u * u * (1.0 + r)).l > 0.0
  assert (a * (2.0 * LAM1 - LAM2) - b2 * GAMMA * u * (1.0 + r) * (1.0 + 2.0 * r)).l > 0.0
  R = wall_to_section(out(np.array([b1 * u * u]), np.array([b2 * u * u])), pm(np.array([a * u * u])), 14)
  assert np.all(R["ok"])
  return span(xy_to_st(R["x1"], R["y1"])[0])

def gap_passage(core, W):
  """What `gap_costs` needs of the points within 2.1 INNER of the cut. z = h(u), v = k(u): the unstable manifold of the origin;
  w: distance from the stable manifold, at most `size`. All bounds are written with intervals, mostly only one end matters"""
  sad, lid, (a, b1, b2) = core.sad, core.lid, TIP
  ru, rv, s, size, mu, g = pt(sad.ru), pt(sad.rv), sad.ratio, sad.ru + pt(sad.psi), sad.mu.l, GAMMA * sad.rz
  u, v = top(mag(lid["u"])), top(mag(lid["v"]))
  # |v| <= kap |w| + rv exp(-r t), |u| <= |w| + s |v|, |h'(u)| <= slope |u|
  r = -LAM2 - g * (1.0 + s)
  kap = g / (r + mu)
  slope = (C1 + pm(up(a * sad.ru)) * 3.0 - BETA * I(b1, b2)) / (LAM1 - GAMMA * I(0.0, b2) * ru)
  c = 1.0 + (1.0 + s) * kap
  square = c * c * size * size / mu + (1.0 + s) * (1.0 + s) * rv * rv / r  # integral of (|u| + |v|)^2
  m = slope * GAMMA * square
  e = iv_exp(0.0, m.h)
  # f = v - k(u) and its factor in the equation for z - h(u) are at most k1 |w| + k2 rv exp(-r t), f1 |w| + f2 rv exp(-r t)
  small, c12 = a * ru, C1 + C2 + slope * GAMMA * b2 * ru * ru
  k1, k2 = kap + small * (1.0 + s * kap), 1.0 + small * s
  f1, f2 = c12 * (1.0 + s * kap) + mag(C2) * k1, c12 * s + mag(C2) * k2
  # |z - h(u) - 5 exp(-BETA t)| <= n1 exp(-BETA t) + n0
  n0 = (e * k1 * f1 * size * size / (BETA + 2.0 * mu)).h
  n1 = ((e - 1.0) * sad.rz + e * (b2 * pt(u) * u + size * rv * (k1 * f2 + k2 * f1) / (r - BETA) + rv * rv * k2 * f2 / (2.0 * r - BETA))).h
  # the time is at least T since w grows by the factor exp(rho)
  rho, T, low = iv_log(*(sad.du / (pt(core.most) * 2.1 * INNER))).l, 0.0, 0.0
  for _ in range(5):
    T = ((rho + GAMMA * (1.0 - sad.Sv) * low) / (LAM1 + sad.H)).l
    low = ((1.0 - pt(decay(BETA.l, T))) * (sad.rz - n1) / BETA - pt(n0) * T).l
  assert T > core.T and low > 0.0
  y = up(sad.rz * decay(BETA.l, T))
  # at the wall |v| <= v0 + 5 v1 exp(-BETA T) and z <= z_top
  part = 1.0 + pm(up(n1 / sad.rz))
  v1 = (GAMMA * size * part / (r + mu - BETA)).h
  v0 = (GAMMA * size * (b2 * ru * ru + n0) / (r + mu) + rv * decay(r.l, T)).h
  z_top, v_top = (b2 * ru * ru + y * part + n0).h, up(v0 + up(v1 * y))
  W = pick(W, (W["z"].l <= z_top) & (W["v"].l <= v_top) & (W["v"].h >= -v_top))
  assert z_top < core.z_out and v_top < core.v_out and rectangle_covered(0.0, z_top, -v_top, v_top, W["z"], W["v"])
  Kz, Kv = span(W["D"][:, 0, 0]), span(W["D"][:, 0, 1])
  fall = BETA * sad.rz - (C1 * I(0.0, up(u * u)) + (C1 + C2) * pm(up(u * v)) + C2 * I(0.0, up(v * v)))
  udot = LAM1 * ru - GAMMA * I(0.0, z_top) * (ru + pm(v_top))
  pref = span(along(W["D"], pm(core.k1))[0]) * fall * core.du / udot
  assert Kz.l > 0.0 and pref.l > 0.0
  return NS(sad=sad, T=T, n0=n0, n1=n1, n2=(b2 * square).h, first=tip(), offset=Kz * pm(n0) + Kv * pm((v0 + small * ru).h),
    factor=Kz * part + Kv * pm(v1), fixed=RATE * (span(lid["t"]) + span(W["tau"])) + iv_log(*pref))

def gap_costs(G, X):
  """Bounds of the cost of the visits within 2.1 INNER of the cut that return to s1 in X; the upper one can be infinite"""
  sad = G.sad
  y = (X - G.first - G.offset) / (G.factor * sad.rz)  # exp(-BETA T)
  known = y.l > 1e-9
  T = -iv_log(np.where(known, y.l, 1e-9), np.maximum(y.h, 1e-9)) / BETA
  def cost(T):
    T = pt(np.maximum(T, G.T))
    Z = (1.0 - iv_exp(*(-BETA * T))) * (sad.rz + pm(G.n1)) / BETA + T * pm(G.n0) + I(0.0, G.n2)  # integral of z
    return G.fixed + T * (LAM1 + 11.0 + pm(up(sad.H + sad.B))) - GAMMA * (1.0 + pm(sad.Sv)) * Z + pm(sad.A)
  return I(cost(T.l).l, np.where(known, cost(T.h).h, np.inf))

def certificate(q, i, df, s1, J, D2, tau, gt, x1, y1):
  """what the later steps need of the boxes i"""
  return dict(pick({k: q[k] for k in ("s", "dt", "wing", "B0")}, i), s1=s1[i], gt=gt[i], df=df[i], J=J[i], D2=D2[i],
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

def curve_set(C, A, h):
  """Lohner set around the points (s, t)(xi), |xi| <= h, of a curve and its coefficients of the orders 1..p at all of them.
  C, A: the pairs s, t of coefficients (order, box) at xi = 0 and at all |xi| <= h"""
  p, B = len(A[0].l) - 1, len(h)
  def project(a, b, r):
    q = pt(np.ones(B))
    for k in range(1, p + 1):
      q, (u, v) = q * pm(h), st_to_xy(*[x[k] for x in (A if k == p else C)])
      r = r + (a * u + b * v) * (I(np.maximum(0.0, q.l), q.h) if k % 2 == 0 else q)
    return r
  L = lohner_box(ribbon_frame((C[1].mid()[1] / C[0].mid()[1]), B), *st_to_xy(C[0][0], C[1][0]), Z_SEC, project)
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

def curve_returns(C, A, h, n, m, side):
  """Returns of the points of a curve given as in curve_set. For the image (s, t), reflected to the strip, and the return
  time: enclosures (order, box) of their Taylor coefficients at xi = 0 in S[0], T[0], tau[0] and
  at all |xi| <= h in S[1], T[1], tau[1]. The orbits of the points xi = 0 are followed together with the boxes, with order m
  instead of n. side = -1, 1: first to the wall u = side/2 and then from there to the section; 0: directly"""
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
  start = [curve_set(C, A, h), curve_set(C, C, 0.0 * h)]
  for w in (-1, 1):
    j, c = np.flatnonzero(side == w), 0.5 * w
    if not len(j):
      continue
    turn = lambda q, X: np.where((q == 0) & (X.h[:, 2] < 15.0) & past(u_of(X), c, w < 0), 1, q)
    back = lambda z, v: stack([*uv_to_xy(ifull(len(z), c), v), z], axis=1)
    R = leg(j, *[sel(x, j) for x in start], c, w > 0, (height, v_of, u_of), back, 27.0, 1, turn, 2.5,
      leaving=True, careful=False, steps=500)
    k = np.flatnonzero(R.ok)
    if len(k):
      j, A = j[k], []
      for X in R.X[::-1]:
        X = X[:, k]
        a = box_uvz(pt(np.full(len(j), c)), v_of(X[0]), X[0][:, 2])
        A.append(a + lohner_matrix(a[1], X[1:].transpose(1, 2, 0)))
      store(j, last_leg(j, *A, 1, rising, 2.0, careful=False, steps=500), np.full(len(j), w), [x[:, k] for x in R.T])
  j = np.flatnonzero(side == 0)
  if len(j):
    A = [sel(x, j) for x in start]
    R = last_leg(j, *A, 2, full_turn, 4.0, starts_down(A[0]), steps=700)
    store(j, R, R.wing)
  return NS(ok=ok, wing=wing, S=S, T=T, tau=tau)
# ---- Two curves t = T_b(s): near them arrive the points that come from the left (b = 0) or from the right (b = 1) of the
# cut. They are Chebyshev sums in (s + 0.12)/9.54, with exactly these decimal numbers from a numerical fit; nothing is assumed
# of them, nor of CUT.
ARRIVAL = np.array([[
    2.311186294572, 3.067745161173, -0.79776632526, 0.250117112125, -0.090612597081, 0.036713217818, -0.016102649695,
    0.007461739873, -0.003594830792, 0.001790978601, -0.000912608858, 0.000475897234, -0.000251730348, 0.000135425562,
    -0.000073576145, 0.000040462297, -0.000022435868, 0.000012523826, -0.000007060969, 0.00000397134, -0.000002272397,
    0.000001274033, -0.000000739312, 0.00000040523, -0.000000238068, 0.000000122469, -0.000000072072, 0.000000031202,
    -0.000000017325, 0.000000003204, -0.000000000179, -0.000000003959, 0.000000004096, -0.000000004498, 0.000000004002,
    -0.000000003185, 0.000000002547, -0.00000000159, 0.000000000863, -0.000000000172, -0.000000000609], [
    2.311665739963, 3.068476746654, -0.797492166102, 0.250082598774, -0.090700167689, 0.036679363864, -0.0161043622,
    0.007461375805, -0.003597459979, 0.001789414232, -0.000913127349, 0.000475596924, -0.000251926818, 0.000135325366,
    -0.000073614346, 0.000040440268, -0.000022437995, 0.000012522935, -0.000007052676, 0.000003975215, -0.000002263224,
    0.000001277921, -0.000000731697, 0.000000407899, -0.000000232479, 0.000000123861, -0.000000068312, 0.0000000316,
    -0.000000015005, 0.000000002976, 0.000000001116, -0.000000004477, 0.000000004729, -0.000000005045, 0.000000004262,
    -0.000000003585, 0.000000002635, -0.00000000176, 0.000000000888, -0.000000000113, -0.000000000607]])
CUT = (0.05698501187319903, 0.05698662005017595)
INNER = 6e-9  # the cells leave out |s - CUT| < INNER

def arrival_curves():
  """The sums as polynomials in x around 62 points m, s = m + 5/32 x: enclosures of their coefficients (curve, point, order), from
  exact integers: z = (s + 0.12)/9.54 is (a + 125 x)/D there, and u, w run through D^n times the Chebyshev polynomials of z"""
  D, N, rows = 7632, ARRIVAL.shape[1], []
  digits = [[round(c * 10 ** 12) for c in row] for row in ARRIVAL.tolist()]
  for j in range(62):
    a, u, w, total = 250 * j - 7579, [1], [0], [[0] * N, [0] * N]
    for n in range(N):
      for t, row in zip(total, digits):
        for k, x in enumerate(u):
          t[k] += row[n] * D ** (N - n) * x
      y = [a * x for x in u] + [0]
      for k, x in enumerate(u):
        y[k + 1] += 125 * x
      u, w = [(2 if n else 1) * x - D * D * z for x, z in zip(y, w + [0, 0])], u
    rows.append([stack([ratio(x, 10 ** 12 * D ** N) for x in t]) for t in total])
  return NS(m=(10 * np.arange(62) - 307) / 32, w=5 / 32, C=stack([stack([r[b] for r in rows]) for b in (0, 1)]))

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

def make_cells(rib, P, lo, hi):
  """Cells that cover [lo, hi] on both curves b except |s - CUT[b]| < INNER. The ends of the core are ends of cells"""
  R = []
  for b, c in enumerate(CUT):
    for side, end in ((-1, lo), (1, hi)):
      a = np.r_[c + side * INNER, rib["s_gam"] + side * CORE, c + side * 0.02, end]
      a = a[(side * (a - c) > 0.99 * INNER) & (side * (end - a) >= 0.0)]
      a = a[np.argsort(np.abs(a - c))]
      for x, y in zip(a, a[1:]):
        u, v = abs(x - c), abs(y - c)
        n = max(1, math.ceil(math.log(v / u) / (0.04 if u < 0.0199 else 0.02)))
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
  return np.maximum(np.abs(Q["lo"] - rib["s_gam"]), np.abs(Q["hi"] - rib["s_gam"])) <= CORE

def cell_series(Q, P, p):
  """coefficients of the orders 0..p in xi of s and t on the curves, at xi = 0 and at all points of the cells"""
  R = []
  for E in (pt(np.ones(len(Q["d"]))), iv_exp(-Q["h"], Q["h"])):
    S = stack([Q["d"] * (E * _INV_FACT[k]) for k in range(p + 1)])
    S[0] = S[0] + Q["c"]
    R.append((S, curve_series(P, Q["b"], Q["piece"], S)))
  return R

def cell_returns(Q, P, p):
  """the cells, some of them halved, and the coefficients in xi of their images s, t and of the return time, see curve_returns"""
  done = []
  for _ in range(5):
    C, A = cell_series(Q, P, p)
    R = curve_returns(C, A, Q["h"], 11, 15, np.where(np.abs(Q["d"]) < 0.3, Q["side"], 0))
    ok = R.ok & (R.wing == Q["side"])
    done.append((pick(Q, ok), [[x[:, ok] for x in z] for z in (R.S, R.T, R.tau)]))
    if np.all(ok):
      break
    b, side, x, y = [Q[k][~ok] for k in ("b", "side", "near", "far")]
    z = 0.5 * (x + y)
    Q = cells_between(P, *[np.r_[u, v] for u, v in ((b, b), (side, side), (x, z), (z, y))])
  assert np.all(ok)
  Q = join([q for q, _ in done])
  o = np.lexsort((Q["lo"], Q["b"]))
  R = [[cat([d[1][i][j] for d in done], axis=1)[:, o] for j in (0, 1)] for i in range(3)]
  return pick(Q, o), NS(S=R[0], T=R[1], tau=R[2])
# ---- How far the images of the curves are from the curves, and tubes around them that contain all later returns.
RATE = ratio(41, 3)  # the cost of a visit is RATE (return time) + log|ds1/ds|

def sup_series(C, A, h, k=0):
  """bound for |xi| <= h of the function (k = 0) or its derivative (k = 1) with the coefficients C at 0 and A at all points"""
  p, s = len(C.l) - 1, 0.0
  for j in range(k, p + 1):
    s = up(s + up(up(math.perm(j, k) * mag((A if j == p else C)[j])) * up(h ** (j - k) * (1 + 1e-14))))
  return s

def image_distance(Q, P, R):
  """for the image (S, T) of each cell bounds of |T - T_i(S)| and of the difference of the slopes, i = 1 on the right of the cut"""
  i, j = (Q["side"] > 0).astype(int), near_point(P, R.S[1][0].mid())
  Z = [T - curve_series(P, i, j, S) for S, T in zip(R.S, R.T)]
  return sup_series(*Z, Q["h"]), up(sup_series(*Z, Q["h"], 1) / mig(R.S[1][1]))

def transfers(rib, q, near):
  """On the boxes q: bounds of the change of the image and of the cost when t or the slope m changes at fixed s. With
  T_i' - t0' and T_i'' - t0'' at most `near`: E = |t1_t - T_i' s1_t| (distance from the image curve per change of t), A =
  |s1_t|, K = change of the slope of the image minus T_i' per change of t, D = change of the slope per change of m, C = change
  of the cost per change of t, M = per change of m"""
  m, B, J = cone_slopes(poly(rib["dt"], q["s"]), TAN_U), q["B0"], q["J"]
  (a, b), (c, d) = in_basis(B, SP_X + m * ES_X, SP_Y + m * ES_Y), in_basis(B, ES_X, ES_Y)
  h0, h1 = [a * c * q["D2"][:, i, 0] + (a * d + b * c) * q["D2"][:, i, 1] + b * d * q["D2"][:, i, 2] for i in (0, 1)]
  x, y = along(J, m)
  low, u, v = mig(x), J[:, 0, 1], J[:, 1, 1]
  assert np.all(nonzero(x))
  slope, bend = grow(poly(rib["dt"], q["s1"]), near[0]), grow(poly(rib["ddt"], q["s1"]), near[1])
  return dict(E=mag(v - slope * u), A=mag(u), K=mag((h1 - y / x * h0) / x - bend * u), D=up(q["det"] / down(low * low)),
    C=mag(RATE * (q["gt"][:, 0] * c + q["gt"][:, 1] * d) + h0 / x), M=up(mag(u) / low))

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

TUBE = 1e-8  # half height of the boxes around the curves in the core

def inner_boxes(rib, P, Q, W, near):
  """For every cell in the core: what `transfers` needs of a box |t - T_b(s)| <= TUBE that covers it"""
  found = []
  for side in (-1, 1):
    c = np.flatnonzero(in_core(rib, Q) & (Q["side"] == side))
    s = I(Q["lo"][c], Q["hi"][c])
    m = s.mid()
    dt = curve_series(P, Q["b"][c], Q["piece"][c], pt(m)[None])[0] - poly(rib["t"], pt(m))
    ok, q = collar_to_wall(rib, 0, s, grow(dt, up(TUBE + up(near[0] * mag(s - m)))), Q["side"][c], 15)
    R = beyond_wall(rib, q, W)
    assert np.all(ok & R.ok)
    found.append(dict(cell=c, s=s, B0=q["B0"], s1=R.E["s1"], J=R.J, D2=R.D2, gt=R.gt,
      det=area_change(q["X"], R.E["x1"], R.E["y1"], R.tau)))
  return join(found)

def tubes(rib, core, P, Q, R, boxes, inner, near, rounds=12):
  """After `rounds` returns every point lies in one of the tubes |t - T_b(s)| <= rho, and its unstable direction has a slope within
  delta of T_b'. b tells whether the previous point was left (0) or right (1) of the cut. rho, delta: a value for each cell; over
  |s - CUT| < INNER that of the two neighbours, which is the same. Also bounds of the change of the cost in the tubes and of the
  shift kappa of s1, and the range of s"""
  n, central, S = len(Q["d"]), in_core(rib, Q), I(Q["lo"], Q["hi"])
  v = transfers(rib, boxes, near)
  V = {name: np.zeros(n) for name in v}
  assert bottom(boxes["s"].l) <= bottom(S.l) and top(boxes["s"].h) >= top(S.h)
  for k in np.flatnonzero(~central):
    i = (boxes["s"].h >= S.l[k]) & (boxes["s"].l <= S.h[k])
    for name in v:
      V[name][k] = np.max(v[name][i])
  for name, x in transfers(rib, inner, near).items():
    V[name][inner["cell"]] = x
  dist, turn = image_distance(Q, P, R)
  # everything in the strip and in the cones: |T_b - t0| from the middle of 16 parts of each cell
  e = np.linspace(0.0, 1.0, 17)
  x = S.l[:, None] + (S.h - S.l)[:, None] * 0.5 * (e[1:] + e[:-1])
  y = curve_series(P, Q["b"][:, None], Q["piece"][:, None], pt(x)[None])[0] - poly(rib["t"], pt(x))
  gap = up(np.max(mag(y), axis=1) + up(near[0] * up(S.h - S.l)) / 16)
  assert np.all(gap < rib["t_pad"])
  off, m = up(gap + rib["t_pad"]), mag(poly(rib["dt"], S))
  cone = up(up(up(TAN_U.h * up(1 + up(m * m))) / down(1 - up(m * TAN_U.h))) + near[0])
  rho, delta, side = off, cone, Q["side"] > 0
  inmost = np.array([np.flatnonzero((Q["b"] == b) & (side == w))[0 if w else -1] for b in (0, 1) for w in (False, True)])
  # returns are not below `first`: on a curve of the cone s decreases towards the return of the origin at the cut
  first, range_ = tip().l, [I(-np.inf, np.inf)] * 2
  for _ in range(rounds):
    kappa = up(V["A"] * rho)
    r, d = up(dist + up(V["E"] * rho)), up(turn + up(up(V["K"] * rho) + up(V["D"] * delta)))
    lost = central & (rho > TUBE)  # only the strip is known of their images
    J = where(lost, core.s1, grow(R.S[1][0], kappa))
    reach = I(first, min(core.s1.h, top(J.h[inmost])))  # images of |s - CUT| < INNER
    new, turned, last = np.zeros(n), np.zeros(n), range_
    range_ = []
    for b in (0, 1):
      o = np.flatnonzero(Q["b"] == b)  # the cells are in the order of s
      k = np.flatnonzero((side == b) & (Q["hi"] >= np.where(Q["b"] == 0, last[0].l, last[1].l))
        & (Q["lo"] <= np.where(Q["b"] == 0, last[0].h, last[1].h)))
      range_.append(hull(meet(span(J[k]), I(first, np.inf)), reach))
      assert range_[b].l > Q["lo"][o[0]] and range_[b].h < Q["hi"][o[-1]]
      a, z = np.searchsorted(Q["hi"][o], J.l[k], side="left"), np.searchsorted(Q["lo"][o], J.h[k], side="right") - 1
      x, y = ranges(a, np.maximum(a, z))
      x, y = k[x], o[y]
      np.maximum.at(new, y, np.where(lost[x], off[y], r[x]))
      np.maximum.at(turned, y, np.where(lost[x], cone[y], d[x]))
      y = o[(Q["lo"][o] <= reach.h) & (Q["hi"][o] >= reach.l)]
      new[y], turned[y] = off[y], cone[y]
      y = inmost[2 * b:2 * b + 2]
      new[y], turned[y] = np.max(new[y]), np.max(turned[y])
    rho, delta = np.minimum(rho, new), np.minimum(delta, turned)
  assert not np.any(lost) and not np.any(central & (rho > TUBE))
  return NS(rho=rho, delta=delta, kappa=up(V["A"] * rho), cost=up(up(V["C"] * rho) + up(V["M"] * delta)), range=range_, reach=reach)
# ---- Functions on the curves: on every cell a power series in x = (s - c - d)/d.
def srecip(g):
  """reciprocal of a power series, the order is the first axis"""
  R = [1.0 / g[0]]
  for k in range(1, len(g.l)):
    y = g[1] * R[k - 1]
    for j in range(2, k + 1):
      y = y + g[j] * R[k - j]
    R.append(-y / g[0])
  return stack(R)

def slog(g):
  """logarithm of a power series"""
  R, n = [iv_log(*g[0])], len(g.l)
  for k in range(1, n):
    y = g[k] * float(k)
    for j in range(1, k):
      y = y - R[j] * g[k - j] * float(j)
    R.append(y / (g[0] * float(k)))
  return stack(R)

def deriv(g):
  return stack([g[k] * float(k) for k in range(1, len(g.l))])

def in_x(f, E):
  """change of the variable from xi to x, exp(xi) = 1 + x: series at points with exp(xi) in E"""
  n = len(f.l)
  q = [izeros(f.l.shape[1:])]
  y = 1.0 / E
  for k in range(1, n):
    q.append(y * ratio((-1) ** (k + 1), k))
    y = y / E
  q, R = stack(q), f * 0.0
  for k in range(n - 1, -1, -1):
    R = smul(R, q)
    R[0] = R[0] + f[k]
  return R

# The cost of a visit is replaced by cost + u_a(s1) - u_b(s) for the tube b of the point and the side a of the cut on which it
# lies, which is the tube of the next point (s1, t1). Over many visits this changes the sum by a bounded amount only. The
# polynomials u in z = (s + 0.12)/9.54 were fitted such that the new cost changes little with s; nothing is assumed of them
SHIFT = np.array([[
    0.0, 2.437833, -10.57883, -1.386692, -3.127493, 0.9284203, -4.55026, -1.081614, 1.288925, 0.1836026, -8.43027], [
    0.0, 4.228059, -9.583325, -2.590123, -4.178579, 1.591691, -3.903606, -2.546198, 0.10016, 1.193823, -7.693173]])

def shift(b, S):
  """u_b at the power series S of s"""
  Z = S / 9.54
  Z[0] = (S[0] + 0.12) / 9.54
  return poly_series(pt(SHIFT[b]), Z)

class Curve:
  """The curve b: its cells in the order of s, and functions on them given by series in x with the last coefficient valid on
  the whole cell"""
  def __init__(self, Q, R, U, b):
    k = np.flatnonzero(Q["b"] == b)
    self.lo, self.hi, self.d, self.c, self.side = Q["lo"][k], Q["hi"][k], Q["d"][k], CUT[b], Q["side"][k]
    self.kappa, self.range = U.kappa[k], U.range[b]
    i = np.flatnonzero(self.side < 0)[-1]
    assert np.all(self.hi[:i] == self.lo[1:i + 1]) and np.all(self.hi[i + 1:-1] == self.lo[i + 2:])
    self.gap = I(self.hi[i], self.lo[i + 1])
    assert self.gap.l < self.c < self.gap.h
    h, W = Q["h"][k], {"S": [], "cost": [], "bend": []}
    for f, E in ((0, pt(np.ones(len(k)))), (1, iv_exp(-h, h))):
      S, t = in_x(R.S[f][:, k], E), R.tau[f][:, k]
      g = deriv(S)
      if f == 0:
        assert np.all(g[0].l > 0.0)
      c = in_x(t, E)[:-1] * RATE + slog(g)
      s = izeros(S.l.shape)
      s[0], s[1] = self.d * E + self.c, pt(self.d)
      c = c + (shift((self.side > 0).astype(int), S) - shift(b, s))[:-1]
      c[0] = c[0] - iv_log(*pt(np.abs(self.d)))
      r = srecip(g)[:-1]
      W["S"].append(S)
      W["cost"].append(c)
      W["bend"].append(smul(smul(smul(deriv(g), r), r), r) * -self.d)
    self.x = up(np.maximum(iv_exp(h, h).h - 1.0, 1.0 - iv_exp(-h, -h).l))
    self.f = {name: self.table(*w) for name, w in W.items()}
    f = self.f["cost"]
    s = stack([grow(R.S[1][0][k], self.kappa), pt(np.ones(len(k)))])
    # the cost at all points of the tube
    f.r[0] = up(up(f.r[0] + U.cost[k]) + up(mag(shift((self.side > 0).astype(int), s)[1]) * self.kappa))
    f = self.f["S"]
    rest = sum(m * (np.abs(f.a[m]) + f.r[m]) * self.x ** (m - 1) for m in range(2, len(f.a)))
    self.slope = down(down(f.a[1] - up(f.r[1] + rest * (1 + 1e-13))) / np.abs(self.d))  # smallest |dS/ds| on the cells
    assert np.all(self.slope > 0.0)

  def table(self, C, A):
    """middles a and radii r of the coefficients; bounds of the first and of the second derivative for |x| <= self.x"""
    C = cat([C[:-1], A[-1:]])
    a = C.mid()
    r, n = up(up(np.maximum(C.h - a, a - C.l)) + 1e-14 * np.abs(a)), len(a)
    b = [up(sum(math.perm(k, j) * np.abs(a[k]) * self.x ** (k - j) for k in range(j, n)) * (1 + 1e-13)) for j in (1, 2)]
    return NS(a=a, r=r, b1=b[0], b2=b[1])

  def on(self, name, j, l, h):
    """range on the part [l, h] of the cells j"""
    f, d = self.f[name], self.d[j]
    x, y = (l - self.c) / d - 1.0, (h - self.c) / d - 1.0
    m, r = 0.5 * (x + y), 0.5 * np.abs(y - x) * (1 + 1e-14) + 2e-15
    n, z = len(f.a), np.abs(m) + r
    p, q, e = f.a[n - 1][j], 0.0, f.r[n - 1][j]
    for k in range(n - 2, -1, -1):
      q = q * m + p
      p, e = p * m + f.a[k][j], e * z + f.r[k][j]
    e = (e + r * (np.abs(q) + 1e-14 * f.b1[j] + r * f.b2[j])) * (1 + 1e-13)
    return I(down(p - e), up(p + e))

  def met(self, X):
    """first and last cell that meet the intervals X; first > last if X lies in the gap at the cut"""
    return np.searchsorted(self.hi, X.l, side="left"), np.searchsorted(self.lo, X.h, side="right") - 1

  def over(self, name, X):
    """range on the intervals X without the gap at the cut"""
    a, z = self.met(X)
    R, k = nothing(len(X.l)), np.flatnonzero(a == z)
    R[k] = self.on(name, a[k], np.maximum(X.l[k], self.lo[a[k]]), np.minimum(X.h[k], self.hi[a[k]]))
    k = np.flatnonzero(a < z)
    if len(k):
      i, j = ranges(a[k], z[k])
      i = k[i]
      Y = self.on(name, j, np.maximum(X.l[i], self.lo[j]), np.minimum(X.h[i], self.hi[j]))
      cover(R, i, Y)
    return R

def shrink_ranges(curves, reach):
  """the ranges of s in the tubes from the returns of the part that is in use; reach: returns of the gap"""
  for _ in range(6):
    new = [reach, reach]
    for C in curves:
      j = np.flatnonzero((C.hi >= C.range.l) & (C.lo <= C.range.h))
      S = grow(C.on("S", j, np.maximum(C.lo[j], C.range.l), np.minimum(C.hi[j], C.range.h)), C.kappa[j])
      new = [hull(new[i], span(S[(C.side[j] > 0) == (i == 1)])) for i in (0, 1)]
    for b in (0, 1):
      curves[b].range = I(max(reach.l, new[b].l), new[b].h)
# ---- The graph of words. A word lists the sides (0 left, 1 right) on which a point X, P(X), P(P(X)), ... will be.
LEVELS, FROM, TO = 2048, -10, 10  # panels between the levels v = j/LEVELS, FROM <= v <= TO

def inverse(C, i):
  """Where can a point of the tube around the curve C be, on the side i of the cut, if its return is at s = v? Tables of a lower
  and of an upper bound: rows (c0, c1, c2) for c0 + f (c1 - (1 - f) c2), f = position of v between two levels.
  In the comments p = s for i = 1, p = -s for i = 0, so that S increases with p"""
  k = np.flatnonzero((C.side > 0) == (i == 1))[::1 if i else -1]  # cells from the cut outward
  def signed(X):
    return X if i else -X
  E = signed(I(C.lo[k], C.hi[k]))
  U, V = [C.on("S", k, x, x) for x in ((C.lo[k], C.hi[k]) if i else (C.hi[k], C.lo[k]))]  # at the near and at the far ends
  length = down(V.l - U.h)
  assert np.all(np.diff(U.l) > 0) and np.all(np.diff(V.h) > 0)
  # the solutions of S = y in a cell are within |S(s) - y|/min S' of any point s of the cell
  y = np.arange(FROM * LEVELS, TO * LEVELS + 1) / LEVELS
  known = np.flatnonzero((y > up(U.h[0] + C.kappa[k[0]])) & (y < V.l[-1]))  # no return from the gap is that far
  first, last = known[0], known[-1]
  m, j = ranges(np.searchsorted(V.h, y[known], side="left"), np.searchsorted(U.l, y[known], side="right") - 1)
  m, c, a = known[m], k[j], C.f["S"].a
  x = np.zeros(len(c))
  for _ in range(6):
    x -= (sum(a[n][c] * x ** n for n in range(len(a))) - y[m]) / sum(n * a[n][c] * x ** (n - 1) for n in range(1, len(a)))
    x = np.clip(x, -C.x[c], C.x[c])
  s = np.clip(C.c + C.d[c] * (1.0 + x), C.lo[c], C.hi[c])
  X = signed(meet(grow(pt(s), up(mag(C.on("S", c, s, s) - y[m]) / C.slope[c])), I(C.lo[c], C.hi[c])))
  A, B = N = nothing(len(y))
  cover(N, m, X)
  assert np.all(A[known] <= B[known])
  gap = signed(C.gap)
  A[:first], B[:first], A[last + 1:], B[last + 1:] = gap.l, B[first], A[last], E.h[-1]
  H = I(A[:-1], B[1:])  # all solutions for v on a panel
  # a point p of a cell returns to S(p) + e, |e| <= kappa, so it is at most kappa/min S' from the solution, in the same cell or
  # in one of the next two
  two = down(length[1:] + length[:-1])
  assert np.all(C.kappa[k[2:]] < two[:-1]) and np.all(C.kappa[k[:-2]] < two[1:])
  a, z = np.searchsorted(E.h, H.l, side="left"), np.searchsorted(E.l, H.h, side="right") - 1
  m, j = ranges(np.maximum(a - 2, 0), np.minimum(z + 2, len(k) - 1))
  shift, slope = np.zeros(len(H.l)), np.full(len(H.l), np.inf)
  np.maximum.at(shift, m, C.kappa[k[j]])
  np.minimum.at(slope, m, C.slope[k[j]])
  shift = up(up(shift / slope) + 2.0 ** -48 * mag(H))  # with the rounding errors in `solve`
  low = np.stack([np.where(H.l > gap.l, down(H.l - shift), gap.l), 0.0 * shift, 0.0 * shift], axis=1)
  # a return below all those of the cells comes from the gap
  high = np.stack([np.where(y[1:] < bottom(down(U.l - C.kappa[k])), gap.h, up(H.h + shift)), 0.0 * shift, 0.0 * shift], axis=1)
  # between two known levels: linear interpolation minus f (1 - f)/(2 LEVELS^2) times the second derivative of the inverse
  g = np.arange(first, last)
  bend = signed(C.over("bend", signed(H[g])))
  for T, N, sign, e in ((low, A, -1, bend.h), (high, B, 1, bend.l)):
    T[g] = np.stack([N[g] + sign * up(shift[g] + 2.0 ** -50), N[g + 1] - N[g], e / (2 * LEVELS ** 2)], axis=1)
  return (low, high) if i else (-high, -low)

def solve(T, v):
  if len(v) > 1 << 17:
    return np.concatenate([solve(T, v[i:i + (1 << 17)]) for i in range(0, len(v), 1 << 17)])
  w = v * LEVELS
  j = np.floor(w)
  f = w - j  # exact
  c = T[j.astype(np.int64) - FROM * LEVELS]
  return c[:, 0] + f * (c[:, 1] - (1.0 - f) * c[:, 2])

BITS = 54  # longest word

class Words:
  """A set of words such that every sequence begins with exactly one of them, and that contains with a word also words that
  begin with, or are equal to, this word without its first letter. The word i of n[i] letters is the interval
  [left[i], left[i + 1]] of the integers with BITS bits. For the points of the tube b that will follow the word i: X[b][i] contains
  their s, none[b][i]: there are no such points. T: tables of `inverse`"""
  def __init__(self, curves, T, left, n):
    self.T, self.G, self.gap = T, [C.range for C in curves], [C.gap for C in curves]
    self.left, self.n, self.m = left, n, len(n)
    assert left[0] == 0 and left[-1] == 1 << BITS and np.array_equal(np.diff(left), 1 << (BITS - n))
    # the 2 m longer words (0 or 1) + word in the order of their left ends, cuts: where the words begin among them
    x = np.r_[left[:-1], left[:-1] + left[-1]]
    self.cuts = np.r_[np.searchsorted(x, left[:-1] * 2), len(x)]
    assert np.array_equal(x[self.cuts[:-1]], left[:-1] * 2) and np.all(np.diff(self.cuts) > 0)
    self.row = np.repeat(np.arange(self.m), np.diff(self.cuts))
    self.X, self.none = self.points(left[:-1] >> (BITS - n), n)
    # the words with points near or in the gap, and where these points return to: s1 for the word without its first letter
    self.near = k = np.flatnonzero(np.any([~e & (X.l <= g.h) & (X.h >= g.l) for X, e, g in zip(self.X, self.none, self.gap)], axis=0))
    word, side = left[k] >> (BITS - n[k]), left[k] >> (BITS - 1)
    S, _ = self.points(word - (side << (n[k] - 1)), n[k] - 1)
    self.back = where(side == 1, S[1], S[0])

  def before(self, b, X, i):
    """the points of the tube b on the side i whose returns lie in X"""
    low, high = self.T[b][i]
    return I(solve(low, X.l if i else X.h), solve(high, X.h if i else X.l))

  def prepend(self, X, none, bit):
    """X, none for the tubes 0, 1 and some words -> the same for the words bit + word"""
    R = [I(np.empty(len(bit)), np.empty(len(bit))) for _ in (0, 1)]
    N = [np.where(bit == 1, none[1], none[0]) for _ in (0, 1)]
    for i in (0, 1):
      k = np.flatnonzero(bit == i)
      Y = X[i][k]
      for b in (0, 1):
        R[b][k] = self.before(b, Y, i)
    for b in (0, 1):
      R[b] = meet(R[b], self.G[b])
      N[b] |= R[b].l > R[b].h
      R[b] = where(N[b], self.G[b], R[b])  # any levels, not used
    return R, N

  def points(self, word, n):
    """X and none for words given by the number of their letters and the integer with these binary digits"""
    d = min(18, int(np.min(n)))
    X, none = [g[None] for g in self.G], [np.zeros(1, dtype=bool)] * 2
    for _ in range(d):
      k = len(none[0])
      X, none = self.prepend([cat([x, x]) for x in X], [np.r_[e, e] for e in none], np.repeat((0, 1), k))
    R, N = [I(np.empty(len(n)), np.empty(len(n))) for _ in (0, 1)], [np.empty(len(n), dtype=bool) for _ in (0, 1)]
    for size in np.unique(n):
      group = np.flatnonzero(n == size)
      for a in range(0, len(group), 1 << 18):
        i = group[a:a + (1 << 18)]
        k = word[i] % 2 ** d
        Y, e = [x[k] for x in X], [y[k] for y in none]
        for j in range(d, size):
          Y, e = self.prepend(Y, e, (word[i] >> j) & 1)
        for b in (0, 1):
          R[b][i], N[b][i] = Y[b], e[b]
    return R, N

  def crossings(self, first):
    """cross[b][i m + w]: every curve in the tube b that spans the word v, the beginning of the longer word i w, has a part whose
    return spans w. A curve in the tube b spans v if its s go through X[b][v]. This interval must be on one side of the gap, or
    contain the gap: then the curve meets the cut and its return begins in `first`, the return of the origin. For words near
    the gap the cost is known only of the points that return to `back`"""
    m, right, good = self.m, 2 * self.left[:-1] >= self.left[-1], []
    known = I(np.full(m, -np.inf), np.full(m, np.inf))
    known[self.near] = self.back
    for X, none, gap in zip(self.X, self.none, self.gap):
      good.append(~none & (np.where(right, X.l > gap.h, X.h < gap.l) | (X.l <= gap.l) & (X.h >= gap.h)))
    cross = [np.empty(2 * m, dtype=bool) for _ in (0, 1)]
    for i in (0, 1):
      for a in range(0, m, 1 << 18):
        w = np.arange(a, min(a + (1 << 18), m))
        v = self.row[w + i * m]
        for b in (0, 1):
          Z = self.before(b, self.X[i][w], i)
          cross[b][w + i * m] = (good[b][v] & good[i][w] & (self.X[i].l[w] > first.h) & (self.X[b].l[v] <= Z.l) & (self.X[b].h[v] >= Z.h)
            & (known.l[v] <= self.X[i].l[w]) & (known.h[v] >= self.X[i].h[w]))
    return cross

NEVER, LOST = 1000.0, 2000.0  # LOST: upper bound of a cost that cannot become finite for longer words either

def word_costs(W, curves, gap):
  """bounds of the cost of the visits to the word w after a visit on the side i, for all longer words i w. NEVER: there are no
  visits; upper bounds not below NEVER are not used as such. gap: see `gap_passage`"""
  S, side, R = W.back, 2 * W.left[W.near] >= W.left[-1], []
  c, end = gap_costs(gap, S), gap_costs(gap, pt(S.h)).h
  c = I(c.l, np.where(np.isfinite(c.h), c.h, np.where(np.isfinite(end), NEVER, LOST)))
  c = c + where(side, *[shift(np.array([b]), S[None])[0] for b in (1, 0)])
  for i, C in enumerate(curves):
    V = ifull(W.m, NEVER)
    for a in range(0, W.m, 1 << 18):
      k = a + np.flatnonzero(~W.none[i][a:a + (1 << 18)])
      V[k] = C.over("cost", W.X[i][k])
    j = np.flatnonzero(~W.none[i][W.near] & (W.X[i].l[W.near] <= C.gap.h) & (W.X[i].h[W.near] >= C.gap.l))
    k = W.near[j]
    X, y = W.X[i][k], c[j] - shift(np.array([i]), C.gap[None][None])[0]
    V[k] = where((X.l >= C.gap.l) & (X.h <= C.gap.h), y, hull(V[k], y))
    assert np.min(V.l) > 0 and np.all(V.l <= V.h)
    R.append(V)
  return cat(R)

def choose_words(curves, T, gap, goals):
  """Words such that the share of the total weight that visits them times the uncertainty of the cost is about goals[-1] for each.
  Nothing is assumed of the result"""
  n = np.full(1 << 14, 14)
  r = l = np.ones((2, len(n)))  # for a visit to a word after a visit on the side 0 or 1
  for goal in goals:
    W = Words(curves, T, np.r_[0, np.cumsum(1 << (BITS - n))], n)
    m, row, c, cross = W.m, W.row, word_costs(W, curves, gap), W.crossings(gap.first)
    M = np.where(c.l < NEVER - 100, np.exp(-0.062716 * np.where(c.h < NEVER - 100, c.mid(), c.l)), 0.0)
    for _ in range(12):
      y = (l[0] + l[1])[row] * M
      l = y.reshape(2, m)
      y = np.add.reduceat(M * r.reshape(-1), W.cuts[:-1])
      r = np.stack([y, y]) * ~np.stack(W.none)
      r, l = r / r.max(), l / l.max()
    q = M * r.reshape(-1)
    p = [l[b][row] * q for b in (0, 1)]
    total = np.sum(p)
    # the edges to words at the return of the origin and those with infinite cost are lost in any case
    wide = np.where(c.h < NEVER - 100, c.h - c.l, np.where(c.h < LOST - 100, 16.0, 0.0))
    end = np.concatenate([X.h < gap.first.h + 0.001 for X in W.X])
    for b in (0, 1):
      p[b] *= np.where(cross[b], wide, np.where(end | (c.h > LOST - 100), 0.0, 16.0))
    e = np.sum(p, axis=0).reshape(2, m).sum(axis=0) / total
    more = np.minimum(np.clip(np.rint(0.5 * np.log2(e / goal + 1e-300)), 0, 3).astype(int), BITS - n)
    new = n + more
    while True:  # words without their first letter are at most one shorter
      y = np.maximum(new[row[:m]], new[row[m:]]) - 1
      if np.all(y <= new):
        break
      new = np.maximum(new, y)
    k = 1 << (new - n)
    n, r, l = np.repeat(new, k), np.repeat(r / k, k, axis=1), np.repeat(l, k, axis=1)
  return np.r_[0, np.cumsum(1 << (BITS - n))], n, r
# ---- The two matrix tests. A row belongs to a word v, its entries to the longer words i w that begin with v.
def witness(cost, cross, cuts, v, steps):
  """Approximate eigenvector v and the exponent alpha at which the spectral radius is 1; nothing is assumed of them. Upper bound,
  cross = None: v[w] for the words. Lower bound: v[b][w] for the words after a visit on the side b"""
  m, alpha = len(cuts) - 1, 0.062716
  for n in steps:
    weights = np.exp(-alpha * cost)
    for _ in range(n):
      if cross is None:
        v = np.add.reduceat((weights.reshape(2, m) * v).reshape(-1), cuts[:-1])
      else:
        y = weights * v.reshape(-1)
        v = np.stack([np.add.reduceat(y * c, cuts[:-1]) for c in cross])
      k = v.max()
      v /= k
    alpha += np.log(k) / 11.0
  assert np.all(np.isfinite(v)) and np.all(v >= 0.0) and v.max() == 1.0
  return v, alpha

GRID = 10 ** 11

def exponent(cost, v, alpha, cross, cuts):
  """An integer k near GRID alpha for which the sums of exp(-k/GRID cost) v over the rows are strictly below v (upper bound), or
  strictly above v wherever v > 0, using the entries marked in cross only (lower bound)"""
  upper, m, size = cross is None, len(cuts) - 1, int(np.max(np.diff(cuts)))
  rnd, sign = (up, 1) if upper else (down, -1)
  assert len(cost) == 2 * m and size <= 2 ** 20 and (np.all(v > 0.0) or not upper)
  slack = 1.0 + sign * size * 2.0 ** -52  # for the rounding errors of a sum of at most `size` positive terms
  rows, target = ([(1.0, v)], np.r_[v, v]) if upper else ([(cross[b], v[b]) for b in (0, 1)], v.reshape(-1))
  def holds(k):
    q = ratio(k, GRID)
    for a in range(0, m, 1 << 16):
      b = min(m, a + (1 << 16))
      i = slice(cuts[a], cuts[b])
      y = rnd(-(q.l if upper else q.h) * cost[i])
      y = iv_exp(y, y)
      terms = rnd((y.h if upper else y.l) * target[i])
      for c, x in rows:
        total = np.add.reduceat(terms if upper else terms * c[i], cuts[a:b] - cuts[a]) * slack
        if not np.all(total < x[a:b] if upper else (x[a:b] == 0) | (total > x[a:b])):
          return False
    return True
  start = math.ceil(alpha * GRID) if upper else math.floor(alpha * GRID)
  for pad in (3, 10, 30, 100, 300, 1000, 3000, 10000, 100000):
    k = start + sign * pad
    if 0 < k < GRID and holds(k):
      return k
  raise ArithmeticError("no strict inequality")
# ---- The whole computation.
def spanning_length(W, curves, core, boxes, v):
  """h such that every curve at least h long in one of the tubes spans a word with v > 0. Shorter curves in the strip grow by
  returns, also if they meet the cut (in the core) and go on with the longer one of their two parts. Lengths are measured in s"""
  h = 0.0
  for X, C, x in zip(W.X, curves, v):
    k = np.flatnonzero(x > 0.0)
    k = k[np.argsort(X.h[k])]
    h = max(h, top(up(np.r_[X.h[k], C.range.h] - np.maximum.accumulate(np.r_[C.range.l, X.l[k]]))))
  s, df = boxes["s"], boxes["df"].l
  near = (s.h >= core.s.l[0] - 1.01 * h) & (s.l <= core.s.h[-1] + 1.01 * h)
  assert min(core.df, np.min(df[near])) > 2.01 and np.min(df) > 1.0003
  return h

def dimension(curves, core, wall, boxes, goal, say):
  """integers k0 < k1 with 2 + k0/GRID <= dimension <= 2 + k1/GRID. goal: share of the weight times uncertainty of the cost
  that is aimed at for each word"""
  T = [[inverse(C, i) for i in (0, 1)] for C in curves]
  gap = gap_passage(core, wall)
  left, n, r = choose_words(curves, T, gap, [1e-8] * 12 + [goal * 4.0 ** k for k in range(8, -1, -1)])
  W = Words(curves, T, left, n)
  low, high = word_costs(W, curves, gap)
  say(W.m, "words of", np.min(n), "to", np.max(n), "letters")
  cross = [x & (high < NEVER) for x in W.crossings(gap.first)]
  del W.row, W.left, W.n, left, n
  k1 = exponent(low, *witness(low, None, W.cuts, r[0] + r[1], (30, 60, 60)), None, W.cuts)
  say("upper bound", k1)
  del low
  v, alpha = witness(high, cross, W.cuts, r, (30, 60, 60))
  del r
  k0 = exponent(high, v, alpha, cross, W.cuts)
  say("lower bound", k0, "from", np.sum(v > 0.0), "states; spanning length", spanning_length(W, curves, core, boxes, v))
  assert 0 < k0 < k1 < GRID
  return k0, k1

def main():
  if not __debug__:
    raise RuntimeError("the assertions are part of the proof")
  np.seterr(over="raise")
  start = time.time()
  def say(*what):
    print(f"{time.time() - start:.0f} s:", *what, file=sys.stderr, flush=True)
  rib = make_ribbon()
  core = core_entry(rib, saddle_cylinder())
  boxes, wall = collar(rib, core)
  say("collar")
  boxes = join([boxes, bulk(rib)])
  say(len(boxes["s"]), "boxes of the strip")
  P = arrival_curves()
  near = near_strip(rib, P)
  Q, R = cell_returns(make_cells(rib, P, -9.67, 9.42), P, 6)
  say(len(Q["d"]), "cells on the curves")
  U = tubes(rib, core, P, Q, R, boxes, inner_boxes(rib, P, Q, wall, near), near)
  curves = [Curve(Q, R, U, b) for b in (0, 1)]
  shrink_ranges(curves, U.reach)
  say("tubes")
  k = dimension(curves, core, wall, boxes, 7e-14, say)
  print(json.dumps(dict(interval=[f"2.{x:011d}" for x in k])))

if __name__ == "__main__":
  main()
