#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Two-sided bounds of the largest Lyapunov exponent of the Lorenz system (10, 28, 8/3).

The mathematics is that of rongou, lefttosolve2/open-math-agents PR 297962; see README.md for the derivation.
The program encloses the return map of a thin strip in the section z = 27 with two derivatives (interval Taylor steps
on Lohner sets, a separate treatment of the origin), projects it along the stable direction to a map f of an interval,
and bounds the integrals of log|f'| and of the return time over all invariant measures by a dual problem on 64000 cells.
No stored results are used; every assertion is part of the proof.

This version: the fibers of the preimage tests cover only what is left of a residual at their distance from its anchor,
for each sign separately (`band`), and are integrated with Taylor order 14 instead of 12. The use of the sign with a reach
of 0.017 + 16 r, and a higher order (13), are due to lee-pedri, lefttosolve2/open-math-agents PR 337468; the decrease within
the reach is new. No code was taken from there.

Before that the file was rewritten by detochenko from its older version (commit 2d15e71679f21c814d6d3b1f58d00a766fdbe834):
intervals are objects with operators instead of pairs of arrays, one routine follows boxes to a surface for all maps
of the flow, and code that never ran or whose result was not used is gone. That step changed no enclosure, subdivision,
batch, check or resulting floating-point number.

The older version was modified by detochenko from rongou, PR 297962, commit 803bc03df950e01fb8b1f76c99aa6b3944915b91, under
Apache-2.0: 32000 instead of 24000 source cells, larger batches (8192 fibers, 2000 bulk boxes, 5000 centers; batch
sizes matter slightly because `picard` keeps tightening every box of a batch until the whole batch is verified), and
Cauchy products formed for all j of one order at once.

Modified by rongou from 7fff-zip, lefttosolve2/open-math-agents PR 295020, Git blob
043608ce89589aafc637f259ab76df86f03291fe, under Apache-2.0. Changes include arrival slopes, transverse Taylor bounds,
a collar overlap, signed and convex inverse estimates, a mesh of direct return times and local log primitives on two
scales.

Modified from jaykobdetar, lefttosolve2/open-math-agents PR 266324, Git blob f310323d52195f444855e1b13b2b5bd744847289,
under Apache-2.0. New contributions include tapered inverse tests for return images, piecewise signed variation charges
for h'-c h, dyadic area bounds, and localized two-sided transit estimates.

Adapted from the flow verifier by skippyssk in lefttosolve2/open-math-agents PR 239302, Git blob
e6757618e46ae52a707bf95eae8d08655d756dec. Changes include crossing guards, fixed ribbon data, interval and derivative
checks, time gradients, and replacement of the original Ulam calculation with a mass potential, a variation weight and
an integrated log estimate.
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

  def acc(self, p):
    """self += p in place"""
    for x, y, sign in ((self.l, p.l, -1), (self.h, p.h, 1)):
      x += y
      _shift(x, sign)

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

def taylor(X, n, M0=None, H0=None):
  """Taylor coefficients 0..n in time of the flow from X, of its derivative from M0 and of its second derivative
  from H0: a list with one to three members. Products over j are formed at once and added in the order of j."""
  B = len(X)
  def table(*s):
    ax = len(s)
    return izeros((n + 1,) + s + (B,)).transpose(0, ax + 1, *range(1, ax + 1))
  C = table(3)
  C[0] = X
  res = [C]
  if M0 is not None:
    M = table(3, M0.l.shape[-1])
    M[0] = M0
    res.append(M)
  if H0 is not None:
    H = table(3, 3)
    H[0] = H0
    res.append(H)
  for k in range(n):
    inv = _INV[k + 1]
    s = izeros((B, 2), order="F")
    P = C[:k + 1, :, :1] * C[k::-1, :, 1:]
    for j in range(k + 1):
      s.acc(P[j])
    x, y, z = C[k, :, 0], C[k, :, 1], C[k, :, 2]
    C[k + 1, :, 0] = scale(SIGMA, y - x) * inv
    C[k + 1, :, 1] = (scale(RHO, x) - y - s[:, 1]) * inv
    C[k + 1, :, 2] = (s[:, 0] - BETA * z) * inv
  for D in res[1:]:
    for k in range(n):
      inv = _INV[k + 1]
      terms = [C[:k + 1, :, :1, None] * D[k::-1, :, 1:, :], C[:k + 1, :, 1:, None] * D[k::-1, :, :1, :]]
      if D is not M:
        a, b = M[:k + 1][:, :, :, _PA], M[k::-1][:, :, :, _PB]
        terms += [a[:, :, :1, :] * b[:, :, 1:, :], a[:, :, 1:, :] * b[:, :, :1, :]]
      s = izeros((2, D.l.shape[-1], B)).transpose(2, 0, 1)
      for j in range(k + 1):
        for P in terms:
          s.acc(P[j])
      x, y, z = D[k, :, 0, :], D[k, :, 1, :], D[k, :, 2, :]
      D[k + 1, :, 0, :] = scale(SIGMA, y - x) * inv
      D[k + 1, :, 1, :] = (scale(RHO, x) - y - s[:, 1]) * inv
      D[k + 1, :, 2, :] = (s[:, 0] - BETA * z) * inv
  return res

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

def step(s, h, n, var=True):
  """one Taylor step of order n and size h (per box): new x, Q, r in .s, derivative .DPhi (only if var), tube .Y"""
  x, Q, r = s[:3]
  h = np.broadcast_to(np.asarray(h, dtype=np.float64), (len(x),))
  X = hull0(s)
  Y, ok = tube_state(X, h)
  st = NS(ok=ok, Y=Y)
  if not np.any(ok):
    return st
  c = horner(taylor(pt(x), n)[0], h[:, None], n)
  x1 = c.mid()
  J = horner(taylor(X, n, pt(np.eye(3)[None, :, :]))[1], h[:, None, None], n)
  p = pt(h)
  for _ in range(n):
    p = p * h
  st.p = p[:, None, None]
  if var:
    st.Mt, okv = tube_first(Y, h)
    CY, MY = taylor(Y, n + 1, st.Mt)
    st.DPhi = J + st.p * MY[n + 1]
    ok = ok & okv & np.all(fin(st.DPhi), axis=(1, 2))
  else:
    CY, = taylor(Y, n + 1)
  err = (c - x1) + p[:, None] * CY[n + 1]
  JQ = matmul(J, Q)
  Q1 = new_frame(JQ.mid(), 0.5 * (r.h - r.l))
  st.Qi, okq = frame_inverse(Q1)
  r1 = matvec(matmul(st.Qi, JQ), r) + matvec(st.Qi, err)
  st.s = [x1, Q1, r1]
  st.ok = ok & okq & np.all(fin(r1), axis=1) & np.all(np.isfinite(x1), axis=1)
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
  G = horner(taylor(hull0(s), n, Mh, 0.0)[2], h[:, None, None], n) + st.p * taylor(st.Y, n + 1, Mt, Ht)[2][n + 1]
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
  for _ in range(6):
    if not np.any(L.ok):
      return L
    t = np.where(L.ok, L.dt.mid(), 0.0)
    b = step(s, t, n, False)
    L.ok = L.ok & b.ok
    if not np.any(L.ok):
      return L
    L.dt = meet(L.dt, t - (g(hull_of(b.s)) - c) / speed)
    L.ok &= L.dt.l <= L.dt.h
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
          steps=350, least=1e-4, twin=None, tighten=None):
  """Follow the boxes of the Lohner set s, with order n and steps halved on failure, until hit(run, set, step, boxes)
  gives their crossing of g = c. A box looks for the crossing once turn(phase, X) has brought its phase to `last`.
  careful: a step that may cross before this is noticed is refused. leaving: the path starts on the section and
  must not meet it again. twin: a second set, for the box centers, used by tighten to improve the first."""
  B = len(s[0])
  s = [a.copy() for a in s]
  alive = np.ones(B, dtype=bool) if alive is None else alive.copy()
  R = NS(ok=np.zeros(B, dtype=bool), t=izeros(B), h=np.full(B, 0.015625), wing=np.zeros(B, dtype=np.int8))
  clean, before, zmin, phase = np.ones(B, dtype=bool), np.full(B, 27.0), np.full(B, Z_SEC), np.zeros(B, dtype=np.int8)
  move = {3: lambda *a: step(*a, False), 5: step, 7: step2}[len(s)]
  def halve(i, least=1e-4):
    R.h[i] *= 0.5
    alive[i] &= R.h[i] >= least
  R.out = [nans((B,) + sh) for sh in shapes]
  for _ in range(steps):
    a = np.flatnonzero(alive & ~R.ok & (R.t.h < tmax))
    if len(a) == 0:
      break
    st = move(sel(s, a), R.h[a], n)
    ok = st.ok
    if twin:
      tw = step1(sel(twin, a), R.h[a], n)
      ok = ok & tw.ok
    halve(a[~ok], least)
    if not np.any(ok):
      continue
    i, new, Y = a[ok], sel(st.s, ok), st.Y[ok]
    if len(s) == 5:
      new += push(s[3][i], s[1][i], s[4][i], NS(DPhi=st.DPhi[ok], Qi=st.Qi[ok]))
    if twin:
      tw = sel(tw.s, ok)
      tighten(new, tw, st.Qi[ok], i)
    X = hull_of(new)
    v, ready = g(X), phase[i] == last
    cross = ready & past(v, c, up_)
    touch = ready & (v.l <= c) & (v.h >= c)
    for m, f in ((cross, 1.0), (touch, 2.0)):
      if np.any(m):
        j = i[m]
        L = hit(R, sel(s, j), np.minimum(R.h[j] * f, 0.03125), j)
        k = j[L.ok]
        if len(k):
          R.ok[k] = L.valid[L.ok] if hasattr(L, "valid") else True
          for A, w in zip(R.out, L.out):
            A[k] = w[L.ok]
        wide = getattr(L, "wide", None)
        if wide is None:
          wide = np.zeros(len(j), dtype=bool)
        alive[j[~L.ok & wide]] = False
        halve(j[~L.ok & ~wide])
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

def s_hat(s, t, rib):
  """the coordinate s - p(s) (t - t0(s)), constant along the stable direction to first order"""
  return s - poly(rib["p"], s) * (t - poly(rib["t"], s))

def s_hat_gradient(s, dt, rib):
  p = poly(rib["p"], s)
  return 1.0 - poly(rib["dp"], s) * dt + p * poly(rib["dt"], s), -p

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

def return_state(s, n, tmax, rib=None):
  """return without derivatives; with rib also the coordinate s_hat of the image, folded by the symmetry"""
  def hit(R, s, h, j):
    L = cross_section(s, R.t[j], h, n)
    L.ok = L.ok & (R.wing[j] != 0)
    if rib is None or not np.any(L.ok):
      return L
    ok = L.ok
    flip = lambda a: where(R.wing[j][ok] < 0, -a, a)
    s1, t1 = xy_to_st(flip(L.out[0][ok]), flip(L.out[1][ok]))
    r = t1 - poly(rib["t"], s1)
    L.valid = np.zeros(len(j), dtype=bool)
    L.valid[ok] = (r.l > -1.0) & (r.h < 1.0) & (s1.l >= rib["s_min"]) & (s1.h <= rib["s_max"])
    cs, ct = xy_to_st(flip(L.center[0][ok]), flip(L.center[1][ok]))
    s1, t1 = hull(s1, cs), hull(t1, ct)
    a, b = s_hat_gradient(s1, t1 - poly(rib["t"], s1), rib)
    g = flip(a * SP_X + b * ES_X)[:, None] * L.P[0][ok] + flip(a * SP_Y + b * ES_Y)[:, None] * L.P[1][ok]
    direct = s_hat(s1, t1, rib)
    best = meet(s_hat(cs, ct, rib) + dot(g, L.s[2][ok]), direct)
    L.out.append(nans(len(j)))
    L.out[3][ok] = where(best.l <= best.h, best, direct)
    return L
  R = carry(s, n, hit, [()] * 4, 2, full_turn, tmax, starts_down(s), steps=400)
  return dict(ok=R.ok, x1=R.out[0], y1=R.out[1], sh1=R.out[3], tau=R.out[2], wing=R.wing)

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
    twin=twin, tighten=tighten)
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
  """from the section down to z = 5: u, v there with first and second derivatives in (s, t)"""
  B = len(s[0])
  def hit(R, s, h, j):
    L = cross_section(s, R.t[j], h, n, 5.0)
    L.wide = None
    return L
  R = carry(s + section_matrix(s[1]) + [np.zeros((B, 3, 3)), izeros((B, 3, 3))], n, hit,
    [(), (), (), (2, 2), (2, 3), (2,)], 0, lambda p, X: p, 1.5, c=5.0, leaving=True, careful=False, steps=150)
  x, y, t, D, D2, _ = R.out
  X = stack([x, y], axis=1)
  return dict(ok=R.ok, u=u_of(X), v=v_of(X), t=t, Du=u_of(D), Dv=v_of(D), D2u=u_of(D2), D2v=v_of(D2))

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
  p = np.array([1.6357770829023925e-17, -1.05272342456489e-15, -1.1149390357199832e-14, 4.2231140348431097e-13,
    1.947771363435363e-12, -6.410188990783818e-11, -1.5773222463557392e-10, 4.96920015973266e-09, 7.93760039546738e-09,
    -2.3612334879187643e-07, -1.4508845448658013e-07, 5.5556821961892655e-06, 4.588219907494806e-05, -0.0009906778752482026,
    0.00717404373626529, 0.011975987095322438])
  ms = np.array([1.009484598411163e-10, -8.015693419632227e-10, -9.960894195889635e-09, 4.152704449900807e-08,
    6.191759845523316e-07, -2.255245240803845e-06, 3.892129966759361e-05, -0.0009269316222670909, 0.007178952331328148,
    0.011834334933723767])
  R = dict(t=t, p=p, ms=ms, s_gam=0.05698579882486854, s_min=-9.75, s_max=9.45, t_pad=0.003)
  for k, c in (("t", t), ("p", p)):  # the derivatives must be exact in double precision
    R["d" + k], R["dd" + k] = np.polyder(c), np.polyder(c, 2)
    for a, b, j in zip(c, R["d" + k], range(len(c) - 1, 0, -1)):
      assert Fraction(a) * j == Fraction(b)
    for a, b, j in zip(c, R["dd" + k], range(len(c) - 1, 1, -1)):
      assert Fraction(a) * j * (j - 1) == Fraction(b)
  e, pad = np.linspace(R["s_min"], R["s_max"], 2001), R["t_pad"]
  s = I(e[:-1], e[1:])
  R["p_max"] = top(mag(poly(p, s)))
  sh_pad = up(R["p_max"] * pad)
  assert sh_pad < 0.001 and top(mag(poly(R["dp"], s))) < 1 and top(mag(poly(R["dt"], s))) < 5.0 and TAN_U.l > 0.03
  assert np.all(down(poly(t, s).l + poly(t, -s).l) > 2.0)  # the strip and its mirror image are disjoint
  x, y = st_to_xy(s, poly(t, s) + pm(pad))
  assert np.max((x * y).h) < 72.0  # the flow crosses the strip downwards
  R["sh_min"], R["sh_max"] = down(R["s_min"] - sh_pad), up(R["s_max"] + sh_pad)
  R["size"] = pt(R["sh_max"]) - R["sh_min"]
  return R

def to_unit(rib, X):
  """s_hat in [sh_min, sh_max] -> [0, 1]"""
  return out(down(X.l - rib["sh_min"]) / rib["size"].h, up(X.h - rib["sh_min"]) / rib["size"].l)

def unit_cells(n):
  """the cells [i/n, (i+1)/n] of [0, 1]"""
  h, i = ratio(1, n), np.arange(n, dtype=np.float64)
  return I(down(i * h.l), np.minimum(1.0, up((i + 1.0) * h.h)))

def from_unit(rib, U):
  return out(rib["sh_min"] + down(rib["size"].l * U.l), rib["sh_min"] + up(rib["size"].h * U.h))

# ---- Cones of directions in the section.
TAN_U, TAN_S = iv_tan_deg(4.5), iv_tan_deg(6.0)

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

def second_along(B, D2, m):
  """D2 (v, v) for v = (1, m), D2 given in the basis B"""
  a, b = in_basis(B, SP_X + m * ES_X, SP_Y + m * ES_Y)
  a2, ab, b2 = a * a, scale(2.0, a * b), b * b
  return [a2 * D2[:, i, 0] + ab * D2[:, i, 1] + b2 * D2[:, i, 2] for i in (0, 1)]

def s_hat_second(s, dt, v, a, rib):
  """first and second derivative of s_hat along a curve in the strip with velocity v and acceleration a"""
  A, B = s_hat_gradient(s, dt, rib)
  p, dp, ddp = (poly(rib[k], s) for k in ("p", "dp", "ddp"))
  dA = (-ddp * dt + scale(2.0, dp * poly(rib["dt"], s)) + p * poly(rib["ddt"], s)) * v[0] - dp * v[1]
  return A * v[0] + B * v[1], A * a[0] + B * a[1] + (dA * v[0] + -dp * v[0] * v[1])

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
  return r, (r.l >= -rib["t_pad"]) & (r.h <= rib["t_pad"]) & (r.l <= r.h)

def check_image(rib, s, dt, s1, t1, J, sc, tc, x):
  """Do the boxes s, t - t0(s) in dt land inside the strip, are the unstable cone (4.5 degrees around the strip) and,
  backwards, the stable cone (6 degrees around ms) mapped into themselves, and is the map of the unstable curves
  expanding in s_hat? df: |derivative| of that map. (sc, tc): image of the box centers x; J: derivative in (s, t)"""
  s0, t0 = xy_to_st(pt(x[:, 0]), pt(x[:, 1]))
  ds, m = s - s0, poly(rib["dt"], s0)
  d = mag(ds)
  rest = grow(dt - (t0 - poly(rib["t"], s0)), up(0.5 * mag(poly(rib["ddt"], hull(s, s0))) * up(d * d)))
  r, ok = residual(rib, J, s1, t1, sc, tc, lambda a, b: (a + m * b) * ds + b * rest)
  ok &= inside(s1, rib)
  mu, ms, ms1 = poly(rib["dt"], s), poly(rib["ms"], s), poly(rib["ms"], s1)
  cu = cone_slopes(mu, TAN_U)
  vs, vt = along(J, cu)
  cu_ok = nonzero(vs) & in_cone(vt / vs, poly(rib["dt"], s1), TAN_U)
  cs = cone_slopes(ms1, TAN_S)
  den = J[:, 0, 0] - cs * J[:, 1, 0]
  cs_ok = nonzero(den) & in_cone((cs * J[:, 1, 1] - J[:, 0, 1]) / den, ms, TAN_S)
  # expansion transverse to the stable direction; the width of its logarithm phi decides on further subdivision
  c0, c1 = [J[:, 0, k] - ms1 * J[:, 1, k] for k in (0, 1)]
  den = 1.0 - ms * cu
  e = (c0 - ms * c1 + (ms + cu) / den * (ms * c0 + c1)) / (1.0 + ms * ms)
  ok_w = nonzero(vs) & (den.l > 0.1) & nonzero(e)
  phi = iv_log(*where(ok_w, positive(e), np.nan))
  A0, B0 = s_hat_gradient(s, dt, rib)
  A1, B1 = s_hat_gradient(s1, where(ok, r, pm(rib["t_pad"])), rib)
  k0, k1 = [A1 * J[:, 0, k] + B1 * J[:, 1, k] for k in (0, 1)]
  d = hull(*[(k0 + k1 * c) / (A0 + B0 * c) for c in cu])
  return NS(ok=ok & cs_ok & ok_w & ((A0 + B0 * cu).l > 0.2) & nonzero(d), cu_ok=cu_ok, res=r, phi=phi, df=positive(d))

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
  # variation of the plane along the vector stays below Z_eq, against the term bnd that makes 1/|f'| monotone in the core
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
  k1_rate = down(omega.l - Dv)
  return NS(ru=ru, rv=rv, rz=rz, psi=psi, Sv=Sv, k1=k1, k2=k2, cv=cv, Ka=Ka, Kb=Kb, Kc=Kc, q=q, mu=mu, du=pt(ru) + pm(psi), omega=omega,
    udot=udot, fall=fall, nu=nu, Z_eq=Z_eq, bnd=bnd, drift=drift_, da=da, Juv=Juv, Juz=Juz, Jzu=Jzu, Jzv=Jzv, k1_rate=k1_rate,
    k1_eq=up(up(Juz + up(Juz * k2)) / k1_rate), Ka_eq=up(up(up(ab * Kb) + fa) / down(-da)),
    wn=up(up(up(-BETA.l + up(Jzv * k1)) + up(Juv * up(k2 + cv))) + up(Juz * cz)))

# ---- The collar 0.000425 <= |s - s_gam| <= 0.3 and the core |s - s_gam| <= 0.0005 around the point s_gam of the
# strip whose orbit runs into the origin.
CORE, COLLAR = 0.0005, 0.3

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
  return NS(sad=sad, s=s, lid=R, T=T, z_out=z_out, v_out=v_out, k1=min(sad.k1, up(sad.k1_eq + up(decay(sad.k1_rate, T) * sad.k1))))

def collar_to_wall(rib, depth, s, dt, w):
  """the boxes s, t - t0(s) in dt on the side w of s_gam -> wall, all reflected to u = 1/2"""
  side = int(w[0])
  B, L = cone_basis(s.mid(), rib), box_st(s, poly(rib["t"], s) + dt)
  R = section_to_wall(L, side, 8, B)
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
  """From the core over lid, cylinder and wall to the section: cones, expansion and convexity data"""
  sad, pad, s, R, T = core.sad, pm(rib["t_pad"]), core.s, core.lid, core.T
  i = W["z"].l < core.z_out
  W = pick(W, i)
  assert rectangle_covered(0.0, core.z_out, -core.v_out, core.v_out, W["z"], W["v"])
  s1, D, D2 = W["s1"], W["D"], W["D2"]
  Du, Dv, cu = R["Du"], R["Dv"], cone_slopes(poly(rib["dt"], s), TAN_U)
  core.cu, core.du, core.dv = cu, Du[:, 0] + cu * Du[:, 1], Dv[:, 0] + cu * Dv[:, 1]
  core.u1, u1_max, core.v1 = bottom(core.du.l), top(core.du.h), top(mag(core.dv))
  assert core.u1 > 35.0
  core.fu = up(up(LAM1.h * sad.ru) + up(sad.Juv * sad.rv))  # |u'|, |v'| at the lid
  core.fv = up(up(abs(LAM2.l) * sad.rv) + up(sad.Juv * sad.ru))
  q = up(core.v1 / core.u1)
  assert up((up(core.fu * q) + core.fv) / sad.fall.l) <= sad.k1 and q <= min(sad.k2, sad.cv)
  # the stable direction, pulled back from the stable manifold of the origin
  pv = pm(sad.Sv)
  assert np.all(in_cone((pv * Dv[:, 1] - Du[:, 1]) / (Du[:, 0] - pv * Dv[:, 0]), poly(rib["ms"], s), TAN_S))
  # at the wall: unstable direction (1, k1), its curvature Ka, image under the map to the section
  Ka = min(sad.Ka, up(sad.Ka_eq + up(iv_exp(0.0, up(sad.da * T)).h * sad.Ka)))
  k = pm(core.k1)
  v = along(D, k)
  k2, k = I(0.0, up(core.k1 * core.k1)), pm(up(2.0 * core.k1))
  a = [D2[:, i, 0] + k * D2[:, i, 1] + k2 * D2[:, i, 2] + pm(Ka) * D[:, i, 1] for i in (0, 1)]
  low = mig(v[0])
  assert np.all(nonzero(v[0])) and np.all(low > 0.2)
  core.K = top(up(mag(v[0] * a[1] - v[1] * a[0]) / down(low * down(low * low))))
  h1, h2 = s_hat_second(s1, pad, v, a, rib)
  assert np.all(h1.l > 0.2)
  core.C_wall = up(max(0.0, top((h2 / h1).h)) + up(up(sad.Juz + up(core.k1 * sad.Juv)) / sad.udot.l))
  # derivative of s_hat along the unstable curves at the start, prefactor of the expansion exp(omega T)
  A, B = s_hat_gradient(s, pad, rib)
  core.h0 = span(A + B * cu)
  assert core.h0.l > 0.5
  core.pref = I(down(down(down(bottom(mig(h1)) * down(sad.fall.l * core.u1)) / sad.udot.h) / core.h0.h),
    up(up(up(top(mag(h1)) * up(sad.fall.h * u1_max)) / sad.udot.l) / core.h0.l))
  w = core.du - pv * core.dv  # distance from the stable manifold, per unit of s and of s_hat
  core.dw = I(down(bottom(w.l) / core.h0.h), up(top(w.h) / core.h0.l))
  assert 0 < core.pref.l and core.pref.h < 200.0 and core.dw.l > 25.0
  core.t_in, core.t_out, core.s1 = span(R["t"]), span(W["tau"]), span(s1)

def core_monotone(rib, core, K):
  """In the core 1/|f'| increases away from s_gam, for unstable curves with curvature at most K: the term bnd of the
  cylinder dominates the changes in the cylinder (Z), at the wall and of the coordinate s_hat at the start"""
  sad, R, cu, v1, u1, fall = core.sad, core.lid, core.cu, core.v1, core.u1, core.sad.fall
  c2, cc = scale(2.0, cu), cu * cu
  d2u, d2v = [X[:, 0] + X[:, 1] * c2 + X[:, 2] * cc for X in (R["D2u"], R["D2v"])]
  Du, Dv = R["Du"], R["Dv"]
  u2 = up(top(mag(d2u)) + up(top(mag(Du[:, 1])) * K))
  v2 = up(top(mag(d2v)) + up(top(mag(Dv[:, 1])) * K))
  det = Du[:, 0] * Dv[:, 1] - Dv[:, 0] * Du[:, 1]
  uu = up(up(top(mag(core.du * d2v - core.dv * d2u)) + up(top(mag(det)) * K)) / down(u1 * down(u1 * u1)))
  # first and second derivatives of the surface v = V(u, z) at the lid
  Vu, fu, fv, l1, l2 = up(v1 / u1), core.fu, core.fv, LAM1.h, abs(LAM2.l)
  Vz = up(up(fv + up(fu * Vu)) / fall.l)
  a, b = up(sad.Jzu + up(sad.Jzv * Vu)), up(l1 + up(sad.Juv * Vu))
  uz = up(up(up(sad.Juv + up(l2 * Vu)) + up(b * Vu) + up(a * Vz) + up(fu * uu)) / fall.l)
  zz = up(up(up(sad.Juz + up(l2 * Vz)) + up(up(sad.Juz + up(sad.Juv * Vz)) * Vu) + up(up(BETA.h + up(sad.Jzv * Vz)) * Vz)
    + up(fu * uz)) / fall.l)
  assert uu <= sad.Kc and uz <= sad.Kb and zz <= sad.Ka
  sq = down(u1 * u1)
  Z = up(1e-12 + max(up(up(a / fall.l) + up(u2 / sq)),
    up(up(up(b * Vu) + up(sad.Juv + up(l2 * Vu))) / fall.l + up(up(up(fu * v2) + up(fv * u2)) / down(fall.l * sq))),
    up(up(up(a * Vu) / fall.l) + up(v2 / sq))))
  Z = up(sad.Z_eq + up(decay(sad.drift, core.T) * max(0.0, up(Z - sad.Z_eq))))
  wall = up(up(core.C_wall * up(fall.h / sad.udot.l)) * iv_exp(0.0, up(sad.wn * core.T)).h)
  p, dp, ddp, ddt = [top(mag(poly(rib[k], core.s))) for k in ("p", "dp", "ddp", "ddt")]
  turn = top(mag(cu - poly(rib["dt"], core.s)))
  h2 = up(up(ddp * rib["t_pad"]) + up(2.0 * dp * turn) + up(p * up(ddt + K)))
  start = up(up(up(h2 / core.h0.l) / u1) * decay(sad.nu.l, core.T))
  assert down(sad.bnd - up(up(Z + wall) + start)) > 0.0

def certificate(q, i, chk, s1, J, D2, tau, gt, x1, y1):
  """what the later steps need of the boxes i"""
  X = q["X"][i]
  return dict(pick({k: q[k] for k in ("s", "dt", "wing", "B0")}, i), s1=s1[i], tau=tau[i], gt=gt[i], res=chk.res[i], df=chk.df[i],
    J=J[i], D2=D2[i], det=area_change(X, x1[i], y1[i], tau[i]))

def collar(rib, core):
  """First returns of the collar, composed of the maps to the wall and from the wall (table W)"""
  s_gam, pad = rib["s_gam"], rib["t_pad"]
  def first(depth, s, dt, w):
    ok, q = collar_to_wall(rib, depth, s, dt, w)
    ok &= (q["z"].h - q["z"].l <= 0.11) & (q["v"].h - q["v"].l <= 0.03) & ((q["D2"].h[:, 0, 0] < 0.0) | (depth >= 3))
    return ok, pick(q, ok)
  zones = []
  for r0, r1, n, m in ((0.000425, 0.005, 60, 4), (0.005, 0.05, 65, 2), (0.05, COLLAR, 70, 1)):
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
    n, w, D = len(q["s"]), q["wing"], q["D"]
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
    a, b, tau, H = D[:, :, _PA], D[:, :, _PB], q["t1"] + E["tau"], E["D2"]
    J = to_st_basis(mat2(E["D"], D), q["B0"])
    D2 = H[:, :, 0, None] * (a[:, 0] * b[:, 0])[:, None] + H[:, :, 1, None] * (a[:, 0] * b[:, 1] + a[:, 1] * b[:, 0])[:, None]
    D2 = D2 + H[:, :, 2, None] * (a[:, 1] * b[:, 1])[:, None] + mat2(E["D"], q["D2"])
    c = return_state(points(q["x"][:, 0], q["x"][:, 1]), 10, 4.0)
    sc, tc = xy_to_st(where(w < 0, -c["x1"], c["x1"]), where(w < 0, -c["y1"], c["y1"]))
    x1, y1 = E["x1"], E["y1"]
    chk = check_image(rib, q["s"], q["dt"], E["s1"], E["t1"], J, sc, tc, q["x"])
    ok &= c["ok"] & (c["wing"] == w) & ((x1 * y1 - BETA * Z_SEC).h < 0.0) & chk.ok & (cone | chk.cu_ok)
    ok &= chk.phi.h - chk.phi.l <= (0.25 if depth < 3 else 0.35)
    if depth < 3:  # keep the sign of the second derivative near the core
      ok &= (np.abs(q["s"].mid() - s_gam) >= 0.0018) | (D2.h[:, 0, 0] < -0.025 * np.abs(D2.l[:, 0, 0]))
    return ok, certificate(q, ok, chk, E["s1"], J, D2, tau, gt, x1, y1)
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
  return join(found)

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
    ok = R["ok"] & (R["wing"] == w) & np.isfinite(R["x1_c"].l) & chk.ok & chk.cu_ok
    ok &= chk.phi.h - chk.phi.l <= np.where(far >= 1.2, 0.14, 0.25)
    if depth < 4:  # smaller boxes where the second derivative of the map of the unstable curves would come out large
      d = 19.2 * mag(D2[:, 0, 0]) / np.maximum(chk.df.l ** 2, 0.25)
      ok &= (d <= np.where(far >= 1.2, 35.0, 55.0)) & ((depth > 0) | (far < 1.0) | (D2.h[:, 0, 0] < -0.002))
    assert np.all((R["x1"][ok] * R["y1"][ok] - BETA * Z_SEC).h < 0.0)
    q = dict(s=s, dt=dt, wing=w, B0=B, X=hull_of(L))
    return ok, certificate(q, ok, chk, s1, J, D2, R["tau"], R["gtau"], R["x1"], R["y1"])
  S = []
  left, right = [s_gam - x for x in (7.0, 4.0, 2.0, 1.0, 0.55, COLLAR)], [s_gam + x for x in (COLLAR, 0.55, 1.0, 2.0, 4.0)]
  for side, e, n in ((-1, [rib["s_min"]] + left, (363, 363, 375, 313, 238, 188)),
                     (1, right + [rib["s_max"]], (188, 238, 313, 375, 575))):
    for a, b, k in zip(e, e[1:], n):
      s, dt = tiles(np.linspace(a, b, k + 1), np.linspace(-pad, pad, 3 if k == 188 else 2))
      S.append((s, dt, np.full(len(s), side, dtype=np.int8)))
  return subdivide("bulk", cat([x[0] for x in S]), cat([x[1] for x in S]), np.concatenate([x[2] for x in S]), test, 0.7, 2000)

# ---- The one-dimensional map f of the unstable curves in the coordinate u = (s_hat - sh_min) / (sh_max - sh_min).
def curvature(rib, core, q):
  """Bound K of the curvature |t''(s)| of the unstable curves, constant on 2000 cells of s: the graph transform maps
  curvature K to at most a + b K, with a, b per box; the found K is checked to be mapped below itself.
  Returns a function: the maximum of K over the cells that meet X"""
  cu = cone_slopes(poly(rib["dt"], q["s"]), TAN_U)
  v = along(q["J"], cu)
  low = mig(v[0])
  assert np.all(nonzero(v[0])) and np.all(low > 0.5)
  d2 = second_along(q["B0"], q["D2"], cu)
  cube = down(low * down(low * low))
  a, b = up(mag(v[0] * d2[1] - v[1] * d2[0]) / cube), up(q["det"] / cube)
  assert top(b) < 0.05
  n, s0, size = 2000, rib["s_min"], rib["s_max"] - rib["s_min"]
  e = np.linspace(s0, rib["s_max"], n + 1)
  def cells(X):
    i = np.clip(np.floor((X.l - s0) / size * n).astype(int) - 1, 0, n - 1)
    j = np.clip(np.ceil((X.h - s0) / size * n).astype(int) + 1, 0, n - 1)
    assert np.all(e[i] <= X.l) and np.all(e[j + 1] >= X.h)
    return i, j
  (i0, i1), (j0, j1), (c0, c1) = cells(q["s"]), cells(q["s1"]), cells(core.s1)
  def transform(K):
    new = mag(poly(rib["ddt"], I(e[:-1], e[1:])))
    new[c0:c1 + 1] = np.maximum(new[c0:c1 + 1], core.K)
    for k in range(len(a)):
      part = new[j0[k]:j1[k] + 1]
      np.maximum(part, up(a[k] + up(b[k] * np.max(K[i0[k]:i1[k] + 1]))), out=part)
    return new
  K = np.full(n, up(max(top(a), core.K) / down(1.0 - top(b))))
  for _ in range(4):
    K = np.minimum(K, transform(K))
  assert np.all(transform(K) <= K)
  def largest(X):
    i, j = cells(X)
    return np.array([np.max(K[a:b + 1]) for a, b in zip(np.atleast_1d(i), np.atleast_1d(j))])
  return largest

def arrival_slopes(rib, core, q, cu):
  """slopes of the unstable directions that can arrive in the boxes, from the images of the cones cu"""
  a, b = cu
  v = along(q["J"], cu)
  assert np.all(nonzero(v[0]))
  m = hull(*[along(q["J"], z)[1] / along(q["J"], z)[0] for z in cu])
  low, high = poly(rib["dt"], q["s"])
  for i, (x, y) in enumerate(q["s"][k] for k in range(len(a))):
    if x <= core.s1.h and y >= core.s1.l:
      low[i], high[i] = a[i], b[i]
    else:
      k = (q["s1"].l <= y) & (q["s1"].h >= x)
      if np.any(k):
        low[i], high[i] = min(low[i], np.min(m.l[k])), max(high[i], np.max(m.h[k]))
  R = meet(I(low, high), cu)
  assert np.all(R.l <= R.h)
  return R

def distortion(rib, core, q, N):
  """Bounds of f, g = 1/|f'|, of the second derivative and of the return time on N cells of u. Result: j = first and
  last cell of the image, g, df = lower bound of |f'|, sd = derivative of 1/f' outside the core, wings = sides that occur
  (bits 1, 2), tau, core = cells that meet the core"""
  s, s1, dt, res, J = q["s"], q["s1"], q["dt"], q["res"], q["J"]
  tp = rib["t_pad"]
  assert rectangle_covered(rib["s_min"], rib["s_max"], -tp, tp, cat([s, span(core.s)[None]]), cat([dt, pm(np.array([tp]))]))
  K = curvature(rib, core, q)
  core_monotone(rib, core, float(K(I(down(rib["s_gam"] - CORE), up(rib["s_gam"] + CORE)))[0]))
  mu = poly(rib["dt"], s)
  cu = q["slopes"] = arrival_slopes(rib, core, q, cone_slopes(mu, TAN_U))
  # s_hat along a curve t0' + (cu - mu) with curvature K, before and after the return
  p, dp = poly(rib["p"], s), poly(rib["dp"], s)
  A0, B0 = s_hat_gradient(s, dt, rib)
  A1, B1 = s_hat_gradient(s1, res, rib)
  h0 = A0 + B0 * cu
  e0 = -poly(rib["ddp"], s) * dt - scale(2.0, dp * (cu - mu)) + p * poly(rib["ddt"], s)
  k0, k1 = [A1 * J[:, 0, k] + B1 * J[:, 1, k] for k in (0, 1)]
  h1 = k0 + k1 * cu
  _, e1 = s_hat_second(s1, res, along(J, cu), second_along(q["B0"], q["D2"], cu), rib)
  num = grow(e1 * h0 - e0 * h1, up(mag(k1 * A0 - k0 * B0) * K(s)))
  size = mag(num)
  assert np.all(h0.l > 0) and np.all(np.isfinite(size))
  assert np.all(np.where(q["wing"] > 0, h1.l > 0, h1.h < 0))
  low = np.maximum(down(q["df"].l * h0.l), mig(h1))
  den = I(down(down(low * low) * h0.l), up(up(mag(h1) * mag(h1)) * h0.h))
  dg, sd = up(up(rib["size"].h * size) / den.l), rib["size"] * -num / den
  # collect the boxes over the cells of u
  U = unit_cells(N)
  cell = from_unit(rib, U)
  h = meet(s - p * dt, I(rib["sh_min"], rib["sh_max"]))
  assert np.all(h.l <= h.h)
  f = to_unit(rib, s1 - poly(rib["p"], s1) * res)
  width = rib["sh_max"] - rib["sh_min"]
  i0 = np.clip(np.floor((h.l - rib["sh_min"]) / width * N).astype(int) - 2, 0, N - 1)
  i1 = np.clip(np.ceil((h.h - rib["sh_min"]) / width * N).astype(int) + 2, 0, N - 1)
  assert np.all((i0 == 0) | (cell.h[i0 - 1] < h.l)) and np.all((i1 == N - 1) | (cell.l[np.minimum(i1 + 1, N - 1)] > h.h))
  assert np.all(cell.l[i0] <= h.l) and np.all(cell.h[i1] >= h.h)
  i, j = ranges(i0, i1)
  k = (cell.h[j] >= h.l[i]) & (cell.l[j] <= h.h[i])
  i, j = i[k], j[k]
  F, G, D, dG, df = nothing(N), I(np.full(N, np.inf), np.zeros(N)), nothing(N), np.zeros(N), np.full(N, np.inf)
  tau, wings = np.full(N, np.inf), np.zeros(N, dtype=np.int8)
  cover(F, j, f[i])
  cover(G, j, out(1.0 / q["df"].h, 1.0 / q["df"].l)[i])
  cover(D, j, sd[i])
  np.maximum.at(dG, j, dg[i])
  np.minimum.at(df, j, q["df"].l[i])
  np.minimum.at(tau, j, np.minimum(1.5, q["tau"].l[i]))
  np.bitwise_or.at(wings, j, np.where(q["wing"] < 0, 1, 2).astype(np.int8)[i])
  # the core
  def widened(X):
    return grow(X, up(float(mag(poly(rib["p"], X[None]))[0]) * tp))
  sh_core = widened(I(down(rib["s_gam"] - CORE), up(rib["s_gam"] + CORE)))
  df_core = down(core.pref.l * iv_exp(*pt(down(core.sad.omega.l * core.T))).l)
  g_core = up(1.0 / df_core)
  k = (cell.h >= sh_core.l) & (cell.l <= sh_core.h)
  F[k], D[k] = hull(F[k], to_unit(rib, widened(core.s1))), hull(D[k], 0.0)
  G[k] = I(0.0, np.maximum(G.h[k], g_core))
  df[k], tau[k] = np.minimum(df[k], df_core), np.minimum(tau[k], min(1.5, down(down(core.t_in.l + core.t_out.l) + core.T)))
  wings[k] |= 3
  assert np.all(np.isfinite(dG) & fin(F) & (F.l <= F.h) & np.isfinite(G.l) & np.isfinite(df) & np.isfinite(tau))
  assert bottom(F.l) > 0.0 and top(F.h) < 1.0
  J = meet(I(0, N - 1), I(np.floor(down(F.l * N)).astype(int), np.floor(up(F.h * N)).astype(int)))
  assert np.all(U.l[J.l] <= F.l) and np.all(U.h[J.h] >= F.h)
  return dict(N=N, tau=tau, g=G, sd=D, wings=wings, j=J, df=df, core=k, g_core=g_core, sh_core=sh_core)

# ---- Preimages under f of the cell ends, from orbits of whole stable fibers of the strip.
def fiber(sh, rib, dt, rad=0.0):
  """Lohner set around the curve {s_hat = sh (+- rad), t - t0(s) in dt} of the strip, by a Newton-type bracket for s"""
  n, tp = len(sh), rib["t_pad"]
  dt = dt.map(np.broadcast_to, (n,))
  dm, sc = dt.mid(), sh.copy()
  for _ in range(3):
    sc = sc - (sc - np.polyval(rib["p"], sc) * dm - sh) / (1.0 - np.polyval(rib["dp"], sc) * dm)
  r0 = up(up(up(3.0 * up(rib["p_max"] * tp)) + 1e-6) + rad)
  r1 = up(up(up(3.0 * up(mag(poly(rib["p"], out(sh - r0, sh + r0))) * tp)) + 1e-6) + rad)
  s = out(sh - r1, sh + r1)
  assert np.all(r1 <= r0) and np.all((sc >= s.l) & (sc <= s.h) & (s.l > rib["s_min"]) & (s.h < rib["s_max"]))
  p, slope = poly(rib["p"], s), poly(rib["dt"], s)
  T = poly(rib["t"], pt(sc)) + dm
  tc = T.mid()
  den = 1.0 + p * slope - poly(rib["dp"], s) * pm(tp)
  assert np.all(den.l > 0.5)
  # on the fiber s = sc + m (t - tc) + error, |error| <= eps and |t - tc| <= y
  e = up(mag(out(sh - rad, sh + rad) - s_hat(pt(sc), pt(tc), rib)) / den.l)
  m = p / den
  m0, ma, sa = m.mid(), mag(m), mag(slope)
  f = down(1.0 - up(sa * ma))
  assert np.all(f > 0.5)
  y = up(up(up(mag(dt - dm) + mag(T - tc)) + up(sa * e)) / f)
  r = up(e + up(ma * y))
  assert np.all(down(sc - r) >= s.l) and np.all(up(sc + r) <= s.h)
  eps = up(e + up(mag(m - m0) * y))
  k = np.hypot(m0, 1.0)
  c, d = m0 / k, 1.0 / k
  Q = frames(c * SP_MID[0] + d * ES_MID[0], c * SP_MID[1] + d * ES_MID[1], d * SP_MID[0] - c * ES_MID[0], d * SP_MID[1] - c * ES_MID[1], n)
  ax, ay = SP_X * m0 + ES_X, SP_Y * m0 + ES_Y
  return lohner_box(Q, *st_to_xy(sc, tc), Z_SEC, lambda a, b, q: q + ((a * ax + b * ay) * pm(y) + (a * SP_X + b * SP_Y) * pm(eps)))

GAP = 3.06e-7  # f is monotone on both sides of s_gam up to this distance in s_hat

def saddle_times(rib):
  """return times of the fibers at distance 3.1e-7 to 5.5e-4 from s_gam: cell ends a, b, times, valid"""
  z, d = rib["s_gam"], np.geomspace(3.1e-7, 0.00055, 410)
  a, b = np.r_[z - d[:0:-1], z + d[:-1]], np.r_[z - d[-2::-1], z + d[1:]]
  m = 0.5 * (a + b)
  r = up(np.maximum(m - a, b - m))
  assert np.all(a < b) and np.all(b[:-1] <= a[1:]) and np.all(r < 1e-5)
  R = return_state(fiber(m, rib, pm(0.00011), r), 12, 5.5)
  return a, b, R["tau"], R["ok"]

def constrain_times(grid, x, y, T):
  """the return times T of the cells [x, y] of s_hat, improved by the table"""
  a, b, t, ok = grid
  i, j = np.searchsorted(a, x, side="right") - 1, np.searchsorted(b, y, side="left")
  for k in np.flatnonzero((i >= 0) & (j < len(b)) & (i <= j)):
    c = slice(i[k], j[k] + 1)
    if np.all(ok[c]) and np.all(b[c][:-1] == a[c][1:]):
      T[k] = meet(T[k], span(t[c]))
  assert np.all(T.l <= T.h)
  return T

def float_return(x, y, dt, tmax):
  """non-rigorous return map: x, y and the side of the lowest point"""
  n = len(x)
  w, z0, x0 = np.array([x, y, np.full(n, Z_SEC)]), np.full(n, Z_SEC), np.array(x)
  todo, phase, end = np.ones(n, dtype=bool), np.zeros(n, dtype=np.int8), np.full((2, n), np.nan)
  for k in range(int(tmax / dt)):
    i = np.flatnonzero(todo)
    if not len(i):
      break
    a = w[:, i]
    b = _rk4(_flow, a, dt)
    m = b[2] < z0[i]
    z0[i[m]], x0[i[m]] = b[2, m], b[0, m]
    m = (phase[i] == 1) & (a[2] >= Z_SEC) & (b[2] < Z_SEC)
    if np.any(m):
      p = a[:, m]
      h = (Z_SEC - p[2]) / (b[2, m] - p[2]) * dt
      for _ in range(3):
        e = _rk4(_flow, p, h)
        h = h - (e[2] - Z_SEC) / _flow(e)[2]
      end[:, i[m]] = e[:2]
      todo[i[m]] = False
    i, b = i[~m], b[:, ~m]
    w[:, i] = b
    if k > 5:
      phase[i] = np.where((phase[i] == 0) & (b[2] > Z_SEC), 1, phase[i])
  return end[0], end[1], np.where(x0 >= 0.0, 1.0, -1.0)

def guess_preimages(rib, N):
  """approximate solutions u of f(u) = j/N on both branches, by interpolation and three Newton steps"""
  a, size, g = rib["sh_min"], rib["sh_max"] - rib["sh_min"], rib["s_gam"]
  def image(s, dt, tmax):
    t = np.polyval(rib["t"], s)
    x, y, w = float_return(s * SP_MID[0] + t * ES_MID[0], s * SP_MID[1] + t * ES_MID[1], dt, tmax)
    x, y = np.where(w < 0, -x, x), np.where(w < 0, -y, y)
    s, t = x * SP_MID[0] + y * SP_MID[1], x * ES_MID[0] + y * ES_MID[1]
    return (s - np.polyval(rib["p"], s) * (t - np.polyval(rib["t"], s)) - a) / size
  v, y, res = np.linspace(0.0, 1.0, 1400), np.linspace(0.0, 1.0, N + 1), []
  for s in (g - 4.5e-7 - (g - 4.5e-7 - rib["s_min"]) * (1.0 - v) ** 2.2, g + 4.5e-7 + (rib["s_max"] - g - 4.5e-7) * v ** 2.2):
    f, u = image(s, 0.0025, 10.0), np.full(N + 1, np.nan)
    o = np.argsort(f)
    i = np.flatnonzero((y >= f[o[0]] + 1e-6) & (y <= f[o[-1]] - 1e-6))
    x = np.interp(y[i], f[o], ((s - a) / size)[o])
    for dt, eps in ((0.0025, 1e-6), (0.0015, 1e-7), (0.0015, 1e-7)):
      f0 = image(a + size * x, dt, 9.0)
      f1 = (image(a + size * (x + eps), dt, 9.0) - f0) / eps
      m = np.isfinite(f0) & np.isfinite(f1) & (np.abs(f1) > 0.5)
      x[m] -= np.clip((f0[m] - y[i[m]]) / f1[m], -0.0005, 0.0005)
    u[i] = x
    res.append(u)
  return res

def preimages(rib, core, q, ly):
  """Intervals that contain the preimages of j/N, j = 0..N, on the left and on the right branch. Where the orbit of a
  fiber confirms a guess, its image and the lower bound of |f'| give the interval; the others follow from monotonicity"""
  N, g, tp, size, width, df = ly["N"], rib["s_gam"], rib["t_pad"], rib["sh_max"] - rib["sh_min"], rib["size"], ly["df"]
  assert N >= 8000 and width.h < 20.0 and up(rib["p_max"] * tp) < 0.001
  h = ratio(1, N)
  X = cat([q["s1"], core.s1[None], out(np.array([g - 0.004]), np.array([g + 0.004]))])
  Y = cat([q["res"], pm(np.array([tp])), pm(np.array([0.0002]))])
  assert np.all(fin(X) & fin(Y))
  def band(x):
    """range of t - t0 on the fibers x over all extensions of points with s in X[k], t - t0 in Y[k]. An extension keeps
    the sign of t - t0, and at distance d of the fiber from X[k] its size has dropped by at least (d - 0.017)/16"""
    o = np.argsort(x)
    y, lo, hi = x[o], np.zeros(len(x)), np.zeros(len(x))
    a, b = np.minimum(tp, np.maximum(0.0, -Y.l)), np.minimum(tp, np.maximum(0.0, Y.h))
    reach = up(0.0171 + up(16.0 * np.maximum(a, b)))
    i, j = np.searchsorted(y, down(X.l - reach), side="left"), np.searchsorted(y, up(X.h + reach), side="right")
    for k in range(len(X)):
      z = y[i[k]:j[k]]
      drop = down(np.maximum(0.0, down(down(np.maximum(down(X.l[k] - z), down(z - X.h[k]))) - 0.0171)) / 16.0)
      lo[i[k]:j[k]] = np.maximum(lo[i[k]:j[k]], up(a[k] - drop))
      hi[i[k]:j[k]] = np.maximum(hi[i[k]:j[k]], up(b[k] - drop))
    return meet(I(-lo, hi)[np.argsort(o)], pm(tp))
  def images(sh, parts, n, tmax):
    """image s_hat and side of the fibers, each cut into parts"""
    B = band(sh)
    assert np.all(B.l <= B.h)
    c = np.linspace(B.l, B.h, parts + 1, axis=1)
    c[:, 0], c[:, -1] = B.l, B.h
    assert np.all(c[:, 1:] >= c[:, :-1])
    L = fiber(np.repeat(sh, parts), rib, I(c[:, :-1].ravel(), c[:, 1:].ravel()))
    R = join([pick(return_state([a[i:i + 8192] for a in L], n, tmax, rib), slice(None)) for i in range(0, len(L[0]), 8192)])
    ok, w, s = [R[k].reshape(len(sh), parts) for k in ("ok", "wing")] + [R["sh1"].map(np.reshape, (len(sh), parts))]
    ok = np.all(ok & (w == w[:, :1]) & (w != 0), axis=1)
    return ok, where(ok, I(np.min(s.l, axis=1), np.max(s.h, axis=1)), np.nan), np.where(ok, w[:, 0], 0)
  ends = np.array([g - 3e-7, g + 3e-7])
  ok, _, w = images(ends, 4, 10, 7.0)
  assert np.all(ok) and w[0] == -1 and w[1] == 1 and ends[0] > up(g - GAP) and ends[1] < down(g + GAP)
  gap = I(to_unit(rib, pt(ends[0])).l, to_unit(rib, pt(ends[1])).h)
  bins = lambda x: np.clip(np.floor(x).astype(int), 0, N - 1)
  res = []
  for side, guess in zip((-1, 1), guess_preimages(rib, N)):
    left, P = side < 0, nans(N + 1)
    i = np.flatnonzero(np.isfinite(guess))
    sh = rib["sh_min"] + size * guess[i]
    k = (sh > rib["s_min"] + 0.002) & (sh < rib["s_max"] - 0.002) & (sh < ends[0] if left else sh > ends[1])
    i, sh = i[k], sh[k]
    u, d = to_unit(rib, pt(sh)), np.abs(sh - g)
    ok, s1, w = np.zeros(len(i), dtype=bool), nans(len(i)), np.zeros(len(i), dtype=int)
    def run(m, *a):
      if np.any(m):
        ok[m], s1[m], w[m] = images(sh[m], *a)
    run(d >= 0.0035, 1, 14, 5.0)
    run((d >= 0.0006) & (d < 0.0035), 1, 14, 5.5)
    run(d < 0.0006, 2, 14, 6.5)
    f = to_unit(rib, s1)
    wide = ~ok | (w != side) | ((f.h - f.l) / df[bins((sh - rib["sh_min"]) / size * N)] * N > 0.0007)
    run((u.l > 0.1) & (u.h < 0.9) & (d >= 0.0035) & wide, 2, 14, 5.5)
    k = np.flatnonzero(ok & (w == side) & fin(s1))
    i, sh, u, f = i[k], sh[k], u[k], to_unit(rib, s1[k])
    y, y0 = out(i * h.l, i * h.h), np.linspace(0.0, 1.0, N + 1)[i]
    miss = np.maximum(np.maximum(0.0, y0 - f.l), np.maximum(0.0, f.h - y0))
    r = np.clip(2.5 * miss * size / np.maximum(df[bins((sh - rib["sh_min"]) / size * N)], 1.0), 3e-5, 0.0006)
    near = to_unit(rib, out(sh - r, sh + r))  # |f'| is needed here only
    j0, j1 = bins(down(near.l * N)), bins(up(near.h * N))
    low = np.array([np.min(df[a:b + 1]) for a, b in zip(j0, j1)])
    a, b = np.maximum(0.0, up(up(y.h - f.l) / low)), np.maximum(0.0, up(up(f.h - y.l) / low))
    A = I(down(u.l - (a if left else b)), up(u.h + (b if left else a)))
    A = I(A.l, np.minimum(A.h, gap.h)) if left else I(np.maximum(A.l, gap.l), A.h)
    lo, hi = up(j0 * h.h), down((j1 + 1) * h.l)
    k = (A.l >= lo) & (A.h <= hi) & (u.l >= lo) & (u.h <= hi) & (A.l >= 0.0) & (A.h <= 1.0) & (A.l <= A.h)
    P[i[k]] = A[k]
    ok = np.isfinite(P.l)
    assert np.sum(ok) > N // 2
    P = where(ok, P, I(0.0, gap.h) if left else I(gap.l, 1.0))
    fwd, back = (lambda f, x: f.accumulate(x)), (lambda f, x: f.accumulate(x[::-1])[::-1])
    P = I((back if left else fwd)(np.maximum, P.l), (fwd if left else back)(np.minimum, P.h))
    assert np.all(P.l <= P.h)
    res.append(P)
  return res

# ---- Bounds of the logarithm-free observables |f'| and return time on a fine grid of u.
def centers(rib, q):
  """returns of the centers of the boxes with first derivatives, reflected to the image of the strip"""
  sm, dm = q["s"].mid(), q["dt"].mid()
  x, y = st_to_xy(sm, poly(rib["t"], pt(sm)) + dm)
  R = join([return_first(x[i:i + 5000], y[i:i + 5000], 11, 4.5) for i in range(0, len(sm), 5000)])
  assert np.all(R["ok"]) and np.all(R["wing"] == q["wing"])
  w, D = q["wing"], R["DR"] * q["wing"][:, None, None]
  s1, t1 = [X * w for X in xy_to_st(R["x1"], R["y1"])]
  return dict(s=sm, dt=dm, s1=s1, t1=t1, tau=R["tau"], J=left_st(stack(xy_to_st(D[:, :, 0], D[:, :, 1]), axis=2)))

def improve_residual(rib, q, c):
  """q["res"] = range of t - t0(s) on the image, by a Taylor formula of second order around the box centers c"""
  ds, da = q["s"] - q["s"].mid(), q["dt"] - q["dt"].mid()
  J, H, eye = q["J"], q["D2"], pt(np.broadcast_to(np.eye(2), (len(q["B0"]), 2, 2)))
  m, u = poly(rib["dt"], pt(c["s"])), poly(rib["dt"], c["s1"])
  a, b = [c["J"][:, 1, i] - u * c["J"][:, 0, i] for i in (0, 1)]
  z = c["t1"] - poly(rib["t"], c["s1"]) + ((a + m * b) * ds + b * da)
  m, u, C = poly(rib["dt"], q["s"]), poly(rib["dt"], q["s1"]), to_st_basis(eye, q["B0"])
  v = [(C[:, i, 0] + m * C[:, i, 1]) * ds + C[:, i, 1] * da for i in (0, 1)]
  h = [H[:, 1, i] - u * H[:, 0, i] for i in (0, 1, 2)]
  e = v[0] * (h[0] * v[0] + h[1] * v[1]) + v[1] * (h[1] * v[0] + h[2] * v[1])
  e = e + (J[:, 1, 1] - u * J[:, 0, 1]) * poly(rib["ddt"], q["s"]) * (ds * ds)
  d = (J[:, 0, 0] + m * J[:, 0, 1]) * ds + J[:, 0, 1] * da
  e = e - poly(rib["ddt"], q["s1"]) * (d * d)
  q["res"] = meet(z + 0.5 * e, q["res"])
  assert np.all(q["res"].l <= q["res"].h)

def refine(rib, core, q, c, ly, sub, narrow):
  """|f'| and return time on N * sub cells of u, from the second derivatives of the boxes around their centers c.
  narrow: use only the part t - t0 of the strip that images of boxes reach. Returns both and the cells of the core"""
  n0, N, h = ly["N"], ly["N"] * sub, ratio(1, ly["N"] * sub)
  sm, dm, size = c["s"], c["dt"], rib["size"]
  assert np.all(q["tau"].l > 0.1)
  t0, p, dp = [poly(rib[k], q["s"]) for k in ("dt", "p", "dp")]
  zc = sm - poly(rib["p"], pt(sm)) * dm
  def cells(s, dt, n):
    u = (s - poly(rib["p"], s) * dt - rib["sh_min"]) / size
    return np.maximum(0, np.floor(down(u.l * n)).astype(int)), np.minimum(n - 1, np.floor(up(u.h * n)).astype(int))
  lo, hi = cells(q["s"], q["dt"], N)
  assert np.all(lo <= hi)
  ix, jx = ranges(lo, hi)
  A = q["dt"][ix]
  if narrow:
    D = nothing(n0)
    for s, r in ((q["s1"], q["res"]), (core.s1[None], pm(np.array([rib["t_pad"]])))):
      i, j = ranges(*cells(s, r, n0))
      cover(D, j, r[i])
    A = meet(D[jx // sub], A)
    k = A.l <= A.h
    ix, jx, A = ix[k], jx[k], A[k]
  place = lambda j: rib["sh_min"] + size * (h * I(j, j + 1))
  C = to_st_basis(pt(np.broadcast_to(np.eye(2), (len(sm), 2, 2))), q["B0"])
  df, tau = nothing(N), nothing(N)
  for a in range(0, len(ix), 40000):
    i, j, r = ix[a:a + 40000], jx[a:a + 40000], A[a:a + 40000]
    b, S, z = pick(q, i), q["s"][i], place(j)
    s = meet(S, z + p[i] * r)
    k = s.l <= s.h
    assert narrow or np.all(k)
    s, da = where(k, s, S), where(k, r - dm[i], b["dt"] - dm[i])
    J, D2, slope, pi = b["J"], b["D2"], t0[i], p[i]
    # displacement from the center: delta along the strip at fixed t - t0, da across; in the basis B0 it is v
    delta = z - zc[i] + dm[i] * (dp[i] * (s - sm[i]))
    v = []
    for k in (0, 1):
      y = C[i, k, 1]
      x = C[i, k, 0] + y * slope
      v.append(x * delta + (y + x * pi) * da)
    inc = stack([D2[:, :, k] * v[0][:, None] + D2[:, :, k + 1] * v[1][:, None] for k in (0, 1)], axis=2)
    x = J[:, 0, 0] + J[:, 0, 1] * slope
    s1 = meet(c["s1"][i] + (x * delta + (J[:, 0, 1] + x * pi) * da), b["s1"])
    J = meet(c["J"][i] + to_st_basis(inc, b["B0"]), J)
    m = meet(cone_slopes(poly(rib["dt"], s), TAN_U), b["slopes"])
    assert np.all(J.l <= J.h) and np.all(s1.l <= s1.h) and np.all(m.l <= m.h)
    a0, b0 = s_hat_gradient(s, b["dt"], rib)
    a1, b1 = s_hat_gradient(s1, b["res"], rib)
    x, y = [a1 * J[:, 0, k] + b1 * J[:, 1, k] for k in (0, 1)]
    den = [a0 + b0 * k for k in m]
    assert np.all(den[0].l > 0) and np.all(den[1].l > 0)
    d = hull(*[(x + y * k) / e for k, e in zip(m, den)])
    d = where(nonzero(d), meet(b["df"], positive(d)), b["df"])
    t = c["tau"][i]
    for k in (0, 1):
      t = t + b["gt"][:, k] * v[k]
    t = meet(t, b["tau"])
    assert np.all(d.l <= d.h) and np.all(t.l <= t.h)
    cover(df, j, d)
    cover(tau, j, t)
  z = place(np.arange(N))
  mask = (z.l <= ly["sh_core"].h) & (z.h >= ly["sh_core"].l)
  k = ~mask & ~np.isfinite(df.l)  # never visited
  df[k], tau[k] = 1.0, 0.0
  return df, tau, mask

# ---- The observables in the strip prices of the core, in averaged form.
ETA = 0.90566  # reference value of the exponent: bounds are found for log|f'| - ETA tau and its negative
CAP = 12.0

def strip_prices(rib, core, obs, first=0, cells=None):
  """Upper bounds a of log|f'| - ETA tau and b of its negative on cells of u, obs = (log|f'|, tau, cells of the core).
  In the core the time in the cylinder grows like log(1/distance); a is cut at CAP, and price pays for the rest"""
  sad, L = core.sad, rib["size"]
  assert sad.omega.l > ETA and core.T > 0
  rate = up(up(sad.omega.h - ETA) / sad.mu.l)
  a0 = up(iv_log(*pt(core.pref.h)).h - down(ETA * down(core.t_in.l + core.t_out.l)))
  b0 = up(up(ETA * up(core.t_in.h + core.t_out.h)) - iv_log(*pt(core.pref.l)).l)
  assert CAP > a0
  x = up(up(a0 - CAP) / rate)
  price = up(up(up(iv_exp(*pt(x)).h * rate) * up(sad.du.h / core.dw.l)) / L.l)
  p, t, mask = obs
  have, a, b = np.isfinite(p.h), np.full(len(mask), -np.inf), np.full(len(mask), -np.inf)
  a[have], b[have] = up(p.h[have] - down(ETA * t.l[have])), up(up(ETA * t.h[have]) - p.l[have])
  # cells of the core: times from the distances to s_gam
  j, mid = np.flatnonzero(mask), rib["s_gam"]
  h = ratio(1, cells or len(mask))
  c = from_unit(rib, I(down((first + j) * h.l), up((first + j + 1) * h.h)))
  far = up(np.maximum(up(c.h - mid), up(mid - c.l)) + GAP)
  close = down(np.maximum(down(c.l - mid), down(mid - c.h)) - GAP)
  low = down(iv_log(*pt(down(sad.du.l / up(core.dw.h * far)))).l / sad.mu.h)
  b[j] = np.maximum(b[j], up(b0 - down(down(sad.omega.l - ETA) * np.maximum(core.T, low))))
  k, cost = close > 0.0, np.full(len(j), CAP)
  high = up(iv_log(*pt(up(sad.du.h / down(core.dw.l * close[k])))).h / sad.mu.l)
  assert np.all(high >= 0)
  cost[k] = np.minimum(CAP, up(a0 + up(up(sad.omega.h - ETA) * high)))
  a[j] = np.maximum(a[j], cost)
  return a, b, price

def coarse(w, n):
  """means of w over n equal groups, and bounds of the variation of the primitive of the rest"""
  u = w.reshape(n, -1)
  m, S, err = u.shape[1], izeros(n), np.zeros(n)
  for x in u.T:
    S = S + x
  S = out(S.l / m, S.h / m)
  for x in u.T:
    err = up(err + np.maximum(up(S.h - x), up(x - S.l)))
  return S.h, up(err / (2 * m * n))

def cell_logarithms(rib, ly, pre, obs, factor, fine):
  """On N * factor cells of u: the mean w of |f'| over a cell is known from the preimages; use = where it is, log w,
  and rest = bound of the second-order remainder of log|f'| - log w - (|f'| - w)/w. The first-order part is a total
  derivative: P bounds its primitive, E its jumps between cells"""
  A, B = pre
  n, L = ly["N"] * factor, rib["size"]
  h, i = ratio(1, n), np.arange(n + 1)
  d, _, mask = obs
  use = ~mask.reshape(n, -1).any(axis=1)
  d = I(np.where(use, d.l.reshape(n, -1).min(axis=1), 0.0), np.where(use, d.h.reshape(n, -1).max(axis=1), 1e8))
  x = out(i * h.l, i * h.h)
  side = np.where(x.h[1:] < A.l[0], -1, 1)
  assert L.l > 0
  z = from_unit(rib, x)
  k = (z.l > up(rib["s_min"] + 0.001)) & (z.h < down(rib["s_max"] - 0.001))
  use &= k[:-1] & k[1:]
  assert np.all(np.where(side < 0, z.h[1:] < ly["sh_core"].l, z.l[:-1] > ly["sh_core"].h)[use])
  # values of f at the cell ends, from the preimages inside the two neighboring cells
  F = I(np.zeros(n + 1), np.ones(n + 1))
  for X, sg in ((A, -1), (B, 1)):
    i = np.clip(np.floor(down(X.l * n)).astype(int), 0, n - 1)
    j = np.flatnonzero(use[i] & (side[i] == sg) & (X.h < x.l[i + 1]) & (X.l > x.h[i]))
    i = i[j]
    for t, gap, right in ((i, X[j] - x[i], False), (i + 1, x[i + 1] - X[j], True)):
      g = out(gap.l * d.l[i], gap.h * d.h[i])
      f = x[j * factor] + g if right == (sg > 0) else x[j * factor] - g
      np.maximum.at(F.l, t, f.l)
      np.minimum.at(F.h, t, f.h)
  assert np.all(F.l <= F.h)
  y = F.mid()
  err = up(np.maximum(y - F.l, F.h - y))
  w = n * out(y[1:] - y[:-1], y[1:] - y[:-1])
  w = where(side > 0, w, -w)
  use &= (w.l > 0.5) & (np.maximum(err[1:], err[:-1]) < 1e-6)
  w = where(use, w, 1.0)
  q = out(d.l / w.h, d.h / w.l)  # |f'| / w
  width = up(np.maximum(1.0 - q.l, q.h - 1.0))
  low, high = up(up(q.l - 1) - iv_log(*pt(np.maximum(q.l, 0.01))).l), up(up(q.h - 1) - iv_log(*pt(q.h)).l)
  rest = np.maximum(np.maximum(0.0, low), high)
  use &= (width < 0.14) & (rest < 0.004) & (q.l > 0.1) & np.repeat(fine, factor)
  b = up(1.0 / w.l)
  P = np.where(use, up(up(b * np.maximum(err[1:], err[:-1])) + up(width / (2 * n))), 0.0)
  v = I(down(1.0 / w.h), b)
  v = where(use, where(side > 0, v, -v), 0.0)
  jump = up(np.maximum(up(np.r_[0.0, v.h] - np.r_[v.l, 0.0]), up(np.r_[v.h, 0.0] - np.r_[0.0, v.l])))
  assert not use[0] and not use[-1] and jump[0] <= 1e-12 and jump[-1] <= 1e-12
  return use, iv_log(*w), rest, P, up(jump[:-1] * err[:-1]), w

def primitives(rib, ly, pre, obs, factor=16):
  """cell_logarithms on N cells, near s_gam on 16 N cells; everything is given on 16 N cells, P and E on N"""
  n = ly["N"]
  s = rib["sh_min"] + (rib["sh_max"] - rib["sh_min"]) * (np.arange(n) + 0.5) / n
  fine = np.abs(s - rib["s_gam"]) < 0.05
  a, b = cell_logarithms(rib, ly, pre, obs, 1, ~fine), cell_logarithms(rib, ly, pre, obs, factor, fine)
  far, near = np.repeat(a[0], factor), b[0]
  assert not np.any(far & near)
  wide = lambda X: X.map(np.repeat, factor)
  E = a[4]
  for x in b[4].reshape(n, factor).T:
    E = up(E + x)
  return (far | near, where(near, b[1], wide(a[1])), np.where(near, b[2], np.repeat(a[2], factor)),
    np.maximum(a[3], b[3].reshape(n, factor).max(axis=1)), E, where(near, b[5], wide(a[5])))

def secants(rib, core, q, ly, pre, obs, grid, factor=24):
  """Strip prices near s_gam on a grid 24 times finer: there f' is monotone on both branches (core_monotone, and the sign
  of the second derivative in the collar), so secants through the preimages bound it"""
  mid, sad, n = rib["s_gam"], core.sad, ly["N"]
  X = I(down(mid - 0.003), up(mid + 0.003))
  k = (q["s1"].l <= X.h) & (q["s1"].h >= X.l)
  v = along(q["J"][k], cone_slopes(poly(rib["dt"], q["s"][k]), TAN_U))
  m, t = v[1] / v[0], poly(rib["dt"], X)
  assert core.s1.h < X.l and np.max(mag(q["res"][k])) < 0.00011
  assert np.min(m.l) > 0.24 and np.max(m.h) < 0.27 and t.l > 0.24 and t.h < 0.27
  assert top(mag(poly(rib["p"], core.s))) < 0.013 and mag(poly(rib["p"], X)) < 0.014
  size, ix = len(obs[2]), np.flatnonzero(obs[2])
  assert len(ix) > 0 and np.all(np.diff(ix) == 1)
  p, t, mask = [x[ix].map(np.repeat, factor) for x in obs[:2]] + [np.repeat(obs[2][ix], factor)]
  c, h = np.flatnonzero(mask), ratio(1, size * factor)
  i = c + ix[0] * factor
  u = out(i * h.l, (i + 1) * h.h)
  s = from_unit(rib, u)
  assert np.all(s.l > up(mid - 0.001)) and np.all(s.h < down(mid + 0.001)) and rib["t_pad"] == 0.003
  mask[c[(s.l > up(mid + 0.00043)) | (s.h < down(mid - 0.00043))]] = False
  lim = I(up(up(mid - CORE) + 1e-5), down(down(mid + CORE) - 1e-5))
  for side, V in zip((-1, 1), pre):
    z = from_unit(rib, V)
    if side > 0:
      good, close, usable, U = (z.l > up(mid + GAP)) & (z.h < lim.h), down(s.l - mid), s.h < lim.h, u
    else:
      good, close, usable, U, V = (z.h < down(mid - GAP)) & (z.l > lim.l), down(mid - s.h), s.l > lim.l, -u, -V
    sub = np.flatnonzero(usable & (close > 3.15e-7))
    lo, hi = np.zeros(len(sub)), np.full(len(sub), np.inf)
    for m in (1, 2, 4, 8, 16, 32, 64):  # secants over m cells of the image, to the right and to the left of the cell
      j = np.flatnonzero(good[m:] & good[:-m])
      a, b, w = V[j], V[j + m], ratio(m, n)
      d = b - a
      assert np.all(d.h > 0) and np.all(np.diff(a.l) >= 0) and np.all(np.diff(b.h) >= 0)
      low = down(w.l / d.h)
      high = np.where(d.l > 0, up(w.h / np.where(d.l > 0, d.l, 1.0)), np.inf)
      lo = np.maximum(lo, np.r_[np.maximum.accumulate(low[::-1])[::-1], 0.0][np.searchsorted(a.l, U.h[sub], side="right")])
      hi = np.minimum(hi, np.r_[np.inf, np.minimum.accumulate(high)][np.searchsorted(b.h, U.l[sub], side="left")])
    k = (lo > 0.0) & np.isfinite(hi)
    assert np.all(lo[k] <= hi[k])
    sub = sub[k]
    i = c[sub]
    mask[i], p[i] = False, I(lo[k], hi[k])
    # time in the cylinder from the distance to s_gam
    far = up(np.maximum(up(s.h[sub] - mid), up(mid - s.l[sub])) + GAP)
    high = up(iv_log(*pt(up(sad.du.h / down(core.dw.l * down(close[sub] - GAP))))).h / sad.mu.l)
    low = np.maximum(core.T, down(iv_log(*pt(down(sad.du.l / up(core.dw.h * far)))).l / sad.mu.h))
    T = out(down(core.t_in.l + core.t_out.l) + low, up(core.t_in.h + core.t_out.h) + high)
    t[i] = constrain_times(grid, s.l[sub], s.h[sub], T)
  k = np.isfinite(p.h)
  assert np.all(mask | fin(p)) and np.all(p.l[k] > 0.0) and np.all(t.l[k] <= t.h[k])
  p[k] = iv_log(*p[k])
  a, b, _ = strip_prices(rib, core, (p, t, mask), ix[0] * factor, size * factor)
  assert np.all(np.isfinite(a + b))
  (a, da), (b, db) = coarse(a, len(ix)), coarse(b, len(ix))
  return ix, a, b, up(up(da * len(ix)) / size), up(up(db * len(ix)) / size)

def half_sum(X, Y):
  return out(down(down(X.l) + down(Y.l)) / 2, up(up(X.h) + up(Y.h)) / 2)

def halfway(rib, ly, pre):
  """preimages of j/(2N): interpolation between neighbors with the second derivative, and near s_gam convexity"""
  n, mid = ly["N"], rib["s_gam"]
  assert rib["size"].h < 20 and 24000 <= n < 2 ** 24
  i, res = np.arange(n), []
  j = i + 1
  for X, side in zip(pre, (-1, 1)):
    H = hull(X[i], X[j])
    d, z = ly["g"] * ly["sd"], from_unit(rib, H)
    d = d if side > 0 else -d
    k = (z.l > up(rib["s_min"] + 0.001)) & (z.h < down(rib["s_max"] - 0.001)) & (up(H.h - H.l) <= down(12.0 / n))
    k = np.flatnonzero(k & (z.h < ly["sh_core"].l if side < 0 else z.l > ly["sh_core"].h))
    a, b = np.maximum(0, np.floor(down(H.l[k] * n)).astype(int)), np.minimum(n - 1, np.floor(up(H.h[k] * n)).astype(int))
    assert np.all(a <= b) and np.all(b - a <= 14)
    D = d[a]
    for m in range(1, 15):
      D = hull(D, d[np.minimum(b, a + m)])
    c = 1.0 / (8.0 * n * n)
    H[k] = meet(H[k], half_sum(X[k], X[k + 1]) - out(c, c) * D)
    # the branch y -> u is convex or concave near s_gam
    V, z = X if side > 0 else -X, from_unit(rib, X)
    k = (z.l > up(mid + GAP)) & (z.h < down(mid + 0.00045)) if side > 0 else (z.h < down(mid - GAP)) & (z.l > up(mid - 0.00045))
    a = np.flatnonzero(k[i] & k[j])
    b, low = a + 1, V.l[a].copy()
    high = half_sum(V[a], V[b]).h
    for m in (1, 2, 4, 8, 16, 32, 64):
      for t, x in ((a - m, a), (b + m, b)):
        inner = (t >= 0) & (t <= n)
        t = t.clip(0, n)
        inner &= k[t]
        v = down(V.l[x] + down(down(down(V.l[x] - V.h[t])) / (2 * m)))
        low[inner] = np.maximum(low[inner], v[inner])
    v = I(low, high)
    H[a] = meet(H[a], v if side > 0 else -v)
    assert np.all(H.l <= H.h)
    Z = nans(2 * n + 1)
    Z[::2], Z[1::2] = X, H
    res.append(Z)
  return res

def doubled(ly):
  """the same data on 2 N cells"""
  h = {k: v.map(np.repeat, 2) if isinstance(v, I) and np.ndim(v.l) else np.repeat(v, 2) if np.ndim(v) else v for k, v in ly.items()
    if k != "sh_core"}
  return dict(h, N=2 * ly["N"], j=I(2 * h["j"].l, 2 * h["j"].h + 1), sh_core=ly["sh_core"])

# ---- The dual problem on the N cells.
class Envelope:
  """Upper bounds of the integral of an observable w over all invariant measures of f. For a function v on the cells,
  integral of w <= max over the cells of w + mean of v(f) - v. f is known through the preimages of the cell ends: every
  cell is cut into pieces (lengths in units of 2^-26 cells), each with the list of cells (options) it can be mapped to.
  Second-order terms: w and v are not constant on a cell, their primitives have amplitude b (up and down), which is
  transported by the same map with the weight g = 1/|f'| and enters v(f) through c = a fixed part of the distortion."""
  unit, scale = 1 << 26, 1 << 25

  def __init__(self, ly, pre):
    N, unit, lo, hi = ly["N"], self.unit, ly["j"].l, ly["j"].h
    self.N = N
    parts = [[] for _ in range(N)]
    (A, B), (C, D) = pre  # cell j has the preimages [A[j+1], B[j]] on the left and [C[j], D[j+1]] on the right branch
    for x, y in ((A[1:], B[:-1]), (C[:-1], D[1:])):
      l = np.maximum(0, np.floor(down(x * N) * unit).astype(np.int64)).tolist()
      r = np.minimum(N * unit, np.ceil(up(y * N) * unit).astype(np.int64)).tolist()
      for j, (a, b) in enumerate(zip(l, r)):
        for i in range(a // unit, (b - 1) // unit + 1):
          p, q = max(0, a - i * unit), min(unit, b - i * unit)
          if p < q and lo[i] <= j <= hi[i]:
            parts[i].append((p, q, j))
    first, lengths, options, offset, cells = [], [], [], [], []
    for i, col in enumerate(parts):
      first.append(len(lengths))
      cuts = sorted({0, unit}.union(p for p, q, j in col).union(q for p, q, j in col))
      events = sorted([(p, 1, (j, k)) for k, (p, q, j) in enumerate(col)] + [(q, -1, (j, k)) for k, (p, q, j) in enumerate(col)],
        reverse=True)
      active = set()
      for l, r in zip(cuts, cuts[1:]):
        while events and events[-1][0] == l:
          _, d, j = events.pop()
          (active.add if d > 0 else active.remove)(j)
        lengths.append(r - l)
        offset.append(len(options))
        cells.append(i)
        options.extend((j for j, k in sorted(active)) if active else range(lo[i], hi[i] + 1))
    self.ix, self.cells, self.options, self.offset = (np.array(x) for x in (first, cells, options, offset))
    self.lengths = np.array(lengths, dtype=np.int64)
    assert np.all(np.add.reduceat(self.lengths, self.ix) == unit)
    self.pieces = self.lengths / unit
    g, sd = ly["g"], ly["sd"]
    self.gamma, self.core = ly["g_core"], ly["core"]
    self.rate = up(np.max(g.h) + self.gamma)
    assert self.rate < 1.0 and np.all(g.h > 0) and np.all((0 <= g.l) & (g.l <= g.h)) and np.all(sd.l <= sd.h)
    number = np.diff(np.r_[self.offset, len(self.options)])
    self.origin, self.wings, self.gpiece = np.repeat(self.cells, number), ly["wings"][self.cells], g.h[self.cells]
    assert np.all((self.wings > 0) & (self.wings <= 3))
    slope = I(np.where(ly["wings"] == 2, g.l, -g.h), np.where(ly["wings"] == 1, -g.l, g.h))  # of 1/f'
    # c: approximate solution of c = mean over the preimages of (sd + slope c), any value is allowed
    share = np.repeat(self.pieces / number, number)
    transfer = lambda t: np.bincount(self.options, weights=share * t[self.origin], minlength=N)
    mass = np.ones(N)
    for _ in range(60):
      mass = transfer(mass)
    target, c = np.clip((sd.l + sd.h) / 2, -50.0, 50.0), np.zeros(N)
    for _ in range(36):
      c = transfer(mass * (target + 0.5 * (slope.l + slope.h) * c)) / np.maximum(1e-5, mass)
    c = self.c = np.clip(c, -80.0, 80.0)
    assert np.all(np.isfinite(c))
    x = sd + slope * c
    self.plus = np.maximum(0.0, up(x.h[self.origin] - c[self.options]))
    self.minus = np.maximum(0.0, up(c[self.options] - x.l[self.origin]))

  def image(self, v):
    return np.maximum.reduceat(v[self.options], self.offset)

  def average(self, v):
    return np.add.reduceat(self.pieces * v, self.ix)

  def largest(self, v):
    return np.maximum.reduceat(v, self.ix)

  # In what follows exact = True means outward rounding and integers, False plain floating point for the search.
  def drift(self, b, exact):
    """largest contribution of the rest of the distortion to v(f), for each option"""
    z = np.maximum(self.plus * b[0][self.options], self.minus * b[1][self.options])
    if exact:
      z = up(z)
      assert np.all((z >= 0) & (z < 128.0))
      return np.ceil(z * self.scale).astype(np.int64)
    return z

  def amplitude(self, b, primitive, extra, tail, exact):
    """amplitudes that b must exceed: own primitive of w (extra), image of b with weight g, core (gamma, tail)"""
    p, m = self.image(b[0]), self.image(b[1])
    both = np.maximum(p, m)
    core = self.gamma * np.max(self.largest(both)[self.core])
    r = [np.where(self.wings == 1, x, np.where(self.wings == 2, y, both)) * self.gpiece for x, y in ((m, p), (p, m))]
    if exact:
      return np.stack([up(up(extra + up(tail + up(core))) + self.largest(up(up(x) + y))) for x, y in zip(r, primitive)])
    return np.stack([extra + (tail + core) + self.largest(x + y) for x, y in zip(r, primitive)])

  def metrics(self, v, b, exact):
    """v (rounded), mean of v(f) over the cells, extremes of its primitive, their part multiplied by c"""
    if exact:
      assert np.all(np.abs(v) < 256.0) and np.all((b >= 0) & np.isfinite(b))
      v = np.rint(v * self.scale).astype(np.int64)
    z = np.maximum.reduceat(v[self.options] + self.drift(b, exact), self.offset)
    if exact:
      assert np.max(abs(z)) < 2 ** 33
      total = np.add.reduceat(z * self.lengths, self.ix)
      steps = np.cumsum((z - (total // self.unit)[self.cells]) * self.lengths)
      mean, v = up(total.astype(float) / (self.unit * self.scale)), v / self.scale
    else:
      mean = self.average(z)
      steps = np.cumsum((z - mean[self.cells]) * self.pieces)
    right = steps - np.r_[0, steps[self.ix[1:] - 1]][self.cells]
    left = np.r_[0, right[:-1]]
    left[self.ix] = 0
    ends = (-np.minimum(left, right), np.maximum(left, right))
    if exact:
      assert left.dtype == right.dtype == np.int64
      prim = [up(up((x + self.unit).astype(float) / (self.unit * self.scale)) / self.N) for x in ends]
      area = np.add.reduceat((left // self.unit + right // self.unit) * self.lengths, self.ix)
      assert area.dtype == np.int64
      y = area.astype(float) / (2 * self.unit)
      gain = (-self.c * I(down(down(down(y) - 1.0) / self.scale / self.N), up(up(up(y) + 1.0) / self.scale / self.N))).h
      charge = up(up(abs(self.c) * self.largest(np.maximum(*prim))) / self.N)
    else:
      prim = [x / self.N for x in ends]
      gain = -self.c * self.average(0.5 * (left + right)) / self.N
      charge = abs(self.c) * self.largest(np.maximum(*prim)) / self.N
    assert np.all(charge >= 0)
    return v, mean, prim, gain, charge

  def change(self, b, extra, tail, gain, charge, exact):
    """what the choice of c adds to w"""
    core = self.gamma * np.max(self.largest(self.image(np.maximum(b[0], b[1])))[self.core])
    if exact:
      return up(gain + up(abs(self.c) * up(up(extra + charge) + up(tail + up(core)))))
    return gain + abs(self.c) * (extra + charge + tail + core)

  def bound(self, w, tail=0.0, extra=0.0):
    """Upper bound of the integral of w. extra: amplitude of the primitive of the part of w that is not constant on
    the cells; tail: the same for the part above CAP in the core"""
    b, v, add = np.zeros((2, self.N)), np.zeros(self.N), np.zeros(self.N)
    for _ in range(10):
      d = self.drift(b, False)
      for _ in range(70):
        new = w + add + self.average(np.maximum.reduceat(v[self.options] + d, self.offset))
        new -= new[self.N // 3]
        change, v = np.max(abs(new - v)), new
        if change < 1e-10:
          break
      v, mean, prim, gain, charge = self.metrics(v, b, False)
      last = b.copy()
      for _ in range(100):
        new = np.maximum(0.0, self.amplitude(b, prim, extra + charge, tail, False))
        if np.max(abs(new - b)) < 1e-13:
          break
        b = new
      add = self.change(b, extra, tail, gain, charge, False)
      if np.max(abs(b - last)) < 1e-12:
        break
    for _ in range(6):  # now rigorously, with b enlarged until it satisfies its inequality
      v, mean, prim, gain, charge = self.metrics(v, b, True)
      need = self.amplitude(b, prim, up(extra + charge), tail, True)
      if np.all(b >= need):
        break
      b += 1e-10 + 1.02 * np.max(up(need - b)) / (1.0 - self.rate)
    else:
      raise AssertionError("amplitudes not certified")
    assert np.all((b >= 0) & np.isfinite(b))
    return float(np.max(up(up(up(w + self.change(b, extra, tail, gain, charge, True)) + mean) - v)))

def exponent(rib, core, ly, pre, obs, info, center):
  """Enclosure of the Lyapunov exponent = (integral of log|f'|) / (integral of the return time tau)"""
  n, proof = ly["N"], Envelope(ly, pre)
  tau = -proof.bound(-ly["tau"])
  assert tau > 0.5
  use, log, rest, P, E, w = info
  p, t, mask = obs
  p, sub, m = p.copy(), len(mask) // n, len(mask) // len(use)
  assert len(mask) % len(use) == 0 and not mask.reshape(len(use), -1).any(axis=1)[use].any()
  for j in range(0, len(mask), 65536):
    i = np.arange(j, min(j + 65536, len(mask)))
    g = i // m
    k = i[~use[g] & np.isfinite(p.h[i])]
    p[k] = iv_log(*p[k])
    # where the mean w of |f'| is known: log|f'| <= log w + (|f'| - w)/w - (second-order term), at most rest away
    k = use[g]
    i, g = i[k], g[k]
    q = out(p.l[i] / w.h[g], p.h[i] / w.l[g])
    assert np.all(q.l > 0)
    cost = up(up(np.maximum(1.0 - q.l, q.h - 1.0)) / np.minimum(1.0, q.l))
    cost = np.minimum(rest[g], up(up(cost * cost) * 0.5))
    gap = np.maximum(0.0, down(np.maximum(q.l - 1.0, 1.0 - q.h)))
    gain = np.maximum(0.0, down(down(np.maximum(0.0, down(gap / np.maximum(1.0, q.h))) ** 2) * 0.5))
    empty = t.l[i] == 0
    gain[empty], cost[empty] = 0.0, rest[g[empty]]
    assert np.all(gain <= cost)
    p[i] = out(log.l[g] - cost, log.h[g] - gain)
  a, b, price = strip_prices(rib, core, (p, t, mask))
  ix, a[mask], b[mask], da, db = center
  assert np.array_equal(ix, np.flatnonzero(mask))
  bounds = []
  for x, dx, tail in ((a, da, price), (b, db, 0.0)):
    x, dev = coarse(x, n)
    local = np.zeros(n)
    np.maximum.at(local, ix // sub, dx)
    assert np.all(np.isfinite(x))
    bounds.append(up(max(0.0, proof.bound(up(x + up(n * E)), tail, up(up(dev + local) + up(P + E)))) / tau))
  print("return time at least", tau, "deviations", *bounds, file=sys.stderr)
  return out(ETA - bounds[1], ETA + bounds[0])

def decimals(X, digits=9):
  """the interval X rounded outwards to decimals"""
  s = 10 ** digits
  l, h = math.floor(Fraction(float(X.l)) * s), math.ceil(Fraction(float(X.h)) * s)
  assert 0 < l < h < s
  return [f"0.{l:0{digits}d}", f"0.{h:0{digits}d}"]

def main():
  if not __debug__:
    raise RuntimeError("the assertions are part of the proof")
  np.seterr(over="raise")
  start = time.time()
  def say(what):
    print(f"{what}: {time.time() - start:.0f} s", file=sys.stderr, flush=True)
  rib = make_ribbon()
  core = core_entry(rib, saddle_cylinder())
  col = collar(rib, core)
  say("collar")
  q = join([bulk(rib), col])
  q = pick(q, np.argsort(q["s"].l))
  say("strip")
  ly = distortion(rib, core, q, 32000)
  c = centers(rib, q)
  improve_residual(rib, q, c)
  obs = refine(rib, core, q, c, ly, 192, True)
  say("fine grid")
  pre = preimages(rib, core, q, ly)
  center = secants(rib, core, q, ly, pre, obs, saddle_times(rib))
  say("preimages")
  pre, twice = halfway(rib, ly, pre), doubled(ly)
  info = primitives(rib, twice, pre, refine(rib, core, q, c, twice, 16, False))
  X = exponent(rib, core, twice, pre, obs, info, center)
  say("end")
  print(json.dumps(dict(interval=decimals(X))))

if __name__ == "__main__":
  main()
