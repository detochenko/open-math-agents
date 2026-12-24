#!/usr/bin/env python3
"""Free energy per electron of the unpolarised uniform electron gas, r_s = 2, k_B T = E_F, thermodynamic limit, Hartree.

lower(): right-hand side of Theorem A of README.md (all free functions are constant on cells, every cell is bounded in the
         unfavourable direction).
upper(): right-hand side of Theorem B of README.md (sums of Gaussians in closed form and three one-dimensional integrals).
Section numbers refer to README.md.  NumPy only, one core, no input files.
"""
import json, time
import numpy as np
from math import pi, sqrt, exp, log, comb, erfc, factorial

np.seterr(all='ignore')                       # finiteness is checked explicitly
n = 3/(32*pi)                                 # density for r_s = 2
T = (3*pi**2*n)**(2/3)/2                      # k_B T = E_F
beta = 1/T
EPS = 1e-10                                   # allowance for rounding in every Fourier transform (4.1)


def require(ok, what):
    if not bool(ok): raise SystemExit('check failed: ' + what)


# ------------------------------------------------------------------------------------------------------------ lower end
def grid(spec):
    g = [np.zeros(1)]
    for h, end in spec:
        a = g[-1][-1]; m = int(round((end-a)/h)); g.append(a+(end-a)*np.arange(1, m+1)/m)
    return np.concatenate(g)


def ball(x):
    """(sin x - x cos x)/x^3"""
    y = x*x
    return np.where(x < .3, 1/3-y/30+y*y/840-y**3/45360+y**4/3991680, (np.sin(x)-x*np.cos(x))/(x*y))


def transform(coef, edge, at, norm):
    """norm * sum_j coef_j * int_{edge_j}^{edge_j+1} sin(px)/(px) x^2 dx for all p in 'at' (columns of coef separately)"""
    zero = np.zeros((1,)+coef.shape[1:]); d = np.concatenate([zero, coef])-np.concatenate([coef, zero])
    size = norm*(abs(d)*edge[:, None]**3).sum(0).max()
    require(size*(2e-14+3e-16*(len(edge)+20)) < EPS, 'rounding of the transform')
    return norm*np.concatenate([(ball(np.multiply.outer(at[i:i+256], edge))*edge**3) @ d for i in range(0, len(at), 256)])


def cells(v, e):
    """range on every cell from the values at the edges; e bounds h^2/8 * sup|second derivative|"""
    return np.minimum(v[:-1], v[1:])-e-EPS, np.maximum(v[:-1], v[1:])+e+EPS


def lower(par, qspec, zspec, show=False):
    R, d1, mu, gs, gK, d2, eps = par
    th1, th2 = 1/(1-d1), 1/(1-d2)
    # ideal gas: trapezoidal sums in k (4.2)
    h = .02; k = h*np.arange(1, 700); w = beta*(k*k/2-mu)
    f = 1/(1+np.exp(w)); g = .5/np.cosh(w/2); wk = h*k*k/(2*pi**2)
    P0 = beta/(6*pi**2)*h*(k**4*f).sum()                                    # int_k ln(1+e^{-w})
    z = grid(zspec); hz = np.diff(z); vol = 4*pi/3*np.diff(z**3)
    J = np.sinc(np.outer(z, k)/pi); K = J@(wk*f); s = J@(wk*g)

    def square(v, m2):                                                      # lower bound of v^2 on the cells, |v''| <= m2/3
        a = np.minimum(abs(v[:-1]), abs(v[1:]))-hz**2*m2/24-1e-13
        return np.where((v[:-1]*v[1:] > 0) & (a > 0), a, 0)**2
    a_s = square(s, (wk*g*k*k).sum()); a_K = square(K, (wk*f*k*k).sum()); b_s = gs*a_s; b_K = gK*a_K
    # momentum cells
    q = grid(qspec); hq = np.diff(q); dq = np.diff(q**3)/(6*pi**2)

    def B(bs, bK):                                                          # range of B_+ and B_- on the q cells
        F = transform(np.stack([bs, bK], 1), z, q, 4*pi); m = [(vol*x*z[1:]**2).sum() for x in (bs, bK)]
        s0, k0 = (vol*bs).sum(), (vol*bK).sum(); sl, sh = cells(F[:, 0], hq**2/24*m[0]); kl, kh = cells(F[:, 1], hq**2/24*m[1])
        lo = np.array([2*(s0+sl), 2*(s0-np.minimum(sh, s0))])+2*(k0-np.minimum(kh, k0))
        return np.maximum(lo-EPS, 0), np.array([2*(s0+sh), 2*(s0-sl)])+2*(k0-kl)+EPS

    def variances(C):                                                       # ranges of sigma_s^2, sigma_K^2 on the z cells
        c0 = (dq*C).sum(); c = transform(C.T, q, z, 1/(2*pi**2)); e = hz**2/24*(dq*C*q[1:]**2).sum()
        return cells(c0+c[:, 0]-c[:, 1], e), cells(c0-c[:, 0]-c[:, 1], e)
    v = 3*ball(q*R); v = np.where(v[:-1]*v[1:] > 0, np.maximum(np.minimum(abs(v[:-1]), abs(v[1:]))-(R*hq)**2/40-EPS, 0), 0)
    u = 2*pi*beta*v**2/q[1:]**2                                             # lower bound of (beta/2) vhat F on the cells
    # ---- first scale
    Bl, Bh = B(b_s, b_K); C = np.minimum(1/(1/u+Bh), (1-d1)/Bh)*(1-1e-12); (sl, sh), (tl, th) = variances(C)
    tl = np.maximum(tl, 0); require(sl.min() > .1 and np.isfinite(sh).all() and C.min() >= 0, 'variances of the first scale')
    part = [.5*(dq*np.log1p(-C*Bl)).sum()]
    #      K family
    x = .25*np.arange(-60, 61); r = np.sqrt(th)[:, None]*x
    M = (np.exp(-d1*x*x/2-(1-d1)/gK*(1-np.cos(r))/th[:, None])).sum(1)*.25/sqrt(2*pi)
    L = np.log(M+np.array([erfc(2*pi*sqrt(d1/(2*t))) for t in th])/sqrt(d1)+1e-10)
    part.append((vol*2*th1*b_K*np.maximum(th*L, tl*L)).sum())
    #      s family: M(t) = d1^{-1/2} e^{-kappa} (I_0 + 2 sum_m I_m(kappa) e^{-m^2 sigma^2/(2 d1)} cos mt)
    kap = (1-d1)/(gs*sh); m = np.arange(13)
    co = np.array([sum((kap/2)**(2*j+i)/(factorial(j)*factorial(i+j)) for j in range(25)) for i in m])
    co *= np.exp(-np.multiply.outer(m*m, sh)/(2*d1)); co[1:] *= 2
    require(kap.max() < 1 and ((co[1:]*np.cosh(1.2*m[1:])[:, None]).sum(0)/co[0]).max() < .8, 'N has no zero for |Im t| <= 1.2')
    N0 = co.sum(0); Npi = (co*(-1.)**m[:, None]).sum(0); base = -.5*log(d1)-kap+.5*np.log(sh/sl)
    L0 = base+np.log(N0)+1e-12; Lm = np.maximum(0, -(base+np.log(Npi))+1e-12)
    part.append((vol*2*th1*b_s*(sh*L0+(sh-sl)*Lm)).sum())
    # ---- second scale
    curv = (co*(m*m)[:, None]).sum(0)/N0; b2 = eps*th1*b_s*sh*curv
    Bl2, Bh2 = B(b2, 0*b2); rest = np.maximum(u-C/(1-C*Bh)*(1+1e-11), 0)*(1-1e-11)
    C2 = np.where(rest > 0, np.minimum(1/(1/rest+Bh2), (1-d2)/Bh2), 0.)*(1-1e-12); (pl, ph), _ = variances(C2)
    require((C*Bh <= 1-d1).all() and (C2*Bh2 <= 1-d2).all() and (C/(1-C*Bh)+C2/(1-C2*Bh2) <= u).all(), 'conditions (2.1) and (2.2)')
    require(pl.min() > .01 and ph.max() < .4 and C2.min() >= 0, 'variances of the second scale')
    part.append(.5*(dq*np.log1p(-C2*Bl2)).sum())
    on = b_s > 0; om = (1-d2)/(eps*curv[on]*ph[on]); x = .1*np.arange(-300, 301); tot = np.zeros(on.sum())
    growth = om*np.log((co*np.cosh(1.2*m)[:, None]).sum(0)/N0)[on]
    require(growth.max() < 30 and d2 > .08, 'majorant of the integrand of the second scale')
    for i in range(0, len(x), 50):
        t = np.sqrt(ph[on])[:, None]*x[i:i+50]; Nt = sum(co[j][on][:, None]*np.cos(j*t) for j in m)
        tot += np.exp(-d2*x[i:i+50]**2/2+om[:, None]*np.log(Nt/N0[on][:, None])).sum(1)
    L2 = np.log(tot*.1/sqrt(2*pi)+1e-10)+.5*np.log(ph[on]/pl[on])
    part.append((vol[on]*2*th2*b2[on]*np.maximum(ph[on]*L2, pl[on]*L2)).sum())
    # ---- result
    const = -3/(5*R)-n*2*pi*R*R/5; ideal = mu-2*T/n*P0; part = [-T/n*x for x in part]; res = const+ideal+sum(part)
    require(np.isfinite(res), 'finite lower end')
    if show:
        print('lower end: %d momentum cells, %d distance cells' % (len(hq), len(hz)))
        for name, x in zip(('-v1(0)/2 - n int v2/2', 'ideal gas', 'first scale, determinant', 'first scale, K family', 'first scale, s family',
                            'second scale, determinant', 'second scale, s family'), [const, ideal]+part): print('   %-28s %10.6f' % (name, x))
        print('   sigma_s^2 in [%.4f, %.4f] and [%.4f, %.4f]' % (sl.min(), sh.max(), pl.min(), ph.max()))
        print('   sum %.7f' % res)
    return res-1e-8


# ------------------------------------------------------------------------------------------------------------ upper end
# a sum of Gaussians sum_i c_i exp(-p_i r^2) is stored as a pair (c, p)
def mul(f, g): return np.multiply.outer(f[0], g[0]).ravel(), np.add.outer(f[1], g[1]).ravel()
def add(*fs): return np.concatenate([f[0] for f in fs]), np.concatenate([f[1] for f in fs])
def sc(a, f): return a*f[0], f[1]
def at0(f): return float(f[0].sum())
def I3(f): return float((f[0]*(pi/f[1])**1.5).sum())                        # int f d^3r
def I5(f): return float((1.5*f[0]/f[1]*(pi/f[1])**1.5).sum())               # int r^2 f d^3r
def Ic(f): return float((2*pi*f[0]/f[1]).sum())                             # int f/r d^3r
ONE = (np.ones(1), np.zeros(1))


def pack(f):
    p, i = np.unique(np.round(f[1], 13), return_inverse=True)
    return np.bincount(i.ravel(), f[0]), p


def chain(K, fs, ends=False):
    """int K(x1-x2) K(x2-x3) ... K(xm-x1) f_1(x1) ... f_m(xm) as Gaussians of |r|; f_i = (c, p, p') means c exp(-p x^2 - p'(x-r)^2).
    ends=True: int K(r-x1) f_1(x1) K(x1-x2) ... f_m(xm) K(xm-r)."""
    m = len(fs); links = m+1 if ends else m
    ix = np.indices([len(K[0])]*links+[len(f[0]) for f in fs]).reshape(links+m, -1); N = ix.shape[1]
    a = [K[1][ix[i]] for i in range(links)]; amp = np.prod([K[0][ix[i]] for i in range(links)], 0)
    M = np.zeros((N, m, m)); b = np.zeros((N, m)); c = np.zeros(N)
    for i, f in enumerate(fs):
        j = ix[links+i]; amp = amp*f[0][j]; M[:, i, i] += f[1][j]+f[2][j]; b[:, i] += f[2][j]; c += f[2][j]
    if ends:
        for i in range(m): M[:, i, i] += a[i]+a[i+1]
        for i in range(m-1): M[:, i, i+1] -= a[i+1]; M[:, i+1, i] -= a[i+1]
        b[:, 0] += a[0]; b[:, m-1] += a[m]; c += a[0]+a[m]
    elif m > 1:
        for i in range(m):
            j = (i+1) % m; M[:, i, i] += a[i]; M[:, j, j] += a[i]; M[:, i, j] -= a[i]; M[:, j, i] -= a[i]
    sol = np.linalg.solve(M, b[..., None])[..., 0]
    return amp*(pi**m/np.linalg.det(M))**1.5, np.maximum(c-(b*sol).sum(1), 0)


def moment(c, a, m):
    """int_k f^m for f(k) = sum_i c_i exp(-a_i k^2/2) (two terms)"""
    j = np.arange(m+1.); b = np.array([comb(m, i) for i in range(m+1)], float)
    return float((b*c[0]**j*c[1]**(m-j)*(2*pi*(j*a[0]+(m-j)*a[1]))**-1.5).sum())


def f_log_f(c, a):
    """upper bound of int_k f ln f: f = c1 e^{-a1 k^2/2}(1 - eta e^{-D k^2/2}), the series of the logarithm is truncated"""
    V = c*(2*pi*a)**-1.5; j = np.arange(1, 90)[:, None]
    return float(log(c[1])*V.sum()-a[1]*(1.5*V/a).sum()-((-c[0]/c[1])**j/j*(c*(2*pi*(a+j*(a[0]-a[1])))**-1.5)).sum())


def maximum(c, a):
    """maximum over k of c1 e^{-a1 k^2/2} - |c0| e^{-a0 k^2/2}; also checks that this is positive"""
    require(c[0] < 0 < c[1] and a[0] > a[1] and c[1] > -c[0], 'shape of the momentum distribution')
    p = a[0]/a[1]; x = min(1., (-c[1]/(c[0]*p))**(1/(p-1)))
    return (c[1]*x+c[0]*x**p)*(1+1e-13)


def upper(cY, aY, cX, aX, d, s, show=False):
    cY, aY, cX, aX, d, s = (np.array(x, float) for x in (cY, aY, cX, aX, d, s)); zero = 0*s
    K = (cY*(2*pi*aY)**-1.5, 1/(2*aY)); nY = at0(K); nX = n-nY              # kernel and density of the down electrons
    cX = cX*nX/float((cX*(2*pi*aX)**-1.5).sum()); KX = (cX*(2*pi*aX)**-1.5, 1/(2*aX)); KX2 = pack(mul(KX, KX))
    h = (d, s); h0 = float(d.sum()); fY = maximum(cY, aY); fX = maximum(cX, aX); lam = fY*h0
    require(fY < 1 and d.min() > 0 and h0 < 1 and nX > 0, 'parameters of the trial state')
    kinetic = lambda V, a: float((1.5*V/a).sum())
    coulomb = lambda V: -.5*Ic(pack(mul(V, V)))
    # quasi-free part (both spins), 4.4
    rest = sum(moment(cY, aY, m)/(m*(m-1)) for m in range(2, 28))+moment(cY, aY, 2)*fY**26/27
    eY = kinetic(K[0], aY)+T*(f_log_f(cY, aY)-nY+rest)+coulomb(K)
    eX = kinetic(KX[0], aX)+T*(f_log_f(cX, aX)-nX)+coulomb(KX)
    # one centre
    A = (d, s, zero); t1 = nY*I3(h); t2 = float(chain(K, [A, A])[0].sum()); t3 = float(chain(K, [A]*3)[0].sum())
    mL = t1+t2/2+t3/3+t3*lam/(4*(1-lam)); inv = exp(mL)                     # 1/E[P] <= inv
    k2 = pack(chain(K, [A], True)); k3 = pack(chain(K, [A, A], True)); nu = (np.array([nY]), np.zeros(1))
    low = add(nu, k2, k3); upp = add(nu, k2, sc(1/(1-lam), k3))             # bounds of the tilted density
    hp = [ONE, h]
    for j in range(2, 28): hp.append(pack(mul(hp[-1], h)))                  # powers of h
    ent = mL-(I3(mul(h, low))-sum(I3(mul(hp[j], low))/(j*(j-1)) for j in range(2, 27))-I3(mul(hp[27], low))/26)
    dh2 = pack(mul((-2*d*s, s), (-2*d*s, s)))                               # |grad h|^2 = r^2 * dh2
    F1 = sum(I5(mul(mul(dh2, hp[j]), upp)) for j in range(26))+I5(mul(mul(dh2, hp[26]), upp))/(1-h0)
    K2 = pack(mul(K, K)); x = np.add.outer(s, s)[None]*K2[1][:, None, None]+np.multiply.outer(s, s)[None]
    F2 = float((6*pi**3*(K2[0]*K2[1])[:, None, None]*np.multiply.outer(d*s, d*s)[None]*x**-2.5).sum())

    def H(m):                                                               # 1-(1-h)^m as a one-centre factor
        c, p = pack(add(*[sc(-(-1.)**j*comb(m, j), hp[j]) for j in range(1, m+1)])); return c, p, 0*p

    def EP(m): return exp(-nY*I3(H(m)[:2])-.5*float(chain(K, [H(m), H(m)])[0].sum()))   # E[P^m] <= EP(m)
    high = sum(moment(cX, aX, m)*inv**m*EP(m)/(m*(m-1)) for m in range(3, 8))+moment(cX, aX, 8)*inv**8*EP(8)/7
    lam2 = fY*(1-(1-h0)**2); up2 = add(nu, pack(chain(K, [H(2)], True)), sc(1/(1-lam2), pack(chain(K, [H(2), H(2)], True))))
    #      kappa = (1/4) int_k fhat^2/(1-fhat), upper sum
    top = inv*fX; require(top < .95, 'fhat < 1'); N = 200000; hk = 9/N; k = hk*np.arange(N+1)
    fh = inv*(cX[1]*np.exp(-aX[1]*k*k/2)+cX[0]*np.exp(-aX[0]*k*k/2))
    fm = np.minimum(np.maximum(fh[1:], fh[:-1])+hk**2/8*inv*float((abs(cX)*aX).sum()), top)
    kappa = .25*(float((fm**2/(1-fm)*k[1:]**2).sum())*hk/(2*pi**2)+20*(inv*cX[1])**2*exp(-81*aX[1]))
    fisher = nX/8*(2*F1-F2)+.5*kappa*EP(2)*I5(mul(dh2, up2))
    cross = nX*(Ic(mul(add(ONE, sc(-1, h)), add(k2, sc(1/(1-lam), k3))))-nY*Ic(h))
    # two centres: ln g(r) <= psi(r) = sum_i a_i exp(-p_i r^2)
    Bh = (d, zero, s); C = (np.multiply.outer(d, d).ravel(), np.repeat(s, len(s)), np.tile(s, len(s)))
    ov = (nY*C[0]*(pi/(C[1]+C[2]))**1.5, C[1]*C[2]/(C[1]+C[2])); ch = lambda *f: chain(K, f)
    a, p = pack(add(ov, sc(-1, ch(A, Bh)), sc(2, ch(A, C)), sc(-.5, ch(C, C)), sc(-2, ch(A, A, Bh)), sc(2+lam/(1-lam), ch(A, A, C)),
                    sc(2, ch(A, Bh, C)), sc(-2, ch(A, C, C)), sc(1/3, ch(C, C, C))))
    require(p.min() > .04, 'decay of psi')

    def ex(t, f, m):                                                        # (-1)^m times the m-th derivative of f in t = r^2
        return np.concatenate([np.exp(-np.multiply.outer(t[i:i+4000], f[1])) @ (f[0]*f[1]**m) for i in range(0, len(t), 4000)])
    ab = (abs(a), p); kb = (abs(KX2[0]), KX2[1])

    def majorants(t, u0):                                                   # of G = (u0 +- K_X^2)(e^psi - 1) and two derivatives in t
        S = [ex(t, ab, m) for m in range(3)]; k = [ex(t, kb, m) for m in range(3)]; E = np.exp(S[0]); k[0] = np.maximum(k[0], u0)
        return k[0]*(E-1), k[1]*(E-1)+k[0]*S[1]*E, k[2]*(E-1)+2*k[1]*S[1]*E+k[0]*(S[2]+S[1]**2)*E
    #      (1/2) int phi (nX^2-KX^2)(g-1) = pi int_0^oo (nX^2-KX^2)(g-1) dt, midpoint rule on [0, 600]
    N = 60000; dt = 600/N; t = (np.arange(N)+.5)*dt; val = pi*dt*float(((nX**2-ex(t, KX2, 0))*np.expm1(ex(t, (a, p), 0))).sum())
    err = pi*(dt**3/24*float(majorants(t-dt/2, nX**2)[2].sum())+nX**2*2*float((ab[0]/p*np.exp(-600*p)).sum())); direct = val+err
    #      (T/2) int KX^2 g, midpoint rule in r on [0, 12]
    N = 12000; dr = 12/N; r = (np.arange(N)+.5)*dr; t = r*r; val = 4*pi*dr*float((t*ex(t, KX2, 0)*np.expm1(ex(t, (a, p), 0))).sum())
    G = majorants((r-dr/2)**2, 0.); t = (r+dr/2)**2; err2 = 4*pi*(dr**3/24*float((2*G[0]+10*t*G[1]+4*t*t*G[2]).sum())+float((kb[0]*np.exp(-100*kb[1])).sum()))
    second = .5*T*(I3(KX2)+val+err2)
    term = dict(zip(('down spins', 'up spins, quasi-free', 'entropy of rho', 'third and higher powers', 'gradient terms', 'up-down correlation',
                     'up-up correlation', 'second power'), [x/n for x in (eY, eX, T*nX*ent, T*high, fisher, cross, direct, second)]))
    res = sum(term.values()); require(np.isfinite(res) and err/n < 1e-6 and err2/n < 1e-6, 'finite upper end')
    if show:
        print('upper end: density of the down electrons / (n/2) = %.5f, max fhat = %.4f, 1/E[P] <= %.5f, quadrature errors %.1e %.1e' % (2*nY/n, top, inv, err/n, .5*T*err2/n))
        for name, x in term.items(): print('   %-28s %10.6f' % (name, x))
        print('   sum %.7f' % res)
    return res+1e-8


LOWER = (1.42, .72, .138, .587, .736, .1, .888)                            # R, delta_1, mu, gamma_s, gamma_K, delta_2, epsilon
QGRID = [(.0003, 3), (.002, 12), (.03, 45)]                                 # cells: (width, up to)
ZGRID = [(.0006, 4), (.003, 10)]
UPPER = ([-.5018, 1.0037], [4.1161, 2.2141], [-.6888, 1.0510], [4.3432, 2.2989], [.3295, .2426], [.1103, .6525])
CLAIM = ('-0.8223', '-0.69257')

if __name__ == '__main__':
    t0 = time.time(); lo = lower(LOWER, QGRID, ZGRID, True); up = upper(*UPPER, True)
    print('computed: %.7f <= f <= %.7f   (%.0f s)' % (lo, up, time.time()-t0))
    require(float(CLAIM[0]) < lo and up < float(CLAIM[1]) and lo < up, 'claimed interval')
    print(json.dumps({'interval': list(CLAIM)}))
