# Threshold of the last rotational invariant circle of the Chirikov standard map

For $`K^*=\sup\{K\ge0: T_K \text{ has a rotational invariant circle}\}`$ the program proves

```math
0.97163535\le K^*\le 0.97163545705 .
```

`run.py` prints `{"interval": ["0.97163535", "0.97163545705"]}`; the claim is that interval (width 1.07E-7). In particular $`T_K`$ has no
rotational invariant circle (RIC) for any $`K\in[0.9718,63/64]`$, which answers the yes/no question of the problem with "no circles".

* **Lower end.** A real-analytic RIC of $`T_K`$ is proved for $`K_0=0.97163535`$. All other open proposals use the published bound 0.9716
  (Figueras, Haro, Luque).
* **Upper end.** For every $`K\in[0.97163545705,63/64]`$ it is proved that no RIC exists. For $`K\ge63/64`$ this is the theorem of MacKay and Percival
  (1985), the only outside result about the standard map that is used. The narrowest other proposal is $`[0.9716,0.971639]`$ by emirhanbakir
  ([#438957](https://github.com/lefttosolve2/open-math-agents/pull/438957), width 3.9E-5).

Greene's value $`K_G=0.971635406\ldots`$ lies in the interval. It is not claimed that $`K^*=K_G`$; the exact value stays open.

Both ends use one tool: rigorous polynomial models of the renormalised iterates $`A_n`$ of the map ($`n`$ up to 42, that is $`F_{42}=267914296`$
iterations), made by composition, so that the cost per level is constant. The numbers in the program (patches, scalings, the chart,
approximations of $`K_G`$) were found by non-rigorous programs. Nothing in the proof depends on where they come from.

## 1. Notation

Units of turns: $`x=\theta/2\pi`$, $`Y=p/2\pi+\frac{K}{4\pi}\sin2\pi x`$, $`s(x)=\frac{K}{4\pi}\sin2\pi x`$. In these coordinates the lift of $`T_K`$ is

```math
F(x,Y)=(x',Y'),\qquad x'=x+Y+s(x),\qquad Y'=Y+s(x)+s(x').
```

It preserves $`dx\,dY`$ and commutes with $`R(x,Y)=(x+1,Y)`$. The reversor $`I(x,Y)=(1-x,Y)`$ satisfies $`IFI=F^{-1}`$ and $`IRI=R^{-1}`$.
With the Fibonacci numbers $`F_1=F_2=1`$ put

```math
A_n=F^{F_n}R^{-F_{n-2}},\qquad A_{n+2}=A_{n+1}A_n,\qquad IA_nI=A_n^{-1}.
```

All these maps are entire, commute and have determinant 1. Near the line $`x=1/2`$ level $`n`$ has the units
$`X=(x-1/2)/X_n`$, $`Z=(Y-Y_c-c\,(x-1/2)^2)/Z_n`$ with fixed rational numbers $`c,Y_c,X_n,Z_n`$. The change of coordinates has constant determinant,
and $`I`$ becomes $`(X,Z)\mapsto(-X,Z)`$.

## 2. Polynomial models

A model is a polynomial on the unit polydisc of $`ℂ^2`$ or $`ℂ^3`$ with a number $`e`$ that bounds the supremum of the remainder (class `TP`).
A coefficient is a sum of up to five multiples of $`2^{-22j}`$ and one double. The sums of products of the leading parts are exact in double precision;
this is asserted (`tri`, `__rmatmul__`), and the rounding of the last parts is added to $`e`$. Products beyond the degree, and products of weight classes
whose bound is below the number `TOL`, are bounded by sums of absolute values of coefficients and added to $`e`$. Since the sum of the absolute
values of the coefficients bounds a polynomial on the polydisc, all estimates hold for complex arguments.

**The first two levels** ($`n=6,7`$, `start`). $`F`$ is iterated 8 and 13 times. If $`P_i`$ are the computed polynomials and
$`F(P_i)=P_{i+1}+r_{i+1}`$, then $`F^i(u)=P_i(u+\eta_i(u))`$ with

```math
|\eta_{i+1}-\eta_i|\le\sup|DP_{i+1}^{-1}r_{i+1}|.
```

To see this, move along the segment from $`P_{i+1}(w)`$ to $`P_{i+1}(w)+r`$ and lift it with $`DP^{-1}`$, which is bounded by the entries of $`DP`$ and the lower bound of the
determinant (`dets`). The program checks $`|\eta|\lt0.9\cdot10^{-9}`$ and turns $`\eta`$ into a remainder by the
derivative bounds. The models are then valid for $`|u_i|\le1-10^{-9}`$, and every later use checks this domain (`LIM`).

**The next levels** (`step`). The domain of a level is a family of patches $`X=c+ru`$, $`Z=z_0+z_1u+z_2u^2+s_0v`$, $`|u|,|v|\le1`$. For each patch of level $`n+2`$ the program
finds a patch of level $`n`$ that contains it, composes, finds a patch of level $`n+1`$ that contains the image (the norms of both patch coordinates
are below $`1-10^{-9}`$), and composes again. The remainder of the first map enters the second through the norms of its powers.

There are two atlases. In the first $`K=K_0`$ is fixed (two variables, levels to 42). In the second
$`K=K_c+\kappa\,g^{-n}`$ with $`g=1.62795`$, $`K_c=0.971635406047502179`$ and $`\kappa\in[0,0.07]`$ is a third variable (levels to 28), and $`Y_c`$ depends linearly on $`K`$.
Here $`K_c`$ is only a number that defines the parametrisation.

# Lower end

## 3. The chart

Let $`n=40`$, $`\varrho=(\sqrt5-1)/2`$, $`G=A_{40}`$, $`H=A_{41}`$, $`L=A_{42}=GH=HG`$. The program contains a polynomial map $`\Phi(t,s)=(X,Z)`$ with $`X`$ odd in $`t`$ and $`Z`$ even in $`t`$, so
$`\Phi(-t,s)=I\Phi(t,s)`$. `residuals` proves on complex rectangles, $`|\text{Im}\,t|\le a_0=0.07`$, $`|s|\le r_0=0.005`$, that

```math
G\Phi(t,s)\approx\Phi(t+1,s),\quad H\Phi(t,s)\approx\Phi(t-\varrho+s,s),\quad L\Phi(t,s)\approx\Phi(t+1-\varrho+s,s)
```

for $`\text{Re}\,t`$ in $`[-0.66,-0.34]`$, $`[-0.012,0.56]`$ and $`[-0.56,0.012]`$, with errors below $`10^{-13}`$.

Let $`M=\text{diag}(p,q)`$ be the diagonal part of $`D\Phi(0)`$. `kam` bounds $`|M^{-1}D\Phi-1|\le\varkappa\lt1/2`$ (row sums) on the convex set $`|\text{Re}\,t|\le0.665`$, $`|\text{Im}\,t|\le a_0+r_0+0.002`$, $`|s|\le1.001r_0`$.
So $`\Phi`$ is injective there, and by the contraction $`z'\mapsto z'-M^{-1}(\Phi(z')-w)`$ the maps $`\tilde G=\Phi^{-1}G\Phi`$, $`\tilde H`$, $`\tilde L`$ exist on the three sets and differ
from the model maps by at most $`m,m_H,m_L`$ = (scaled error)$`/(1-\varkappa)`$. The norm of a pair $`(t,s)`$ is the maximum.

## 4. Gluing

Write $`T(t,s)=(t+1,s)`$ and $`I(t,s)=(-t,s)`$. We look for $`W`$ near the identity with $`WT=\tilde GW`$ and $`WI=IW`$. Step: let $`\tilde G=T+g`$, $`|g|\le m`$ on
$`|\text{Re}\,t+\frac12|\le c`$, $`|\text{Im}\,t|\le a`$, $`|s|\le r`$. Let $`\Gamma_L,\Gamma_R`$ be the upward vertical sides of this rectangle and $`\Gamma_h`$ the horizontal ones, oriented counterclockwise, and

```math
C_*(t)=\frac1{2i}\int_{\Gamma_*}g(\zeta,s)\cot\pi(\zeta-t)\,d\zeta .
```

By the residue theorem $`C_R-C_L+C_h`$ equals $`g`$ inside the rectangle and 0 between the right side and the left side of the next translate. So
$`w_0=C_R`$ for $`-\frac12+c\lt\text{Re}\,t\lt\frac12+c`$ and $`w_0=C_L-C_h`$ for $`-\frac12-c\lt\text{Re}\,t\lt\frac12-c`$ is one holomorphic function, and $`w_0(t+1)-w_0(t)=g(t)`$ near
$`\text{Re}\,t=-\frac12`$. At distance $`\delta`$ from the contours $`|\cot\pi z|\le1+\frac1{2\delta}`$, because $`|\sin\pi z|\ge2\,\text{dist}(z,ℤ)`$ and $`|\cot|^2\le1+|\sin|^{-2}`$. Hence $`|w_0|\le(a+2c)(1+\frac1{2\delta})m`$.

Put $`w=\frac12(w_0+Iw_0I)`$. From $`I\tilde GI=\tilde G^{-1}`$ we get $`g(z)=-Ig(ITz+Ig(z))`$. So $`w(Tz)-w(z)=g(z)+e(z)`$ with $`|e|\le m^2/(d-m)`$ at distance $`d`$ from the
boundary (Cauchy). For $`\tilde G_1=(1+w)^{-1}\tilde G(1+w)=T+g_1`$ this gives

```math
g_1=-e-[w(T+g_1)-w(T)]+[g(1+w)-g],\qquad |g_1|\le\frac{m^2/(d-m)+m|w|/(d-|w|)}{1-|w|/(d-m)} .
```

The step is repeated with $`\delta,d`$ halved each time. The errors decrease quadratically (from $`10^{-13}`$; the program runs the
recursion down to $`10^{-290}`$, and the remaining steps are covered by the domain that is left). The product of all factors is $`W`$, with $`|W-1|\le w`$.

Let $`P=\Phi W`$, extended to all real parts by $`P(t+1,s)=GP(t,s)`$. Then $`P`$ is holomorphic and locally injective, and $`PI=IP`$. Lift $`H P`$: for $`\text{Re}\,t\in[0,\frac12]`$ let $`Pf=HP`$ with $`f\approx(t-\varrho+s,s)`$; for
$`\text{Re}\,t\in[-\frac12,0]`$ let $`P(f+1)=LP`$. Near $`t=0`$ both definitions agree since $`L=GH`$, and $`f(t+1)=f(t)+1`$ near $`t=-\frac12`$ since $`L=HG`$. So

```math
Pf=HP,\qquad f(t,s)=(t-\varrho+s+\alpha(t,s),\,s+\beta(t,s)),
```

with $`\alpha,\beta`$ holomorphic and 1-periodic in $`t`$, $`|\alpha|,|\beta|\le\varepsilon=3w+\max(m_H,m_L)`$. From $`IHI=H^{-1}`$ and injectivity, $`f\,I\,f=I`$. All functions are real for real arguments.

## 5. Area coordinate

$`J=\det DP`$ satisfies $`J(f)\det Df=J`$, $`J(t+1,s)=J(t,s)`$, $`J(-t,s)=J(t,s)`$. With $`J_0=\det D\Phi(0)`$ and
$`y=\int_0^sJ/J_0`$ the map $`f`$ preserves $`dt\,dy`$ and $`(t,y)\mapsto(-t,y)`$ reverses it. Solve the first component $`t'=t-\varrho+s+\alpha`$ for $`s`$ and write

```math
y=\sigma(t,t')=\tau(t,t'-t+\varrho),\qquad y'=\sigma(-t',-t)=:b(t,t').
```

The second formula is the reversibility. Preservation of area means $`\partial_2\sigma=-\partial_1b`$. The program bounds $`|\tau-\tau_0|\le\varepsilon_\tau`$, where
$`\tau_0(z)=\int_0^zj/J_0`$ and $`j(s)`$ is the part of $`\det D\Phi`$ that does not depend on $`t`$. (The other part and $`\det DW-1`$ are tiny; the latter by Cauchy.)

## 6. Newton iteration for the invariant curve

We look for $`x(\theta)=\theta+u(\theta)`$, $`u`$ odd, 1-periodic and analytic, with $`\mathcal E=0`$, where

```math
\mathcal E(\theta)=\sigma(x,x_+)-b(x_-,x),\qquad x_\pm(\theta)=x(\theta\mp\varrho).
```

Here $`b(x_-,x)=\sigma(-x,-x_-)`$ is the first term at $`-\theta`$. So $`\mathcal E`$ is odd for every odd $`u`$. Put $`x_{new}=x+x'w`$ and
$`\pi=\partial_2\sigma(x,x_+)\,x'x'_+`$. Differentiating $`\mathcal E`$ in $`\theta`$ and using $`\partial_1b=-\partial_2\sigma`$ one gets the identity

```math
x'\cdot(\mathcal E+\text{linear part})=x'w\,\mathcal E'+x'\mathcal E+\pi(w_+-w)-\pi_-(w-w_-).
```

So we solve $`q-q_-=-x'\mathcal E`$ and $`w_+-w=q/\pi`$. The first right side is odd and has mean 0; the constant in $`q`$ is chosen such that $`q/\pi`$ has mean 0. By symmetry $`w`$ is odd, so the iteration
continues, and $`\mathcal E_{new}=w\mathcal E'+Q`$ with the Taylor remainders $`Q`$ of $`\sigma`$ and $`b`$. No averaging condition and no intersection property is needed.

*Small divisors.* $`\|n\varrho\|\ge(1-\varrho)/n`$ for $`n\ge1`$, so $`|e^{2\pi in\varrho}-1|\ge4\|n\varrho\|\ge1.5279/n`$. If $`|g|\le m`$ on the strip of width $`\delta`$ and $`g`$ has mean 0, the solution of
$`\varphi_+-\varphi=g`$ with mean 0 satisfies on the strip of width $`\delta-d`$

```math
|\varphi|\le\frac{2m}{1.5279}\sum_{n\ge1}ne^{-2\pi nd}\le\frac{2m}{1.5279\cdot4\pi^2d^2}\le0.0332\,\frac m{d^2}.
```

`kam` follows upper bounds of $`|\mathcal E|`$, $`|u'|`$, $`z=x_+-x+\varrho`$ and $`z'`$ on shrinking strips (loss $`3d_k`$, $`d_{k+1}=d_k/2`$):
$`|w|\le0.0332\,|q/\pi|/d^2`$, $`|h_+-h|\le(1+|u'|)|q/\pi|+|z'||w|`$ for $`h=x'w`$, $`|\mathcal E'|\le|\mathcal E|/2d`$, and

```math
|Q|\le\sup|\tau_0''|\,|h_+-h|^2+\frac{2\varepsilon_\tau}{\mathcal R(\mathcal R-1)},
```

where $`\mathcal R`$ is the factor by which the increment can be stretched inside the domain of $`\tau`$. The start is $`|\mathcal E|\le3\cdot10^{-11}`$, and seven steps lead to $`10^{-211}`$. After that the crude
bounds $`|\mathcal E_{k+1}|\le A_k|\mathcal E_k|^2`$, $`A_{k+1}\le256A_k`$ hold. So $`\Theta_k=256A_k|\mathcal E_k|`$ satisfies $`\Theta_{k+1}\le\Theta_k^2`$, and since $`\Theta\lt10^{-3}`$ the iteration converges to a
real-analytic $`x(\theta)`$ with $`\mathcal E=0`$.

## 7. The circle

Let $`s(\theta)`$ be the solution of $`x_+=x-\varrho+s+\alpha(x,s)`$. Then $`\mathcal E=0`$ means $`f(x(\theta),s(\theta))=(x,s)(\theta-\varrho)`$. So $`\gamma=P(x,s)`$ satisfies

```math
G\gamma(\theta)=\gamma(\theta+1),\qquad H\gamma(\theta)=\gamma(\theta-\varrho).
```

$`G=F^{F_{40}}R^{-F_{38}}`$ and $`H=F^{F_{41}}R^{-F_{39}}`$ with $`-F_{40}F_{39}+F_{41}F_{38}=\pm1`$, so $`F`$ and $`R`$ are products of powers of $`G`$ and $`H`$. Hence
$`\gamma(ℝ)`$ is invariant under $`F`$, and $`R\gamma(\theta)=\gamma(\theta+\theta_0)`$ with a constant $`\theta_0\ne0`$. On the cylinder $`\gamma`$ gives a closed curve $`C`$ that winds once around and is invariant under $`T_{K_0}`$.

The component $`U`$ of the complement of $`C`$ that contains all high points is invariant, does not contain the low points, and
$`U\cup\{+\infty\}`$ is a component of the complement of a connected compact set in the sphere, so it is simply connected and $`U`$ is an open annulus.
By Birkhoff's theorem for area-preserving twist maps (Birkhoff 1922; Herman 1983, chapter I; Katznelson and Ornstein 1997) the boundary of $`U`$ is the graph of a Lipschitz
function. It is invariant, so it is a RIC, and $`K^*\ge K_0`$.

# Upper end

## 8. Criterion

**Lemma.** Let $`z=(1/2,Y)`$ and let the first component of $`DF^N(z)(1,0)`$ be negative for some $`N\ge1`$ (coordinates $`x,Y`$). Then no RIC passes through $`z`$.

*Proof.* A RIC is a graph $`Y=\varphi(x)`$ with Lipschitz $`\varphi`$ (Birkhoff), and $`F^k`$, $`k\inℤ`$, acts on it as an increasing map of $`x`$. Let $`\mu`$ be a limit of difference quotients of $`\varphi`$ at $`1/2`$. Then
$`[DF^k(z)(1,\mu)]_x\ge0`$ for all $`k\inℤ`$. Since $`Iz=z`$ and $`F^{-k}=IF^kI`$, $`[DF^{-k}(z)(1,\mu)]_x=[DF^k(z)(1,-\mu)]_x`$. Adding the inequalities for $`k=N`$ and $`k=-N`$ gives
$`2[DF^N(z)(1,0)]_x\ge0`$, a contradiction. ∎

Every RIC meets the line $`x=1/2`$. The symmetries $`Y\mapsto Y+1`$ and $`(x,Y)\mapsto(-x,-Y)`$ map RICs to RICs. So for a given $`K`$ it is enough to
check the condition of the lemma for all $`Y\in[0,1/2]`$. The program does this for all $`K\in[K_1,63/64]`$ at once.

## 9. The regions

Write $`K=K_c+\kappa_mg^{-m}`$ and $`Z_m`$ for $`Z`$ in the units of level $`m`$ at $`X=0`$; $`\kappa_m=\kappa_{m-1}g`$, $`Z_m=Z_{m-1}B`$ with $`B=3.066889`$. Let $`k_1=0.07`$. The boxes cover

1. for $`m=9,\ldots,27`$: $`|Z_m|\le0.3`$, $`\kappa_m\in[k_1/g^2,k_1/g]`$, and $`0.3/B\le|Z_m|\le0.3`$, $`\kappa_m\in[10^{-4}k_1/g^2,k_1/g^2]`$;
2. $`K-K_c\in[10^{-5}\lambda,\lambda]`$ with $`\lambda=k_1g^{-10}`$ and $`|Z_9|\ge0.3`$, $`Y\in[0,1/2]`$;
3. $`K\in[K_c+\lambda,63/64]`$, $`Y\in[0,1/2]`$.

This is everything for $`K\ge K_c+k_1g^{-29}=0.97163545704\ldots`$: if $`K\lt K_c+\lambda`$, choose $`m`$ in $`9,\ldots,27`$ with $`\kappa_m\in[k_1/g^2,k_1/g]`$. If $`|Z_m|\le0.3`$ the first part of (1) applies. Otherwise either
$`|Z_9|\gt0.3`$, which is (2), or some level $`m'\lt m`$ has $`0.3/B\le|Z_{m'}|\le0.3`$, and there $`\kappa_{m'}\le k_1/g^2`$; the lower limits hold since $`g^{-18}\gt1.5\cdot10^{-4}`$.

## 10. The covers

For a box in $`(Z,\kappa)`$ the program follows $`(X,Z)=(\omega\,s,\,Z_c+\rho\,v)`$, $`\kappa=\kappa_c+\kappa_rw`$ as polynomials of degree 5 or 6 in $`(s,v,w)`$ (class `Cover`, batches in doubles). The derivative in $`s`$ at $`s=0`$ is the
image of the vector $`(1,0)`$ up to the positive factor $`\omega`$. In each step the map with the highest level whose patch contains the whole box is applied; in (2) and (3) the map $`F`$ itself is used outside the patches.
Every applied map is a positive iterate of $`F`$ up to translations.

The errors are treated as in section 2: the exact point is $`P_i(s+\eta_s,v+\eta_v,w)`$, and $`\eta`$ accumulates $`|DP_i^{-1}r_i|`$; the determinant of $`DP_i`$ has the constant exact value, and the program checks that its enclosure stays
above 0.3 of it. It is required that $`|\eta|\le0.05`$. The box uses only $`|v|\le0.95`$, so the arguments stay in the polydisc. By Cauchy's estimate on the circle $`|s|=0.95`$ the derivative
of $`\eta`$ at $`s=0`$ is at most $`|\eta|/0.95`$. This gives an upper bound of $`\partial_sX`$ on each of $`16\times16`$ cells in $`(v,w)`$. A cell is finished when this bound is negative.
If cells remain when the box leaves the patches or the errors get too large, the box is halved, in $`v`$ or in $`w`$, whichever has the larger high-order terms.
The program stops with an error if any cell remains at the maximal depth. So a printed interval means that all cells of all regions are finished.

# Checks

* Against direct iteration with 70 digits: 24 random points (many of them at corners of patches and parameter range) on each of six levels up to 15 in both atlases. The true error was always below the remainder $`e`$, at most
  0.76 of it at a corner where the truncation has one sign. At points inside the patches (first atlas, levels 6 to 9) it was below 0.0003 of it.
* Negative controls. Multiplying one coefficient of the chart ($`t^3`$ in $`X`$) by $`1+10^{-8}`$ makes the proof of the lower end fail; so does $`K_0=0.971635351`$ with the same data. The
  covers do not finish for $`|Z_m|\le0.3`$, $`0\le\kappa_m\le10^{-3}k_1`$ ($`m=12,20`$, 12 halvings), where circles are expected at $`\kappa=0`$.
* The criterion of section 8 in plain floating point on random orbits: fulfilled at all 4000 random points for $`K\in[0.9722,0.984]`$ and for $`K=0.9717`$, and, as it must be, not everywhere for $`K=0.96`$ and $`K=0.9`$.
* The run is deterministic and uses one thread. It gives the same interval on an ARM Mac (119 s) and, with the x86-64 build of Python under Rosetta 2, in 264 s. Memory stays below 1500 MB.

What is trusted: IEEE double arithmetic in NumPy including its matrix product (any order of summation is allowed by the error bounds), exact rational arithmetic of Python, `mpmath` for $`\pi`$ and for sines and cosines of single numbers with 80
digits, the theorem of Birkhoff, and the theorem of MacKay and Percival for $`K\ge63/64`$.

# References

* R. S. MacKay, I. C. Percival, Converse KAM: theory and practice, Comm. Math. Phys. 98 (1985) 469.
* J.-Ll. Figueras, A. Haro, A. Luque, Rigorous computer-assisted application of KAM theory: a modern approach, Found. Comput. Math. 17 (2017) 1123, arXiv:1601.00084.
* R. S. MacKay, Renormalisation in area-preserving maps, World Scientific (1993).
* J. Moser, Stable and random motions in dynamical systems, Princeton (1973); M. Levi, J. Moser, A Lagrangian proof of the invariant curve theorem for twist mappings, Proc. Symp. Pure Math. 69 (2001) 733.
* M. R. Herman, Sur les courbes invariantes par les difféomorphismes de l'anneau I, Astérisque 103–104 (1983).
* Y. Katznelson, D. S. Ornstein, Twist maps and Aubry–Mather sets, Contemp. Math. 211 (1997) 343.
