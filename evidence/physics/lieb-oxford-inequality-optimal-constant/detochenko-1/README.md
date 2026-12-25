# Lieb–Oxford constant: $`C_{\rm LO}\le\left(\tfrac{9}{10}-2.9\cdot10^{-6}\right)\left(\tfrac{4\pi}{3}\right)^{1/3}`$

**Claim.** $`1.44423075152697006\ldots\le C_{\rm LO}\le 1.45078808383815603`$.

* **Upper end.** Write an upper bound as $`(\frac{9}{10}-\delta)(4\pi/3)^{1/3}`$; $`\delta=0`$ is the ion-sphere value $`1.45079275861\ldots`$ Pálsson proved that the constant is strictly smaller (by $`3\cdot10^{-23}`$). Yong Li found an argument for $`\delta=6\cdot10^{-7}`$; Mohan Kolli proved it in Lean with $`\delta=6.095\cdot10^{-7}`$ (the best open claim, 1.450791776106). Here $`\delta=2.9\cdot10^{-6}`$, about 4.8 times more.
* **What is new.** The four ingredients are Li's: a variance lemma, the Jensen form of the remaining energy, a Rogers packing bound, and the overlap energy of close particles. Li estimates each of them by a few moments of the density and adds the estimates. Here they are combined, without moments, into one inequality for the density seen from a single particle (§7). The program proves this inequality for every distance to the nearest particle and for every density (§8, §9).
* **Lower end.** The energy of the BCC Wigner crystal, computed with 320 digits (§10). It is the known lower bound; nothing new is claimed for it.

`run.py` (NumPy and mpmath, one core, no input, about 40 seconds, 160 MB) checks every numerical statement below and prints the interval.

## 1. Notation and what is taken from the literature

Lengths are scaled so that a ball of radius $`r`$ has volume $`r^3`$: $`d\nu=\frac{3}{4\pi}dx`$. The density $`h`$ is taken with respect to $`\nu`$, $`I=\int h^{4/3}d\nu`$, $`D[h]`$ is the Hartree energy, $`V_{ee}`$ the mean pair repulsion, $`\langle\cdot\rangle`$ the expectation for the law of the particles $`X_1,\ldots,X_N`$. In these units the claim is $`D[h]-V_{ee}\le(\frac{9}{10}-\delta)I`$. Further:

* $`F(s)=\frac12(3s^{1/3}-s)`$ for $`s\le1`$, $`F=1`$ for $`s\ge1`$; $`f_0=F'`$, that is $`f_0(s)=\frac12(s^{-2/3}-1)`$ on $`(0,1)`$, a probability density. $`g=1-F`$; with $`\zeta=s^{1/3}`$, $`g(s)=\frac12(1-\zeta)^2(2+\zeta)`$ for $`s\le1`$. So $`g`$ is convex, nonincreasing, $`g'=-f_0`$, and $`g=0`$ for $`s\ge1`$.
* $`Q(y,r)=\int_{B(y,r)}h\,d\nu`$. The level radius $`r_u(y)`$ solves $`Q(y,r_u)=u`$; $`q=1/r_u`$; $`b=|\nabla_yr_u|\le1`$, $`\sigma^2=1-b^2`$; $`\bar h`$ is the mean of $`h`$ on the sphere of radius $`r_u`$ about $`y`$; $`\kappa=\bar hr_u^3/u`$.
* $`B(u)=\frac49\int_0^\infty\frac{dt}{t^5}\int\left[Q(y,t)^2-(Q(y,t)-u)_+^2\right]d\nu(y)`$ for $`0\lt u\le1`$.
* $`\varphi_i(y)=g(Q(y,|y-X_i|))/|y-X_i|`$, the screened potential of the particle $`X_i`$. At fixed $`y`$ it is a nonincreasing function of $`|y-X_i|`$.

**Taken from G. K. Pálsson, arXiv 2612.12980v1** (a preprint; its lemmas are checked in Lean; the other open claims below the ion-sphere value use it too):

* (P1) Lemma S3, (S30), (S35): $`D[h]-V_{ee}\le U-\langle L\rangle`$ with $`L=\sum_i\int_{A_i^c}[b_0\varphi_i+\frac16|\nabla\varphi_i|^2]d\nu`$, where $`b_0(y)\ge0`$ and $`A_i`$ is the set where $`\varphi_i`$ is the largest.
* (P2) (S14), (S27): $`U=\frac32\int_0^1(f_0B+f_0^2H)\,du+\frac38\int{\rm Var}_{f_0}(Z(\cdot,y))\,d\nu(y)`$ with $`H(u)=\int r_u^2\bar h^2\sigma^2d\nu`$.
* (P3) (S6), Lemmas S2, S4: $`B(u)\le Iu^{2/3}`$, $`0\le H\le B`$, $`B'=\frac23\int q\bar h\sigma^2d\nu\ge0`$, $`B''=-\frac29\int q^4d\nu`$, $`\partial_uZ=\frac23\nabla q`$.
* (P4) Theorem S17: it is enough to treat laws whose density is a strictly positive Schwartz function. We assume this from now on, and $`N\ge2`$ (the best constant for $`N`$ particles does not decrease with $`N`$).

Everything else is proved here. The steps that follow Yong Li (Hexagon 2612.02335) and Mohan Kolli (Hexagon 2612.05146), both CC BY 4.0, are marked.

## 2. Plan

Put $`R=\frac9{10}I-U`$. By (P1) the claim follows from $`R+\langle L\rangle\ge\delta I`$. The particle $`X_i`$ gets the length $`s_i=h(X_i)^{-1/3}`$ and the weight $`w_i=1/s_i`$. For every $`G\ge0`$

```math
\Big\langle\sum_iw_iG(X_i)\Big\rangle=\int h^{4/3}G\,d\nu,\qquad\text{in particular}\quad\Big\langle\sum_iw_i\Big\rangle=I.\qquad(1)
```

The *density seen from* $`x`$ is $`z_x(u)=h(x+s u)/h(x)`$, $`s=h(x)^{-1/3}`$. Always $`v=|u|`$ and $`\psi_+=(z-1)_+`$, $`\psi_-=(1-z)_+`$.

1. §3, §4: $`R\ge\int h^{4/3}(x)[J(z_x)+𝒦(z_x)]d\nu(x)`$ with two explicit functionals. $`J`$ is large when $`z`$ is far from 1, $`𝒦`$ is large when $`z`$ has high spikes.
2. §5: balls of radius $`\sim s_i`$ cannot fill space. This gives $`\langle\sum_iw_i(C_i-1)\rangle\le0`$ with a functional $`C_i`$ of $`z_{X_i}`$ and of the distance to the nearest particle.
3. §6: a near neighbour costs overlap energy: a lower bound for $`s_iL_i`$, the part of $`L`$ that belongs to $`X_i`$.
4. By (1) it remains to show for every single particle that $`J+𝒦+s_iL_i+\mu(C_i-1)\ge\delta`$ (§7). This is a statement about one function $`z`$ and one number, the distance to the nearest particle.

## 3. The variance lemma (Li)

Let $`\Lambda(u)=I-u^{-2/3}B(u)\ge0`$, $`\omega(a)=\frac12(1-a^4)`$, $`\tau=\frac47`$.

**Lemma 1.** $`R\ge\frac94\int_0^\tau\omega(a)\Lambda(a^3)\,da`$.

*Proof.* We have $`f_0+f_0^2=\frac14(u^{-4/3}-1)`$ and $`\int_0^1(f_0+f_0^2)u^{2/3}du=\frac35`$. With $`H\le B=u^{2/3}(I-\Lambda)`$, $`u=a^3`$ and $`\hat Z=\frac32Z`$, (P2) gives $`R\ge\frac94\int_0^1\omega(a)\Lambda(a^3)da-\frac16\int{\rm Var}_{f_0}(\hat Z)d\nu`$. So we need

```math
\tfrac16\int{\rm Var}_{f_0}(\hat Z(\cdot,y))\,d\nu(y)\ \le\ \tfrac94\int_\tau^1\omega(a)\Lambda(a^3)\,da.\qquad(2)
```

*(a) The right side.* Let $`A_0=\int q^4d\nu`$, $`A_1=\int q^4\kappa\sigma^2d\nu`$, $`X=A_0-2A_1+B/u^2`$. By (P3) $`A_1=\frac32B'/u`$, and $`\int q^4\kappa^2\sigma^2d\nu=H/u^2\le B/u^2`$, so $`X\ge\int q^4d\,d\nu`$ with $`d=b^2+\sigma^2(1-\kappa)^2`$. Differentiation gives $`(u^2\Lambda')'=\frac29u^{4/3}X`$. $`B`$ is concave and $`0\le B\le Iu^{2/3}`$, so $`0\le uB'\le B`$ and $`u^2\Lambda'=\frac23u^{1/3}B-u^{4/3}B'\to0`$ for $`u\to0`$. Integrate twice and drop $`\Lambda(0+)\ge0`$: $`\Lambda(u)\ge\frac29\int_0^us^{4/3}(\frac1s-\frac1u)X(s)ds`$. The right side of (2) is therefore at least $`\int_0^1VX\,ds`$, $`V(s)=\frac14s^{1/3}\int_{\max(\tau,s^{1/3})}^1(1-a^4)(1-s/a^3)da`$. Also $`\int_0s^{1/3}X\,ds\lt\infty`$.

*(b) The left side.* $`\partial_u\hat Z=\nabla q`$ and $`|\nabla q|=q^2b`$, so the left side of (2) is at most $`\frac13\iint_{s\lt t}F(s)(1-F(t))\int q_s^2b_sq_t^2b_t\,d\nu\,ds\,dt`$. Put $`\varepsilon=0.29`$, $`\lambda=0.16`$, $`e=b^2/\kappa+\sigma^2(1-\kappa)^2(2+1/\kappa)`$. For $`0\le\eta\le1`$

```math
b\eta-\varepsilon\eta^2\le(1-\varepsilon)d+\lambda e.\qquad(3)
```

Use (3) at the level $`s`$ with $`\eta=(q_t/q_s)^2b_t\le1`$, and $`\eta^2q_s^4\le q_t^4d_t`$. As $`e=\frac1\kappa-3\kappa\sigma^2+2\kappa^2\sigma^2`$, $`\int q^4e\,d\nu\le E:=\int q^4/\kappa\,d\nu-3A_1+2B/u^2`$. With $`M(s)=\int_0^sF=\frac98s^{4/3}-\frac14s^2`$, $`\int_s^1(1-F)=\frac18-s+M`$, $`a_1=2F(\frac18-s+M)`$, $`a_2=2(1-F)M`$ and $`k=(1-\varepsilon)a_1+\varepsilon a_2`$, the left side of (2) is at most $`\frac16\int_0^1(kX+\lambda a_1E)ds`$.

*(c) Comparison.* From $`\partial_ur_u=r_u/(3u\kappa)`$: $`uA_0'=-\frac43\int q^4/\kappa\,d\nu`$; from (P3): $`uA_1'=-\frac13A_0-A_1`$. Hence $`\frac23X-uX'=\frac43E\ge0`$. So $`Y=u^{-2/3}X`$ does not increase, $`u^{5/3}Y'=-\frac43E`$, and $`\int a_1E\,ds=\frac34\int(s^{5/3}a_1)'Y\,ds`$. (Boundary terms: $`a_1(1)=0`$; $`a_1\sim\frac38s^{1/3}`$ at 0 and $`\liminf s^{4/3}X=0`$.) Now (2) is implied by a linear inequality for $`Y`$, and $`Y\ge0`$ is a mixture of the step functions $`1_{\{s\lt z^3\}}`$, $`0\lt z\le1`$. For the step function the inequality is $`P(z)\ge0`$ with

```math
P(z)=\tfrac14\int_\tau^1(1-a^4)\,m^6\Big(3-\frac{2m^3}{a^3}\Big)da-3\int_0^zk(x^3)x^4dx-\tfrac34\lambda z^5a_1(z^3),\quad m=\min(a,z).
```

$`P`$ is a polynomial on $`[0,\tau]`$, divisible by $`z^6`$, and another one on $`[\tau,1]`$. All Bernstein coefficients of $`P/z^6`$ on $`[0,\tau]`$ and of $`P`$ on $`[\tau,1]`$ are positive (`variance()`, exact rational arithmetic).

*(d) Proof of (3).* Let $`x=1/\kappa`$, $`c=\kappa-1`$. The right side is $`(0.71+0.16x)b^2+(1.03+0.16x)(1-b^2)c^2`$. The left side is at most $`b^2/1.16`$, and at most $`b-0.29`$ if $`b\ge0.58`$. If $`x\ge1`$, use $`0.87>1/1.16`$. Let $`x\lt1`$; then $`x\ge1-c`$. The right side minus $`b^2/1.16`$ is at least $`1.03(1-b^2)c^2-0.16b^2c+0.00793b^2`$, which is $`\ge0`$ for all $`c`$ if $`b^2\le0.5606`$. Let $`b\ge0.7487`$. The right side minus $`(b-0.29)`$ is $`0.16xb^2+(1.03+0.16x)(1-b^2)c^2-(1-b)(0.71b-0.29)`$. For $`x\ge0.68`$ the first term suffices: $`0.1088b^2`$ increases and $`(1-b)(0.71b-0.29)`$ decreases for $`b\ge0.7487`$, and at $`0.7487`$ the values are $`0.06098>0.06072`$. For $`x\lt0.68`$ we have $`1.03c^2>0.228`$, and $`0.228(1+b)\ge0.71b-0.29`$. ∎

## 4. Jensen form: pair part and spike part

**Lemma 2 (Li).** For $`a>0`$ let $`f_t=\min(t^3h,1)`$, and let $`{\rm av}`$ be the average over $`B(y,at)`$. Then

```math
\tfrac94\Lambda(a^3)=\int_0^\infty\frac{dt}{t^5}\int\Big[{\rm av}(f_t^2)-({\rm av}f_t)^2+\Psi(\gamma,p)\Big]d\nu(y),
```

where $`\gamma=1-{\rm av}f_t`$, $`p={\rm av}(t^3h-1)_+`$ and $`\Psi(\gamma,p)=\gamma^2-(\gamma-p)_+^2=\max_{0\le k\le p}(2k\gamma-k^2)`$.

*Proof.* Let $`\phi(x)=x^2-(x-1)_+^2`$. Splitting at $`t^3h=1`$ gives $`\int_0^\infty\phi(t^3h)t^{-5}dt=\frac94h^{4/3}`$, so $`\frac94I=\int\frac{dt}{t^5}\int{\rm av}\,\phi(t^3h)d\nu(y)`$. In the definition of $`B(a^3)`$ replace $`t`$ by $`at`$; as $`Q(y,at)=a^3{\rm av}(t^3h)`$, we get $`\frac94a^{-2}B(a^3)=\int\frac{dt}{t^5}\int\phi({\rm av}(t^3h))d\nu(y)`$. Finally $`\phi(t^3h)=f_t^2+2(t^3h-1)_+`$ and $`\phi({\rm av}(t^3h))=(1-\gamma+p)^2-(p-\gamma)_+^2`$. Subtract. ∎

By Lemma 1, $`R\ge\int_0^\tau\omega(a)da\int\frac{dt}{t^5}\int[\ldots]d\nu(y)`$. The two parts of the bracket are treated separately.

**Lemma 3 (pair part).** Let $`c(\rho,v_c)\ge0`$ be finitely many numbers with $`\rho\ge2\tau`$, $`v_c\ge0`$ and $`\sum c\,\rho^2\le\frac3{10}(\frac{\tau^3}3-\frac{\tau^7}7)`$. Then the part of $`R`$ with $`{\rm av}(f_t^2)-({\rm av}f_t)^2`$ is at least $`\int h^{4/3}(x)J(z_x)d\nu(x)`$, where $`J(z)=\int[T(v,z(u))+c_-(v)\psi_-(u)^2]d\nu(u)`$ and

```math
T(v,z)=\frac2{3v}\sum_{v_c\le v\lt\rho}\frac{c(\rho,v_c)}{\rho^2}\Big[\min\Big(z,\frac{\rho^3}{v^3}\Big)-1\Big]_+^2,\qquad c_-(v)=\frac2{3v}\sum_{v\lt\rho,\,v\lt v_c}\frac{c(\rho,v_c)}{\rho^2}.
```

*Proof.* For $`f=f_t\in L^1\cap L^2`$ let $`\Delta_f(r)=\int(f(x)-f(x+re))^2d\nu(x)`$, averaged over unit vectors $`e`$. By Plancherel $`\Delta_f(r)`$ is an integral of $`2|\hat f(k)|^2(1-\frac{\sin kr}{kr})`$. The function $`(x-\sin x)/x^3`$ does not increase, because $`3\sin x\le x(2+\cos x)`$ for $`x\ge0`$ (the derivative of $`\sin x/(2+\cos x)`$ is at most $`\frac13`$, as $`(1-\cos x)^2\ge0`$). Hence $`\Delta_f(r)/r^2\ge\Delta_f(r')/r'^2`$ for $`r\le r'`$.

Let $`d`$ be the distance of two independent uniform points of the unit ball. Then $`\int[{\rm av}f^2-({\rm av}f)^2]d\nu(y)`$ is the mean of $`\frac12\Delta_f(atd)`$. Here $`d\le2`$, and $`d^2`$ has the mean $`\frac65`$. For $`a\le\tau`$ and $`\rho\ge2\tau`$ we have $`atd\le\rho t`$, so $`\frac12\Delta_f(atd)\ge\frac12a^2d^2\rho^{-2}\Delta_f(\rho t)`$. Integrate over $`a`$ with $`\int_0^\tau\omega a^2da=\frac12(\frac{\tau^3}3-\frac{\tau^7}7)`$ and distribute over the $`\rho`$: the pair part is at least $`\sum c\int\Delta_{f_t}(\rho t)t^{-5}dt`$. With $`r=|x-x'|=\rho t`$ this is

```math
\sum c\iint\frac{\rho^4}{3r^7}\big(f_t(x)-f_t(x')\big)^2\Big|_{t=r/\rho}d\nu(x)\,d\nu(x').
```

Every pair of points occurs twice. For the weight $`c(\rho,v_c)`$ give both terms to the point $`x`$ with the smaller density if $`r/s(x)\ge v_c`$, and to the point $`x'`$ with the larger density if $`r/s(x')\lt v_c`$. The two cases exclude each other because $`r/s(x)\le r/s(x')`$. Let $`v=r/s(x)\lt\rho`$. Then $`f_t(x)=v^3/\rho^3`$ and $`f_t(x')=\frac{v^3}{\rho^3}\min(z,\frac{\rho^3}{v^3})`$ with $`z=h(x')/h(x)`$. Since $`d\nu(x')=s^3d\nu(u)`$ and $`s^{-4}=h^{4/3}(x)`$, this gives $`T`$, and in the same way $`c_-`$. ∎

The program uses 68 weights $`c(\rho,v_c)`$ with $`\rho`$ between 1.143 and 3; `budget()` checks the condition of Lemma 3.

**Lemma 4 (spike part; the exchange is Li's).** Let $`Z_0=5`$, $`D_0=3.5`$. The part of $`R`$ with $`\Psi`$ is at least $`\int h^{4/3}(x)𝒦(z_x)d\nu(x)`$, where

```math
𝒦(z)=D_0^{-3}\int_{\theta^3\ge1/Z_0}\frac{d\theta}{\theta^8}\int_0^\tau\omega(a)da\int_{|y|\le D_0\theta}\Psi(\gamma,p)\,d\nu(y),
```

$`\gamma=1-{\rm av}\min(\theta^3z,1)`$, $`p={\rm av}(\theta^3z-1)_+`$, averages over $`B(y,a\theta)`$.

*Proof.* Insert $`1=(D_0t)^{-3}\int1_{\{|x-y|\le D_0t\}}d\nu(x)`$, exchange $`x`$ and $`y`$, and put $`t=\theta s(x)`$, $`y\to x+s(x)y`$. ∎

By (1), Lemmas 1–4 give

```math
R\ \ge\ \Big\langle\sum_iw_i\big[J(z_i)+𝒦(z_i)\big]\Big\rangle,\qquad z_i=z_{X_i}.\qquad(4)
```

## 5. Packing (Rogers, Li)

Let $`2\beta_is_i`$ be the distance from $`X_i`$ to the nearest other particle. (Almost surely all particles are different.) Choose a function $`\varrho(\beta)\in[0,\beta]`$ and put $`r_i=\varrho(\beta_i)s_i`$. Then $`|X_i-X_j|\ge2\max(r_i,r_j)`$. For $`r_i>0`$ let

```math
D_i=\Big\{y:\ |y-X_i|\lt\sqrt{\tfrac32}\,r_i,\quad\frac{|y-X_i|}{r_i}\lt\frac{|y-X_j|}{r_j}\ \text{ for all }j\ne i\text{ with }r_j>0\Big\}.
```

**Lemma 5.** The sets $`D_i`$ are disjoint, contain $`B(X_i,r_i)`$, and $`\nu(D_i)\ge r_i^3/\varkappa`$ with $`\varkappa=6\sqrt2(\frac\pi3-\arctan\sqrt2)=0.77963\ldots`$

*Proof.* The first two statements are clear, since $`2\max(r_i,r_j)-r_i\ge r_j`$. Let $`X_i=0`$, $`r_i=1`$. For another particle $`X_j=d\,e`$, $`|e|=1`$, $`r_j=a`$ put

```math
H=\frac d{1+a}\quad(a\le1),\qquad H=\frac{d^2-\frac32(a^2-1)}{2d}\quad(a>1).
```

*(i)* $`H\ge1`$: for $`a>1`$, $`H`$ increases with $`d\ge2a`$ and is $`(5a^2+3)/(8a)\ge1`$ at $`d=2a`$. *(ii)* If $`|y|\lt\sqrt{3/2}`$ and $`y\cdot e\lt H`$, then $`a|y|\lt|y-X_j|`$. For $`a\le1`$ and $`|y|\lt H`$ this is the triangle inequality, as $`d-H=aH`$. Otherwise $`|y-X_j|^2-a^2|y|^2>(1-a^2)H^2+d^2-2dH=0`$ if $`a\le1`$, and $`>d^2-2dH-\frac32(a^2-1)=0`$ if $`a>1`$. *(iii)* If $`|y|^2\le\frac32`$ and $`y`$ lies on $`m\le3`$ of the planes $`y\cdot e_j=H_j`$, then $`|y|^2\ge2m/(m+1)`$. Indeed $`|y-X_j|^2=|y|^2+\Delta_j`$ on the plane, with $`\Delta_j=(a_j^2-1)H_j^2`$ for $`a_j\le1`$ and $`\frac32(a_j^2-1)`$ for $`a_j>1`$. Take these $`m`$ particles and the origin ($`a_0=1`$), $`n=m+1`$ points $`x_j`$. As $`|x_j-x_k|^2\ge4\max(a_j,a_k)^2=2a_j^2+2a_k^2+2|a_j^2-a_k^2|`$,

```math
n|y|^2+\sum_j\Delta_j\ \ge\ \frac1n\sum_{j\lt k}|x_j-x_k|^2\ \ge\ \frac{2(n-1)}n\sum_ja_j^2+\frac2n\sum_{j\ne0}|a_j^2-1|.
```

The right side is $`2(n-1)`$ plus the terms $`\frac{2(n-2)}n(a_j^2-1)`$ for $`a_j\lt1`$ and $`2(a_j^2-1)`$ for $`a_j>1`$. Each of them is at least $`\Delta_j`$, because $`n\le4`$ and $`H_j\ge1`$.

*(iv)* Let $`0\lt\lambda\lt1`$. Take the polytope $`𝒫`$ of all $`y`$ with $`y\cdot e_j\le H_j`$ and $`y\cdot e_k'\le\sqrt{3/2}`$, with so many additional unit vectors $`e_k'`$ that $`𝒫\subset B(0,\sqrt{3/2}/\lambda)`$. By (ii) the interior of $`\lambda𝒫`$ lies in $`D_i`$. By (iii) every point of a face of codimension $`m`$ has $`|y|^2\ge2m/(m+1)`$ (on an additional plane $`|y|^2\ge\frac32`$). Cut $`𝒫`$ into the simplices with the vertices $`0,p_1,p_2,p_3`$, where $`ℱ_1\supsetℱ_2\supsetℱ_3`$ are a face, an edge and a vertex and $`p_m`$ is the point of $`ℱ_m`$ nearest to 0. Then $`p_m\cdot p_k\ge|p_m|^2\ge2m/(m+1)`$ for $`k\ge m`$, so for $`0\le w\le t\le1`$

```math
|p_1+t(p_2-p_1)+w(p_3-p_2)|^2\ \ge\ 1+\tfrac13t^2+\tfrac16w^2 .
```

The unit ball therefore covers at most the part $`2\int_0^1\int_0^t(1+\frac{t^2}3+\frac{w^2}6)^{-3/2}dw\,dt`$ of every simplex. The inner integral is $`t/((1+\frac{t^2}3)\sqrt{1+\frac{t^2}2})`$, and with $`x=\sqrt{1+t^2/2}`$ the value is $`12\int_1^{\sqrt{3/2}}\frac{dx}{1+2x^2}=\varkappa`$. As $`𝒫`$ contains the unit ball, $`\nu(𝒫)\ge1/\varkappa`$ and $`\nu(D_i)\ge\lambda^3/\varkappa`$. Let $`\lambda\to1`$. ∎

Let $`C_i=\int z_i^{4/3}d\nu`$ over $`(D_i-X_i)/s_i`$, and $`C_i=0`$ if $`r_i=0`$. Then $`w_iC_i=\int_{D_i}h^{4/3}d\nu`$, so $`\sum_iw_iC_i\le I`$ for every configuration, and by (1)

```math
\Big\langle\sum_iw_i(C_i-1)\Big\rangle\le0.\qquad(5)
```

The set $`(D_i-X_i)/s_i`$ contains the ball $`v\lt\varrho`$, lies in the ball $`v\lt\sqrt{3/2}\,\varrho`$ and has a volume $`\ge\varrho^3/\varkappa`$. So for every $`m\in[0,1]`$

```math
C_i-1\ \ge\ \varrho^3-1+m\varrho^3\Big(\frac1\varkappa-1\Big)+\int_{v\lt\varrho}(z^{4/3}-1)d\nu-\int_{\varrho\lt v\lt\sqrt{3/2}\varrho}(m-z^{4/3})_+d\nu.\qquad(6)
```

## 6. Overlap energy along rays

Let $`L_i=\frac16\int_{A_i^c}|\nabla\varphi_i|^2d\nu`$, so $`L\ge\sum_iL_i=\sum_iw_i\,s_iL_i`$. Let $`e`$ be the direction from $`X_i`$ to a nearest particle, let $`\beta_i\lt\beta'\lt1`$, and use the coordinates $`u=(y-X_i)/s_i`$. If $`u\cdot e\ge\beta'`$, then $`y`$ is closer to the neighbour than to $`X_i`$, so $`y\notin A_i`$ or $`\varphi_i(y)=0`$; the gradient vanishes almost everywhere on the zero set. With $`\varphi(u)=g(\int_{B(u,|u|)}z\,d\nu)/|u|`$ we get $`s_iL_i\ge\frac16\int_{u\cdot e\ge\beta'}|\nabla\varphi|^2d\nu`$. Integrate along the rays $`u=r\omega`$, $`|\omega|=1`$, $`\xi=\omega\cdot e`$. If $`\hat r\ge\beta'/\xi`$, $`\hat r\lt1`$, then by Cauchy–Schwarz

```math
s_iL_i\ge\int\frac{d\omega}{4\pi}E_\omega,\qquad E_\omega=\tfrac12\int_{\hat r}^1(\partial_r\varphi)^2r^2dr\ \ge\ \frac{\hat r}{2(1-\hat r)}\big(\varphi(\hat r\omega)-\varphi(\omega)\big)_+^2 .
```

**Lemma 6.** Let $`b_1=B(\hat r\omega,\hat r)\subset b_2=B(\omega,1)`$, $`N_0=1-\hat r^3`$, $`0\lt\epsilon\lt N_0`$, $`\phi=g(\hat r^3+\epsilon)/\hat r`$, $`S=f_0(\hat r^3+\epsilon)/\hat r`$, $`0\le\lambda\le1`$ and $`\alpha=\lambda\frac{\hat r}{1-\hat r}\phi`$. Then

```math
E_\omega\ \ge\ \alpha\Big[\tfrac12\phi+S\epsilon-S\int_{b_1}\psi_+d\nu-\frac{g(\hat r^3)}{N_0}\int_{b_2\setminus b_1}\psi_-^2d\nu\Big].
```

*Proof.* Let $`p=\int_{b_1}(z-1)d\nu`$ and $`c=\int_{b_2\setminus b_1}\psi_-d\nu\le N_0`$. Then $`\varphi(\hat r\omega)=g(\hat r^3+p)/\hat r`$ and $`\varphi(\omega)\le g(1+p-c)`$. The function $`g(\hat r^3+p)/\hat r-g(1+p-c)`$ does not increase in $`p`$, because $`f_0`$ decreases and $`\hat r^3+p\le1+p-c`$. So $`\varphi(\hat r\omega)-\varphi(\omega)\ge g(\hat r^3+p_+)/\hat r-g(1-c)`$. By convexity $`g(\hat r^3+p_+)/\hat r\ge\phi-S(p_+-\epsilon)`$. With $`\zeta=(1-c)^{1/3}`$, $`g(1-c)/c^2=\frac12(2+\zeta)/(1+\zeta+\zeta^2)^2`$ increases with $`c`$, so $`g(1-c)\le g(\hat r^3)c^2/N_0^2\le g(\hat r^3)N_0^{-1}\int_{b_2\setminus b_1}\psi_-^2d\nu`$. Finally $`x_+^2\ge2\phi x-\phi^2`$, $`p_+\le\int_{b_1}\psi_+d\nu`$, and $`E_\omega\ge0`$ allows the factor $`\lambda`$. ∎

Choose $`\beta'=r^0\lt r^1\lt\ldots\lt r^n=r_{\max}\lt1`$ and use $`\hat r=r^k`$ for the rays with $`\xi\in\Xi_k=[\beta'/r^k,\beta'/r^{k-1}]`$; drop the rays with $`\xi\lt\beta'/r_{\max}`$. The measure $`d\omega/4\pi`$ is $`d\xi/2`$ times the uniform measure of the azimuth. The point $`u`$ lies in $`B(\hat r\omega,\hat r)`$ if and only if $`\cos\angle(\omega,u)>v/(2\hat r)`$. Let $`{\rm sh}_k(C,u)`$ be the part of $`\{\omega:\xi\in\Xi_k\}`$ with $`\cos\angle(\omega,u)>C`$. With $`\epsilon_k,\phi_k,S_k`$ as in Lemma 6 and $`\alpha_k=\frac12|\Xi_k|\lambda\frac{r^k}{1-r^k}\phi_k`$

```math
s_iL_i\ \ge\ E_0-\int K\psi_+d\nu-\int W\psi_-^2d\nu,\qquad E_0=\sum_k\alpha_k\big(\tfrac12\phi_k+S_k\epsilon_k\big),\qquad(7)
```

```math
K(u)=\sum_k\alpha_kS_k\,{\rm sh}_k\Big(\frac v{2r^k},u\Big),\qquad W(u)=\sum_k\frac{\alpha_kg((r^k)^3)}{1-(r^k)^3}\Big[{\rm sh}_k\Big(\frac v2,u\Big)-{\rm sh}_k\Big(\frac v{2r^k},u\Big)\Big].
```

$`K=0`$ for $`v\ge2r_{\max}`$ and $`W=0`$ for $`v\ge2`$.

## 7. What has to be proved for one particle

Fix $`\mu=3.75\cdot10^{-5}`$. By (4), (5) and (P1), $`R+\langle L\rangle\ge\langle\sum_iw_i\Phi_i\rangle`$ with

```math
\Phi_i=J(z_i)+𝒦(z_i)+s_iL_i+\mu(C_i-1).
```

If always $`\Phi_i\ge\delta`$, then $`R+\langle L\rangle\ge\delta I`$ by (1), and the claim follows. $`\Phi_i`$ depends only on $`z=z_i`$, on the direction $`e`$ and on $`\beta=\beta_i`$; for $`s_iL_i`$ and $`C_i`$ we insert (7) and (6).

The table `ROWS` divides $`\beta\in[0,\infty)`$ into 85 ranges. Row 0 is $`\beta\ge0.948`$; there $`\varrho=0.948`$ and only $`s_iL_i\ge0`$ is used. Row $`k`$ is $`\varrho_k\le\beta\lt\varrho_{k-1}`$; there $`\varrho=\varrho_k`$ and $`\beta'=\varrho_{k-1}`$. The last row has $`\varrho=0`$. The other entries of a row ($`r_{\max}`$, $`\lambda`$, the points $`\epsilon_k`$, $`m`$) come from a numerical optimisation; every admissible value is allowed.

## 8. Densities without spikes

Let first $`z\le Z_0=5`$, and drop $`𝒦\ge0`$. Put $`{\rm pack}=\mu[\varrho^3-1+m\varrho^3(\frac1\varkappa-1)]`$. Then

```math
\Phi\ \ge\ \Phi_{\rm row}:=E_0+{\rm pack}-\int\max(G_+,G_-)\,d\nu(u),
```

where $`G_+(u)=\max_{1\le z\le Z_0}\left[K(z-1)-T(v,z)-\mu1_{\{v\lt\varrho\}}(z^{4/3}-1)\right]`$ and $`G_-(u)\ge0`$ is an upper bound for the loss at a point with $`z\lt1`$. From $`1-(1-\psi)^{4/3}\le\frac43\psi-\frac29\psi^2`$ (all further Taylor coefficients of $`(1-\psi)^{4/3}`$ are positive), with $`c_-=c_-(v)`$ and $`G_0=\frac{(4\mu/3)^2}{4(c_--W+2\mu/9)}`$:

* $`v\lt\varrho`$: $`G_-=G_0`$ (if the denominator is not positive, the program takes $`G_0=1`$);
* $`\varrho\lt v\lt\sqrt{3/2}\,\varrho`$: $`G_-=\max\left(\mu(m-1)+G_0,\ (W-c_-)_+\right)`$;
* $`v>\sqrt{3/2}\,\varrho`$: $`G_-=(W-c_-)_+`$.

`row()` proves $`\Phi_{\rm row}\ge\delta`$ for every row. The smallest value is $`2.911\cdot10^{-6}`$.

**Cells.** $`v`$ and the angle $`\angle(u,e)`$ are divided into cells (step 0.01 or 0.005 in $`v`$; 120 or 240 angles; 60 or 120 rings $`\Xi_k`$). All numbers $`\rho`$, $`v_c`$, $`\varrho`$, $`\sqrt{3/2}\,\varrho`$, $`2r_{\max}`$ are cell boundaries. In every cell $`K`$ and $`W`$ are replaced by upper bounds, $`T`$ and $`c_-`$ by lower bounds:

* $`T`$, $`c_-`$: every term is a decreasing function of $`v`$ where it is active, so it is taken at the outer end of the cell, and only terms that are active in the whole cell are used.
* $`G_+`$: between two consecutive points of the set of all $`\rho^3/v^3`$ and 1.5, 2, 3, 4 the bracket is a quadratic function of $`z`$ plus $`-\mu z^{4/3}`$, and $`z^{4/3}`$ is replaced by its tangent at the left end. The maximum of the quadratic function is explicit.
* $`{\rm sh}_k`$: for fixed $`\xi`$ and $`c=\cos\angle(u,e)`$ the part of the azimuths with $`\cos\angle(\omega,u)>C`$ is $`\frac1\pi\arccos t`$, $`t=(C-\xi c)/\sqrt{(1-\xi^2)(1-c^2)}`$ (cut off at $`\pm1`$). $`\partial_ct`$ has the sign of $`cC-\xi`$, and $`\partial_\xi t`$ has the sign of $`\xi C-c`$. So for $`0\le C\lt1`$ on a box $`[\xi_1,\xi_2]\times[c_1,c_2]`$, $`\xi_1>0`$, the largest $`t`$ is at a corner. The smallest $`t`$ is on the side $`\xi=\xi_2`$ at the point of $`[c_1,c_2]`$ nearest to $`\xi_2/C`$, or on the side $`c=c_2`$ at the point of $`[\xi_1,\xi_2]`$ nearest to $`c_2/C`$: there is no critical point inside, and on the two other sides the smallest value has $`\partial_\xi t\lt0`$ or $`\partial_ct\lt0`$ unless it is at a common corner.

## 9. Spikes

Now let $`z`$ be arbitrary. Put $`\bar z=\min(z,Z_0)`$, $`\zeta=(z-Z_0)_+`$, $`\hat K(v)=\max_{|u|=v}K(u)`$, $`K^s(v)=[\hat K(v)-\frac43\mu Z_0^{1/3}1_{\{v\lt\varrho\}}]_+`$,

```math
j_+=\int T(v,\bar z)\,d\nu,\qquad j_{ex}=\int\big[T(v,\bar z)-\hat K(v)(\bar z-1)_+\big]_+d\nu\ \le\ j_+ .
```

Let $`n=\delta-{\rm pack}+\int G_-^0d\nu`$, where $`G_-^0`$ is $`G_-`$ with $`W=0`$. In $`𝒦(z)`$ we have $`\theta^3Z_0\ge1`$, so $`\gamma`$ depends on $`\bar z`$ only and $`p\ge a^{-3}\int_{B(y,a\theta)}\zeta\,d\nu`$. Let $`𝒦(\zeta)`$ be the integral of Lemma 4 with this smaller $`p`$. $`\Psi(\gamma,p)`$ is concave and nondecreasing in $`p`$ and $`\Psi(\gamma,0)=0`$. So $`𝒦(\zeta)`$ is concave and nondecreasing in the measure $`\zeta`$, also for point masses, and $`𝒦(0)=0`$. $`T(v,z)`$ does not decrease in $`z`$, $`z^{4/3}-\bar z^{4/3}\ge\frac43Z_0^{1/3}\zeta`$, and at a point with $`\bar z\ge1`$ the integrand of §8 is at least $`-G_+`$ and at least $`T-\hat K(\bar z-1)`$, hence at least $`-G_++[T-\hat K(\bar z-1)]_+`$. This gives (8). For (9) use only $`s_iL_i\ge0`$.

```math
\Phi\ \ge\ \delta+j_{ex}+𝒦(\zeta)-\int K^s\zeta\,d\nu,\qquad(8)
```

```math
\Phi\ \ge\ \delta-n+j_++𝒦(\zeta).\qquad(9)
```

**Lemma 7.** If $`n\le0`$, then $`\Phi\ge\delta`$. If $`n>0`$, then $`\Phi\ge\delta`$ for all $`z`$ provided that for every $`u_0`$ with $`K^s(|u_0|)>0`$, for $`P=n/K^s(|u_0|)`$, and for every $`\bar z\le Z_0`$ with $`j_+\lt n`$

```math
𝒦(P\delta_{u_0})+j_{ex}\ \ge\ n.\qquad(10)
```

*Proof.* If $`n\le0`$ or $`j_+\ge n`$, use (9). Let $`j_+\lt n`$ and $`M=\int K^s\zeta d\nu`$. If $`M=0`$, use (8). Otherwise $`\pi(du_0)=K^s\zeta d\nu/M`$ is a probability measure and $`\zeta\ge\int\pi(du_0)\frac M{K^s(u_0)}\delta_{u_0}`$, so $`𝒦(\zeta)\ge\int\pi(du_0)𝒦(\frac MnP\delta_{u_0})`$. If $`M\ge n`$, this is at least $`n-j_{ex}\ge n-j_+`$, and (9) gives $`\Phi\ge\delta`$. If $`M\lt n`$, then by concavity it is at least $`\frac Mn(n-j_{ex})\ge M-j_{ex}`$, and (8) gives $`\Phi\ge\delta`$. ∎

**Certificate for (10).** Divide $`\theta`$ and $`a`$ into cells $`(\theta_1,\theta_2]\times(a_1,a_2]`$ and choose for every cell a number $`0\le k\le\min(1,P/a_2^3)`$. In $`\Psi=\max(2k\gamma-k^2)`$ use this $`k`$ if $`u_0\in B(y,a\theta)`$ and $`k=0`$ otherwise. If $`|u_0|/\theta_1+a_2\le D_0`$, all these $`y`$ satisfy $`|y|\le D_0\theta`$; other cells are not used. The normalised volume of the intersection of two unit balls at the distance $`x`$ is $`{\rm ov}(x)=1-\frac34x+\frac1{16}x^3`$ ($`x\le2`$), a convex decreasing function. Integration over $`y`$ gives

```math
𝒦(P\delta_{u_0})\ \ge\ \sum_{\rm cells}\Big[(2k-k^2)\,A_*-2k\,B_*\int\min(\theta_2^3\bar z,1)\,{\rm ov}\Big(\frac{|u-u_0|}{a_2\theta_2}\Big)d\nu(u)\Big],
```

$`A_*=D_0^{-3}\int\theta^{-5}d\theta\int\omega a^3da`$, $`B_*=D_0^{-3}\int\theta^{-8}d\theta\int\omega\,da`$ over the cell. Let $`F_*(z,|u-u_0|)`$ be the sum of $`2k\,B_*\min(\theta_2^3z,1)\,{\rm ov}`$. For every $`s\ge0`$ and every $`\bar z`$ with $`j_+\lt n`$

```math
𝒦(P\delta_{u_0})+j_{ex}\ \ge\ \sum(2k-k^2)A_*-sn-\int\max_{0\le z\le Z_0}\Theta\,d\nu(u),
```

$`\Theta=F_*(z,|u-u_0|)-sT(v,z)-\left[T(v,z)-\hat K(v)(z-1)_+\right]_+`$.

The integral is bounded from above on cells of $`(|u-u_0|,\cos\angle(u-u_0,u_0))`$: $`T`$ is replaced by its minimum and $`\hat K`$ by its maximum over the values of $`v`$ in the cell and over a small interval of $`|u_0|`$. $`z`$ runs through 60 or 90 intervals ($`F_*`$ at the right end, $`T`$ at the left end; the first interval contains all $`z\le1`$). $`F_*`$ is convex in $`|u-u_0|`$, so the maximum over $`z`$ is at most the linear interpolation of its values at the two ends of the cell. The numbers $`k`$ and $`s`$ are found by an iteration; every value is allowed. `spikes()` covers all $`|u_0|\lt2`$ with $`K^s>0`$ by such intervals, with $`P=n/\max K^s`$. The smallest quotient of the two sides of (10) is 1.011 (1274 certificates).

This proves $`\Phi_i\ge\delta`$ for every particle, hence $`D[h]-V_{ee}\le(\frac9{10}-\delta)I`$ and $`C_{\rm LO}\le(\frac9{10}-\delta)(4\pi/3)^{1/3}`$. ∎

## 10. Lower end

$`C_{\rm LO}`$ is at least minus the energy per particle of the uniform electron gas of density 1 (Lewin, Lieb, Seiringer 2018), which is at most the jellium energy of the BCC Wigner crystal (Cotar, Petrache 2017; Lewin, Lieb, Seiringer 2019). The program evaluates the Ewald sums of the BCC lattice with splitting parameter $`\pi`$ over all shells $`n\le621`$ (exact shell counts). At most $`27n^{3/2}`$ points have norm $`\le n`$, and every omitted term is $`\le e^{-0.3968\pi n}`$; the tail is below $`10^{-330}`$. The result is rounded down to 320 digits.

## 11. Rounding errors

The polynomials of §3 are checked in exact rational arithmetic and the lower end with 350 digits. §8 and §9 use double precision with explicit allowances, not interval arithmetic:

* All sums have fewer than $`10^8`$ operations on numbers whose relative error is below $`10^{-11}`$. Except for the final differences the terms of each sum have one sign. All terms of $`\Phi_{\rm row}`$ are below $`10^{-1}`$ in absolute value and add up to less than 1, so the error of $`\Phi_{\rm row}`$ is below $`10^{-10}`$. The program requires $`\Phi_{\rm row}\ge1.001\,\delta`$, a margin of $`2.9\cdot10^{-9}`$; the actual margin is at least $`1.1\cdot10^{-8}`$.
* $`t`$ in $`\frac1\pi\arccos t`$ is shifted by $`10^{-9}`$ and its numerator by $`10^{-12}`$ in the safe direction before the arccosine is taken. This is far above the rounding error of $`t`$, so the large derivative of the arccosine near $`\pm1`$ does no harm.
* The pair weights, $`T`$, $`c_-`$, $`A_*`$ and $`1/B_*`$ are multiplied by $`1-10^{-9}`$, $`\varkappa`$ by $`1+10^{-12}`$. The intervals of $`|u_0|`$ are enlarged by $`10^{-6}`$. Every certificate must give a quotient $`\ge1.001`$ in (10).

## 12. Independent checks (not part of the proof)

* §3: both sides of (2) for 12 radial densities (Gaussian, exponential, shell, ball with ripples; 2, 8 and 40 particles): the left side is between 0.26 and 0.51 of the right side.
* §4: the identity of Lemma 2 on random functions (error $`10^{-14}`$); the inequality of Lemma 3 with the 68 weights in Fourier space (smallest quotient 1.00002) and the distribution of a pair of points between $`T`$ and $`c_-`$ on random pairs.
* §5: 2689 random clusters of balls with different radii around a central one: the smallest $`\nu(D_i)/r_i^3`$ is 1.333; the lemma says $`\ge1/\varkappa=1.2827`$.
* §6: Lemma 6 for 1600 random densities and rays; the bounds of $`{\rm sh}_k`$ on 6 million random points: no violation.
* §8: $`\Phi`$ of 14 rows evaluated with another discretisation and without Lemma 6 (exact charges and energies on every ray), for the density that is worst according to the program, for scaled copies of it and for random densities. It is always above $`\Phi_{\rm row}`$. In row 0 the worst density gives $`3.08\cdot10^{-6}`$ and the program proves $`2.98\cdot10^{-6}`$; in row 16 the numbers are $`3.24\cdot10^{-6}`$ and $`2.95\cdot10^{-6}`$.
* §9: the left side of (10) by Monte Carlo integration for 12 positions $`u_0`$, with explicit densities $`\bar z`$ and with the density that is worst for the certificate: always above the certificate. $`\Phi`$ for 432 densities with spikes: at least $`1.2\cdot10^{-5}`$.
* The whole program on ARM and as x86-64 (Rosetta 2) prints the same interval.

## 13. What is not claimed

The result does not settle the problem: the gap between $`1.4442`$ and $`1.4508`$ remains. The proof relies on the lemmas (P1)–(P4) of Pálsson's preprint, as the other open claims below the ion-sphere value do. This proof is not formalised. No code or data of other contributions was used.

## References

* G. K. Pálsson, *The Lieb–Oxford constant lies below the ion-sphere value*, arXiv:2612.12980 (2026).
* Yong Li, *A quantitative improvement of the ion-sphere gap in the three-dimensional Lieb–Oxford inequality*, Hexagon 2612.02335v1 (2026), CC BY 4.0: the bound with $`\delta=6\cdot10^{-7}`$. Source of Lemmas 1, 2, 4, of the use of pairs in Lemma 3, of the cells $`D_i`$ and of the overlap energy along rays.
* M. Kolli, *A Lean proof of Yong Li's Lieb–Oxford bound and a numerical refinement*, Hexagon 2612.05146v1 (2026), CC BY 4.0: used here for Li's argument, in particular for parts (i)–(iv) of Lemma 5 and for the integral with $`1+\frac{t^2}3+\frac{w^2}6`$.
* C. A. Rogers, *The packing of equal spheres*, Proc. London Math. Soc. 8, 609 (1958).
* M. Lewin, E. H. Lieb, R. Seiringer, *Statistical mechanics of the uniform electron gas*, J. Éc. polytech. Math. 5, 79 (2018), arXiv:1705.10676.
* M. Lewin, E. H. Lieb, R. Seiringer, *Floating Wigner crystal with no boundary charge fluctuations*, Phys. Rev. B 100, 035127 (2019), arXiv:1905.09138.
* C. Cotar, M. Petrache, *Equality of the jellium and uniform electron gas next-order asymptotic terms for Coulomb and Riesz potentials*, arXiv:1707.07664 (2017).
