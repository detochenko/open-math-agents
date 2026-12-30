# Upper bound for the staggered magnetization of the square-lattice Heisenberg antiferromagnet

**Claim:** $`\limsup_L\mu_L\le 0.0415`$, that is $`m_s\le 0.3529`$ whenever $`m_s`$ is defined. The interval is [0, 0.0415].

The trivial upper bound is 1/12 = 0.0833 ($`m_s\le 1/2`$); the Monte Carlo value is 0.0315. Only the upper end is a result: the lower end is the trivial $`\mu_L\ge0`$, and the known lower bound 7.63e-4 is neither used nor proved here. This reaches milestone (ii), b <= 0.05. It does not settle the problem (width 1e-3).

`run.py` needs NumPy and mpmath, one core, 1 GB of memory and about 10-25 s.

**Idea.** In a weak staggered field along axis 3 the magnetization $`m`$ is the expectation value of a commutator of $`S^1`$ at a momentum near $`Q=(\pi,\pi)`$ with $`S^2`$ at a momentum near 0. So a large $`m`$ needs large transverse fluctuations (uncertainty relation). These are limited by the sum rule $`(S^1_x)^2=1/4`$, by the infrared bound of Dyson, Lieb and Simon, and by moments of the spectral measures, which are expectation values of local operators. The local expectation values are limited by operator inequalities on a cluster of 4 x 4 sites. The best combination of all these inequalities is a semidefinite program. `run.py` contains a solution of its dual and verifies it; sections 1-7 prove that this gives the bound.

## 1. The state

Write $`(-1)^x=(-1)^{x_1+x_2}`$ and $`H=H_L`$. For $`h\ge0`$ let $`H(h)=H-h\sum_x(-1)^xS^3_x`$, let $`E_L(h)`$ be its lowest eigenvalue and $`P`$ the projection on the eigenspace of $`E_L(h)`$. In sections 1 and 3-7,

```math
\langle A\rangle=\mathrm{tr}(PA)/\mathrm{tr}P .
```

This is the limit of the Gibbs state for temperature to 0. It has all symmetries of $`H(h)`$:

* (S1) translations by vectors $`a`$ with $`a_1+a_2`$ even;
* (S2) translations with $`a_1+a_2`$ odd, combined with the rotation of all spins by $`\pi`$ about axis 1, $`(S^1,S^2,S^3)\to(S^1,-S^2,-S^3)`$;
* (S3) rotations and reflections of the lattice which fix the origin;
* (S4) rotations of all spins about axis 3;
* (S5) complex conjugation in the usual basis, in which $`S^1,S^3,iS^2`$ are real: $`P`$ is a real matrix.

(1.1) By (S5), $`\langle A\rangle=\langle A^T\rangle`$ for real matrices $`A`$. So $`\langle A\rangle=0`$ for antisymmetric $`A`$. Moreover $`\langle AB\rangle=\frac12\langle\{A,B\}\rangle`$ if $`A,B`$ are both symmetric or both antisymmetric, and $`\langle AB\rangle=\frac12\langle[A,B]\rangle`$ if one is symmetric and the other one antisymmetric.

(1.2) $`\langle[H(h),A]\rangle=0`$ and $`\langle A^*[H(h),A]\rangle\ge0`$ for all $`A`$, because $`[H(h),A]P=(H(h)-E_L(h))AP`$.

Let $`m_{L,h}=(-1)^x\langle S^3_x\rangle`$. It does not depend on $`x`$, by (S1) and (S2).

## 2. From $`\mu_L`$ to a field

The limits $`e(h)=\lim_LE_L(h)/L^2`$ exist (cut the torus into boxes; removing a bond changes the lowest eigenvalue by at most 3/4). $`e`$ is concave, and $`e(h)\le e(0)`$ because the ground state of $`H`$ is a trial state with $`\langle S^3_x\rangle=0`$. So $`(e(0)-e(h))/h`$ is nonnegative and nondecreasing in $`h>0`$. Define

```math
m_+=\lim_{h\downarrow0}\frac{e(0)-e(h)}{h}=\inf_{h>0}\frac{e(0)-e(h)}{h}.
```

**Proposition 1.** $`3\limsup_L\mu_L\le m_+^2`$.

*Proof.* For even $`\ell`$ let $`B=\{0,\dots,\ell-1\}^2`$ and $`\vec M_B=\sum_{x\in B}(-1)^x\vec S_x`$. The ground state $`\Omega_L`$ is a singlet, so $`3\mu_L=\langle\Omega_L,|\vec M_{\Lambda_L}|^2\Omega_L\rangle/L^4`$. The operator $`\vec M_{\Lambda_L}/L^2`$ is the average of the $`L^2/2`$ operators $`\vec M_{B+a}/\ell^2`$, $`a_1+a_2`$ even, since every site is covered $`\ell^2/2`$ times. The square is operator convex and $`\Omega_L`$ is translation invariant, hence $`3\mu_L\le\langle\Omega_L,|\vec M_B|^2\Omega_L\rangle/\ell^4`$. Take a subsequence with $`\mu_L\to\bar\mu=\limsup\mu_L`$ on which the states $`\Omega_L`$ converge on all local operators, to a state $`\rho`$ of the infinite lattice. It is translation invariant with energy $`e(0)`$ per site, and $`3\bar\mu\le\rho(|\vec M_B|^2)/\ell^4`$ for all even $`\ell`$.

Let $`\rho=\int\rho_\alpha\,dP(\alpha)`$ be the decomposition into states which are ergodic under the even translations, and $`\vec m_\alpha=\frac12\rho_\alpha(\vec S_0-\vec S_{e_1})`$. Up to $`O(1/\ell)`$, $`\vec M_B/\ell^2`$ is the average of the even translates of $`\frac12(\vec S_0-\vec S_{e_1})`$ in $`B`$. By the mean ergodic theorem $`\rho_\alpha(|\vec M_B|^2)/\ell^4\to|\vec m_\alpha|^2`$ for $`\ell\to\infty`$. So $`3\bar\mu\le\int|\vec m_\alpha|^2dP(\alpha)`$.

Let $`\varepsilon_\alpha`$ be the energy per site of $`\rho_\alpha`$. Restrict $`\rho_\alpha`$ to $`B`$ and use it as a trial state on the torus $`\Lambda_\ell`$ with a staggered field $`h\ge0`$ in the direction of $`\vec m_\alpha`$. The lowest eigenvalue does not depend on the direction of the field, so $`E_\ell(h)\le\ell^2(\varepsilon_\alpha-h|\vec m_\alpha|)+O(\ell)`$ and $`e(h)\le\varepsilon_\alpha-h|\vec m_\alpha|`$. For $`h=0`$ this is $`\varepsilon_\alpha\ge e(0)`$. Since $`\int\varepsilon_\alpha dP=e(0)`$, almost all $`\varepsilon_\alpha`$ are equal to $`e(0)`$. Then $`|\vec m_\alpha|\le(e(0)-e(h))/h`$ for all $`h>0`$, that is $`|\vec m_\alpha|\le m_+`$. ∎

**Proposition 2.** $`\liminf_Lm_{L,h}\ge m_+`$ for every $`h>0`$.

*Proof.* $`E_L(0)\le\langle H\rangle=E_L(h)+hL^2m_{L,h}`$, so $`m_{L,h}\ge(E_L(0)-E_L(h))/(hL^2)\to(e(0)-e(h))/h\ge m_+`$. ∎

**Consequence (2.1).** Suppose $`m_{L,h}\le B+Kh+\delta_L`$ for $`h\in(0,1]`$ and all large even $`L`$, with $`K`$ independent of $`L,h`$ and $`\delta_L\to0`$. Then $`m_+\le B`$ and $`\limsup\mu_L\le B^2/3`$.

From now on $`X\simeq Y`$ and $`X\lesssim Y`$ mean equality and inequality up to an error of this kind, $`Kh+\delta_L`$; $`K`$ and $`\delta_L`$ depend on the certificate only. We write $`m`$ for $`m_{L,h}`$.

## 3. Spectral measures and local quantities

Let $`q,k`$ be in the dual lattice $`(2\pi/L)(\mathbb Z/L)^2`$, $`S^a_q=L^{-1}\sum_xe^{iq\cdot x}S^a_x`$, and let $`\mathrm{av}(F)=L^{-2}\sum_qF(q)`$. For bounded $`F`$ with a null set of discontinuities this converges to the mean value of $`F`$ over the zone. For $`r=(r_1,r_2)`$ let

```math
\mathrm{har}_r(q)=\tfrac12(\cos r_1q_1\cos r_2q_2+\cos r_2q_1\cos r_1q_2),\qquad \gamma=\mathrm{har}_{(1,0)}=\tfrac12(\cos q_1+\cos q_2);
```

$`\mathrm{har}_r(q)`$ is the average of $`e^{iq\cdot r'}`$ over the orbit of $`r`$ under (S3); we write $`r'\sim r`$ for the points of the orbit, and $`(-1)^r=(-1)^{r_1+r_2}`$.

Put $`\mathcal L=H(h)-E_L(h)\ge0`$ and $`b_x=-iS^2_x`$, a real antisymmetric matrix. For the two operators $`A_1=S^1_{Q+k}`$, $`A_2=b_k=L^{-1}\sum_xe^{ik\cdot x}b_x`$ there is a positive semidefinite 2 x 2 matrix $`\mu_k`$ of measures on $`[0,\infty)`$ with $`\langle A_i^*\varphi(\mathcal L)A_j\rangle=\int\varphi\,d\mu_{k,ij}`$. It is real by (S5) and the reflection $`x\to-x`$. By (S4), $`S^2_k`$ has the same spectral measure as $`S^1_k`$. So

```math
\mu_k=\begin{pmatrix}\sigma_{Q+k}&\beta_k\\ \beta_k&\sigma_k\end{pmatrix}\succeq0,\qquad \beta_{Q+k}=\beta_k ,
```

where $`\sigma_q`$ is the spectral measure of $`S^1_q`$. The last relation (3.1) follows from the rotation $`(S^1,S^2)\to(S^2,-S^1)`$ and the reality of $`\beta_k`$. Let $`\sigma_n(q)=\int\omega^nd\sigma_q`$ and $`\beta_n(k)=\int\omega^nd\beta_k`$.

Let $`\mathrm{ad}(A)=[H,A]`$, *without* the field, on a lattice so large that the supports below do not wrap around it. The certificate uses the local quantities

```math
\begin{aligned}
&c_x=-\langle S^1_0S^1_{e_1}\rangle,\quad c_z=-\langle S^3_0S^3_{e_1}\rangle,\quad X_r=(-1)^r\langle S^1_0S^1_r\rangle,\\
&N_r=-\tfrac12\langle\{\mathrm{ad}S^1_r,\mathrm{ad}S^1_0\}\rangle,\qquad U_r=\tfrac12(-1)^r\langle\{S^1_r,\mathrm{ad}\,b_0\}\rangle,\\
&T_r=\tfrac12\sum_{r'\sim r}\langle[S^1_{r'},\mathrm{ad}^3S^1_0]\rangle,\qquad R_r=\tfrac12\sum_{r'\sim r}(-1)^{r}\langle[S^1_{r'},\mathrm{ad}^2b_0]\rangle .
\end{aligned}
```

The moments are given by them:

* (3.3) $`\mathrm{av}(\sigma_0)=\frac14`$, $`\ \mathrm{av}(\gamma\sigma_0)=-c_x`$, $`\ \mathrm{av}(\mathrm{har}_r\sigma_0)=(-1)^rX_r`$;
* (3.4) $`\sigma_1(q)\simeq2(c_x+c_z)(1-\gamma(q))`$;
* (3.5) $`\mathrm{av}(\mathrm{har}_r\sigma_2)\simeq N_r`$;
* (3.6) $`\sigma_3(q)\simeq\sum_rT_r(\mathrm{har}_r(q)-1)`$;
* (3.7) $`\beta_0(k)=m/2`$, $`\ \mathrm{av}(\mathrm{har}_r\beta_1)\simeq U_r`$ for even $`r`$;
* (3.8) $`\beta_2(k)\simeq\sum_{r\ \mathrm{even}}R_r(\mathrm{har}_r(k)-1)`$.

The sums run over the orbits $`r\ne0`$. *Proof.* $`\mathcal L^nAP=\mathrm{ad}_h^n(A)P`$ with $`\mathrm{ad}_h(A)=[H(h),A]`$, and $`\mathrm{ad}_h^n(A)-\mathrm{ad}^n(A)`$ is, for $`A=S^1_0`$ or $`b_0`$, a polynomial in $`h`$ without constant term whose coefficients are local operators independent of $`L`$. By (S1) and (S2),

```math
\sigma_n(q)=\sum_re^{-iq\cdot r}\langle S^1_r\,\mathrm{ad}_h^nS^1_0\rangle,\qquad \beta_n(k)=\sum_re^{-ik\cdot r}(-1)^r\langle S^1_r\,\mathrm{ad}_h^nb_0\rangle,
```

and $`\langle S^1_r\mathcal L^2S^1_0\rangle=-\langle\mathrm{ad}_hS^1_r\,\mathrm{ad}_hS^1_0\rangle`$. Every commutator with $`H`$ changes symmetric into antisymmetric real matrices and vice versa, so (1.1) gives the commutators and anticommutators. The sum over all $`r`$ of $`\langle[S^1_r,\mathrm{ad}^nS^1_0]\rangle`$ is zero because $`\sum_rS^1_r`$ commutes with $`H`$; the same holds for $`\langle(-1)^r[S^1_r,\mathrm{ad}^2b_0]\rangle=\langle[S^1_0,\mathrm{ad}^2b_{-r}]\rangle`$ (by (S2)). This gives the terms $`-1`$. In (3.8) the odd $`r`$ do not contribute because of (3.1). $`S^1_0b_0=\frac12S^3_0`$ and $`\langle S^1_xb_y\rangle=0`$ for $`x\ne y`$ by (1.1) give $`\beta_0`$. (3.4) is an identity between classes of operators (section 6), checked by the program. ∎

## 4. Infrared bound

**Proposition 3.** For $`q\ne Q`$ the measure $`\sigma_q`$ has no atom at $`\omega=0`$, and $`\int\omega^{-1}d\sigma_q\le\dfrac1{8(1+\gamma(q))}`$.

*Proof* (Dyson, Lieb, Simon 1978; for ground states Neves, Perez 1986 and Kennedy, Lieb, Shastry 1988). Rotate the spins of the odd sublattice by $`\pi`$ about axis 2. Then $`H(h)`$ becomes

```math
H'=-\sum_{\langle xy\rangle}\left[S^1_xS^1_y+(iS^2_x)(iS^2_y)+S^3_xS^3_y\right]-h\sum_xS^3_x
```

with real matrices $`S^1,iS^2,S^3`$. For real $`g`$ let $`H'(g)`$ be $`H'`$ with $`-S^1_xS^1_y`$ replaced by $`\frac12(S^1_x-S^1_y-g_x+g_y)^2-\frac14`$ on every bond, so $`H'(0)=H'`$. $`H'(g)`$ has the form which is reflection positive for the reflections in planes between the sites; the field is a real one-site term, equal at all sites. So Gaussian domination holds: $`\mathrm{tr}\,e^{-\beta H'(g)}\le\mathrm{tr}\,e^{-\beta H'}`$. Let $`(A,B)=Z^{-1}\int_0^1\mathrm{tr}(e^{-s\beta H'}A^*e^{-(1-s)\beta H'}B)ds`$. The terms of second order in $`g`$ give

```math
\beta\,(G,G)\le\sum_{\langle xy\rangle}|g_x-g_y|^2,\qquad G=\sum_{\langle xy\rangle}(g_x-g_y)(S^1_x-S^1_y),
```

for real and then for complex $`g`$. For $`g_x=L^{-1}e^{ip\cdot x}`$ the right side is $`4(1-\gamma(p))`$ and $`G=4(1-\gamma(p))S^1_p`$, so $`\beta(S^1_p,S^1_p)\le1/(4(1-\gamma(p)))`$ for $`p\ne0`$. In the original variables $`S^1_p`$ is $`S^1_{p+Q}`$. With $`q=p+Q`$ this is $`\beta(S^1_q,S^1_q)\le1/(4(1+\gamma(q)))`$ in the Gibbs state of $`H(h)`$. In an eigenbasis,

```math
\beta(A,A)=Z^{-1}\sum_{i,j}|A_{ij}|^2\,\frac{e^{-\beta E_j}-e^{-\beta E_i}}{E_i-E_j}
```

(with the value $`\beta e^{-\beta E_i}`$ of the quotient if $`E_i=E_j`$). Let $`\beta\to\infty`$. The terms with both states in the ground space are proportional to $`\beta`$, so these matrix elements of $`S^1_q`$ vanish: there is no atom at 0. The other terms converge to $`\int\omega^{-1}d\sigma_q+\int\omega^{-1}d\sigma_{-q}=2\int\omega^{-1}d\sigma_q`$. ∎

## 5. The inequality in momentum space

Let $`A,B,D,\eta_0,\eta_2`$ be continuous real functions on the zone with the symmetry of the square, let $`S`$ be a number and

```math
W=\sum_rw_r\mathrm{har}_r,\qquad V=\sum_rv_r\mathrm{har}_r,\qquad u=\sum_{r\ \mathrm{even}}u_r\mathrm{har}_r
```

finite sums ($`r\ne0`$ in $`W`$). Define

```math
\begin{aligned}
f(q;\omega)&=\frac{A(q)}\omega+\frac{S-W(q)}2-B(q)\,\omega-\frac{V(q)}2\,\omega^2-D(q)\,\omega^3,\\
\kappa(k;\omega)&=\eta_0(k)+\frac{u(k)}2\,\omega+\eta_2(k)\,\omega^2,\qquad
P_k(\omega)=\begin{pmatrix}f(Q+k;\omega)&-\kappa(k;\omega)\\-\kappa(k;\omega)&f(k;\omega)\end{pmatrix}.
\end{aligned}
```

Hypotheses:

* **(H1)** $`P_k(\omega)`$ is positive semidefinite for all $`k`$ and all $`\omega>0`$.
* **(H2)** $`A\ge0`$ and $`A(q)\le\mathrm{const}\,(1+\gamma(q))`$.

Define multipliers $`x_i`$ of the local quantities by

```math
\begin{aligned}
&x_m=\mathrm{av}(\eta_0)-1,\quad x_{c_z}=4\,\mathrm{av}(B(1-\gamma)),\quad x_{c_x}=x_{c_z}-w_{(1,0)},\quad x_{X_r}=(-1)^rw_r,\\
&x_{N_r}=v_r,\quad x_{U_r}=u_r,\quad x_{T_r}=2\,\mathrm{av}(D(\mathrm{har}_r-1)),\quad x_{R_r}=2\,\mathrm{av}(\eta_2(\mathrm{har}_r-1)),
\end{aligned}
```

where av now denotes the mean value over the zone (limit $`L\to\infty`$), and let $`\sum_ix_ic_i=x_mm+x_{c_x}c_x+x_{c_z}c_z+\sum_rx_{X_r}X_r+\dots`$

**Proposition 4.** (H1) and (H2) imply

```math
m+\sum_ix_ic_i\ \lesssim\ C,\qquad C=\frac S4+\mathrm{av}\!\left(\frac A{4(1+\gamma)}\right).
```

*Proof.* The trace of the product of two positive matrices is nonnegative, so for every $`k`$

```math
t_k=\int\mathrm{tr}\,P_k(\omega)\,d\mu_k(\omega)\ge0 .
```

Here $`\omega=0`$ needs a remark. If $`k\ne0,Q`$, the measures have no atom there. If $`k=0`$, $`\sigma_Q`$ may have one, but $`\sigma_0`$ has none, so $`\beta_0`$ has none either; $`A(Q)=0`$, and $`f(Q;0)=\lim_{\omega\downarrow0}f(Q;\omega)\ge0`$ by (H1). The same holds for $`k=Q`$ with the entries exchanged. Now average over $`k`$. With Proposition 3 and (3.3)-(3.8),

```math
\begin{aligned}
0\le\tfrac12\mathrm{av}(t_k)&=\mathrm{av}\Big(\int f\,d\sigma_q\Big)-\mathrm{av}\Big(\int\kappa\,d\beta_k\Big)\\
&\lesssim\mathrm{av}\Big(\frac A{8(1+\gamma)}\Big)+\frac S8-\frac12\Big[-w_{(1,0)}c_x+\sum_r(-1)^rw_rX_r\Big]-\frac{x_{c_z}}2(c_x+c_z)\\
&\quad-\frac12\sum_rv_rN_r-\frac12\sum_rx_{T_r}T_r-\frac m2\,\mathrm{av}(\eta_0)-\frac12\sum_ru_rU_r-\frac12\sum_rx_{R_r}R_r .
\end{aligned}
```

Multiply by 2. The averages over the finite dual lattice converge to the mean values over the zone; $`A/(1+\gamma)`$ is bounded and continuous except at $`Q`$. ∎

## 6. The inequality on the cluster

A *string* is a product of the real matrices $`X,J=iY,Z`$ (Pauli matrices) at different sites. Its norm is 1. By (S1)-(S5), $`\langle s\rangle=\pm\langle s'\rangle`$ for strings $`s,s'`$ which a symmetry maps to each other, and $`\langle s\rangle=0`$ if $`s`$ contains an odd number of $`X`$ or of $`J`$. So every local quantity is a linear combination, with rational coefficients, of the numbers $`\langle s\rangle`$, one for each class of strings.

Let $`K=\{0,1,2,3\}^2`$. Choose numbers $`\theta_s`$ for strings on $`K`$, a real antisymmetric operator $`A_0`$ and real operators $`V_1,V_2`$ on the plaquette $`\{1,2\}^2`$. All bonds that meet the plaquette are in $`K`$, so

```math
G=\sum_s\theta_ss+[H,A_0]-\sum_jV_j^T[H,V_j]
```

is an operator on $`(\mathbb C^2)^{\otimes16}`$. Hypothesis:

* **(H3)** $`\sum_ix_ic_i=\sum_s\theta_s\langle s\rangle`$ holds as an identity between classes, and $`\mathrm{tr}(\varrho G)\ge\lambda`$ for every density matrix $`\varrho`$ on $`K`$ which has the symmetries of the state: it is real, commutes with $`\sum_{x\in K}S^3_x`$, and is invariant under the 8 symmetries of the square $`K`$, where those that exchange the sublattices are combined with the spin rotation of (S2).

By (1.2), $`\langle[H,A_0]\rangle\simeq0`$ and $`\langle V_j^T[H,V_j]\rangle\gtrsim0`$ (the field changes the commutators by $`h`$ times a fixed operator). Hence (H3) implies

```math
\sum_ix_ic_i\ \gtrsim\ \langle G\rangle\ \ge\ \lambda .
```

## 7. Theorem

**If (H1), (H2), (H3) hold, then $`m_+\le C-\lambda`$ and $`\limsup_L\mu_L\le(C-\lambda)^2/3`$.** This follows from Proposition 4, section 6 and (2.1).

If the identities for the multipliers hold only up to errors $`\Delta x_i`$, and the identity of the classes up to errors $`\Delta_s`$, the bound for $`m_+`$ increases by at most $`\sum_i|\Delta x_i||c_i|+\sum_s|\Delta_s|`$.

## 8. What the program verifies

The data in `run.py` are decimal numbers, that is rational numbers. They were found by numerical optimisation, and the proof does not use anything about their origin.

**Local quantities** (`observables`; exact). The commutators are computed with rational coefficients. `canon` maps a string to the representative of its class. The program checks the sum rules used in (3.4), (3.6), (3.8).

**Cluster** (`cluster_part`, `blocks`, `prove_lower_bound`). $`\sum_i x_ic_i-\sum_s\theta_ss`$ is reduced to classes exactly; the sum of the absolute values of the remaining coefficients (7e-8, from the rounding of $`\theta`$) is added to the bound. $`G`$ is replaced by its symmetric part and averaged over the 8 symmetries of $`K`$, exactly. It is then enough to consider the matrix elements between states with the same number $`n`$ of down spins (conservation of $`\sum S^3_x`$), $`n\ge8`$ (the sectors $`n`$ and $`16-n`$ are exchanged by a symmetry), and the 4 characters of the group of the sublattice-preserving symmetries: 33 matrices, the largest one 3310 x 3310.

For each matrix $`M`$ a Cholesky factor $`\Gamma`$ of $`M-\lambda`$ is computed in double precision. For the exact product, $`\Gamma\Gamma^T\ge0`$, so $`M-\lambda\ge-\|M-\lambda-\Gamma\Gamma^T\|_F`$. This norm is computed (the method of Rump 2006), and the a priori bound $`2(d+4)\,\mathrm u\,(\|\Gamma\|_F^2+\|M-\lambda\|_F)`$ for the rounding errors of the residual is added ($`d`$ is the dimension of $`M`$, $`\mathrm u=2^{-53}`$). The rounding errors in the matrix elements are at most $`2(N_s+20)\,\mathrm u\sum|\mathrm{coefficients}|`$ in norm, where $`N_s`$ is the number of strings of the averaged operator (each string has norm 1; the factor 2 is for the normalisation factors of the symmetric basis). Result: $`G\ge\lambda-\varepsilon`$ with $`\lambda=-0.2723117`$ and $`\varepsilon=8\cdot10^{-10}`$.

**Momentum functions** (`Momentum`; exact). $`A,B,D,\eta_0,\eta_2`$ are given at the nodes of a grid $`(\arccos c_i,\arccos c_j)`$, $`1=c_0>\dots>c_N=-1`$, $`c_{N-i}=-c_i`$, $`N=80`$. In each cell they are bilinear in $`(\cos k_1,\cos k_2)`$. $`\eta_0,\eta_2`$ have the period $`Q`$, as $`\beta_k`$ and $`u`$ do, so $`P_{Q+k}`$ is $`P_k`$ with exchanged rows and columns. $`W,V,u`$ are polynomials in $`(\cos k_1,\cos k_2)`$. If $`F`$ is such a polynomial and $`F^I`$ its bilinear interpolation in the cell $`[c_{i+1},c_i]\times[c_{j+1},c_j]`$, then (interpolate first in one variable, then in the other one)

```math
F-F^I=-\frac{\theta_1}2\,\partial_1^2F(\xi)-\frac{\theta_2}2\,\partial_2^2F(\xi'),\qquad 0\le\theta_1\le\tfrac14(c_i-c_{i+1})^2,\quad 0\le\theta_2\le\tfrac14(c_j-c_{j+1})^2 .
```

$`\mathrm{har}_{(0,0)},\mathrm{har}_{(1,0)},\mathrm{har}_{(1,1)}`$ are bilinear, so $`V=V^I`$. For $`W`$ and $`u`$, `reserve` computes numbers $`e_W\ge\frac12(W-W^I)`$ and $`e_u\ge\frac12|u-u^I|`$ for each cell, and gives every node the maximum over the cells around it (at most 6.2e-4 and 5.6e-5).

*(H1) follows from the nodes.* Let $`P^\circ_k(\omega)`$ be the matrix $`P_k(\omega)`$ with $`e_W+e_u\omega`$ subtracted from both diagonal elements, with the numbers $`e_W,e_u`$ of the node $`Q+k`$ and of the node $`k`$ respectively. For $`k`$ in a cell, $`P_k(\omega)`$ is the convex combination of the four matrices $`P^\circ(\omega)`$ of the corners plus

```math
\begin{pmatrix}\bar e_W+\bar e_u\omega-\frac12(W-W^I)(Q+k)&-\frac12(u-u^I)(k)\,\omega\\-\frac12(u-u^I)(k)\,\omega&\bar e_W'+\bar e_u'\omega-\frac12(W-W^I)(k)\end{pmatrix}\succeq0 ,
```

where $`\bar e`$ are the interpolated reserves. So it is sufficient that $`P^\circ_k(\omega)`$ is positive for $`\omega>0`$ at all nodes. `check_nodes` proves that the two diagonal elements and the determinant, multiplied by $`\omega`$ and $`\omega^2`$, are positive for all $`\omega>0`$. These are polynomials of degree 4, 4 and 8 with rational coefficients; Sturm's theorem in integer arithmetic gives the number of zeros in $`(0,\infty)`$. By symmetry one node of each orbit is enough (1681 nodes).

(H2): $`A\ge0`$ at all nodes and $`A(Q)=0`$; bilinearity in the cosines gives $`A\le\mathrm{const}(1+\gamma)`$.

**Zone averages** (`averages`). $`\mathrm{av}(F\,\mathrm{har}_r)`$ for the interpolated functions is a finite sum of integrals of $`\cos(jt)`$, evaluated with 40 digits. The multipliers $`x_m,x_{c_z},x_{T_r},x_{R_r}`$ in the data are rounded values of these averages (the other multipliers define $`W,V,u`$); the differences, times bounds of the local quantities ($`|m|\le\frac12`$, $`|c_x+c_z|\le\frac12`$, sums of absolute coefficients for $`T_r,R_r`$), are added to the bound.

**The integral** $`J=\mathrm{av}(A/(4(1+\gamma)))`$ (`infrared`). With $`t_i=\pi-k_i`$ and $`v_i=1-\cos t_i`$ the integrand is $`F=A/(2D)`$, $`D=v_1+v_2`$. In the cell at $`Q`$, $`A=av_1+bv_2+dv_1v_2`$ with $`v_i\le\Delta`$, and $`F\le\frac12(\max(a,b)+\frac12\max(d,0)\Delta)`$. All other cells are divided into 16 x 16 parts with sides $`h_1,h_2`$. The midpoint rule has an error of at most $`\frac1{24}(h_1^2\max|\partial_1^2F|+h_2^2\max|\partial_2^2F|)`$ per unit area, and

```math
|\partial_i^2F|\le\frac52\left(\frac{g_i}D+\frac A{D^2}\right),\qquad g_i=\max|\partial A/\partial v_i| ,
```

because $`A`$ is linear in $`v_i`$, $`|\partial v_i/\partial t_i|^2=v_i(2-v_i)\le2D`$ and $`|\partial^2v_i/\partial t_i^2|\le1`$. The factor $`1+10^{-10}`$ covers the rounding errors of the sum of positive terms.

**Result.** $`C\le0.0805085`$, so $`m_+\le0.352821`$ and $`\limsup\mu_L\le0.041495`$.

## 9. Checks

These are tests of formulas and code, not parts of the proof.

* Exact ground states of the 4 x 4 torus with the fields $`h=0,\ 0.1,\ 0.5`$ (separate program; the inverse moments from linear systems, the others by applying $`H(h)-E`$). With the functions of the certificate, $`\mathrm{av}(t_k)`$ from the spectral side and from the local side of Proposition 4 (field terms included) agree to a relative accuracy of $`10^{-8}`$; all $`t_k`$ are positive; $`\beta_0=m/2`$; the largest ratio of $`\int\omega^{-1}d\sigma_q`$ to the bound of Proposition 3 is 0.49, 0.56, 0.66 for the three fields.
* The same states: $`\sum_ix_ic_i=\sum_s\theta_s\langle s\rangle`$ up to the rounding of $`\theta`$, $`\langle[H(h),A_0]\rangle=0`$ up to $`10^{-14}`$, $`\langle V_j^T[H(h),V_j]\rangle\ge0`$, $`\langle G\rangle\ge\lambda`$.
* The lowest eigenvalue of the averaged $`G`$, computed by Lanczos iterations in the full sectors $`n=7,\dots,16`$ without the spatial symmetries, is -0.27231153. It is just above the $`\lambda`$ of the certificate.
* $`P_k(\omega)`$ was positive at 384000 random points $`(k,\omega)`$ in all cells, and the reserves were sufficient there. Gauss-Legendre integration reproduces the closed forms of the zone averages to $`10^{-14}`$ and gives $`J=0.02019557`$ (proved bound: 0.02019711). The Sturm test gave the right answer for 3000 random polynomials with known roots.
* The local quantities and the matrix $`G`$ agree with an earlier independent implementation that was used in the optimisation.
* The program was run on an ARM Mac (Accelerate) and as an x86-64 program under Rosetta 2 (OpenBLAS), with the same result.

## 10. What was used

The certificate was found with a cutting-plane method for the cluster part and an interior-point method for the momentum part (own programs, not included). Program and text were written by an AI agent (Claude Code, claude-opus-5-6) for the author.

* F. J. Dyson, E. H. Lieb, B. Simon, J. Stat. Phys. 18, 335 (1978): reflection positivity, infrared bound.
* E. J. Neves, J. F. Perez, Phys. Lett. A 114, 331 (1986); T. Kennedy, E. H. Lieb, B. S. Shastry, J. Stat. Phys. 53, 1019 (1988): ground states.
* T. A. Kaplan, P. Horsch, W. von der Linden, J. Phys. Soc. Japan 58, 3894 (1989); T. Koma, H. Tasaki, Commun. Math. Phys. 158, 191 (1993): long-range order and spontaneous magnetization, the inequality of Proposition 1.
* O. Bratteli, D. W. Robinson, Operator Algebras and Quantum Statistical Mechanics 1, section 4.3: ergodic decomposition.
* S. M. Rump, BIT 46, 433 (2006): verification of positive definiteness with a floating-point Cholesky factorisation.
* P. W. Anderson, Phys. Rev. 83, 1260 (1951), and the recent literature on bootstrap bounds for ground states: lower bounds from clusters, conditions $`\langle[H,A]\rangle=0`$ and $`\langle A^*[H,A]\rangle\ge0`$.

**Node table storage.** The ASCII decimal rows in `NODES` are stored losslessly as XZ data in Base85. Decoding restores the original text before conversion to exact fractions. No coefficients have been rounded or removed.
