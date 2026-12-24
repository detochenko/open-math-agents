# Two-sided bound for the free energy of the uniform electron gas at r_s = 2 and T = T_F

**Claim.** The free energy per electron of the unpolarised uniform electron gas at $`r_s=2`$, $`k_BT=E_F`$ in the thermodynamic limit (Hartree units) satisfies

```math
-0.8223\;\le\;f\;\le\;-0.69257 .
```

The elementary enclosure is [-0.9807, -0.5306]. The new width is 0.1297, which is 19% of the upper end. This is not a solution of the problem, which asks for 1%.

Both ends are theorems (Theorem A in section 2, Theorem B in section 3) whose right-hand sides are integrals of explicit functions. `run.py` evaluates them with a-priori bounds for all discretisation and rounding errors (section 4). No simulation, no extrapolation in the number of particles and no other uncontrolled step is used. `run.py` needs NumPy, one core, less than 0.5 GB and 20-40 seconds.

* *Lower end.* The partition function is bounded by a path integral with two time slices. The long-range part of the repulsion becomes a Gaussian average over imaginary potentials. The modulus of the fermion determinant in such a potential is bounded by the distance of two projections (Lemma 1). What remains is a classical Gaussian field with a cosine interaction; it is bounded by a Hölder inequality for Gaussian vectors (Lemma 2), which is used on two scales.
* *Upper end.* A trial density matrix: the down electrons are in a quasi-free state, and the up electrons are in a quasi-free state that is thinned out near the down electrons.

## 1. Setting

We write $`k_B=1`$, $`n=3/(32\pi)`$, $`T=\frac12(3\pi^2n)^{2/3}=0.46040`$, $`\beta=1/T`$. $`\Lambda=(\mathbb R/L\mathbb Z)^3`$ is the torus of volume $`V=L^3`$, $`\Lambda^*=(2\pi/L)\mathbb Z^3`$, and

```math
\int_qF=\int_{\mathbb R^3}F(q)\,\frac{d^3q}{(2\pi)^3},\qquad \varphi(x)=\frac1V\sum_{q\in\Lambda^*,\,q\ne0}\frac{4\pi}{q^2}\,e^{iq\cdot x} .
```

$`\varphi`$ is the periodic Coulomb potential with mean value zero. The Hamiltonian with Ewald interactions is

```math
H_N=\mathcal T_N+U,\quad \mathcal T_N=-\tfrac12\sum_j\Delta_j,\quad U=\sum_{i\lt j}\varphi(x_i-x_j)+\tfrac12N\xi_L,\quad \xi_L=\lim_{x\to0}\Big(\varphi(x)-\frac1{|x|}\Big).\qquad(1.1)
```

By scaling $`\xi_L=\xi_1/L`$, and $`|\varphi(x)-1/|x||\le C_0/L`$ in the cube $`[-L/2,L/2]^3`$. $`C_0`$ always denotes a constant that does not depend on $`L`$; $`o(1)`$ tends to 0 for $`L\to\infty`$. $`F_N=-T\ln\mathrm{Tr}\,e^{-\beta H_N}`$ with $`N`$ even, $`N/2`$ electrons of each spin and $`V=N/n`$. The limit $`f=\lim F_N/N`$ exists by the statement of the problem. Sums $`V^{-1}\sum_{q\in\Lambda^*}`$ of piecewise continuous functions with an integrable majorant converge to $`\int_q`$. For radial functions we write $`F(q)`$ or $`F(|q|)`$. $`\mathbb E`$ is an expectation value, and $`\hat a(q)=\int a(z)\cos(q\cdot z)\,d^3z`$ for even functions $`a`$.

## 2. Lower bound

### 2.1 Statement

For a number $`\mu`$ let $`f_\mu(k)=1/(1+e^{\beta(k^2/2-\mu)})`$ and

```math
K(z)=\int_kf_\mu(k)\cos(k\cdot z),\qquad s(z)=\int_k\sqrt{f_\mu(1-f_\mu)}\,\cos(k\cdot z).
```

For $`R>0`$ let

```math
u_R(q)=\frac\beta2\,\frac{4\pi}{q^2}\Big(\frac{3(\sin x-x\cos x)}{x^3}\Big)^2,\qquad x=|q|R .
```

A *step function* is a nonnegative radial function on $`\mathbb R^3`$ with bounded support that is constant on finitely many spherical shells. The data of the theorem are numbers $`\mu`$, $`R,\gamma_s,\gamma_K>0`$, $`\delta_1,\delta_2\in(0,1)`$, step functions $`a_s\le s^2`$, $`a_K\le K^2`$ and $`b`$ of $`z`$, and step functions $`C_\pm`$, $`C'_\pm`$ of $`q`$. Put

```math
B_\pm(q)=2\gamma_s\big[\hat a_s(0)\pm\hat a_s(q)\big]+2\gamma_K\big[\hat a_K(0)-\hat a_K(q)\big],\qquad B'_\pm(q)=2\big[\hat b(0)\pm\hat b(q)\big].
```

We assume for all $`q\ne0`$ and both signs

```math
C_\pm B_\pm\le1-\delta_1,\qquad C'_\pm B'_\pm\le1-\delta_2,\qquad(2.1)
```

```math
\frac{C_\pm}{1-C_\pm B_\pm}+\frac{C'_\pm}{1-C'_\pm B'_\pm}\;\le\;u_R(q).\qquad(2.2)
```

With $`c_\pm(z)=\int_qC_\pm(q)\cos(q\cdot z)`$, and $`c'_\pm`$ defined in the same way by $`C'_\pm`$, let

```math
\sigma_s^2(z)=c_+(0)+c_-(0)+c_+(z)-c_-(z),\qquad \sigma_K^2(z)=c_+(0)+c_-(0)-c_+(z)-c_-(z),
```

```math
\sigma'^2(z)=c'_+(0)+c'_-(0)+c'_+(z)-c'_-(z),
```

```math
M(\sigma,\gamma,t)=\int_{-\infty}^\infty\exp\Big\{-\frac{\delta_1g^2}2-\frac{1-\delta_1}{\gamma\sigma^2}\big(1-\cos(t+\sigma g)\big)\Big\}\frac{dg}{\sqrt{2\pi}},\qquad(2.3)
```

```math
\Theta_s(z,t)=\frac{2\gamma_s}{1-\delta_1}\,a_s\sigma_s^2\,\ln M(\sigma_s,\gamma_s,t),\qquad \Theta_K(z)=\frac{2\gamma_K}{1-\delta_1}\,a_K\sigma_K^2\,\ln M(\sigma_K,\gamma_K,0),
```

```math
\Theta'(z)=\frac{2}{1-\delta_2}\,b\,\sigma'^2\,\ln\int_{-\infty}^\infty\exp\Big\{-\frac{\delta_2g^2}2+\frac{1-\delta_2}{2b\sigma'^2}\big[\Theta_s(z,\sigma'g)-\Theta_s(z,0)\big]\Big\}\frac{dg}{\sqrt{2\pi}} .
```

Here $`a_s,a_K,b`$ and all $`\sigma`$ are taken at $`z`$; terms with a factor $`a_s=0`$, $`a_K=0`$ or $`b=0`$ are zero.

**Theorem A.**

```math
f\;\ge\;-\frac3{5R}-\frac{2\pi}5nR^2+\mu-\frac{2T}n\int_k\ln\big(1+e^{-\beta(k^2/2-\mu)}\big)-\frac Tn\,w,
```

```math
w=\frac12\int_q\sum_\pm\ln\big[(1-C_\pm B_\pm)(1-C'_\pm B'_\pm)\big]+\int\big[\Theta_s(z,0)+\Theta_K(z)+\Theta'(z)\big]d^3z .\qquad(2.4)
```

### 2.2 Splitting of the potential

Let $`v_1(x)`$ be the interaction energy of two homogeneously charged balls of radius $`R`$ and charge 1 whose centres have the distance $`|x|`$, and $`v_2(x)=1/|x|-v_1(x)`$. Then $`\hat v_1=\frac2\beta u_R\ge0`$ and $`v_1(0)=6/(5R)`$. By Newton's theorem $`v_2\ge0`$, and $`v_2=0`$ for $`|x|\ge2R`$. Expanding $`\hat v_1`$ at $`q=0`$ gives $`\int v_2=4\pi R^2/5`$.

Let $`L\ge2R`$. By Poisson's formula $`\varphi=\varphi_1+\varphi_2`$, where $`\varphi_1=V^{-1}\sum_{q\ne0}\hat v_1(q)e^{iq\cdot x}`$ and $`\varphi_2(x)=\sum_{l\in\mathbb Z^3}v_2(x+Ll)-4\pi R^2/(5V)`$. So $`\varphi_2\ge-4\pi R^2/(5V)`$, and $`\varphi_1(0)=\lim_{x\to0}(\varphi-\varphi_2)=\xi_L+6/(5R)+4\pi R^2/(5V)`$. With $`\rho_q=\sum_je^{iq\cdot x_j}`$ we have $`\sum_{i\lt j}\varphi_1(x_i-x_j)=(2V)^{-1}\sum_{q\ne0}\hat v_1|\rho_q|^2-\frac12N\varphi_1(0)`$. The terms with $`\xi_L`$ cancel and

```math
U\;\ge\;\frac1{2V}\sum_{q\ne0}\hat v_1(q)|\rho_q|^2-\frac{3N}{5R}-\frac{2\pi}5R^2\frac{N^2}V .\qquad(2.5)
```

For later use we note a consequence for arbitrary $`N\ge1`$ and $`V`$: with $`R=\frac12(V/N)^{1/3}\le L/2`$

```math
U\ge-1.6\,N^{4/3}V^{-1/3}.\qquad(2.6)
```

Let all step functions $`C_\pm,C'_\pm`$ vanish for $`|q|>Q`$. We drop the terms with $`|q|>Q`$ in (2.5) and denote the remaining sum, a bounded function of the positions, by $`V_1`$. It remains to bound $`Z_N=\mathrm{Tr}\,e^{-\beta(\mathcal T_N+V_1)}`$ from above.

### 2.3 Two time slices

For positive operators $`X,Y`$ and $`m=1,2,\dots`$ we have $`\mathrm{Tr}(XY)^{2m}\le\mathrm{Tr}(X^2Y^2)^m`$ (Lieb and Thirring). Hence $`\mathrm{Tr}\big(e^{-2^{-j}\beta\mathcal T_N}e^{-2^{-j}\beta V_1}\big)^{2^j}`$ is a nonincreasing function of $`j=1,2,\dots`$, and by Trotter's formula it converges to $`Z_N`$. So

```math
Z_N\le\mathrm{Tr}\big(e^{-\beta\mathcal T_N/2}e^{-\beta V_1/2}\big)^2=\iint|\mathcal E(\mathbf x,\mathbf x')|^2\,e^{-\frac\beta2(V_1(\mathbf x)+V_1(\mathbf x'))}d\mathbf x\,d\mathbf x' ,\qquad(2.7)
```

where $`\mathcal E`$ is the real kernel of $`e^{-\beta\mathcal T_N/2}`$ on the antisymmetric functions with $`N/2`$ electrons of each spin. Let $`Z(M_1,M_2)\ge0`$ be the right-hand side of (2.7) for $`M_1`$ up electrons and $`M_2`$ down electrons in the same box. With $`\mathfrak z=e^{\beta\mu}`$

```math
Z_N\le\mathfrak z^{-N}\sum_{M_1,M_2\ge0}\mathfrak z^{M_1+M_2}Z(M_1,M_2) .\qquad(2.8)
```

Let $`u_\pm`$ be radial functions with $`0\le u_\pm\le u_R`$ that vanish for $`|q|>Q`$, and $`\rho_q^\pm=(\rho_q(\mathbf x)\pm\rho_q(\mathbf x'))/\sqrt2`$. Since $`|\rho_q(\mathbf x)|^2+|\rho_q(\mathbf x')|^2=|\rho_q^+|^2+|\rho_q^-|^2`$,

```math
\frac\beta2\big(V_1(\mathbf x)+V_1(\mathbf x')\big)\ge\frac1{2V}\sum_{q\ne0}\big(u_+|\rho_q^+|^2+u_-|\rho_q^-|^2\big).
```

Let $`\phi_+`$ and $`\phi_-`$ be independent centred Gaussian fields on $`\Lambda`$ with $`\mathbb E\,\phi_\pm(x)\phi_\pm(y)=V^{-1}\sum_{q\ne0}u_\pm(q)\cos q\cdot(x-y)`$. They are real trigonometric polynomials with random coefficients. Put $`\phi_1=(\phi_++\phi_-)/\sqrt2`$ and $`\phi_2=(\phi_+-\phi_-)/\sqrt2`$. Then the exponential of minus the right-hand side is $`\mathbb E\exp\{i\sum_j\phi_1(x_j)+i\sum_j\phi_2(x'_j)\}`$. We insert this in (2.8). Let $`E=e^{\beta\Delta/4}`$ on $`L^2(\Lambda)`$. For one spin and $`M`$ electrons the integral over $`\mathbf x,\mathbf x'`$ is the trace of the $`M`$-th exterior power of $`e^{i\phi_1}Ee^{i\phi_2}E`$ (Cauchy-Binet formula). The sum over $`M`$ with the weight $`\mathfrak z^M`$ converges absolutely because $`E`$ is a Hilbert-Schmidt operator, and it is a Fredholm determinant. The two spins give the same factor. So

```math
Z_N\le\mathfrak z^{-N}\,\mathbb E\,|\mathcal D(\phi_1,\phi_2)|^2,\qquad \mathcal D(\phi_1,\phi_2)=\det\big(1+\mathfrak z\,e^{i\phi_1}Ee^{i\phi_2}E\big).\qquad(2.9)
```

### 2.4 The determinant

The operators $`\mathfrak z E^2(1+\mathfrak z E^2)^{-1}`$ and $`\sqrt{\mathfrak z} E(1+\mathfrak z E^2)^{-1}`$ are multiplication by $`f_\mu`$ and $`\sqrt{f_\mu(1-f_\mu)}`$ in momentum space. Their kernels are $`K_L(x-y)`$ and $`s_L(x-y)`$, where $`K_L,s_L`$ are the functions $`K,s`$ with $`V^{-1}\sum_{k\in\Lambda^*}`$ in place of $`\int_k`$.

**Lemma 1.** For real functions $`\phi_1,\phi_2`$ on $`\Lambda`$ we have $`|\mathcal D(\phi_1,\phi_2)|^2\le\det(1+\mathfrak z E^2)^2\,e^{-W}`$ with

```math
W=\iint\Big\{2s_L(x-y)^2\big[1-\cos(\phi_1(x)+\phi_2(y))\big]+K_L(x-y)^2\sum_{i=1,2}\big[1-\cos(\phi_i(x)-\phi_i(y))\big]\Big\}dx\,dy .
```

*Proof.* Let $`A=\sqrt{\mathfrak z}\,e^{i\phi_2/2}Ee^{i\phi_1/2}`$. $`E`$ has a real symmetric kernel, so the transposed operator is $`A^{\mathsf T}=\sqrt{\mathfrak z}\,e^{i\phi_1/2}Ee^{i\phi_2/2}`$ and $`\mathcal D=\det(1+AA^{\mathsf T})`$. Let $`J_A\psi=(\psi,A^*\psi)`$, an operator from $`L^2`$ to $`L^2\oplus L^2`$. Then $`J_A^*J_A=1+AA^*`$ and, since $`\bar A^*=A^{\mathsf T}`$ for the complex conjugate operator $`\bar A`$, $`J_A^*J_{\bar A}=1+AA^{\mathsf T}`$. Moreover $`AA^*=\mathfrak z e^{i\phi_2/2}E^2e^{-i\phi_2/2}`$, so $`\det(1+AA^*)=\det(1+\bar A\bar A^*)=\det(1+\mathfrak z E^2)`$. With the isometries $`V_A=J_A(1+AA^*)^{-1/2}`$ and the projections $`P_A=V_AV_A^*`$ we get

```math
\frac{\mathcal D}{\det(1+\mathfrak z E^2)}=\det(V_A^*V_{\bar A}),\qquad \frac{|\mathcal D|^2}{\det(1+\mathfrak z E^2)^2}=\det\big(V_A^*P_{\bar A}V_A\big)=\det\big(1-V_A^*(1-P_{\bar A})V_A\big)\le e^{-\mathrm{Tr}\,P_A(1-P_{\bar A})} .
```

$`P_{\bar A}`$ is the complex conjugate of $`P_A`$, so $`\mathrm{Tr}\,P_A(1-P_{\bar A})=\mathrm{Tr}\,P_{\bar A}(1-P_A)=\frac12\|P_A-P_{\bar A}\|_{HS}^2`$. The blocks of $`P_A`$ are $`(1+AA^*)^{-1}=e^{i\phi_2/2}(1-K_L)e^{-i\phi_2/2}`$, $`(1+AA^*)^{-1}A=e^{i\phi_2/2}s_L\,e^{i\phi_1/2}`$, its adjoint, and $`A^*(1+AA^*)^{-1}A=e^{-i\phi_1/2}K_L\,e^{i\phi_1/2}`$. For real $`\alpha`$ we have $`|e^{i\alpha/2}-e^{-i\alpha/2}|^2=2(1-\cos\alpha)`$. So the four blocks contribute $`\iint2K_L^2[1-\cos(\phi_2(x)-\phi_2(y))]`$, twice $`\iint2s_L^2[1-\cos(\phi_2(x)+\phi_1(y))]`$, and $`\iint2K_L^2[1-\cos(\phi_1(x)-\phi_1(y))]`$ to $`\|P_A-P_{\bar A}\|_{HS}^2`$, which is $`2W`$ in total. ∎

### 2.5 A Hölder inequality for Gaussian vectors

**Lemma 2.** Let $`\phi`$ be a centred Gaussian vector in $`\mathbb R^d`$ with an invertible covariance matrix $`C`$. Let $`(I,\nu)`$ be a finite measure space and, for $`i\in I`$, $`X_i=\ell_i\cdot\phi`$ a linear form with variance $`\sigma_i^2>0`$, $`c_i\ge0`$ a number and $`g_i`$ a continuous real function that is bounded from below. All this depends measurably on $`i`$, and $`\sigma_i,1/\sigma_i,c_i`$ and the lower bounds of $`g_i`$ are bounded. If

```math
\int_Ic_i\,\frac{(\ell_i\cdot\phi)^2}{\sigma_i^2}\,d\nu(i)\le\phi\cdot C^{-1}\phi\quad\text{for all }\phi\in\mathbb R^d,\qquad(2.10)
```

then

```math
\mathbb E\exp\int_Ic_ig_i(X_i)\,d\nu(i)\;\le\;\exp\int_Ic_i\ln\mathbb E\,e^{g_i(X_i)}\,d\nu(i) .
```

*Proof.* By monotone convergence we may replace $`g_i`$ by $`\min(g_i,m)`$, so let the $`g_i`$ be bounded. Let $`B_t`$ be a Brownian motion in $`\mathbb R^d`$, $`\phi_t=C^{1/2}B_t`$, $`X_i(t)=\ell_i\cdot\phi_t`$, and $`U_i(t,x)=\mathbb E\exp g_i(x+\sigma_i\sqrt{1-t}\,g)`$ with a standard normal $`g`$. Then $`\partial_tU_i=-\frac12\sigma_i^2\partial_x^2U_i`$. With $`\alpha_i=\partial_x\ln U_i(t,X_i(t))`$ Itô's formula gives $`d\ln U_i(t,X_i(t))=\alpha_idX_i-\frac12\sigma_i^2\alpha_i^2dt`$ for $`t\lt1`$. Hence $`\mathcal M_t=\exp\int c_i\ln U_i(t,X_i(t))\,d\nu(i)`$ satisfies

```math
\frac{d\mathcal M_t}{\mathcal M_t}=\int c_i\alpha_i\,dX_i\,d\nu(i)+\frac12\Big(\ell\cdot C\ell-\int c_i\sigma_i^2\alpha_i^2\,d\nu(i)\Big)dt,\qquad \ell=\int c_i\alpha_i\ell_i\,d\nu(i) .
```

By the Cauchy-Schwarz inequality and (2.10) with $`\phi=C\ell`$,

```math
\ell\cdot C\ell=\int c_i\alpha_i\,(\ell_i\cdot C\ell)\,d\nu\le\Big(\int c_i\sigma_i^2\alpha_i^2\,d\nu\Big)^{1/2}\Big(\int c_i\frac{(\ell_i\cdot C\ell)^2}{\sigma_i^2}\,d\nu\Big)^{1/2}\le\Big(\int c_i\sigma_i^2\alpha_i^2\,d\nu\Big)^{1/2}(\ell\cdot C\ell)^{1/2} .
```

So the bracket is not positive, $`\mathcal M_t`$ is a bounded supermartingale, and $`\mathbb E\mathcal M_t\le\mathcal M_0`$. For $`t\to1`$ this is the claim. ∎

### 2.6 The first scale

Let $`u^{(1)}_\pm=C_\pm/(1-C_\pm B_\pm)`$ and $`u^{(2)}_\pm=C'_\pm/(1-C'_\pm B'_\pm)`$. By (2.2) we can use $`u_\pm=u^{(1)}_\pm+u^{(2)}_\pm`$ in (2.9). This means $`\phi_i=\zeta_i+\eta_i`$ with independent fields $`\zeta_\pm`$, $`\eta_\pm`$ that belong to $`u^{(1)}_\pm`$ and $`u^{(2)}_\pm`$. (Modes with variance 0 are absent.)

We assume first that $`a_s\le s_L^2`$ and $`a_K\le K_L^2`$ on the supports of $`a_s,a_K`$ and that $`a_K`$ vanishes near $`z=0`$ (where $`\sigma_K`$ is small); see 2.8. Then $`W`$ in Lemma 1 is at least

```math
W_a(\phi)=\iint\Big\{2a_s(z)\big[1-\cos(\phi_1(y)+\phi_2(y+z))\big]+a_K(z)\sum_i\big[1-\cos(\phi_i(y)-\phi_i(y+z))\big]\Big\}dy\,dz .
```

Fix $`\eta`$ and average over $`\zeta`$. Let $`\zeta_\pm(y)=V^{-1/2}\sum_q\hat\zeta_\pm(q)e^{iq\cdot y}`$, so $`\mathbb E|\hat\zeta_\pm(q)|^2=u_\pm^{(1)}(q)`$. Since $`a_s,a_K`$ are even,

```math
\mathcal Q(\zeta)=\iint\Big\{\gamma_sa_s(z)\big(\zeta_1(y)+\zeta_2(y+z)\big)^2+\tfrac12\gamma_Ka_K(z)\sum_i\big(\zeta_i(y)-\zeta_i(y+z)\big)^2\Big\}dy\,dz=\frac12\sum_{q\ne0}\sum_\pm B_\pm(q)\,|\hat\zeta_\pm(q)|^2 .
```

The Gaussian weight of $`\zeta`$ multiplied by $`e^{-\mathcal Q(\zeta)}`$ is again Gaussian; the variances of the modes become $`(1/u^{(1)}_\pm+B_\pm)^{-1}=C_\pm`$. With $`1+u^{(1)}_\pm B_\pm=(1-C_\pm B_\pm)^{-1}`$ we get for every function $`G\ge0`$

```math
\mathbb E\big[e^{-\mathcal Q(\zeta)}G(\zeta)\big]=\exp\Big\{\frac12\sum_{q\ne0}\sum_\pm\ln(1-C_\pm B_\pm)\Big\}\;\mathbb E_CG(\zeta),\qquad(2.11)
```

where $`\mathbb E_C`$ is the average with the new variances. We take $`G=e^{\mathcal Q(\zeta)-W_a(\zeta+\eta)}`$ and apply Lemma 2 to $`\mathbb E_CG`$. The linear forms are $`X_s=\zeta_1(y)+\zeta_2(y+z)`$ and $`X_{K,i}=\zeta_i(y)-\zeta_i(y+z)`$, $`i=1,2`$, and $`d\nu=dy\,dz`$. Their variances under $`\mathbb E_C`$ are $`\sigma_s^2(z)`$ and $`\sigma_K^2(z)`$, with $`V^{-1}\sum_{q\ne0}`$ in place of $`\int_q`$. We choose the weights

```math
c_s=\frac{2\gamma_s}{1-\delta_1}a_s(z)\sigma_s^2(z),\qquad c_K=\frac{\gamma_K}{1-\delta_1}a_K(z)\sigma_K^2(z).
```

Then the left-hand side of (2.10) is $`\frac2{1-\delta_1}\mathcal Q(\zeta)=\sum_{q,\pm}\frac{B_\pm}{1-\delta_1}|\hat\zeta_\pm|^2`$, the right-hand side is $`\sum_{q,\pm}|\hat\zeta_\pm|^2/C_\pm`$, and (2.10) is (2.1). The function that belongs to $`X_s`$ is, with $`t=\eta_1(y)+\eta_2(y+z)`$,

```math
g_s(X)=(1-\delta_1)\Big[\frac{X^2}{2\sigma_s^2}-\frac{1-\cos(X+t)}{\gamma_s\sigma_s^2}\Big],\qquad \mathbb E_C\,e^{g_s(X_s)}=M(\sigma_s,\gamma_s,t),
```

because $`c_sg_s=\gamma_sa_sX^2-2a_s[1-\cos(X+t)]`$. The forms $`X_{K,i}`$ are treated in the same way with $`t=\eta_i(y)-\eta_i(y+z)`$ and give $`M(\sigma_K,\gamma_K,t)`$. From $`e^{\kappa\cos\theta}=I_0(\kappa)+2\sum_{m\ge1}I_m(\kappa)\cos m\theta`$ we get

```math
M(\sigma,\gamma,t)=\frac{e^{-\kappa}}{\sqrt{\delta_1}}\Big[I_0(\kappa)+2\sum_{m\ge1}I_m(\kappa)\,e^{-m^2\sigma^2/(2\delta_1)}\cos mt\Big],\qquad \kappa=\frac{1-\delta_1}{\gamma\sigma^2} .\qquad(2.12)
```

All coefficients are positive, so $`M`$ is largest at $`t=0`$. We use this for the forms $`X_{K,i}`$ and obtain

```math
\mathbb E_\zeta\,e^{-W_a(\zeta+\eta)}\le\exp\Big\{\frac12\sum_{q\ne0}\sum_\pm\ln(1-C_\pm B_\pm)+V\!\int\Theta_K(z)\,dz+\iint\Theta_s\big(z,\eta_1(y)+\eta_2(y+z)\big)\,dy\,dz\Big\}.\qquad(2.13)
```

### 2.7 The second scale

It remains to average the last factor of (2.13) over $`\eta`$. Now $`\Theta_s(z,t)\le\Theta_s(z,0)`$ plays the role of the cosine. Let

```math
\mathcal Q'(\eta)=\iint b(z)\big(\eta_1(y)+\eta_2(y+z)\big)^2dy\,dz=\frac12\sum_{q\ne0}\sum_\pm B'_\pm(q)\,|\hat\eta_\pm(q)|^2 .
```

As in (2.11) the factor $`e^{-\mathcal Q'}`$ changes the variances from $`u^{(2)}_\pm`$ to $`C'_\pm`$ and gives $`\exp\{\frac12\sum\ln(1-C'_\pm B'_\pm)\}`$. Lemma 2 is applied to $`e^{\mathcal Q'(\eta)+\iint[\Theta_s(z,\eta_1(y)+\eta_2(y+z))-\Theta_s(z,0)]}`$ with the forms $`X=\eta_1(y)+\eta_2(y+z)`$ of variance $`\sigma'^2(z)`$ and the weight $`c=\frac2{1-\delta_2}b\sigma'^2`$. Condition (2.10) is again (2.1), and

```math
g(X)=(1-\delta_2)\frac{X^2}{2\sigma'^2}+\frac{1-\delta_2}{2b\sigma'^2}\big[\Theta_s(z,X)-\Theta_s(z,0)\big] .
```

Where $`b(z)=0`$ we use $`\Theta_s(z,X)-\Theta_s(z,0)\le0`$. So $`\mathbb E\,e^{-W_a}\le e^{Vw_L}`$, where $`w_L`$ is the right-hand side of (2.4) with $`V^{-1}\sum_{q\ne0}`$ in place of $`\int_q`$.

### 2.8 End of the proof

(2.5), (2.9) and Lemma 1 give

```math
\frac{F_N}N\ge-\frac3{5R}-\frac{2\pi}5nR^2+\mu-\frac{2T}{nV}\sum_{k\in\Lambda^*}\ln\big(1+e^{-\beta(k^2/2-\mu)}\big)-\frac Tn\,w_L .
```

$`B_\pm`$ and $`B'_\pm`$ do not depend on $`L`$, and $`C_\pm,C'_\pm`$ are step functions, so $`w_L\to w`$. In 2.6 we have assumed $`a_s\le s_L^2`$, $`a_K\le K_L^2`$ and $`a_K=0`$ near $`z=0`$. In general $`s_L\to s`$ and $`K_L\to K`$ uniformly on bounded sets, so there are $`\epsilon_L\to0`$ such that $`(a_s-\epsilon_L)_+\le s_L^2`$ and $`(a_K-\epsilon_L)_+\le K_L^2`$ on the supports. We use these smaller step functions, and set the second one to 0 for $`|z|\lt\epsilon_L`$. $`B_\pm`$ increases with $`a_s`$ and $`a_K`$, so (2.1) and (2.2) remain true. In the limit $`\epsilon_L\to0`$ the value of $`w`$ is the one for $`a_s`$ and $`a_K`$, because $`\sigma^2\ln M(\sigma,\gamma,t)`$ is bounded for bounded $`\sigma`$ and all terms are continuous in $`a_s,a_K`$. This proves Theorem A. ∎

## 3. Upper bound

### 3.1 Trial states with a fluctuating number of electrons

Let $`H=\bigoplus_NH_N`$ act on the Fock space of electrons with spin on $`\Lambda`$, with (1.1) for every $`N`$ at fixed $`L`$, and let $`\mathcal N`$ be the number operator.

**Lemma 3.** For a sequence $`L\to\infty`$ let $`\Gamma_L`$ be density matrices on Fock space with finite kinetic energy that commute with $`\mathcal N`$. If $`\langle\mathcal N\rangle/V\to n`$ and $`\mathrm{Var}\,\mathcal N=o(V^2)`$, then

```math
n f\;\le\;\liminf_{L\to\infty}\frac1V\Big(\mathrm{Tr}\,\Gamma_LH+T\,\mathrm{Tr}\,\Gamma_L\ln\Gamma_L\Big).
```

*Proof.* Let $`F(N,L)=-T\ln\mathrm{Tr}\,e^{-\beta H_N}`$ with the trace over all antisymmetric functions of $`N`$ electrons with spin, and $`p_N`$ the distribution of $`\mathcal N`$ in $`\Gamma_L`$. Gibbs' variational principle in every sector gives $`\mathrm{Tr}\,\Gamma_LH+T\,\mathrm{Tr}\,\Gamma_L\ln\Gamma_L\ge\sum_Np_NF(N,L)+T\sum_Np_N\ln p_N`$. The last sum is at least $`-\frac12\ln\big(2\pi e(\mathrm{Var}\,\mathcal N+\frac1{12})\big)=o(V)`$. We show $`\sum p_NF(N,L)\ge nfV-o(V)`$.

(a) $`N`$ even, $`L=L_N=(N/n)^{1/3}`$. $`H_N`$ does not act on the spin, and every multiplet of total spin $`S`$ contributes equally to all $`|S_z|\le S`$. So the partition function for fixed $`S_z`$ is largest for $`S_z=0`$, and $`F(N,L_N)\ge F_N-T\ln(N+1)=Nf-o(N)`$.

(b) $`N`$ even, $`|N-nV|\le\epsilon V`$. Let $`\alpha=L/L_N`$. By scaling, $`F(N,L)=\Phi_N(\alpha^{-2},\alpha^{-1})`$ with $`\Phi_N(t,v)=-T\ln\mathrm{Tr}\,e^{-\beta(t\mathcal T_N+vU)}`$ in the box of side $`L_N`$. $`\Phi_N`$ is concave. For $`t,v\in[\frac14,4]`$ we have $`|\Phi_N|\le C_0N`$, from below by (2.6) and from above by the Gibbs-Bogoliubov inequality with the ideal gas. So $`\Phi_N`$ has a Lipschitz constant $`C_0N`$ on $`[\frac12,2]^2`$, and $`F(N,L)\ge F(N,L_N)-C_0N|\alpha-1|\ge nfV-C_0\epsilon V-o(V)`$.

(c) $`N`$ odd, $`|N-nV|\le\epsilon V`$. Let $`\Gamma`$ be the Gibbs state, $`\Gamma'`$ its partial trace over one electron and $`\gamma`$ its one-electron density matrix with trace 1. The kinetic energy of $`\Gamma'`$ is $`1-\frac1N`$ times that of $`\Gamma`$, the pair energy is $`1-\frac2N`$ times that of $`\Gamma`$, and the entropies satisfy $`S(\Gamma)\le S(\Gamma')+S(\gamma)`$. With (2.6) this gives $`F(N-1,L)\le F(N,L)-\mathrm{Tr}\,\gamma\mathcal T_1+TS(\gamma)+C_0\le F(N,L)+T\ln\mathrm{Tr}\,e^{-\beta\mathcal T_1}+C_0=F(N,L)+O(\ln V)`$, so (b) holds for odd $`N`$ as well.

(d) For all $`N`$ we have $`F(N,L)\ge-C_0(V+N^{4/3}V^{-1/3})\ge-C_0V(1+(N/V)^2)`$ by (2.6) and $`\mathrm{Tr}\,e^{-\beta\mathcal T_N}\le\prod_k(1+e^{-\beta k^2/2})^2`$. Since $`\mathrm{Var}(\mathcal N/V)\to0`$, the sum of $`p_NV(1+(N/V)^2)`$ over $`|N-nV|>\epsilon V`$ is $`o(V)`$.

Now let $`L\to\infty`$ and then $`\epsilon\to0`$. ∎

### 3.2 The trial state

The data are positive functions $`f_Y(k)`$, $`f_X(k)`$, $`h(r)`$ that are finite sums of Gaussians (coefficients of both signs are allowed for $`f_Y`$ and $`f_X`$), with $`f_Y\lt1`$ and $`h(r)\le h(0)\lt1`$. Let $`\chi=-\ln(1-h)`$.

Let $`y_1,y_2,\dots`$ be the determinantal point process on $`\mathbb R^3`$ with the kernel $`K_Y(x-y)`$, $`K_Y(r)=\int_kf_Y(k)\cos(k\cdot r)`$. Its density is $`\nu_Y=K_Y(0)`$; these are the positions of the down electrons. Put

```math
P(x)=\prod_j\big(1-h(x-y_j)\big),\quad p=\mathbb E\,P,\quad\rho=P/p,\quad\hat f=f_X/p,\quad K_X(r)=\int_kf_X\cos(k\cdot r),\quad\nu_X=K_X(0).
```

$`\nu_X`$ will be the density of the up electrons. We require $`\nu_X+\nu_Y=n`$ and $`\sup\hat f\lt1`$. Let $`g(r)=\mathbb E\,\rho(0)\rho(r)`$, and define $`g_{XY}`$ by $`\mathbb E\,\rho(0)\sum_j\psi(y_j)=\nu_Y\int g_{XY}\psi`$ for test functions $`\psi`$. Finally let

```math
\kappa=\frac14\int_k\frac{\hat f^2}{1-\hat f},\qquad A_Y=\int_k\Big[\frac{k^2}2f_Y+T\big(f_Y\ln f_Y+(1-f_Y)\ln(1-f_Y)\big)\Big]-\frac12\int\frac{K_Y(r)^2}r,
```

```math
A_X=\int_k\Big[\frac{k^2}2f_X+T f_X\ln f_X\Big]-T\nu_X-\frac12\int\frac{K_X(r)^2}r .
```

**Theorem B.**

```math
nf\;\le\;A_Y+A_X+T\nu_X\mathbb E[\rho\ln\rho]+T\sum_{m\ge3}\frac{\mathbb E[P^m]}{m(m-1)}\int_k\hat f^m+\frac T2\int K_X^2\,g+G
```

```math
\qquad\qquad+\;\frac12\int\frac{\nu_X^2-K_X(r)^2}r\,\big(g(r)-1\big)+\nu_X\nu_Y\int\frac{g_{XY}(r)-1}r ,\qquad(3.1)
```

```math
G=\frac{\nu_X}8\,\mathbb E\Big[\rho\,\Big|\sum_j\nabla\chi(y_j)\Big|^2+\rho\sum_j|\nabla\chi(y_j)|^2\Big]+\frac\kappa2\,\mathbb E\Big[P^2\sum_j|\nabla\chi(y_j)|^2\Big],
```

*where $`P,\rho`$ in $`G`$ are taken at $`x=0`$, and where $`1/p`$ (in $`\hat f=f_X/p`$) and every average over the down electrons are replaced by their upper bounds from 3.6 and 3.7.*

(The inequality is also true with the averages themselves, but this is not needed.)

*Definition of the state.* On the torus the momenta are restricted to $`\Lambda^*`$, $`h`$ is replaced by $`\sum_lh(x+Ll)`$, and $`\hat f`$ is set to 0 for $`|k|>L`$. All quantities below change by amounts that tend to 0 faster than any power of $`L`$, and we do not change the notation. Let $`\mathcal F_\downarrow`$ and $`\mathcal F_\uparrow`$ be the Fock spaces over $`L^2(\Lambda)`$ for the two spins, and $`\mathfrak h`$ the finite-dimensional space spanned by $`e^{ik\cdot x}`$, $`|k|\le L`$. $`\hat f`$ also denotes the operator that multiplies by $`\hat f(k)`$ in momentum space. For a configuration $`Y`$ of down electrons let

```math
\tau_Y=\hat f^{1/2}P\hat f^{1/2},\qquad 0\le\tau_Y\le\hat f\lt1,\qquad v_Y:\mathfrak h\to L^2(\Lambda)\oplus\mathfrak h,\quad v_Ye=\big(P^{1/2}\hat f^{1/2}e,\;(1-\tau_Y)^{1/2}e\big).
```

$`v_Y^*v_Y=1`$. Let $`(e_a)`$ be an orthonormal basis of $`\mathfrak h`$ that consists of real functions, and let $`\Omega_Y\in\mathcal F_\uparrow\otimes\mathcal F(\mathfrak h)`$ be the Slater determinant of the orthonormal vectors $`v_Ye_a`$. It is normalised, real, and symmetric in $`y_1,y_2,\dots`$. Let $`\Gamma^Y`$ be the quasi-free density matrix on $`\mathcal F_\downarrow`$ with the momentum distribution $`f_Y`$. The map $`(\mathcal U\Psi)(Y)=\Psi(Y)\Omega_Y`$ is an isometry from $`\mathcal F_\downarrow`$ to $`\mathcal F_\downarrow\otimes\mathcal F_\uparrow\otimes\mathcal F(\mathfrak h)`$. The trial state is

```math
\Gamma=\mathrm{Tr}_{\mathcal F(\mathfrak h)}\hat\Gamma,\qquad\hat\Gamma=\mathcal U\,\Gamma^Y\,\mathcal U^* .
```

$`\Omega_Y`$ has the fixed total particle number $`\dim\mathfrak h`$, so $`\Gamma`$ commutes with the numbers of up and down electrons. In $`\Gamma`$ the positions of the down electrons are distributed like the determinantal process. Given $`Y`$, the up electrons are in the state $`\Gamma_Y=\mathrm{Tr}_{\mathcal F(\mathfrak h)}|\Omega_Y\rangle\langle\Omega_Y|`$. This is the quasi-free state with the one-particle density matrix $`\gamma_Y=P^{1/2}\hat fP^{1/2}`$. Its density is $`\frac{\nu_X}pP(x)=\nu_X\rho(x)`$.

*Lemma 3 applies.* $`\langle\mathcal N\rangle/V\to\nu_X+\nu_Y=n`$. The variance of the number of down electrons is $`\sum f_Y(1-f_Y)=O(V)`$. The variance of the number of up electrons is at most its mean value plus $`\nu_X^2\iint(g(x-x')-1)`$. This is $`o(V^2)`$ because $`g`$ is bounded and $`g(r)\to1`$ for $`|r|\to\infty`$ uniformly in $`L`$: up to a small error in the mean, $`P(0)`$ and $`P(r)`$ depend only on the points in two fixed balls around $`0`$ and $`r`$, and for a determinantal process with a decaying kernel the correlation between two such regions tends to 0 with the distance.

### 3.3 Entropy

$`\hat\Gamma`$ has the same nonzero eigenvalues as $`\Gamma^Y`$. Hence, with the relative entropy $`D(\rho_1\|\rho_2)=\mathrm{Tr}\,\rho_1(\ln\rho_1-\ln\rho_2)`$ and the identity on the finite-dimensional space $`\mathcal F(\mathfrak h)`$, $`S(\Gamma)-S(\Gamma^Y)=D(\hat\Gamma\,\|\,\Gamma\otimes1)`$. The relative entropy does not increase under restriction to the subalgebra of operators that are diagonal in $`Y`$ (Lindblad, Uhlmann). There the two states have the densities $`\varrho(Y)|\Omega_Y\rangle\langle\Omega_Y|`$ and $`\varrho(Y)\Gamma_Y\otimes1`$ with $`\varrho(Y)=\Gamma^Y(Y,Y)`$. The first one is pure for every $`Y`$, so its relative entropy is $`-\mathbb E\langle\Omega_Y,(\ln\Gamma_Y\otimes1)\Omega_Y\rangle=\mathbb E\,S(\Gamma_Y)`$, and

```math
S(\Gamma)\;\ge\;S(\Gamma^Y)+\mathbb E\,S(\Gamma_Y).\qquad(3.2)
```

$`-S(\Gamma^Y)/V`$ gives the entropy term of $`A_Y`$. For the quasi-free state $`\Gamma_Y`$ we have $`-S(\Gamma_Y)=\mathrm{Tr}[\gamma_Y\ln\gamma_Y+(1-\gamma_Y)\ln(1-\gamma_Y)]`$ and $`(1-x)\ln(1-x)=-x+\sum_{m\ge2}x^m/(m(m-1))`$. The Araki-Lieb-Thirring inequality $`\mathrm{Tr}(P^{1/2}\hat fP^{1/2})^m\le\mathrm{Tr}\,P^m\hat f^m`$, $`m\ge1`$, is an equality for $`m=1`$. So it can be differentiated there:

```math
\mathrm{Tr}\,\gamma_Y\ln\gamma_Y\le\mathrm{Tr}\,P\,\hat f\ln\hat f+\mathrm{Tr}\,\hat f\,P\ln P .
```

For $`m=2`$ we keep $`\mathrm{Tr}\,\gamma_Y^2=\iint P(x)P(x')\hat f(x-x')^2`$ with the kernel $`\hat f(x-x')=K_X(x-x')/p`$, and for $`m\ge3`$ we use the inequality. After division by $`V`$ and with $`f_X=p\hat f`$, $`P=p\rho`$,

```math
-\frac1V\mathbb E\,S(\Gamma_Y)\le\int_kf_X\ln f_X+\nu_X\mathbb E[\rho\ln\rho]-\nu_X+\frac12\int K_X^2g+\sum_{m\ge3}\frac{\mathbb E[P^m]}{m(m-1)}\int_k\hat f^m .
```

### 3.4 Kinetic energy

*Up electrons.* The sum of $`\frac12\|\nabla(P^{1/2}\hat f^{1/2}e_a)\|^2`$ over $`a`$ has a cross term $`\frac14\int\nabla P\cdot\nabla\hat f(x,x)=0`$. So the kinetic energy per volume is $`\int_k\frac{k^2}2f_X+\frac12\nu_X\mathbb E|\nabla\rho^{1/2}|^2`$, and $`|\nabla\rho^{1/2}|^2=\frac14\rho\,|\sum_j\nabla\chi(x-y_j)|^2`$. This is the first term of $`G`$.

*Down electrons.* Let $`\Psi`$ be an eigenfunction of $`\Gamma^Y`$. Since $`\Omega_Y`$ is real and normalised, $`\langle\Omega_Y,\nabla_{y_j}\Omega_Y\rangle=0`$ and $`\|\nabla_{y_j}(\Psi\Omega_Y)\|^2=|\nabla_{y_j}\Psi|^2+|\Psi|^2\|\nabla_{y_j}\Omega_Y\|^2`$. So the kinetic energy is that of $`\Gamma^Y`$ plus $`\frac12\mathbb E\sum_j\|\nabla_{y_j}\Omega_Y\|^2`$. Let $`\partial`$ be a derivative with respect to one coordinate of $`y_j`$. For a Slater determinant of real orthonormal vectors $`\|\partial\Omega_Y\|^2\le\sum_a\|\partial v_Ye_a\|^2=\|\partial v_Y\|_{HS}^2`$, that is

```math
\|\partial\Omega_Y\|^2\le\|(\partial P^{1/2})\hat f^{1/2}\|_{HS}^2+\|\partial(1-\tau_Y)^{1/2}\|_{HS}^2 .
```

The first term is $`\frac{\nu_X}p\int(\partial P^{1/2})^2dx`$. In the second one let $`a=1-\tau_Y\ge a_0=1-\hat f`$. The operator $`Z=\partial a^{1/2}`$ solves $`a^{1/2}Z+Za^{1/2}=\partial a`$, so $`\|Z\|_{HS}^2=\langle\partial a,(\mathcal L_a+\mathcal R_a)^{-2}\partial a\rangle`$, where $`\mathcal L_a,\mathcal R_a`$ are the commuting operators of left and right multiplication by $`a^{1/2}`$ on the Hilbert-Schmidt operators. The quadratic form

```math
\langle X,(\mathcal L_a+\mathcal R_a)^2X\rangle=\mathrm{Tr}\,X^*aX+\mathrm{Tr}\,X^*Xa+2\,\mathrm{Tr}\,X^*a^{1/2}Xa^{1/2}
```

is increasing in $`a`$, because $`a\mapsto a^{1/2}`$ is operator monotone and $`\mathrm{Tr}\,X^*cXc`$ increases with $`c\ge0`$. So $`a`$ can be replaced by $`a_0`$, which is diagonal in momentum space. $`\partial a=-\hat f^{1/2}(\partial P)\hat f^{1/2}`$ has the matrix elements $`-V^{-1}\hat f(k)^{1/2}\hat f(k')^{1/2}\,\widehat{\partial P}(k-k')`$. With $`(\sqrt x+\sqrt y)^2\ge4\sqrt{xy}`$ and $`2\alpha\alpha'\le\alpha^2+\alpha'^2`$ for $`\alpha=\hat f(1-\hat f)^{-1/2}`$,

```math
\|Z\|_{HS}^2\le\sum_{k,k'}\frac{\hat f(k)\hat f(k')\,|\widehat{\partial P}(k-k')|^2}{V^2\big(\sqrt{1-\hat f(k)}+\sqrt{1-\hat f(k')}\big)^2}\le\frac1{4V}\sum_k\frac{\hat f(k)^2}{1-\hat f(k)}\int(\partial P)^2dx\;\to\;\kappa\int(\partial P)^2dx .
```

Finally $`|\nabla_{y_j}P^{1/2}|^2=\frac14P|\nabla\chi(x-y_j)|^2`$ and $`|\nabla_{y_j}P|^2=P^2|\nabla\chi(x-y_j)|^2`$. This gives the other two terms of $`G`$.

### 3.5 Interaction energy and the limit

By Wick's theorem the pair density of the up electrons for given $`Y`$ is $`P(x)P(x')(\nu_X^2-K_X(x-x')^2)/p^2`$. So the pair densities, averaged over $`Y`$, are $`(\nu_X^2-K_X^2)g`$ for two up electrons, $`\nu_Y^2-K_Y^2`$ for two down electrons and $`\nu_X\nu_Yg_{XY}`$ for each order of an up and a down electron. Let $`\Delta(r)`$ be their sum minus $`n^2`$. Since $`\int\varphi=0`$, the interaction energy per volume is, up to $`o(1)`$,

```math
\frac12\int_\Lambda\varphi\,\Delta=\frac12\int_\Lambda\Big(\varphi+\frac{C_0}L\Big)\Delta-\frac{C_0}{2L}\int_\Lambda\Delta .
```

Up to $`o(1)`$ we have $`\int_\Lambda\Delta=(\mathrm{Var}\,\mathcal N-\langle\mathcal N\rangle)/V\ge-n`$, so the last term is at most $`o(1)`$. $`\varphi+C_0/L`$ is nonnegative and at most $`C_0'/|x|`$ in the cube. In the first term, and in $`\frac T2\int K_X^2g`$, the functions $`g`$ and $`g_{XY}`$ have nonnegative coefficients. So we can insert the upper bounds from 3.6 and 3.7, which hold on the torus as well. They and all other terms converge for $`L\to\infty`$, with Gaussian majorants. Together with 3.3, 3.4 and Lemma 3 this proves Theorem B. ∎

### 3.6 Averages over the down electrons

Let $`f_*=\sup f_Y`$ and $`\lambda=f_*\,h(0)\lt1`$. For a function $`D`$ let $`X_D=K_Y^{1/2}DK_Y^{1/2}`$, where $`K_Y`$ is the convolution operator and $`D`$ the multiplication operator, and

```math
\langle D_1D_2\dots D_m\rangle=\mathrm{Tr}\,K_YD_1K_YD_2\cdots K_YD_m,\qquad t_m(D)=\langle D\cdots D\rangle=\mathrm{Tr}\,X_D^m .
```

We have $`0\le X_h\le\lambda`$. For $`0\le D\le1`$ the determinantal process satisfies

```math
\mathbb E\prod_j\big(1-D(y_j)\big)=\det(1-X_D)=\exp\Big\{-\sum_{m\ge1}\frac{t_m(D)}m\Big\}.\qquad(3.3)
```

*Mean values of powers of $`P`$.* Let $`t_m=t_m(h)`$ and $`h_m=1-(1-h)^m`$, so that $`P(0)^m=\prod_j(1-h_m(y_j))`$. Since $`0\le t_{m+1}\le\lambda t_m`$,

```math
\ln\frac1p\;\le\;\ell:=t_1+\frac{t_2}2+\frac{t_3}3+\frac{\lambda t_3}{4(1-\lambda)},\qquad\mathbb E[P^m]\le\exp\big\{-t_1(h_m)-\tfrac12t_2(h_m)\big\}.\qquad(3.4)
```

*The weighted process.* The down electrons with the weight $`\rho=P(0)/p`$ form the determinantal process with the kernel $`(1-h)^{1/2}K_h(1-h)^{1/2}`$, where $`K_h=K_Y(1-hK_Y)^{-1}=\sum_{m\ge0}K_Y(hK_Y)^m`$. These are positive operators. On the diagonal the term with $`m+1`$ is at most $`\lambda`$ times the term with $`m`$ for $`m\ge1`$. So $`d_-(y)\le K_h(y,y)\le d_+(y)`$ with

```math
d_-=\nu_Y+D_2+D_3,\qquad d_+=\nu_Y+D_2+\frac{D_3}{1-\lambda},\qquad(3.5)
```

$`D_2=K_Y^2*h`$ and $`D_3(y)=\iint K_Y(y-a)h(a)K_Y(a-b)h(b)K_Y(b-y)\,da\,db`$. Hence

```math
\mathbb E[\rho\ln\rho]=\ln\frac1p-\int\chi(1-h)K_h(y,y)\,dy\;\le\;\ell-\int\chi\,(1-h)\,d_- ,\qquad g_{XY}\le(1-h)\,\frac{d_+}{\nu_Y} .\qquad(3.6)
```

*Gradient terms.* $`\mathbb E\,\rho\sum_j|\nabla\chi(y_j)|^2=\int|\nabla\chi|^2(1-h)K_h(y,y)\,dy\le F_1`$ with $`F_1=\int\frac{|\nabla h|^2}{1-h}d_+`$. The pairs $`i\ne j`$ in $`|\sum_j\nabla\chi(y_j)|^2`$ contribute

```math
\Big|\int\nabla h(y)K_h(y,y)\,dy\Big|^2-\iint\nabla h(y)\cdot\nabla h(y')K_h(y,y')^2dy\,dy' .
```

The first term is 0 by symmetry. The second one is $`-\sum_\alpha\mathrm{Tr}\,K_hD_\alpha K_hD_\alpha`$ with $`D_\alpha=\partial_\alpha h`$. The trace $`\mathrm{Tr}\,cD_\alpha cD_\alpha`$ increases with $`c\ge0`$, and $`K_h\ge K_Y`$. So the pairs contribute at most $`-F_2`$ with $`F_2=\iint\nabla h(y)\cdot\nabla h(y')K_Y(y-y')^2`$. The weight $`P^2`$ is treated like $`P`$ with $`h_2`$ in place of $`h`$. This gives

```math
G\le\frac{\nu_X}8(2F_1-F_2)+\frac\kappa2\,\mathbb E[P^2]\int|\nabla h|^2\,d_+^{(2)},\qquad(3.7)
```

where $`d_+^{(2)}`$ is $`d_+`$ with $`h_2`$ in place of $`h`$, and $`\lambda_2=f_*h_2(0)`$ in place of $`\lambda`$.

### 3.7 The function g

Fix $`r`$ and let $`A(y)=h(y)`$, $`B(y)=h(y-r)`$, $`C=AB`$ and $`D=A+B-C`$, so that $`P(0)P(r)=\prod_j(1-D(y_j))`$. By (3.3)

```math
\ln g(r)=-\sum_{m\ge1}\frac1m\big[\mathrm{Tr}\,X_D^m-\mathrm{Tr}\,X_A^m-\mathrm{Tr}\,X_B^m\big].
```

The terms $`m\le3`$ are expanded. For $`m\ge4`$ we use $`D=A+(B-C)`$ with $`B-C\ge0`$. McCarthy's inequality $`\mathrm{Tr}\,(X+Y)^m\ge\mathrm{Tr}\,X^m+\mathrm{Tr}\,Y^m`$ for $`X,Y\ge0`$ and the convexity of $`X\mapsto\mathrm{Tr}\,X^m`$ give

```math
\mathrm{Tr}\,X_A^m+\mathrm{Tr}\,X_B^m-\mathrm{Tr}\,X_D^m\le\mathrm{Tr}\,X_B^m-\mathrm{Tr}\,(X_B-X_C)^m\le m\,\mathrm{Tr}\,X_B^{m-1}X_C\le m\,\lambda^{m-3}\,\langle BBC\rangle .
```

By the symmetry $`A\leftrightarrow B`$ we have $`\langle BBC\rangle=\langle AAC\rangle`$ and so on, and therefore $`g(r)\le e^{\psi(r)}`$ with

```math
\psi=\nu_Y\!\int\!C-\langle AB\rangle+2\langle AC\rangle-\tfrac12\langle CC\rangle-2\langle AAB\rangle+\Big(2+\frac\lambda{1-\lambda}\Big)\langle AAC\rangle+2\langle ABC\rangle-2\langle ACC\rangle+\tfrac13\langle CCC\rangle .\qquad(3.8)
```

In (3.1) the functions $`K_X^2`$ and $`\nu_X^2-K_X^2`$ are nonnegative, so $`g`$ may be replaced by $`e^\psi`$.

## 4. Numerical evaluation

### 4.1 Rounding

Double precision has the unit roundoff $`2^{-53}`$. The program assumes that NumPy's elementary functions have errors of a few units in the last place. The radial Fourier integrals of step functions are finite sums $`\sum_j\mathrm{const}\cdot e_j^3\,\frac{\sin x_j-x_j\cos x_j}{x_j^3}\,\Delta_j`$ over the edges $`e_j`$ of the shells, where $`\Delta_j`$ is the jump of the function and $`x_j=|q|e_j`$ or $`|z|e_j`$. The program computes the sum of the absolute values, bounds the error by $`2\cdot10^{-14}+3\cdot10^{-16}\cdot(\text{number of terms}+20)`$ times this sum, checks that this is below $`10^{-10}`$, and widens all values of $`B_\pm,B'_\pm`$ and $`\sigma^2`$ by $`10^{-10}`$ in the unfavourable direction. The values of $`|K|`$ and $`|s|`$ are lowered by $`10^{-13}`$. The conditions (2.1) and (2.2) are satisfied with a relative reserve of $`10^{-12}`$ to $`10^{-11}`$ and are checked at run time. All other sums have terms with relative errors below $`10^{-12}`$ and sums of absolute values below 100. Each end of the final interval is moved outwards by $`10^{-8}`$, and then the claimed decimal numbers are compared with it.

### 4.2 Trapezoidal sums

If $`F`$ is analytic for $`|\mathrm{Im}\,x|\le a`$ and $`\int|F(x+iy)|dx\le m_0`$ for all $`|y|\le a`$, then the trapezoidal sum with step $`\eta`$ over the whole line has an error of at most $`2m_0/(e^{2\pi a/\eta}-1)`$. This is used three times.

(i) $`K(z)`$, $`s(z)`$ and $`\int_k\ln(1+e^{-\beta(k^2/2-\mu)})=\frac\beta{6\pi^2}\int_0^\infty k^4f_\mu dk`$ are integrals of even functions of $`k\in\mathbb R`$. Here $`\eta=0.02`$ and $`a=\frac12`$. Let $`\omega=\beta(k^2/2-\mu)`$. For $`|\mathrm{Im}\,k|\le\frac12`$ the number $`1+e^\omega`$ can only have a modulus below 1 if $`|\mathrm{Im}\,\omega|>\pi/2`$, that is $`|\mathrm{Re}\,k|>\pi T`$; but then $`\mathrm{Re}\,\omega>1.6`$. So $`|1+e^\omega|\ge\max(1,e^{\mathrm{Re}\,\omega}-1)`$, the functions are analytic, and the error is below $`10^{-50}`$. The sums end at $`k=13.98`$; the rest is below $`10^{-80}`$.

(ii) $`M(\sigma_K,\gamma_K,0)`$ is computed with $`\eta=\frac14`$ and $`|g|\le15`$. For $`|\mathrm{Im}\,g|\le2`$ the integrand is at most $`e^{-\delta_1(\mathrm{Re}\,g)^2/2}`$ times $`\exp\{2\delta_1+\frac{1-\delta_1}{\gamma_K\sigma^2}(\cosh2\sigma-1)\}\lt20`$. The error is below $`10^{-18}`$; the program adds $`10^{-10}`$.

(iii) The integral in $`\Theta'`$ is computed with $`\eta=0.1`$ and $`|g|\le30`$. By (2.12) $`M(\sigma_s,\gamma_s,t)`$ is a constant times $`N(t)=\sum_{m\ge0}n_m\cos mt`$ with $`n_m>0`$. The program checks $`\sum_{m\ge1}n_m\cosh(1.2m)\le0.8\,n_0`$. So $`N`$ has no zeros for $`|\mathrm{Im}\,t|\le1.2`$, and $`|N(t)|\le N(1.2\,i)`$ there. The integrand is $`e^{-\delta_2g^2/2}(N(\sigma'g)/N(0))^\theta`$ with the exponent $`\theta`$ from 4.3. With $`a=1.2/\sigma'>1.89`$ and the checked inequality $`\theta\ln(N(1.2\,i)/N(0))\lt30`$ the error is below $`10^{-30}`$. The rest $`|g|>30`$ is below $`10^{-14}`$. The program adds $`10^{-10}`$. The series (2.12) is truncated after $`m=12`$; the remainder is below $`10^{-50}`$.

### 4.3 Theorem A

The step functions are constant on 8667 cells $`z_{i-1}\lt|z|\lt z_i`$ up to $`|z|=10`$ and on 15600 cells $`q_{j-1}\lt|q|\lt q_j`$ up to $`|q|=45`$. The following fact is used for all functions on a cell of length $`\eta`$: if $`|F''|\le m_2`$, then $`F`$ differs from the linear interpolation of its values at the ends by at most $`\eta^2m_2/8`$. For $`F(q)=\hat a(q)`$ as a function of $`|q|`$ we have $`m_2=\frac13\int z^2a(z)dz`$, and analogously for $`K,s,c_\pm`$; for $`3(\sin x-x\cos x)/x^3`$, the average of $`\cos(q\cdot Ry)`$ over the unit ball, $`m_2=R^2/5`$.

1. $`a_s`$ and $`a_K`$ are lower bounds of $`s^2`$ and $`K^2`$ on every cell.
2. This gives lower and upper bounds $`B^{\min}_\pm,B^{\max}_\pm`$ on every $`q`$-cell and a lower bound $`u`$ of $`u_R`$. We put $`C_\pm=\min\{(1/u+B_\pm^{\max})^{-1},(1-\delta_1)/B_\pm^{\max}\}`$.
3. $`\ln(1-C_\pm B_\pm)\le\ln(1-C_\pm B_\pm^{\min})`$. From $`C_\pm`$ we get intervals $`[\sigma_{\min}^2,\sigma_{\max}^2]`$ for $`\sigma_s^2`$ and $`\sigma_K^2`$ on every $`z`$-cell.
4. *Family K.* $`(1-\cos\sigma g)/\sigma^2`$ decreases in $`\sigma`$ as long as $`\sigma|g|\le2\pi`$. So $`M(\sigma,\gamma_K,0)\le M(\sigma_{\max},\gamma_K,0)+\delta_1^{-1/2}\mathrm{erfc}\big(2\pi\sigma_{\max}^{-1}\sqrt{\delta_1/2}\big)`$.
5. *Family s.* The substitution $`X=\sigma g`$ in (2.3) shows $`M(\sigma,\gamma_s,t)\le\hat M(t):=\frac{\sigma_{\max}}{\sigma_{\min}}M(\sigma_{\max},\gamma_s,t)`$. $`\hat M`$ decreases on $`[0,\pi]`$, being the convolution of two symmetric decreasing functions on the circle. Hence $`\sigma_s^2\ln M\le\sigma_{\max}^2\ln\hat M(t)+(\sigma_{\max}^2-\sigma_{\min}^2)(-\ln\hat M(\pi))_+`$ and

```math
\Theta_s(z,t)\le\hat\Theta_s(z,t)=\frac{2\gamma_sa_s}{1-\delta_1}\Big[\sigma_{\max}^2\ln\hat M(0)+(\sigma_{\max}^2-\sigma_{\min}^2)\big(-\ln\hat M(\pi)\big)_++\sigma_{\max}^2\ln\frac{N(t)}{N(0)}\Big].
```

6. In 2.7 one may replace $`\Theta_s`$ by $`\hat\Theta_s`$, which is constant on the $`z`$-cells and also largest at $`t=0`$. We put $`b=-\frac\varepsilon2\partial_t^2\hat\Theta_s(z,0)`$ with a constant $`\varepsilon`$, compute bounds of $`B'_\pm`$ as before, and choose $`C'_\pm=\min\{(1/u'+B'^{\max}_\pm)^{-1},(1-\delta_2)/B'^{\max}_\pm\}`$ with $`u'=(u-C_\pm/(1-C_\pm B^{\max}_\pm))_+`$. Then (2.2) holds.
7. The same substitution as in 5 bounds the integral in $`\Theta'`$ by $`\sigma'_{\max}/\sigma'_{\min}`$ times its value at $`\sigma'_{\max}`$; there the exponent in (iii) is $`\theta=(1-\delta_2)/(\varepsilon\,\tau\,\sigma'^2_{\max})`$, $`\tau=-N''(0)/N(0)`$.

### 4.4 Theorem B

$`K_Y,K_X`$ and all powers of $`h`$ are sums of Gaussians. All traces in 3.6 and 3.7 are Gaussian integrals over at most three points; the program computes them from the determinants of the quadratic forms. $`\psi`$ is a sum of 390 terms $`a_ie^{-p_ir^2}`$ with $`p_i>0.04`$. The remaining steps are:

* $`f_Y`$ and $`f_X`$ have the form $`c_1e^{-a_1k^2/2}(1-\eta e^{-ck^2/2})`$ with $`0\lt\eta\lt1`$, $`c>0`$. This shows that they are positive, gives their maxima, and $`\int f\ln f`$ becomes a series with negative terms; it is truncated after 89 terms, which increases the value.
* $`(1-f_Y)\ln(1-f_Y)`$ is expanded up to the power 27, the sum over $`m\ge3`$ in (3.1) up to $`m=7`$. The remainders are at most $`\frac1{27}f_*^{26}\int f_Y^2`$ and $`\frac17\mathbb E[P^8]\int_k\hat f^8`$, because $`\sum_{m\ge M}\frac1{m(m-1)}=\frac1{M-1}`$.
* $`(1-h)\chi=h-\sum_{m\ge2}h^m/(m(m-1))`$ and $`1/(1-h)=\sum h^m`$ are expanded up to $`h^{26}`$ and $`h^{25}`$; the remainders are at most $`h^{27}/26`$ and $`h^{26}/(1-h(0))`$.
* $`\kappa`$ is computed as an upper Riemann sum with 200000 cells on $`[0,9]`$, using the same interpolation bound for $`\hat f`$; the rest is bounded by a Gaussian.
* With $`t=r^2`$ the first integral over $`g-1`$ in (3.1) is $`\pi\int_0^\infty(\nu_X^2-K_X^2)(e^\psi-1)dt`$. It is computed by the midpoint rule with 60000 cells on $`[0,600]`$; the integral $`\int K_X^2(e^\psi-1)`$ is computed by the midpoint rule in $`r`$ with 12000 cells on $`[0,12]`$. The error on a cell of length $`\eta`$ is at most $`\frac{\eta^3}{24}\sup|F''|`$. The program bounds $`F''`$ on every cell by decreasing majorants: every Gaussian $`ae^{-pt}`$ and its derivatives are replaced by the absolute values at the left end. The total errors are below $`10^{-7}`$ per electron.

## 5. Values and checks

Theorem A is used with $`R=1.42`$, $`\delta_1=0.72`$, $`\mu=0.138`$, $`\gamma_s=0.587`$, $`\gamma_K=0.736`$, $`\delta_2=0.1`$, $`\varepsilon=0.888`$:

| term | value |
|---|---|
| $`-\frac3{5R}-\frac{2\pi}5nR^2`$ | -0.498150 |
| ideal gas, $`\mu-\frac{2T}n\int_k\ln(1+e^{-\beta(k^2/2-\mu)})`$ | -0.550810 |
| first scale: $`\ln(1-C_\pm B_\pm)`$ | 0.146398 |
| first scale: $`\Theta_K`$ | 0.004338 |
| first scale: $`\Theta_s(z,0)`$ | 0.041452 |
| second scale: $`\ln(1-C'_\pm B'_\pm)`$ | 0.032769 |
| second scale: $`\Theta'`$ | 0.001807 |
| lower bound | -0.822197 |

(The last five lines before the sum are the parts of $`-\frac Tnw`$.) Theorem B is used with

```math
f_Y=1.0037\,e^{-2.2141k^2/2}-0.5018\,e^{-4.1161k^2/2},\qquad h=0.3295\,e^{-0.1103r^2}+0.2426\,e^{-0.6525r^2},
```

and $`f_X`$ proportional to $`1.0510\,e^{-2.2989k^2/2}-0.6888\,e^{-4.3432k^2/2}`$. Then $`\nu_Y=0.52036\,n`$, $`\lambda=0.2871`$, $`1/p\le2.2912`$ and $`\sup\hat f\le0.8914`$.

| term of (3.1), divided by $`n`$ | value |
|---|---|
| $`A_Y`$ | -0.313638 |
| $`A_X`$ | -0.330034 |
| $`T\nu_X\mathbb E[\rho\ln\rho]`$ | 0.011993 |
| powers $`m\ge3`$ | 0.003642 |
| $`\frac T2\int K_X^2g`$ | 0.024504 |
| gradient terms $`G`$ | 0.010267 |
| $`g-1`$, two up electrons | 0.030672 |
| $`g_{XY}-1`$ | -0.129981 |
| upper bound | -0.692574 |

The following tests were made with separate programs. They are not part of the proof.

* *Lemma 1*: 20000 random real matrices $`E\ge0`$ of size 2 to 8 with random phases. In 8751 cases the two sides agree within 1% of $`W`$. The formula for $`P_A-P_{\bar A}`$ was verified too.
* *Lemma 2*: 3000 random families of linear forms in 1 to 3 dimensions with functions of the form $`g_s`$.
* *Theorem A in finite volume*: electrons with spin on rings of 4 to 6 sites with random repulsions were diagonalised exactly for all particle numbers. In 56 cases the logarithm of the exact grand canonical sum was below the bound (2.8)-(2.13) by 0.005 to 8.4. $`\mathbb E\,e^{-W}`$, computed by Monte Carlo integration, was below $`e^{Vw_L}`$ in all cases.
* *Cells*: all bounds of 4.3 were compared with directly computed values at 4000 random points inside the cells; none was violated. With continuous functions instead of step functions, and another quadrature, the right-hand side of Theorem A is -0.82194. The step functions give -0.8254, -0.8237, -0.8228 and -0.8222 for finer and finer cells.
* *Entropy*: (3.2) was tested with 4000 random finite-dimensional states, and the bound of $`-S(\Gamma_Y)`$ with 6000 random pairs $`P,\hat f`$.
* *Trial state*: for 60 small systems on a circle (one or two down electrons, three momenta for the up electrons) the entropy of $`\Gamma`$ was computed exactly from a Gram matrix and the kinetic energy of the down electrons from the overlaps $`\langle\Omega_Y,\Omega_{Y'}\rangle`$. The bounds of 3.3 and 3.4 hold in all cases.
* *Averages*: the bounds of 3.6 and 3.7 were compared with exact determinants for 1500 random translation-invariant kernels on rings of 8 to 32 sites.
* *Simulation*: the determinantal process of the actual trial state was sampled 17311 times in a periodic box with 50 points on average. The simulated averages (bounds in brackets) are, for example, $`-\ln p=0.8275(8)`$ [0.8291], $`\mathbb E[\rho\ln\rho]=0.0542(1)`$ [0.0543], $`g(1)=1.0979(2)`$ [1.0981], and $`g_{XY}=0.682(1)`$ [0.683] for $`1\lt r\lt1.5`$. None of the 21 averages exceeds its bound by more than 2.1 standard errors.
* *Theorem B* was evaluated by a separate program with 34 digits and Gauss-Legendre quadrature: -0.69257443. `run.py` gives -0.69257396 before the quadrature allowances; the difference is the upper Riemann sum for $`\kappa`$. All other terms agree to $`10^{-8}`$.
* `run.py` prints the same interval on an ARM processor and as an x86-64 program under Rosetta 2.

Where the gap comes from: the published parametrisations of simulation data give about -0.759. In the lower bound the short-range part $`v_2`$ of the repulsion is dropped, which costs a few hundredths according to a rough estimate; the restriction to two time slices, Lemma 1 and Lemma 2 cost the rest. The upper bound contains about half of the correlation free energy, because only up and down electrons are correlated beyond exchange.

## 6. Sources and tools

The proofs are self-contained apart from standard facts: the Lieb-Thirring and Araki inequalities (E. H. Lieb, W. Thirring, in: Studies in Mathematical Physics, Princeton 1976; H. Araki, Lett. Math. Phys. 19, 167 (1990)), monotonicity of the relative entropy (G. Lindblad, Commun. Math. Phys. 40, 147 (1975); A. Uhlmann, Commun. Math. Phys. 54, 21 (1977)), McCarthy's inequality (Israel J. Math. 5, 249 (1967)), and determinantal processes (J. B. Hough, M. Krishnapur, Y. Peres, B. Virág, Probab. Surveys 3, 206 (2006)). Lemma 2 belongs to the family of Gaussian Hölder and Brascamp-Lieb inequalities; see W.-K. Chen, N. Dafnis, G. Paouris, Adv. Math. 280, 643 (2015). For the thermodynamic limit see E. H. Lieb and H. Narnhofer, J. Stat. Phys. 12, 291 (1975). The parameters were found by numerical optimisation (simplex method). No code of other contributors was used. Prepared with Claude Code (model claude-opus-5-6).
