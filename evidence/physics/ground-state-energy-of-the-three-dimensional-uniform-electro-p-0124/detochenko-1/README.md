# Two-sided bound for the ground-state energy of the uniform electron gas at r_s = 1

**Claim.** The ground-state energy per electron of the unpolarised uniform electron gas at $`r_s=1`$ in the thermodynamic limit (Hartree units) satisfies

```math
0.46274\;\le\;\varepsilon\;\le\;0.61619 .
```

The elementary enclosure is [0.2049, 0.6468]; the upper end of it is the Hartree-Fock energy of plane waves. The new width is 0.1535. This is not a solution of the problem, which asks for the width 1e-4.

Both ends are theorems (Theorem A in section 2, Theorem B in section 3) whose right-hand sides are integrals of explicit functions. `run.py` evaluates them with a-priori bounds for all quadrature and rounding errors (section 4). No simulation, no extrapolation in the number of particles and no other uncontrolled step is used. `run.py` needs NumPy and mpmath, one core, less than 1 GB and about 10-20 seconds.

**Ideas.** *Lower end.* The short-range part of the repulsion is dropped. The long-range part is a sum of squares $`\hat v_1(q)|b_q|^2`$ of density waves. Each square is bounded below by a commutator with a particle-hole operator $`A_q`$ (an uncertainty relation). Commutators are one-body operators, and the price $`\sum_q\|A_q^\dagger\Psi\|^2`$ is bounded by a one-body operator as well. So the many-body problem is replaced by the filling of one-body levels $`\lambda(k)`$. The functions that define $`A_q`$ were found by numerical optimisation; they are stored in `run.py`, and Theorem A holds for every choice of them. *Upper end.* The trial state is a Slater determinant of the spin-up electrons whose orbitals depend on the positions of the spin-down electrons, such that every spin-down electron is surrounded by a hole of spin-up density. Its energy is computed exactly to second order in the correlation function; the third order is bounded with its exact kernel, and everything else by moment inequalities for determinantal processes.

## 1. Setting

$`\Lambda=(\mathbb R/L\mathbb Z)^3`$ is the torus of volume $`V=L^3`$, $`\Lambda^*=(2\pi/L)\mathbb Z^3`$, $`n=N/V=3/(4\pi)`$, $`\nu=n/2`$ and $`k_F=(3\pi^2n)^{1/3}=(9\pi/4)^{1/3}`$. We write $`\hat v(q)=4\pi/q^2`$ and

```math
\int_qF=\int_{\mathbb R^3}F(q)\,\frac{d^3q}{(2\pi)^3},\qquad \varphi(x)=\frac1V\sum_{q\in\Lambda^*,\,q\ne0}\hat v(q)\,e^{iq\cdot x} .
```

$`\varphi`$ is the periodic Coulomb potential with mean value zero. The Hamiltonian with Ewald interactions is

```math
H_N=-\tfrac12\sum_j\Delta_j+\sum_{i\lt j}\varphi(x_i-x_j)+\tfrac12N\xi_L,\qquad \xi_L=\lim_{x\to0}\Big(\varphi(x)-\frac1{|x|}\Big).\qquad(1.1)
```

By scaling $`\xi_L=\xi_1/L`$ and $`\varphi\ge-C/L`$. The last term of (1.1) is therefore irrelevant in the limit. In the following $`L\to\infty`$ at fixed $`n`$; $`o(1)`$ is a quantity that tends to 0, and $`C`$ is a constant that does not depend on $`L`$. Sums $`V^{-1}\sum_{q\in\Lambda^*}`$ of piecewise continuous functions converge to $`\int_q`$ if they have an integrable majorant.

The limit $`\varepsilon`$ exists by the statement of the problem, so it is enough to prove the upper bound along one sequence $`L\to\infty`$. The lower bound is proved for all $`N`$ and all values of $`N_\uparrow-N_\downarrow`$.

## 2. Lower bound

### 2.1 Statement

The data are

* numbers $`a>0`$ and $`\mu`$; a piecewise constant function $`\beta(q)\in[0,1)`$ of $`q=|q|`$ with bounded support;
* thresholds $`0<\theta_1<\dots<\theta_m\lt T`$ and for each $`\alpha=1,\dots,m`$ piecewise linear functions $`f_\alpha,h_\alpha\ge0`$ on $`[0,\theta_\alpha)`$ and $`g_\alpha,e_\alpha\ge0`$ on $`(\theta_\alpha,T)`$, continued by 0, with

```math
2\sum_\alpha\int_k\big(f_\alpha(|k|)^2+e_\alpha(|k|)^2\big)\le1 .\qquad(2.1)
```

For $`s,t\ge0`$ let $`\kappa(s,t)=\sum_\alpha\big(f_\alpha(s)g_\alpha(t)+h_\alpha(s)e_\alpha(t)\big)`$. This vanishes unless $`s\le\theta_\alpha\le t`$ for some $`\alpha`$, in particular for $`s>t`$. Let $`C_g=\sum_\alpha g_\alpha^2`$, $`C_h=\sum_\alpha h_\alpha^2`$ and

```math
\Phi_1(x)=\int_0^x\!\sqrt{8\pi\beta(q)(1-\beta(q))}\;e^{-a^2q^2/8}dq,\qquad \Phi_2(x)=\int_0^x\!q\,\beta(q)\,dq .
```

With $`\Delta_i=\Phi_i(s+t)-\Phi_i(|s-t|)`$ we define the one-body energy

```math
\lambda(s)=\frac{s^2}2-\frac1{\sqrt\pi\,a}-C_g(s)+C_h(s)+\frac{I(s)}{4\pi^2s},\qquad(2.2)
```

```math
I(s)=\int_s^T\!t\,\big(\kappa(s,t)\Delta_1-\kappa(s,t)^2\Delta_2\big)dt-\int_0^s\!t\,\big(\kappa(t,s)\Delta_1-\kappa(t,s)^2\Delta_2\big)dt .
```

**Theorem A.** If $`T^2/2-1/(\sqrt\pi\,a)>\mu`$, then

```math
\varepsilon\;\ge\;\mu-\frac2n\int_k\Big[\big(\mu-\lambda(|k|)\big)_++C_h(|k|)\Big]-\frac38a^2 .
```

### 2.2 Splitting of the potential

Let $`v_2(r)=\mathrm{erfc}(r/a)/r\ge0`$ and $`v_1(r)=1/r-v_2(r)`$. Then $`\hat v_1(q)=\hat v(q)e^{-a^2q^2/4}`$, $`v_1(0)=2/(\sqrt\pi\,a)`$ and $`\int v_2=\pi a^2`$. On the torus $`\varphi=\varphi_1+\varphi_2`$, where $`\varphi_1=V^{-1}\sum_{q\ne0}\hat v_1(q)e^{iq\cdot x}`$ and, by Poisson's formula, $`\varphi_2(x)=\sum_{l\in\mathbb Z^3}v_2(|x+Ll|)-\pi a^2/V\ge-\pi a^2/V`$. Hence $`\sum_{i\lt j}\varphi_2(x_i-x_j)\ge-\frac12N^2\pi a^2/V=-\frac38a^2N`$. With $`b_q=\sum_je^{iq\cdot x_j}`$ we have $`\sum_{i\lt j}\varphi_1(x_i-x_j)=(2V)^{-1}\sum_{q\ne0}\hat v_1(q)(b_q^\dagger b_q-N)`$, and $`V^{-1}\sum_{q\ne0}\hat v_1(q)=v_1(0)+o(1)`$. So

```math
H_N\ge-\tfrac12\sum_j\Delta_j+\frac1{2V}\sum_{q\ne0}\hat v_1(q)\,b_q^\dagger b_q-N\Big(\frac1{\sqrt\pi\,a}+\frac38a^2+o(1)\Big).\qquad(2.3)
```

### 2.3 One density wave

In second quantisation, with $`n_{k\sigma}=a^\dagger_{k\sigma}a_{k\sigma}`$ and $`k\in\Lambda^*`$, let

```math
b_q=\sum_{k,\sigma}a^\dagger_{k+q,\sigma}a_{k\sigma},\qquad A_q=\sum_{k,\sigma}\kappa(|k|,|k+q|)\,a^\dagger_{k+q,\sigma}a_{k\sigma}.
```

$`A_q`$ is a finite sum. The canonical anticommutation relations give

```math
[b_q^\dagger,A_q]=\sum_{k,\sigma}\kappa(|k|,|k+q|)\,(n_{k\sigma}-n_{k+q,\sigma}),
```

```math
[A_q^\dagger,A_q]=\sum_{k,\sigma}\kappa(|k|,|k+q|)^2\,(n_{k\sigma}-n_{k+q,\sigma}).\qquad(2.4)
```

Let $`\Psi`$ be a normalised $`N`$-particle state, $`M_q`$ and $`B_q`$ the expectation values of the two commutators, $`X_q=\|b_q\Psi\|`$ and $`\alpha_q=\|A_q^\dagger\Psi\|^2`$. The operator $`b_q`$ is multiplication by a function, so $`\|b_q^\dagger\Psi\|=X_q`$. Moreover $`\|A_q\Psi\|^2=\alpha_q+B_q`$. Hence

```math
M_q=\langle b_q\Psi,A_q\Psi\rangle-\langle A_q^\dagger\Psi,b_q^\dagger\Psi\rangle\le X_q\big(\sqrt{\alpha_q+B_q}+\sqrt{\alpha_q}\big).
```

For $`0<\beta<1`$ the Cauchy-Schwarz inequality gives $`(\sqrt{\alpha_q+B_q}+\sqrt{\alpha_q})^2\le(\frac1\beta+\frac1{1-\beta})\big(\beta(\alpha_q+B_q)+(1-\beta)\alpha_q\big)=\dfrac{\alpha_q+\beta B_q}{\beta(1-\beta)}`$. Let $`w(q)=\sqrt{2\hat v_1\beta(1-\beta)}=q^{-1}\sqrt{8\pi\beta(1-\beta)}\,e^{-a^2q^2/8}`$. Then $`wM_q\le\frac12\hat v_1X_q^2+\frac{w^2}{2\hat v_1}(\sqrt{\alpha_q+B_q}+\sqrt{\alpha_q})^2`$, that is

```math
\tfrac12\hat v_1(q)\,\|b_q\Psi\|^2\;\ge\;w(q)M_q-\beta(q)B_q-\alpha_q .\qquad(2.5)
```

This is trivial if $`\beta(q)=0`$.

### 2.4 The sum of the $`\alpha_q`$

Suppose that the lattice version of (2.1) holds: $`2\sum_\alpha V^{-1}\sum_k(f_\alpha^2+e_\alpha^2)\le1`$. Then

```math
\frac1V\sum_{q\in\Lambda^*}\|A_q^\dagger\Psi\|^2\;\le\;\sum_{k,\sigma}\Big[C_g(|k|)\,\langle n_{k\sigma}\rangle+C_h(|k|)\,\big(1-\langle n_{k\sigma}\rangle\big)\Big].\qquad(2.6)
```

*Proof.* Let $`F_{\alpha\sigma}(x)=V^{-1/2}\sum_kf_\alpha(|k|)e^{ik\cdot x}a_{k\sigma}`$, and define $`G,H,E`$ in the same way with $`g,h,e`$. Since $`A_q^\dagger=\sum\kappa(|k|,|k+q|)a^\dagger_{k\sigma}a_{k+q,\sigma}`$, Parseval's identity in $`x`$ shows that the left-hand side is $`\int_\Lambda\|Z(x)\Psi\|^2dx`$ with $`Z=\sum_{\alpha\sigma}(F^\dagger_{\alpha\sigma}G_{\alpha\sigma}+H^\dagger_{\alpha\sigma}E_{\alpha\sigma})`$. The supports of $`h_\alpha`$ and $`e_\alpha`$ are disjoint, so $`H^\dagger E=-EH^\dagger`$ and

```math
Z\Psi=\sum_{\alpha\sigma}\Big(F^\dagger_{\alpha\sigma}\,(G_{\alpha\sigma}\Psi)-E_{\alpha\sigma}\,(H^\dagger_{\alpha\sigma}\Psi)\Big),\qquad\|Z\Psi\|^2\le\Big\|\sum_{\alpha\sigma}(F^\dagger F+EE^\dagger)\Big\|\;\sum_{\alpha\sigma}\big(\|G\Psi\|^2+\|H^\dagger\Psi\|^2\big).
```

Here $`F^\dagger F\le F^\dagger F+FF^\dagger=V^{-1}\sum_kf_\alpha^2`$ and $`EE^\dagger\le V^{-1}\sum_ke_\alpha^2`$; the norm is at most 1. Finally $`\int\|G_{\alpha\sigma}\Psi\|^2dx=\sum_kg_\alpha^2\langle n_{k\sigma}\rangle`$ and $`\int\|H^\dagger_{\alpha\sigma}\Psi\|^2dx=\sum_kh_\alpha^2(1-\langle n_{k\sigma}\rangle)`$. ∎

### 2.5 End of the proof

Divide (2.5) by $`V`$, sum over $`q\ne0`$, and use (2.4) and (2.6). The kinetic energy plus the second term of (2.3) has an expectation value of at least $`\sum_{k\sigma}\big[\lambda_L(k)+1/(\sqrt\pi\,a)\big]\langle n_{k\sigma}\rangle-\sum_{k\sigma}C_h(|k|)`$, where

```math
\lambda_L(k)=\frac{k^2}2-\frac1{\sqrt\pi\,a}-C_g+C_h+\frac1V\sum_{q\ne0}\Big[\big(w\kappa-\beta\kappa^2\big)(|k|,|k+q|)-\big(w\kappa-\beta\kappa^2\big)(|k-q|,|k|)\Big].
```

The two functions under the sum are bounded by $`C/|q|`$, have bounded support, and are Lipschitz continuous with a constant $`C/|q|^2`$ outside finitely many spheres; at most $`CL^2`$ cells of the lattice meet these spheres. So the sum differs from the integrals $`\int_q`$ by at most $`C/L`$, uniformly in $`k`$. In the integrals let $`s=|k|`$ and $`t=|k\pm q|`$. With $`d^3q=2\pi t^2\,dt\,du`$, $`q^2=s^2+t^2-2stu`$ and $`q\,dq=st\,du`$ one finds

```math
\int_qw(|q|)\,\kappa(|k|,|k+q|)=\frac1{4\pi^2s}\int t\,\kappa(s,t)\,\Delta_1\,dt,
```

```math
\int_q\beta(|q|)\,\kappa(|k|,|k+q|)^2=\frac1{4\pi^2s}\int t\,\kappa(s,t)^2\,\Delta_2\,dt,
```

and the same for the second function. So $`\lambda_L(k)=\lambda(|k|)+O(1/L)`$ uniformly for $`|k|\le T`$, and $`\lambda_L(k)=k^2/2-1/(\sqrt\pi\,a)>\mu`$ for $`|k|>T`$. Since $`0\le\langle n_{k\sigma}\rangle\le1`$ and $`\sum\langle n_{k\sigma}\rangle=N`$,

```math
\sum_{k\sigma}\lambda_L(k)\langle n_{k\sigma}\rangle\ge\mu N-\sum_{k\sigma}(\mu-\lambda_L(k))_+ .
```

Insert this into (2.3), divide by $`N`$ and let $`L\to\infty`$. The lattice version of (2.1) holds after multiplication of all $`f_\alpha,e_\alpha`$ by a number $`1+O(1/L)`$, which changes $`\lambda_L`$ by $`O(1/L)`$. ∎

## 3. Upper bound

### 3.1 The Fermi sea as a point process

Let $`B=\{k\in\Lambda^*:|k|\le k_L\}`$ be a closed shell with $`M=N/2=\nu V`$ points ($`k_L\to k_F`$). $`P`$ is the projection in $`L^2(\Lambda)`$ onto the span of $`e^{ik\cdot x}`$, $`k\in B`$, and $`Q=1-P`$. Its kernel $`P(x-x')`$, $`P(x)=V^{-1}\sum_{k\in B}e^{ik\cdot x}`$, is real and even, $`P(0)=\nu`$ and $`\int_\Lambda P^2=\nu`$. For $`L\to\infty`$ it converges locally uniformly to $`P(z)=\dfrac{k_F^3}{2\pi^2}\,\dfrac{\sin x-x\cos x}{x^3}`$, $`x=k_F|z|`$, and

```math
S_L(q)=\frac1M\,\#\{k\in B:\,k+q\notin B\}\;\to\;S(q)=\tfrac12(3x-x^3),\quad x=\min\Big(\frac{q}{2k_F},1\Big).
```

Also $`S_L(q)\le C|q|`$ for $`0\ne q\in\Lambda^*`$, since the points counted lie in a spherical shell of thickness $`|q|\ge2\pi/L`$.

The normalised Slater determinant $`\Phi`$ of the functions $`e^{ik\cdot x}`$, $`k\in B`$, can be chosen real, because $`B=-B`$. The probability density $`\Phi(Y)^2=\det[P(y_i-y_j)]/M!`$ of $`Y=(y_1,\dots,y_M)`$ is a determinantal process; $`\mathbb E`$ is its expectation. With $`\rho_q=\sum_je^{-iq\cdot y_j}`$, for $`q\ne0`$,

```math
\mathbb E\,\rho_q=0,\qquad\mathbb E|\rho_q|^2=V\nu S_L(q).\qquad(3.1)
```

### 3.2 The trial state and the theorem

Let $`U(x)=\sum_ic_ie^{-a_i|x|^2}`$ with $`c_i,a_i>0`$, continued periodically, with Fourier coefficients $`\hat U(q)=\sum_ic_i(\pi/a_i)^{3/2}e^{-q^2/4a_i}`$. For a configuration $`Y`$ let $`w(x)=w_Y(x)=-\sum_jU(x-y_j)`$. Let $`R=P-iQ`$. This operator is unitary, commutes with translations, and has a symmetric kernel. The trial state is

```math
\Psi(X,Y)=\Phi(Y)\cdot D_Y(X),\qquad D_Y=R^{\otimes M}\,e^{i\sum_iw_Y(x_i)}\,\Phi ,\qquad(3.2)
```

where $`X`$ and $`Y`$ are the positions of the electrons with spin up and down. For fixed $`Y`$, $`D_Y`$ is a normalised Slater determinant with the one-particle density matrix $`G=G_Y=Re^{iw}Pe^{-iw}R^*`$, a projection of rank $`M`$. So $`\Psi`$ is normalised, smooth, and antisymmetric in $`X`$ and in $`Y`$.

Notation for the theorem (all integrals over $`\mathbb R^3`$, with the limits $`P,S`$ from 3.1): $`h_z(y)=U(y-\frac z2)-U(y+\frac z2)`$,

```math
K_{2j}(z)=\tfrac12\iint P(y-y')^2\,\big(h_z(y)-h_z(y')\big)^{2j}\,dy\,dy',\qquad s(q)=1-2\nu S(q)\hat U(q),
```

```math
E_2=\int_q\Big[\nu^2q^2S\hat U^2-2\nu^2\hat vS^2\hat U+2\nu^3\hat vS^3\hat U^2\Big],\qquad J=\frac12\int P(z)^2\,\frac{K_2(z)}{|z|}\,dz,
```

```math
E_3=\nu^2\int_{q_1}\!\int_{q_2}\hat v(q_3)\,s(q_3)\,\hat U(q_1)\,\hat U(q_2)\,\bar\kappa^2,\qquad\bar\kappa=\sum_iS(q_i)-2\max_iS(q_i),\qquad q_3=-q_1-q_2,
```

```math
R_3=\frac{\sqrt2}6\sqrt{\phi_2X_6},\qquad\phi_2=16\nu^2\!\int_0^\infty\!\frac{s^2S^2}{q^2}\,dq,\qquad X_6=\int P^2\Big(15K_2^3+15K_2K_4+\tfrac{45}{13}K_6\Big)dz,
```

```math
M_2=\frac{3\pi}{k_F}\,\frac{\bar c^{\,1/3}(6\pi^2\gamma)^{2/3}}{4\pi^2},\qquad\gamma=\frac14\int P^2\big(3K_2^2+K_4\big)dz,
```

```math
\bar c=\nu\int P^2\,\|h_z\|_1\Big(K_2\|h_z\|_1+\tfrac73\|h_z\|_3^3\Big)dz .
```

**Theorem B.** If $`0\lt s(q)\le1`$ for all $`q>0`$, then

```math
\varepsilon\;\le\;\frac3{10}k_F^2-\frac3{4\pi}k_F+\frac{E_2+J+E_3+R_3}n+M_2 .
```

The first two terms are the energy per electron of the state $`\Phi\otimes\Phi`$ in the limit $`L\to\infty`$. Sections 3.3-3.8 bound the difference of the energies of $`\Psi`$ and $`\Phi\otimes\Phi`$ for finite $`L`$; section 3.10 contains the limit.

### 3.3 Kinetic energy

*Spin up.* $`R`$ commutes with $`\Delta`$, so $`\mathrm{Tr}(-\Delta G)=\mathrm{Tr}\,P(-i\nabla+\nabla w)^2P=\mathrm{Tr}(-\Delta P)+\nu\int|\nabla w|^2`$; the cross term vanishes because the Fermi sea has no current. Since $`\hat w(q)=-\hat U(q)\rho_q`$ for $`q\ne0`$, (3.1) gives the increase $`\frac12\nu\,\mathbb E\int|\nabla w|^2=\frac12\nu^2\sum_qq^2\hat U^2S_L`$.

*Spin down.* $`\Phi`$ is real and $`\|D_Y\|=1`$, so $`\langle D_Y,\nabla_{y_j}D_Y\rangle`$ is imaginary and $`\int|\nabla_{y_j}\Psi|^2=\int|\nabla_{y_j}\Phi|^2+\int\Phi(Y)^2\|\nabla_{y_j}D_Y\|^2dY`$. Here $`\|\nabla_{y_j}D_Y\|^2=\int\big|\sum_i\nabla U(x_i-y_j)\big|^2\Phi(X)^2dX=V^{-1}\sum_qq^2\hat U^2\nu S_L`$, again by (3.1). Summed over $`j`$ and multiplied by 1/2, this is the same increase as for spin up. Together, per volume,

```math
\Delta T/V=\frac1V\sum_q\nu^2q^2S_L\hat U^2 .\qquad(3.3)
```

### 3.4 Potential energy

Let $`D(x)=G(x,x)-\nu`$, let $`\rho^Y=\sum_j\delta_{y_j}`$, and write $`\langle f,\varphi g\rangle=\iint f(x)\varphi(x-x')g(x')`$. The interaction among the down electrons is the same as in $`\Phi\otimes\Phi`$ because $`\int|\Psi|^2dX=\Phi(Y)^2`$. For the up electrons Wick's theorem gives $`\frac12\iint\varphi\,[G(x,x)G(x',x')-|G(x,x')|^2]`$. Since $`\varphi`$ has mean value zero, the change of the potential energy is

```math
\Delta W=\mathbb E\Big\{\langle\rho^Y,\varphi D\rangle+\tfrac12\langle D,\varphi D\rangle\Big\}-\tfrac12\,\mathbb E\iint\varphi(x-x')\big(|G(x,x')|^2-P(x-x')^2\big)\,dx\,dx'.\qquad(3.4)
```

*Exchange term.* $`|G|^2-P^2=2P\,\mathrm{Re}(G-P)+|G-P|^2`$. Because of $`\varphi\ge-C/L`$ the second part contributes at most $`CM/L=o(V)`$. The first part is $`-\mathrm{Re}\,\mathrm{Tr}\,T_\varphi(G-P)`$, where $`T_\varphi`$ is the translation-invariant operator with kernel $`\varphi P`$. It commutes with $`R`$, so $`G-P`$ can be replaced by $`e^{iw}Pe^{-iw}-P`$, which has the kernel $`P(x-x')(e^{iX}-1)`$ with

```math
X=X(x,x')=w(x)-w(x').
```

The result is $`\iint\varphi P^2(1-\cos X)\le\frac12\iint\varphi P^2X^2+o(V)`$. By Lemma 1 below $`\mathbb E X^2=K_2(x-x')`$, where $`K_{2j}`$ is defined on the torus as in 3.2. So the exchange term is at most $`V(J+o(1))`$.

### 3.5 The density of the up electrons

Let $`K=e^{iw}Pe^{-iw}-P`$, a hermitian operator with kernel $`P(x-x')(e^{iX}-1)`$, which vanishes for $`x=x'`$. We have $`G-P=RKR^*=PKP+QKQ+iPKQ-iQKP`$. As the diagonal of $`K`$ vanishes, $`PKP+QKQ`$ has the same diagonal as $`-PKQ-QKP`$. So for every real function $`\psi`$

```math
\int\psi D=-2\,\mathrm{Re}\big[(1+i)\,\mathrm{Tr}(P\psi QKP)\big].\qquad(3.5)
```

Expand $`e^{iX}-1=iX-\frac12X^2+r_3(X)`$ with $`|r_3(X)|\le|X|^3/6`$. Accordingly $`K=K^{(1)}+K^{(2)}+K^{(3)}`$. The first part is $`K^{(1)}=i(wP-Pw)`$, $`QK^{(1)}P=iQwP`$. The number $`\mathrm{Tr}(P\psi QwP)`$ is real, because all kernels are real. So the part of $`D`$ of first order is $`\ell`$ with $`\int\psi\ell=2\,\mathrm{Tr}(P\psi QwP)`$, that is

```math
\hat\ell(q)=2\nu S_L(q)\hat w(q)=-2\nu S_L(q)\hat U(q)\rho_q .\qquad(3.6)
```

Let $`D=\ell+m`$ and $`\psi=\varphi*(\rho^Y+\ell)`$, so $`\hat\psi(q)=\hat v(q)s_L(q)\rho_q`$ with $`s_L=1-2\nu S_L\hat U`$. The first expectation value in (3.4) is

```math
\mathbb E\Big\{\langle\rho^Y,\varphi\ell\rangle+\tfrac12\langle\ell,\varphi\ell\rangle\Big\}+\mathbb E\int\psi m+\tfrac12\,\mathbb E\langle m,\varphi m\rangle .\qquad(3.7)
```

By (3.1) and (3.6) the first part is $`\sum_q\big[-2\nu^2\hat vS_L^2\hat U+2\nu^3\hat vS_L^3\hat U^2\big]`$. Together with (3.3) this gives $`V(E_2+o(1))`$.

### 3.6 Second order in $`w`$

In $`\int\psi m`$ the part of $`K^{(2)}`$, with kernel $`-\frac12PX^2`$, contributes $`\mathrm{Tr}(P\psi Q\,(w^2P-2wPw+Pw^2)P)=\mathrm{Tr}(P\psi Qw^2P)-2\mathrm{Tr}(P\psi QwPwP)`$. Insert the Fourier series of $`\psi`$ and $`w`$ and count the occupied momenta. The contribution is

```math
\frac1{V^3}\sum_{q_1+q_2+q_3=0}\hat v(q_3)s_L(q_3)\hat U(q_1)\hat U(q_2)\;\mathbb E[\rho_{q_1}\rho_{q_2}\rho_{q_3}]\;\mathcal N,
```

```math
\mathcal N=\sum_{k\in B,\;k+q_1+q_2\notin B}\big(1-1_B(k+q_1)-1_B(k+q_2)\big).
```

Let $`o_i=\#\{k\in B:k+q_i\in B\}=M(1-S_L(q_i))`$, and let $`t`$ be the number of $`k\in B`$ with $`k+q_1\in B`$ and $`k+q_1+q_2\in B`$. The reflection $`k\to-k-q_1-q_2`$ shows that $`q_2`$ instead of $`q_1`$ gives the same number. So $`\mathcal N=(M-o_3)-(o_1-t)-(o_2-t)`$. The third moment of the determinantal process is $`\mathbb E[\rho_{q_1}\rho_{q_2}\rho_{q_3}]=M-o_1-o_2-o_3+2t`$ (terms with coinciding points give $`M-\sum o_i`$, the two cyclic products of three kernels in the three-point density give $`2t`$, all other terms integrate to 0). This is the same number. Therefore the sum contains $`\mathcal N^2`$ with nonnegative coefficients.

For every labelling $`\{a,b,c\}=\{1,2,3\}`$ we have $`t\le o_c`$ and $`t\ge o_a+o_b-M`$. With $`\mathcal N=M(S_1+S_2+S_3-2)+2t`$, $`S_i=S_L(q_i)`$, this gives $`-M(S_a+S_b-S_c)\le\mathcal N\le M(S_a+S_b-S_c)`$, so

```math
|\mathcal N|\le M\big(S_1+S_2+S_3-2\max_iS_i\big).\qquad(3.8)
```

As $`M=\nu V`$, the contribution of $`K^{(2)}`$ to $`\mathbb E\int\psi m`$ is at most $`V(E_3+o(1))`$.

### 3.7 Third and higher orders in $`w`$

With Hilbert-Schmidt norms the contribution of $`K^{(3)}`$ to (3.5) is at most $`2\sqrt2\,\|P\psi Q\|\,\|QK^{(3)}P\|`$. Here $`\|P\psi Q\|^2=V^{-2}\sum_q|\hat\psi(q)|^2MS_L(q)`$, whose expectation value is

```math
\sum_q\nu^2\hat v^2s_L^2S_L^2=V\Big(\int_q\nu^2\hat v^2s^2S^2+o(1)\Big)=V\Big(8\nu^2\int_0^\infty\frac{s^2S^2}{q^2}dq+o(1)\Big)=V\Big(\frac{\phi_2}2+o(1)\Big).
```

$`K^{(3)}`$ is hermitian, so $`\|QK^{(3)}P\|^2\le\frac12\|K^{(3)}\|^2\le\frac1{72}\iint P^2X^6`$. By Lemma 1 and the Cauchy-Schwarz inequality for $`\mathbb E`$ the contribution is at most $`2\sqrt2\,V\sqrt{\phi_2X_6/144}+o(V)=V(R_3+o(1))`$.

### 3.8 The term $`\frac12\mathbb E\langle m,\varphi m\rangle`$

$`K^{(2)}+K^{(3)}=K_e+iK_o`$ with the real kernels $`K_e=P\,(\cos X-1)`$ (symmetric) and $`K_o=P\,(\sin X-X)`$ (antisymmetric). By (3.5) $`\int\psi m=-2\mathrm{Tr}(P\psi Q(K_e-K_o)P)`$ for real and hence for complex $`\psi`$. With $`|k\rangle=V^{-1/2}e^{ik\cdot x}`$

```math
\hat m(q)=-2\!\!\sum_{k\in B,\,k+q\notin B}\!\!\langle k+q|K_e-K_o|k\rangle,
```

```math
|\hat m(q)|^2\le4MS_L(q)\sum_{k\in\Lambda^*}\big|\langle k+q|K_e+iK_o|k\rangle\big|^2 .\qquad(3.9)
```

Here we have replaced $`-K_o`$ by $`iK_o`$: transposition gives $`\langle k+q|K_e|k\rangle=\langle-k|K_e|-k-q\rangle`$ and $`\langle k+q|K_o|k\rangle=-\langle-k|K_o|-k-q\rangle`$, so the mixed terms of the two operators cancel in the sum over all $`k`$, for either choice of the factor.

The kernel of $`K_e+iK_o`$ is $`P(x-x')\,r_2(X)`$ with $`r_2(\theta)=e^{i\theta}-1-i\theta`$. Let $`F_z(x)=r_2(w(x)-w(x-z))`$. Parseval's identity in $`k`$ gives $`\sum_k|\langle k+q|K_e+iK_o|k\rangle|^2=V^{-1}\int P(z)^2|\hat F_z(q)|^2dz`$. With $`c(q)=V^{-1}\int P(z)^2\,\mathbb E|\hat F_z(q)|^2dz`$ we get $`\mathbb E|\hat m(q)|^2\le4V\nu S_L(q)c(q)`$ and

```math
\tfrac12\,\mathbb E\langle m,\varphi m\rangle=\frac1{2V}\sum_{q\ne0}\hat v(q)\,\mathbb E|\hat m(q)|^2\le n\sum_{q\ne0}\hat v(q)S_L(q)\,c(q).
```

*(i)* Since $`|r_2(\theta)|\le\theta^2/2`$, Lemma 1 gives $`V^{-1}\sum_qc(q)=\int P(z)^2\,\mathbb E|F_z(0)|^2dz\le\frac14\int P^2\,\mathbb E X^4\le\gamma+o(1)`$.

*(ii)* $`c(q)\le\bar c+o(1)`$ for all $`q\ne0`$. To prove this, fix $`z`$, let $`h=h_z`$, and $`X_Y(x)=w_Y(x)-w_Y(x-z)=\sum_jh_j(x)`$ with $`h_j(x)=h(x-\frac z2-y_j)`$. By translation invariance $`\mathbb E\hat F_z(q)=0`$. We apply Lemma 2 to the real and to the imaginary part of $`\hat F_z(q)`$:

```math
\mathbb E|\hat F_z(q)|^2\le\mathbb E\sum_j\Big(\int\big|r_2(X_Y)-r_2(X_Y-h_j)\big|\,dx\Big)^2 .
```

$`|r_2'(\theta)|=|e^{i\theta}-1|\le|\theta|`$ implies $`|r_2(X)-r_2(X-h_j)|\le|h_j|\int_0^1|X-\tau h_j|d\tau\le|h_j|\,(X^2-Xh_j+\frac13h_j^2)^{1/2}`$. By the Cauchy-Schwarz inequality with the weight $`|h_j|`$ the square of the integral is at most $`\|h\|_1\int|h_j|(X^2-Xh_j+\frac13h_j^2)dx`$. Write $`X=X'+h_j`$, where $`X'`$ comes from the points other than $`y_j`$. Then $`X^2-Xh_j+\frac13h_j^2=X'^2+X'h_j+\frac13h_j^2`$. Now condition on $`y_j=y`$. By Lemma 3 (and $`\int h=0`$) the conditional mean value of $`X'(x)`$ is $`-a`$ and its variance is at most $`K_2(z)+b-a^2`$, where

```math
a=\frac1\nu\int P(y'-y)^2\,h\big(x-\tfrac z2-y'\big)dy',\qquad b=\frac1\nu\int P(y'-y)^2\,h\big(x-\tfrac z2-y'\big)^2dy'.
```

So the conditional expectation of the bracket is at most $`K_2+b-ah_j+\frac13h_j^2`$. $`P^2/\nu`$ is a probability density, so the inequalities of Hölder and Young give $`\int|h_j|\,b\,dx\le\|h\|_3^3`$ and $`\int h_j^2|a|\,dx\le\|h\|_3^3`$. There are $`M=\nu V`$ points; altogether $`\mathbb E|\hat F_z(q)|^2\le V\nu\|h\|_1\big(K_2\|h\|_1+\frac73\|h\|_3^3\big)`$, and (ii) follows.

$`S(q)\le3q/(4k_F)`$ gives $`\hat vS\le3\pi/(k_Fq)`$. Under the constraints (i) and (ii) the integral $`\int_qc(q)/q`$ is largest if $`c=\bar c`$ on a ball $`|q|\lt Q_0`$ and 0 outside, with $`\bar cQ_0^3/(6\pi^2)=\gamma`$; its value is then $`\bar cQ_0^2/(4\pi^2)`$. So $`\frac12\mathbb E\langle m,\varphi m\rangle\le N(M_2+o(1))`$.

### 3.9 Three lemmas

Let $`\Pi`$ be an orthogonal projection of finite rank $`r`$ in $`L^2(\Lambda)`$ with a continuous kernel. The projection process of $`\Pi`$ consists of $`r`$ points with the symmetric density $`\det[\Pi(y_i,y_j)]/r!`$, which is the square of the modulus of a Slater determinant.

**Lemma 1.** Let $`h`$ be real and bounded, $`X=\sum_jh(y_j)`$, and $`K_{2j}=\frac12\iint|\Pi(y,y')|^2(h(y)-h(y'))^{2j}`$. If $`\mathbb EX=\mathbb EX^3=0`$, then

```math
\mathbb EX^2=K_2,\qquad\mathbb EX^4\le3K_2^2+K_4,\qquad\mathbb EX^6\le15K_2^3+15K_2K_4+\tfrac{45}{13}K_6 .
```

It is applied to $`\Pi=P`$ and $`X=w(x)-w(x-z)=\sum_jh_z(x-\frac z2-y_j)`$. Here $`\int h_z=0`$, and the law of $`X`$ is symmetric, because $`h_z`$ is odd and the process is invariant under the reflection at the point $`x-\frac z2`$. So the odd moments vanish.

*Proof.* The density multiplied by $`e^{\theta X}`$ and normalised belongs again to a projection process, namely of the projection $`P_\theta`$ onto $`e^{\theta h/2}\mathrm{Ran}\,\Pi`$. So $`\kappa(\theta)=\log\mathbb Ee^{\theta X}`$ has the derivative $`\kappa'=\mathrm{Tr}\,hP_\theta`$. Let $`Q_\theta=1-P_\theta`$, $`Y=Q_\theta hP_\theta`$ and $`\mathcal LZ=(Q_\theta hQ_\theta)Z-Z(P_\theta hP_\theta)`$. Then $`dP_\theta/d\theta=\frac12(Y+Y^*)`$. In the frame that moves with $`P_\theta`$ (generated by $`\frac12(Y-Y^*)`$) the blocks of $`h`$ have the derivatives

```math
(P_\theta hP_\theta)'=Y^*Y,\qquad(Q_\theta hQ_\theta)'=-YY^*,\qquad Y'=\tfrac12\mathcal LY .
```

Let $`A=\mathcal LY`$, $`B=\mathcal LA`$, $`C=YY^*Y`$ and $`T_r=\mathrm{Tr}(Y^*Y)^r`$. Then $`A'=\frac12B-2C`$, and with the scalar product $`\langle Z,Z'\rangle=\mathrm{Tr}Z^*Z'`$ successive differentiation gives

```math
\kappa''=\|Y\|^2,\qquad\kappa'''=\langle Y,A\rangle,\qquad\kappa^{(4)}=\|A\|^2-2T_2,\qquad\kappa^{(5)}=\langle A,B\rangle-8\,\mathrm{Re}\langle C,A\rangle,
```

```math
\kappa^{(6)}=\|B\|^2-8\,\mathrm{Re}\langle C,B\rangle+16T_3-5\big(\|Y^*A\|^2+\|AY^*\|^2\big)-4\,\mathrm{Re}\,\mathrm{Tr}(Y^*AY^*A)\;\le\;\|B-4C\|^2 .
```

The inequality uses $`|\mathrm{Tr}(Y^*AY^*A)|\le\frac12(\|Y^*A\|^2+\|AY^*\|^2)`$ and $`\|C\|^2=T_3`$. On the other hand $`K_{2j}=\frac12\|\mathrm{ad}_h^j\Pi\|^2`$ with $`\mathrm{ad}_h\Pi=h\Pi-\Pi h`$. At $`\theta=0`$: $`\mathrm{ad}_h\Pi=Y-Y^*`$; $`\mathrm{ad}^2_h\Pi`$ has the diagonal blocks $`2Y^*Y`$, $`-2YY^*`$ and the off-diagonal blocks $`A,A^*`$; and $`Q\,(\mathrm{ad}_h^3\Pi)\,P=B+4C=:W`$. Hence $`K_2=\|Y\|^2`$, $`K_4=4T_2+\|A\|^2`$ and $`K_6\ge\|W\|^2`$. This gives $`\kappa^{(4)}=K_4-6T_2`$ and, with $`T_3\le K_2T_2`$,

```math
\kappa^{(6)}\le\|W-8C\|^2\le\big(1+\tfrac{32}{13}\big)\|W\|^2+\big(1+\tfrac{13}{32}\big)64\,T_3\le\tfrac{45}{13}K_6+90K_2T_2 .
```

For $`\mathbb EX=\mathbb EX^3=0`$ we have $`\mathbb EX^4=3K_2^2+\kappa^{(4)}`$ and $`\mathbb EX^6=15K_2^3+15K_2\kappa^{(4)}+\kappa^{(6)}`$, where $`\kappa^{(4)},\kappa^{(6)}`$ are taken at $`\theta=0`$. The terms $`\pm90K_2T_2`$ cancel. ∎

**Lemma 2.** Let $`F`$ be a bounded real function of finite configurations. For the projection process of $`\Pi`$

```math
\mathrm{Var}\,F\le\mathbb E\sum_j\big(F(Y)-F(Y\setminus y_j)\big)^2 .
```

*Proof.* Let $`\mathcal E(F)=\mathbb E\sum_j\mathrm{Var}(F\,|\,Y\setminus y_j)`$. A variance is at most the second moment about any number, so $`\mathcal E(F)`$ is at most the right-hand side. We prove $`\mathrm{Var}F\le\mathcal E(F)`$ by induction in $`r`$; for $`r=1`$ it is an equality. Let $`r\ge2`$. We have $`\mathrm{Var}F=\mathbb E\,\mathrm{Var}(F|y_1)+\mathrm{Var}\,\mathbb E(F|y_1)`$. Given $`y_1`$, the other points form a projection process of rank $`r-1`$ (Lemma 3), so by induction and symmetry $`\mathbb E\,\mathrm{Var}(F|y_1)\le\mathbb E\sum_{j\ge2}\mathrm{Var}(F|Y\setminus y_j)=\frac{r-1}r\mathcal E(F)`$. For the second term consider functions $`g`$ with $`\mathbb Eg(y_1)=0`$ and the map $`g\mapsto\bar g=\frac1r\sum_jg(y_j)`$. It is the adjoint of $`F\mapsto\mathbb E(F|y_1)`$ on symmetric functions, and

```math
\mathbb E\bar g^2=\frac1{r^2}\Big(r\,\mathbb Eg(y_1)^2-\iint g(y)g(y')|\Pi(y,y')|^2dy\,dy'\Big)\le\frac1r\,\mathbb Eg(y_1)^2,
```

because $`|\Pi(y,y')|^2`$ is a positive definite kernel (Schur). So $`\mathrm{Var}\,\mathbb E(F|y_1)\le\frac1r\mathrm{Var}F`$. Both estimates together give $`\frac{r-1}r\mathrm{Var}F\le\frac{r-1}r\mathcal E(F)`$. ∎

**Lemma 3.** Given that one point is at $`y`$, the other points form the projection process of $`\Pi_y(x,x')=\Pi(x,x')-\Pi(x,y)\Pi(y,x')/\Pi(y,y)`$, which has rank $`r-1`$. Under this law $`X'=\sum h(y_j)`$ (without the point $`y`$) has the mean value $`\int h(x)\Pi_y(x,x)dx`$ and the variance

```math
\mathrm{Var}_yX'\le K_2+b-a^2,\qquad a=\int h\,\frac{|\Pi(\cdot,y)|^2}{\Pi(y,y)},\qquad b=\int h^2\,\frac{|\Pi(\cdot,y)|^2}{\Pi(y,y)} .
```

*Proof.* The first statement is the formula for the determinant with Schur's complement. Let $`e=\Pi(\cdot,y)/\Pi(y,y)^{1/2}`$, a unit vector in the range of $`\Pi`$; $`\Pi_y=\Pi-|e\rangle\langle e|`$. The variance of a linear statistic is $`\|(1-\Pi_y)h\Pi_y\|^2=\|(1-\Pi)h\Pi_y\|^2+\|\Pi_yhe\|^2\le\|(1-\Pi)h\Pi\|^2+\|he\|^2-\langle e,he\rangle^2`$. ∎

### 3.10 The limit

All sums over $`q`$ converge to the corresponding integrals: $`S_L\to S`$, $`S_L\le C|q|`$, $`\hat U`$ decays like a Gaussian, and the terms without $`\hat U`$ are $`\hat v^2s_L^2S_L^2\le C\min(q^{-2},q^{-4})`$ and, in 3.8, $`\hat vS_Lc\le C|q|^{-1}c(q)`$ with bounded $`c(q)`$ and bounded $`V^{-1}\sum_qc(q)`$. The integrals over $`z`$ have the form $`\int_\Lambda P_L(z)^2g_L(z)dz`$, where $`P_L\to P`$ and $`g_L\to g`$ locally uniformly (for $`J`$: outside a neighbourhood of 0, where $`\varphi K_2\le C`$), $`0\le g_L\le C`$ and $`\int P_L^2=\nu=\int P^2`$. So the upper limit is at most $`\int_{|z|\lt Z}P^2g+C\big(\nu-\int_{|z|\lt Z}P^2\big)`$ for every $`Z`$, and this tends to $`\int P^2g`$ for $`Z\to\infty`$. This proves Theorem B. ∎

## 4. Numerical evaluation

### 4.1 Rounding

Double precision has the unit roundoff $`u=2^{-53}`$. The program assumes that NumPy's `exp` has a relative error and `sin`, `cos` have an absolute error below 1e-14 on the ranges used, and it checks this against mpmath at 4800 points (the actual errors are about 1e-16). The relative error of a single term, including that of the arguments and weights, is then below $`10^{-10}`$, and every term takes part in fewer than $`10^5`$ successive additions. So the rounding error of a sum is less than $`2\cdot10^{-10}`$ times the sum of the absolute values of its terms. The program widens every sum in the unfavourable direction by $`10^{-9}`$ times this sum or a larger number. In (2.2) the differences $`\Delta_i`$ can be small compared with $`\Phi_i`$; there the maximum of $`\Phi_i`$ is used instead of $`\Delta_i`$. Functions like erf, erfc and the nodes of the Gauss rules are computed by mpmath with 40 digits.

### 4.2 Gauss rule

Let $`f`$ be analytic and $`|f|\le M`$ in the ellipse with foci $`\pm1`$ and semi-axes $`\frac12(\rho\pm\rho^{-1})`$. Then the $`n`$-point rule on $`[-1,1]`$, $`n\ge2`$, has an error of at most

```math
\frac{64}{15}\,\frac{M\rho^{-2n}}{1-\rho^{-2}} .
```

*Proof.* The Chebyshev coefficients of $`f`$ satisfy $`|a_k|\le2M\rho^{-k}`$. The rule is exact for degrees below $`2n`$; it has positive weights with sum 2 and is exact for odd functions. For even $`k\ge2n\ge4`$ the integral of $`T_k`$ is $`-2/(k^2-1)`$ and the rule gives at most 2 in modulus. So the error is at most $`\sum2M\rho^{-k}(2+\frac2{15})`$, summed over even $`k\ge2n`$. ∎ `legendre()` computes nodes and weights with 40 digits and verifies what the proof uses: positive weights, and exactness for all Legendre polynomials of degree below $`2n`$ up to 1e-30.

### 4.3 Theorem A

All shell edges (the points where $`f,g,h,e`$ change their slope, among them the thresholds) and all points where $`\beta`$ jumps are multiples of $`8d`$, $`d=0.0024989`$. The integral $`I(s)`$ in (2.2) is computed at points $`s=id`$ with three Gauss points in every interval $`[jd,(j+1)d]`$. On such an interval $`\kappa(s,t)`$ is linear in $`t`$, and $`\Phi_2(s+t)`$, $`\Phi_2(|s-t|)`$ are quadratic, so $`t\kappa^2\Delta_2`$ is a polynomial of degree 5 and is integrated exactly. $`\Phi_1'`$ is a Gaussian there; the error formula $`d^7\max|f^{(6)}|/2016000`$ and Markov's inequality for the quadratic factor $`t\kappa`$ show that the relative error is below 1e-15, which is covered by 4.1. The same holds for the table of $`\Phi_1`$. The integrals in (2.1) and of $`C_h`$ are exact. All $`f_\alpha,e_\alpha`$ of the stored data are multiplied by one factor so that (2.1) holds with a reserve, and the program checks this.

*Between the nodes.* Let $`Y(s)=s(\mu-\lambda(s))`$ on a shell (between two neighbouring edges). For $`t`$ in the same shell $`\kappa`$ vanishes; for all other $`t`$ it is linear in $`s`$. Denote by $`\kappa'`$ the derivative in $`s`$, by $`m_i`$ and $`V_i`$ the maximum and the total variation of $`\psi_i=\Phi_i'`$ on $`[0,\infty)`$, and by $`\Phi_i^{\max}`$ the maximum of $`\Phi_i`$. The integral $`I(s)`$ in (2.2) has a Lipschitz continuous derivative and

```math
|I''|\le4m_1\!\int\!t|\kappa'|dt+2V_1\sup_t(t\kappa)+2\Phi_2^{\max}\!\int\!t\kappa'^2dt+8m_2\!\int\!t\kappa|\kappa'|dt+2V_2\sup_t(t\kappa^2)
```

almost everywhere. This follows from $`|\partial_s\Delta_i|\le2m_i`$ and from $`\int|\psi_i(x+\delta)-\psi_i(x)|dx\le V_i|\delta|`$; the factor 2 in front of $`V_i`$ appears because $`s+t`$ and $`|s-t|`$ together cover every point of $`[0,\infty)`$ at most twice. Further $`(sC_g)''\ge-4\sum g|g'|`$ and $`(sC_h)''\le4\sum h|h'|+2s\sum h'^2`$. So $`Y''\ge-M`$ on the shell with

```math
M=3s_{\max}+\frac{\sup|I''|}{4\pi^2}+4\max\sum_\alpha g_\alpha|g_\alpha'|+4\max\sum_\alpha h_\alpha|h_\alpha'|+2s_{\max}\sum_\alpha h_\alpha'^2 .
```

$`\kappa`$ is linear in $`s`$ and in $`t`$ on a pair of shells, so the maxima are attained at the corners, and $`|\kappa'|`$ is at most the linear interpolation of its values at the ends of the $`t`$-shell; the remaining integrals are exact. Since $`Y+Ms^2/2`$ is convex, $`Y`$ is at most the linear interpolation of its values at two neighbouring nodes of distance $`\delta`$ plus $`M\delta^2/8`$. The program adds $`M\delta^2/8`$ to the nodal values, takes positive parts and integrates the linear interpolation exactly: $`\int_k(\mu-\lambda)_+=\frac1{2\pi^2}\int sY_+ds`$. At the ends of the shells the one-sided limits are used. ($`\delta=d`$ for $`s<2.6`$, $`4d`$ up to 6 and $`8d`$ beyond.)

### 4.4 Closed form of $`K_{2j}`$

$`P^2`$ has the Fourier transform $`\nu(1-S)`$, which vanishes beyond $`2k_F`$. Hence, with $`I[f,g]=\iint P(y-y')^2f(y)g(y')=\int_q\nu(1-S)\hat f\bar{\hat g}`$,

```math
K_2=\nu\!\int\!h^2-I[h,h],\quad K_4=\nu\!\int\!h^4-4I[h^3,h]+3I[h^2,h^2],
```

```math
K_6=\nu\!\int\!h^6-6I[h^5,h]+15I[h^4,h^2]-10I[h^3,h^3].
```

Every power of $`h_z`$ is a sum of Gaussians $`c\,e^{-A|y-\delta z|^2-Kz^2}`$. The average of $`\hat f\bar{\hat g}`$ over the directions of $`q`$ is a sum of terms $`e^{-\beta q^2-Kz^2}\sin(q\delta z)/(q\delta z)`$. The integrals over $`q\in[0,2k_F]`$ are computed by the Gauss rule with 100 points; the error is bounded by 4.2 with $`|e^{-\beta q^2}|\le e^{\beta b^2}`$, $`|\sin(q\delta z)/(q\delta z)|\le e^{b\delta z}`$ for $`|\mathrm{Im}\,q|\le b`$, and the best of four values of $`\rho`$. The norm $`\|h_z\|_1=2\sum_ic_i(\pi/a_i)^{3/2}\mathrm{erf}(\sqrt{a_i}\,z/2)`$ is exact, and $`\|h_z\|_3^3\le(\int h^2\int h^4)^{1/2}\le\frac12(\tau\int h^2+\tau^{-1}\int h^4)`$ with $`\tau=0.2`$. The other integrals over $`q`$ ($`E_2`$, $`\phi_2`$ and those in 4.6) are computed by the Gauss rule on $`[0,2k_F]`$, where $`S`$ is a polynomial, with one crude majorant for all of them, and in closed form beyond $`2k_F`$, where $`S=1`$ (in $`\phi_2`$ with $`s\le1`$).

### 4.5 Integrals over $`z\lt Z_1=60`$

The Gauss rule with 36 points is used on 30 intervals of length 2, with $`\rho=4`$. The integrands are entire functions of $`z`$. In the ellipses $`|\mathrm{Im}\,z|\le b=1.875`$ and $`|z|\le R=Z_1+2.125`$; there $`|P|\le\nu e^{k_Fb}`$, $`|h_z|`$ is at most a sum of two shifted copies of $`\sum_i\hat c_ie^{-a_i|y|^2}`$ with $`\hat c_i=c_ie^{a_ib^2/4}`$, and therefore

```math
|K_{2j}|\le2^{2j-1}\nu\int|h_z|^{2j}\le2^{2j-1}\nu H^{2j-1}H_1,\qquad H=2\sum_i\hat c_i,\quad H_1=2\sum_i\hat c_i(\pi/a_i)^{3/2} .
```

Similarly $`|\mathrm{erf}(\zeta)|\le\frac2{\sqrt\pi}|\zeta|e^{(\mathrm{Im}\,\zeta)^2}`$. The resulting errors are below 1e-10.

### 4.6 Integrals over $`z>Z_1`$

The remaining mass $`\int_{|z|>Z_1}P^2=\nu-\int_{|z|\lt Z_1}P^2`$ is multiplied by upper bounds of the other factors. From $`K_2(z)=2\nu\int_qS\hat U^2\big(1-\frac{\sin qz}{qz}\big)`$ and one integration by parts,

```math
K_2(z)\le2\nu\int_qS\hat U^2+\frac{\nu}{\pi^2z^2}\,\mathrm{TV},\qquad\mathrm{TV}=2\int_0^\infty(qS)'\,\hat U^2dq ,
```

where TV bounds the total variation of $`qS\hat U^2`$, as $`qS`$ increases and $`\hat U^2`$ decreases. For $`j=2,3`$ write $`h_z=U_1-U_2`$ and expand $`(h_z(y)-h_z(y'))^{2j}`$ in powers of $`U_i(y)-U_i(y')`$, which are bounded by $`U(0)`$ in modulus:

```math
K_{2j}[h_z]\le2K_{2j}[U]+(2^{2j}-2)\,U(0)^{2j-2}\Big(\nu\!\int\!U_1U_2+\iint P(y-y')^2U_1(y)U_2(y')\Big).
```

Let $`\Omega(x)=\int U(y)U(y-x)dy`$, a decreasing function of $`|x|`$. The first integral is $`\Omega(z)`$. The second one is at most $`\nu\,\Omega(z/2)+\sup_{|y|>z/2}P(y)^2\,(\int U)^2`$ with $`|P(y)|\le\frac{k_F^3}{2\pi^2}\frac{1+x}{x^3}`$, $`x=k_F|y|`$. Finally $`\|h_z\|_1\le2\int U`$ and $`\|h_z\|_3^3\le2\int U^3`$.

### 4.7 The term $`E_3`$

In the variables $`q_1,q_2,q_3`$ (lengths of the sides of a triangle)

```math
E_3=\frac{\nu^2}{2\pi^3}\int\!\!\int q_1\hat U(q_1)\,q_2\hat U(q_2)\int_{|q_1-q_2|}^{q_1+q_2}\frac{s(q_3)}{q_3}\,\bar\kappa^2\,dq_3\,dq_1dq_2 .
```

$`S`$ is increasing and concave with $`S(0)=0`$, so all three numbers $`S_a+S_b-S_c`$ are nonnegative for a triangle, and $`\bar\kappa`$ is the smallest one. The $`(q_1,q_2)`$-plane is divided into cells of side $`2k_F/768`$. For $`q_1\in[x_i,x_{i+1}]`$ and $`q_2\in[x_j,x_{j+1}]`$, $`j\ge i`$, the bounds $`\bar\kappa\le S(q_3)+\min(0,S(x_{i+1})-S(x_j))`$ for $`q_3\le x_{j+1}`$ and $`\bar\kappa\le S(x_{i+1})+S(x_{j+1})-S(q_3)`$ for $`q_3>x_{j+1}`$ are used, on the largest range of $`q_3`$ that occurs in the cell. This leads to differences of the functions $`\int(s/q)S^kdq`$, $`k=0,1,2`$, which are computed by a 6-point Gauss rule in every cell; their errors (below 1e-9) are covered by the term 1e-7 in the program. The integrals of $`q\hat U`$ over the cells are elementary. If one of $`q_1,q_2`$ is larger than $`Q=2800`$ cells, $`\bar\kappa^2\le S_1S_3\le3q_3/(4k_F)`$ is used; this part is at most $`\frac{\nu^2}{2\pi^3}\frac3{k_F}\int_0^\infty q^2\hat Udq\int_Q^\infty q\hat Udq`$ and negligible.

## 5. Values and checks

Theorem A, with $`a=0.475`$, $`\mu=1.1794`$, 73 thresholds, 120 shells and $`T=17.63`$:

| term | value |
|---|---|
| $`\mu`$ | 1.179400 |
| $`-(2/n)\int_k(\mu-\lambda)_+`$ | -0.001712 |
| $`-(2/n)\int_kC_h`$ | -0.630335 |
| $`-3a^2/8`$ | -0.084609 |
| lower bound | 0.462744 |

Theorem B, with $`U(r)=\sum_ic_ie^{-r^2/(2b_i^2)}`$, $`c=(0.0786,0.1397,0.0979,0.0399)`$, $`b=(0.2491,0.6114,1.3486,3.1915)`$:

| term | value |
|---|---|
| Hartree-Fock | 0.646785 |
| $`E_2/n`$ | -0.037461 |
| $`J/n`$ | 0.001828 |
| $`E_3/n`$ | 0.001676 |
| $`R_3/n`$ | 0.002112 |
| $`M_2`$ | 0.001246 |
| upper bound | 0.616187 |

The following tests were made with separate programs. They are not part of the proof.

* The inequality (2.5) summed over $`q`$ with (2.6) was tested as an operator inequality by diagonalisation in a Fock space of 1024 dimensions with random data.
* $`\lambda(s)`$ was computed at more than 700 random points by another program (other quadrature, erf instead of the table of $`\Phi_1`$). At the nodes the values agree to 1e-7, the size of the rounding allowance; between the nodes the interpolated bound was never violated.
* Random finite projection processes were enumerated completely: 4000 for Lemma 1, 300 for Lemmas 2 and 3, 200 for the identity (3.5) and the expansion in 3.5-3.7. The formulas for $`\kappa'',\dots,\kappa^{(6)}`$ agree with numerical derivatives to 1e-14. The bound (3.8) and the equality of $`\mathcal N`$ and the third moment were tested on momentum lattices with 7 to 123 occupied points.
* The closed forms of $`K_2,K_4,K_6`$ were compared with a direct evaluation on a grid in real space, $`E_2`$ and $`E_3`$ with other quadratures (Monte Carlo for $`E_3/n`$: 0.00165).
* The energy of the trial state was simulated for N = 66, 114 and 162. The energies per electron relative to $`\Phi\otimes\Phi`$ are -0.0292, -0.0327 and -0.0302; the values of $`E_2/n`$ for the same finite systems are -0.0302, -0.0338 and -0.0314. All other terms are smaller than their bounds in the table (for example, $`\frac12\mathbb E\langle m,\varphi m\rangle`$ is below 1e-5 per electron).

Where the gap comes from: the generally accepted value of $`\varepsilon`$ is near 0.587. The upper bound contains about half of the correlation energy (only correlations of opposite spins). The lower bound loses most in dropping $`v_2`$ (up to 0.085) and in the estimate (2.6).

## 6. Sources and tools

The proofs above are self-contained apart from standard facts. The certificate and the parameters of $`U`$ were found by numerical optimisation (gradient method and simplex method). Background: E. H. Lieb and H. Narnhofer, J. Stat. Phys. 12, 291 (1975) (thermodynamic limit, elementary bound); J. B. Hough, M. Krishnapur, Y. Peres, B. Virág, Probab. Surveys 3, 206 (2006) (determinantal processes); L. N. Trefethen, SIAM Rev. 50, 67 (2008) (Gauss quadrature). No code of other contributors was used. Prepared with Claude Code (model claude-opus-5-6).
