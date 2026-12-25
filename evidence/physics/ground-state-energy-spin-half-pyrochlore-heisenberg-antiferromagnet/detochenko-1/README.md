# Spin-1/2 pyrochlore Heisenberg antiferromagnet: $`e_0 \ge -0.51624`$

`run.py` proves, for the ground-state energy per site of $`H=\sum_{\langle ij\rangle}\vec S_i\cdot\vec S_j`$ on the pyrochlore lattice,

```math
-0.51623660\;\le\; e_0\;\le\;-\tfrac38 .
```

The lower end is the new result. The upper end is the elementary one from the problem statement.

| lower end | how | where |
|---|---|---|
| $`-0.5415476`$ | reference value of the task | problem page |
| $`-0.5303575887`$ | clusters of 16 and 18 spins that exchange an operator | #300513 |
| $`-0.5303575149`$ | the same, smaller rounding losses | #333166 |
| $`-0.51623660`$ | correlation functions at all momenta, no cluster is diagonalised | this work |

Numerical (not rigorous) estimates are near $`-0.4917`$, so the distance to them shrinks from $`0.0387`$ to about $`0.0246`$.

## 1. Idea

The earlier lower ends split the Hamiltonian into finite clusters and diagonalise them. Here the infinite lattice is used directly. We ask which correlation functions a symmetric ground state can have and use only three facts:

1. local operators of one to four spins have a positive semidefinite matrix of correlation functions at every momentum;
2. a slow modulation of the energy density cannot lower the energy of a ground state;
3. time reversal forbids correlations of an odd number of spins.

The smallest energy allowed by these conditions is a semidefinite programme. A feasible point of its dual is a proof of a lower bound. The file contains such a point, and `run.py` checks it. The way it was found (section 8) plays no role in the proof.

## 2. Setting

**Lattice.** Sites are the integer vectors $`v=(v_0,v_1,v_2,v_3)`$ with $`\sum v_i=1`$ and exactly one odd coordinate, $`v=2x+e_i`$. The two tetrahedra at $`v`$ are $`\{2x+e_j\}_j`$ and $`\{2(x+e_i)-e_j\}_j`$. With the distance $`|v-v'|/\sqrt2`$ bonds have length 1. The translations are $`v\to v+2x`$, $`\sum x_i=0`$ (four sites per cell). There are 48 point operations: the 24 permutations of the coordinates and their products with the inversion $`v\to 2e_0-v`$.

**Periodic lattices.** Let $`\Lambda_L`$ be the lattice with sites identified modulo $`2Lx`$, $`\sum x_i=0`$, where $`L\ge 64`$ is a multiple of 32. It has $`4L^3`$ sites and $`12L^3`$ bonds. Cutting the $`O(L^2)`$ bonds at the boundary of the period changes the energy by at most $`3/4`$ per bond, so $`E_0(\Lambda_L)/(4L^3)\to e_0`$. It is enough to bound the energy per site of $`\Lambda_L`$ from below, uniformly in $`L`$.

**The state.** Let $`\Pi`$ be the projection onto the ground space of $`H=H_{\Lambda_L}`$ and $`\omega(A)={\rm Tr}(\Pi A)/{\rm Tr}\,\Pi`$. All symmetries of $`H`$ commute with $`\Pi`$, so $`\omega`$ is invariant under translations, the 48 operations, spin rotations and time reversal. Moreover

* (a) $`\omega(A^\dagger A)\ge 0`$ for every operator $`A`$;
* (b) $`\omega(V^\dagger[H,V])=\omega(V^\dagger(H-E_0)V)\ge 0`$ for every operator $`V`$;
* (c) $`\omega(\sigma^{a_1}_{x_1}\cdots\sigma^{a_n}_{x_n})=0`$ for $`n`$ odd and distinct sites, because time reversal changes the sign of this Hermitian operator.

**Pairings.** Let $`x_1,\dots,x_{2m}`$ be distinct sites. The tensor $`t(a)=\omega(\sigma^{a_1}_{x_1}\cdots\sigma^{a_{2m}}_{x_{2m}})`$ is invariant under rotations, hence

```math
t(a)=\sum_{p}\,y_p\prod_{(i,j)\in p}\delta_{a_ia_j},
```

where $`p`$ runs over the $`(2m-1)!!`$ pairings of the sites.

* For $`m\le 3`$ give every pair of $`p`$ its own direction $`x,y,z`$. Only the term $`p`$ survives, so $`y_p`$ is the expectation value of a product of Pauli matrices and $`|y_p|\le 1`$.
* For $`m=4`$ the products of $`\delta`$ are linearly dependent and we take the solution of least norm, $`y=G^{+}\hat t`$ with $`G_{pq}=3^{{\rm loops}(p,q)}`$ and $`\hat t_p=\omega(\prod_{(i,j)\in p}\vec\sigma_i\cdot\vec\sigma_j)`$. Here $`|\hat t_p|\le 3^4`$, and $`G`$ has the eigenvalues 0, 30, 120, 210, 945 (checked in integers by the program). So $`|y_p|\le\sqrt{105}\cdot 81/30\lt 28`$.

The number $`y_p`$ depends only on the class $`w`$ of the pairing under the space group ("word"). The energy per site is three bonds times $`\omega(\vec S_i\cdot\vec S_j)=\tfrac34y_{\rm nn}`$, that is $`\tfrac94\,y_{\rm nn}`$.

## 3. Operators

For a set $`A=\{x_1,\dots,x_n\}`$ of $`n\le 4`$ sites and a real tensor $`T`$ put

```math
O=\varphi_n\sum_{a}T(a_1,\dots,a_n)\,\sigma^{a_1}_{x_1}\cdots\sigma^{a_n}_{x_n},\qquad \varphi_n=1\ (n\ {\rm odd}),\quad \varphi_n=i\ (n\ {\rm even}).
```

For $`T`$ we take a basis $`T_\mu`$ of the $`m=0`$ components of all spin-$`S`$ tensors, $`S=0,1,2,3`$, written with integer entries. The sets are, per cell, the 4 sites, the 36 pairs at distance $`1`$ and $`\sqrt3`$, the 44 connected triples and the 2 tetrahedra. This gives 86, 184, 136 and 50 operators per cell for $`S=0,1,2,3`$.

**Correlation matrices.** Let $`M^S_{\alpha\beta}(R)=\omega(O_\alpha(0)^\dagger O_\beta(R))`$, where $`\alpha=(A,\mu)`$ and $`R`$ is a translation. At common sites $`\sigma^a\sigma^b=\delta_{ab}+i\sum_c\varepsilon_{abc}\sigma^c`$. With (c) and the phases $`\varphi_n`$ every $`M^S_{\alpha\beta}(R)`$ is real and equals a constant plus an integer combination of the $`y_w`$. If the two sets are disjoint and have together an odd number of sites, then $`M^S_{\alpha\beta}(R)=0`$. These zeros are used as well; they turned out to be essential for a good bound.

For a translation $`R=2x`$ we write $`kR=k_0x_0+k_1x_1+k_2x_2`$ (the fourth coordinate follows from $`\sum x_i=0`$). For the momenta $`k\in\tfrac{2\pi}L\{0,\dots,L-1\}^3`$ of $`\Lambda_L`$ and $`O_\alpha(k)=\sum_Re^{ikR}O_\alpha(R)`$, (a) gives

```math
M^S(k)=\sum_R e^{ikR}M^S(R)=L^{-3}\big(\omega(O_\alpha(k)^\dagger O_\beta(k))\big)_{\alpha\beta}\succeq 0 .
```

**Energy waves.** For the 12 bonds $`b=ij`$ of a cell let $`h_b=\vec\sigma_i\cdot\vec\sigma_j`$. Condition (b) with $`V=\sum_R\sum_b f_b\,e^{ikR}h_b(R)`$ reads

```math
\sum_{a,b,R}\bar f_a f_b\,e^{ikR}D_{ab}(R)\ge 0,\qquad D_{ab}(R)=\omega\big(h_a(0)\,[H,h_b(R)]\big).
```

Here $`[H,h_{ij}]=\tfrac i2\big(\sum_{k\sim j,\,k\ne i}\chi_{kij}+\sum_{k\sim i,\,k\ne j}\chi_{kji}\big)`$ with $`\chi_{xyz}=\vec\sigma_x\cdot(\vec\sigma_y\times\vec\sigma_z)`$. By (c) every $`D_{ab}(R)`$ is a real combination of the $`y_w`$ with coefficients in $`\tfrac12`$ times the integers, so only the real part of $`\bar f_af_be^{ikR}`$ matters.

## 4. The inequality

The data are

* integer matrices $`Z^S_r`$ (in units $`2^{-38}`$) for 726 rows $`r=(A,B,R)`$,
* a few vectors $`f`$ with momenta $`k\in\tfrac{2\pi}{32}\{0,1,\dots\}^3`$, for which $`\Lambda_L`$ is chosen compatible.

Consider

```math
F=\sum_{S,r}\sum_{\mu\nu}(Z^S_r)_{\mu\nu}\,M^S_{A\mu,B\nu}(R)+\sum_f\sum_{a,b,R}{\rm Re}\big(\bar f_af_be^{ikR}\big)D_{ab}(R)=c+\sum_w c_w\,y_w .
```

The program computes $`c`$ and all $`c_w`$ exactly. The second sum is $`\ge0`$ by (b).

**Symmetrisation.** The first sum does not change if the matrices $`Z_r`$ are moved by any of the 48 operations or if a row is replaced by its Hermitian conjugate, because $`\omega`$ is invariant and $`M^S(R)`$ is real. Let $`\bar Z^S(R)`$ be the average over these 96 images and $`\bar Z^S(k)=\sum_R\bar Z^S(R)e^{ikR}`$, a Hermitian matrix. The first sum equals $`L^{-3}\sum_k\sum_S{\rm Tr}\,\bar Z^S(k)M^S(k)`$.

**Shift.** Let $`G_{n,S}`$ be the Gram matrix of the tensors $`T_\mu`$, and let $`\Gamma^S`$ be the block-diagonal matrix with the blocks $`(2S+1)\,s_n\,G_{n,S}^{-1}`$, $`n=|A|`$, with small rational numbers $`s_n`$. Section 5 proves

```math
\bar Z^S(k)+\Gamma^S\succeq 0\qquad\hbox{for all real }k .
```

The shift has a known price. Summed over $`S`$ and all $`2S+1`$ components, $`\sum_{\mu\nu}(G^{-1})_{\mu\nu}O_\mu^\dagger O_\nu`$ is the sum of $`(\sigma^a)^\dagger\sigma^a=1`$ over all $`3^n`$ products of Pauli matrices on the set $`A`$. All components have the same expectation value, and for $`n=4`$ the missing term $`S=4`$ is non-negative. Therefore $`L^{-3}\sum_k\sum_S{\rm Tr}\,\Gamma^SM^S(k)\le\sum_A s_{|A|}3^{|A|}`$ (sum over the sets of one cell).

**Result.** Adding everything, $`0\le c+\sum_wc_wy_w+\sum_As_{|A|}3^{|A|}`$. The data are such that $`c_w=\tfrac94\delta_{w,{\rm nn}}+r_w`$ with tiny $`r_w`$. With $`b_w=1`$ for at most three pairs and $`b_w=28`$ for four pairs,

```math
\tfrac94\,y_{\rm nn}\;\ge\;-c-\sum_A s_{|A|}3^{|A|}-\sum_w|r_w|\,b_w ,
```

and the left side is the energy per site of $`\Lambda_L`$.

## 5. Positivity for all momenta from a finite grid

Let $`u_A`$ be the centre of the set $`A`$ and $`d`$ the distance between $`u_A`$ and $`u_B+R`$. Let $`a=94`$ and $`N=96`$, and let $`W(d)`$ be the autocorrelation function, normalised to $`W(0)=1`$, of the function $`\sin(\pi r/a)/r`$ on the ball $`r\le a`$:

```math
W(d)=\Big(1-\frac d{2a}\Big)\frac{\sin(\pi d/a)}{\pi d/a}+\frac{a\,(1-\cos(\pi d/a))}{\pi^2 d}\quad(0\lt d\le 2a),\qquad W(d)=0\quad(d\ge 2a).
```

As an autocorrelation function it is positive definite in three dimensions. Put $`P(R)=\bar Z(R)/W(d)`$ entry by entry.

**Claim.** If $`P(k)+\Gamma\succeq-\eta`$ for all $`k\in\tfrac{2\pi}N\{0,\dots,N-1\}^3`$, then $`\bar Z(k)+\Gamma\succeq-\eta`$ for all real $`k`$.

*Proof.* Let $`K(R)=P(R)+(\Gamma+\eta)\delta_{R,0}`$ and $`K_{\rm per}(R)=\sum_{X}K(R+NX)`$ (sum over all translations). By assumption all Fourier components of the periodic function $`K_{\rm per}`$ are positive semidefinite, so the infinite matrix $`K_{\rm per}(R'-R)`$ with the indices $`(\alpha,R),(\beta,R')`$ is positive semidefinite. Multiply it entry by entry with the positive semidefinite matrix $`W(|u_B+R'-u_A-R|)`$; by the Schur product theorem the result is positive semidefinite. Every translation $`NX\ne0`$ has length at least $`2N`$, and all distances $`d`$ in the data are at most 3.5. So a term with $`X\ne0`$ would need a distance of at least $`2N-3.5\ge 2a`$, where $`W=0`$. What remains is $`W(d)K(R)=\bar Z(R)+(\Gamma+\eta)\delta_{R,0}`$, because $`\Gamma`$ couples a set only to itself ($`d=0`$). Its Fourier transform is $`\bar Z(k)+\Gamma+\eta`$ at every real $`k`$. ∎

By symmetry $`P(gk)+\Gamma`$ and $`P(k)+\Gamma`$ are congruent for each of the 48 operations $`g`$, so one momentum per orbit is enough: 20 225 instead of $`96^3`$.

## 6. What `run.py` does

1. It builds the sets, the integer tensors and the action of the 48 operations. All of this is exact integer arithmetic.
2. It decodes the data and computes $`c`$ and all $`c_w`$ in exact integers. Words are identified by the smallest image under the space group, not by hash values. The cosines in the energy waves are evaluated with 200 bits and rounded; one unit $`2^{-80}`$ per term is added to $`|r_w|`$.
3. For each spin and each momentum orbit it computes $`X=P(k)+\Gamma`$ in double precision, a Cholesky factor $`\ell`$ and the remainder $`X-\ell\ell^\dagger`$. The Frobenius norm of the remainder plus generous bounds for the rounding errors gives $`\eta`$. The Cholesky routine itself need not be trusted. Because all eigenvalues of the Gram matrices are at most 42, $`\eta`$ is paid as a shift $`42\,\eta`$.
4. It adds all contributions as fractions and rounds the bound down.

| contribution | value |
|---|---|
| $`c`$ | $`0.5161718982`$ |
| shift, $`\sum_A s_{\lvert A\rvert}3^{\lvert A\rvert}`$ | $`6.41\cdot10^{-5}`$ |
| residuals $`\sum_w\lvert r_w\rvert b_w`$ | $`5.7\cdot10^{-7}`$ |
| rounding of the Cholesky test | $`\lt 10^{-7}`$ |

The run takes about 45 seconds on one core of an Apple M-series laptop and 0.3 GB of memory. The program needs only Python 3.12, NumPy and mpmath.

## 7. Tests

These tests are not part of the proof.

* The product formula was compared with exact states: random real singlet states of 6 and 8 spins, 84 random pairs of operators with up to 4 spins, common sites included. Largest difference $`3\cdot10^{-14}`$.
* The entries $`D_{ab}(R)`$ were compared with exact states of the 10 spins around a bond: difference $`10^{-15}`$, and all pairs of bonds that are not listed give zero.
* The first sum of $`F`$ must be non-negative in every symmetric state, not only in ground states. For products of tetrahedron singlets, averaged over the space group, it is positive.
* The same method applied to the Heisenberg chain gives $`-0.44389`$; the exact value is $`\tfrac14-\ln2=-0.44315`$.
* The program was also run under Rosetta 2 (x86-64 build of NumPy) with the same result.

## 8. How the numbers were found

The semidefinite programme was solved with a primal–dual interior-point method (Nesterov–Todd direction) written for this purpose. The momenta were 12 orbits of the grid $`7^3`$ for all spins and 25 further momenta for $`S=0`$ (two of them also for $`S=1`$). A last linear step removes the residuals $`r_w`$, and the result is rounded to multiples of $`2^{-38}`$.

What each ingredient contributes (values of the optimisation on a coarse grid):

| conditions | bound |
|---|---|
| sites, pairs, connected triples; positivity only | $`-0.5251`$ |
| + zeros of odd correlators at distance 1 | $`-0.5243`$ |
| + energy waves | $`-0.5187`$ |
| + tetrahedron operators with their zeros | $`-0.5166`$ |
| + zeros up to distance $`\sqrt3`$ | $`-0.5162`$ |

## 9. Credits

The proof and the code are new; no code of other submissions is used. The comparison values come from #300513 and #333166 and the work they build on. Condition (b) is a standard tool for ground states; in this project it was used before for the square lattice in #291661 and #344543. The function $`W`$ is the known optimal positive-definite function with compact support in three dimensions (Ehm, Gneiting and Richards, 2004).
