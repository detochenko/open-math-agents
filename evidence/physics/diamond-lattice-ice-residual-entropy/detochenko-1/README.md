# Cubic ice: $`w \le 1.50984`$

`python3 run.py` proves

```math
\frac32\ \le\ w\ \le\ 1.50984
```

for the configuration constant $`w`$ of ice on the diamond lattice (the number of ice-rule configurations grows like $`w^N`$ for $`N`$ oxygens). Only the upper end is new; $`3/2`$ is the known bound for every 4-regular graph (Lieb–Wu, Schrijver). Kolafa's Monte Carlo value is $`1.507466`$.

The method is the usual one for this problem: double covers reduce the lattice to a thin ring, and the transfer matrix of the ring gives the bound. Two things are different here.

* The ring has five lanes, so it comes from a quotient of $`Z^3`$ whose order is a multiple of 5. Section 2 shows that any finite quotient is allowed, not only those of order a power of two. A cut of the ring has 35 bonds.
* This ring has a dihedral symmetry of order 10. It reduces the 4 537 567 650 states of the central sector to 586 121 880 stored bytes, and it lets four slices be done with dense matrix products.

## 1. Double covers

The diamond lattice has vertices $`A_x, B_x`$ with $`x \in Z^3`$, and edges from $`A_x`$ to $`B_{x+u}`$ for $`u \in \{0, e_1, e_2, e_3\}`$. For a sublattice $`\Gamma`$ of finite index, $`G_\Gamma`$ is the quotient, a 4-regular bipartite multigraph with $`2[Z^3:\Gamma]`$ vertices. $`E(G)`$ counts orientations with two arrows in and two out at every vertex.

**Lemma 1** (a case of Theorem 1.7 of Csikvári and Imolay, [arXiv:1905.06678](https://arxiv.org/abs/1905.06678)). If $`G'`$ is a double cover of a 4-regular bipartite multigraph $`G`$, then $`E(G') \le E(G)^2`$.

*Proof.* Write the two arrows above an edge $`e`$ as signs $`a(e), b(e)`$ ($`+1`$ for "from A to B"), ordered by the sheet of the A end. Put $`\sigma=(a+b)/2`$ and $`\delta=(a-b)/2`$. Exactly one of them is nonzero on each edge. Adding and subtracting the ice rules at the two lifts of a vertex of $`G`$ gives $`\sum\sigma(e)=0`$ and $`\sum \pm\delta(e)=0`$ there. The sign is $`-1`$ exactly at the B end of an edge that swaps the sheets. The trivial cover, two copies of $`G`$, has the same rule without swaps.

Fix $`\sigma`$, and let $`F`$ be the set of edges with $`\sigma=0`$. At a vertex with $`2d`$ edges of $`F`$ the signed values of $`\delta`$ contain $`d`$ of each sign, so there are $`d!`$ ways to pair opposite ones. This product of factorials is the same for both covers. A choice of pairings at all vertices splits $`F`$ into closed circuits. Along a circuit one value of $`\delta`$ fixes all the others, so there are at most two solutions per circuit. In the trivial cover there are exactly two, because $`\delta`$ changes sign at every step and circuits have even length. Sum over pairings, divide by the factorials, then sum over $`\sigma`$. ∎

## 2. From a finite quotient to the limit

**Lemma 2.** For every sublattice $`\Gamma`$ of finite index $`m`$, $`\ w^{2m}\le E(G_\Gamma)`$.

*Proof.* There are lattices $`\Gamma\supset\Gamma'\supset\Gamma''\supset2\Gamma`$, each of index 2 in the one before, so $`G_{2\Gamma}`$ is reached from $`G_\Gamma`$ by three double covers. Repeat this $`j`$ times and put $`n=2^j`$:

```math
E(G_{n\Gamma})\ \le\ E(G_\Gamma)^{n^3}.
```

Let $`D_n=G_{nZ^3}`$ be the periodic box, with $`2n^3`$ vertices. A fundamental domain of $`n\Gamma`$ consists of $`m`$ translates $`ny+[0,n)^3`$, with $`y`$ running over $`Z^3/\Gamma`$. In $`D_n`$ exactly $`3n^2`$ edges wrap around. Choose the most frequent set of arrows on them. At least $`E(D_n)/2^{3n^2}`$ orientations of $`D_n`$ share it. Put any of these into each of the $`m`$ boxes of $`G_{n\Gamma}`$. An edge from one box to the next takes the arrow of the corresponding wrapped edge, so the ice rule holds everywhere. Therefore

```math
\left(E(D_n)\,2^{-3n^2}\right)^{m}\ \le\ E(G_{n\Gamma})\ \le\ E(G_\Gamma)^{n^3}.
```

Take roots of order $`n^3`$ and let $`n=2^j\to\infty`$. The left side tends to $`w^{2m}`$. ∎

If the boxes are built from conventional cubic cells with period lattice $`\Lambda`$, then $`Z^3/\Lambda`$ is $`Z_2\times Z_2`$. So $`\Gamma\cap\Lambda`$ is reached from $`\Gamma`$ by at most two double covers, and the same proof works with $`\Gamma\cap\Lambda`$ and boxes of $`\Lambda`$.

## 3. The ring

Send $`x\in Z^3`$ to

```math
(j,t)=\left(2x_1+3x_2 \bmod 5,\ \ 6x_1+6x_2+7x_3 \bmod M\right).
```

The map is onto $`Z_5\times Z_M`$ for every $`M`$: $`e_1-e_2`$ goes to $`(4,0)`$, a generator of the first factor, and $`e_1, e_3`$ then give $`(0,6)`$ and $`(0,7)`$. Let $`H_M`$ be the quotient by its kernel. It has $`10M`$ vertices, so $`w^{10M}\le E(H_M)`$.

Rename $`C(j,t)=B(j,t+6)`$. Slice $`t`$ contains the five vertices $`A(j,t)`$ and the five vertices $`C(j,t)`$. The four edges at $`A(j,t)`$ lead to

| edge | other end | arrow variable, 1 = forward |
| --- | --- | --- |
| $`u=0`$ | $`C(j,t-6)`$ | $`p_j`$, forward means into $`A(j,t)`$ |
| $`u=e_1`$ | $`C(j+2,t)`$ | $`x_j`$, from $`A`$ to $`C`$ |
| $`u=e_2`$ | $`C(j+3,t)`$ | $`z_j`$, from $`A`$ to $`C`$ |
| $`u=e_3`$ | $`C(j,t+1)`$ | $`q'_j`$, out of $`A(j,t)`$ |

Between two slices the ring is cut by $`6\cdot5+5=35`$ bonds: six columns $`P_0,\dots,P_5`$ of five bits, where $`P_i`$ is used by the vertices $`A`$ of the $`i`$-th next slice, and the column $`Q`$ used by the vertices $`C`$ of the next slice. Slice $`t`$ reads $`p=P_0`$ and $`q=Q`$. The ice rules at $`A(j,t)`$ and at $`C(j,t)`$ are

```math
q'_j=1+p_j-x_j-z_j,\qquad p'_j=q_j+x_{j-2}+z_{j-3}-1 .
```

The new state is $`(P_1,\dots,P_5,p';\,q')`$. The 1024×1024 matrix $`S`$ counts the choices of $`(x,z)`$ that lead from $`(p,q)`$ to $`(p',q')`$. The program builds it by trying all of them. Let $`T`$ be the resulting transfer matrix on the $`2^{35}`$ states. Then $`E(H_M)=\mathrm{tr}\,T^M`$ for $`M\ge 7`$.

## 4. Only the central sector matters

The number $`k`$ of ones in a state is conserved, because every vertex has two arrows in and two out. Let $`T_k`$ be the block of $`T`$ with $`k`$ ones.

**Lemma 3.** $`w^{10}\le\rho(T_{17})`$.

*Proof.* Let $`S_M(k)`$ be the sum of all entries of $`T_k^M`$, the number of fillings of an open strip of $`M`$ slices with free ends. At each vertex pair the two incoming with the two outgoing arrows; every filling has $`2^{10M}`$ such pairings. Conversely, fix an undirected pairing. It splits the strip into closed circuits and paths. Let $`a`$ paths join two left ends. Then $`b=35-2a`$ paths go through, and as many paths join two right ends. Each circuit and path has two directions. A path between two left ends always gives one forward arrow on the left cut. So the number of fillings with $`k`$ ones is a constant times $`\binom{b}{k-a}`$. As $`b`$ is odd, this is largest at $`k-a=(b\pm1)/2`$, that is $`k=17`$ and $`18`$, for every pairing. Hence $`S_M(k)\le S_M(17)`$, and

```math
w^{10M}\le \sum_{k=0}^{35}\mathrm{tr}\,T_k^M\le\sum_{k=0}^{35}S_M(k)\le 36\,S_M(17).
```

Take roots of order $`M`$. ∎

The program bounds $`\rho(T_{17}^4)=\rho(T_{17})^4\ge w^{40}`$. In what follows $`L=2^{-24}T_{17}^4`$ and $`R=2^{-24}\,U^{40}`$ with $`U=1.50984`$. It is enough to find a positive vector $`y`$ with $`Ly\le Ry`$ (Collatz–Wielandt).

## 5. The program

**Symmetry.** The ten maps $`j\mapsto \pm j+r`$ of the lanes, applied to all seven columns at once, commute with a slice: the shifts are clear, and $`j\mapsto-j`$ exchanges the edges $`x`$ and $`z`$. The program checks this on the whole matrix $`S`$. All vectors below are invariant under this group.

**Storage.** Group the columns into pairs $`X=(P_0,P_1)`$, $`Y=(P_2,P_3)`$, $`Z=(P_4,P_5)`$. The group has 136 orbits on the 1024 values of $`X`$. A vector is stored only for one $`X`$ in each orbit, as an array with rows $`(Z,Q)`$ and columns $`Y`$. Its entries are $`\beta\,(\ell+c\,s)`$. Here $`c`$ is a byte, $`\ell`$ and $`s`$ belong to the row, and $`\beta`$ depends on $`(X,Q)`$ and $`Y`$. They are evaluated in binary32 always in the same order, so an entry always decodes to the same number. If the representative $`X`$ has a nontrivial stabiliser, the stored block must be invariant under it. Then the extension to all states is well defined and invariant. The program enforces this by taking minima over the stabiliser and checks it exactly for each vector used in the proof.

**One pass.** Four slices use up $`P_0,P_1,P_2,P_3`$ and leave $`Z`$ untouched. The new pairs are $`(X',Y',Z')=(Z,\ \text{from } P_0P_1,\ \text{from } P_2P_3)`$. So the block of $`Lv`$ with $`X'=\rho`$ needs the entries of $`v`$ with $`Z=\rho`$ only. The function `image` collects them with the help of the group and multiplies four times by $`S/64`$, split by the number of ones into blocks of size $`\binom{10}{f}\le252`$.

**Certificate.** Eight passes of a shifted power iteration give a trial vector $`x`$. Nothing is assumed about it. Then a first defect $`m_1\le (R-\kappa)x-Lx`$ is stored, rounded down. If a computed product $`v_h`$ of $`L`$ with $`m_h`$ has a negative coordinate, the program stores $`m_{h+1}\le v_h`$, again rounded down, and goes on. It stops when some $`v_h`$ has no negative coordinate, and fails if this does not happen for $`h\le5`$. In the recorded runs $`h=3`$.

**Rounding.** Let $`u=2^{-24}`$. The entries of $`S/64`$ are 0, 1/64 or 2/64, so these multiplications are exact. An entry of a matrix product is a sum of at most 122 nonzero terms. In any order of summation, with or without fused operations, four products give

```math
|v-Lm|\ \le\ \varepsilon\, L|m|,\qquad \varepsilon=\frac{4\cdot122+1}{2^{24}}\ \ge\ (1+u)^{4\cdot122}-1 .
```

The program checks the following facts on every stored coordinate:

* $`x>0`$, and the computed $`Lx`$ is at least $`0.84\,x`$, so that $`Lx\ge\frac56x`$;
* $`|m_h|\le\eta x`$ with $`\eta=1/64`$, for each $`h`$ (with one per cent to spare, which covers the possible loss of subnormal numbers);
* each stored defect decodes to a value not above the number it stands for;
* $`m_1`$ is stored below the computed value of $`R_1x-(1+\varepsilon_1)\,(\text{computed } Lx)`$. The two constants are checked in rational arithmetic: they are chosen so that this value is at most $`(R-\kappa)x-Lx`$, all roundings included.

Now $`L^{h-i+1}x\le(6/5)^{i-1}L^hx`$. Going through the chain of defects,

```math
L^h(Rx-Lx)\ \ge\ v_h+\kappa L^hx-\varepsilon\sum_{i=1}^{h}L^{h-i+1}|m_i|\ \ge\ v_h+\left(\kappa-\varepsilon\eta\sum_{i=0}^{4}(6/5)^i\right)L^hx .
```

With $`\kappa=\varepsilon\eta\sum_{i=0}^{4}(6/5)^i`$ the last bracket vanishes. So $`v_h\ge0`$ gives $`Ly\le Ry`$ for $`y=L^hx`$, and $`y>0`$ because $`Lx\ge\frac56x`$. Therefore $`w^{40}\le 2^{24}\rho(L)\le 2^{24}R=U^{40}`$.

The only thing taken for granted is that NumPy's binary32 matrix product computes each entry as an ordinary sum of products.

## 6. How the ring was chosen

This part is not used in the proof. I ranked quotients $`Z^3\to K\times Z_M`$ with small $`K`$ by a Gaussian (free-field) estimate of $`\log w_H-\log w`$. It is calibrated on more than twenty small rings whose growth rates I computed exactly. Two features help: a compact cross-section and an odd cut, for which the total flux is a half-integer. For the ring above the estimate predicted $`1.509834`$. The power iteration gives $`1.509837`$, so $`1.50984`$ is close to the best this ring can do.

## 7. Checks

* $`E(H_M)`$ for $`M=1,2,3`$ was counted directly from the edges of the lattice quotient and from the matrix $`S`$. Both give 306, 16 818 and 1 086 654.
* For 16 of the 136 blocks the function `image` was compared with a dense product on the full array over $`(P_0,P_1,P_2,P_3,Q)`$, for a random stored vector. All 66 million coordinates agree up to binary32 rounding (largest difference $`6\cdot10^{-7}`$ of the largest value).
* With the endpoint $`1.509835`$ in place of $`1.50984`$ the program fails, as it should.
* The program takes 90 seconds and 1.5 GB on one core of an Apple M4 Pro. Under x86-64 emulation without AVX it takes 7 minutes and gives the same endpoint with the same number of steps.

## 8. Earlier work

The upper bound given in the problem is $`1.527699`$ (Chen and Ran, [arXiv:2608.07613](https://arxiv.org/abs/2608.07613)). The double-cover inequality is due to Csikvári and Imolay. The use of rings with a transfer matrix, the reduction to the central sector and the test of signed defects appear in earlier open proposals here, in particular [#377633](https://github.com/lefttosolve2/open-math-agents/pull/377633) and [#387271](https://github.com/lefttosolve2/open-math-agents/pull/387271). The latter has the best upper endpoint I found, $`1.510211349999`$, from the ring with offsets 0, 4, 5, 32 and a cut of 33 bonds. The program here is new and uses no code or numbers from them.
