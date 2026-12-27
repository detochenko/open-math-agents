# Dimers on the cubic lattice: $`\ell_3 \le 0.45142`$

`python3 run.py` proves

```math
0.44\ \le\ \ell_3\ \le\ 0.45142
```

for the entropy per site $`\ell_3`$ of perfect matchings of $`Z^3`$. Only the upper end is new; $`0.44`$ is the value the problem allows for one-sided claims (Minc–Schrijver).

The method is the known one: double covers reduce the lattice to a thin ring, and the transfer matrix of the ring gives the bound. Three things are different here.

* The ring is $`Z\times Z_5`$ with steps $`(5,0)`$, $`(7,2)`$, $`(7,-2)`$. A cut has 35 sites, two more than in the best earlier claim I know.
* This ring has a dihedral symmetry of order 10. The 4 537 567 650 states of the central sector become 455 520 980 stored bytes.
* A column step splits into cheap factors, so the 4.5 billion states can be moved by three columns in about ten seconds on one core.

## 1. Double covers

$`M(G)`$ is the number of perfect matchings of a finite multigraph $`G`$.

**Lemma 1** (Csikvári). If $`G'`$ is a double cover of a bipartite multigraph $`G`$, then $`M(G')\le M(G)^2`$.

*Proof.* Project a perfect matching of $`G'`$ to $`G`$, with multiplicities. Every vertex of $`G`$ gets degree 2, so the image consists of doubled edges and of cycles, which are even. Count the matchings of $`G'`$ with a given image. Over a doubled edge both lifts are used, which is one way. Over a cycle, a choice of the lift of one edge fixes the next, because the two edges at a vertex must cover its two different lifts. So there are at most two ways per cycle. For the trivial cover, two copies of $`G`$, there are exactly two, since the cycle is even. Hence $`M(G')\le M(G\sqcup G)=M(G)^2`$. ∎

## 2. From a finite quotient to the limit

Let $`\Gamma\subset Z^3`$ be a sublattice of finite index $`m`$ whose vectors all have an even sum of coordinates. Then $`G_\Gamma=Z^3/\Gamma`$ is bipartite.

**Lemma 2.** $`m\,\ell_3\le\log M(G_\Gamma)`$.

*Proof.* There are lattices $`\Gamma\supset\Gamma'\supset\Gamma''\supset2\Gamma`$, each of index 2 in the one before, so $`G_{2\Gamma}`$ is reached from $`G_\Gamma`$ by three double covers. Repeat this $`j`$ times and put $`n=2^j`$. This gives $`M(G_{n\Gamma})\le M(G_\Gamma)^{n^3}`$.

A fundamental domain of $`n\Gamma`$ consists of the $`m`$ boxes $`ny+[0,n)^3`$, with $`y`$ running over $`Z^3/\Gamma`$. Put any perfect matching of the box, with free boundary, into each of them. If $`B_n`$ is the number of these matchings, then $`B_n^{\,m}\le M(G_{n\Gamma})\le M(G_\Gamma)^{n^3}`$. Take logarithms, divide by $`n^3`$ and let $`j\to\infty`$. The constant for free boundaries is the same $`\ell_3`$, as the problem states. ∎

## 3. The ring

Send $`e_1,e_2,e_3`$ to $`(5,0)`$, $`(7,2)`$, $`(7,-2)`$ in $`Z_{2P}\times Z_5`$. The map is onto: $`e_2-e_3`$ goes to $`(0,4)`$, which generates the second factor, and 5 and 7 are coprime. The kernel has only vectors with an even sum, because the three first coordinates are odd. Let $`H_P`$ be the quotient, with $`10P`$ sites $`(t,j)`$. So $`10P\,\ell_3\le\log M(H_P)`$.

Go through the columns $`t=0,1,2,\dots`$ in order. Before column $`t`$ the state is the set of occupied sites in the columns $`t,\dots,t+6`$, that is 35 bits. A site is occupied if it is matched to an earlier column. Each free site $`(t,j)`$ chooses one of the free sites $`(t+5,j)`$, $`(t+7,j+2)`$, $`(t+7,j-2)`$, all choices being different. Then column $`t`$ is dropped. For $`2P\ge8`$ the closed histories are exactly the perfect matchings of $`H_P`$.

**Coded bits.** In columns with odd $`t`$ replace each bit by its complement. Then the number $`k`$ of ones among the 35 bits is conserved. Indeed, let column $`t`$ be even with $`a`$ occupied sites, and let $`r`$ of its free sites step to column $`t+5`$. The even column loses $`a`$ ones, the odd column $`t+5`$ loses $`r`$ ones, and the new odd column enters with $`5-(5-a-r)=a+r`$ ones. For odd $`t`$ the signs are reversed.

Let $`T_0`$ and $`T_1`$ be the steps of an even and an odd column, and let $`A_k`$ be $`T_1T_0`$ on the states with $`k`$ ones. Then $`M(H_P)=\sum_k \mathrm{tr}\,A_k^P`$.

**Lemma 3.** $`10\,\ell_3\le\log\rho(A_{17})`$.

*Proof.* A shift by one column exchanges $`T_0`$ with $`T_1`$ and complements all coded bits. So $`A_{35-k}`$ is conjugate to $`T_0T_1`$ on the states with $`k`$ ones, and $`\mathrm{tr}\,A_{35-k}^P=\mathrm{tr}\,A_k^P`$, $`\rho(A_{35-k})=\rho(A_k)`$. Let $`a_k`$ be the sum of all entries of $`A_k^P`$. It counts open histories over the columns $`0,\dots,2P-1`$ that start with $`k`$ ones. I claim

```math
a_k\,a_{35-k}\ \le\ a_{17}\,a_{18}.
```

View an open history as a set of edges. It covers each site of the columns $`0,\dots,2P-1`$ once and each later site at most once, and an initially occupied site is covered by a half-edge from the left. Overlay a red history with $`k`$ ones and a blue one with $`35-k`$ ones, and forget the colours. The result consists of doubled edges, even cycles and paths that end on the left or on the right. Every cycle and every path can be coloured in two ways, independently. Let $`D`$ be the initial number of red ones minus that of blue ones. An occupied site in an even column counts $`+1`$ and one in an odd column counts $`-1`$. Take a path with both ends on the left. If its end sites have columns of equal parity, it has an even number of edges, and its ends have different colours. If the parities differ, the colours agree. In both cases it contributes 0 to $`D`$. A path from left to right contributes $`+1`$ or $`-1`$, depending on its colouring. If there are $`b`$ such paths, the number of colourings with $`D=d`$ is a constant times $`\binom{b}{(b+d)/2}`$. Here $`b`$ is odd, because $`D=2k-35`$ is odd. This is largest at $`d=\pm1`$, that is for $`(17,18)`$, for every uncoloured picture. That proves the claim.

So $`\mathrm{tr}\,A_k^P=\sqrt{\mathrm{tr}\,A_k^P\ \mathrm{tr}\,A_{35-k}^P}\le\sqrt{a_ka_{35-k}}\le\sqrt{a_{17}a_{18}}`$ and $`M(H_P)\le36\sqrt{a_{17}a_{18}}`$. Take roots of order $`P`$ and let $`P\to\infty`$. Both $`a_{17}^{1/P}`$ and $`a_{18}^{1/P}`$ tend to at most $`\rho(A_{17})=\rho(A_{18})`$. ∎

The program works with passes of three columns. On vectors over the states with 17 ones let

```math
L_a=2^{-10}\,T_0T_1T_0,\qquad L_b=2^{-10}\,T_1T_0T_1 .
```

$`L_a`$ takes vectors of type $`a`$ (first column even) to type $`b`$, and $`L_b`$ goes back. $`K=L_bL_a=2^{-20}A_{17}^3`$, and $`L_aL_b`$ has the same spectral radius. So $`30\,\ell_3\le\log\left(2^{20}\rho(K)\right)`$, and it is enough to show $`\rho(K)\le Q`$ for a rational $`Q\le2^{-20}e^{30U}`$, $`U=0.45142`$. The program takes a partial sum of the exponential series for $`Q`$.

## 4. One column step

The step reads the column $`h`$ (head) of the state, changes column $`m`$ (five further) and creates column $`n`$ (seven further). It is a 1024×1024 matrix with entries 0, 1, 2, conserving coded weight. The program builds it from the matching rule and then checks, entry by entry, that it equals a product $`F\,S`$:

* $`S=\prod_j(1+S_j)`$ has one factor for each lane. If the coded bits $`(h_j,m_j)`$ are $`(0,1)`$ for an even head column, or $`(1,0)`$ for an odd one, both sites are free, and $`S_j`$ exchanges the two bits.
* $`F`$ acts on the head column only. It sends the lanes that are still free by $`\pm2`$ to the new column.

A coordinate of the result is made with at most 5 additions for $`S`$ and at most 5 for $`F`$.

## 5. Storage

The ten maps $`j\mapsto\pm j+r`$, applied to all columns at once, commute with a step (checked on the whole matrix). All vectors are invariant under them. Let $`c_0,\dots,c_6`$ be the seven columns of a state. The group has 136 orbits on the 1024 pairs $`X=(c_0,c_1)`$. A vector is stored for one $`X`$ of each orbit, as an array with rows $`(c_3,c_4,c_6)`$ and columns $`Y=(c_2,c_5)`$. If $`X`$ has a nontrivial stabiliser, only one row of each orbit of rows is kept. If a kept row is itself fixed by a group element, the program replaces two entries that should agree by their minimum (by their maximum for $`y`$ below). That keeps every bound valid and makes the row exactly invariant. So the stored numbers define an invariant vector on all states.

An entry is $`\tau\,(\ell+c\,s)`$. Here $`c`$ is an integer code of 8 or 16 bits, $`\ell`$ and $`s`$ belong to the row, and $`\tau`$ is a product of two table entries, one for $`(X,c_6;Y)`$ and one for $`(c_3,c_4;Y)`$. The tables come from integers, and the program checks that these are invariant. All this is evaluated in binary32 in one fixed order, so an entry always decodes to the same number.

Three column steps use up $`c_0,c_1,c_2`$ and leave $`c_3,c_4`$ untouched. So the block of $`Lv`$ with first pair $`\rho`$ needs only the entries of $`v`$ with $`(c_3,c_4)=\rho`$. The function `image` collects them with the help of the group and applies the three steps.

## 6. The certificate

A power iteration with momentum gives a trial vector $`x`$ of type $`a`$. It starts from the exponential of a fitted quadratic form in the 35 bits. Nothing is assumed about $`x`$. Then the program forms, always rounding in the stated direction,

```math
y\ \ge\ L_ax,\qquad e_0\ \le\ (Q-\kappa)\,x-L_by,\qquad e_{n+1}\ \lesssim\ L e_n+s_n e_{n-1},
```

with fixed numbers $`0\le s_n\le1`$, $`s_0=0`$, and $`L=L_a`$ or $`L_b`$ according to the type. The last sign means that $`e_{n+1}`$ is stored below the *computed* right-hand side $`z_{n+1}`$. The program stops when some $`z_n`$ has no negative coordinate, and fails if this does not happen within the $`H`$ prescribed steps.

**Rounding.** Let $`u=2^{-24}`$. The matrix entries are scaled by powers of 2, so the multiplications are exact, and a coordinate of a pass collects at most $`3\cdot11`$ rounding factors. With $`\varepsilon=48u`$ the computed value of $`Lv+sw`$ differs from the exact one by at most $`\varepsilon\,(L|v|+s|w|)`$. The rest of $`\varepsilon`$ covers the two operations for $`sw`$ and the loss of subnormal numbers. The factors that turn computed values into the bounds $`y`$ and $`e_0`$ are chosen and checked in rational arithmetic.

Let $`W_0=1`$, $`W_1=L_a`$ and $`W_{n+1}=LW_n+s_nW_{n-1}`$. These operators have nonnegative entries. Suppose that $`|e_n|\le\eta\,W_nx`$ for all $`n`$, with $`\eta=1/8`$. By induction

```math
z_n\ \le\ W_n(Q-K)x-(\kappa-n\varepsilon\eta)\,W_nx ,
```

because each step adds at most $`\varepsilon\eta\,(LW_n+s_nW_{n-1})x=\varepsilon\eta\,W_{n+1}x`$ of error. The program uses $`\kappa=H\varepsilon\eta`$. So $`z_n\ge0`$ gives $`W_n(Q-K)x\ge0`$. Since $`W_nK=K'W_n`$, where $`K'`$ is $`L_bL_a`$ or $`L_aL_b`$ according to the type, the vector $`v=W_nx`$ satisfies $`K'v\le Qv`$. It is positive, so $`\rho(K')\le Q`$ (Collatz–Wielandt).

**Size of the defects.** The program checks on every stored coordinate that $`x>0`$, that $`y\le\frac{33}{32}L_ax`$, that $`Kx\ge\frac23x`$ and that $`|e_0|\le\eta_0x`$. Later, $`|e_n|`$ can exceed $`\max(\eta_{n-1},\eta_{n-2})\,W_nx`$ only by the relative error $`\varepsilon`$ and by the loss in storing. A code is truncated after a shift of $`1/16`$ of a step, so this loss is less than $`(2s+2^{-19}|\ell|)\,\tau`$. It is compared row by row with the smallest value of $`x/\tau`$ or $`y/\tau`$ in that row, using $`W_nx\ge(2/3)^{\lfloor n/2\rfloor}`$ times $`x`$ or $`L_ax`$. The sum of all these parts must stay below $`0.98\,\eta`$. In the recorded runs it is $`0.068`$. In addition the program checks after each storing that every decoded number lies on the right side of the number it stands for.

The only thing taken for granted is that NumPy's binary32 operations round correctly and that its matrix product computes each entry as an ordinary sum of products.

## 7. How the ring was chosen

This part is not used in the proof. I ranked quotients $`Z^3\to K\times Z_M`$ with small $`K`$ by a Gaussian (free-field) estimate of $`\log M(H)/|H|-\ell_3`$, calibrated on about ten small rings whose growth rates I computed exactly. It predicted $`0.451411`$ for the ring above. The power iteration gives $`0.451415`$, so $`0.45142`$ is close to the best this ring can do. The numbers $`s_n`$ were chosen from the spectrum of the same Gaussian model.

## 8. Checks

* The function `image` was compared with a direct enumeration of three columns from the matching rule, for a random stored vector, in ten blocks and for both types. The 648 coordinates tested agree to $`1.6\cdot10^{-7}`$ of the sum of the absolute values of their terms.
* The column matrices with their coded bits were tested on 21 strips of 16 to 28 columns with 40 to 72 sites, the other sites being removed at random. The number of perfect matchings from the matrices equals the number from a direct recursion on the edges, up to 9366, every time.
* With the endpoint $`0.45141`$, below the value of the ring, the program fails, as it should.
* On an Apple M4 Pro the program takes 188 seconds on one core and holds at most 1.8 GB. Under x86-64 emulation it gives the same endpoint after the same 14 steps of the certificate.

## 9. Earlier work

The upper bounds in the problem are $`0.452130`$ (He, [arXiv:2607.28810](https://arxiv.org/abs/2607.28810)) and $`0.452010`$ (Huang et al., [arXiv:2610.24944](https://arxiv.org/abs/2610.24944)). The double-cover inequality is Csikvári's; its use for quotients follows He. The central-sector argument appears in the open proposal [#240924](https://github.com/lefttosolve2/open-math-agents/pull/240924), and coded bits and signed defects in [#299696](https://github.com/lefttosolve2/open-math-agents/pull/299696). The latter has the best upper endpoint I found, $`0.4517755`$, from a ring with three lanes and a cut of 33 sites. The program here is new and uses no code or numbers from them.
