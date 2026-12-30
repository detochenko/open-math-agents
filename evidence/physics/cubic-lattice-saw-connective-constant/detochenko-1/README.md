# Self-avoiding walks on the simple cubic lattice: upper bound 4.71947

Let $`c_n`$ be the number of $`n`$-step self-avoiding walks on ℤ³ and $`\mu_3=\lim c_n^{1/n}`$. This folder proves

```math
3\le \mu_3 < 4.71947 .
```

The upper end is the result. The lower end is the trivial bound. The exact value stays open; the numerical estimate is 4.684039931(27) (Clisby 2013).

| Upper bound | Value | Method |
| --- | ---: | --- |
| Pönitz and Tittmann (2000), literature | 4.7387 | automaton, memory 14 |
| tgautie, PR 341059 | 4.72468565 | memory 18 and the loss from loops of length 20 |
| FMP-engineer, PR 344263 | 4.72468288 | the same, sharper rounding |
| **this folder** | **4.71947** | memory 16 and the loss from loops of length 18, 20, 22, 24 |

Idea. A walk with memory 24 grows more slowly than a walk with memory 16, because it may not close loops of length 18 to 24. The difference is an exact sum over all 2.6·10¹³ rooted directed polygons of these lengths. The weight of a polygon is the probability that a typical past of the memory-24 walk does not touch it. This probability is bounded from below by means of the law of the last six steps. That law is unknown, but it satisfies linear constraints, and linear programming duality treats all admissible laws at once. No table of memory-24 states is needed.

## 1. Reproduction

```sh
python3 -I run.py
```

Python 3.12 and NumPy 2.2.6, no input files, no network, no random numbers. The last line of the output is

```json
{"interval": ["3", "4.71947"]}
```

One thread needs about 2 minutes on an Apple M4 Pro and about 4 minutes in x86-64 emulation on the same machine. The arrays of the program take at most 1.43 GB at any time (measured with tracemalloc).

## 2. Finite memory and the loss

A *memory-M walk* satisfies $`\omega_s\ne\omega_t`$ whenever $`0<|s-t|\le M`$. Let $`r_M`$ be the growth constant of these walks. Self-avoiding walks are memory-M walks, so $`\mu_3\le r_M`$. Below $`M=24`$, $`L=16`$, and $`r=r_M`$.

**The law of the past.** The matrix that appends one step to the histories of $`M-1`$ steps is nonnegative, and its spectral radius is $`r`$. Let $`p`$ be a nonnegative left eigenvector for $`r`$ (Perron–Frobenius), normalised to total mass 1 and averaged over the 48 symmetries of the lattice. We regard $`p`$ as the law of the past of a walk that is now at the origin O. Appending steps and dividing by $`r`$ for each step extends it consistently to pasts of any length. For a word $`q`$ let $`P(q)`$ be the probability that the last $`|q|`$ steps are $`q`$, and $`V(q)`$ the probability that $`q`$ can be appended to the past without a conflict. Then

```math
P(q)=r^{-|q|}\,V(q), \qquad (1)
```

and in particular, for a word $`q=q'q''`$ with $`q'`$ the older part,

```math
P(q'q'')\le r^{-|q''|}\,P(q') . \qquad (2)
```

**The test vector.** The program builds all 12,994,574 states of the memory-16 walk (section 6), the transition matrix $`T`$, the vector $`\psi=T^{29}1`$ (rescaled so that $`0\le\psi\le1`$) and a number $`U`$ with $`T\psi\le U\psi`$ in every state:

```math
U=4.731909197\ldots
```

Hence $`T^n1\le \text{const}\cdot U^n`$ and $`r\le r_{16}\le U`$.

**The loss.** Apply one step of the memory-24 walk to $`p`$ and measure with $`\psi`$. A step that the memory-16 walk allows and the memory-24 walk forbids closes a loop of length $`m\in\{18,20,22,24\}`$. There is only one such $`m`$ per step: two would mean that the past visited one site twice within 24 steps. So

```math
r\,p(\psi)=p(T\psi)-\Lambda\le U\,p(\psi)-\Lambda,\qquad
\Lambda=\sum_{m}\sum_{w} r^{-(m-1)}\,V(w)\,\psi(w), \qquad (3)
```

where $`w`$ runs over all directed polygons of length $`m`$ rooted at O. $`V(w)`$ is the probability that the first $`m-1`$ steps of $`w`$ can be appended to the past, and $`\psi(w)`$ is the value of $`\psi`$ in the state after the closing step. This state depends on $`w`$ only, since $`m>16`$. In short,

```math
(U-r)\,p(\psi)\ \ge\ \Lambda . \qquad (4)
```

The comparison of two memories by an exact loss term is due to tgautie (PR 341059). The new parts here are the test vector with a shorter memory, so that four loop lengths contribute, and sections 3 to 5.

## 3. A lower bound for the weight of one polygon

Let $`P_i`$ be the site of the past $`i`$ steps before O. Split the polygon at its middle site into the forward arm $`A_j=w_j`$, $`1\le j\le m/2`$, and the backward arm $`B_t=w_{m-t}`$, $`1\le t\lt m/2`$. Put $`\delta=M-m`$. A conflict means

```math
P_i=A_j \text{ with } i\le M-j,\qquad\text{or}\qquad P_i=B_t \text{ with } i\le t+\delta . \qquad (5)
```

We call such visits *in time*. By symmetry $`P_1`$ is each neighbour of O with probability 1/6. The two neighbours $`A_1`$ and $`B_1`$ are conflicts. Therefore

```math
V(w)\ \ge\ \frac46-\sum_{e}\bigl[X_A(e)+X_B(e)\bigr]+G, \qquad (6)
```

where $`e`$ runs over the other four neighbours, $`X_A(e)`$ is the probability of $`P_1=e`$ together with a conflict with the arm A, $`X_B(e)`$ is the same for B, and $`G`$ is any lower bound for the probability that $`P_1`$ is one of these four sites and both arms are hit.

**(a) Conflicts in the first six steps.** Let $`v(q)`$ be the probability that the last six steps are $`q`$. The probability that a given arm is hit in time by $`P_1,\dots,P_6`$ is a sum of $`v`$ over explicitly listed words. This part is exact.

**(b) Later conflicts.** Suppose the arm is not hit in time by $`P_1,\dots,P_6`$ but later. Among all hits in time take the one with the smallest index $`j`$ on the arm, at time $`i\ge7`$. Then:

* The path $`P_0,\dots,P_i`$ is a simple path from O to $`A_j`$ which hits no earlier site of the arm in time. On the arm A it avoids $`A_1,\dots,A_{j-1}`$ altogether, since their time limits are later.
* The next site $`P_{i+1}`$ is not $`A_{j-1}`$, because this would be a hit in time with a smaller index (or a return to O if $`j=1`$). On the arm B this argument needs $`i+1\le t-1+\delta`$. For $`i=t+\delta`$ it is not used, and up to six oldest steps of the path are kept instead of $`gc`$.
* Let $`c`$ be the $`l\le5`$ oldest steps of the path and $`g`$ the step before them. By (2) the probability of the path is at most $`r^{-(i-l)}\sum_g P(gc)`$, where $`g`$ runs over the admissible directions.

The number of such paths for every $`(j,i)`$, first step $`e`$ and word $`gc`$ is counted exactly, with $`l=5`$ where possible and $`l=2`$ for $`i\lt j\le11`$. For $`j=12`$, $`i\lt 12`$ all simple paths are counted, each with the bound $`\frac56 r^{-i}`$.

For $`i\ge j`$ the arm up to $`A_j`$ (or $`B_j`$) and the path form a loop of length $`i+j`$. The program keeps the first $`h\le12`$ steps of this loop, so $`l\le h-j`$. In one case no step of the path is known: $`i=j=11`$ on the arm B with $`m=24`$, where $`h=11`$. By (2) with an empty word $`q'`$, each of these paths has probability at most $`r^{-11}`$. Together they contribute $`6.26\cdot10^{-6}`$ to $`\kappa\cdot v`$ in (8).

On the arm B a path may pass an earlier site $`B_s`$ after its time limit and then hit $`B_t`$ in time. Let $`s`$ be the smallest index passed in this way, at time $`i_1\ge s+\delta+2`$. The number of these paths is at most the number of simple paths from O to $`B_s`$ of length $`i_1`$ that avoid $`B_1,\dots,B_{s-1}`$, times the number of simple paths of length $`i-i_1`$ from $`B_s`$ to $`B_t`$. Each has probability at most $`\frac16 r^{-(i-1)}`$.

**(c) Both arms hit.** For $`m=22,24`$ the program takes for $`G`$ the pasts whose first six steps visit the middle site and also a site of B in time. For $`m=18,20`$ it takes the pasts whose first six steps hit one of $`A_1,\dots,A_6`$ and one of $`B_1,\dots,B_4`$ in time. In both cases (a) has counted these pasts twice.

## 4. One linear functional

All bounds of section 3 are linear in the probabilities of words of at most six steps, and

```math
P(q)=\sum_g P(gq)\qquad\text{(sum over the older step } g). \qquad (7)
```

This includes the empty word, whose probability is 1.

So everything is a linear function of $`v`$. By symmetry $`v`$ is a vector with 402 entries, one for each class of simple six-step words. Summing (6) over all polygons gives, with $`r`$ replaced by a number $`\rho\le r`$ in all weights,

```math
\Lambda_\rho \ \ge\ k_0-\kappa\cdot v . \qquad (8)
```

The replacement is allowed. The weights $`r^{-(i-l)}`$ of the costs only grow. The factors $`r^{-(m-1)}`$ satisfy $`r^{-(m-1)}\ge(\rho/r)^{M-1}\rho^{-(m-1)}`$, since $`m\le M`$. Together with (4),

```math
(r/\rho)^{M-1}\,(U-r)\;p(\psi)\ \ge\ k_0-\kappa\cdot v . \qquad (9)
```

The sums are never formed polygon by polygon with their costs. For each arm A the program first computes the total $`\psi`$-weight of all polygons that contain it, separately for the first step of the other arm. These weights are then added up over all arms with a common beginning $`A_1,\dots,A_j`$, and each conflict $`(j,i)`$ is charged once, to the common beginning. The number $`k_0`$ contains $`\psi`$ rounded down to multiples of 1/256. The weights of the costs contain the same rounded $`\psi`$, so (8) is a valid bound with that smaller $`\psi`$, and the true $`\Lambda`$ is not smaller.

## 5. All admissible laws at once

**Constraints.** By (1), $`r^6v(q)=1-P(\text{conflict with } q)`$. The conflicts within the first six steps of the past are again exact, and the later ones are bounded as in (b). This gives

```math
r^6v+Nv+\tau=1,\qquad 0\le\tau\le \Theta v,\qquad v\ge0,\qquad \sum_q w_q v_q=1, \qquad (10)
```

with an integer matrix $`N`$, a nonnegative matrix $`\Theta`$ and the class sizes $`w_q`$.

**The right-hand side.** With the words of the last twelve steps, the largest value of $`\psi`$ over the unknown older steps, and (2), one gets $`p(\psi)\le c\cdot v`$ with an explicit vector $`c`$. For this, choose a constant $`h_q`$ for each word $`q`$ of the six most recent steps and write $`\psi\le h_q+(\psi-h_q)^+`$. The first part contributes $`h_q\,v(q)`$. The second part is bounded by (2) in terms of the six oldest steps. Any choice of $`h_q`$ gives a valid bound.

**Duality.** Let $`r\in[a,b]`$ with $`\rho\le a`$. Put $`K=a^6I+N`$ and $`\Theta'=\Theta+(b^6-a^6)I`$ with the identity matrix $`I`$. Let $`g`$ be a vector with negative part $`g^-`$ and $`\lambda`$ a number. Then

```math
gK-g^-\Theta'+\lambda w\ \ge\ k\qquad\Longrightarrow\qquad k\cdot v\le\sum_q g_q+\lambda \qquad (11)
```

for every $`v`$ that satisfies (10) for some $`r\in[a,b]`$. The left inequality is meant in every entry.

The program applies this to $`k=(a/\rho)^{M-1}(U-a)\,c+\kappa`$. The function $`(r/\rho)^{M-1}(U-r)`$ decreases for $`r\ge\rho`$, because $`(M-1)(U-\rho)\lt \rho`$. So if the bound in (11) is below $`k_0`$, then (9) fails for every $`r\in[a,b]`$.

**Conclusion.** With $`\rho=4.71947\,(1-10^{-13})`$ this is checked on four intervals that cover $`[\rho,U]`$:

| $`r`$ from | to | upper bound for $`k\cdot v-k_0`$ |
| ---: | ---: | ---: |
| 4.719470 | 4.719942 | −5.52·10⁻⁶ |
| 4.719942 | 4.721358 | −2.88·10⁻⁴ |
| 4.721358 | 4.725133 | −1.14·10⁻³ |
| 4.725133 | 4.731910 | −3.49·10⁻³ |

All are negative. Hence $`r_{24}\notin[\rho,U]`$. Since $`r_{24}\le U`$, we get $`\mu_3\le r_{24}\lt 4.71947`$. ∎

## 6. The finite computation

* **States.** A state of the memory-16 walk is the backward word from the present site into the past, cut off at the longest beginning with $`|q|+\|x(q)\|_1\le16`$, where $`x(q)`$ is its end. Older sites cannot be reached again within the memory. Words are taken up to symmetry, which leaves 12,994,574 states.
* **Polygons.** Each polygon of length $`m=2h`$ is a pair of $`h`$-step words with a common end and no other common site. Words are taken up to symmetry: 39,640, 186,296, 881,147 and 4,162,866 classes for $`h=9,\dots,12`$. For each end site the program stores, for every site, a bit set of the words that visit it. The union of these sets along an arm gives all words that meet the arm. A tree over common beginnings avoids repeated unions.
* **Independent count.** The numbers of polygons agree with the known values, and the program stops if they do not:

| length $`m`$ | polygons up to translation (rooted directed ones divided by $`2m`$) |
| ---: | ---: |
| 18 | 108,088,232 |
| 20 | 1,768,560,270 |
| 22 | 29,764,630,632 |
| 24 | 512,705,615,350 |

## 7. Rounding

The combinatorial part uses integers: bit sets, counts, and values of $`\psi`$ as integers from 0 to 256. Matrix products of these integers are taken in single precision only if all sums stay below $`2^{24}`$, and in double precision below $`2^{53}`$, so they are exact. The program checks the 32-bit range.

Double precision enters in three places.

1. *The number $`U`$.* Each ratio is a sum of at most six terms and one division. The maximum is multiplied by $`1+10^{-13}`$.
2. *The sums $`k_0,\kappa,\Theta,c`$.* Every one is a sum of nonnegative products. Subtractions occur only between integers. A sum of $`n`$ nonnegative doubles has relative error below $`1.2\cdot10^{-16}\,n`$, and here $`n\lt 3\cdot10^7`$ in total along any chain of additions, so the relative error is below $`4\cdot10^{-9}`$. The program multiplies by $`1\pm10^{-8}`$ in the safe direction. The costs and the gain $`G`$ are kept apart until this has been done.
3. *Duality.* The vector $`g`$ comes from a numerical solver and need not be exact. The program inserts it into (11), measures the largest violation divided by $`w_q`$, and adds it to the bound. This is valid because $`\sum w_qv_q=1`$. A further $`10^{-12}`$ of the sum of the absolute values covers the evaluation of (11).

The smallest margin in section 5 is $`5.52\cdot10^{-6}`$. Without the allowances of items 2 and 3 it changes by $`3.3\cdot10^{-10}`$.

## 8. Checks

These tests are not part of the proof.

| Check | Result |
| --- | --- |
| Exact law $`p`$ for small memories (M, L) = (12, 10), (14, 10), (14, 12) by iteration of the full chain | identity (3) holds to all printed digits; (10) holds with room to spare; the bound for Λ reaches 96.1 %, 94.3 %, 94.1 % of the exact value and never exceeds it |
| 44 random polygons in these cases, bound (6) against the exact $`V(w)`$ | always below; the mean loss is 5 to 7 % |
| Sums of $`\psi`$ over the pairs of arms against direct enumeration, half-lengths 5, 6, 7 | equal |
| Costs collected by common beginnings against direct enumeration of all paths for single random arms, M = 12 to 18 | equal up to the rounding allowance |
| The same with shorter rows, $`h=n/2`$ for loops of length $`n`$, so that paths without a known step occur already for M = 16; 6 random arms B | equal; the first version of the program (see below) fails for 5 of the 6 arms |
| All conflicts $`(j,i)`$ with $`i\ge7`$ at M = 24, with weights that depend only on the arm and on $`j`$, against a closed formula in the known polygon numbers | the costs and $`\Theta`$ agree to 12 digits |
| Gain $`G`$ against direct enumeration | equal |
| Whole program with smaller memories: bounds for $`r_{12}`$, $`r_{14}`$, $`r_{16}`$ | 4.748071, 4.740019, 4.733382; the true values are 4.747525, 4.738631, 4.731909 |
| The same for $`r_{18}`$, $`r_{20}`$ with the test vector of memory 16 | 4.727314, 4.723875; PR 341059 proves 4.72665157 for $`r_{18}`$ with a different method |
| arm64 and emulated x86-64 | the same interval, and the same printed digits in all steps |

**Correction.** The first version of this folder claimed 4.71946. Its program computed the costs of the paths without a known step (section 3b) but did not add them to $`\kappa`$. GuillaumeBAUD-coder and a second reader found this in review. The lost amount, $`6.26\cdot10^{-6}`$, was larger than the margin of that version, so the value 4.71946 was not proved. The program now adds these costs, and the bound is 4.71947. The two tests above that cover this case are new.

## 9. Limits and credits

The bound is one-sided. At small memory the bound (6) loses 4 to 6 % of Λ. If this also holds for $`M=24`$, then $`r_{24}`$ itself is near 4.7187 (an estimate, not a proof), so better costs alone would gain little. The next step needs polygons of length 26.

The finite-memory method is due to Fisher and Sykes (1959), and in this form to [Pönitz and Tittmann](https://doi.org/10.37236/1499). The loss identity and the decomposition of a polygon into two arms were used for this problem by [tgautie, PR 341059](https://github.com/lefttosolve2/open-math-agents/pull/341059), and sharpened by [FMP-engineer, PR 344263](https://github.com/lefttosolve2/open-math-agents/pull/344263). No code of these contributions was used. The polygon numbers can be compared with [OEIS A001413](https://oeis.org/A001413). The numerical estimate is from [Clisby](https://arxiv.org/abs/1302.2106).

Prepared with Claude Code (claude-opus-5-6) for @detochenko.

**Regression check for the empty word.** Before the recurrence in `finish`, the verifier independently sums the contributions of all seven suffix lengths for each of the 6⁶ words. It checks equality with the propagated vector before grouping by symmetry. The length-zero cost enters every sum. The final interval test also remains active with Python assertions disabled.
