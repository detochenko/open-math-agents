# Certified enclosure for the square-lattice XY BKT transition temperature (upper end 500/547)

For the nearest-neighbor classical XY (plane rotator) model on $`\mathbb Z^2`$ with unit coupling and free-boundary infinite-volume limit ([problem page](https://lefttosolve.com/physics/p/planar-xy-model-bkt-temperature)), this submission certifies the exact rational enclosure

```math
\boxed{
  \frac{500000000000000000}{1248490315294901413}
  \;\le\; T_c \;\le\;
  \frac{500}{547}
}
```

(outward-rounded to 15 decimal places: $`[0.400483683273023,\; 0.914076782449726]`$). The exact transition temperature $`T_c = 1/\beta_c`$ remains open.

* **Upper bound $`T_c \le 500/547`$ ($`\beta_c \ge B = 547/500 = 1.094`$).** This improves the best open upper end $`1000/1091 \approx 0.916590`$ of [#323860](https://github.com/lefttosolve2/open-math-agents/pull/323860) (magnusbjorklof) by $`1500/596777 \approx 0.0025135`$, and the previous version of this pull request ($`100/109 \approx 0.917431`$).
* **Lower bound** unchanged: the endpoint of [#297655](https://github.com/lefttosolve2/open-math-agents/pull/297655) (rongou-1). Better lower ends are claimed in other open pull requests; this one does not compete with them.

## What this version changes

The strip criterion of Part I, Sections 1 to 3 is that of [#270384](https://github.com/lefttosolve2/open-math-agents/pull/270384) and [#302858](https://github.com/lefttosolve2/open-math-agents/pull/302858). A larger $`B`$ needs a wider strip, and there the old overlap estimate fails: it compares two powers $`T_t^Sf`$ and $`T_0^S\delta`$ and loses a factor $`\|T_t\|_2/\lambda_0`$ in each of the $`S`$ steps. This version replaces that part of the proof.

1. **Overlap through the untilted matrix.** Lemma A in Section 4 shows $`\langle p, f\rangle \ge \langle p_0, f\rangle`$ for the Perron vectors of the tilted and the untilted matrix. Together with (6) the overlap follows from quantities of the symmetric matrix $`T_0`$ alone. The two-slab inequality, the symmetrized source and the bound for $`\|T_t\|_2`$ are gone.
2. **Shifted certified chains.** Errors are propagated by pairing with the Perron vector instead of taking norms, which allows steps with $`T - x`$ (Section 4, (7)). A few shifted steps replace many powers.
3. **Block-circulant Gram enclosure.** `gram_circ` stores eight $`r \times r`$ blocks instead of one $`8r \times 8r`$ matrix. This makes rank 276 at $`K = 192`$ affordable (Section 5, item 4).
4. **Residual test.** It uses the optimal multiple $`\alpha_c`$ of the source, and the slack $`El - \mu`$ of each slice.
5. **Untrusted search.** Real transforms over $`\mathbb Z_8`$, single-site sweeps with Chebyshev shifts, and a gradual increase of the rank.

Two ideas are taken from [#323860](https://github.com/lefttosolve2/open-math-agents/pull/323860), which itself builds on the previous version of this pull request: the partition of the interval for $`\lambda_0`$ into slices, and the start of the cap contraction from an exact positive short product. That submission also groups the cyclic sums of the Gram computation by diagonals; `gram_circ` goes one step further and keeps the stored matrix itself block circulant.

What limits $`B`$ now is the time limit of the sandbox together with the margin of the last test. With the same strip the gap between $`E`$ and $`\lambda_t/\lambda_0`$ closes at about $`B = 1.0958`$ (untrusted estimate). With longer chains and rank 300 the same program also certifies $`B = 2189/2000 = 1.0945`$ ($`T_c \le 2000/2189 \approx 0.913659`$, residual ratio $`0.944`$, 284 s instead of 209 s on Apple arm64), but the sandbox needs about 2.2 times the local time, which would exceed its limit of 600 s, so this is not claimed here. A trial at $`K = 200`$, $`B = 1.095`$, rank 300 failed with the residual ratio $`1.07`$.

## Attribution

This submission is self-contained, so its verification does not depend on another pull request. It builds on Apache-2.0 submissions in this repository:

1. **Upper bound.** The program descends from `treybeathard-jpg`, [#302858](https://github.com/lefttosolve2/open-math-agents/pull/302858) (revision `d633dd25`), which adapted `nikcron-1`, [#270384](https://github.com/lefttosolve2/open-math-agents/pull/270384), which builds on [#227378](https://github.com/lefttosolve2/open-math-agents/pull/227378) and [#262656](https://github.com/lefttosolve2/open-math-agents/pull/262656). It uses the critical coefficient gap of the September 24, 2026 preprint *The critical correlation exponent of the planar XY model* together with [van Engelenburg and Lis, Theorem 1](https://arxiv.org/abs/2110.09465) and [Aizenman, Harel, Peled and Shapiro, Appendix C](https://arxiv.org/abs/2110.09498). Retained from #270384: the diagonal mod-8 strip reduction, the finite comparison inequalities, `gram_plain`, and the affine-test proof in the Appendix. Retained from #302858: the exact positive cap $`C_7/C_6`$ (`pos_ip_t`, `pos_ip_tt`), the balanced positive prefixes (`scale_pos`), the idea of the cap contraction, and the factorization of the transfer step behind the Gram enclosure.
2. **Lower bound.** Adapted from `rongou-1`, [#297655](https://github.com/lefttosolve2/open-math-agents/pull/297655), which uses the asymmetric split of `rpinho`, [#226161](https://github.com/lefttosolve2/open-math-agents/pull/226161), and adapts the variance and alternating-arms arguments of `mrcoven94`, [#283494](https://github.com/lefttosolve2/open-math-agents/pull/283494), and `xymoxy`, [#294466](https://github.com/lefttosolve2/open-math-agents/pull/294466), building on [van Engelenburg and Lis](https://arxiv.org/abs/2110.09465), [Aizenman, Harel, Peled and Shapiro](https://arxiv.org/abs/2110.09498), and [Lammers](https://arxiv.org/abs/2012.09687). Its exact-rational checker (`temperature_lower`) runs in about 0.1 s.

---

## Part I. Upper bound $`T_c \le 500/547`$ from critical height fluctuations

### 1. Critical input, conventions, and units

We use the unit-coupling free-box XY Hamiltonian $`-\sum_{\langle xy\rangle}\sigma_x\cdot\sigma_y`$ (each nearest-neighbor bond counted once) at inverse temperature $`b > 0`$. Take a free $`m\times m`$ integer height box (heights $`h\in\mathbb Z`$ modulo common integer shifts) with edge weight $`p_b(j) = e^{-b} I_{|j|}(b)`$ for the integer increment $`j`$ across each bond, and define $`X = \sum \nabla_1 h`$ over all rightward horizontal edges. In the Appendix we give a self-contained proof (adapted from Sections 2 and 6 of the September 24, 2026 critical correlation exponent preprint, using only affine tests and the nonsharp polynomial critical bound $`G_{\beta_c}(0, ne_1) \ge 1/(8n)`$ of [van Engelenburg and Lis, Theorem 1](https://arxiv.org/abs/2110.09465)) that

```math
a(\beta_c) \;:=\; \lim_{m\to\infty}\frac{1}{m^2}\mathrm{Var}_{\beta_c}(X) \;\ge\; \frac{2}{\pi}. \qquad (1)
```

In the $`2\pi h`$ normalization of that preprint, the free coefficient is $`4\pi^2 a(\beta_c) \ge 8\pi`$. By the exponential/polynomial dichotomy in van Engelenburg and Lis, Theorem 1, the horizontal mass threshold equals $`\beta_c`$ in the problem statement.

### 2. Finite comparisons including modular constraints

Following [Aizenman, Harel, Peled and Shapiro, Appendix C](https://arxiv.org/abs/2110.09498) and Lemma 2.2 of the critical exponent preprint: for a positive definite precision matrix $`P`$ and a subgroup $`M`$ of a finite-dimensional integer lattice, write $`Z_M(r, u) = \sum_{x\in r+M} \exp(-\tfrac12 x^T P x + u^T x)`$ and $`F(u) = Z_M(0, u)/Z_M(0, 0)`$. Changing variables to $`x+y, x-y`$ (which range independently over each coset of $`2M`$ in $`M`$) and applying Cauchy–Schwarz over cosets yields $`F(u)F(v) \le \sqrt{F(u+v)F(u-v)}`$. Differentiating twice in $`v`$ at $`0`$ shows that tilted covariance dominates centered covariance, hence $`\log F(u) \ge \tfrac12\mathrm{Var}(u^T x)`$, and differentiating along an increase of $`P`$ shows $`F`$ and centered variances decrease with increasing precision. Moreover, for any supergroup $`M \subseteq N`$ and shift $`r`$, pairing opposite cosets $`c, -c \in N/M`$ via AM–GM gives

```math
\frac{Z_M(r, u)}{Z_M(0, 0)} \;\le\; \frac{Z_N(r, u)}{Z_N(0, 0)}, \qquad (2)
```

with **untilted** denominators. Replacing each independent increment of law $`p_b`$ by a sum of $`n`$ independent integers with weights $`(b/(2n))^{j^2}`$ (whose one-step transform is $`1 + b(\cosh t - 1)/n + O_t(n^{-2})`$) and taking $`n\to\infty`$ at fixed finite graph size (justified by uniform exponential tails and Fourier inversion) transfers all three inequalities—monotonicity of centered variance in $`b`$, $`\log\mathbb E e^{u^T x} \ge \tfrac12\mathrm{Var}(u^T x)`$, and (2)—to $`p_b`$ increments, including exact equalities and modular congruence constraints.

### 3. Diagonal strip reduction and transfer matrix

Orient box edges right and down and let $`S_m`$ be the sum of all increments. By axis symmetry, $`\mathrm{Var}(S_m) = 2\mathrm{Var}(X)`$ over $`\approx 2m^2`$ edges. Assume for contradiction that $`\beta_c \le B = 547/500`$. By (1) and monotonicity in $`b`$, the limiting variance per edge at $`B`$ is at least $`2/\pi`$.

Set $`K = 192`$, $`D = 2K + 1 = 385`$, $`Q = 8`$, and $`e^t = 101/100`$. Using transverse coordinate $`x + y`$ and time $`x - y`$, partition the plane into diagonal strips of width $`D`$ edges per transition and subdivide time into blocks of $`r`$ transitions ($`rD`$ edges per block). Retain all complete blocks inside the $`m\times m`$ box ($`O_{r,D}(m)`$ leftover edges) and release all constraints except that increments within each retained block form a gradient **modulo $`Q = 8`$**. Applying (2) with zero shift to $`\mathbb E \exp(t S_m)`$, using the log-transform lower bound, and letting $`m\to\infty`$ gives

```math
\frac{D t^2}{\pi} \;\le\; \frac{1}{r}\log M_r(t), \qquad M_r(t) = \frac{\mathbf 1^T T_t^r \mathbf 1}{\mathbf 1^T T_0^r \mathbf 1}. \qquad (3)
```

Each slice has $`K + 1 = 193`$ vertices; each transition is a zigzag with forward edges $`u_i v_i`$ ($`0 \le i \le K`$, residue $`l_i`$) and $`u_{i+1} v_i`$ ($`0 \le i < K`$, residue $`r_i`$). The old transverse differences are $`x_i = u_{i+1} - u_i = l_i - r_i \pmod Q`$, and the new slice is read in reverse order: $`z_i = y_{K-1-i} = v_i - v_{i+1} = r_i - l_{i+1} \pmod Q`$. A sequence of edge residues forms a mod-$`Q`$ gradient if and only if successive slice differences match. With common edge scale $`C_{\text{scale}} = 697/1000`$ (which cancels in $`M_r(t)`$) and

```math
w_t(d) \;=\; C_{\text{scale}} \sum_{j \equiv d \pmod Q} I_{|j|}(B)\, e^{tj},
```

the transfer matrix $`T_t \in \mathbb R_{>0}^{Q^K \times Q^K}`$ has entry $`T_t(y, x)`$ equal to the sum of $`w_t(l_0)\prod_{i=0}^{K-1} w_t(r_i) w_t(l_{i+1})`$ over all residue assignments matching $`x, y`$. Letting $`\lambda_t > 0`$ be the Perron root of $`T_t`$, we have $`\lim_{r\to\infty} r^{-1}\log M_r(t) = \log(\lambda_t/\lambda_0)`$. Thus certifying

```math
\lambda_t \;<\; E\lambda_0, \qquad E = \frac{5061037}{5000000} < \exp\!\left(\frac{D t^2}{\pi}\right), \qquad (4)
```

contradicts (3) and proves $`\beta_c > B`$, i.e., $`T_c < 500/547`$.

Reversing the zigzag and negating every residue exchanges $`x`$ and $`y`$, so $`T_t^T = T_{-t} = R T_t R`$ where $`(R\psi)_x = \psi_{-x \bmod Q}`$. Hence $`T_0`$ is symmetric with $`\|T_0\|_2 = \lambda_0`$. `compute_constants` certifies $`E < \exp(D t^2/\pi)`$ in exact rationals using alternating log series, Machin's formula for $`\pi`$, and a Taylor polynomial of $`\exp`$ with positive terms, checking $`\log_{\text{lo}} > 0`$ and $`0 < D\log_{\text{lo}}^2/\pi_{\text{hi}} < 1`$.

### 4. Overlap with the Perron vector

Let $`f = 2^{-K}\mathbf 1`$, $`\delta = e_0`$, and $`C_j = \delta^T T_0^j f`$. Let $`p_0`$ be the positive unit Perron vector of $`T_0`$, $`p`$ the positive unit left Perron vector of $`T_t`$, and $`q = Rp`$ the right one.

**Bounds from released constraints.** Releasing the matching constraint $`j`$ steps from a fixed end $`x`$ in an arbitrarily long untilted strip gives, by (2),
```math
\frac{p_0(x)}{p_0(0)} \;\le\; \frac{(T_0^j f)_x}{C_j} \qquad (j \ge 1). \qquad (5)
```
This is the starting point of [#270384](https://github.com/lefttosolve2/open-math-agents/pull/270384) and [#302858](https://github.com/lefttosolve2/open-math-agents/pull/302858). We use three consequences. Summing (5) against $`T_0(0,x)`$ gives $`\lambda_0 \le C_{j+1}/C_j`$. Euclidean norms give $`p_0(0) \ge C_j/\|T_0^jf\|_2`$. Multiplying (5) by $`p_0(x)`$ and summing over $`x`$ gives $`1 \le p_0(0)\,\lambda_0^j\langle p_0, f\rangle/C_j`$, that is
```math
\langle p_0, f\rangle \;\ge\; \frac{C_j}{\lambda_0^j\, p_0(0)} \qquad (j \ge 1). \qquad (6)
```

**Lemma A (the tilt increases the overlap with $`f`$; new).** $`\langle p, f\rangle \ge \langle p_0, f\rangle`$.

*Proof.* Take $`2n`$ transitions and require that the new slice of each transition equals the old slice of the next one, cyclically. The first $`n`$ transitions have tilt $`t`$ and the others tilt $`-t`$. The edge increments that satisfy these conditions modulo $`Q`$ form a subgroup $`M`$. Let $`N \supset M`$ be the subgroup without the two matching conditions between the halves. Inequality (2) with zero shift is
```math
\frac{\mathrm{tr}(T_{-t}^n T_t^n)}{\mathrm{tr} T_0^{2n}} \;\le\; \frac{(\mathbf 1^T T_{-t}^n\mathbf 1)(\mathbf 1^T T_t^n\mathbf 1)}{(\mathbf 1^T T_0^n\mathbf 1)^2} .
```
Divide both sides by $`(\lambda_t/\lambda_0)^{2n}`$ and let $`n \to \infty`$. All matrices are positive, so $`\lambda_t^{-n}T_t^n \to q p^T/\langle p, q\rangle`$, and the transpose $`\lambda_t^{-n}T_{-t}^n \to p q^T/\langle p,q\rangle`$. Also $`\langle\mathbf 1, q\rangle = \langle\mathbf 1, p\rangle`$. The left side tends to $`\langle p, q\rangle^{-2}`$ and the right side to $`\langle p,\mathbf 1\rangle^4\langle p,q\rangle^{-2}\langle p_0,\mathbf 1\rangle^{-4}`$. Hence $`\langle p_0,\mathbf 1\rangle \le \langle p, \mathbf 1\rangle`$. $`\square`$

Earlier versions compared $`\langle p, T_t^Sf\rangle`$ with $`T_0^S\delta`$ through a two-slab inequality and needed a bound for $`\|T_t\|_2/\lambda_0`$, which enters with the power $`S`$. Lemma A and (6) reduce everything to the symmetric matrix $`T_0`$, and no norm of $`T_t`$ is needed.

**Certified chains (Lemma B).** A *chain* for a matrix $`T`$ is a sequence of tensor trains $`v_0, \dots, v_n`$ with rational shifts $`x_i`$, scales $`\ell_i > 0`$ and errors $`e_i`$ such that $`\|v_i\|_2 \le U = 1.000001`$ for $`i \ge 1`$ and
```math
T v_{i-1} - x_i v_{i-1} = \ell_i (v_i + r_i), \qquad \|r_i\|_2 \le e_i . \qquad (7)
```
Let $`\pi^T T = \lambda\pi^T`$ with $`\|\pi\|_2 = 1`$, and let $`m \le \lambda`$ with $`m > x_i`$ for all $`i`$.

* *Backwards* (`start_above`). Put $`\bar q_n = U`$ and $`\bar q_{i-1} = \ell_i(\bar q_i + e_i)/(m - x_i)`$. Then $`\langle\pi, v_{i}\rangle \le \bar q_{i}`$ for all $`i`$; in particular $`\langle\pi, v_0\rangle \le \bar q_0`$.
* *Forwards* (`end_below`). Let $`\langle \pi, v_0\rangle \ge \underline q_0 > 0`$ and $`\underline q_i = (m - x_i)\underline q_{i-1}/\ell_i - e_i`$. If all $`\underline q_i > 0`$, then $`\langle\pi, v_n\rangle \ge \underline q_n`$.

Both follow from $`(\lambda - x_i)\langle\pi, v_{i-1}\rangle = \ell_i(\langle\pi, v_i\rangle + \langle\pi, r_i\rangle)`$ by induction, since the bounds are positive and monotone in $`\lambda`$. For $`x_i = 0`$ and $`\|T\|_2 \le M`$ one also has
```math
T^i v_0 = s_i(v_i + r), \quad s_i = \ell_1\cdots\ell_i, \quad \|r\|_2 \le g_i(M), \qquad g_i(M) = e_i + M g_{i-1}(M)/\ell_i \qquad (8)
```
(`power`). All of these recursions are evaluated with rationals that are rounded outward to 160 bits.

The shifts are the reason for (7). The spectrum of $`T_0/\lambda_0`$ below the Perron value reaches from about $`-0.987`$ to about $`0.975`$ at $`K = 192`$. A few steps with shifts near both ends remove the slowest modes, where unshifted powers need many more steps. The choice of the shifts is untrusted.

The program builds three chains: `da` for $`T_0`$ from $`\delta`$ ($`42`$ steps, the last $`2`$ shifted), `db` for $`T_0`$ from $`f`$ ($`52`$ unshifted steps), and `du` for $`T_t`$ from $`f`$ ($`19`$ steps, the last $`7`$ shifted). The first $`k_{\text{ex}} = 2`$ steps from $`\delta`$ and $`k_{\text{ex}} = 3`$ steps from $`f`$ are nonnegative exact images, divided uniformly over all $`K`$ cores by $`s_{\text{core}} \in (0.05, 10)`$, which gives the exact rational factor $`\ell_i = F(s_{\text{core}})^K`$. They are treated as one combined step with the matrix $`T^{k_{\text{ex}}}`$, the scale $`\ell_1\cdots\ell_{k_{\text{ex}}}`$ and the error $`10^{-9}`$ (Section 5, item 6). In the recursions this is the same as $`e_i = 0`$ for $`i < k_{\text{ex}}`$ and $`e_{k_{\text{ex}}} = 10^{-9}`$, and intermediate vectors of the prefix are never used. For every later step `gram_circ` bounds $`\|T v_{i-1} - x_iv_{i-1} - \ell_iv_i\|_2`$ and `gram_plain` bounds $`\|v_i\|_2`$.

**The bounds.** Suppose for contradiction that $`\lambda_t \ge E\lambda_0`$.

* **Lower bound on $`\lambda_0`$.** For a trial vector $`z`$, `gram_plain` gives $`\|z\|_2^2 \le z_2`$ and `gram_circ(..., side=-1)` gives $`\|T_0 z\|_2^2 \ge y_2`$. Checking $`z_2 > 0`$, $`y_2 > 0`$, $`b_* = \text{LOW} > 0`$, and $`y_2 > b_*^2 z_2`$ proves $`\lambda_0 = \|T_0\|_2 \ge b_*`$. Put $`L = Eb_*`$.
* **First cap on $`\lambda_0`$.** We have $`T_0f = (\sum_l w_0(l))\prod_{i=0}^{K-1}b_0(z_i)`$ with $`b_0(z) = \tfrac12\sum_lw_0(l)w_0(l+z)`$, since summing over unconstrained old differences decouples the sites. So $`T_0^2\delta`$ and $`T_0^3f`$ are nonnegative tensor trains of bond at most 64. As in #302858, `pos_ip_t` gives $`C_6 \ge c_6^- > 0`$ and `pos_ip_tt` gives $`c_7^- \le C_7 \le c_7^+`$ with $`c_7^- > 0`$, and $`\lambda_0 \le C_7/C_6 \le M_0 := \mathrm{up}(c_7^+/c_6^-)`$.
* **Contraction of the cap.** Let $`M \ge \lambda_0`$ be a certified cap and $`j = r_a + r_b`$. By (8) for `da` and `db` with this $`M`$,

  $`\displaystyle C_j = \langle T_0^{r_a}\delta, T_0^{r_b}f\rangle \;\ge\; c := s^a_{r_a}s^b_{r_b}\big[d - U(g^a + g^b) - g^ag^b\big], \qquad d \le \langle v^a_{r_a}, v^b_{r_b}\rangle,`$

  and $`p_0(0) \ge c/(s^b_j(U + g^b_j)) =: p_{0}^-`$ if $`c > 0`$. If $`\lambda_0 \ge m`$ for some $`m < M`$, then `start_above` for `da` gives $`p_0(0) = \langle p_0,\delta\rangle \le \bar q_0(m)`$. Whenever $`\bar q_0(m) < p_0^-`$ this is a contradiction and $`m`$ is a new cap. There is no circularity, because $`p_0^-`$ uses only the old cap. The program does this for the pairs $`(0,7), (6,6), (8,8), (12,12), (26,26)`$ in this order. The first pair uses the exact positive bound $`c_7^-`$; starting from an exact positive $`C_j`$ is an idea of [#323860](https://github.com/lefttosolve2/open-math-agents/pull/323860). The result is $`\lambda_0 < M_{\text{cap}}`$.
* **Overlap on slices of $`\lambda_0`$** (the slicing is due to [#323860](https://github.com/lefttosolve2/open-math-agents/pull/323860)). Divide $`[b_*, M_{\text{cap}}]`$ into 64 closed intervals with the rational end points $`b_* + (M_{\text{cap}} - b_*)(i/64)^2`$, and let $`[l, r]`$ be one that contains $`\lambda_0`$. The bound above for $`j = 40 + 52`$ with $`M = r`$ gives $`C_j \ge c(r)`$, which is checked to be positive, and $`p_0(0) \le \bar q_0(l)`$. By (6) and Lemma A

  $`\displaystyle \langle p, f\rangle \;\ge\; \langle p_0, f\rangle \;\ge\; \frac{c(r)}{r^j\,\bar q_0(l)} ,`$

  and `end_below` for the chain `du` with $`\pi = p`$ and $`m = El \le \lambda_t`$ gives $`\langle p, h\rangle \ge P(l) > 0`$, where $`h`$ is the last vector of `du`.
* **Decisive residual inequality.** Let $`v`$ be the final trial vector, let $`\mu < L`$ be a binary64 number and let $`\alpha_c > 0`$ be the exact value of the binary64 number `ac`. The program certifies $`\|v - \tfrac54h\|_2 \le \Delta`$ with $`\Delta < \tfrac54P(l)`$ on every slice. So $`\langle p, v\rangle \ge \tfrac54P(l) - \Delta > 0`$, and with $`\lambda_t - \mu \ge El - \mu > 0`$

  $`\displaystyle \|T_t v - \mu v + \alpha_c h\|_2 \;\ge\; (\lambda_t - \mu)\langle p, v\rangle + \alpha_c\langle p, h\rangle \;\ge\; (El - \mu)\big(\tfrac54P(l) - \Delta\big) + \alpha_cP(l).`$

  `gram_circ` gives an upper bound of the left side that is smaller than the right side on every slice. This contradicts $`\lambda_t \ge E\lambda_0`$ and establishes (4).

**Choice of $`\alpha_c`$ (only for efficiency).** The vector $`v`$ is computed as an approximate solution of $`(\mu - T_t)v = \alpha h`$ with a smaller $`\alpha`$. If the residual $`\rho`$ of that equation is nearly orthogonal to $`h`$ and $`\|h\| \approx 1`$, then $`\|T_tv - \mu v + \alpha_c h\|^2 \approx \rho^2 + (\alpha_c - \alpha)^2`$. The quotient by $`\alpha_c^2`$ is smallest at $`\alpha_c = \alpha + \rho^2/\alpha`$, and the test becomes about $`\rho < \alpha P/\sqrt{1 - P^2}`$ instead of $`\rho < \alpha P`$. The proof uses only the certified inequality for the actual $`\alpha_c`$.

### 5. Floating-point semantics and complete mixed absolute-relative error budget

All trial-generation routines (`compress`, `balance`, `padded`, `grow`, `relax`, `sweep`, `lqr`, `nodes`, RNG perturbations; partly in `float32`) are untrusted proposals; every proof-bearing inequality passes through the verified routines below and exact `fractions.Fraction` comparisons.

**Arithmetic model:** We assume IEEE 754 `binary64` (`np.finfo(np.float64).eps == 2**-52`, unit roundoff $`u = 2^{-53}`$), round-to-nearest-even, and conventional full-precision `binary64` dot products and reductions (arbitrary binary summation tree, optional FMA, no Strassen/Winograd or reduced-precision matrix multiplication). Every elementary operation incurs relative error $`\le u`$ plus an additive underflow/subnormal charge $`\le 10^{-300}`$.

1. **Bessel weights (`coefficients`):** For each $`n \in [-30, 30]`$, `coefficients` sums $`(B/2)^{|n|+2j}/(j!(|n|+j)!)`$ through $`j = 23`$ in exact rationals; twice the $`j = 24`$ term bounds the $`j`$-tail. For $`|n| \ge 31`$, the $`j`$-sum is at most twice its $`j = 0`$ term and the geometric ratio is $`< 1/2`$, so $`8 (B\max(z, 1/z)/2)^{31}/31!`$ bounds both $`|n|`$ tails. Each stored `float64` weight $`w[d]`$ is verified in exact rationals to lie in $`(10^{-3}, 1)`$ and satisfy $`(1 - 2^{-51})w[d] \le w_{\text{true}}[d] \le (1 + 2^{-51})w[d]`$ (relative error $`\le 4u`$).
2. **Vectors that enter the certificate.** Every chain vector, the source $`h`$ and the trial vector $`v`$ are used exactly as stored. `float32` cores are converted to `float64` without error before they are certified. The multiples $`-x_i`$, $`-\ell_i`$, $`-\mu`$ and $`\alpha_c`$ are binary64 numbers, and the rational recursions use their exact values. `combined_plain` scales only the leading core $`1`$, so $`v - \tfrac54h`$ and $`a \pm b`$ are formed exactly.
3. **Plain Gram enclosure (`gram_plain`):** Identical to [#270384](https://github.com/lefttosolve2/open-math-agents/pull/270384), with explicit invariant checks: `side in (-1, 1)`, length $`K+2`$, finite `float64` cores with physical dimensions $`(1, Q, \dots, Q, 1)`$, $`0 < m, n \le 2400`$, $`|c| < 10^{15}`$, $`|X| < 10^{100}`$, and nonnegative finite row majorants $`r`$. Diagonal padding $`4(m + 32) u\,r + 10^{-135}`$ encloses the symmetric step error by diagonal dominance and preserves the Loewner order.
4. **Block-circulant Gram enclosure (`gram_circ`, new).** The routine bounds $`\|T_wv + \sum_k c_kU_k\|_2^2`$ from above (`side=1`) or below (`side=-1`). At site $`s`$ let $`g = v_{K-1-s}`$ with entries $`g[a] \in \mathbb R^{r_{\text{out}}\times r_{\text{in}}}`$, $`a \in \mathbb Z_8`$, and let $`U_k(z)`$ be the core of the $`k`$-th extra train. As in [#302858](https://github.com/lefttosolve2/open-math-agents/pull/302858) the core of the combined train is

   $`\displaystyle A(z) = D(z)\mathrm{diag}(B, I), \qquad D(z) = \mathrm{diag}(P_zW_z, U_1(z), \dots, U_p(z)),`$

   with $`(P_zW_z)_{(q,\gamma),(q',\gamma)} = \delta_{q',\,z+q}\,w[q']w[q]`$ and $`B_{(q,\gamma),(l,\alpha)} = g[l-q]_{\alpha\gamma}`$.
   * **Reduction.** Let $`X`$ be the Gram matrix of the first sites, with blocks $`X_{00}[q,q']`$, $`X_{0k}[q]`$, $`X_{kl}`$. A direct calculation gives

     $`\displaystyle \sum_z D(z)^TXD(z) = \mathrm{diag}(W, I)\,N\mathrm{diag}(W, I), \qquad W = \mathrm{diag}(w[q]) \otimes I,`$

     $`\displaystyle N_{00}[q,q'] = C_{q'-q},\quad C_d = \sum_j w_jw_{j+d}X_{00}[j,j+d],\quad N_{0k}[q] = \sum_j w_jX_{0k}[j]\,U_k(q-j),\quad N_{kl} = \sum_z U_k(z)^TX_{kl}U_l(z).`$

     So the leading $`8r\times 8r`$ block of $`N`$ is block circulant and is given by eight $`r \times r`$ matrices. The program stores $`N`$ and not $`X`$.
   * **One step.** With $`\kappa_{e,d,m} = \sum_q w_{e+q}w_{e+q+d}w_qw_{q-m}`$ the next leading block is

     $`\displaystyle C'_d = \sum_e\Big(\sum_m \kappa_{e,d,m}\,g[e+m]\,C_m\Big)g[e+d]^T ,`$

     and the extras follow from $`Y_{0k}[l] = \sum_q w_q\,g[l-q]N_{0k}[q]`$, $`N'_{0k}[q] = \sum_j w_jY_{0k}[j]\,U'_k(q-j)`$, $`N'_{kl} = \sum_z U'_k(z)^TN_{kl}U'_l(z)`$. For $`C'`$ this needs $`64 + 5\cdot 8`$ products of $`r\times r`$ matrices, since $`C'_{-d} = C_d'^T`$, instead of two products of $`8r \times 8r`$ matrices. The terminal value is $`\sum_dC_d + 2\sum_{k,l}w_lY_{0k}[l] + \sum_{k,l}N_{kl}`$.
   * **Order.** The exact map $`\mathcal T: N \mapsto N'`$ is a congruence followed by a sum of congruences, so it is linear and preserves the Loewner order. If $`\tilde N`$ is the computed symmetric image of the stored matrix $`\bar N`$ and the row sums of $`|\tilde N - \mathcal T(\bar N)|`$ are at most $`\varrho`$, then $`\tilde N + \mathrm{diag}\,\varrho \ge \mathcal T(\bar N) \ge \mathcal T(N)`$ for the upper side, and likewise with reversed signs for the lower side. The padding of the leading block is the maximum over $`q`$, so the block stays circulant. Positivity of $`\bar N`$ is not needed.
   * **Row sums.** All products are ordinary matrix products with short inner dimension, followed by sums of at most eight terms. With $`|\cdot|`$ entrywise, $`\mathbf 1`$ the vector of ones and $`u' = 1.02\,u`$ (which covers second order terms and the rounding of the majorants), the program uses the following. An inner sum of length $`m`$ is split into $`c = \lceil m/n_b\rceil`$ parts that are computed as separate matrix products and then added, so that a term passes through at most $`\nu(m) = \lceil m/c\rceil + c - 1`$ roundings. The part length is $`n_b = 32`$ for the chains, $`80`$ for the final residual and $`112`$ for the lower bound on $`\lambda_0`$.
     1. leading block: $`(2\nu(r_{\text{in}}) + 64)u'\sum_{e,d,m}\kappa_{e,d,m}|g[e+m]|\,|C_m|\,|g[e+d]|^T\mathbf 1`$. The first order count is $`26`$ for $`\kappa`$ (weights $`16`$, products $`3`$, sum $`7`$), $`8`$ for the combination over $`m`$, $`2\nu(r_{\text{in}})`$ for the two products, $`7`$ for the sum over $`e`$, and $`2`$ for symmetrization and the padded diagonal;
     2. mixed blocks: $`(\nu(r_{\text{in}}) + \nu(e_{\text{in}}) + 64)u'`$ times the same expression with absolute values, by rows and by columns (count $`\nu(r_{\text{in}}) + \nu(e_{\text{in}}) + 27`$);
     3. extra blocks: $`(e_k + e_l + 24)u'\sum_z|U'_k(z)|^T|N_{kl}|\,|U'_l(z)|\mathbf 1`$ (count $`e_k + e_l + 9`$).

     The initial matrix gets $`32u'\sum_dC_d`$, and the terminal sum gets the row sums of the last step plus $`64u'`$ times the sum of the absolute values.
   * **Fast mode.** For the chain steps marked by a negative rank in the program, where the defect itself is much larger than the rounding errors, the two cyclic convolutions of the mixed blocks are computed through $`x^8 - 1 = (x-1)(x+1)(x^2+1)(x^4+1)`$ with 22 instead of 64 block products. Put $`\hat a = \sum_z|a_z|`$. Every partial product is bounded by $`\hat a\hat b`$, and the four parts are recombined with weights $`\tfrac18, \tfrac18, \tfrac14, \tfrac12`$, so each output block has error at most $`(4n + 16)u\,\hat a\hat b`$, where $`n`$ is the inner dimension of one block. This bound holds for each residue separately. Row sums therefore use $`\hat g\hat N\hat U\mathbf 1`$ with $`\max_qw_q^2`$, and column sums, which add eight residues, carry a factor $`8`$. The factor is $`(4r_{\text{in}} + 4e_{\text{in}} + 64)u'`$, without splitting.
   * **Ranges and underflow.** `check_cores` checks the shapes, finiteness and $`|g|, |U_k| < 10^{15}`$ of all cores, `check_weights` checks $`w \in (10^{-3}, 1)`$, and every stored block is checked to be finite and below $`10^{100}`$. As in #302858, an absolute error of $`10^{-300}`$ per operation then contributes less than $`10^{-155}`$ to a row sum. The padding contains $`10^{-135}`$ for it.
   * **Test.** Outside of `run.py` the routine was compared with exact rational arithmetic in 72 cases (random small trains, zero to two extras, both modes, part lengths 1 and 2, the weights moved to the ends of their enclosures). No enclosure was violated, on either side. The largest actual error was 0.032 of the padding.
5. **Positive contractions `pos_ip_t` and `pos_ip_tt` ($`C_6`$ and $`C_7`$):** The positive trains `a2` $`= T_0^2\delta`$ and `u3` $`= T_0^3f`$ are built from nonnegative entries ($`1`$ or $`1/2`$) via at most three `image` operations and one $`b_0`$ product, with verified weights $`w_0 \in (10^{-3}, 1)`$ (relative error $`\le 4u`$) and length-8 boundary sums. Every nonzero entry of `a2` and `u3` is normal ($`\gg 10^{-200}`$) with relative error $`< 10^{-12}`$ (structural zeros stay zero), and all cores are checked to be finite, nonnegative, $`< 10^{10}`$, with bonds $`\le 64`$ (so $`Q r \le 512`$). In `pos_ip_t` and `pos_ip_tt`, every site contraction has inner dimension $`\le 512`$ ($`\le 1100`$ elementary rounding nodes per term), so $`(1 + 10^{-12})^2 / (1 - 1100 u) - 1 < 2.13\times 10^{-12} \ll 10^{-11}`$, leaving ample headroom in the per-site factor $`(1 \pm 10^{-11})`$ for padding arithmetic and initial weights. Positive maps preserve componentwise inequalities (including clipping lower bounds at $`0`$), so applying $`(1 \pm 10^{-11})`$ and $`\pm 10^{-150}`$ at every site propagates the enclosure across all $`K = 192`$ sites; with core bounds $`< 10^{10}`$ and checked intermediate bounds $`< 10^{100}`$, local underflow is $`\ll 10^{-150}`$. Terminal reductions are performed in **exact `Fraction` arithmetic**: `pos_ip_t` sums the final 8 entries as exact `Fraction`s, and `pos_ip_tt` evaluates $`\sum_{i,j} F(w_i) F(X_{ij}) F(w_j)`$ exactly and multiplies by $`1 \pm 10^{-13}`$ to absorb the terminal weight error $`(1 \pm 4u)^2`$.
6. **Direct positive prefix (`scale_pos`):** On $`i \le k_{\text{ex}}`$ ($`k_{\text{ex}} = 2`$ for $`\delta`$, $`3`$ for $`f`$), the vector $`b_0`$ (`half_corr`) is evaluated directly via `w @ np.roll(w, -j)`. Each core is nonnegative, has exact rational weight errors $`\le 4u`$, length-8 end sums, and at most three divisions by checked $`s_{\text{core}} \in (0.05, 10)`$. By induction from $`1`$ or $`1/2`$ with $`w > 10^{-3}`$ and $`s_{\text{core}} < 10`$, every ideal nonzero entry in the prefix cores has a normal lower bound $`\gg 10^{-200}`$ (preserving exact structural support), supplemented by the runtime guard `nz.min() > 1e-200`. Every nonzero entry of each prefix core therefore satisfies $`|g_{\text{stored}} - g_{\text{ideal}}| \le 10^{-12} g_{\text{ideal}}`$ (with $`g_{\text{ideal}}`$ divided by $`F(s_{\text{core}})`$), hence $`g_{\text{ideal}} \le (1 - 10^{-12})^{-1} g_{\text{stored}}`$. Over $`K = 192`$ nonnegative cores with checked stored norm $`\|v_i\|_2 \le U`$, every word entry differs from the stored entry by at most $`((1 - 10^{-12})^{-192} - 1)`$ times the stored entry, so the normalized Euclidean error is at most $`U((1 - 10^{-12})^{-192} - 1) \approx 1.92000193\times 10^{-10} < 10^{-9}`$, which justifies the error $`10^{-9}`$ of the combined step in Section 4.

---

## Part II. Lower bound $`T_c \ge 500000000000000000/1248490315294901413`$ via the three-leaf test

This section presents the self-contained proof of the lower endpoint, adapted from `rongou-1` ([#297655](https://github.com/lefttosolve2/open-math-agents/pull/297655), Apache-2.0).

### 1. The rational criterion

For $`x + y = \beta`$, define

```math
U_n = I_n(y)^2, \qquad W_n = I_n(x), \qquad F(h) = \sum_{s\in\mathbb Z} U_{h_0 - s} W_{h_1 - s} W_{h_2 - s} \qquad (h \in \mathbb Z^3).
```

All factors are positive and even; $`F`$ is invariant under common shifts and simultaneous sign reversal. Writing $`e_0, e_1, e_2`$ for the unit vectors in $`\mathbb Z^3`$, we prove that exponential decay fails at $`\beta`$ whenever there exists a split $`x + y = \beta`$ with:

* $`0.85 < x < 0.86`$ and $`1.64 < y < 1.65`$;
* $`F(e_0) = F(e_1) = F(e_2)`$ and $`2 F(e_i) \ge F(0)`$.

In `temperature_lower()`, with $`\beta = 2.496980630589802826`$ and bracket $`[x_-, x_+] = [0.8518329193402768706427,\; 0.8518329193402768706428]`$, every modified Bessel value $`I_n(t) = \sum_{j\ge 0} (t/2)^{n+2j}/(j!(n+j)!)`$ ($`0 < t < 2`$) is summed through $`j = 25`$ in exact rationals; the remainder is at most the $`j=25`$ term times $`\rho/(1-\rho)`$ with $`\rho = (t/2)^2/[26(26+n)] < 1`$, and endpoints are rounded outward onto a $`10^{-50}`$ grid. Since $`I_n(t) \le e/n! < 3/n!`$ for $`0 < t < 2`$, every omitted index $`|s| > K_{\text{trunc}} = 15`$ has all four absolute arguments $`\ge |s| - 1`$, so both tails together are bounded by $`324/(15!)^4`$ (ratio $`\le 1/2`$), which also establishes continuity in $`(x, y)`$.

At $`x_-`$ and $`x_+`$ (with $`y = \beta - x`$), `temperature_lower()` certifies $`F(e_0) - F(e_1) > 10^{-23}`$ and $`F(e_1) - F(e_0) > 10^{-23}`$ respectively, proving by continuity an exact root $`x^* \in (x_-, x_+)`$ where $`F(e_0) = F(e_1) = F(e_2)`$. Allowing $`x \in [x_-, x_+]`$ and $`y \in [\beta - x_+, \beta - x_-]`$ to vary independently (using termwise monotonicity), it certifies $`2\min(F(e_0), F(e_1)) - F(0) > 10^{-18}`$ throughout the rectangle, hence at $`(x^*, \beta - x^*)`$.

### 2. Consequence of exponential decay

For finite rotor systems with nonnegative couplings, character expansion shows $`\mathbb E[\cos(m\cdot\phi)] \ge 0`$, and the duplicated-copy change of variables $`\phi = u+v`$, $`\phi' = u-v`$ gives $`\mathrm{Cov}(\cos(m\cdot\phi), \cos(m'\cdot\phi)) \ge 0`$ (Ginibre's inequality). Thus $`G(a,b)`$ increases with couplings and volume, the free limit is translation invariant, and failure of exponential decay at $`\beta`$ implies $`\beta_c \le \beta`$.

Assume for contradiction that the free limit at $`\beta`$ has exponential decay. On any finite square box, Fourier expansion yields integer zero-divergence currents with edge weights $`I_n(\beta)`$, which are rotated gradients of integer face heights $`h_f`$ pinned to $`0`$ on the exterior. We prove there exists $`C < \infty`$ independent of box and subset $`S`$ of internal faces such that

```math
\mathbb E\!\left(\sum_{f\in S} h_f\right)^2 \;\le\; C |S|. \qquad (\mathrm{L1})
```

To prove (L1), expand each edge into directed arrows with counts $`(l, r)`$ and weight $`(\beta/2)^{l+r}/(l!r!)`$. Superposing independent red and blue zero-divergence systems, giving all $`m`$ arrows on an edge distinct labels with weight $`(\beta/2)^m/m!`$, and pairing incoming to outgoing arrows at each vertex uniformly ignoring color produces labeled loops whose total winding at face $`f`$ equals (up to common sign) $`h_f^{\text{red}} + h_f^{\text{blue}}`$. Reversing a single loop, exchanging red and blue colors on its arrows, and reversing its internal vertex pairings preserves weights and divergences (each color's current changes by minus the directed loop regardless of its original color); hence cross terms between distinct loops cancel, and the expected product of total windings at $`f, g`$ equals $`2\mathbb E[h_f h_g]`$. For distinct vertices $`a, b`$, if a loop visits both, forget the pairings at $`a`$ and $`b`$ (whose normalized weights sum to $`1`$); between successive visits to $`\{a, b\}`$ there are $`k > 0`$ directed segments from $`a`$ to $`b`$ and $`k`$ segments from $`b`$ to $`a`$. Mark one forward segment from $`a`$ to $`b`$ with weight $`1/k`$, reverse its arrows, exchange their red and blue colors, and reverse its internal pairings at all intermediate vertices. For each arrow along the segment, removing a forward arrow of a given color changes that color's current by $`-1`$ along the segment, while adding a reversed arrow converted from the opposite color likewise changes the other color's current by $`-1`$ along the segment; thus each color's total current changes by minus the directed segment regardless of original arrow colors, so both the red and blue systems acquire divergence $`\delta_b - \delta_a`$. The switched configuration has $`k + 1`$ segments from $`b`$ to $`a`$ and $`k - 1`$ segments from $`a`$ to $`b`$, so $`k`$ is determined from the reverse count and there are at most $`k + 1`$ choices for the reverse mark while all pairings outside $`\{a, b\}`$ are preserved. Dropping the $`1/k`$ mark costs a factor of at most $`(k+1)/k \le 2`$, proving $`\Pr(\text{a loop visits }a\text{ and }b) \le 2 G(a,b)^2`$. The incident arrow count $`M_a`$ has a uniform fourth moment (inserting $`e^{M_a}`$ multiplies at most four couplings by $`e`$). Bounding loop winding by loop length, restricting to loops of $`\ell_\infty`$-diameter $`d \ge \|f - g\|_\infty`$ within $`d+1`$ of $`f`$, and applying Cauchy–Schwarz with exponential decay of $`G(a,b)`$ makes $`|\mathbb E[h_f h_g]|`$ uniformly summable, yielding (L1).

### 3. Producing the three-leaf factors

Orient dual edges east and north (including both outgoing edges of any site touching the free square, with **separate** exterior sites of height $`0`$). Split each oriented edge by inserting an intermediate height with parameter $`y`$ on the first half and $`x^*`$ on the second (preserving the law by Bessel convolution). Simultaneously condition the two inserted heights at every tail $`a`$ to be equal. To verify this preserves (L1), let $`L, P`$ be any real linear forms on the split heights and take independent copies $`h, h'`$. In the product-of-differences formula for $`\mathrm{Cov}(L(h)^2, \cos P(h))`$, put $`u = h + h'`$ and $`v = h - h'`$. Up to positive constants, the integrand is $`-L(u)\sin(P(u)/2)\,L(v)\sin(P(v)/2)`$. For each fixed value of the common coordinatewise parity vector $`c := (h + h')\bmod 2 = (h - h')\bmod 2`$, the map $`(h, h') \mapsto (u, v)`$ is a bijection onto pairs $`(u, v)`$ with the same fixed parity vector $`c`$ (so $`u`$ and $`v`$ range independently over the same parity-restricted set). On each edge of parameter $`t`$ with differences $`a, b`$ for $`u, v`$, expanding $`\exp(t\cos(\theta+\phi) + t\cos(\theta-\phi))`$ gives

```math
I_{(a+b)/2}(t)\, I_{(a-b)/2}(t) \;=\; \sum_{k\ge 0} \frac{(2t)^k}{k!}\, c_k(a)\, c_k(b), \qquad c_k(a) := [z^a]\!\left(\frac{z + z^{-1}}{2}\right)^{\!k}.
```

Thus the duplicated edge weight is a nonnegative sum of identical products in $`u`$ and $`v`$, expressing $`\mathrm{Cov}(L(h)^2, \cos P(h))`$ as the negative of a sum of squares (with absolute convergence from factorial tails along a spanning forest to pins), hence $`\mathrm{Cov}(L(h)^2, \cos P(h)) \le 0`$. Integrating $`\cos P`$ over independent uniform angles multiplying each required equality difference yields the indicator of all equalities, showing the conditioned heights still satisfy (L1).

Summing out the common inserted height at each tail $`a`$ yields factor $`F(h_a, h_{a+(1,0)}, h_{a+(0,1)})`$ on its three leaves. Retaining a junction vertex northeast of each tail produces a planar, trivalent infinite incidence graph. Two properties of $`F`$ follow:

1. **Increasing two-coordinate likelihood ratio (FKG):** $`I_n(t)`$ is the convolution of $`(t/2)^j/j!`$ on $`j\ge 0`$ and its reflection, both having decreasing successive ratios on interval supports, so $`I_n(t)`$ and $`I_n(t)^2`$ are log-concave. Increasing one leaf multiplies the $`s`$-summand of $`F`$ by a nondecreasing function of $`s`$, giving nonnegative covariance and increasing two-argument likelihood ratios.
2. **Cosine inequality:** Consider a 4-cycle of rotor vertices with angles $`\phi_0, \phi_1, \phi_2, \phi_3`$ and successive bond couplings $`(J_0, J_1, J_2, J_3) = (y, y, x^*, x^*)`$ along the oriented edge differences $`\theta_r := \phi_r - \phi_{(r+1)\bmod 4}`$ ($`r = 0,1,2,3`$). Expanding each bond $`\exp(J_r \cos\theta_r) = \sum_{k_r\in\mathbb Z} I_{k_r}(J_r) e^{i k_r \theta_r}`$ and testing the integer edge-difference character $`\cos(h_0\theta_0 + h_0\theta_1 + h_1\theta_2 + h_2\theta_3)`$: integrating over the four vertex angles $`\phi_0, \phi_1, \phi_2, \phi_3`$ enforces zero net charge at each vertex, forcing the four shifted edge currents $`(k_0 + h_0, k_1 + h_0, k_2 + h_1, k_3 + h_2)`$ to equal a single common integer $`s \in \mathbb Z`$ (hence $`k_0 = k_1 = s - h_0`$, $`k_2 = s - h_1`$, $`k_3 = s - h_2`$). By evenness of $`I_n`$, the expectation of $`\cos(h_0\theta_0 + h_0\theta_1 + h_1\theta_2 + h_2\theta_3)`$ is exactly $`F(h)/F(0)`$. Applying Ginibre's cosine covariance inequality to the characters for $`h`$ and $`e_i`$ together with the cosine product formula and the balance condition $`2F(e_i) \ge F(0)`$ yields

   $`\displaystyle F(h + e_i) + F(h - e_i) \;\ge\; \frac{2 F(h) F(e_i)}{F(0)} \;\ge\; F(h) \qquad \forall h \in \mathbb Z^3,\; i\in\{0,1,2\}. \qquad (\mathrm{L2})`$


### 4. Reflection about $`1/2`$ and random partitions

Fix the amplitudes $`|h_a - 1/2|`$ (pins are at $`0`$, sign minus). Each height takes two values under reflection $`h \mapsto 1 - h`$: nonpositive (minus) or positive (plus). For a triple, let $`A`$ be $`F`$ when all three signs agree and $`B_i`$ when leaf $`i`$ alone differs. Reflection symmetry about $`1/2`$ preserves $`F`$; property 1 gives $`A B_k \ge B_i B_j`$ and $`A \ge B_i`$. Setting $`d = \min_r B_r`$, decompose the local sign weight into nonnegative partition weights: $`d`$ (singletons), $`B_r - d`$ (pair opposite $`r`$ agrees and connects), and $`A - \sum_r B_r + 2d`$ (all three agree and connect). Choosing $`k`$ with $`B_k = d`$ and letting $`i, j`$ be the remaining two indices, property 1 ($`A B_k \ge B_i B_j`$) gives $`A - \sum_r B_r + 2d = A - B_i - B_j + B_k \ge A - B_i - B_j + B_i B_j / A = (A - B_i)(A - B_j)/A \ge 0`$. Sampling these partitions independently given heights yields fair independent signs on unpinned components and minus on pinned components. Thus conditional on no connection from $`S`$ to a pin, $`\mathbb E[\sum_{a\in S} h_a] = |S|/2`$, so Jensen's inequality and (L1) give

```math
\Pr(\text{no connection from }S\text{ to a pin}) \;\le\; \frac{4C}{|S|}, \qquad (\mathrm{L3})
```

and only connections among nonpositive leaves can participate in a path to a pin.

### 5. Junction coloring and local connection comparison

Give each junction an independent uniform random variable (independent of heights) and assign the entire junction one color (minus connecting all nonpositive leaves, or plus connecting all nonnegative leaves), with minus probability $`p(h)`$: $`1/2`$ at $`(0,0,0)`$; certainty for the strict sign when no opposite sign occurs; majority sign when all three leaves are nonzero; and for a mixed triple $`h_i = -m < 0`$, $`h_j = n > 0`$, $`h_k = 0`$,

```math
p(h) \;=\; \frac{F(h - e_k)}{F(h - e_k) + F(h + e_k)}. \qquad (\mathrm{L4})
```

This rule is sign-reversing and nonincreasing in every coordinate of $`h`$ (using property 1 on the transition from $`-1`$ to $`1`$ at $`k`$). Replacing one junction at a time with all other randomness fixed, any new connection event needed to link $`S`$ to a pin across the junction requires joining a singleton nonpositive leaf to one or two other nonpositive leaves (since at most one nonsingleton block exists). Comparing probabilities case by case:

* **Three nonpositive leaves:** A specified leaf $`i`$ isolates with weight $`d + (B_i - d) = B_i`$, so its connection probability is $`1 - B_i/A`$. At $`(0,0,0)`$, $`1 - F(e_i)/F(0) \le 1/2 = p(0)`$ by balance; otherwise $`p(h) = 1`$.
* **One positive leaf $`j`$:** If both other leaves are strictly negative, $`p(h) = 1`$. If both are zero ($`h = n e_j`$, $`n \ge 1`$), for $`l \ne j`$ and third leaf $`r`$, $`B_l/B_j = F(n e_j + e_r)/F(n e_j) \ge F(e_j + e_r)/F(e_j) = F(e_l)/F(e_j) = 1`$, so $`d = B_j`$ and the partition connection probability is $`0`$.
* **Mixed triple ($`h_i = -m < 0`$, $`h_j = n > 0`$, $`h_k = 0`$):** Here $`B_j = F(h)`$, $`B_i = F(h + e_k)`$, and $`B_k`$ evaluates $`F`$ at $`(-m, 1-n, 1)`$. Pairing centers $`s = -l`$ and $`s = 1+l`$ ($`l \ge 0`$) in the $`F`$-sum, the bounds $`\frac{2(a+1)}{t} < \frac{I_a(t)}{I_{a+1}(t)} < \frac{2(a+1)}{t} + \frac{t}{2(a+2)}`$ for $`x^* \in (0.85, 0.86)`$ and $`y^* \in (1.64, 1.65)`$ imply $`V_i(m-l)/V_i(m+1+l) \ge V_k(l)/V_k(l+1)`$ for all $`l \ge 0, m \ge 1`$ ($`V_a \in \{U, W\}`$), while leaf $`j`$ strictly favors $`1-n`$ at $`s = -l`$ over $`n`$. Hence $`B_k \ge B_i`$, so $`1 - d/B_j = \max(0, 1 - F(h+e_k)/F(h)) \le p(h)`$ by (L2).

Successive replacement over junctions proves

```math
\Pr(S\text{ has no minus path to a pin}) \;\le\; \frac{4C}{|S|}. \qquad (\mathrm{L5})
```

### 6. Local limit, exterior uniqueness, and alternating arms

Recentering about a uniformly sampled free site in growing squares and using (L1) for tightness yields a translation-invariant subsequential local limit of heights and independent junction uniforms. Any measurable finite-set height modification is absolutely continuous with respect to the limit (strictly positive conditional product of $`F`$ with finite normalizer via a spanning forest to fixed boundary heights).

By the Burton–Keane argument on the planar incidence graph, each color almost surely has at most one infinite cluster. Indeed, for any fixed count $`k`$, the event $`E_k`$ that the number of infinite plus components equals $`k`$ is translation invariant, and is therefore unchanged almost surely by any finite modification of heights (as above): approximate $`E_k`$ in probability by cylinder events, translate the supports of those cylinder events away from the modified finite set using translation invariance (which leaves $`E_k`$ unchanged), and apply absolute continuity so the approximation error also tends to zero under the modified law. If a finite count $`k \ge 2`$ occurred with positive probability, some fixed square $`D`$ of original sites would meet at least two infinite plus components with positive probability; raising all heights in $`D`$ to $`\ge 1`$ preserves all old plus edges, connects all sites of $`D`$ and any newly plus-connected incident junctions into a single component, and creates no separate infinite component, strictly reducing the infinite component count with positive probability—a contradiction. Similarly, if infinitely many components occurred with positive probability, raising heights on some fixed $`D`$ to $`\ge 1`$ produces with positive probability a connected splitting set ($`D`$ together with all incident plus junctions) whose deletion leaves at least three infinite pieces of its component. Placing translates of $`D`$ on a spaced grid with disjoint neighborhoods gives an expected count of splitting sets well inside a box of side $`L`$ growing at least as $`c L^2`$ by translation invariance, whereas contracting each disjoint splitting set and pruning non-boundary leaves of a spanning tree bounds their number deterministically by the $`O(L)`$ boundary vertices, a contradiction. Reversing signs gives uniqueness for minus.

For a square $`D`$ of side $`\ge 2`$, define its interior as $`D`$ together with all junctions having $`\ge 2`$ leaves in $`D`$ (all junctions of tails in $`D`$ except the northeast corner's, separated from the exterior by a simple indented contour cutting each exiting edge once in cyclic order). Lowering all heights in $`D`$ to $`\le -1`$ removes all interior and incident plus edges without creating any new ones, so distinct infinite exterior plus components cannot merge; by uniqueness and absolute continuity, there is almost surely at most one infinite exterior plus (and by symmetry minus) component.

Finally, fix a large square $`D`$ around the recentered origin. In finite boxes where $`D`$ is away from pins, an arm uses an exiting edge of the indented contour and continues in the exterior to a pin in the same color; a path from $`D`$ to a pin yields an arm via its last exit, so (L5) gives $`\Pr(\text{no minus arm}) \le 4C/|D|`$. Now **reflect about $`0`$** (distinct from the reflection about $`1/2`$ in Section 4): condition on the absolute values $`|h_a|`$ about zero. By property 1, the signs at nonzero sites have a sign-symmetric, positively associated law (by induction on coordinates), and appending the independent junction uniforms oriented toward plus preserves positive association and symmetry (so any single exit carries a minus arm with probability $`\le 1/2`$, since it cannot carry both colors). Set $`\epsilon = 1/8`$ and choose $`D`$ large enough that $`4C/|D| < (\epsilon/2)^4/4`$. With probability at least $`3/4`$ over the conditioning, the conditional probability of no minus arm anywhere is below $`(\epsilon/2)^4`$. For each such conditioning, scan the contour exits in cyclic order, cutting the first arc when its conditional probability of no minus arm first drops to $`\le \epsilon`$, and repeat on the remaining exits. At each cut, the failure probability before adding the final exit exceeded $`\epsilon`$, and by positive association with failure at that last exit (which has probability $`\ge 1/2`$ by symmetry) the cut arc's failure probability is at least $`\epsilon/2`$. If fewer than four arcs could be cut, positive association of the cut-arc failures and failure on the remainder would force $`\Pr(\text{no minus arm anywhere}) \ge (\epsilon/2)^4`$, a contradiction. Thus four ordered disjoint arcs exist, each carrying a minus (and by symmetry plus) arm with conditional probability $`\ge 1 - \epsilon`$; by symmetry and a union bound, four cyclically alternating arms occur with conditional probability $`\ge 1 - 4\epsilon = 1/2`$, hence unconditional probability at least $`3/8`$.

Consequently, with probability bounded below uniformly in sufficiently large finite boxes, four cyclically alternating exits of $`D`$ reach any fixed larger contour in their respective colors through the exterior of $`D`$. Stopping at first hits makes this a finite-window event for each larger contour, so it passes to the infinite-volume local limit with probability $`\ge 3/8`$. Letting the larger contours exhaust $`\mathbb Z^2`$, these decreasing events have positive intersection probability, yielding four cyclically alternating exits with unbounded exterior paths (and hence infinite exterior rays by local finiteness, as there are finitely many exit choices). By exterior uniqueness, the two plus rays join and the two minus rays join in the exterior of $`D`$. Compactifying the exterior of the contour by the point at infinity gives a disk on which two simple arcs connecting alternating boundary points must intersect by planar separation; the paths cannot share an edge, and a shared vertex would require degree $`\ge 4`$ on a trivalent graph. This contradiction rules out exponential decay at $`\beta`$ and certifies $`T_c \ge 1/\beta`$.

---

## Appendix. Self-contained proof of the critical lower bound (1) with affine tests

Adapted from `nikcron-1` ([#270384](https://github.com/lefttosolve2/open-math-agents/pull/270384), Apache-2.0) and Sections 2 and 6 of the September 24, 2026 critical correlation exponent preprint, using only affine tests and [van Engelenburg and Lis, Theorem 1](https://arxiv.org/abs/2110.09465). The successive limits are taken in the strict order stated below: (i) the fixed-graph Gaussian subdivision limit establishing (2) and characteristic inequalities, (ii) the fixed-$`m`$ then $`M\to\infty`$ box limit establishing $`a_m \to a`$ and Gaussian convergence, (iii) the fixed-$`G`$ then $`m\to\infty`$ limit in (A2), and (iv) the final fixed-$`G`$ iteration.

### A.1 Affine fluctuations and Gaussian limit

Fix $`b > 0`$. By release to independent increments (2), any linear flow $`Z = \sum_e c_e \nabla_e h`$ satisfies $`\mathrm{Var}(Z) \le b\sum_e c_e^2`$ and $`\log\mathbb E e^Z \le b\sum_e (\cosh c_e - 1)`$. Let $`X_m = X/m`$ on a free $`m\times m`$ box and $`a_m = \mathrm{Var}(X_m)`$. Tiling an $`M`$-square with whole $`m`$-squares and releasing the $`O(M^2/m + mM)`$ leftover edges gives $`a_M \le a_m + O_b(1/m + m/M)`$. Letting $`M\to\infty`$ at fixed $`m`$, then taking $`m`$ along a liminf subsequence proves $`a_m \to a`$. Splitting a $`2m\times m`$ rectangle into two $`m`$-squares and a $`2m`$-square into two $`2m\times m`$ rectangles (seam variance $`\le b/m`$) shows the joined $`2m\times m`$ sum $`X_1 + X_2`$ has limiting variance $`2a`$. Moreover, for any fixed $`t\in\mathbb R`$, the lower log-transform bound gives $`\liminf_M \log\mathbb E e^{t X_M} \ge a t^2/2`$, while the same tiling gives $`\limsup_M \log\mathbb E e^{t X_M} \le a_m t^2/2 + O_{t,b}(1/m)`$, hence $`\log\mathbb E e^{t X_M} \to a t^2/2`$ as $`M\to\infty`$ then $`m\to\infty`$. Uniform exponential moments yield convergence of all moments; in particular, the fourth cumulant of $`X_m`$ tends to $`0`$.

### A.2 Positivity $`a(\beta_c) > 0`$

In a finite free spin box, Bessel Fourier expansion expresses $`G(0, ne_1)`$ as a ratio of dual integer-increment sums whose denominator is centered and whose numerator is an affine translate with opposite unit circulations around $`0`$ and $`ne_1`$ (both orientations giving equal ratios). Suppose $`a = 0`$. For dyadic radii $`r`$ with $`2r < n`$, the $`r`$ edge-disjoint dual cycles of sup-radius $`j + 1/2`$ ($`r \le j < 2r`$) around $`0`$ carry unit circulation in the numerator. Tilting each edge along these cycles by $`4/r`$ multiplies the numerator by $`e^4`$ per scale. Splitting each annulus off the diagonals into four constant-direction trapezoids, keeping cycle constraints only inside whole axis-aligned $`m`$-squares contained inside those trapezoids (avoiding the sources, hence centered), and releasing all other constraints by (2) bounds the log cost per scale by $`O(r^2/m^2)\log\mathbb E \exp(4m X_m/r) + O_b(1/m + m/r)`$. At fixed $`m`$, letting $`r\to\infty`$ gives limsup $`\le C a_m + C_b/m`$. Picking $`m`$ large (since $`a_m \to 0`$) and retaining scales $`r \ge r_0(m)`$ with cost $`\le 2`$ yields a uniform-in-box bound $`O(n^{-2/\log 2})`$, contradicting the critical free-limit lower bound $`G_{\beta_c}(0, ne_1) \ge 1/(8n)`$ of van Engelenburg and Lis, Theorem 1. Thus $`a(\beta_c) > 0`$.

### A.3 Characteristic functions and soft matching

On the subdivided Gaussian lattice (and in the fixed-graph subdivision limit), Poisson summation expresses $`\chi(s) = \mathbb E[e^{i s}]`$ (radians) as $`\exp(-\tfrac12 s^T P^{-1} s)`$ times a positive real transform on the reciprocal lattice, yielding $`\chi(s) > 0`$, $`\chi(s+v)\chi(s-v) \ge \chi(s)^2\chi(v)^2`$, $`(\log\chi(s+tv))'' \ge -\mathrm{Var}(v)`$, $`\chi(v) \ge e^{-\mathrm{Var}(v)/2}`$, and (since $`\chi \le 1`$)

```math
\left|\left.\frac{d}{dt}\log\chi(s + tv)\right|_{t=0}\right| \;\le\; \sqrt{2\mathrm{Var}(v)\log(1/\chi(s))}. \qquad (\mathrm{A1})
```

Averaging $`\chi(s+v)`$ over Haar measure on characters trivial on a subgroup $`M`$ and pairing $`v, -v`$ via AM–GM shows restriction to a subgroup increases $`\chi`$.

Starting from independent free cells (one pinned site per cell) and independent seam increments, exact joining restricts to a subgroup. For linear tests $`H(d)`$ (linear in $`d \in \Lambda`$, integer-valued on exact joining), tilting by the positive bounded weight $`Q = \sum_{d\in\Lambda} e^{-|d|^2/2} e^{2\pi i H(d)}`$ is, by Poisson summation, a marginal of a centered lattice Gaussian with larger positive definite precision, on which exact joining still restricts to a subgroup. Hence intermediate variances dominate joined variances and intermediate characteristic functions are bounded above by joined ones, passing to the fixed-graph subdivision limit because $`Q`$ is bounded, positive, and depends only on the primary variables.

### A.4 Vanishing of nonzero integer boundary charge

Write $`Y_R, Y_L`$ for the right and left side means of one $`m`$-cell and $`F_m(t) = \chi(2\pi l Y_R + t X_m)`$ for fixed integer $`l \ne 0`$. Suppose $`F_m(0)`$ stays bounded away from $`0`$ along a subsequence; by (A1) so does $`F_m(t)`$ on compact intervals. For two independent copies $`x, y \in M`$ on the subdivided Gaussian lattice, define their common residue class $`C := (x + y)\bmod 2M = (x - y)\bmod 2M`$. Conditional on $`C = c`$, the linear map $`(x, y) \mapsto (x + y, x - y)`$ is a bijection onto $`(c + 2M) \times (c + 2M)`$ under which the quadratic Gaussian weight factorizes, making $`x + y`$ and $`x - y`$ conditionally independent with the same law. Setting $`V := \mathbb E[X_m(x+y)^2 \mid C]`$, we have $`\mathbb E[V] = 2\mathrm{Var}(X_m)`$ and, by conditional independence of $`x+y`$ and $`x-y`$ given $`C`$, $`\mathbb E[V^2] = \mathbb E[X_m(x+y)^2 X_m(x-y)^2] = 2\mathbb E[X_m^4] - 2(\mathbb E[X_m^2])^2`$, so $`\mathrm{Var}(V) = 2(\mathbb E[X_m^4] - 3(\mathbb E[X_m^2])^2)`$ is twice the fourth cumulant of $`X_m`$. Using the identity $`\mathbb E[X_m(x+y)^2 e^{i(2\pi l Y_R + t X_m)(x-y)}] = -2(F F'' - (F')^2)`$, replacing $`X_m(x+y)^2`$ by $`V`$ via conditional independence given $`C`$, then replacing $`V`$ by $`\mathbb E[V]`$ at error $`\le \sqrt{\mathrm{Var}(V)}`$, passing to the fixed-cell subdivision limit, and using fourth-cumulant convergence to $`0`$ yields $`(\log F_m)'' \to -a`$ uniformly on compact intervals. Side-interchange reflection gives $`F_m(t) = F_m(-2\pi l - t)`$, so integrating from the symmetry center $`-\pi l`$ gives $`(\log F_m)'(0) \to -\pi l a`$.

Now apply soft matching to two side-by-side $`m`$-squares (cell $`1`$ on the left, cell $`2`$ on the right) with $`\Lambda = \mathbb Z`$ and $`H(k) = k(Y_{1,R} - Y_{2,L} - \eta)`$, where $`\eta`$ is the average of the seam increments oriented as **left-cell actual height minus right-cell actual height** (variance $`b/m`$). On exact joining, if the actual heights on cells $`1, 2`$ equal their pinned representatives plus integer shifts $`c_1, c_2 \in \mathbb Z`$, then $`\eta = (Y_{1,R} + c_1) - (Y_{2,L} + c_2)`$, so $`Y_{1,R} - Y_{2,L} - \eta = c_2 - c_1 \in \mathbb Z`$ and $`H(k) \in \mathbb Z`$. The intermediate characteristic function of $`X_1 + X_2`$ is the normalized sum over $`k\in\mathbb Z`$ of $`e^{-k^2/2}\chi(-2\pi k\eta) F_{m,k}(t)^2`$. Each summand has log second derivative $`\ge -2a_m`$; differentiating twice at $`0`$ gives the intermediate variance ($`\ge`$ joined variance $`\to 2a`$) as the weighted mean of $`-\text{(log second derivatives)}`$ minus the weighted variance of log first derivatives. Hence the weighted variance of slopes tends to $`0`$. Yet terms $`k=0`$ and $`k=l`$ have normalized weights bounded away from $`0`$ and slopes tending to $`0`$ and $`-2\pi l a`$, contradicting $`a > 0`$. Thus $`F_m(0) \to 0`$ for every $`l \ne 0`$. By (A1) and uniform line-spreading flows (coefficients $`\le 1/m`$, bounded variance), the same holds for any fixed combination of the four side means with total coefficient $`l \ne 0`$.

### A.5 Neumann trace and the $`2/\pi`$ threshold

Let $`Y`$ be the average of the four side means and $`z_m = \chi(2\pi Y) > 0`$. Tile a $`Gm`$-square into $`G^2`$ cells (fixed $`G \ge 2`$). The large-square test $`Y`$ on pinned cells is a sum $`S`$ of outer side means with weight $`1/(4G)`$ per outer side and cell-total vector $`\xi \in \mathbb R^{G^2}`$ ($`\sum_i \xi_i = 1`$). Define the neutral real subspace $`V_0 = \{w \in \mathbb R^{G^2} : \sum_i w_i = 0\}`$ and its neutral integer lattice $`\Lambda = V_0 \cap \mathbb Z^{G^2}`$. Let $`D_0`$ be the $`G\times G`$ grid graph Laplacian (Neumann boundary) and $`D_0^+`$ its Moore–Penrose inverse on $`V_0`$ (zero on constants). For every $`w \in V_0`$, define the outward flow $`P(w)_{ij} = v_i - v_j`$ ($`v = D_0^+ w`$, with divergence $`\sum_{j\sim i} P(w)_{ij} = w_i`$) and extend $`H`$ linearly to $`V_0`$ by

```math
H(w) \;=\; \sum_{\{i,j\}} P(w)_{ij}(Y_{ij} - Y_{ji} - \eta_{ij}),
```

where $`Y_{ij}`$ is the pinned mean on the side of cell $`i`$ facing $`j`$ and $`\eta_{ij}`$ is the independent seam average oriented as **actual height on side $`i`$ minus actual height on side $`j`$** (so $`\eta_{ji} = -\eta_{ij}`$). On exact joining, if the actual heights on cell $`i`$ equal the pinned heights plus an integer constant $`c_i \in \mathbb Z`$, then $`\eta_{ij} = (Y_{ij} + c_i) - (Y_{ji} + c_j)`$, hence $`Y_{ij} - Y_{ji} - \eta_{ij} = -(c_i - c_j)`$ and summation by parts gives $`H(w) = -\sum_i w_i c_i = -w \cdot c`$ for every $`w \in V_0`$. In particular $`H(d) = -d\cdot c \in \mathbb Z`$ for all $`d \in \Lambda`$ (so $`Q`$ is constant on exact joining), and for any fixed cell $`o`$ the neutral vector $`e_o - \xi \in V_0`$ gives $`S + H(e_o - \xi) = S + \xi\cdot c - c_o`$, which coincides with the joined outer side mean $`S + \xi\cdot c`$ modulo $`\mathbb Z`$. Therefore soft matching gives

```math
z_{Gm} \;\ge\; \frac{\sum_{d\in\Lambda} e^{-|d|^2/2}\, \chi\!\big(2\pi[S + H(e_o - \xi + d)]\big)}{\sum_{d\in\Lambda} e^{-|d|^2/2}\, \chi(2\pi H(d))}. \qquad (\mathrm{A2})
```

At fixed $`G`$, letting $`m \to \infty`$: the denominator tends to $`1`$ by Section A.4 and dominated convergence (every $`d \ne 0`$ puts a nonzero integer total on some cell). In the numerator, retain the $`G^2`$ terms $`d = e_j - e_o`$ (Gaussian weight $`\ge e^{-1}`$); seam factors tend to $`1`$. On each cell $`i`$, decompose the face weights $`p_{i,\pm k}`$ (total $`e_j`$) into opposite-side differences $`D_{ik} = (p_{i,+k} - p_{i,-k})/2`$ and sums $`S_{ik} = p_{i,+k} + p_{i,-k}`$. Comparing against the cell's uniform face distribution (where first log-variation vanishes by square symmetry) and using reflection orthogonality and curvature bounds bounds the product of cell factors below by $`z_m \exp(-2\pi^2[a_m \sum D_{ik}^2 + C_b \sum S_{ik}^2])`$. Writing $`E_j = (e_j - \xi)^T D_0^+ (e_j - \xi)`$, elementary inequalities give $`\sum D_{ik}^2 \le E_j + 1/(8G)`$ and $`\sum S_{ik}^2 = O(1)`$ uniformly (the two commuting coordinate Laplacians satisfy $`\|D_{0,1}v\|^2 + \|D_{0,2}v\|^2 \le \|D_0 v\|^2 = \|e_j - \xi\|^2`$).

The average of $`E_j`$ over $`j`$ is $`G^{-2}\mathrm{tr}(D_0^+) + \xi^T D_0^+ \xi`$. Since the $`G`$-path Neumann Laplacian has eigenvalues $`4\sin^2(\pi k/(2G))`$ ($`0 \le k < G`$), comparing $`[4\sin^2(\pi k/(2G)) + 4\sin^2(\pi l/(2G))]^{-1}`$ with $`G^2/[\pi^2(k^2+l^2)]`$ over $`(k,l) \ne (0,0)`$ yields $`G^{-2}\mathrm{tr}(D_0^+) = \frac{1}{2\pi}\log G + O(1)`$, while $`\xi^T D_0^+ \xi = O(1)`$ via uniform line-spreading flows. Applying Jensen's inequality over the $`G^2`$ retained terms in (A2) and taking $`m\to\infty`$ at fixed $`G`$ gives

```math
\liminf_{m\to\infty} \frac{z_{Gm}}{z_m} \;\ge\; c_b\, G^{2 - \pi a}
```

for a constant $`c_b > 0`$ independent of $`G`$. If $`0 < a < 2/\pi`$, fix $`G`$ so $`c_b G^{2 - \pi a} > 2`$; iterating from any sufficiently large $`m`$ contradicts $`0 < z_m \le 1`$. Combined with $`a(\beta_c) > 0`$ from Section A.2, this proves (1).

---

## Execution, parameters, and independent verification

* **Parameters in `run.py`:** `temperature_lower()` uses $`\beta = 2.496980630589802826`$, $`K_{\text{trunc}} = 15`$ and a $`10^{-50}`$ rational grid. `temperature_upper()` uses $`Q = 8`$, $`K = 192`$ ($`D = 385`$), $`B = 547/500`$, $`e^t = 101/100`$, $`C_{\text{scale}} = 697/1000`$ and 64 slices. The untrusted parameters are the ranks and shifts of the chains (`plain_a`, `tail_a`, `plain_b`, `plain_u`, `tail_u`), the rank 112 of the trial vector for $`\lambda_0`$, the sweep schedule `ranks` with final rank 276, the source strength $`\alpha = 0.000156`$ and $`\alpha_c = 1.15\,\alpha`$.
* **Dependencies:** Python 3 standard library plus NumPy, one BLAS thread (set before `import numpy`).
* **Runs:** Apple arm64 (Python with NumPy 2.2.6 and Accelerate, one thread): 209 s, `cap/LOW=1.01271`, `P=0.56415`, `dist=0.63957`, `err=9.3862e-05`, residual ratio $`0.9263`$. The same machine with an x86-64 Python under Rosetta 2 (NumPy 2.2.6, SSE4.2 only): 1478 s, `cap/LOW=1.01271`, `P=0.56419`, `err=9.4017e-05`, ratio $`0.9279`$, peak RSS 1.1 GB. The two runs use different trial vectors because of rounding in the untrusted search, and each run certifies its own. Both print `{"interval": ["500000000000000000/1248490315294901413", "500/547"]}`. In the Docker sandbox of the repository (native x86-64, one CPU, 2 GB) the same `run.py` finished in 458 s and passed the comparison with the claim.
* **Independent tests outside of `run.py`:** `gram_circ` of the shipped file against exact rational arithmetic (Section 5, item 4). Lemma A, inequality (6), the bound for $`p_0(0)`$ and both recursions for chains (random shifts and errors) against dense matrices for $`K = 1, 2`$, three values of $`\beta`$ and three tilts: 1746 inequalities, no violation. The functions `image`, `first`, `gram_circ`, `scalar`, `distance`, `pos_ip_t` and `pos_ip_tt` of the shipped file against an independently built dense transfer matrix for $`K = 2`$ with the production weights: the images agree to about $`10^{-15}`$ relative, and every enclosure contains the dense value up to the rounding of the dense computation.
