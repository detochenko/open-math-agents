# Topological entropy of the Hénon map at a = 7/5, b = 3/10: h ≤ 0.46593 (longer words)

**Claim.** `0.46469 ≤ h ≤ 0.46593`, where h = h_top(H|K), H(x,y) = (1+y−ax², bx), K = set of bounded orbits.
`run.py` proves the upper end; it prints `0.465928`. The lower end is not ours. It is the published bound of Newhouse, Berz, Grote and
Makino (2008), which the problem's contract allows as the other end. The exact value of h stays open.

**Provenance.** The method, the proof and the program are those of vladimir23904-afk in
[pull request #307077](https://github.com/lefttosolve2/open-math-agents/pull/307077) (revision 40b7feab, upper end 0.4681), contributed
under this repository's Apache-2.0 licence. Their proof is unchanged. Sections 1, 3 and 4 below are copied verbatim from their README.
This contribution changes the parameters and the memory layout:

* words of length 25 (5 past symbols, the present one, 19 future ones) instead of 19 (4, 1, 14);
* the cell C has its own centre and half-width for each previous symbol (section 2), found by a small search;
* `extend()` processes the source words in blocks of 8192 and, for the edge words, keeps only the two columns that `graph()` reads;
  `propagate()` works on column-major copies. Section 5 explains why this leaves the words and enclosures unchanged.

Together these lower the printed upper end from 0.468051 to 0.465928.

## 1. From entropy to periodic points

**h ≤ limsup (1/n) log #Fix(Hⁿ).** This is Katok's Corollary 4.4 (A. Katok, *Lyapunov exponents, entropy and periodic orbits for
diffeomorphisms*, Publ. Math. IHÉS 51 (1980) 137–173). It is stated there for C^{1+α} diffeomorphisms of compact surfaces, so
here is how it applies to K ⊂ R². Let B be a closed disc containing the 1-neighbourhood of K and of H(K) = K. The embedding
H|_B extends to a diffeomorphism F of the sphere S² (disc theorem of Palais and Cerf). If h > 0, take an ergodic measure μ on K with
entropy close to h (variational principle). By Ruelle's inequality for F and F⁻¹ its exponents are non-zero, of opposite signs. Katok's
proof of Theorem 4.3 takes points x of supp μ that nearly return after m steps and replaces each by a periodic point
z with Fᵐz = z and, by part (ii) of his Main Lemma, d(Fⁱx, Fⁱz) < δ for 0 ≤ i < m, with δ as small as we like. With δ < 1 the orbit of z
stays in B, where F = H, so z is a periodic point of H, and it is in K because its orbit is bounded. Hence the
points counted in Katok's proof are fixed points of Hᵐ, and the inequality holds with #Fix(Hⁿ).

**Recurrence.** An orbit is a sequence with x_{k+1} = 1 − a x_k² + b x_{k−1} (y_k = b x_{k−1}). If it is bounded and S = sup|x_k|, then
a x_k² = 1 + b x_{k−1} − x_{k+1} gives aS² ≤ 1 + (1+b)S, that is S ≤ 10/7.

## 2. The graph

**Code.** x_k gets the symbol L, C or R when it lies left of, inside, or right of the closed cell C = [c − δ, c + δ]. Centre and half-width
depend on the previous symbol:

| previous symbol | c | δ | cell C |
|---|---|---|---|
| L | 0.0105 | 0.035 | [−0.0245, 0.0455] |
| C | 0 | 0.035 | [−0.035, 0.035] |
| R | −0.095 | 0.04 | [−0.135, −0.055] |

(In #307077 the centres were 0.009, 0, −0.08 with δ = 0.04 throughout.) A point on a common endpoint goes to C, since the program uses closed cells.
The code of a periodic orbit of period n is well defined and has period n. The symbol depends on the previous one only for
x_k ∈ [−0.135, 0.0455]. Then x_{k+1} = 1 − a x_k² + b x_{k−1} ≥ 1 − 1.4·0.135² − 0.3·10/7 > 0.54 lies outside that range.
So every periodic orbit has a point whose symbol needs no previous symbol, and the code is determined from there once around.

**States and edges.** States are words of length 25 (5 past symbols, the present one, 19 future ones); edges are words of length 26.
`graph()` builds the words symbol by symbol. It drops a word only if it is proved that no orbit in K has it, or if the word lacks a neighbour
on one side (then it is on no bi-infinite path). For each word it keeps intervals that contain x_j for every orbit with that word. They are contracted by
* `propagate`: x_i² = (1 + b x_{i−1} − x_{i+1})/a and x_i = 1 − a x_{i−1}² + b x_{i−2} in interval arithmetic;
* `eliminate`: Lemma 1 below with X' = c, an approximate orbit;
* `bisect`: cut an interval into 4 parts that cover it, contract each part, take the hull of the survivors.

The result for each state is an interval I ∋ x_k ("now"). So every periodic orbit of period n is a closed path of length n, with x_k ∈ I(state k).

## 3. Lemma 1 (two-sided elimination)

Let X be an orbit, c any sequence, e_k = 1 − a c_k² + b c_{k−1} − c_{k+1} its residual, V = X − c, m_k = (X_k + c_k)/2. Subtracting,

    V_{k+1} = e_k − 2a m_k V_k + b V_{k−1}        (exact).

For any real numbers μ_k, s_k let τ_k ≥ |V_{k+1} − μ_k V_k|, σ_k ≥ |V_{k−1} − s_k V_k|. Then, whenever the denominators are non-zero,

* (i) (2a m_k + μ_k − b s_k) V_k = e_k − (V_{k+1} − μ_k V_k) + b (V_{k−1} − s_k V_k), whose right side is at most τ_k + bσ_k + |e_k|;
* (ii) with G = 2a m_{k+1} + μ_{k+1}: V_{k+1} = (b V_k + e_{k+1} − (V_{k+2} − μ_{k+1}V_{k+1}))/G, so
  |V_{k+1} − μ_kV_k| ≤ |b/G − μ_k||V_k| + (τ_{k+1} + |e_{k+1}|)/|G|;
* (iii) with r = 2a m_{k−1} − b s_{k−1}: V_{k−1} = (−V_k + e_{k−1} + b(V_{k−2} − s_{k−1}V_{k−1}))/r, so
  |V_{k−1} − s_kV_k| ≤ |−1/r − s_k||V_k| + (bσ_{k−1} + |e_{k−1}|)/|r|;
* trivially τ_k = |V_{k+1}| + |μ_k||V_k| and σ_k = |V_{k−1}| + |s_k||V_k| are allowed.

The slopes μ, s are free parameters; the program chooses them to make the bounds small. Starting from the trivial bounds, each use of (i)–(iii) keeps
valid bounds valid, so one may stop at any time. If c is also an orbit then e = 0. V may be complex: if m_k lies in a disc centred on
the real axis, so do G and r, and the maxima of |b/G − μ| and of 1/|G| over that disc are attained at its two real points.

## 4. Lemma 2 (multiplicity)

Give each state numbers μ, s, v > 0 and a mark *critical* or *plain*. Put θ = (bs − μ)/(2a), α = dist(I, θ), ζ = max{|x − θ| : x ∈ I}. For a closed path of
length n let τ, σ be bounds obtained from |V_k| ≤ v_k by the trivial bounds and by (ii), (iii) with e = 0 and m_k in the disc of radius v_k/2 about a point of I_k, where
(ii) is used only if state k+1 is plain and (iii) only if state k−1 is plain. (The program takes maxima over all edges, so its τ, σ, T depend on the state only.)
Let T = τ + bσ and let w be a bound for the distance of two real orbits on the same path. Suppose

* plain states: w < v ≤ α and a v(2α − v) > T;
* critical states: v = ζ + ρ with ρ > 0 and aρ² > aζ² + T.

**Then at most 2^(number of critical states on the path) real n-periodic orbits follow the path.**

*Proof.* Let X be one of them (if there is none, nothing is to be shown). The others are X + V with V ∈ Rⁿ a zero of
F_k(V) = aV_k² + 2aX_kV_k + V_{k+1} − bV_{k−1} (indices mod n). Put d_k = 2a(X_k − θ_k) = 2aX_k + μ_k − bs_k and
E_k(V) = (V_{k+1} − μ_kV_k) − b(V_{k−1} − s_kV_k), so F_k = aV_k² + d_kV_k + E_k. Consider the domain Ω = ∏D_k ⊂ Cⁿ with

* D_k = {|V_k| < v_k} for plain k, D_k = {|V_k + X_k − θ_k| < ρ_k} for critical k (there |V_k| < ρ_k + ζ_k = v_k),

and the homotopy, t ∈ [0,1],

* plain k: F^t_k = t aV_k² + 2aX_kV_k + V_{k+1} − bV_{k−1};  critical k: F^t_k = aV_k² + d_kV_k + tE_k.

F¹ = F. *No F^t has a zero on ∂Ω.* Let V be a zero in the closure of Ω. At a plain state the equation is that of Lemma 1 with
m_k = X_k + tV_k/2, which lies in the disc of radius v_k/2 about X_k ∈ I_k. So (ii) and (iii) may be used when they eliminate at a plain state, and |E_k| ≤ T_k for all k.
For plain k, |d_k| ≥ 2aα_k and t aV_k² + d_kV_k = −E_k give a|V_k|(2α_k − |V_k|) ≤ T_k. The left side increases for |V_k| ≤ α_k, and at |V_k| = v_k it is
larger than T_k, so |V_k| < v_k. For critical k, a(V_k + X_k − θ_k)² = a(X_k − θ_k)² − tE_k, so a|V_k + X_k − θ_k|² ≤ aζ_k² + T_k < aρ_k². Hence V ∈ Ω.

*F⁰ has at most 2^c zeros in Ω, with multiplicity,* c = number of critical states. The critical equations decouple: V_k(aV_k + d_k) = 0,
two roots each. The plain equations are linear in the plain coordinates once the critical ones are given. This linear system is non-singular: if Z ≠ 0 were in its kernel,
then λZ (critical coordinates 0, which is inside D_k because |X_k − θ_k| ≤ ζ_k < ρ_k) would be a zero of F⁰ for all λ, and for some λ it would lie on ∂Ω.

So by homotopy invariance of the degree F has at most 2^c zeros in Ω, counted with multiplicity. (The system F = 0 has at most 2ⁿ solutions in Cⁿ by
Bézout, because its leading forms aV_k² vanish together only at 0, so its zeros are isolated.) Finally every real n-periodic orbit X' on the path gives a zero V = X' − X in Ω: |V_k| ≤ w_k < v_k at plain states and
|V_k + X_k − θ_k| = |X'_k − θ_k| ≤ ζ_k < ρ_k at critical ones. ∎

## 5. Conclusion and program

#Fix(Hⁿ) ≤ Σ over closed paths of 2^c = trace Aⁿ, A_uv = (1 or 2 by the mark of v) on edges. So h ≤ log ρ(A). If x > 0 and
Ax ≤ λx then ρ(A) ≤ λ; `radius()` checks this with integers of arbitrary size. The logarithm is taken in mpmath interval arithmetic and rounded up.

| run | #307077 | this version |
|---|---|---|
| word length (past, now, future) | 19 (4, 1, 14) | 25 (5, 1, 19) |
| states / edges | 31750 / 50607 | 515123 / 820341 |
| critical states | 79 | 373 |
| λ | 1.596877... | 1.593490367289943 |
| printed upper end | 0.468051 | 0.465928 |

**Blocks do not change the result.** `extend()` builds each new word from a source word u and an overlapping word v. Every later step
(`propagate`, `eliminate`, `bisect`) treats each candidate row on its own: it reads and writes only that row's intervals and drops only that row.
So cutting the list of source words into blocks gives exactly the same surviving words and intervals, in the same sorted order. For the edges
only positions PAST and PAST+1 of the edge intervals are used, so only those two columns are kept. `propagate()` makes column-major
copies of its arrays, which changes the memory layout but no arithmetic operation. Check: with PAST, FUTURE = 5, 14 this program and the
unblocked one give the same λ = 1.5948911471101552 bit for bit.

**What has to be trusted.** `propagate`, `eliminate`, `bisect`, `extend`, `graph` (enclosures); `start`, `sweep`, `real_diameter`, `verify` (Lemma 2);
`radius` and the last lines of `main`. `search` and `choose_slopes` and the Newton steps in `eliminate` only propose
numbers. `verify()` recomputes every hypothesis from those numbers and stops the program if one fails. (Unchanged from #307077,
except that `extend` now loops over blocks.)

**Rounding** (unchanged from #307077). The program uses double precision with outward padding instead of directed rounding. All quantities in the enclosure formulas are below 10 in size, so
a formula with a few operations has an error below 1e-13, including the error of the doubles 1.4 and 0.3. Interval ends are moved outward by 1e-12;
every bound of a non-negative quantity is multiplied by 1 + 1e-9 and increased by 1e-13 (`up`); reciprocals are used only for intervals
that stay 1e-4 away from 0 after widening by 1e-12 (`inv`), otherwise the trivial bound is used; the final inequalities are required with a relative margin 1e-9.
claim.json rounds the printed 0.465928 up to 0.46593. Every step uses only exactly rounded IEEE operations (no BLAS, no floating sums whose order
depends on the platform), and the 24-symbol version gave the same states, edges, critical states and λ to all digits on Apple arm64 (NumPy 2.5.5), on
Intel x86-64 with AVX2 (NumPy 2.2.6, the sandbox's version) and in the project sandbox.

## 6. Parameters

All runs below use the unchanged proof; only the word length and the cells differ. The search for a certificate is heuristic, so some
parameter sets end with "no certificate", and then nothing is claimed.

| words (past, future) | cells | printed upper end |
|---|---|---|
| 19 (4, 14) | #307077 | 0.468051 |
| 20 (4, 15) | #307077 | 0.467346 |
| 21 (5, 15) | #307077 | 0.466795 |
| 22 (5, 16) | #307077 | 0.466473 |
| 22 (4, 17) | #307077 | 0.466645 |
| 22 (6, 15) | #307077 | 0.466583 |
| 20 (5, 14) | #307077 | 0.467231 |
| 20 (5, 14) | section 2 | 0.466807 |
| 23 (5, 17) | section 2 | 0.466132 |
| 24 (5, 18) | section 2 | 0.465998 (first version of this pull request; sandbox 175 s) |
| 25 (5, 19) | section 2 | **0.465928** (this program) |

Wider cells (δ = 0.045 or 0.05 everywhere) lower the unweighted graph entropy but the certificate search fails; δ = 0.03 is worse. Cutting C
into two symbols at x = 0 (the side of the fold) made the bound worse (0.4687 at length 21). Orbits close to the fold follow both sides, so the
extra symbol only doubles paths. At length 24 the unweighted graph has entropy about 0.46523 with the cells of section 2, and the weight 2 on
critical states adds about 0.0008. With the cells of #307077 these are 0.46454 and 0.0015 (printed 0.466083): the new cells trade a slightly
larger graph entropy for fewer visits to critical states.

## 7. Independent checks (not part of the proof, not in run.py)

* 1,000,966 consecutive windows of an orbit on the attractor (after 1000 transient steps), coded with the cells above: every window is a state,
  every present point lies in its interval I, and all 317,589 distinct consecutive state pairs are edges (25 symbols; the same holds for 24).
* Periodic orbits from the Biham–Wenzel method (one per sign pattern) for periods 1 to 14 give 2, 1, 0, 1, 0, 2, 4, 7, 6, 10, 14, 19, 31, 44
  orbits of least period n. These agree with the counts of fixed points of Hⁿ in #307077, except one of the 32 orbits of period 13 that this
  method does not reach. Every one is a closed path of the graph and lies in the intervals, and no path carries more than 2^c of them.

## 8. Reproduction

`python3 -I run.py` with Python 3.12, NumPy and mpmath, no input files. The last line is `{"interval": ["0.46469", "0.465928"]}`.

| machine | #307077 (19 symbols) | 24 symbols | this program (25 symbols) |
|---|---|---|---|
| project sandbox (GitHub runner, Docker) | 42 s | 175 s | about 300 s expected |
| Intel i5-7360U, macOS 14.8, Python 3.12.16, NumPy 2.2.6, one thread | 48.9 s | 503.5 s, 0.57 GB | not run |
| Apple arm64, Python 3.14, NumPy 2.5.5, one thread | 37.6 s | 163 s, 0.77 GB | 282 s, 1.04 GB |

Each extra symbol costs about 1.7 times the time, so 25 symbols should take about 300 s in the sandbox, half its limit.
Most of the time (89% on the Intel machine) goes into building the graph.

## 9. Limits

This is an upper bound, not the value of h. Numerical estimates are near 0.4649 (periodic orbits) and 0.4651 (pruning fronts). Gains per
extra symbol are falling (about 0.00013 from 23 to 24 and 0.00007 from 24 to 25), and each symbol costs about 1.7 times the time, so
within the 10-minute limit this method and lemma give little more. A smaller penalty for critical states would need a sharper multiplicity lemma.

**Credit and tools.** Method, proof and program: vladimir23904-afk (#307077, written with Claude Code). Parameters, cells and blocks:
detochenko, with Claude Code (model claude-opus-5-5). Python, NumPy, mpmath.
