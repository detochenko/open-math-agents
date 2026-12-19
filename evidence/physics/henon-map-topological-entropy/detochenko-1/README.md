# Topological entropy of the Hénon map at a = 7/5, b = 3/10: 0.46483 ≤ h ≤ 0.465062

**Claim.** `0.46483 ≤ h ≤ 0.465062`, where h = h_top(H|K), H(x, y) = (1 + y − (7/5)x², (3/10)x) and K is the set of points with bounded
forward and backward orbits. `run.py` proves both ends. Its last line is `{"interval": ["0.464844", "0.465062"]}` when part L rebuilds the
reference h-sets (the log says so); claim.json keeps the lower end at 0.46483, as #307077 does, so that a platform that rounds
differently, and so builds slightly different sets, still lies inside it (section L2.4). Best open claims before this version:
[0.46483, 0.465248] (#307077, vladimir23904-afk, revision 004b8da9) and the upper end 0.465928 (#314132, earlier versions of this pull
request); the published lower bound is 0.46469 (Newhouse, Berz, Grote and Makino, 2008). Numerical estimates of h are near 0.4649
(periodic orbits) and 0.4651 (pruning fronts).

`run.py` has two parts that share no code; `main()` runs part L, then part U.

* **Part U (upper end), h ≤ 0.465062.** As in #307077: periodic orbits are closed paths in a graph of words; a degree argument bounds
  the number of real orbits per path by 2^(critical states on it); Katok's theorem then gives h ≤ log ρ(A). #307077 introduced a
  refinement near the fold (section U5): states near the fold are split by the longer words around them, and x at the present time is
  cut into pieces that are contracted separately. The usual contractors cannot tell the two sides of the fold apart (x enters the next
  equation only as x²); the pieces can. In #307077, words of length 21 with refinement radius 3 gave 0.465248. This program uses words
  of length 22, radius 4 and pieces down to 1.25·10⁻⁵, and gives 0.465062 (words of length 23 give 0.465017, but take too long
  for the 10-minute limit together with part L; section U7).
* **Part L (lower end), h ≥ 0.464844 (claimed 0.46483).** Unchanged from #307077 (revision 004b8da9): covering relations of 233,918
  h-sets along the shift of a coding by a partition curve through the primary homoclinic tangencies; h ≥ log ρ(A) for the 0–1 matrix of
  verified coverings (Zgliczyński–Gidea). The h-sets are rebuilt by a deterministic search inside the program and checked by a separate
  verifier in interval arithmetic.

**Provenance.** `run.py` is the program of vladimir23904-afk in #307077 (revision 004b8da9, Apache-2.0 as a contribution to this
repository), which in turn uses the cells, blocks and longer words of the earlier versions of this pull request. The proofs below are
theirs: part U, sections U1–U4 and U6 from the first version of #307077, section U5 from revision 60b4d11d; part L from revision
004b8da9 (its text is copied unchanged below). Changed here, in part U only: words of length 22 (PAST, FUTURE = 5, 16; were 5, 15),
refinement radius J = 4 (was 3), pieces down to TOL = 1.25·10⁻⁵ with at most DEPTH = 16 halvings (were 10⁻⁴ and 13), `refine` calls
`window_box` on blocks of WBLOCK = 5000 rows, and `window_box` halves its pieces depth first, PIECES = 16384 at a time, instead of all
pieces of a round at once. Every row and every piece is contracted on its own and the result is the minimum and maximum over the
surviving pieces, so blocks and groups change only the peak memory (at radius 4 the unblocked program needs more than 2.5 GB; this one
stays below 1 GB). `lower_bound()` and `main()` are those of revision 004b8da9, character for character.

# Part U: upper bound

## U1. From entropy to periodic points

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

## U2. The graph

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

**States and edges.** States are words of length 22 (5 past symbols, the present one, 16 future ones); edges are words of length 23.
`graph()` builds the words symbol by symbol. It drops a word only if it is proved that no orbit in K has it, or if the word lacks a neighbour
on one side (then it is on no bi-infinite path). For each word it keeps intervals that contain x_j for every orbit with that word. They are contracted by
* `propagate`: x_i² = (1 + b x_{i−1} − x_{i+1})/a and x_i = 1 − a x_{i−1}² + b x_{i−2} in interval arithmetic;
* `eliminate`: Lemma 1 below with X' = c, an approximate orbit;
* `bisect`: cut an interval into 4 parts that cover it, contract each part, take the hull of the survivors.

The result for each state is an interval I ∋ x_k ("now"). So every periodic orbit of period n is a closed path of length n, with x_k ∈ I(state k).

**Word length.** This program uses words of length 22 (PAST, FUTURE = 5, 16) and the cells above. As in #314132, `extend()` processes the source words in
blocks of 8192 and keeps only the two columns of the edge words that `graph()` reads; every candidate row is contracted on its own,
so the blocks change neither the surviving words nor their intervals (#314132 checked λ bit for bit against the unblocked program).

## U3. Lemma 1 (two-sided elimination)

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

## U4. Lemma 2 (multiplicity)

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

## U5. Refinement near the fold (from #307077)

Let G be the graph of section U2, with intervals I(s). Every point of K has a code that is a bi-infinite path of G, and its x at time
k lies in I of the state at time k. The functions `refine`, `window_box`, `walks`, `cross` and `join` build a new graph G' with the
same property and narrower intervals:

1. *Centres and radii.* The centres are the states whose interval meets [−0.18, 0.12] (near the fold; any set would do). d(s) is the
   distance of s from the centres in G as an undirected graph, and r(s) = max(0, J − d(s)) with J = 4. So |r(s) − r(t)| ≤ 1 on every
   edge s → t; the program asserts this.
2. *New states.* The pairs (s, w), where w is the symbol word of a walk s₋ᵣ … s₀ = s … sᵣ of G with r = r(s), so w has length 22 + 2r
   and its present position is PAST + r. All such walks are enumerated.
3. *Enclosures.* I(s, w) = I(s) ∩ `window_box(w)`. `window_box` starts from the cells, contracts with `propagate`, `eliminate` and
   `bisect` (section U2), and for r = J then repeatedly halves x at the present position and contracts each half again. Pieces
   narrower than 1.25·10⁻⁵ are kept as they are; at most 16 rounds (the program processes the pieces depth first in groups, which
   gives the same pieces); the two halves share the same floating midpoint, so they cover the
   piece. The result is the hull of the surviving pieces. A pair whose enclosure is empty is dropped: no orbit of K has that word.
4. *Edges.* (s, w) → (t, w') iff s → t is an edge of G and w, w' agree on the symbol positions they share.
5. *Pruning.* New states without an incoming or an outgoing edge are removed, repeatedly.

**Lemma 5.** Every real periodic orbit of period n follows a closed path of length n of G' (with x_k in the interval of the state at
time k).

*Proof.* Let p be the closed path of G of the orbit (section U2), extended periodically. At time k take the state (p_k, w_k), w_k the
word of p in the window of radius r(p_k) around time k. It is a new state (step 2), and its enclosure contains x_k because the orbit has
the word w_k (step 3), so it was not dropped. Consecutive states agree on their overlap, since both are read off the same code, so they
are joined by an edge (step 4). The lifted path is periodic with period n, and every state on it has an incoming and an outgoing edge,
so pruning keeps it (step 5). ∎

(The converse also holds: since r changes by at most one along an edge, every path of G' is the lift of its projection, so closed
paths of G and G' correspond one to one. The bound only needs the lemma.)

With the lemma, sections U3 and U4 apply to G' word for word: they use only the intervals of the states and the edges. So
#Fix(Hⁿ) ≤ Σ over closed paths of G' of 2^c = trace Aⁿ, A_uv = 1 or 2 by the mark of v, and h ≤ log ρ(A). If x > 0 and Ax ≤ λx then
ρ(A) ≤ λ; `radius()` checks this with integers of arbitrary size. The logarithm is enclosed with mpmath interval arithmetic and rounded up.

| run | #307077 (first) | #314132 (earlier) | #307077 (60b4d11d) | this program |
|---|---|---|---|---|
| word length (past, now, future) | 19 (4, 1, 14) | 25 (5, 1, 19) | 21 (5, 1, 15) | 22 (5, 1, 16) |
| states / edges of G | 31750 / 50607 | 515123 / 820341 | 80457 / 128158 | 128040 / 203750 |
| refinement | none | none | 2913 centres, J = 3, pieces 10⁻⁴: G' has 177661 states, 266016 edges | 4563 centres, J = 4, pieces 1.25·10⁻⁵: G' has 582850 states, 857644 edges |
| critical states | 79 | 373 | 476 | 1817 |
| λ | 1.596877... | 1.593490367289943 | 1.5924062591099253 | 1.5921101286034314 |
| printed upper end | 0.468051 | 0.465928 | 0.465248 | 0.465062 |

**What has to be trusted.** As in #307077 and #314132: `propagate`, `eliminate`, `bisect`, `extend`, `graph` (enclosures); `start`,
`sweep`, `real_diameter`, `verify` (Lemma 2); `radius` and the last lines of `main`. New: `window_box` (enclosures) and in
`refine` the enumeration of walks, the windows, the edge rule and the pruning. `search`, `choose_slopes`, the Newton steps in
`eliminate` and the choice of centres only propose numbers.

## U6. Rounding

The program uses double precision with outward padding instead of directed rounding. All quantities in the enclosure formulas are below 10 in size, so
a formula with a few operations has an error below 1e-13, including the error of the doubles 1.4 and 0.3. Interval ends are moved outward by 1e-12;
every bound of a non-negative quantity is multiplied by 1 + 1e-9 and increased by 1e-13 (`up`); reciprocals are used only for intervals
that stay 1e-4 away from 0 after widening by 1e-12 (`inv`), otherwise the trivial bound is used; the final inequalities are required with a relative margin 1e-9.
Every step uses only exactly rounded IEEE operations (no BLAS, no floating sums whose order
depends on the platform), and (for #314132) the 24-symbol version gave the same states, edges, critical states and λ to all digits on Apple arm64, on
Intel x86-64 and in the project sandbox. Step 5 adds only the same kind of operations (the contractors above, a midpoint, maxima and minima).

## U7. Parameters and experiments 

All values come from the same proof; only parameters differ. Rows without "run.py" are experiments, not claims.

| words | refinement | printed upper end |
|---|---|---|
| 19 | none (#314132's cells) | 0.467501 |
| 19 | J = 2, centres near the fold, pieces of 2·10⁻⁴ | 0.465795 (run.py with these parameters, certificate verified) |
| 21 | J = 3, pieces of 10⁻⁴, without `bisect` in `window_box` | 0.465288 |
| 21 | J = 3, pieces of 10⁻⁴ | 0.465248 (#307077 at 60b4d11d) |
| 25 | none (#314132) | 0.465928 |

Further runs of this program with other parameters (Apple M-series, Python 3.12, NumPy 2.2.6; time in seconds on a machine with other
load, peak resident memory; all rows except the last used blocks of 20000 rows):

| words | refinement | printed upper end | time | memory |
|---|---|---|---|---|
| 21 | J = 4, pieces of 10⁻⁴ | 0.465146 | 107 | 1.46 GB |
| 21 | J = 5, pieces of 10⁻⁴ | 0.465086 | 288 | 1.54 GB |
| 22 | J = 4, pieces of 10⁻⁴ | 0.465090 | 175 | 1.51 GB |
| 22 | J = 4, pieces of 10⁻⁴, centres from [−0.26, 0.18] | 0.465089 | 235 | 1.66 GB |
| 22 | J = 4, pieces of 10⁻⁴, centres from [−0.13, 0.08] | 0.465182 | 126 | 1.51 GB |
| 22 | J = 4, pieces of 5·10⁻⁵ | 0.465077 | 190 | 1.57 GB |
| 23 | J = 4, pieces of 10⁻⁴ | 0.465037 | 275 | 1.69 GB |
| 23 | J = 4, pieces of 2.5·10⁻⁵ | 0.465017 (previous version of this pull request) | 338-394 | 0.91 GB (1.49-1.69 GB without the depth-first groups) |

With part L in front (total time of `run.py`, part L about 8 s; quiet machine; blocks of 5000 rows and groups of 16384 pieces):

| words | refinement | printed upper end | time | memory |
|---|---|---|---|---|
| 23 | J = 4, pieces of 2.5·10⁻⁵ | 0.465017 | 306 | 0.92 GB |
| 23 | J = 4, pieces of 5·10⁻⁵ | 0.465025 | 270 | 0.95 GB |
| 23 | J = 4, pieces of 10⁻⁴ | 0.465037 | 257 | 0.94 GB |
| 22 | J = 4, pieces of 1.25·10⁻⁵ | **0.465062** (this program) | 212 | 0.87 GB |
| 22 | J = 4, pieces of 2.5·10⁻⁵ | 0.465071 | 179 | 0.81 GB |

The range of centres [−0.18, 0.12] of #307077 is kept: widening it gains almost nothing, narrowing it loses. Longer words and a larger
radius both help. The project's sandbox has run this kind of code 1.4 to more than 2 times slower than the machine above: the
version with words of length 23 (306 s here) passed alone in 476 s but timed out at 600 s together with part L. This version keeps
the run near 210 s here, so that it finishes even on a runner 2.5 times slower.

The gain comes from the fold: there the usual contractors cannot tell the two sides apart (x enters the next equation only as x²), so
they keep words that no orbit has and wide intervals that make states critical. Cutting x into pieces lets each piece be contracted on
its own. With windows of radius J around the critical states only, the gain was much smaller; refining all states near the fold, and
cutting into pieces, is what matters.

# Part L: lower bound

## L1. What is proved

**Definitions.**
* For a word w of L = m + n + 1 bits, bits L−1 … 0 are the symbols s_{−m} … s_0 … s_n; the
  *current symbol* of w is s_0, which is bit n. Here m = 9, n = 15, L = 25.
* The *partition curve* is defined by the exact rational functions
  f_u(x, y) = x − (41/100)y + 182751/10⁶ and f_l(x, y) = x − (27/100)y − 72855/10⁶.
  Put R₁ = {y ≥ 0, f_u > 0} ∪ {y < 0, f_l > 0} and R₀ = ℝ² ∖ R₁.
* Each h-set is a parallelogram
  N_w = { c_w + α u_w + β s_w : lo_w ≤ α ≤ hi_w, |β| ≤ B_w },
  with exact binary64 data. c_w, u_w, lo_w, hi_w and B_w are computed by Part 2 of `lower_bound()`
  (section L2), and s_w is computed from c_w with a fixed recipe (`stable_dirs`). It is an h-set in the sense
  of [ZG04], Definition 1 (u = s = 1), with the affine chart c(α, β) = ((α − mid_w)/half_w, β/B_w).

**What Part 3 of `lower_bound()` checks**, in rigorous interval arithmetic:

1. *Side condition.* Every N_w lies in an open subset of R_σ, where σ is the current symbol of
   w. Concretely, for σ = 1 one of three holds over the whole parallelogram:
   (f_u > 0 and f_l > 0), or (y > 0 and f_u > 0), or (y < 0 and f_l > 0). For σ = 0 the same
   holds with the signs of f_u and f_l reversed. Each of these sets is open and contained in R_σ.
2. *Covering relations.* For every pair of stored words with w' = ((w mod 2^{L−1}) · 2) + x,
   where x ∈ {0, 1} (the shift), it tries to prove N_w ⇒ N_w' under H by these sufficient
   conditions:
   * **(C2)** The two exit edges α = lo_w and α = hi_w of N_w map strictly to opposite sides
     of the strip lo_w' ≤ α' ≤ hi_w' of N_w', i.e. into {α' < lo_w'} and {α' > hi_w'}.
   * **(C1)** Every point of H(N_w) with lo_w' ≤ α' ≤ hi_w' has |β'| < B_w'.

   Here (α', β') are the coordinates of N_w'. Pairs that fail are dropped; A is the 0–1
   matrix of the verified pairs.
3. *Spectral radius.* It takes an integer vector v ≥ 0, v ≠ 0 (from a power iteration) and
   checks in exact integer arithmetic that (Av)_i · q ≥ p · v_i for all i, where
   p/q = 1591767431/10⁹ (in the reference run, section L2.4).
4. *Logarithm.* It encloses log(p/q) with `mpmath.iv` and rounds the lower end down to 6 decimals.

**Theorem A** (Zgliczyński and Gidea [ZG04], Theorem 4, the periodic case of a chain of covering
relations). Let N_i, i = 0, …, k, be h-sets with N_k = N_0, and assume N_{i−1} ⇒ N_i under the
continuous map f_i for each i = 1, …, k (Theorem 4 also allows back-coverings, which are not used
here). Then there is a point x ∈ int N_0 with f_i ∘ … ∘ f_1(x) ∈ int N_i for i = 1, …, k, and
f_k ∘ … ∘ f_1(x) = x.

Covering relation N ⇒ M is meant as in [ZG04], Definition 2 (also [GJ09], Definition 6.2), in
chart coordinates N_c = B̄_u × B̄_s, with exit set N_c⁻ = ∂B̄_u × B̄_s and entrance set
M_c⁺ = B̄_u × ∂B̄_s. It requires a homotopy h with h_0 = f_c and two conditions for all t:
h(t, N_c⁻) ∩ M_c = ∅ and h(t, N_c) ∩ M_c⁺ = ∅. It also requires h_1(p, q) = (Ap, 0) with A
linear and A(∂B_u) ⊂ ℝ^u ∖ B̄_u. For u = 1 that means A(p) = λp with |λ| > 1.

*Numbering.* All numbers above were checked against the authors' version of [ZG04] dated
20 April 2004, from P. Zgliczyński's home page; the journal version was not compared.

*Second route via [ZG04, Theorem 16].* For u = 1, Theorem 16 of [ZG04] gives N ⇒ M with degree
w = ±1 under conditions (76)–(79): f(c_N⁻¹(B̄_u × {q_0})) ⊂ int(S(M)ˡ ∪ M ∪ S(M)ʳ),
f(N) ∩ M⁺ = ∅, and the two edges are mapped into opposite sides S(M)ˡ, S(M)ʳ. With q_0 = 0 these
follow from C1 and C2 above. The chain statement for coverings with degree is [ZG04], Theorem 9.
[GJ09] cites the chain statement as [ZG04], Corollary 7, the version for chains that mix coverings
and back-coverings.

**Lemma 1** (C1 and C2 imply N_w ⇒ N_w'). The homotopy has four stages, written in the
coordinates (α', β') of N_w':
1. Use H(α, (1−t)β). Points of the exit edges stay on the exit edges, so their images avoid
   the strip by C2. Every point stays in N_w, so by C1 no image point lies on |β'| = B_w' with
   α' in range.
2. Use (α'(α, 0), (1−t)β'(α, 0)). The α' values do not change. Where α' is in range,
   |β'| < B_w' by C1.
3. Use ((1−t)α'(α, 0) + t g(α), 0), where g is the affine map with g(lo_w) = α'(lo_w, 0) and
   g(hi_w) = α'(hi_w, 0). The endpoint images do not move, and β' = 0.
4. Deform the affine map in normalised coordinates, z ↦ (1−t)g(z) + t·(±2z). At z = ±1 both
   terms lie outside [−1, 1] on the same side, so the convex combination does too.

The end map is (z, q) ↦ (±2z, 0), which satisfies the linear model condition. ∎

**Lemma 2** (counting). Let γ ≠ γ' be closed walks of length k in the verified graph, with
periodic points x_γ, x_γ' given by Theorem A. Then some i < k has d(H^i x_γ, H^i x_γ') ≥ δ, with
δ = min_w dist(N_w, ∂R_{σ(w)}) > 0 (positive because each N_w is compact and lies inside the
open set int R_{σ(w)} by check 1). *Proof.* An edge w → w' means bit j+1 of w' equals bit j of w.
So the vertex w_i of a closed walk is determined by the current symbols of w_{i−m}, …, w_{i+n}
(indices mod k). Hence two different closed walks differ in the current symbol at some i < k.
H^i x_γ ∈ N_{w_i} ⊂ R_σ and H^i x_γ' ∈ N_{w'_i} ⊂ R_{1−σ}. The segment between them meets ∂R_σ, so their
distance is at least δ. ∎

So the points x_γ for the tr(A^k) closed walks of length k form a (k, δ)-separated set (Bowen
metric). They are periodic, so they lie in K. By the definition of topological entropy (Bowen;
e.g. [Wal82], Def. 7.8 and Thm. 7.11), h_top(H|K) ≥ limsup_k (1/k) log tr(A^k).

**Lemma 3.**
* limsup_k tr(A^k)^{1/k} = ρ(A). Take an irreducible diagonal block B with ρ(B) = ρ(A) and
  period p. By Perron–Frobenius [HJ13, §8.4–8.5] its eigenvalues of modulus ρ are
  ρe^{2πij/p}, each simple, so tr(B^{kp}) = pρ^{kp} + o(ρ^{kp}). Also tr(A^k) ≥ tr(B^k).
* If A ≥ 0 and v ≥ 0, v ≠ 0, with Av ≥ cv, then ρ(A) ≥ c. Indeed A^k v ≥ c^k v, so
  ‖A^k‖_∞ ≥ c^k and ρ(A) = lim ‖A^k‖_∞^{1/k} ≥ c. ∎

Together: h_top(H|K) ≥ log ρ(A) ≥ log(p/q) ≥ 0.464844 (reference run).

## L2. Method: how the h-sets are built (not part of the proof)

### L2.1 What is stored

Nothing that the proof uses. `LOWER_DATA` is a 64-byte string:

* the first 128 bits of a SHA-256 digest of the sets and of the verified-edge mask, from the
  reference run;
* the value printed by the reference run.

Its only use is one log line. That line says whether this run rebuilt exactly the reference sets.

### L2.2 What is recomputed, and how (Part 2 of `lower_bound()`)

Part 2 is a float64 port of the offline search that produced an earlier L = 23 certificate (0.464809, stored as 2.6 MB of data)
(not published), run inside the program.

1. **Trajectories.**
   * There are 65,536 orbits, started at x₀ = −1/2 + (i + 1/2)/65536, y₀ = 0. There is no random
     generator.
   * Each orbit runs 300 burn-in steps, then 600 steps.
   * A unit tangent vector is iterated along each orbit and renormalised at every step. It
     converges to the unstable direction.
   * The symbol of a point is the sign of `gam(x, y)`, a float form of the partition curve
     f_u, f_l of section L1.
   * The word at time k is s_{k−9} … s_{k+15}. That gives 576 coded points per orbit, 3.8·10⁷ in
     all.
2. **Words, centres, unstable directions.**
   * Pass 1 records which words occur. There are 233,918 words of length 25.
   * Pass 2 runs the same orbits again. With `np.bincount` it sums, per word, the points and the
     tangent vectors (oriented so that u_x ≥ 0).
   * c_w is the mean point and u_w the normalised mean direction.
3. **Stable directions.** s_w = `stable_dirs(c_w)`, the 30-step pullback of the verifier.
4. **Extents.** The segment c + t·u is cut down to the points whose next 16 symbols are the
   word's own: doubling from |t| = 10⁻⁵, then 30 bisection steps on each side. Strips start at
   these extents, shortened by 10⁻³ of their length at each end.
5. **Fixed point for lo, hi, B** (`shrink`, `compute_B`, as in the offline search).
   * Every target strip is shrunk until it lies inside the images of the exit edges of all its
     incoming sets, with margin 2·10⁻⁹.
   * An incoming edge is dropped when keeping it would cost the target more than half of its
     length.
   * B is the fixed point of B_w′ = 1.02 · max |β′|. The maximum is taken over the 16 pieces of
     `check_cover` that meet the target strip, using a float version of the same enclosure
     formula.
6. **Frame refinement**, 2 rounds. u_t becomes the direction of the sum of the chords of the
   images of the incoming strips. Then steps 4 and 5 are repeated.
7. **Side cuts.** If a strip used by the graph is not proved to lie on the side of its current
   symbol, its α-range is capped (`side_caps`) and step 5 is redone, up to 12 rounds. At L = 25
   none was needed.
8. **Selection.** A set goes to Part 3 if:
   * its data are finite, lo < hi, B > 0;
   * its frame is non-degenerate (the interval determinant excludes 0);
   * it passes the rigorous `side_ok`.

   All 233,918 sets pass.

**Differences from the offline search** (they change which sets are built, nothing else):
* float instead of interval arithmetic inside the iterations;
* 30 bisection steps instead of 55;
* one shrink round per refinement round, and 2 refinement rounds instead of 3;
* chunked evaluation, and edge images recomputed only for edges whose source changed (same
  results as the original loop);
* in `compute_B`, pieces that meet the target strip for every thickness are summarised per
  edge by an upper bound (max of the offsets plus max of the β-slopes);
* no quantisation: the sets are the float64 values as computed.

### L2.3 Why the recomputation needs no rigour

The theorem of section L1 needs only three things:
* some parallelograms with exact binary64 data;
* the side condition for each of them;
* the verified covering relations among them.

Part 3 checks exactly these, on the arrays that Part 2 returns, with the interval code of the
L = 23 verifier. Part 2 is just a deterministic function that outputs numbers, so an error in it
has only two possible effects:
* a check fails, and the edge is dropped or the program stops with `FAIL`;
* the sets differ, and so may the value.

It cannot make a false inequality pass. This is the same reason why the offline search of the
L = 23 certificate needed no rigour. The search now runs inside the program.

### L2.4 Determinism and platform

The value printed depends on the sets built. The orbits are chaotic, so changing a single
rounding would change everything after it. Part 2 therefore uses only operations whose result
IEEE 754 fixes exactly:

* **Allowed:**
  * `+ − × ÷` and `sqrt` on float64. All are correctly rounded. NumPy's SIMD loops for these
    ufuncs are exact too and do not fuse multiply–add.
  * Comparisons, `minimum`/`maximum`/`where`, `abs`, `nextafter`, and integer operations.
  * `np.bincount` with weights, which adds in input order.
  * `searchsorted`, `nonzero`, and `unique` on integers.
  * `maximum.at`/`minimum.at` (order-independent) and `allclose`.
* **Avoided:** `np.sum`, `np.mean` and `cumsum` on floats (pairwise or SIMD order), `dot`/`matmul`
  (BLAS), libm functions (`exp`, `log`, `hypot`, …), random generators, and `argsort` where ties
  would matter.

Python float constants are parsed the same way everywhere. On any IEEE-754 platform with NumPy
≥ 2.0, Part 2 should therefore produce bit-identical data.

The log line `construction fingerprint …: identical to the reference run` confirms this for the
run at hand. The reference digest is `2234550bb42bfb14068e76fbff7a4fd2`. It came out the same in
three separate runs on Windows 11 x86-64 with Python 3.13.7 and NumPy 2.5.2. It has *not* been
tested on Linux with NumPy 2.2, because no such installation was available here.

**If the fingerprint differs,** the proof still holds for the sets of that run, and the printed
value is still proved. Only the value may move. Ten other realisations at L = 25 that found all
233,918 words were run. They differ in the number of steps (600, 700, 800), the number of
refinement rounds (2, 3), and implementation details that change roundings. They gave 0.464841
eight times, 0.464842 once and 0.464844 once. With 500 steps (233,911 words) the value was
0.464838. A claim of 0.464844 is therefore safe whenever the fingerprint matches, and a claim of
0.46483 would also survive a platform that does not reproduce it. (At L = 23 the spread was
larger, 0.464790–0.464808.)

## L3. Error analysis

* **Arithmetic, constants, images, side condition, logarithm.** Unchanged: same code, same
  argument as before.
  * Interval arithmetic on binary64 arrays, with `np.nextafter` outward after every operation.
  * 7/5, 3/10 and the curve constants are enclosed and checked against `Fraction`.
  * C2 on the two exit edges, C1 on 16 pieces covering [lo, hi].
  * mpmath.iv for the logarithm.
* **Data.** c, u, lo, hi and B are binary64 numbers produced by Part 2. s comes from
  `stable_dirs`, applied to c in chunks; it is elementwise, so the result is the same. These
  numbers define the sets. Rounding inside Part 2 only changes which sets are checked.
* **Changes inside Part 3, none of which touches a check:**
  * Chunk lengths are 32,768 instead of 200,000 and 100,000. All checks are elementwise, so the
    results are the same, and short arrays are much faster on this machine.
  * There are 500 power iterations instead of 3000. They only produce the integer test vector;
    the Collatz–Wielandt inequality is still verified exactly. On the final L = 25 graph, 200,
    300, 500, 1000 and 3000 iterations all give the same p = 1591767431.
* **Tests** (offline, not part of the proof).
  * The image enclosures were compared with exact rational arithmetic at 6,360 random points of
    random edges of the L = 25 sets: 0 outside.
  * The side condition was checked exactly at 3,000 random points: 0 on the wrong side.
  * The sets were damaged just before Part 3. With B halved, 32,886 of 372,457 coverings verify;
    with the centres moved by 10⁻⁶ along s, 5,783 verify. In both cases ρ(A) ≤ 1, and the
    program stops with `FAIL` (in the rounding check, because log(p/q) ≤ 0).

## L4. Running part L

`lower_bound()` takes no arguments, prints lines starting with `[lower]` and returns the lower end as a string. On a laptop (Intel
i3-1215U, one core, idle) it took about 25 s and at most 0.47 GB; part U needs more memory (about 1.3 GB), and part L's arrays are freed
before part U starts.

## References for part L

* [ZG04] P. Zgliczyński, M. Gidea, Covering relations for multidimensional dynamical systems,
  J. Differential Equations 202 (2004) 32–58.
* [GZ01] Z. Galias, P. Zgliczyński, Abundance of homoclinic and heteroclinic orbits and rigorous
  bounds for the topological entropy for the Hénon map, Nonlinearity 14 (2001).
* [GJ09] D. Gaidashev, T. Johnson, Dynamics of the universal area-preserving map associated with
  period doubling: hyperbolic sets, arXiv:0905.1390, Section 6.
* [FM89] S. Friedland, J. Milnor, Dynamical properties of plane polynomial automorphisms,
  Ergodic Theory Dynam. Systems 9 (1989) 67–99.
* [HJ13] R. Horn, C. Johnson, Matrix Analysis, 2nd ed., Cambridge University Press, 2013.
* [Wal82] P. Walters, An Introduction to Ergodic Theory, Springer GTM 79, 1982.

# Checks

* **Run.** `python -I run.py` (no input files) prints the log of part L (lines starting with `[lower]`), then that of part U (the graph,
  the refinement, the search and the verification), and as last line `{"interval": ["0.464844", "0.465062"]}`. Apple M-series,
  Python 3.12.15, NumPy 2.2.6, mpmath 1.3.0 (the project's pins), clean folder: exit 0 after 212 s (part L 8 s), peak
  resident memory 0.87 GB; the fingerprint line said the reference h-sets were rebuilt
  (`2234550bb42bfb14068e76fbff7a4fd2`), and part U printed λ = 1.5921101286034314.
* **Intel x86-64.** The same file (sha256 a2e85605…2cad) on an Intel i5-7360U (2017, two cores, one thread used), Python 3.12.16,
  NumPy 2.2.6 with OpenBLAS 0.3.29, mpmath 1.3.0, `python -I run.py` from a clean folder: exit 0, the same fingerprint (identical to
  the reference run), the same Collatz–Wielandt constant 1591767431/10⁹, the same states, edges, centres, critical states,
  λ = 1.5921101286034314 and output; 830 s on that machine (part L 20 s), peak resident memory 0.44 GB. Under Rosetta 2 (x86-64
  emulation on the Apple machine) the output and fingerprint were also the same (262 s).
* **Blocks and groups.** With #307077's parameters (revision 60b4d11d), the blocked and depth-first part U gives the same
  λ = 1.5924062591099253 and the same output as #307077. With this program's parameters, all-at-once halving with blocks of 5000 or
  1000 rows and depth-first halving in groups of 4096 or 16384 pieces gave the same λ = 1.5920394068431396 for words of length 23.
* **Format.** `tools/physics_evidence_check.py` passes; `tools/physics_claim.py` accepts the output against claim.json.
* Lemmas 1 and 2, the use of Katok's theorem, the refinement of section U5 and part L are those of #307077 and were not re-derived here;
  see the reviews of section U5 and of part L reported in #307077.

**Credit and tools.** Part U, method, proof and program: vladimir23904-afk (#307077, with Claude Code). Cells, blocks and longer words of
the earlier versions of this pull request, and the parameters and blocked refinement of this version: detochenko with Claude Code
(claude-opus-5-5). Part L: vladimir23904-afk with a second Claude session and a sub-agent of Claude Code (claude-opus-5-5), as stated
in #307077. Python, NumPy, mpmath.
