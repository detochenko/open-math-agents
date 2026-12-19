# Topological entropy of the Hénon map at a = 7/5, b = 3/10: h ≤ 0.465017 (refinement near the fold, longer words and radius 4)

**Claim.** `0.46469 ≤ h ≤ 0.465017`, where h = h_top(H|K), H(x, y) = (1 + y − (7/5)x², (3/10)x) and K is the set of points with bounded
forward and backward orbits. `run.py` proves the upper end and prints `{"interval": ["0.46469", "0.465017"]}`. The lower end is not
computed here: it is the published bound of Newhouse, Berz, Grote and Makino (2008), which the problem's contract allows as the other end.
Since its revision 004b8da9, #307077 also proves 0.46483 ≤ h (covering relations of h-sets, its part L); this program does not contain
that part, so it improves on #307077 at the upper end only.
Earlier upper ends on this site: 0.4681 (first version of #307077), 0.465928 (#314132, first versions of this pull request) and 0.465248 (#307077, vladimir23904-afk, which introduced the refinement used here). Numerical estimates of
h are near 0.4649 (periodic orbits) and 0.4651 (pruning fronts).

**Method.** As in #307077: periodic orbits are closed paths in a graph of words; a degree argument bounds the number of real orbits per
path by 2^(critical states on it); Katok's theorem then gives h ≤ log ρ(A). New is a refinement near the fold (section 5): states near
the fold are split by the longer words around them, and x at the present time is cut into pieces that are contracted separately. The
usual contractors cannot tell the two sides of the fold apart (x enters the next equation only as x²); the pieces can. This removes many
words that no orbit has and narrows the intervals, so fewer states are critical. In #307077, words of length 21 with refinement radius 3
gave 0.465248; without refinement, words of length 25 gave 0.465928 (#314132). This program uses words of length 23, radius 4 and
pieces down to 2.5·10⁻⁵, and gives 0.465017.

**Provenance.** `run.py` is the program of vladimir23904-afk in #307077 (revision 60b4d11d, Apache-2.0 as a contribution to this
repository), which in turn uses the cells, blocks and longer words of the earlier versions of this pull request. The proof below is
theirs (sections 1–4 and 6 from the first version of #307077, section 5 from its current version), with the parameters changed. Changed
here, and nothing else: words of length 23 (PAST, FUTURE = 5, 17; were 5, 15), refinement radius J = 4 (was 3), pieces down to
TOL = 2.5·10⁻⁵ with at most DEPTH = 15 halvings (were 10⁻⁴ and 13), `refine` calls `window_box` on blocks of WBLOCK = 5000 rows,
and `window_box` halves its pieces depth first, PIECES = 16384 at a time, instead of all pieces of a round at once. Every row and every
piece is contracted on its own and the result is the minimum and maximum over the surviving pieces, so blocks and groups change only the
peak memory (at radius 4 the unblocked program needs more than 2.5 GB; this one stays below 0.92 GB).

# The proof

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

**States and edges.** States are words of length 23 (5 past symbols, the present one, 17 future ones); edges are words of length 24.
`graph()` builds the words symbol by symbol. It drops a word only if it is proved that no orbit in K has it, or if the word lacks a neighbour
on one side (then it is on no bi-infinite path). For each word it keeps intervals that contain x_j for every orbit with that word. They are contracted by
* `propagate`: x_i² = (1 + b x_{i−1} − x_{i+1})/a and x_i = 1 − a x_{i−1}² + b x_{i−2} in interval arithmetic;
* `eliminate`: Lemma 1 below with X' = c, an approximate orbit;
* `bisect`: cut an interval into 4 parts that cover it, contract each part, take the hull of the survivors.

The result for each state is an interval I ∋ x_k ("now"). So every periodic orbit of period n is a closed path of length n, with x_k ∈ I(state k).

**Word length.** This program uses words of length 23 (PAST, FUTURE = 5, 17) and the cells above. As in #314132, `extend()` processes the source words in
blocks of 8192 and keeps only the two columns of the edge words that `graph()` reads; every candidate row is contracted on its own,
so the blocks change neither the surviving words nor their intervals (#314132 checked λ bit for bit against the unblocked program).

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

## 5. Refinement near the fold (new)

Let G be the graph of section 2, with intervals I(s). Every point of K has a code that is a bi-infinite path of G, and its x at time
k lies in I of the state at time k. The functions `refine`, `window_box`, `walks`, `cross` and `join` build a new graph G' with the
same property and narrower intervals:

1. *Centres and radii.* The centres are the states whose interval meets [−0.18, 0.12] (near the fold; any set would do). d(s) is the
   distance of s from the centres in G as an undirected graph, and r(s) = max(0, J − d(s)) with J = 4. So |r(s) − r(t)| ≤ 1 on every
   edge s → t; the program asserts this.
2. *New states.* The pairs (s, w), where w is the symbol word of a walk s₋ᵣ … s₀ = s … sᵣ of G with r = r(s), so w has length 23 + 2r
   and its present position is PAST + r. All such walks are enumerated.
3. *Enclosures.* I(s, w) = I(s) ∩ `window_box(w)`. `window_box` starts from the cells, contracts with `propagate`, `eliminate` and
   `bisect` (section 2), and for r = J then repeatedly halves x at the present position and contracts each half again. Pieces
   narrower than 2.5·10⁻⁵ are kept as they are; at most 15 rounds (the program processes the pieces depth first in groups, which
   gives the same pieces); the two halves share the same floating midpoint, so they cover the
   piece. The result is the hull of the surviving pieces. A pair whose enclosure is empty is dropped: no orbit of K has that word.
4. *Edges.* (s, w) → (t, w') iff s → t is an edge of G and w, w' agree on the symbol positions they share.
5. *Pruning.* New states without an incoming or an outgoing edge are removed, repeatedly.

**Lemma 5.** Every real periodic orbit of period n follows a closed path of length n of G' (with x_k in the interval of the state at
time k).

*Proof.* Let p be the closed path of G of the orbit (section 2), extended periodically. At time k take the state (p_k, w_k), w_k the
word of p in the window of radius r(p_k) around time k. It is a new state (step 2), and its enclosure contains x_k because the orbit has
the word w_k (step 3), so it was not dropped. Consecutive states agree on their overlap, since both are read off the same code, so they
are joined by an edge (step 4). The lifted path is periodic with period n, and every state on it has an incoming and an outgoing edge,
so pruning keeps it (step 5). ∎

(The converse also holds: since r changes by at most one along an edge, every path of G' is the lift of its projection, so closed
paths of G and G' correspond one to one. The bound only needs the lemma.)

With the lemma, sections 3 and 4 apply to G' word for word: they use only the intervals of the states and the edges. So
#Fix(Hⁿ) ≤ Σ over closed paths of G' of 2^c = trace Aⁿ, A_uv = 1 or 2 by the mark of v, and h ≤ log ρ(A). If x > 0 and Ax ≤ λx then
ρ(A) ≤ λ; `radius()` checks this with integers of arbitrary size. The logarithm is enclosed with mpmath interval arithmetic and rounded up.

| run | #307077 (first) | #314132 (earlier) | #307077 (60b4d11d) | this program |
|---|---|---|---|---|
| word length (past, now, future) | 19 (4, 1, 14) | 25 (5, 1, 19) | 21 (5, 1, 15) | 23 (5, 1, 17) |
| states / edges of G | 31750 / 50607 | 515123 / 820341 | 80457 / 128158 | 203520 / 323884 |
| refinement | none | none | 2913 centres, J = 3, pieces 10⁻⁴: G' has 177661 states, 266016 edges | 7223 centres, J = 4, pieces 2.5·10⁻⁵: G' has 930041 states, 1368447 edges |
| critical states | 79 | 373 | 476 | 2847 |
| λ | 1.596877... | 1.593490367289943 | 1.5924062591099253 | 1.5920394068431396 |
| printed upper end | 0.468051 | 0.465928 | 0.465248 | 0.465017 |

**What has to be trusted.** As in #307077 and #314132: `propagate`, `eliminate`, `bisect`, `extend`, `graph` (enclosures); `start`,
`sweep`, `real_diameter`, `verify` (Lemma 2); `radius` and the last lines of `main`. New: `window_box` (enclosures) and in
`refine` the enumeration of walks, the windows, the edge rule and the pruning. `search`, `choose_slopes`, the Newton steps in
`eliminate` and the choice of centres only propose numbers.

## 6. Rounding

The program uses double precision with outward padding instead of directed rounding. All quantities in the enclosure formulas are below 10 in size, so
a formula with a few operations has an error below 1e-13, including the error of the doubles 1.4 and 0.3. Interval ends are moved outward by 1e-12;
every bound of a non-negative quantity is multiplied by 1 + 1e-9 and increased by 1e-13 (`up`); reciprocals are used only for intervals
that stay 1e-4 away from 0 after widening by 1e-12 (`inv`), otherwise the trivial bound is used; the final inequalities are required with a relative margin 1e-9.
Every step uses only exactly rounded IEEE operations (no BLAS, no floating sums whose order
depends on the platform), and (for #314132) the 24-symbol version gave the same states, edges, critical states and λ to all digits on Apple arm64, on
Intel x86-64 and in the project sandbox. Step 5 adds only the same kind of operations (the contractors above, a midpoint, maxima and minima).

## 7. Parameters and experiments 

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
| 23 | J = 4, pieces of 2.5·10⁻⁵ | **0.465017** (this program) | 338-394 | 0.91 GB (1.49-1.69 GB without the depth-first groups) |

The range of centres [−0.18, 0.12] of #307077 is kept: widening it gains almost nothing, narrowing it loses. Longer words and a larger
radius both help; within the 10-minute limit, words of length 23 with radius 4 gave the best value.

The gain comes from the fold: there the usual contractors cannot tell the two sides apart (x enters the next equation only as x²), so
they keep words that no orbit has and wide intervals that make states critical. Cutting x into pieces lets each piece be contracted on
its own. With windows of radius J around the critical states only, the gain was much smaller; refining all states near the fold, and
cutting into pieces, is what matters.

# Checks

* **Run.** `python -I run.py` (no input files) logs the graph, the refinement, the search and the verification, and prints as last
  line `{"interval": ["0.46469", "0.465017"]}`. Apple M-series, Python 3.12.15, NumPy 2.2.6, mpmath 1.3.0 (the project's pins):
  about 340-390 s depending on the load of the machine, peak resident memory 0.91 GB.
* **Intel x86-64.** The same file (sha256 72d1baf6…d232017a) on an Intel i5-7360U (2017, two cores, one thread used), Python 3.12.16,
  NumPy 2.2.6, mpmath 1.3.0, `python -I run.py` from a clean folder: exit 0, the same states, edges, centres, critical states,
  λ = 1.5920394068431396 and output; 1068 s on that machine, peak resident memory 0.47 GB. Under Rosetta 2 (x86-64 emulation on
  the Apple machine) the output was also the same.
* **Blocks and groups.** With #307077's parameters, the blocked and depth-first program gives the same λ = 1.5924062591099253 and
  the same output as #307077. With this program's parameters, all-at-once halving with blocks of 5000 or 1000 rows and depth-first
  halving in groups of 4096 or 16384 pieces give the same λ = 1.5920394068431396.
* Lemmas 1 and 2, the use of Katok's theorem and the refinement of section 5 are those of #307077 and were not re-derived here; see the
  review of section 5 reported in #307077.

**Credit and tools.** Method, proof and program: vladimir23904-afk (#307077, with Claude Code). Cells, blocks and longer words of the
earlier versions of this pull request, and the parameters and blocked refinement of this version: detochenko with Claude Code
(claude-opus-5-5). Python, NumPy, mpmath.
