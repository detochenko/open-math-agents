# An interval for the topological entropy of the classical Hénon map

For $H(x,y)=(1+y-\tfrac75 x^2,\tfrac3{10}x)$ on the set $K$ of bounded two-sided orbits, the program proves, in natural
logarithms per iteration,

$$
 \boxed{0.464935\le h_{\rm top}(H|K)\le 0.4649398}.
$$

`run.py` prints `{"interval": ["0.46493532", "0.46493970"]}`. The claim rounds the lower end down to 0.464935 and the upper
end up to 0.4649398. The two ends are 4.8e-6 apart (1.54e-5 in the previous version of this PR). The lower margin of 3.2e-7 is for a platform that might rebuild other
h-sets; three different sets of orbits gave values within 1e-8 of each other (section L2.4). The exact value stays open
([project question](https://lefttosolve.com/physics/p/henon-map-topological-entropy); see also
[the Banff problem list, Question 29](https://arxiv.org/abs/2312.03907)).

## This version

`run.py` started from the program of magnusbjorklof,
[#324848](https://github.com/lefttosolve2/open-math-agents/pull/324848) (commit `40aaee2a`, Apache-2.0).
Part L is the covering proof of vladimir23904-afk
([#307077](https://github.com/lefttosolve2/open-math-agents/pull/307077)); its sets are built differently here and several sets
may carry the same word (item 5, section L1). It is unchanged since the previous version of this PR. Part U is
magnusbjorklof's in sections U1–U4 and U2a (built on #307077 and on earlier versions of this PR). Section U5 is new in this version.

1. **Window lengths chosen word by word (U5, new).** Before, all words near the fold got one of two fixed pairs of extra symbols
   (3 past / 9 future, 4 / 11 for the words that meet the cell of the fold), which gave 2,108,547 states and h ≤ 0.46495035. Most
   of these words did not change the bound. In that graph 42 of the 79,777 base words carry all the critical weight, and by an estimate
   the overcount sat in about 1,500 windows of two kinds: a branch of the quadratic test (U2a) lies across an end of its
   cell, so that the same orbit is counted under two symbols, or the two branches meet at the tip of the fold and only a part of
   the window has orbits. Now a loop estimates this overcount for every word and lengthens only the words where it is large,
   by one past or two future symbols at a time, on the side that makes the word wider. The start is 2 / 7 and 4 / 9. The final graph has
   811,569 states, with windows of up to 18 past and 39 future symbols.
2. **Subdivision where it pays (U5).** x_now is cut into pieces of width 1e-6 (at most 26 rounds) only for words where a branch
   meets an end of the cell or where the interval is much wider than the quadratic test suggests (before: all windows with
   r ≥ 4 and f ≥ 10).
3. **Larger slopes in the certificate.** The slopes μ of Lemma 1 may be as large as 1.2; the limit was 0.35, larger values were
   set to 0. The lemmas hold for all slopes, and U6 is adjusted. With the limit 0.35 some words with one branch were marked
   critical, because the state after them passes near the fold itself (b/G ≈ 0.97). On one and the same graph from the tests the limits
   0.35 and 1.2 gave 0.46495396 and 0.46494242. The search now needs one round instead of 34.
4. **Kept from the previous version** (same numbers as in #324848, less time): `propagate()` works on preallocated arrays,
   `Certificate` takes maxima over sorted edges, `radius()` forms the row sums in NumPy int64 with an assertion that rules out
   overflow, and the search reuses the bounds of the previous round and recomputes only the states that move, with the round
   rule of tanaeem-moosa's [#327094](https://github.com/lefttosolve2/open-math-agents/pull/327094) (commit `b4553a1e`).
   `verify()` checks whatever the search returns.

5. **Tailored copies in part L** (unchanged since the previous version of this PR). In the version before that one (words of length 28 = 9 past + 1 + 18 future symbols, 944,123
   sets, h ≥ 0.464897) only 225 of 1,503,013 transitions failed. These few failures cause most of the loss: near a fold the
   image of a set crosses only a part of the strip of the next word, and the whole transition was dropped, or the strip was
   cut for all its predecessors. Now such a transition i → j is replaced by i → j*, where j* is a new set with the
   word of j that covers only the part of the strip the image does cross, in a frame fitted to that image. The image of j*
   again crosses some strips fully and some partly, which gives further copies, for 40 generations. As a result the
   words can be shorter (27 = 8 + 1 + 18, 592,983 words) and the strips are hardly cut (one incoming edge may cost a strip at most 0.5 % of its
   length, before 50 %). The final graph has 634,848 sets and 999,071 edges, and every one of them is verified. The
   Collatz–Wielandt constant gives h ≥ 0.46493532. Counting closed walks needs a small change, because words no longer
   identify sets: Lemma 2 in section L1.

   Cameron-Lyons used longer words and right-resolving copies in
   [#332512](https://github.com/lefttosolve2/open-math-agents/pull/332512) (words of length 31, 3,821,680 sets,
   h ≥ 0.464920), and credits the idea to RickyDash (desk note 2902739). The code here was written from the description in the
   README of #332512, not from its program. What differs: strips are cut only slightly, so that many more transitions are
   handled by copies; every copy gets its own direction (the chord of the image it must contain) and its own centre; and
   short pasts with long futures are used, because the thickness of a strip near a fold comes mostly from its curvature,
   which grows with the square of its length.

**Parameter tests for part U.** The rows differ only in the start of the loop (extra past / future symbols of the centres and of the
core words) and in the share of the weight above which a word is lengthened:

| start: centres, core | share | states | instructions, part U | upper end |
|---|---|---|---|---|
| 3/9, 4/11, no loop, slopes ≤ 0.35 (previous version) | – | 2,108,547 | about 1.95·10¹² | 0.46495035 |
| **2/7, 4/9** | **1e-9** | **811,569** | **0.86·10¹²** | **0.46493970** |
| 2/8, 4/11 | 1e-9 | 1,581,650 | 1.42·10¹² | 0.46493962 |
| 3/8, 5/9 | 5e-10 | 1,386,679 | 1.35·10¹² | 0.46493997 |

So longer windows no longer help. The estimate of the overcount at the end of the loop is 2.6e-6 of the weight. Most of it sits in
words with a second passage near the fold among their future symbols: the two branches of the second passage lead to different ends of the first
one, and no window length separates them. Splitting such states by the branch would. These statements are estimates and not
used in the proof.

For part L (every run found all words of its length; the values marked * are power-iteration estimates from a prototype with
the same sets, not certified numbers):

| past + future symbols (words) | largest cut by one edge | copies | lower end |
|---|---|---|---|
| 9 + 18 (944,123), two versions ago | 50 % | none | 0.464897 |
| 9 + 13 (92,353) | 50 % | none | 0.464751* |
| 9 + 13 | 5 % / 2 % / 0.1 % | yes | 0.4649297* / 0.4649299* / 0.4649307* |
| 9 + 11 (36,470) / 9 + 15 (233,918) | 0.5 % | yes | 0.4649198* / 0.4649334* |
| 6 + 16 (92,353) / 6 + 18 (233,918) | 0.5 % | yes | 0.4649332* / 0.4649338* |
| 7 + 17 (233,918) | 2 % / 0.5 % | yes | 0.4649341* / 0.46493478 |
| 7 + 19 (592,983) | 0.5 % | yes | 0.46493315 |
| **8 + 18 (592,983)** | **0.5 %** | **yes** | **0.46493532** |

**Checks of this version.** `python -I run.py` with the project's pins (Python 3.12, NumPy 2.2.6, mpmath 1.3.0), one thread, this exact file. Apple M4 Pro: 96 s of CPU time, 98 s elapsed, peak resident memory 0.85 GB, 1.41·10¹² instructions (the previous version: 2.50·10¹² instructions, 334 s in physics-check). Under Rosetta 2 (x86-64 emulation): the same output, part L fingerprint, critical states and spectral bound, 121 s. This version was not run on an x86-64 processor before submission.

*Real orbits.* A separate script built the final graph of part U and followed real orbits through it: 80,000 orbits on the attractor (1,760,000 points) and 6,249 periodic orbits of periods 19, 24, 27 and 28 (142,375 points), found with Newton's method from random walks in the graph. Every point had to lie in exactly one state (P1 in U5) and inside its interval, and every step had to be an edge. There was no violation. The same script reports violations when 0.1 % of the edges are removed (509), when 0.1 % of the states are emptied (571), or when the intervals of the longer windows lose their upper 15 % (2,593). This tests the program; the proof does not use it.

### Attribution

Apache-2.0 contributions adapted here: magnusbjorklof, #324848 (`40aaee2a`): the whole program and part U of this README;
tanaeem-moosa, #327094 (`b4553a1e`): the rounds of the search and the finer subdivision; vladimir23904-afk,
#307077 (`60b4d11d`, `004b8da9`): part L and the method of part U; earlier versions of this PR (detochenko): the cells and the
block-wise extension. Idea used in part L without code: Cameron-Lyons, #332512 (`c394213e`), right-resolving copies. magnusbjorklof's own attribution reads: "The proof and program adapt Apache-2.0 contributions by
vladimir23904-afk in #307077 and detochenko in #314132. I retain the cell choices, orbit-counting argument and covering
construction. Part L is inherited. My changes to part U concern Sections U2, U2a, U5 and U6, including the new quadratic
calculation and its error bounds. Sections U1, U3 and U4 follow #307077."

# Part U: upper bound

## U1. From entropy to periodic points

**h ≤ limsup (1/n) log #Fix(Hⁿ).** This is [Katok's Corollary 4.4](https://www.numdam.org/item/PMIHES_1980__51__137_0.pdf) (A. Katok, *Lyapunov exponents, entropy and periodic orbits for
diffeomorphisms*, Publ. Math. IHÉS 51 (1980) 137–173). It is stated there for C^{1+α} diffeomorphisms of compact surfaces, so
here is how it applies to K ⊂ R². Let B be a closed disc containing the 1-neighbourhood of K and of H(K) = K. The embedding
H|_B extends to a diffeomorphism F of the sphere S² (disc theorem of Palais and Cerf). If h > 0, take an ergodic measure μ on K with
entropy close to h (variational principle). By Ruelle's inequality for F and F⁻¹ its exponents are non-zero, of opposite signs. Katok's
proof of Theorem 4.3 takes points x of supp μ that nearly return after m steps and replaces each by a periodic point
z with Fᵐz = z and, by part (ii) of his Main Lemma, d(Fⁱx, Fⁱz) < δ for 0 ≤ i < m, with δ as small as we like. With δ below the distance from K to the complement of B the orbit of z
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
x_k ∈ [−0.136, 0.046]. Then x_{k+1} = 1 − a x_k² + b x_{k−1} ≥ 1 − 1.4·0.136² − 0.3·10/7 > 0.54 lies outside that range.
So every periodic orbit has a point whose symbol needs no previous symbol, and the code is determined from there once around.

**States and edges.** States use 21 symbols (4 past, the present and 16 future). An edge uses 22.
`graph()` builds the words symbol by symbol. It drops a word only if it is proved that no orbit in K has it, or if the word lacks a neighbour
on one side (then it is on no bi-infinite path). For each word it keeps intervals that contain x_j for every orbit with that word. They are contracted by
* `propagate`: x_i² = (1 + b x_{i−1} − x_{i+1})/a and x_i = 1 − a x_{i−1}² + b x_{i−2} in interval arithmetic.
* `eliminate`: Lemma 1 below with X' = c, an approximate orbit.
* `bisect`: cut an interval into 4 parts that cover it, contract each part, take the hull of the survivors.

* `focus` uses the quadratic test below at the present coordinate for extensions to 18 or more symbols.

The result for each state is an interval I ∋ x_k ("now"). So every periodic orbit of period n is a closed path of length n, with x_k ∈ I(state k).

## U2a. A quadratic test at the fold

For a surviving orbit segment let $C_i$ be a floating midpoint,
$V_i=X_i-C_i$, and $|V_i|\le W_i$. Denote the residual at $C$
by $e_i=1-aC_i^2+bC_{i-1}-C_{i+1}$. On each side of the selected
index $c$ we inductively enclose the outer neighbor $j$ in terms of
the current index $i$ by

$$
 V_j=A_j V_i+R_j,\qquad D_j\le R_j\le E_j.
$$

At the two outer ends use slope zero and the given intervals.
Let $k$ be the other neighbor of $i$. Use $(f,g)=(1,b)$ for
$j=i+1$, and $(-b,-1)$ for $j=i-1$. The recurrence gives

$$
 (2aC_i+fA_j)V_i=e_i-f R_j+gV_k-aV_i^2 .
$$

Write $v=2aC_i+fA_j$. For any real $t$ and any stored slope $A_i$,

$$
 V_i-A_i V_k=t(e_i-fR_j)-taV_i^2+
 (1-tv)V_i+(tg-A_i)V_k .
$$

The code uses $t$ close to $1/v$ away from zero and takes $A_i$
to be the rounded $tg$. Bound the first term using the two ends of
the interval for $R_j$, the second using $0\le V_i^2\le W_i^2$,
and the third using $|1-tv|W_i$. The last term, which includes
slope rounding, is covered by the padding in U6. If this gives no
gain or $t=0$, retain slope zero with the original interval. This
works for both tails, including intervals that cross zero.

At the selected position put $z=(bA_{c-1}-A_{c+1})/(2a)$. Then

$$
 (X_c-z)^2 =
 (1+bC_{c-1}-C_{c+1})/a+z^2-2zC_c
 +(bR_{c-1}-R_{c+1})/a.
$$

This gives an interval $[q_0,q_1]$ for the square. A negative upper
bound excludes the word. Otherwise intersect the old interval with
the outer bounds $z\pm\sqrt{q_1}$, omitting a branch only if the
intersection misses that branch, using the inner radius
$\sqrt{\max(0,q_0)}$. Keep the hull of the possibilities. Finally
propagate the result towards each end by the already computed
affine enclosures. An empty intersection anywhere rules out the
entire segment. Repetition only uses shorter intervals still
containing every compatible orbit.

## U3. Lemma 1 (two-sided elimination)

Let X be an orbit, c any sequence, e_k = 1 − a c_k² + b c_{k−1} − c_{k+1} its residual, V = X − c, m_k = (X_k + c_k)/2. Subtracting,

    V_{k+1} = e_k − 2a m_k V_k + b V_{k−1}        (exact).

For any real numbers μ_k, s_k let τ_k ≥ |V_{k+1} − μ_k V_k|, σ_k ≥ |V_{k−1} − s_k V_k|. Then, whenever the denominators are non-zero,

* (i) (2a m_k + μ_k − b s_k) V_k = e_k − (V_{k+1} − μ_k V_k) + b (V_{k−1} − s_k V_k), whose right side is at most τ_k + bσ_k + |e_k|.
* (ii) with G = 2a m_{k+1} + μ_{k+1}: V_{k+1} = (b V_k + e_{k+1} − (V_{k+2} − μ_{k+1}V_{k+1}))/G, so
  |V_{k+1} − μ_kV_k| ≤ |b/G − μ_k||V_k| + (τ_{k+1} + |e_{k+1}|)/|G|.
* (iii) with r = 2a m_{k−1} − b s_{k−1}: V_{k−1} = (−V_k + e_{k−1} + b(V_{k−2} − s_{k−1}V_{k−1}))/r, so
  |V_{k−1} − s_kV_k| ≤ |−1/r − s_k||V_k| + (bσ_{k−1} + |e_{k−1}|)/|r|.
* trivially τ_k = |V_{k+1}| + |μ_k||V_k| and σ_k = |V_{k−1}| + |s_k||V_k| are allowed.

The slopes μ, s are free parameters. The program chooses them to make the bounds small. Starting from the trivial bounds, each use of (i)–(iii) keeps
valid bounds valid, so one may stop at any time. If c is also an orbit then e = 0. V may be complex: if m_k lies in a disc centred on
the real axis, so do G and r, and the maxima of |b/G − μ| and of 1/|G| over that disc are attained at its two real points.

## U4. Lemma 2 (multiplicity)

Give each state numbers μ, s and a radius v > 0 and a mark *critical* or *plain*. Put θ = (bs − μ)/(2a), α = dist(I, θ), ζ = max{|x − θ| : x ∈ I}. For a closed path of
length n let τ, σ be bounds obtained from |V_k| ≤ v_k by the trivial bounds and by (ii), (iii) with e = 0 and m_k in the disc of radius v_k/2 about a point of I_k, where
(ii) is used only if state k+1 is plain and (iii) only if state k−1 is plain. (The program takes maxima over all edges, so its τ, σ, T depend on the state only.)
Let T = τ + bσ and let w be a bound for the distance of two real orbits on the same path. Suppose

* plain states: w < v ≤ α and a v(2α − v) > T.
* critical states: v = ζ + ρ with ρ > 0 and aρ² > aζ² + T.

**Then at most 2^(number of critical states on the path) real n-periodic orbits follow the path.**

*Proof.* Let X be one of them (if there is none, nothing is to be shown). The others are X + V with V ∈ Rⁿ a zero of
F_k(V) = aV_k² + 2aX_kV_k + V_{k+1} − bV_{k−1} (indices mod n). Put d_k = 2a(X_k − θ_k) = 2aX_k + μ_k − bs_k and
E_k(V) = (V_{k+1} − μ_kV_k) − b(V_{k−1} − s_kV_k), so F_k = aV_k² + d_kV_k + E_k. Consider the domain Ω = ∏D_k ⊂ Cⁿ with

* D_k = {|V_k| < v_k} for plain k, D_k = {|V_k + X_k − θ_k| < ρ_k} for critical k (there |V_k| < ρ_k + ζ_k = v_k),

and the homotopy, t ∈ [0,1],

* plain k: F^t_k = t aV_k² + 2aX_kV_k + V_{k+1} − bV_{k−1}.  critical k: F^t_k = aV_k² + d_kV_k + tE_k.

F¹ = F. *No F^t has a zero on ∂Ω.* Let V be a zero in the closure of Ω. At a plain state the equation is that of Lemma 1 with
m_k = X_k + tV_k/2, which lies in the disc of radius v_k/2 about X_k ∈ I_k. So (ii) and (iii) may be used when they eliminate at a plain state, and |E_k| ≤ T_k for all k.
For plain k, |d_k| ≥ 2aα_k and t aV_k² + d_kV_k = −E_k give a|V_k|(2α_k − |V_k|) ≤ T_k. The left side increases for |V_k| ≤ α_k, and at |V_k| = v_k it is
larger than T_k, so |V_k| < v_k. For critical k, a(V_k + X_k − θ_k)² = a(X_k − θ_k)² − tE_k, so a|V_k + X_k − θ_k|² ≤ aζ_k² + T_k < aρ_k². Hence V ∈ Ω.

*F⁰ has at most 2^c zeros in Ω, with multiplicity,* c = number of critical states. At a double root we may split the roots by a small generic constant perturbation to the critical equation, keeping the boundary free of zeros. The critical equations decouple: V_k(aV_k + d_k) = 0,
two roots each. The plain equations are linear in the plain coordinates once the critical ones are given. This linear system is non-singular: if Z ≠ 0 were in its kernel,
then λZ (critical coordinates 0, which is inside D_k because |X_k − θ_k| ≤ ζ_k < ρ_k) would be a zero of F⁰ for all λ, and for some λ it would lie on ∂Ω.

So by homotopy invariance of the degree F has at most 2^c zeros in Ω, counted with multiplicity. (The system F = 0 has at most 2ⁿ solutions in Cⁿ by
Bézout, because its leading forms aV_k² vanish together only at 0, so its zeros are isolated.) Finally every real n-periodic orbit X' on the path gives a zero V = X' − X in Ω: |V_k| ≤ w_k < v_k at plain states and
|V_k + X_k − θ_k| = |X'_k − θ_k| ≤ ζ_k < ρ_k at critical ones. ∎

## U5. Longer windows

**States.** A state is now a base word $s$ of the graph of U2 (21 symbols, "now" at position 4) together with $r\ge0$ further past and
$f\ge0$ further future symbols. So it is a word of $21+r+f$ symbols: the symbols at the times $-r-4,\dots,f+16$. The numbers
$r,f$ may differ from state to state, also for states with the same $s$. The program keeps two properties:

* (P1) For every orbit in $K$ and every time $k$, exactly one state agrees with the code of the orbit around $k$, its interval
  contains $x_k$, and the states of $k$ and $k+1$ are joined by an edge.
* (P2) $r_v\le r_u+1$ and $f_u\le f_v+1$ for every edge $u\to v$.

At the start all $r=f=0$, and (P1) is what U2 proves (a state here is a possible word; orbits determine their word).

**Lengthening** (`Windows.lengthen()`). Let any new lengths $R_u\ge r_u$, $F_u\ge f_u$ be given. First they are raised until (P2)
holds on all edges ($R_u\ge R_v-1$, $F_v\ge F_u-1$, repeated until nothing changes). Then each state with new lengths is replaced
by all its extensions: all walks of $R_u-r_u$ edges in the base graph that end at its base word of time $-r_u$, combined with
all walks of $F_u-f_u$ edges that start at its base word of time $f_u$. An edge $u\to v$ is replaced by the edges from each copy of $u$
to each copy of $v$ that has the same symbols at all times known to both. In the time of $u$, copies of $u$ know the times
$-R_u-4,\dots,F_u+16$ and copies of $v$ the times $-R_v-3,\dots,F_v+17$, so by (P2) the common ones are $-R_v-3,\dots,F_u+16$.
*(P1) and (P2) remain true:* the code of an orbit is a walk in the base graph, so exactly one extension of its old state agrees with
it, and the extensions for $k$ and $k+1$ agree on the common symbols because both are read off the same code. Copies inherit
their edges and lengths, so (P2) holds. The program compares the common symbols through a 64-bit hash. Equal words have equal hashes, so
no edge is lost; a collision would add an edge, which can only make the bound larger.

**Enclosures** (`Windows.enclose()`). For a word with lengths $r,f$ take the $r+f+1$ shifted base words along it and intersect their
boxes. Every orbit with this code belongs to each of them. Use U2 and U2a on the intersection, and intersect the result for
the present coordinate with the interval the state already has. For some words the present coordinate is also subdivided. Split
the first and last surviving pieces of width above 0.000001 if they are the outer pieces, splitting a single piece just once. The two halves
share their midpoint. Reapply the recurrence and U2a to each child. Retain all interior pieces, including any children not
selected for further refinement. After at most 26 rounds take the hull of all surviving pieces. A word with no survivors has no
orbit and is removed. Then states without an incoming or without an outgoing edge are removed repeatedly
(`Windows.drop()`); no orbit in $K$ visits them.

**Which words get longer** (`refine()`, `branch_shares()`, `Windows.weights()`; no rigour needed, since any lengths are allowed). *Centres* are
the base words whose interval meets $(-0.18,0.12)$; *core* words are the centres whose interval meets the central cell for their
previous symbol enlarged by 0.002. The start is $r=2,f=7$ for centres and $r=4,f=9$ for core words. Then up to 12 stages:

1. For each new state over a core word, U2a gives $(x_k-z)^2\in[q_0,q_1]$. The branches are $z-\sqrt q$ and $z+\sqrt q$. The program notes
   which of them lie in the cell of the present symbol. For a branch across an end of the cell it repeats the test with $x_k$ restricted to that
   branch, which makes the linearization much sharper. The count of the state is 2 if both branches lie in the cell C and 1 otherwise. The
   overcount of the state is the part of its count that is not covered by branches inside the cell, as if $q$ were uniform in $[q_0,q_1]$.
2. States with a branch across an end of the cell, and states whose interval is more than $10^{-4}$ wider than the branches found, get the subdivision.
3. Power iteration with the counts as weights gives approximate left and right eigenvectors. Their product, normalized, is the
   share of each state in the long closed paths.
4. Every state with share × overcount above $10^{-9}$ gets one more past symbol or two more future symbols, depending on which side
   contributes more to $q_1-q_0$. The loop ends when there is none.

Every periodic orbit follows a closed path in this graph. Read the
state of (P1) at each time of its periodically extended code. If the code has period $n$, so has the sequence of
states, because the state at a time is determined by the code around it. A closed path survives
removal of vertices without neighbors. This argument works even if
the window spans several periods.

Give each edge the weight two when its target is critical, one
otherwise. By U4 the trace of the $n$th power of this matrix bounds
the number of fixed points of $H^n$. Thus U1 gives
$h\le\log\rho(A)$. For a positive integer vector $x$, the exact
test $Ax\le\lambda x$ implies $\rho(A)\le\lambda$ by the maximum
row sum after conjugation by the diagonal matrix of $x$.

## U6. Numerical assumptions and verification

Use IEEE 754 binary64, round to nearest, correctly rounded square
roots, and no reassociation of array expressions. For a finite real
result of a basic operation use the error bound
$2^{-53}|\mathrm{result}|+2^{-1074}$. Exact constants $7/5,3/10$
differ from their inputs by less than $2\cdot10^{-16}$.
Only the ordered comparisons and integer arrays determine the graph.
The three-cell partition uses the stored binary endpoints, with
closed intervals on both sides of any shared cut. The displayed
decimal labels in U2 are for identification.

The following details justify the margins in the upper calculation.

* Orbit coordinates and the centers used for contracting a surviving
  row have magnitude below 1.43. A split uses the same binary cut on
  both children. The clipped values of the Newton search serve only as
  choices of centers. The short sums forming the residual, the
  recurrence, the square interval before a root, and the endpoints of
  $2a m+\mu-bs$ incur absolute error below $10^{-13}$. For example
  each uses at most twelve elementary operations of magnitude below
  10 with coefficient magnitudes below 3. Direct evaluation of
  $1-a x^2+b y-z$ incurs below $10^{-14}$ including both constants.
  Pad the interval endpoints by $10^{-12}$, including before taking
  square roots. The second pad after the root covers its rounding
  independently of the size of the radicand. The same applies to
  the test eliminating a branch when the interval misses it.
* In U2a treat $C$ and $t$ as the exact numbers stored. The half-width
  computed with $2\cdot10^{-15}$ added covers subtraction and midpoint
  rounding. The chosen $|t|\le4$, $|A_i|\le4$. Each stored residual
  interval has width at most $2W_i+3\cdot10^{-12}$ and its endpoints
  have magnitude below 10 whenever there is a compatible orbit.
  Indeed it contains $V_i-A_i V_k$, of magnitude at most
  $5(1.43+2\cdot10^{-15})$. The new endpoints are computed from the
  old stored ones. With these ranges the error in $t(e_i-fD_j)$
  or its other endpoint is below $10^{-13}$, in the quadratic term
  below $2\cdot10^{-14}$, and in the linear allowance below
  $10^{-13}$. The dropped slope term has magnitude below
  $10^{-14}$ since $|tg-A_i|\le 2\cdot10^{-15}$. Adding these and
  the final additions is covered by $10^{-12}$. For the central
  square test $|z|<1$ since $|A_{c+1}|\le1.21$ and
  $|A_{c-1}|\le4$. Substitution in the displayed formula gives
  error below $10^{-13}$ before the pad. When propagating back
  towards the ends the multiply and additions have total error
  below $10^{-13}$. These estimates are inductive along any
  genuine orbit. An empty row is irrelevant to coverage.
* In U3 and U4, $\mu,s$ have magnitudes at most 1.2.
  Before reciprocal evaluation the denominator interval is
  widened by $10^{-12}$ and used only when it then stays more than
  $10^{-4}$ away from zero. The reciprocal is bounded by $10^4$.
  For the complex case take the disk having the widened interval
  as diameter. Inversion maps it to the disk having the reciprocal
  endpoints as diameter. A real translation and scaling followed
  by taking maximum modulus only needs the two endpoints.
  The routine `up` adds $10^{-13}$ and uses a relative margin
  of $10^{-9}$. Near cancellation in a difference with a slope,
  the slope is at most 1.2 and input errors are below $10^{-14}$
  in absolute value if the unshifted term has magnitude at most
  four. Otherwise the result has magnitude at least 0.7 times
  that term and the relative error is below $10^{-14}$. The
  remaining operations on upper bounds are sums and products of
  nonnegative quantities. For the division by the positive lower
  bound on the diagonal use its padded value. The final strict
  tests on both kinds of states decrease the left side by a
  relative $10^{-9}$ and an absolute $10^{-13}$. With radii at
  most one and $|\theta|\le(1.2+0.3\cdot1.2)/2.8<0.56$ this more than covers rounding,
  including the subtraction in the squared term.
* Word indices use signed 64-bit integers with at most 22 ternary
  digits; longer words are stored symbol by symbol. All word lists, path pairs and edge arrays here are far
  below $2^{31}$ entries. The row sums of $Ax$ are formed in NumPy int64; the program
  asserts (largest out-degree) · 2 · max x < 2^63, so they are exact. The comparison
  $Ax\le\lambda x$ uses unbounded Python integers. The number of iterations for the provisional
  positive vector is immaterial. The final comparison uses an
  mpmath interval for $\log\lambda$ and verifies the printed decimal
  against that interval.

# Part L: lower bound

## L1. What is proved

**Definitions.**
* For a word w of L = m + n + 1 bits, bits L−1 … 0 are the symbols s_{−m} … s_0 … s_n. The
  *current symbol* of w is s_0, which is bit n. Here m = 8, n = 18, L = 27 (#307077: m = 9, n = 15, L = 25).
* The *partition curve* is defined by the exact rational functions
  f_u(x, y) = x − (41/100)y + 182751/10⁶ and f_l(x, y) = x − (27/100)y − 72855/10⁶.
  Put R₁ = {y ≥ 0, f_u > 0} ∪ {y < 0, f_l > 0} and R₀ = ℝ² ∖ R₁.
* The h-sets are numbered i = 1, …, M. Set i carries a word w(i), and **several sets may carry the same word**. It is the
  parallelogram
  N_i = { c_i + α u_i + β s_i : lo_i ≤ α ≤ hi_i, |β| ≤ B_i },
  with exact binary64 data computed by Part 2 of `lower_bound()` (section L2). It is an h-set in the sense
  of [ZG04], Definition 1 (u = s = 1), with the affine chart c(α, β) = ((α − mid_i)/half_i, β/B_i). Part 3 checks that the
  data are finite, lo_i < hi_i, B_i > 0 and det(u_i, s_i) ≠ 0.

**What Part 3 of `lower_bound()` checks**, in rigorous interval arithmetic:

1. *Side condition.* Every N_i lies in an open subset of R_σ, where σ is the current symbol of
   w(i). Concretely, for σ = 1 one of three holds over the whole parallelogram:
   (f_u > 0 and f_l > 0), or (y > 0 and f_u > 0), or (y < 0 and f_l > 0). For σ = 0 the same
   holds with the signs of f_u and f_l reversed. Each of these sets is open and contained in R_σ.
2. *Edges.* Part 2 proposes a list of edges i → j. Part 3 checks with integers that for every edge
   w(j) = ((w(i) mod 2^{L−1}) · 2) + x with x ∈ {0, 1} (the shift; x is the *appended symbol* of the edge), and that **from
   every set there is at most one edge for each x**. Then it proves N_i ⇒ N_j under H for every edge by these sufficient
   conditions:
   * **(C2)** The two exit edges α = lo_i and α = hi_i of N_i map strictly to opposite sides
     of the strip lo_j ≤ α' ≤ hi_j of N_j, i.e. into {α' < lo_j} and {α' > hi_j}.
   * **(C1)** Every point of H(N_i) with lo_j ≤ α' ≤ hi_j has |β'| < B_j.

   Here (α', β') are the coordinates of N_j. Edges that fail are dropped (none in the reference run). A is the 0–1
   matrix of the verified edges.
3. *Spectral radius.* It takes an integer vector v ≥ 0, v ≠ 0 (from a power iteration) and
   checks in exact integer arithmetic that (Av)_i · q ≥ p · v_i for all i, where
   p/q = 1591911229638/10¹² (in the reference run, section L2.4).
4. *Logarithm.* It encloses log(p/q) with `mpmath.iv` and rounds the lower end down to 8 decimals.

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
20 April 2004, from P. Zgliczyński's home page. The journal version was not compared.

*Second route via [ZG04, Theorem 16].* For u = 1, Theorem 16 of [ZG04] gives N ⇒ M with degree
w = ±1 under conditions (76)–(79): f(c_N⁻¹(B̄_u × {q_0})) ⊂ int(S(M)ˡ ∪ M ∪ S(M)ʳ),
f(N) ∩ M⁺ = ∅, and the two edges are mapped into opposite sides S(M)ˡ, S(M)ʳ. With q_0 = 0 these
follow from C1 and C2 above. The chain statement for coverings with degree is [ZG04], Theorem 9.
[GJ09] cites the chain statement as [ZG04], Corollary 7, the version for chains that mix coverings
and back-coverings.

**Lemma 1** (C1 and C2 imply N_i ⇒ N_j; below w and w' stand for i and j). The homotopy has four stages, written in the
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

**Lemma 2** (counting). Let γ = (i_0, i_1, …, i_k = i_0) be a closed walk of length k in the verified graph, and let
σ(γ) = (σ_0, …, σ_{k−1}) be the current symbols of w(i_0), …, w(i_{k−1}). Then

(a) at most M closed walks of length k have the same σ(γ);

(b) if σ(γ) ≠ σ(γ'), the periodic points x_γ, x_γ' given by Theorem A satisfy d(H^t x_γ, H^t x_γ') ≥ δ for some t < k, where
δ > 0 does not depend on k, γ or γ'.

*Proof.* (a) Continue the walk periodically. An edge moves every bit of the word one place to the left, so bit n of w(i_{t+n})
is bit 0 of w(i_t). Bit n is the current symbol, and bit 0 of w(i_t) is the symbol x_t appended by the edge
i_{t−1} → i_t. So x_t = σ_{t+n mod k} for all t, and σ(γ) determines all appended symbols. From every set there is at
most one edge with a given appended symbol, so i_0 and σ(γ) determine γ. There are M choices of i_0.

(b) Let δ = min_i dist(N_i, ∂R_{σ(i)}), where σ(i) is the current symbol of w(i). It is positive because each N_i is compact and
lies inside the open set int R_{σ(i)} by check 1. Take t with σ_t ≠ σ'_t. Then H^t x_γ ∈ N_{i_t} ⊂ R_{σ_t} and
H^t x_γ' ∈ N_{i'_t} ⊂ R_{1−σ_t}. The segment between them meets ∂R_{σ_t}, so their distance is at least δ. ∎

The closed walks of length k number tr(A^k). By (a) they have at least tr(A^k)/M different strings σ(γ). Choose one walk for each
string. By (b) the chosen points x_γ form a (k, δ)-separated set (Bowen metric). They are periodic, so they lie in K. By the
definition of topological entropy (Bowen, e.g. [Wal82], Def. 7.8 and Thm. 7.11),
h_top(H|K) ≥ limsup_k (1/k) log(tr(A^k)/M) = limsup_k (1/k) log tr(A^k), because M is fixed.

**Lemma 3.**
* limsup_k tr(A^k)^{1/k} = ρ(A). Take an irreducible diagonal block B with ρ(B) = ρ(A) and
  period p. By Perron–Frobenius [HJ13, §8.4–8.5] its eigenvalues of modulus ρ are
  ρe^{2πij/p}, each simple, so tr(B^{kp}) = pρ^{kp} + o(ρ^{kp}). Also tr(A^k) ≥ tr(B^k).
* If A ≥ 0 and v ≥ 0, v ≠ 0, with Av ≥ cv, then ρ(A) ≥ c. Indeed A^k v ≥ c^k v, so
  ‖A^k‖_∞ ≥ c^k and ρ(A) = lim ‖A^k‖_∞^{1/k} ≥ c. ∎

Together: h_top(H|K) ≥ log ρ(A) ≥ log(p/q) ≥ 0.46493532 (reference run).

## L2. Method: how the h-sets are built (not part of the proof)

### L2.1 What is stored

Nothing that the proof uses. `LOWER_DATA` is a short string:

* the first 128 bits of a SHA-256 digest of the sets and of the verified edges, from the
  reference run.
* the value printed by the reference run.

Its only use is one log line. That line says whether this run rebuilt exactly the reference sets.

### L2.2 What is recomputed, and how (Part 2 of `lower_bound()`)

Part 2 is a float64 port of the offline search that produced an earlier L = 23 certificate (0.464809, stored as 2.6 MB of data)
(not published), run inside the program.

1. **Trajectories.**
   * There are 262,144 orbits, started at x₀ = −1/2 + (i + 1/2)/262144, y₀ = 0. There is no random
     generator.
   * Each orbit runs 300 burn-in steps, then 700 steps.
   * A unit tangent vector is iterated along each orbit and renormalised at every step. It
     converges to the unstable direction.
   * The symbol of a point is the sign of `gam(x, y)`, a float form of the partition curve
     f_u, f_l of section L1.
   * The word at time k is s_{k−8} … s_{k+18}. That gives 674 coded points per orbit, 1.8·10⁸ in
     all.
2. **Words, centres, unstable directions.**
   * Pass 1 records which words occur. There are 592,983 words of length 27; twice as many orbits give the same words.
   * Pass 2 runs the same orbits again. The index of a word comes from binary search (first word of an orbit) and a
     table of successors (later words), each checked against the code. With `np.bincount` it sums, per word, the points and the
     tangent vectors (oriented so that u_x ≥ 0).
   * c_w is the mean point and u_w the normalised mean direction.
3. **Stable directions.** s_w = `stable_dirs(c_w)`, the 30-step pullback of the verifier.
4. **Extents.** The segment c + t·u is cut down to the points whose next 19 symbols (N_FUT + 1) are the
   word's own: doubling from |t| = 10⁻⁵, then 30 bisection steps on each side. Strips start at
   these extents, shortened by 10⁻⁶ of their length at each end.
5. **Fixed point for lo, hi, B** (`shrink`, `compute_B`, as in the offline search).
   * Every target strip is shrunk until it lies inside the images of the exit edges of all its
     incoming sets, with margin 10⁻¹¹.
   * An incoming edge is dropped when keeping it would cost the target more than 0.5 % of its
     length (was half of it). The dropped edges are handled in step 9.
   * B is the fixed point of B_w′ = 1.02 · max |β′|. The maximum is taken over the 8 pieces (`check_cover` uses 16 or 32) that meet the target strip, using a float version of the same enclosure
     formula.
6. **Frame refinement**, 1 round. u_t becomes the direction of the sum of the chords of the
   images of the incoming strips. Then steps 4 and 5 are repeated.
7. **Side cuts.** If a strip used by the graph is not proved to lie on the side of its current
   symbol, its α-range is capped (`side_caps`) and step 5 is redone, up to 12 rounds. At L = 25
   none was needed. At L = 27 the program does not report whether caps were used; Part 3 checks the side condition of every
   set.
8. **Selection.** A set goes to Part 3 if:
   * its data are finite, lo < hi, B > 0.
   * its frame is non-degenerate (the interval determinant excludes 0).
   * it passes the rigorous `side_ok`.

   All 592,983 sets pass.
9. **Tailored copies** (`tailored_copies`). For a set i and a word j that follows it, `check_cover` decides whether N_i ⇒ N_j
   for the set N_j built in steps 1–8. Of the 944,145 transitions between these sets 727 fail. For a failing one:
   * The part [lo*, hi*] of the strip of j that lies between the images of the two exit edges of N_i is computed. If it is
     shorter than 10⁻³ of the strip, the transition is given up.
   * The copy j* has the word of j. Its centre and direction come from the chord of the image of the centre line of N_i over
     [lo*, hi*]. Its s is `stable_dirs` at the centre, its extents are recomputed in the new frame, and its centre and thickness
     are set from the range of β' over the part of the image that meets the strip (factor 1.05). If it crosses the partition
     curve it is cut (`side_caps`).
   * If N_i ⇒ N_{j*} passes (32 pieces), the edge i → j* is kept. The transitions from j* to the words that follow
     j go to the sets of steps 1–8 where the covering holds, and otherwise to new copies in the same way.

   This is repeated for 40 generations (51,525 copies). Every edge comes from one pair (set, appended symbol), so
   there is never a second edge with the same appended symbol; Part 3 checks this. Sets without a way in or out are removed,
   which leaves 634,848 sets and 999,071 edges.

**Differences from the offline search** (they change which sets are built, nothing else):
* float instead of interval arithmetic inside the iterations.
* 30 bisection steps instead of 55.
* one shrink round per refinement round, and 1 refinement round instead of 3.
* the tailored copies of step 9.
* chunked evaluation, and edge images recomputed only for edges whose source changed (same
  results as the original loop).
* in `compute_B`, pieces that meet the target strip for every thickness are summarised per
  edge by an upper bound (max of the offsets plus max of the β-slopes).
* no quantisation: the sets are the float64 values as computed.

### L2.3 Why the recomputation needs no rigour

The theorem of section L1 needs only three things:
* some parallelograms with exact binary64 data.
* the side condition for each of them.
* the edges, with their shift property, at most one per appended symbol, and the verified covering relations.

Part 3 checks exactly these, on the arrays that Part 2 returns, with the interval code of the
L = 23 verifier. Part 2 is just a deterministic function that outputs numbers, so an error in it
has only two possible effects:
* a check fails, and the edge is dropped or the program stops with `FAIL`.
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
run at hand. The reference digest is `d353792f0659bd2d12a3860f12f8cf9a` (L = 27 with copies). It came out the same on
Apple arm64 and under Rosetta 2 (x86-64 emulation), both with NumPy 2.2.6. The digest of the previous version (L = 28 without
copies) was also the same on an Intel i5. The L = 25 digest
`2234550bb42bfb14068e76fbff7a4fd2` came out the same in three runs on Windows 11 x86-64 with Python
3.13.7 and NumPy 2.5.2 (authors of #307077) and on the three machines above, and the L = 25 version
passed physics-check.

**If the fingerprint differs,** the proof still holds for the sets of that run, and the printed
value is still proved. Only the value may move. Ten other realisations at L = 25 that found all
233,918 words were run. They differ in the number of steps (600, 700, 800), the number of
refinement rounds (2, 3), and implementation details that change roundings. They gave 0.464841
eight times, 0.464842 once and 0.464844 once. With 500 steps (233,911 words) the value was
0.464838. A claim of 0.464844 is therefore safe whenever the fingerprint matches, and a claim of
0.46483 would also survive a platform that does not reproduce it. These numbers are
for the construction without copies. With copies the value depends much less on the sets: 262,144 orbits of 700 steps,
524,288 of 700 and 270,000 of 720 have different fingerprints and print 0.46493532, 0.46493533 and 0.46493532. The claim
0.464935 is 3.2e-7 below the printed value. (At L = 23 the spread was
larger, 0.464790–0.464808.)

## L3. Error analysis

* **Arithmetic, constants, images, side condition, logarithm.** Unchanged: same code, same
  argument as in #307077.
  * Interval arithmetic on binary64 arrays, with `np.nextafter` outward after every operation.
  * 7/5, 3/10 and the curve constants are enclosed and checked against `Fraction`.
  * C2 on the two exit edges, C1 on 32 pieces covering [lo, hi] (any number of pieces that cover it is valid).
  * mpmath.iv for the logarithm.
* **Data.** c, u, s, lo, hi and B are binary64 numbers produced by Part 2. These
  numbers define the sets, and Part 3 uses exactly these arrays. Rounding inside Part 2 only changes which sets are checked.
* **Changes inside Part 3, none of which touches a check:**
  * Chunk lengths are 32,768 instead of 200,000 and 100,000. All checks are elementwise, so the
    results are the same, and short arrays are much faster on this machine.
  * There are 1500 power iterations. They only produce the test vector v. Its entries are rounded down to multiples of 2^{−50}, and
    entries that violate the inequality for the chosen p/q are lowered until none is left (3 rounds in the reference run). The
    Collatz–Wielandt inequality is then verified exactly, for every set, in Python integers. Each row of A has at most two
    ones, so the sums A v are at most 2⁵¹ and exact in int64. On the final L = 25 graph, 200,
    300, 500, 1000 and 3000 iterations all give the same p = 1591767431. 
* **Tests of this version** (offline, not part of the proof). A separate script with its own formulas in exact rational arithmetic
  read the sets and edges of the reference run. Structure: every edge is a shift, no set has two edges with the same appended symbol (592,983 different words, up to 232 sets per word). For 3,000 random edges (1,500 of them at words with several sets) it computed the images of 36,000 points, among them points of both exit edges and of the edges |β| = B; 12,191 of the images lie in the target strip. It found no violation of C1, C2 or the side condition.
  Damaged sets are rejected: of 100,000 random edges all verify, 17,075 verify after halving every B, and 7,381 after moving all centres by 10⁻⁶ along s.
* **Tests by the authors of #307077** (offline, for the L = 25 sets without copies).
  * The image enclosures were compared with exact rational arithmetic at 6,360 random points of
    random edges of the L = 25 sets: 0 outside.
  * The side condition was checked exactly at 3,000 random points: 0 on the wrong side.
  * The sets were damaged just before Part 3. With B halved, 32,886 of 372,457 coverings verify.
    With the centres moved by 10⁻⁶ along s, 5,783 verify. In both cases ρ(A) ≤ 1, and the
    program stops with `FAIL` (in the rounding check, because log(p/q) ≤ 0).

## L4. Reproduction

The timings and perturbation tests discussed in Part L are from the authors of #307077. The present program executes both calculations afresh.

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
