# An upper bound for planar Gilbert percolation via exploration in queue order (finer meshes)

For Poisson points in the plane joined at distance at most one and with the origin added, I obtain

```math
\frac{3849}{5000} \le \lambda_c \le \frac{1899}{1000}.
```

This submission concerns the **upper bound 1.899**. It uses the one-sided lower endpoint permitted by the brief, from [Kong and Yeh, Corollary 2](https://arxiv.org/pdf/math/0610751#page=6), since $`27(3849/5000)^2<16`$. My separate lower-bound submission [#308189](https://github.com/lefttosolve2/open-math-agents/pull/308189) is independent. The exact threshold remains open.

**This version (detochenko).** The upper end moves from $`7599/4000=1.89975`$ ([cngilliland, PR 308237](https://github.com/lefttosolve2/open-math-agents/pull/308237), commit `9890499a2024eaf7b90b37090c7e3035afa1a4e4`, Apache 2.0) to $`1899/1000=1.899`$. The proof and the program are cngilliland's, unchanged in every step; only these parameters differ:

| parameter | PR 308237 | here |
|---|---|---|
| tested intensity $`b`$, mean $`\mu Q`$ per cell | $`7599/4000`$, $`4065670`$ | $`1899/1000`$, $`4064055`$ |
| child mesh $`n`$, parent mesh $`m`$, singleton mesh $`m'=3m`$ | 540, 90, 270 | 600, 100, 300 |
| threshold grid $`B`$ of the adjacent-pair pattern | 240 | 960 |

The code recognises the adjacent-pair pattern by its grid $`B`$, so the two tests `B == 240` became `B == 960`, and the assertion `(n, m) == (540, 90)` was removed. Every step below holds for any such parameters (the meshes stay nested: $`n`$ is a multiple of $`3m`$); the integer ranges are restated below for the new sizes. Minimum slacks in billionths (singleton, adjacent pair, separated pair, triple): 181908, 5512, 2261693, 20461 (PR 308237 reported 194700, 9401, 2270613, 31052 at its own intensity). The text below is cngilliland's README with the numbers updated.

## What changed

I adapt [treybeathard-jpg, #289243](https://github.com/lefttosolve2/open-math-agents/pull/289243) at `4905ca256b99675aee017266ad942eb7e5fb77ec`, which proposed 1.900. The verifier and the inherited parts of this proof and error analysis are adapted under the [repository's Apache 2.0 license](https://github.com/lefttosolve2/open-math-agents/blob/main/LICENSE). The earlier code and argument build on Qwert-ly [#286568](https://github.com/lefttosolve2/open-math-agents/pull/286568), mrcoven94 [#278732](https://github.com/lefttosolve2/open-math-agents/pull/278732) and detochenko [#284633](https://github.com/lefttosolve2/open-math-agents/pull/284633). The predecessor credits AGY for the level-set idea and review of the conditional odds. I retain the comparison with triangular site percolation, the band and threshold calculations, and the general recursion for cut probabilities.

Three changes improve the estimate after conditioning on past tests.

* Expanding cells in first-in, first-out order limits the information available about a successful sibling. If that sibling has already been expanded, its own successful children are still waiting. Their exact conditional law gives a stronger last update.
* On configurations of several unfavorable points, account for coverage on both failed sides simultaneously. Keep the saving on the negative part of the signed estimate as well.
* If there are at least two unfavorable points and at least one favorable point, they may all miss the same patch in a failed neighbor. Integrating over that common patch gives an extra contribution independent of the preceding saving.

The program uses integer and rational arithmetic for the certificate. Timing output is diagnostic. The three changed estimates are detailed below alongside the original argument.

## Comparison with triangular site percolation

Tile by regular Voronoi hexagons of a triangular lattice with spacing $`d=786/1000`$. Each has diameter $`2d/\sqrt3<1`$, so all points of a cell form a clique. Ignore links between nonneighboring cells. Write $`\nu`$ for area normalized to mass one on each cell. Use independent Poisson processes with mean $`\mu=4064055/4000000`$ per cell. The tested intensity $`b=1899/1000`$ has $`b\sqrt3\,d^2/2>\mu`$, checked by squaring. We can work with these smaller processes by thinning.

### Why it suffices to bound joint failures

Start with the origin cell as a seed. With positive probability it contains enough points to connect to every possible point of each neighboring cell. In fact translating a neighbor to the seed moves each point by $`d<1`$. Take a finite net of interior seed locations of covering radius less than $`1-d`$ and require points in sufficiently small disjoint open balls there. They connect to the added origin. Condition only on this seed event.

In a finite lattice ball of integer graph radius $`R_0`$, test all six neighbors of the seed for nonemptiness. Queue the successes. Pop queued cells in first-in, first-out order, testing all their previously untested neighbors in the ball, adding a neighbor exactly when the two configurations have some pair within unit distance. A failure is permanently discarded. Stop at the outer layer or when the queue empties. The history used in the proof records only test results and identities, never point locations. Every nonseed cell being expanded has at most three fresh directions, the incoming heading and its two turns by $`60^\circ`$. Its parent already tested or knew the other three neighbors.

We prove that for some uniform $`p>1/2`$, given any such history with positive probability, for each nonempty subset of $`k`$ fresh neighbors the chance that all $`k`$ fail is at most $`(1-p)^k`$. This suffices without any assumption on the joint probabilities of simultaneous successes. To see this, compare using the actual rule for the first $`j`$ expansions followed by iid site tests of parameter $`p`$, versus switching one expansion earlier. Conditional on the shared history, fix all ideal future sites except those about to be tested. Reaching the outer layer is then either constant or the event that at least one of a fixed subset of the current tests succeeds. Indeed every current success is itself a source in the queue. On a successful route using several such sources, keep the suffix from the last source. The suffix uses only fixed open sites, or has length zero. The same argument applies to the existing queue. Thus one more real expansion cannot decrease success probability. This comparison terminates after at most the size of the ball. The seed tests are independent with probability $`1-e^{-\mu}>1/2`$.

For iid triangular site percolation every $`p>1/2`$ gives positive probability that the origin belongs to an infinite cluster, by [Bollobás and Riordan, Sharp thresholds and percolation in the plane, Theorem 14](https://arxiv.org/pdf/math/0412510#page=18). Taking the ideal seed open only increases this probability. Thus conditional on the seed event the probability of reaching layer $`R_0`$ is at least the positive iid infinite-cluster probability, independent of $`R_0`$. Multiply by the positive probability of the seed event to get a uniform unconditional lower bound for the actual Gilbert cluster to reach at least that distance. The latter events decrease with the radius. Their intersection has positive probability, and local finiteness makes the cluster infinite there. No nesting of the exploratory algorithms on different balls is required. This implies the upper bound.

### The distribution that must be bounded

Use a frame where the edge from parent cell $`P`$ to the current cell $`Y`$ points right. Letters for cells also denote their configurations when clear. For direction $`j`$ in multiples of $`60^\circ`$ write $`A_j(P)`$ for the region of its neighbor within unit distance of some point of $`P`$, $`a_j(x)=\nu(A_j(\{x\}))`$ and $`A=A_0(P)`$. For the current subset $`J\subseteq\{-1,0,1\}`$ let

```math
 F_J(Y)=\exp\left(-\mu\sum_{j\in J}\nu(A_j(Y))\right),\quad
 W_J(A)=\mathbb E_Y[{\bf1}_{Y\cap A\ne\varnothing}(F_J(Y)-2^{-|J|})].
```

Here $`Y`$ is fresh in the expectation. Before expanding it, its only constraint is that it was reached. The failure probability given $`Y`$ is $`F_J(Y)`$ by independent voids in fresh cells. First we find a function $`w(x)`$ such that

```math
 W_J(A_0(P))\le \min_{x\in P} w(x)\quad(P\ne\varnothing). \qquad (3)
```

Then we average over $`P`$ with its history. If the parent is the seed, we instead check $`W_J(\text{whole cell})<0`$.

The history constraints form a tree of successful tests with failed leaves, because each fresh site is tested once. In particular there is no edge constraint for a pair merely because they are adjacent. Integrate out the failed leaves. For the other fresh directions at the time $`P`$ was expanded, let $`E`$ be those that failed and put

```math
 D(P)=\exp\left(-\mu\sum_{j\in E}\nu(A_j(P))\right),\qquad D_*=\exp(-\mu |E|).
```

All successful edges incident on $`P`$, except the one to $`Y`$, give factors whose product is denoted by $`G(P)`$. To obtain each factor, cut its edge, integrate that side of the tree under its own constraints including nonemptiness of the endpoint, normalize to probability one, then take the probability that this endpoint connects to $`P`$. This factor is increasing in $`P`$ and at most one. At the seed connection the factor is one for nonempty $`P`$. This factorization follows directly by independence of the separated components before imposing the cut edges.

Thus the signed difference of the conditional probability from $`2^{-|J|}`$ is

```math
 \frac{\mathbb E_P[D(P)G(P)W_J(A_0(P))]}
 {\mathbb E_P[D(P)G(P)(1-\exp(-\mu\nu(A_0(P))))]} . \qquad (4)
```

The denominator lies in $`(0,1]`$. Empty $`P`$ contributes zero. If the incoming heading at $`P`$ is $`i\in\{-1,0,1\}`$, the two potential side directions are $`\{i-1,i,i+1\}\setminus\{0\}`$. The code tries every subset $`E`$ of failures there. For a lower bound on $`G`$ it treats every remaining side direction as a success, which can only lower the bound when a direction was already tested.

Hereafter $`k=|J|`$, $`Q=4{,}000{,}000`$. In the child cell use $`N=6n^2`$ equal-area equilateral triangles at resolution $`n=600`$, and a parent mesh at resolution $`m=100`$. The geometry and directed rounding details are given in the last section.

### Conditioning on the location triangles

Let $`M=6n`$. Use the scaled hexagon coordinates defined below. For the moment condition on the Poisson count and an ordered list of equal-area triangles for the points of $`Y`$. Conditional locations within the triangles remain independent and uniform. For each direction $`j`$ divide the target into eight horizontal bands in its own rotated frame. Let $`\ell_{jr}(y)`$ be a lower bound on the **mean** fraction of the whole neighbor that the point covers in band $`r`$, given triangle label $`y`$. Write $`L_j(y)=\sum_r\ell_{jr}(y)`$. For a nonempty list of labels put

```math
 a'_j=\max_i L_j(y_i),\qquad b'_j=\sum_r \max_i \ell_{jr}(y_i).
```

We have $`0\le a'_j\le b'_j\le1`$. Select a maximizing point in each direction and band using only labels, breaking ties by index. Write $`Z`$ for the sum of the actual covered areas of those selected points in their respective bands, in normalized units. Thus $`F_J\le V=e^{-\mu Z}`$ and $`\mathbb E[Z\mid\text{labels}]\ge\sum_j b'_j`$. We use this expectation only after accounting for two errors.

First, the conditional range of $`Z`$ has length at most $`8k/M`$. Indeed at height $`t=Y/M`$ the rightmost arc of a disk centered at $`(x_0,y_0)`$ in orthonormal spacing units is $`x_0+\sqrt{\rho^2-(t/\sqrt3-y_0)^2}`$ for $`\rho=1/d\ge5/4`$. Its gradient in the center has norm at most $`\sqrt{75/(75-(4+i)^2)}`$ on $`(i-1)/4\le |t|\le i/4`$, $`i=1,2,3,4`$. The center moves by at most $`2\sqrt3/M`$, the triangle diameter. Clipping a horizontal width is nonexpansive. Normalized area integrates width against $`(2/3)\,dt`$. The four gradient bounds sum to less than $`4\sqrt3`$ (the upper numerators over 10000 are 12248, 13868, 16985 and 26112, whose sum squared is 4790439369, below 4800000000). These estimates apply even when the selected point changes from band to band. Integration gives $`8/M`$ per direction. The same calculation gives a stronger variance estimate. A uniform point $`U`$ of a triangle has mean squared distance $`1/M^2`$ from its centroid. Indeed the vertices at distance $`2/M`$ sum to zero relative to the centroid, and the uniform barycentric coordinates have second moments $`1/6`$ on the diagonal and $`1/12`$ off the diagonal, by integrating on the unit simplex. For an independent copy $`U'`$ in that triangle, $`\mathbb E\|U-U'\|^2=2/M^2`$. Given the labels, take two independent location lists. The $`L^2`$ triangle inequality for the integrated difference of the selected widths costs at most $`\sqrt2/M`$ times the integrated gradient bound, even for different selected indices at different heights. This last bound per direction is at most $`(1/3)4\sqrt3=4/\sqrt3`$. Dividing the resulting squared bound by two gives

```math
 {\rm Var}(Z\mid\text{labels})\le 16 k^2/(3M^2).
```

Apply Taylor's theorem to $`e^{-\mu(Z-\mathbb E Z)}`$, with all expectations here conditional. Its linear term integrates to zero. For $`M\ge2700`$, $`k\le 3`$ and $`\mu\le9/8`$, the magnitude of the exponent is at most $`8k\mu/M\le1/100`$. Hence
```math
 \mathbb E V
 \le e^{-\mu\sum_j b'_j}
 \left(1+\frac{100}{99}\frac{\mu^2}{2}\frac{16k^2}{3M^2}\right)
 \le e^{-\mu\sum_j(b'_j-\epsilon)},\qquad
 \epsilon=\lceil10Q/M^2\rceil/Q .
```
Here $`e^{1/100}\le100/99`$ follows by the geometric series, and $`(100/99)(8/3)\mu k<10`$.

Second, with $`A=A_0(P)`$ fixed, let $`I`$ indicate a hit. Its conditional standard deviation is at most $`1/2`$. Since $`z\mapsto e^{-\mu z}`$ is $`\mu`$-Lipschitz on $`[0,\infty)`$, the independent-copy formula gives conditional standard deviation at most $`4\mu k/(\sqrt3 M)`$ for $`V`$. Thus the conditional covariance costs at most $`2\mu k/(\sqrt3 M)`$. It vanishes unless some sampled triangle intersects both sides of the boundary of $`A`$ in positive area. The hit region is a horizontal prefix, bounded by the maximum of finitely many rightmost disk arcs. In raw coordinates each is $`3/2`$-Lipschitz in $`Y`$ by the arc derivative bound below, as is the maximum. In any cut triangle the centroid abscissa is within $`11/2`$ of the graph at that centroid height. Indeed the maximum of $`|\Delta X|+(3/2)|\Delta Y|`$ over the triangle is bounded at its vertices by $`\max(2,1+9/2)`$. At each of at most $`2M/3+1`$ centroid heights the two orientations each have abscissas in a grid of spacing 6. An interval of length 11 meets at most two per orientation. Dividing $`4(2M/3+1)`$ by $`N=M^2/6`$ bounds the cut mass by $`16/M+24/M^2`$. The probability that any sampled point has such a label is at most $`\mu`$ times this mass. The unconditional cost is consequently at most
```math
 \frac{2\mu^2k}{\sqrt3 M^2}(16+24/M) \le \frac{24k}{M^2}.
```
This bound also covers an incoming region equal to the whole cell, for which the covariance is zero.

Consequently one may compute the hit-weighted expectation using $`f_j(y)\ge\exp[-\mu(L_j(y)-\epsilon)]`$ and the product of the directional minima, plus the covariance cost. The check $`L_j(y)>\epsilon`$ permits probabilities in $`[0,1]`$. This replacement also permits a subtraction. For a nonempty list, conditional on the labels the product of minima exceeds the preceding bound on $`\mathbb E[V\mid\text{labels}]`$ by at least

```math
 \mu e^{-k\mu}\sum_j (b'_j-a'_j)
 \prod_{s\in J}e^{\mu(2-a'_s-b'_s)/2}.
```

Indeed, integrate the derivative of the exponential along the line from $`(a'_j)`$ to $`(b'_j)`$ and use convexity at its midpoint, dropping the common multiplier $`e^{k\mu\epsilon}\ge1`$. Multiply this subtraction by $`\mathbb E[I\mid\text{labels}]`$. It is safe to keep only the contribution from counts 2 through 6 and to require a hit at just one point selected by the labels. The selection rule below specifies that point, handling ties explicitly.

### Evaluating the band correction

Replace the product of factors by one plus the sum of their excesses over one. For each $`s`$ use nested cuts of the labels $`D_i=\{y:L_s(y)\le(i+1)/18\}`$ for $`0\le i<18`$. If all labels are in $`D_i`$, then $`a'_s\le c_i`$ and $`b'_s\le u_i`$, where $`c_i`$ is the cut height rounded up and $`u_i`$ is the sum over bands of their individual largest marks on $`D_i`$. Thus $`e^{\mu(2-c_i-u_i)/2}`$ is a lower bound for that factor. Process the cuts from largest to smallest, taking the maximum of each rounded-down bound and the previous level, starting at one and skipping empty cuts. Each increase times the indicator that every label lies in that cut gives a lower step approximation to the excess. This uses nested events, so the increases telescope. For the term $`b'_j-a'_j`$ include the baseline one in the largest cut when $`s=j`$.

Order the $`N=6n^2`$ labels of $`Y`$ by the abscissa minus the floored arc reach at the center height of the cell, breaking ties arbitrarily, and split them into four consecutive classes. Pick the first point in the smallest occupied class in the ordered sample. For any fixed direction $`j`$, factor direction $`s`$ and cut $`D`$, consider a possible chosen label $`y\in D`$ in class $`i`$. Let $`p`$ be the mass of labels in $`D`$ in classes $`\ge i`$, and $`q`$ the mass for classes $`>i`$. Masses are fractions of all $`N`$ labels. Given that the chosen point occupies slot $`t+1`$ of $`r+1`$ independent labels, the $`t`$ earlier labels must satisfy the strict test and the remaining $`r-t`$ need only the weak test. Thus after summing over slots and total counts, and leaving out the Poisson exponential, the weight conditional on the candidate label in its slot is

```math
 T(p,q)=\sum_{r=1}^5\frac{\mu^{r+1}}{(r+1)!}
                \sum_{t=0}^r p^{r-t}q^t.
```

For a nonnegative mark $`v`$ measured in integer levels let $`p_l,q_l`$ impose the additional condition $`v< l`$ on the other points. The integrated gain of the maximum over the chosen point's mark is the level spacing times
```math
 \sum_{l=v(y)+1}^{\max v}\{T(p,q)-T(p_l,q_l)\}.
```
No expression is added if $`y\notin D`$. In the program the spacing is $`64/Q`$. For a lower bound, round the other marks down and the chosen mark up. Reverse the roundings for an upper bound. Round the two polynomial evaluations outwards in the direction of their signed contributions, replacing negative lower gains by zero. The polynomial is monotone in its arguments and is evaluated using the recurrence for the inner sum $`H_r=pH_{r-1}+q^r`$, $`H_0=1`$.

The initial values of the band marks sum to the initial total mark at $`y`$, so only the differences of gains are needed. For fixed $`j,s`$ add the lower band gains and subtract the upper total gain after weighting by the nonnegative cut increases. Clip at zero because the true difference is nonnegative pointwise before integrating. In the coordinates where $`j`$ is forward, rotate the class labels by $`-j`$ and the cut labels by $`s-j`$, and rotate the result back. The sum over $`j,s`$ times $`\mu e^{-(k+1)\mu}`$ includes both the exponential estimate and the Poisson mass factor. The chosen point is uniform inside its label conditional on all labels. Thus integrating the resulting lower step function on $`A`$ gives a valid subtraction. The choice of label uses no inside-triangle location. The program deducts the step function from the upper slope score, once.

### Obtaining (3) by threshold integration

Use the upper $`f_j`$ just defined. A hit indicator times the product of directional minima now bounds the required expectation after adding the covariance cost and deducting the band correction. The empty minimum is one. The program first rounds up further to multiples of $`1/(BH)`$. To compress the calculation, consider independently rounding each value at each point and direction to one of the two adjacent multiples of $`1/B`$, preserving its mean. The code sums the distribution exactly. No random draws occur.

The possible downward bias of a directional minimum is bounded by the number of pairs in the same base bin times $`1/(4B)`$. Indeed choose a point minimizing the unrounded value. Only competitors in its bin can improve on its rounded value. The expected positive difference against one competitor is $`u(1-v)/B\le1/(4B)`$ for fractional parts $`u\le v`$. The loss of a product of these numbers in $`[0,1]`$ is at most the sum of the losses in expectation, by independence across directions. Even with the hit indicator we may charge all pairs. For bin masses $`p_l`$ the expected number is $`\mu^2\sum_l p_l^2/2`$, by the Poisson factorial moment. This gives `correction`.

Average uniformly over threshold vectors with coordinates in $`\{1/B,\ldots,1\}`$. For a given vector let $`H(y)`$ be the probability the rounded values at $`y`$ meet all thresholds, $`s=\int H\,d\nu`$ and $`u=\int_A H\,d\nu`$. The product of minima is the proportion of thresholds met by every point. Independent marking splits the process into passing and failing points. The contribution with a hit in $`A`$ is therefore

```math
 e^{-\mu(1-s)}-e^{-\mu(1-s+u)} .
```

For any reference $`u_0`$ the tangent in $`u`$ is an upper bound by concavity. With $`g=e^{-\mu(1-s+u_0)}`$ its intercept is $`e^{-\mu(1-s)}-g-\mu g u_0`$ and slope $`\mu g`$. Denote the averaged intercept by $`C`$ and the averaged $`\mu gH(y)`$ by $`S(y)`$. From the slope subtract the band correction field above and call the resulting score $`S`$ again. Include both covariance and rounding losses in the correction term. With $`t=\nu(A)`$ we get

```math
 W_J(A)\le C+\text{correction}+\int_A S\,d\nu-2^{-k}(1-e^{-\mu t}).
```

`hist` obtains $`s`$ and $`u_0`$ by reverse cumulative sums over the rounded values. The reference is the integral of $`H`$ on a chosen set of triangles ranked by decreasing failure bound for a single direction or by the arc ranking for several. The reference fraction targets the midpoint of the area interval used below. Any ranking is valid. A forward cumulative sum of $`g`$ over thresholds, averaged over the $`2^k`$ rounding outcomes, gives the slope before the band subtraction.

### Bounding the score on an unknown region

For any $`x\in P`$ we know $`A\supseteq A_0(\{x\})`$. For any scalar $`v`$ and any certified subregion $`R_x`$ of this mandatory part,

```math
 \int_A S\,d\nu \le vt + \int (S-v)_+\,d\nu - \int_{R_x}(v-S)_+\,d\nu.
```

Use the upper score throughout. The remaining dependence on $`t`$ is convex, so it suffices to check interval endpoints. `W` uses 25, 48, 16 and 39 intervals for the one, adjacent, separated and three-direction tests respectively, with endpoints enclosed outwards at precision $`1/Q`$ on $`[0,1]`$, intersected with $`t\ge a_0(x)`$ using the computed lower bound on that area. It takes the best of several score quantiles for $`v`$ on each interval, then the maximum over feasible intervals. The last interval also handles a full cell. The four calculations are singleton, adjacent pair, separated pair and triple. For singletons and separated pairs $`R_x`$ is empty. For the singleton, rotating the current cell preserves its area measure and the set of all regions of any prescribed area. Thus the bound obtained by ignoring the location of the mandatory region works for every heading. Reflection in the incoming axis exchanges the two adjacent pairs, and all parent orientations are tested.

### A separate envelope when the parent has one point

For $`P=\{x\}`$ the actual area $`t`$ lies in the computed range $`[a_0^-(x),a_0^+(x)]`$. There are also certified regions $`R_x^-\subseteq A_0(\{x\})\subseteq R_x^+`$. For any scalar $`v`$,
```math
 \int_A S\,d\nu
 \le vt+\int_{R_x^+}(S-v)_+\,d\nu
        -\int_{R_x^-}(v-S)_+\,d\nu .
```
The code chooses $`v`$ close to $`\mu\,2^{-k}e^{-\mu t_{\rm mid}}`$ for each interval. Only the displayed inequality is needed, so this choice requires no optimization guarantee. Again the remaining function $`vt-2^{-k}(1-e^{-\mu t})`$ is convex. Take the larger value at the endpoints of the intersection with the allowed area range, explicitly including boundary contacts. Within each active interval take the smaller of this bound and the general bound for that interval. Taking the maximum over the active intervals gives a second upper bound $`w_1(x)\le w(x)`$ **only for singleton parents**. If the whole cell is reached from the seed we still use the original full-cell test.

For a single fresh direction, the general bound did not constrain the location of the hit region. For $`w_1`$, use the forward and one flank orientation separately, rotating the entire adjusted score in the second calculation. The singleton score distribution and tangent constants are unchanged by rotation. In particular the reference set of a tangent may be rotated with its score, including its arbitrary ordering of ties. Reflection about the incoming axis supplies the other flank because all incoming headings and failure subsets are checked. The same reflection exchanges the two adjacent pairs. Thus we test five orientation cases for the four shapes. The symmetry statements here are about the true exploration under geometric rotation or reflection. The integer bounds can differ by a rounding unit on reflected inputs. For the rotated singleton score one can choose the rotated label priority and reference set, since each is arbitrary. Rotating the location triangles preserves the set of possible cut labels up to permutation, so the same covariance charge applies.

### Lower bounds on the factors in G

Here is the insertion argument used in `messages`. In the component on the far side of a successful edge the endpoint configuration $`Z`$ has density proportional to a nonnegative increasing function times its own failed-leaf factor, relative to fresh Poisson law. This follows by cutting all remaining successful edges at $`Z`$ as above, and includes the nonempty requirement. For a singleton $`x`$ in $`P`$ let $`R`$ be the endpoint region connecting to $`x`$, of normalized area $`a`$. Condition on a nonempty configuration outside $`R`$ contributing to the event of no hit. Adding points in $`R`$ cannot decrease the increasing function. For a list $`L`$ containing all actual failure directions at $`Z`$, the ratio of new to old failure factors is at least

```math
 r=\exp\left[-\mu\left(|L|-\min_z\sum_{j\in L} a_j(z)\right)\right],
```

since the original configuration already covers at least those singleton areas. For insertion of just one point $`y`$ the ratio is also at least $`e^{-\mu\sum_{j\in L}a_j(y)}`$ by the union bound on added area. Summing the Poisson series inside $`R`$, the hit to miss odds are at least

```math
 r(e^{\mu a}-1)+\mu\int_R (e^{-\mu\sum_{j\in L}a_j(y)}-r)_+\,d\nu(y). \qquad (5)
```

The argument compares unnormalized integrals with the same outside configuration. An outside configuration of zero miss weight needs no estimate. In (5) one may use any common lower bound on $`r`$, including its rounded-down lattice value. Use that same value in both terms. It is valid pointwise for each insertion, even though the singleton correction increases as that value decreases. Convert odds $`z`$ to $`z/(1+z)`$.

For the incoming factor, in the frame of the edge to $`P`$, the other failures can occur in $`\{-1,1\},\{1,2\}`$ or $`\{-1,-2\}`$ or subsets thereof. Take the minimum of (5) over these three lists. For any side success use all three forward directions at the far endpoint and omit the integral. These give `h` and `t` in `messages`. Rotating to the correct axes and multiplying gives $`q(x)\le G(\{x\})`$. This step accounts even for already expanded siblings and long histories of earlier failures.

### Updating the two cut probabilities

Place the far cell $`Z`$ on the left and the specified query point on the right. Let $`R`$ be its hit region in $`Z`$, with normalized area $`a`$. Use unnormalized Poisson measure $`dM`$ by dropping $`e^{-\mu}`$, so an empty configuration has mass one and a region of area $`a`$ has total mass $`e^{\mu a}`$. The weight at a **nonempty** $`T`$ in $`Z`$ is $`C(T)d(T)`$ where $`C`$ is the product of the success factors other than the cut, and
```math
 d(T)=\exp\left(-\mu\sum_{j\in L}\nu(A_j(T))\right),\qquad d_0\le e^{-\mu|L|}.
```
Here $`L`$ lists the actual failed directions at $`Z`$. The connection probability is the mass of hits divided by the sum of hit and miss masses. If the miss mass is zero, every finite lower bound on the odds works. When the far cell itself is the conditioned seed, use certainty of connection.

Let $`g(y)\le C(\{y\})`$ and $`s(y)\le d(\{y\})\le u(y)`$, all between zero and one. We first lower bound the hit mass with **empty exterior** by
```math
 H=\mu\int_R g s\,d\nu+d_0\max(H_{\rm av},H_{\rm mx}).
```
For the first alternative use $`C(T)\ge |T|^{-1}\sum_{y\in T}g(y)`$. Taking sizes two through four gives
```math
 H_{\rm av}=\mu\int_R g\,d\nu
 \left(\frac{\mu a}{2}+\frac{(\mu a)^2}{6}+\frac{(\mu a)^3}{24}\right).
```
For the other alternative divide $`[\min g,\max g]`$ into six equal intervals with endpoints $`l_0,\dots,l_6`$ rounded down. With $`m_i=\nu(R\cap\{g\ge l_i\})`$ use
```math
 H_{\rm mx}=l_0(e^{\mu a}-1-\mu a)+
 \sum_{i=1}^6(l_i-l_{i-1})
 \big[e^{\mu a}-e^{\mu(a-m_i)}-\mu m_i\big].
```
Indeed $`C(T)\ge\max_{y\in T}g(y)`$ and the bracket counts configurations of at least two points hitting that level. These expressions are nondecreasing in $`a`$ and each $`m_i`$ on $`0\le m_i\le a`$. Thus we may use the lower area and cap the lower level areas by it. Lower integrals include only guaranteed hits.

Now fix a nonempty exterior configuration $`T\subset R^c`$. Set $`x=d(T)`$. Its miss weight is $`C(T)x`$. Inserting a nonempty set $`U`$ in $`R`$ only increases the successful factors and $`d(T\cup U)\ge d_0`$. For inserting a singleton $`y`$ use also $`d(T\cup\{y\})\ge x v(y)`$, where $`v=s`$ (the singleton lower mark) is always valid by subadditivity of area. We give a stronger choice below. The hit mass with this exterior configuration is at least $`C(T)A(x)`$ with
```math
 A(z)=d_0(e^{\mu a}-1)+\mu\int_R (z v(y)-d_0)_+\,d\nu(y).
```
Use the same $`d_0`$ in both terms. The ratio $`A(z)/z`$ is nonincreasing for $`z>0`$. Indeed it is the sum of $`d_0(e^{\mu a}-1-\mu a)/z`$ and $`\mu\int_R\max(d_0/z,v)\,d\nu`$. For trial lower odds $`\kappa\ge0`$, the exterior deficit satisfies
```math
 C(T)\big[\kappa x-A(x)\big]\le \psi(x),\qquad
 \psi(z)=[\kappa z-A(z)]_+.
```
The function $`\psi`$ is nonnegative and nondecreasing since it equals $`z[\kappa-A(z)/z]_+`$. As $`x\le\min_{y\in T}u(y)`$, we can upper bound its integral using only the upper singleton marks.

Use nondecreasing levels with $`u_0<\min u\le\max u=u_D`$ and 16 intervals if $`L`$ is nonempty, one otherwise. If the minimum upper mark is in $`(u_{i-1},u_i]`$, the deficit is at most $`\psi(u_i)`$. The mass in this and all higher bins equals
```math
 e^{\mu\nu(R^c\cap\{u>u_{i-1}\})}-1.
```
Compute nonincreasing upper bounds $`e_i`$ on these tails with $`e_{D+1}=0`$. Subtract the guaranteed interior integral from the full integral of the **same** level indicator, rounding the difference up. Use suffix maxima of the rounded exponential bounds. Set $`w_i=e_i-e_{i+1}\ge0`$. The total deficit is at most $`\sum_i w_i\psi(u_i)`$ by summation by parts, since the increments of $`\psi`$ are nonnegative. Individual $`w_i`$ need not bound individual bin masses.

The positive terms of $`\psi`$ form a suffix. Consequently it is sufficient for hit mass to be at least $`\kappa`$ times miss mass that
```math
 \kappa\sum_{i\ge j}w_i u_i\le H+\sum_{i\ge j}w_i A(u_i)
 \qquad(1\le j\le D).
```
An empty positive suffix costs zero. The code takes the minimum of the lower ratios from all nonempty suffixes and 64. It rounds each denominator up, raising a zero to one integer unit, and the numerator down. The monotonicity argument only concerns the true $`A(z)/z`$, so the approximations to $`A`$ need not preserve it. Convert the resulting odds to probability as in (5).

For an incoming edge the heading into $`Z`$ is $`i\in\{0,1,-1\}`$. The two potential remaining forward directions are $`S=\{i-1,i,i+1\}\setminus\{0\}`$. For each $`L\subseteq S`$, take $`g`$ equal to the old incoming bound rotated by $`i`$, multiplied by the old outward bounds in $`S\setminus L`$. For an outward edge $`Z`$ was reached through the cut. It has no other incoming edge. Use $`S=\{2,3,4\}`$ in this frame, then rotate the resulting bound back by half a turn. Products are valid because the separate components are independent before imposing the cut edges. Each absent optional factor is one, at least the value used. Minimize over the headings and failure lists, then maximize with the previous bound. The initial estimates hold on every finite history. The update preserves this property, so four updates require no limiting assumption.

#### The last outgoing update uses queue order

Root the tree at the seed. The queue is first-in, first-out and depths are measured along successful test edges. When $`Y`$ is popped at depth $`h`$, every popped nonseed cell has depth at most $`h`$. An additional success from its parent $`P`$ goes to a sibling at depth $`h`$. Consider the component obtained by cutting the edge from $`P`$ to that sibling. It either consists of the sibling alone or includes its successful children at depth $`h+1`$ and its failed leaves. None of those children has yet been expanded. No later test can impose a constraint on a cell already tested. Thus each successful child, on its own side of the edge cut and conditional on nonemptiness, is a fresh Poisson configuration conditioned only to be nonempty. For a fixed singleton in the sibling, its connection probability in direction zero is exactly

```math
\frac{1-\exp(-\mu a_0(x))}{1-\exp(-\mu)} .
```

Use a lower area bound in the numerator. Subtract the upper exponential there and the lower exponential in the denominator, then divide downward. Rotations give the other directions. If the sibling was never expanded, the list of failures is empty and all optional success factors are absent. In that case replacing absent factors by the same lower bounds also works.

The code leaves the four general updates intact. Only for the final outward factors **at $`P`$** does it maximize the previous valid bound with a further outward update using these fresh-child lower probabilities. It does not propagate the stronger bound backwards through the arbitrary earlier history. This distinction matters because earlier branches can have greater revealed depth.


### Compulsory overlap on inserting a point

The increase in failed-side coverage can be bounded more closely when $`T\ne\varnothing`$. For an inserted $`y`$ and any $`p\in T`$, let
```math
 I_j(p)=\nu(A_j(\{p\})\cap A_j(\{y\})).
```
The function $`\sqrt{I_j(p)}`$ is concave in the hexagon. Indeed any convex combination of two points in the corresponding intersections belongs to the intersection at the same convex combination of the centers. Apply the planar [Brunn–Minkowski inequality](https://math.ucdavis.edu/~deloera/TEACHING/MATH114/convexitythylarge.pdf#page=87) to the two convex sets. They have positive area throughout. In spacing units the shared edge midpoint is within distance $`\sqrt{13/12}`$ of every possible source point, strictly less than the radius $`1/d`$. The same strict inequality holds in a small neighborhood of the midpoint.

Let $`r_{ij}`$ be lower bounds for $`\sqrt{I_j(p_i)}`$ at the six vertices $`p_i`$, valid for every inserted point in its triangle. For each nonzero nonnegative weight vector $`b`$, concavity and Cauchy–Schwarz give
```math
 \sum_{j\in L} I_j(p)\ge
 \frac{(\min_i\sum_{j\in L} b_j r_{ij})^2}{\sum_{j\in L} b_j^2}.
```
One may also sum the squared individual minima $`\sum_j(\min_i r_{ij})^2`$. Use the largest of these lower bounds, denoted $`c(y)`$, taking zero for an empty list. To evaluate a vertex overlap include only target triangles entirely reached from that vertex, then apply the inner hit operator to include only those also entirely reached from the inserted source triangle. Round the integer square root down. The rotation for side $`j`$ takes vertex index $`i`$ to $`i-j`$ modulo six. If $`h(y)`$ upper bounds $`\sum_{j\in L}a_j(y)`$, then $`v(y)=e^{-\mu(h(y)-c(y))}`$ rounded down works for the singleton insertion, since the newly covered mass cannot exceed $`h(y)-c(y)`$. This improvement applies exclusively with a nonempty exterior. It does not strengthen the solitary point in $`H`$.

### Integrating over the parent

The function `test` bounds the numerator in (4), multiplied by $`e^\mu`$. Again use $`dM`$ with the Poisson factor removed. Each of $`M_0=6m^2`$ parent triangles has mass $`1/M_0`$ under $`\nu`$. Call the triangles good if $`w<0`$, bad otherwise. Put $`g=(-w)_+`$. For any list of triangles in increasing order of a nonnegative mark, configurations supported on that list with largest occupied index $`l`$ (starting at zero) have mass
```math
 e^{\mu l/M_0}(e^{\mu/M_0}-1)\ \ge\ (\mu/M_0)e^{\mu l/M_0}.
```
Conditional on this event all earlier counts are still independent Poisson counts. Multiplicity at $`l`$ will not matter in the estimates using the largest index. Break ties in any fixed order. Apply the lower sum to the maximum of $`g`$ on nonempty good configurations $`T`$ to obtain `credit`, denoted $`C\le C_g=\int \max_T g\,dM(T)`$. Here and below integrals with a maximum over points exclude the empty configuration.

#### A nonempty bad configuration

Fix a nonempty bad configuration $`B_0`$ and integrate over the good part $`T`$. If $`T`$ is empty, (3) bounds the signed contribution by $`G(B_0)w(x)D(B_0)`$ for each $`x\in B_0`$. If $`T`$ is nonempty, the sign reverses the needed bounds on the factors. The contribution is at most $`-G(B_0)D_*\max_T g`$ by monotonicity of $`G`$. Write $`D^+(x),D^-(x)`$ for upper and lower singleton estimates and use a rounded-down value $`D_0\le D_*`$. The integrated contribution is at most
```math
 G(B_0)\min_{x\in B_0} r(x),\qquad
 r(x)\ \ge\ w(x)D^+(x)-D_0 C .
```
Here $`r`$ is the indicated upper approximation. Only its entries on bad triangles are used in this estimate.

The positive part, using $`G\le1`$, is bounded by the integral of $`\min_{B_0}r_+`$. For the positive entries $`r_1\le\cdots\le r_m`$ in this paragraph, with $`r_0=0`$, this integral equals
```math
 \sum_{j=1}^m(r_j-r_{j-1})(e^{\mu(m-j+1)/M_0}-1).
```
This is `aggregate`, obtained by integrating the threshold indicator. The letter $`m`$ in this sum only counts positive entries. Configurations with a zero give no positive contribution. If a residual is negative, we can moreover subtract $`\max_{x\in B_0}q(x)(-r(x))_+`$, since $`G(B_0)\ge q(x)`$ for each $`x`$ present. Integrate this maximum by the largest occupied index on all bad triangles, including those with mark zero. This is `rebate`.

For a nonempty bad list order all bad triangles by decreasing $`r`$, breaking ties deterministically. Let $`x`$ be the last occupied triangle. This gives the minimum residual, including when it is negative. In this paragraph let $`b_0`$ be the rounded-down value of $`D_0C`$ actually subtracted when forming $`r`$. Thus $`r(x)+b_0`$ upper-bounds $`w(x)D^+(x)`$ and is nonnegative. For each failed direction $`j`$ put

```math
H_j=\max_{y\in B_0}a^-_j(y),\qquad
z_j=\mu(H_j-a^-_j(x)),\qquad U=1-\exp(-\sum_{j\in E}z_j).
```

Because $`D^+(x)`$ upper-bounds the exponential at the lower singleton marks, $`D(B_0)\le D^+(x)(1-U)`$. Before multiplying by $`G(B_0)`$ the previous signed bound improves to $`r(x)-(r(x)+b_0)U`$. If $`r(x)\ge0`$, use $`G(B_0)\le1`$ on $`r(x)(1-U)`$ and $`G(B_0)\ge q(x)`$ on $`-b_0U`$. If $`r(x)<0`$, keep the negative rebate on $`G(B_0)r(x)`$ already obtained above, then bound $`G(B_0)`$ below by $`q(x)`$ on the additional deduction. In both cases we can deduct

```math
\big[r(x)_++(\min(0,r(x))+b_0)q(x)\big]U.
```

This is the nonnegative factor `coeff` times the coverage saving. On a singleton $`U=0`$.

Conditional on the last occupied triangle, each earlier triangle still has independent Poisson count. At each of the 32 equal level intervals in $`[0,1]`$ lower-bound the increment of $`1-\exp(-\mu(t-a_j^-(x))_+)`$ by taking a lower exponential at the left endpoint and an upper one at the right. Multiply the nonnegative increment by the probability of occupying an earlier triangle with mark at least the right endpoint. With $`b`$ such triangles this probability is $`1-e^{-\mu b/M_0}`$. This gives a lower conditional mean $`s_j`$ for $`1-e^{-z_j}`$.

When two directions failed, put $`l_j=\exp(-\mu(1-a^-_j(x)))\le e^{-z_j}`$. The identity $`1-e^{-z_1-z_2}=(1-e^{-z_1})+e^{-z_1}(1-e^{-z_2})`$ and its reverse give a conditional mean of $`U`$ at least $`\max(s_1+l_1s_2,s_2+l_2s_1)`$. This uses no independence between directions. Apply the lower rank weights above to integrate the resulting deduction.


#### Exactly one bad point and the good points

Let $`B_0=\{x\}`$. For a nonempty good list $`T`$ put
```math
 u(T)=\mu\sum_{j\in E}(1-\nu(A_j(\{x\}\cup T))).
```
Then $`D(\{x\}\cup T)=D_* e^{u(T)}`$. We first obtain a lower estimate $`A'`$ of $`\int \max_T g\,u(T)\,dM(T)`$. For every target location $`z`$ in a failed direction $`j`$, keep the good triangles certified to miss its whole triangle, a set $`U`$ of mass $`m_U`$. For the moment let $`f`$ be any nonnegative mark on good triangles and put $`b=\int_U f\,d\nu`$, $`X=\mu m_U`$. The maximum of $`f`$ on a nonempty list dominates its average, giving
```math
 \frac1\mu\int_{\varnothing\ne T\subseteq U}\max_T f\,dM(T)
 \ \ge\ b\left(1+\frac X2+\frac{X^2}6+\frac{X^3}{24}+\frac{X^4}{120}\right).
```
Any final powers may be dropped. The first term is the singleton contribution.

We sometimes improve the terms of sizes 2 through 4 in this estimate. At level $`t>0`$ let $`p=\nu(U\cap\{f\ge t\})`$, $`Y=\mu(m_U-p)`$. The integral of the maximum indicator minus the average indicator, with the same $`1/\mu`$ normalization, for size $`l`$ is
```math
 \frac{X^l-Y^l-\mu p X^{l-1}}{\mu l!}.
```
Summing for $`l=2,3,4`$ yields
```math
 pY\left(\frac12+\frac{X+Y}6+\frac{X^2+XY+Y^2}{24}\right).
```
Integrate this nonnegative surplus in $`t`$. On each level interval take the lower mass above its right endpoint for $`p`$, and use the lower mass strictly below its left endpoint for $`Y/\mu`$. For the latter, subtract the previously computed downward-rounded upper-tail mass plus one rounding unit from the lower mass of $`U`$ and clip at zero. The tail mass before rounding is the exact fraction of the **same certified triangles**, which justifies this subtraction. Use zero for the initial lower tail. All factors now round down. The function `missed_tail` returns a lower bound on just the nonsingleton terms, including the surplus. The same derivation holds with zero marks on some good triangles.

For $`A'`$ use $`f=g`$. Integrate the lower bound including the singleton over target locations also certified to be missed by $`x`$. Sum over directions and multiply by $`\mu^2`$, once for the Poisson normalization above and once from $`u(T)`$. These are the two applications of `outside` and the two factors of $`\mu`$ in `add`. Use the surplus for $`|j|=1`$. For $`0\le t\le1`$ the exponential tangent gives
```math
 \int \max_T g\,e^{u(T)}\,dM(T)
 \ge e^t\big((1-t)C+A'\big).
```
Use $`t=A'/\max(C,A')`$ rounded down, with $`C>0`$ checked. Take the larger of this lower bound and $`C`$. Multiply the resulting excess over $`C`$ by $`D_0`$ and round down to give $`s`$. This permits using $`r-s`$ on the one-bad-point term. The positive part drops by $`\min(r_+,s)`$. The magnitude of the negative part grows by $`(s-r_+)_+`$, of which we can subtract $`q(x)(s-r_+)_+`$. These terms have mass $`\mu\,d\nu(x)`$ on bad triangles. In the code the first minimum also vanishes on all good triangles.

#### At least two bad points and nonempty good part

There is another gain, separate from the change in the bad-only factor $`D(B_0)`$ above. For $`|B_0|\ge2`$ and nonempty good list $`T`$ the estimate so far has used just $`D_0`$ on $`B_0\cup T`$. We have

```math
D(B_0\cup T)-D_0\ \ge\
D_0\mu\sum_{j\in E}\int
{\bf1}_{z\text{ missed by }B_0}\,{\bf1}_{z\text{ missed by }T}\,d\nu_j(z)
```

by $`e^u\ge 1+u`$, where $`\nu_j`$ is normalized area on the target cell. Also $`G(B_0\cup T)`$ is at least the average of $`q`$ over the points of $`B_0`$ by monotonicity. The magnitude of the negative $`W_J`$ is at least $`\max_T g`$.

For each failed direction and target triangle, take the good triangles certified to miss it as above. Let $`L_j`$ denote the lower estimate of the integral of $`\max_T g`$ over nonempty lists supported there, divided by $`\mu`$. This is the same `contrib` used for one bad point, stored as `missgood`. Independently take the bad triangles certified to miss this target, with total mass $`b`$ and integral $`q_b`$ of the mark $`q`$. Writing $`a=\mu b`$, the integral of the average mark over lists of at least two points supported there is bounded below by

```math
\mu q_b\left(\frac a2+\frac{a^2}6+\frac{a^3}{24}\right).
```

Indeed, at size $`s`$ the integral is $`\mu^s q_b b^{s-1}/s!`$ by symmetry. The good and bad processes have product measure with the Poisson constant omitted. We therefore deduct

```math
D_0\mu^3\sum_{j\in E}\int L_j\,q_b
\left(\frac a2+\frac{a^2}6+\frac{a^3}{24}\right)d\nu_j.
```

The same target triangle is used for both groups. Multiplication occurs **before** integration over the target. The reverse disk operator with the indicated rotation computes $`b`$ and $`q_b`$, rounding down. In the code `mixed` includes the three factors of $`\mu`$. No term here is used for a singleton bad list, a purely good list or an empty good list.


#### Configurations made solely of good points

Order the good triangles as in the credit computation. Given the largest occupied index $`l`$, each edge factor in $`G`$ dominates its largest single-point lower message over occupied indices, including $`l`$. These maxima are nonnegative increasing functions of the independent earlier counts, so their product has expectation at least the product of their expectations. For completeness, for two increasing functions of one variable the covariance is half the expected product of their differences on independent copies, hence nonnegative. Condition on all but one variable, then induct on the number of variables, using monotonicity of the conditional means. Induct on the number of factors for the product.

For each factor start at its value at $`l`$, then sum the upward increments from the grid of 32 levels, using at each step the probability of an earlier occupied index with mark at least the right endpoint. Denote the resulting lower product by $`Q_l\ge q_l`$. Here $`q_l`$ is the rounded-down product at $`l`$. Use $`D\ge D_0`$ and the stronger bound $`D_l^-\ge D_0`$ on the singleton subterm. Thus a lower bound on the magnitude of the negative contribution is
```math
 \frac{\mu}{M_0}\sum_l g_l\big[e^{\mu l/M_0}D_0Q_l+
                       (D_l^- - D_0)q_l\big].
```
In addition, for at least two good points $`T`$ use
```math
 D(T)-D_0\ge D_0\mu\sum_{j\in E}(1-\nu(A_j(T))).
```
Since $`G(T)\max_T g\ge\max_{y\in T}q(y)g(y)`$, use the preceding nonsingleton estimate on each certified missed set with $`f=qg`$ rounded down. Integrate over the target, sum over failed sides and multiply by $`\mu^2 D_0`$. For the heading $`i=0`$ with both sides failed, include the level surplus. There is no requirement for a bad point in this calculation.

#### Refining the singleton estimates on both signs

For a parent configuration consisting of one point, replace the signed upper estimate
```math
 U=w\,\begin{cases}D^+&w\ge0,\\D^-&w<0\end{cases}
 \quad\text{by}\quad
 U_1=w_1\,\begin{cases}D_1^+&w_1\ge0,\\D_1^-&w_1<0.\end{cases}
```
The subscript denotes the finer triangle bounds. The refined area interval is intersected with the coarse one, and $`w_1\le w`$. Let $`b`$ be the rounded-down difference $`U-U_1`$, checked nonnegative. On a bad triangle, after integrating out the good points, the prior residual $`u=r-s`$ is now at most $`u-b`$. Our bound for a real coefficient $`z`$ multiplied by $`G(\{x\})\in[q,1]`$ is $`\phi_q(z)=z_+-q(-z)_+`$. Its resulting decrease is
```math
 \phi_q(u)-\phi_q(u-b)=a+q(b-a),\qquad a=\min(b,u_+).
```
Apply this to the additional improvement at mass $`\mu\,d\nu(x)`$, averaged over the fine subtriangles. The previous positive and negative integrals can be decomposed into this singleton mass and the remaining mass before rounding. In particular the lower rank weight $`e^{\mu l/M_0}`$ used for the negative rebate contains the constant term one. All subtractions being rounded down preserves the joint bound. On a good triangle only the singleton term in the good-only integral changes, by at least $`qb`$. This is the same formula with $`a=0`$. No two-point improvement is inferred from a singleton calculation.

Finally `neg` is the magnitude saved from the good-only configurations before this last singleton subtraction. The code subtracts the total singleton improvement from the other terms in `total`. The strict inequality "neg > total" proves negativity of the numerator in (4). All shape and history lists are finite, every margin is strict, and the denominator in (4) is at most one. Together with the seed tests, continuity of $`(1-p)^k`$ gives a common $`p>1/2`$ for all expansions.

## Finite computation

Use spacing one within the geometric calculations, so the connection radius is $`1000/786`$. A mesh of resolution $`n`$ has $`M=6n`$, and the cell in raw coordinates is
```math
 |Y|\le M,\qquad |X|\le\min(M/2,M-|Y|).
```
Subdivide every triangular sector from the center into $`n^2`$ equilateral triangles by dividing each sector side into $`n`$ equal parts and drawing the corresponding parallels. Edges have zero probability. In the rightward sector the centroid pairs are
```math
 (3(a+b)+2,\ 3(a-b)),\quad a,b\ge0,\quad a+b< n,
```
and the same pairs shifted by $`(2,0)`$ for $`a+b< n-1`$, with integer $`a,b`$. Rotate these six ways. Thus the array operation `rotate` is a cyclic shift by whole sectors. A shift by $`j`$ evaluates a forward mark in direction $`j`$.

In the program the child resolution is $`n=600`$, the parent resolution is $`m=100`$, and the singleton subtriangles have resolution $`m'=300`$. They are nested by divisibility. To locate a subtriangle inside its coarse sector use the coordinates
```math
 (u,v)=((X+Y)/(6r),(X-Y)/(6r)),\qquad r=m'/m.
```
Take the two floors $`a,b`$ and choose the second orientation if the fractional parts sum to more than one. This is the triangular grid with lines $`u,v,u+v`$ integral. Subcentroids never lie on the lines, and the code verifies equal multiplicities. In the ordering used by `points`, the first orientation index is $`(a+b)(a+b+1)/2+a`$, and the other orientation adds $`m(m+1)/2`$.

### Distance tests between triangles

For any centroid pair, reduce the connection radius by both circumradii for a guaranteed hit, and expand it by both for an outer mask. A pair strictly outside the latter is a guaranteed miss. At raw vertical separation $`h`$ and raw adjusted radius $`R`$ the greatest integer horizontal distance inside the disk is
```math
 \left\lfloor\sqrt{R^2-h^2/3}\right\rfloor.
```
All radii here admit all rows, checked in `extent`. This computes disk sums by row prefixes. Direction zero always has a nonnegative horizontal displacement into the right neighbor. In particular equality is counted as a hit for the inner mask and never as a guaranteed miss. An empty prefix uses a spare zero column, the first in singleton_setup and the last in the other two operators.

* For `operator` use the parent mesh and radius adjustment $`\pm4`$ in raw units. The exterior sum uses the same step function in the full sum and in the outer prefix. The rotation by a half-turn and back accounts for reversing source and query. For the fixed vertices in `shared`, only the target triangle needs a margin of 2.
* For `geometry` use parent units and reduce the radius by $`2+2m/n`$. Group child centroids into unit raw squares and use the farther horizontal and vertical edges before taking the integer reach. Thus a whole group included in the mandatory mask consists of guaranteed hits. Omitting some of these hits only discards a potential saving. Source triangles are sorted by their lower area bound. Only those with lower bound at most the current upper area endpoint can be feasible. The other rows are skipped.
* For `singleton_setup` use child units with exact subcentroid coordinates scaled by $`n/m'`$. The adjustments are $`\pm(2+2n/m')`$. This time the outer sum rounds up and the inner sum down. No grouped approximation is needed. Prefix indices are shifted up by one so that zero gives the empty prefix. The largest row offset and column fit signed 32 bits.

### Chord arithmetic for the area bounds

Let $`M`$ equal six times the resolution of the source grid. The physical coordinates in spacing units are $`(X/M,Y/(M\sqrt3))`$. The raw area is $`3M^2/2`$ and at height $`i`$ the target half-width is $`w=\min(M/2,M-|i|)`$. The target center lies at $`(M,0)`$. The horizontal chord width covered by a disk is

```math
 [h+w]_+-[h-w]_+,\qquad
 h=X-M+\sqrt{R^2-(i-Y)^2/3}.
```

In this formula $`R=M/d`$ except when explicitly shrinking or expanding a disk. All horizontal displacements into the neighbor are nonnegative. Each source triangle has vertices $`(X-2\sigma,Y),(X+\sigma,Y\pm3)`$ for centroid $`(X,Y)`$, with $`\sigma=1`$ when $`X\equiv2\pmod 3`$ and $`-1`$ otherwise. Its circumradius is $`2/M`$ in spacing units. This follows from the two orientations in the first sector and the rotation $`(X,Y)\mapsto((X-Y)/2,(3X+Y)/2)`$.

For an absolutely continuous function on one unit interval the signed trapezoid error is the integral of its derivative times a centered linear function of slope one, up to sign. For the piecewise smooth functions here this is bounded by $`1/8`$ times the oscillation of the derivative, since each half integrates to $`1/8`$ in absolute value. Adding errors costs at most one eighth of the total variation of the derivative on the piece considered. On a piece where $`w`$ is linear, $`h\pm w`$ is concave. The derivative of its positive part has variation at most $`4D`$ when its derivative before clipping has magnitude at most $`D`$, by allowing an entry jump, monotone decrease and exit jump.

For the whole-triangle bounds `areas` first shrink or expand $`R`$ by 2 raw units, rounded outwards at scale 1000. The adjusted radius is at least $`6M/5`$ for the resolutions used. Hence the arc slope in $`i`$ is at most 3 in magnitude. With $`D=4`$, two positive parts and three linear pieces give error at most 12 raw area units. Trapezoids use integer rows, with zero width at both end rows. The square root is rounded down for the inner disk, up for the outer, common to both parts since the difference is nondecreasing in reach. A sorted table of breakpoints with prefix sums merely evaluates each sum of positive parts at all abscissas. Divide by the full raw area, round outwards, and clip to $`[0,1]`$.

For the mean marks we use the true radius, $`R\ge5M/4`$. The arc slope has magnitude at most $`3/2`$ and its second derivative in source $`Y`$ has magnitude at most $`5/M`$ from
$`R^2/(3(R^2-(i-Y)^2/3)^{3/2})`$.
Take $`U`$ uniform in a source triangle and $`V`$ a random vertex with conditional probabilities the barycentric coordinates of $`U`$. Then $`\mathbb E[V\mid U]=U`$, $`V`$ is unconditionally uniform on the vertices and $`\mathrm{Var}(V_Y)=6`$. For the first positive part, convexity and the second derivative bound give a lower bound by the value at the centroid less $`(5/(2M))\mathrm{Var}(U_Y)`$. For the second, apply the same estimate to the conditional average over vertices about $`U`$. Its expected positive part at $`U`$ is at most the expected positive part at $`V`$ plus $`(5/(2M))\mathbb E\mathrm{Var}(V_Y\mid U)`$. Both estimates use the 1-Lipschitz property of the positive part. The combined loss per row is at most $`15/M`$ by total variance.

Each band of height $`H_b=2M/8`$ lies in a linear piece of $`w`$. With $`D=5/2`$, both trapezoid errors together cost at most $`20/8<3`$. `traps` returns twice the trapezoid sum in units of $`1/B_0`$ with $`B_0=128`$. The first positive part $`L`$ at the centroid uses a floor reach. Each second part $`T`$ at a vertex uses that floor plus one. Thus the integer lower mark is the positive part of

```math
 \left\lfloor\frac{Q(3L-\sum_{\text{vertices}}T-
 6B_0(3+\lceil15H_b/M\rceil))}{9B_0M^2}\right\rfloor .
```

All square roots in the program use integer square roots of the floored squared quantity, which preserves its floor root.

### Rounding directions and finite integer ranges

The following bounds apply to the fixed parameters of `run.py`. A probability is generally encoded in units of $`1/Q`$, $`Q=4,000,000`$. The value of $`\mu`$ in code is encoded at that same scale. The function `ceil` implements division rounded up, including for negative numerators. Other integer divisions round toward $`-\infty`$. All assertions are required.

**Exponentials.** At integer $`0\le t\le5Q`$, `init` brackets $`e^{-t/Q}`$ between $`\text{exp}[t]/Q`$ and $`(\text{exp}[t]+2)/Q`$. Use degree 38 at scale $`10^{11}`$. Horner division errors propagate by products $`x^i/i!`$, with $`x=t/Q`$. The total rounding and Taylor errors at that scale are below
```math
 \sum_{i=0}^{37}5^i/i!+10^{11}5^{39}/39!<149.
```
Thus subtracting 200 before the last floor gives a lower bound, with two final units more than sufficient for the upper. To see that intermediate products fit, the exact inner Horner tail at stage $`i\ge1`$ is the degree $`39-i`$ Taylor polynomial with coefficients $`(-1)^j(i-1)!/(i+j-1)!`$. For $`i>1`$ it is the average of the same degree Taylor polynomial for $`e^{-xu}`$ with density $`(i-1)(1-u)^{i-2}`$ on $`[0,1]`$, by integrating each monomial. For $`i=1`$ take $`u=1`$. At $`i\le5`$ the alternating Taylor remainder at degree at least 34 is below one unit of the working scale, so these tails have absolute value at most $`1+10^{-11}`$. At $`i>5`$ the alternating terms decrease from one. Inner rounding errors are bounded by the same sum as above. Thus each multiplication by $`t`$ is below $`2.01\cdot10^{18}`$ in magnitude. On $`0\le t\le 2\mu Q`$ the table is nonincreasing, as used in $`D_l^-\ge D_0`$. Indeed, before rounding, consecutive values at the working scale differ by at least $`10^{11}e^{-2\mu}/Q>25000/9`$ because $`e^\mu<3`$. This exceeds the combined 298 error, and subtracting a constant and flooring preserve the order. Reciprocal bounds use the opposite endpoint of the strictly positive bracket. In `plus` a reciprocal rounded down can fall one unit below $`Q`$ at zero. For the initial odds, the checked positive lower areas and $`\mu>1`$ make the argument of `plus` at least one. The upper Taylor bound $`e^{-1/Q}\le 1-1/Q+1/(2Q^2)`$ gives $`10^{11}e^{-1/Q}+149-200<10^{11}(1-1/Q)`$. Thus the table entry plus two is at most $`Q`$, giving nonnegative starting odds. All mass and singleton decompositions in the proof occur **before** rounding. They do not require a rounded exponential to dominate its constant term.

**Tangents.** Each exponential evaluated at a floored argument with the added two units is an upper approximation within $`3/Q`$ of its exact value at the unrounded argument, by the derivative bound. In the intercept use the upper `whole`, a lower `grad` minus three units and a rounded-down $`u_0`$ for the subtracted product. In the slope, round the prefix sum times $`H/B^k`$ down, then weight by the integer products summing to $`H^k`$. Before the final upward divisions the possible loss in the average is at most $`1/H`$ in integer units. Adding two units covers this. Every slope deduction and mandatory penalty rounds down. For the void probability subtracted in `objective` and `line`, use the upper negative exponential and round down the subtraction. Each threshold histogram and the tangent reference counts have denominator $`NH^k`$, with $`N=6n^2`$. The constants for single, adjacent, separated and triple directions are respectively
```math
 (B,H)=(400,256),(960,128),(140,128),(68,64).
```
The rounded mark is checked strictly below $`BH`$. A lower bin plus one is allowed to be $`B`$. All base indices and individual rounding weights fit signed 32 bits because $`(B+1)^k`$ and $`H^{k+1}`$ are below $`2^{31}`$. Prefix sums and products with the exponential table use signed 64 bits. The largest $`NH^k\cdot 4064055`$ is below $`2.4\cdot10^{18}`$. Averaging the gradient prefixes gives products bounded by $`(Q+2)H^{k+1}`$ after the division by $`B^k`$. There are at most $`68^3`$ thresholds.

**Geometry and band sums.** There are 2,160,000 child triangles and 60,000 parent triangles. The fine singleton count is 540,000. A prefix of a score array is at most $`N(Q+100)`$. Row-column offsets in the masks fit 32 bits. The cached unsigned 16-bit columns in `geometry` are at most $`6m=600`$, and the code checks both index bounds. In `areas`, $`M\le1800`$, scale 1000 and the nonnegative clipped width is at most $`M`$ in each of $`2M+1`$ rows before scaling. The product by $`2Q`$ including the error allowance is below $`7\cdot10^{16}`$. The band tables have $`M=3600`$, scale 128, at most $`M/4+1`$ rows in a band, and each positive part is below $`3M`$ before scaling. The numerator before dividing by $`9\cdot128 M^2`$ is below $`5\cdot10^{16}`$ in absolute value. Normalized marks fit signed 32 bits. Square roots and their scaled radicands use Python integers.

For the rounded polynomial in `strip_gain`, monotonicity makes $`p=q=1`$ the worst case. At the larger mean 4066205/Q, the five upper coefficient integers are $`2066753,700321,177979,36185,6131`$. Multiplying each by $`r+1`$ and summing gives $`7164096`$. Consequently the two cumulative sums before the division by $`Q`$ in `part` are bounded by
```math
 7164096\cdot62500\cdot4Q=7164096000000000000<2^{63}-1 .
```
The last factor uses the checked bound on the sum of cut weights, and $`62500=Q/64`$. The ceiling addition fits too. After division by $`Q`$, adding eight such bounds and multiplying by 64 still gives less than $`10^{15}`$. After the next division, summing at most nine pairs and multiplying by the encoded mean stays below $`10^{16}`$.

**Messages and parent sums.** For the fixed $`\mu<1.017`$, $`e^\mu<3`$. The full-range exponential tail weights of the exterior bins telescope to less than $`3Q`$ including rounding. The insertion and interior estimates are below $`4Q`$ each, so even their weighted products are bounded by $`12Q^2`$. The odds are capped at $`64Q`$. Vertex overlap projections use weights of total at most eight, hence squared numerators at most $`64Q^2`$. Products with pointwise bounds use signed 64-bit arrays, with divisions between successive multiplications.

In `test` use the extra factor $`S=250`$, so credits, residuals, singleton benefits and the missed-area terms have scale $`QS=10^9`$. The final positive and negative totals have scale $`Q^2S`$. Both $`|w|`$ and $`|w_1|`$ are bounded by $`Q/10`$ in integer units. The good-point sums before the first division are bounded by $`48600(Q/10)5Q<6\cdot10^{17}`$. The maximum of a positive residual is below $`2\cdot 10^8`$ and its successive differences in `aggregate` telescope to that maximum, giving a dot product below $`2\cdot10^8\cdot3Q`$. Negative residual magnitudes are below $`2\cdot10^9`$, and the credit and pre-tangent first moment are checked below $`10^9`$. The tangent has slope argument at most $`Q`$ and its undivided product is below $`3Q\cdot2\cdot10^9`$. For the surplus use $`X,Y\le1.017`$, encoded at scale $`Q`$, so $`X^2+XY+Y^2`$ in product units is below $`4Q^2`$. All sums over the fine singleton mesh are taken after dividing the products back to scale $`QS`$. Other spatial sums on these meshes of scores at scale $`QS`$ stay below $`10^{16}`$. The code converts to Python integers before further scaling of aggregate means.

**Additional integer bounds.** For the fresh update the two numerator factors are at most $`Q`$ each. In the signed correction the bracket before multiplication by the area saving is at most $`2Q S`$ from the residual and credit bounds. Multiplying by the saving and then the rank weight with an intervening division costs less than $`6Q^2 S`$. Side terms before division fit in $`Q^2`$. For the mixed term the bad mass and average mark integrals are at most one, and the truncated series at $`a\le1.017`$ is below one. The good marks have magnitude at most $`1/10`$. Their integral through five points divided by $`\mu`$ is at most $`(e^\mu-1)/(10\mu)<1/5`$, also bounding the rounded-down sum with its level surplus. Every array product in the shared-target calculation is therefore below $`Q^2 S`$. The spatial average converts its sum to a Python integer. All new deductions use lower bounds with nonnegative factors.

## Reproduction

Run the included run.py using Python 3.12 and NumPy 2.2.6 with assertions enabled. The certificate requires each of the four full-cell checks and all twelve history tests in every orientation to pass. The program prints the minimum slack for each pattern in billionths of the unnormalized signed integral. The slack measures the strictness of these finite tests. It does not estimate the distance to criticality.

## Reproduction of this version

With Python 3.14 and NumPy 2.5.5 on Apple arm64, one thread: 267 s in total, peak memory footprint reported by macOS 1.87 GB (macOS counts freed pages lazily; the program of PR 308237 showed 1.37 GB in the same measurement and 240 s). The output is `{"interval": ["3849/5000", "1899/1000"]}`. The format check and the claim comparison of the repository pass.
