# Critical intensity of the planar Gilbert graph: the upper test with smaller hexagons

For connection distance one I obtain

$$
             \frac{862}{1000}\leq \lambda_c\leq\frac{49}{25}=1.96 .
$$

## 0. What this contribution changes

This is the certificate of [mrcoven94, PR 278732](https://github.com/lefttosolve2/open-math-agents/pull/278732)
(Apache-2.0, like the repository), unchanged except for four constants of its upper test:

* hexagon spacing $d=77/100$ instead of $17/20$;
* Poisson mean per cell $\mu=1006392/10^6$ instead of $1238870/10^6$;
* tested intensity $b=49/25$ instead of $99/50$;
* parent mesh $m=120$ instead of $84$ (child mesh $n=560$ as before).

The relation $b\sqrt3\,d^2/2>\mu$ and the diameter condition $2d/\sqrt3<1$ are checked in `upper` exactly as
before, and the seed argument needs only $d<1$. Everything else (the lower test, the meshes, the grids $B,H$,
the 18 tangent intervals and all rounding rules) is the code of PR 278732. The integer-range bounds of the audit
in section 3 depend on $\mu$ only through upper bounds that shrink with $\mu$, and on $d$ only through the reach
used in `areas` and `geometry`, whose strip sums are bounded by the hexagon area independently of $d$; every
assertion of the program passes.

Why the spacing: the four margins of the upper test are not monotone in $d$. At $b=99/50$ the smallest of them
(in billionths, as printed by the program) is 5,911 at $d=0.85$ (PR 278732), 13,155 at $0.82$, 19,594 at
$0.80$ and 32,864 at $0.76$, while at $0.72$ the singleton pattern already fails. With $d=0.77$ and the
original parent mesh the program passes at $b=1.961$ (adjacent-pair margin 360) and fails at $1.96$; with
$d=0.76$ it passes at $1.965$ and fails at $1.962$, and with $d=0.775$ it fails at $1.96$. At $d=0.77$ the
parent mesh matters: with $m=120$ the program passes at $b=49/25$, with margins 39,820, 1,489, 75,326 and
24,385 for the singleton, adjacent pair, separated pair and triple patterns. (At $d=0.85$, grids $B$ times 1.5,
$m=120$, 36 tangent intervals and more score quantiles each moved the critical margin by less than 300
billionths.)

The lower test is the one of PR 278732 at $862/1000$, unchanged (here: iteration 5, minimum slack 5; at
$866/1000$ it finds no strict supersolution). A larger lower endpoint, $441/500$, is claimed with a different
argument in [Ajaypal260's PR 283349](https://github.com/lefttosolve2/open-math-agents/pull/283349). This
contribution improves only the upper endpoint, from $99/50$ to $49/25$, the smallest upper endpoint among the
open pull requests when this was written.

`python3 -I run.py` printed `{"interval": ["431/500", "49/25"]}` in 169 s on an Apple M-series machine with
NumPy 2.5 and mpmath 1.3 (one thread), with 1.31 GB maximum resident memory there. The first version of this
pull request ($b=981/500$, $m=84$) ran in 83 s there and in 167 s in the sandbox. The upper test is integer
arithmetic only, so its margins do not depend on the machine.

The rest of this file is the README of PR 278732 with the upper-test numbers above updated (spacing, mean,
parent mesh and the parent triangle count, and the link radius $1000/770$ in spacing units). The arguments, the audit and the wording are
mrcoven94's.

## Original description (PR 278732), updated numbers

Here intensity is per unit of Euclidean area. The extra point at the origin is included in both arguments. All numerical inequalities used below are checked by `python -I run.py` in the specified Python 3.12 environment. No tables or random samples are inputs. The last stdout line is the claim. Progress and the memory high-water mark go to stderr.

The two tests are quite different. The lower test counts paths and pays for discarding distant history. The upper test compares an exploration to independent sites. It only compares the probability of reaching at least one of a specified set of neighbors. This weaker comparison lets the calculation keep the entire random configuration of a cell.

## 1. Lower test

Write $D_x$ for the closed unit disk centered at $x$. In this section let $\lambda=862/1000$ and define

$$
 e(t)=\int_0^1\exp(-ut)\,du,\qquad h(t)=e(t)-\exp(-t).
$$

In particular $e(0)=1$. All integration over planar points in this section uses ordinary area.

### Path weights

Independently mark Poisson points uniformly on $[0,1]$. Almost surely every bounded disk contains finitely many points and no two marks coincide. In an infinite component there are points at every graph distance $n$ from the root, by local finiteness. For one such endpoint choose a shortest path minimizing the sum of the marks. There are only finitely many candidate paths. The sequence $x_0=0,\ldots,x_n$ has edges of length at most one and every nonconsecutive pair has distance greater than one.

For each triple $A=x_j,B=x_{j+1},C=x_{j+2}$ put

$$
 U_j=(D_A\cap D_C)\setminus\bigcup_{i<j}D_{x_i}.
$$

There is no extra point in $U_j$ marked below the mark of $B$. Such a point could replace $B$ and lower the sum. These regions are pairwise disjoint because each is allocated to the first disk covering its points. Thus, after inserting a proposed path, the probability of these restrictions on the remaining process, averaged over inserted marks, is exactly $\prod_j e(\lambda |U_j|)$. We can ignore any further restrictions.

It follows that the probability of reaching distance $n$ is at most the integral over all chordless paths, with measure $\prod_{i=1}^n\lambda\,dx_i$ and this product of weights. Indeed the integral counts expected ordered witnesses. In a disk of radius $n+2$ condition on its Poisson count $m$. Points and marks are iid there and there are $m!/(m-n)!$ ordered choices. In the Poisson sum the factorial cancels, leaving $\lambda^n$ times the spatial integrals and an independent Poisson process for the remaining $m-n$ points. The void formula follows by independent thinning in disjoint sets. This also explains why the argument does not assume independence of overlapping lenses.

### Two inequalities with only three points of memory

For a triple $Z,A,B$ use the state $(a,\alpha,b)$ with $a=|A-Z|$, $b=|B-A|$ and unsigned angle $\alpha$ between $A-Z$ and $B-A$. Write $v(Z,A,B)$ for a positive bounded function of this state, with strictly positive infimum. Zero step lengths are null sets. Put $V_*=\sup v$ or any upper bound on it, and $c=9/20$. Let

$$
 L=D_A\cap D_C\setminus D_Z,\qquad
 K(Z,A,C)=
 \begin{cases}
 c & C\in D_Z,\\
 e(\lambda|L|)& C\notin D_Z .
 \end{cases}
$$

The verifier constructs one finite step function and checks, uniformly with some $\rho<1$,

$$
 \lambda\int_{D_B\setminus D_A} K(Z,A,C)v(A,B,C)\,dC
 \leq \rho\,v(Z,A,B), \tag{1}
$$

$$
 \lambda V_*\int_{D_B\setminus D_A}
 \sup_{0\le t\le\lambda|D_A\cap D_C|} h(t)\,dC
 \leq \rho\,c\,v(Z,A,B). \tag{2}
$$

Here is why these suffice. Form an enlarged path integral $J_n$ for $n\ge2$ by requiring the prefix through $x_{n-1}$ to be chordless with all its original weights. Require the last vertex only to be adjacent to its predecessor and outside the disk of its second predecessor. Give the final triple its original weight if there is no older chord, and weight $c$ otherwise. Multiply by $v$ of the final triple. The original integral is bounded by $J_n/\inf v$.

To compare $J_{n+1}$ and $J_n$, fix a chordless prefix ending in $Z,A$ and let $H$ be the union of the disks strictly before $Z$. In $J_{n+1}$, the penultimate $B$ ranges over $D_A\setminus(D_Z\cup H)$ and carries its original factor $f(B)\le1$. The final $C$ lies in $D_B\setminus D_A$. If $C\in D_Z$, its factor equals $K$. Otherwise it is at most $e(\lambda|L\setminus H|)$, including when an older chord forces the factor $c$. Indeed the largest unit lens for center separation at least one has area $2\pi/3-\sqrt3/2$ by subtracting the two central triangles from their sectors. Its product with $\lambda$ is below $11/10$ (use $\sqrt3>17/10$ and $\pi<3141593/10^6$), and $e(11/10)>c$.

Replacing the last factor by $K$ gives a contribution bounded by (1) times the preceding weights. For the excess, fix $C\notin D_A\cup D_Z$ and integrate first in $B$. Its domain is exactly $L\setminus H$. Write $t=\lambda|L\setminus H|$, $x=\lambda|L|$. Bounding $f$ by one and $v$ by $V_*$ costs at most

$$
 V_*t(e(t)-e(x))\le V_*(x-t)h(x).
$$

This is the tangent inequality for the concave function $t e(t)=1-\exp(-t)$ at $x$. Now $x-t$ is the $\lambda\,dB$ mass of the missing points $B\in L\cap H$. Interchange the integrals again. For each missing $B$, (2) pays for the excess from its terminal weight $c\,v(Z,A,B)$ in $J_n$. Thus $J_{n+1}\le\rho J_n$. Finiteness of $J_2$ and geometric decay exclude an infinite component from the root. Coupling intensities by independent thinning gives the lower endpoint.

### Discretization of (1) and (2)

`lower` uses equal bins on $[0,1]$ and $[0,\pi]$. The state has $48,96,480$ bins for $a,\alpha,b$. Relative to $B-A$ integrate $C-B$ by its radius $s$ and the two signs of its angle $\theta$. There are $N=480$ radial and $L_0=576$ angular bins per sign, with area $\pi(2i+1)/(2N^2L_0)$ for zero-based radial index $i$. The next state is $(b,\theta,s)$, aligned exactly with those grids.

For clarity the following describes the intermediate bins and their rounding margins. $Q=10^6$. Angles in the geometry tables use units $\pi/T$, $T=96\cdot256$. `grid` checks the error of each integer trigonometric value scaled by $Q$ is at most one, using `mpmath.iv`. It also checks the bounds on $\pi$ used for areas.

* Set $r=|C-A|$ and $\phi=|\arg(C-A)|$ taking $B-A$ as the positive axis. Only $r>1$ matters. There $r^2=b^2+s^2+2bs\cos\theta$ increases in both lengths, since $2b(b+s\cos\theta)=r^2+b^2-s^2>0$ and likewise for $s$. Consequently the upper corner works even for bins intersecting the boundary. `bins` discards only boxes whose upper bound is at most one. It bins the upper radius on $[1,2]$ in $D=192$ pieces by comparing squared integers with downward rounded cuts. In radius bin $j$, $r\le1+(j+1)/D$. A lower bound is $1+j/D-2\,{\tt de}/Q-1/D$, clipped to one. Indeed moving from the upper corner costs at most $2/N+\pi/L_0$ by the triangle inequality, the cosine allowance changes the squared radius by at most $4/Q$, and the cut rounding costs at most $1/(QN^2)$. `de` includes eight extra units. This explains the earlier radius index in `tax`.
* The midpoint estimate for $\phi$ is binned in units of $\pi/96$ using tangent cuts. The final sentinel 1000 caps a nearly vertical ratio in the extra bin starting at $\pi/2$. For a contributing point the true horizontal coordinate is positive since $r>1\ge s$. Changing the lengths to midpoints moves the vector by at most $1/N$, hence changes its angle by at most $\arcsin(1/N)\le1.01/N$. For the change in $\theta$ we start with a budget of $\pi/(2L_0)$ in radians. The angular derivative has magnitude at most $s/r$ with the new lengths and the radius stays above $1-1/N-\pi/(2L_0)$. Even using $1/(1-1/N-\pi/(2L_0))$ for that derivative, the additional angular error is below $0.000020$. The rounded sine and cosine perturb the vector by at most $2/Q$. Clipping the horizontal component to a tiny positive value can only reduce an overshoot past vertical, up to $1/Q$. The integer ratio and tangent cuts cost at most $2/Q$ in angle by the Lipschitz bound for arctangent. The two extra units in `err` cover these errors.
* The angle $\beta$ between $A-Z$ and $C-A$ is the folded sum or difference of $\alpha,\phi$. Folding is 1-Lipschitz. The code takes both signs, expands the midpoint by two half bins plus `err`, and rounds the upper angle outward to a multiple of 64 units. It uses $c$ only if $a^2+r^2+2ar\cos\beta\le1$ throughout, tested at both endpoints of $a$ by convexity, upper $r$ by monotonicity and lower $\beta$. Otherwise it uses the lens estimate below.

`kernel` slices $D_A$ into 288 radial intervals. At radius $u$ the disk at distance $r$ covers a half-angle $\arccos((r^2+u^2-1)/(2ru))$, with the argument clipped to $[-1,1]$. The lower bound for this half-angle uses the upper $r$ and both endpoints of $u$, since the cosine argument increases with $r\ge1$ and is convex in $u$. At zero radius the lower bound is zero. For $D_Z$, use the lower $a,u$ for an upper half-angle, since each argument increases for $a,u\le1$. Zero lower endpoints allow the whole circle. `arc` brackets inverse cosine by binary search on the cosine grid, allowing for the unit trigonometric error and integer division. For the full lens upper bound in (2), use lower $r$, lower numerator and upper denominator in the cosine argument.

If the first arc has half-width $p$ and the complement of the second has half-width $q$, their centers are separated by $\beta$. Their common angular length is

$$
 [\min(2p,2q,p+q-\beta)]_+ + [p+q+\beta-2\pi]_+ .
$$

This follows by intersecting intervals with the two nearest translates around the circle. It is nonincreasing in $\beta$ (when the second term grows the first decreases equally). Multiplying by the radial weights gives a lower bound on $|L|$. The decreasing $e$ then gives an upper bound on $K$.

`tables` evaluates the degree 18 Taylor polynomial of $e$ on $i/10000$ up to 2, using the nested factorial denominators at scale $10^{11}$. The remainder is at most $2^{19}/20!$. Each division contributes less than one unit propagated by the successive factors $2/(i+1)$, totaling less than 5 units. The ten-unit allowance also covers the conversion to $1-te(t)$ (the propagated sum for $e$ is at most $(\exp(2)-1)/2<4$). The extra 101 millionths in the running maximum for $h$ cover a grid interval, since $e$ decreases and $\exp(-t)$ decreases by at most $1/10000$ there.

The grouped integer matrix product sums the two signs for (1). The separate floor uses $V_*=32004$ in (2). Normalization and iteration only find candidates. Acceptance requires both rounded upper bounds strictly below the same positive vector entry in every state. The maximum of the finitely many ratios supplies $\rho$.

## 2. Upper test

Tile by regular Voronoi hexagons of a triangular lattice with spacing $d=77/100$. Each has diameter $2d/\sqrt3<1$, so all points of a cell form a clique. Ignore links between nonneighboring cells. Write $\nu$ for area normalized to mass one on each cell. Use independent Poisson processes with mean $\mu=1006392/10^6$ per cell. The tested intensity $b$ has $b\sqrt3\,d^2/2>\mu$, checked by squaring. We can work with these smaller processes by thinning.

### Why it suffices to bound joint failures

Start with the origin cell as a seed. With positive probability it contains enough points to connect to every possible point of each neighboring cell. In fact translating a neighbor to the seed moves each point by $d<1$. Take a finite net of interior seed locations of covering radius less than $1-d$ and require points in sufficiently small disjoint open balls there. They connect to the added origin. Condition only on this seed event.

In a finite lattice ball of radius $n$, test all six neighbors of the seed for nonemptiness. Queue the successes. Pop queued cells in a fixed order, testing all their previously untested neighbors in the ball, adding a neighbor exactly when the two configurations have some pair within unit distance. A failure is permanently discarded. Stop at the outer layer or when the queue empties. The history used in the proof records only test results and identities, never point locations. Every nonseed cell being expanded has at most three fresh directions, the incoming heading and its two turns by $60^\circ$. Its parent already tested or knew the other three neighbors.

We prove that for some uniform $p>1/2$, given any such history with positive probability, for each nonempty subset of $k$ fresh neighbors the chance that all $k$ fail is at most $(1-p)^k$. This suffices without any assumption on the joint probabilities of simultaneous successes. To see this, compare using the actual rule for the first $j$ expansions followed by iid site tests of parameter $p$, versus switching one expansion earlier. Conditional on the shared history, fix all ideal future sites except those about to be tested. Reaching the outer layer is then either constant or the event that at least one of a fixed subset of the current tests succeeds. Indeed every current success is itself a source in the queue. On a successful route using several such sources, keep the suffix from the last source. The suffix uses only fixed open sites, or has length zero. The same argument applies to the existing queue. Thus one more real expansion cannot decrease success probability. This comparison terminates after at most the size of the ball. The seed tests are independent with probability $1-e^{-\mu}>1/2$.

For iid triangular site percolation every $p>1/2$ gives positive probability that the origin belongs to an infinite cluster, by [Bollobás and Riordan, Sharp thresholds and percolation in the plane, Theorem 14](https://arxiv.org/pdf/math/0412510). Taking the ideal seed open only increases this probability. Consequently the actual Gilbert cluster reaches arbitrarily distant layers with positive probability, by the decreasing events that the cluster reaches outside successive balls. This implies the upper bound.

### The distribution that must be bounded

Use a frame where the edge from parent cell $P$ to the current cell $Y$ points right. Letters for cells also denote their configurations when clear. For direction $j$ in multiples of $60^\circ$ write $A_j(P)$ for the region of its neighbor within unit distance of some point of $P$, $a_j(x)=\nu(A_j(\{x\}))$ and $A=A_0(P)$. For the current subset $J\subseteq\{-1,0,1\}$ let

$$
 F_J(Y)=\exp\left(-\mu\sum_{j\in J}\nu(A_j(Y))\right),\quad
 W_J(A)=\mathbb E_Y[{\bf1}_{Y\cap A\ne\varnothing}(F_J(Y)-2^{-|J|})].
$$

Here $Y$ is fresh in the expectation. Before expanding it, its only constraint is that it was reached. The failure probability given $Y$ is $F_J(Y)$ by independent voids in fresh cells. First we find a function $w(x)$ such that

$$
 W_J(A_0(P))\le \min_{x\in P} w(x)\quad(P\ne\varnothing). \tag{3}
$$

Then we average over $P$ with its history. If the parent is the seed, we instead check $W_J(\text{whole cell})<0$.

The history constraints form a tree of successful tests with failed leaves, because each fresh site is tested once. In particular there is no edge constraint for a pair merely because they are adjacent. Integrate out the failed leaves. For the other fresh directions at the time $P$ was expanded, let $E$ be those that failed and put

$$
 D(P)=\exp\left(-\mu\sum_{j\in E}\nu(A_j(P))\right),\qquad D_*=\exp(-\mu |E|).
$$

All successful edges incident on $P$, except the one to $Y$, give factors whose product is denoted by $G(P)$. To obtain each factor, cut its edge, integrate that side of the tree under its own constraints including nonemptiness of the endpoint, normalize to probability one, then take the probability that this endpoint connects to $P$. This factor is increasing in $P$ and at most one. At the seed connection the factor is one for nonempty $P$. This factorization follows directly by independence of the separated components before imposing the cut edges.

Thus the signed difference of the conditional probability from $2^{-|J|}$ is

$$
 \frac{\mathbb E_P[D(P)G(P)W_J(A_0(P))]}
 {\mathbb E_P[D(P)G(P)(1-\exp(-\mu\nu(A_0(P))))]} . \tag{4}
$$

The denominator lies in $(0,1]$. Empty $P$ contributes zero. If the incoming heading at $P$ is $i\in\{-1,0,1\}$, the two potential side directions are $\{i-1,i,i+1\}\setminus\{0\}$. The code tries every subset $E$ of failures there. For a lower bound on $G$ it treats every remaining side direction as a success, which can only lower the bound when a direction was already tested.

### Obtaining (3) by threshold integration

For each $j$ take an upper step approximation $f_j(y)\ge e^{-\mu a_j(y)}$ on equal-area triangles of the current cell. Then $F_J(Y)\le\prod_j\min_{y\in Y} f_j(y)$, with empty minimum one. The program first rounds up further to multiples of $1/(BH)$. To compress the calculation, consider independently rounding each value at each point and direction to one of the two adjacent multiples of $1/B$, preserving its mean. The code sums the distribution exactly. No random draws occur.

The possible downward bias of a directional minimum is bounded by the number of pairs in the same base bin times $1/(4B)$. Indeed choose a point minimizing the unrounded value. Only competitors in its bin can improve on its rounded value. The expected positive difference against one competitor is $u(1-v)/B\le1/(4B)$ for fractional parts $u\le v$. The loss of a product of these numbers in $[0,1]$ is at most the sum of the losses in expectation, by independence across directions. Even with the hit indicator we may charge all pairs. For bin masses $p_l$ the expected number is $\mu^2\sum_l p_l^2/2$, by the Poisson factorial moment. This gives `correction`.

Average uniformly over threshold vectors with coordinates in $\{1/B,\ldots,1\}$. For a given vector let $H(y)$ be the probability the rounded values at $y$ meet all thresholds, $s=\int H\,d\nu$ and $u=\int_A H\,d\nu$. The product of minima is the proportion of thresholds met by every point. Independent marking splits the process into passing and failing points. The contribution with a hit in $A$ is therefore

$$
 e^{-\mu(1-s)}-e^{-\mu(1-s+u)} .
$$

For any reference $u_0$ the tangent in $u$ is an upper bound by concavity. With $g=e^{-\mu(1-s+u_0)}$ its intercept is $e^{-\mu(1-s)}-g-\mu g u_0$ and slope $\mu g$. Denote the averaged intercept by $C$ and the averaged $\mu gH(y)$ by $S(y)$. With $t=\nu(A)$ we get

$$
 W_J(A)\le C+\text{correction}+\int_A S\,d\nu-2^{-k}(1-e^{-\mu t}).
$$

`hist` obtains $s$ and $u_0$ by reverse cumulative sums over the rounded values. The reference is the integral of $H$ on a chosen set of triangles ranked by product of failure bounds. Any ranking is valid. A forward cumulative sum of $g$ over thresholds, averaged over the $2^k$ rounding outcomes, gives the score $S$.

For any $x\in P$ we know $A\supseteq A_0(\{x\})$. For any scalar $v$ and any certified subregion $R_x$ of this mandatory part,

$$
 \int_A S\,d\nu \le vt + \int (S-v)_+\,d\nu - \int_{R_x}(v-S)_+\,d\nu.
$$

Use the upper score throughout. The remaining dependence on $t$ is convex, so it suffices to check interval endpoints. `W` uses 18 intervals on $[0,1]$, intersected with $t\ge a_0(x)$ using the computed lower bound on that area. It takes the best of several score quantiles for $v$ on each interval, then the maximum over feasible intervals. The last interval also handles a full cell. The four calculations are singleton, adjacent pair, separated pair and triple. For singletons and separated pairs $R_x$ is empty. The singleton bound is independent of heading by rotation. Reflection in the incoming axis exchanges the two adjacent pairs, and all parent orientations are tested.

### Lower bounds on the factors in G

Here is the insertion argument used in `messages`. In the component on the far side of a successful edge the endpoint configuration $Z$ has density proportional to a nonnegative increasing function times its own failed-leaf factor, relative to fresh Poisson law. This follows by cutting all remaining successful edges at $Z$ as above, and includes the nonempty requirement. For a singleton $x$ in $P$ let $R$ be the endpoint region connecting to $x$, of normalized area $a$. Condition on a nonempty configuration outside $R$ contributing to the event of no hit. Adding points in $R$ cannot decrease the increasing function. For a list $L$ containing all actual failure directions at $Z$, the ratio of new to old failure factors is at least

$$
 r=\exp\left[-\mu\left(|L|-\min_z\sum_{j\in L} a_j(z)\right)\right],
$$

since the original configuration already covers at least those singleton areas. For insertion of just one point $y$ the ratio is also at least $e^{-\mu\sum_{j\in L}a_j(y)}$ by the union bound on added area. Summing the Poisson series inside $R$, the hit to miss odds are at least

$$
 r(e^{\mu a}-1)+\mu\int_R (e^{-\mu\sum_{j\in L}a_j(y)}-r)_+\,d\nu(y). \tag{5}
$$

The argument compares unnormalized integrals with the same outside configuration. An outside configuration of zero miss weight needs no estimate. Convert odds $z$ to $z/(1+z)$.

For the incoming factor, in the frame of the edge to $P$, the other failures can occur in $\{-1,1\},\{1,2\}$ or $\{-1,-2\}$ or subsets thereof. Take the minimum of (5) over these three lists. For any side success use all three forward directions at the far endpoint and omit the integral. These give `h` and `t` in `messages`. Rotating to the correct axes and multiplying gives $q(x)\le G(\{x\})$. This step accounts even for already expanded siblings and long histories of earlier failures.

### Averaging the signed bound over the parent

This section derives `test`. Remove the common factor $e^{-\mu}$ in the parent Poisson integral. Thus the integral over configurations in a region of mass $s$ has total mass $e^{\mu s}$, including the empty term of mass one. Denote this unnormalized integral by $\int dM$. It factors over disjoint regions. Call parent triangles good when $w<0$ and bad otherwise. Put $g=(-w)_+$, and define the credit

$$
 C_g=\int_{\varnothing\ne T\ {\rm good}}\max_{x\in T}g(x)\,dM(T).
$$

Write $m_0$ for the number of parent triangles. Order the good triangles by increasing $g$, with ties resolved by index, starting at zero. Configurations with highest occupied rank $l$ have mass
$e^{\mu l/m_0}(e^{\mu/m_0}-1)\ge(\mu/m_0)e^{\mu l/m_0}$. This gives the lower sum `credit`.

First consider a fixed nonempty bad configuration $B_0$. For the term with no good points, (3) bounds the contribution by $G(B_0)\min_{x\in B_0} w(x) D(\{x\})$, since the failure factor decreases as points are added. For nonempty good configurations $T$, the contribution is at most $-G(B_0)D_*\max_T g$, by monotonicity of $G$. So an upper bound after integrating out the good points is the minimum over the bad configuration of

$$
 r_+(x)=[w(x)D(\{x\})-D_* C_g]_+ .
$$

Indeed $0\le G(B_0)\le1$. Use an upper step approximation, setting it to zero on good triangles. For its positive entries $r_1\le\cdots\le r_m$, set $r_0=0$. The integral of the minimum over nonempty bad configurations is bounded above by

$$
 \sum_{j=1}^m (r_j-r_{j-1})\left(e^{\mu(m-j+1)/m_0}-1\right).
$$

This is `aggregate`, obtained by integrating the threshold indicator. Configurations containing a zero make no contribution.

For exactly one bad point $x$ we can improve on $D_*$. For each failed side $j$ and target location $z$ let $U_j(z)$ be the good points unable to connect to $z$. Put $m_j(z)=\nu(U_j(z))$ and $b_j(z)=\int_{U_j(z)}g\,d\nu$. For a nonempty good configuration of $l$ points the maximum is at least their average. Hence its integral restricted to configurations missing $z$ is at least

$$
 \sum_{l\ge1}\frac{\mu^l}{l!}b_j(z)m_j(z)^{l-1}
 \ \ge\ \mu b_j(z)(1+\mu m_j(z)/2+\mu^2m_j(z)^2/6).
$$

Write $u(T)$ for $\mu$ times the sum over failed sides of the uncovered area left by $\{x\}\cup T$. Then $D(\{x\}\cup T)=D_* e^{u(T)}$. Integrating the preceding bound in $z$ over targets also missed by $x$, multiplying by $\mu$ and summing over sides gives a lower bound $A$ for $\int \max_T g\,u(T)\,dM(T)$. This is exactly the two applications of `outside` in `bonus` and the two factors of $\mu$ in `add`.

For precision about rounding, let $C$ be the computed lower bound on $C_g$ and $M_*\ge\max(C,A)$ the common denominator parameter used on this side pattern. Using $e^u\ge1+u+u^2/2$ and $u^2/2\ge t u-t^2/2$ at $t=A/M_*\le1$, we get

$$
 \int \max_T g\, e^{u(T)} dM(T)\ge
 (1-t^2/2)C+(1+t)A\ge C+A+A^2/(2M_*).
$$

Thus for the singleton term we can subtract the smaller of the positive residual and $D_*(A+A^2/(2M_*))$. This subtraction applies with mass $\mu\,d\nu(x)$ and uses only lower bounds. The truncation at the residual is needed because the factor $G$ may be small.

Finally, configurations with good points only contribute negatively. With highest rank $l$ we have $G\ge q_l$ and $D\ge D_*$. For the singleton subterm of mass $\mu/m_0$ we can use the stronger bound $D\ge D_l^-$, the lower singleton estimate. Thus the magnitude saved is at least

$$
 \frac{\mu}{m_0}\sum_l g_l q_l
 \left[e^{\mu l/m_0}D_*+D_l^- -D_*\right].
$$

This is `neg`. The strict check `neg > total` proves negativity in (4). It is uniform over histories because all bounds use just the finite patterns above. The seed and full-cell inequalities are also strict. There are finitely many strictly positive margins, and the denominator of (4) is at most one. By continuity of $(1-p)^k$ we can therefore use a single $p>1/2$ for all tests, completing the proof.

## 3. Implementation details and audit of rounding

All array reductions used as evidence are integer operations. The only transcendental library calls are the interval checks in the lower calculation. The reporting of process memory plays no role in the claim.

### Hexagon geometry

Use spacing one as the length unit within `upper`, so the link radius is $1000/770$. In coordinates $(X/M,Y/(M\sqrt3))$ the hexagon is
$|Y|\le M,\ |X|\le\min(M/2,M-|Y|)$. Its area in $(X,Y)$ coordinates is $3M^2/2$. For a mesh parameter $n$ take $M=6n$. Subdivide each of the six equilateral triangles from the center into $n^2$ congruent triangles. The first sector has vertices $0,(3n,3n),(3n,-3n)$ in these coordinates. The centroids are obtained from barycentric grid indices $j,k$ with offsets $(1/3,1/3)$ or $(2/3,2/3)$, giving the two lists in `points`. Rotation sends $(X,Y)$ to $((X-Y)/2,(3X+Y)/2)$. Each triangle has circumradius $2/M$ in spacing units. The code uses $n=560$ for the current cell and $n=120$ for the parent and message calculations (84 in PR 278732).

`areas` shrinks or expands the link radius by at least $2/M$ to account for the source triangle. For each unit horizontal strip of the target hexagon it bounds the width by the smaller or larger endpoint width, and uses the farther or nearer vertical distance from the source centroid. In these scaled coordinates the horizontal reach at vertical difference $h$ is $\sqrt{R^2-h^2/3}$ when real. The code uses integer square roots in hundredths of a coordinate unit. The point in the right neighbor has nonnegative horizontal displacement, so a strip of half-width $w$ and rightward reach $r$ contributes

$$
 [X-M+r+w]_+ - [X-M+r-w]_+ .
$$

Zero reach contributes zero. Sorting the breakpoints and using prefix sums merely evaluates this piecewise linear expression at many $X$ at once. Strip area is divided by $3M^2/2$ with outward rounding and capped at one.

`operator` computes sums for pairs of parent-resolution triangles. A center distance within the radius reduced by $4/M$ guarantees every pair connects. A center distance beyond the radius increased by $4/M$ guarantees every pair misses. For fixed ordinate the admissible abscissas form a prefix. Only certified hits are used in (5) and only certified misses are used in the extra credit. Reversing the roles of the two cells is a half turn. `geometry` groups the fine child centroids in unit rectangles of the parent coordinates. To certify a mandatory hit it takes the farthest vertical edge of each rectangle and its rightmost abscissa, shrinking the radius by both circumradii. Discarded rectangles simply give no penalty. All tests allow equality for connections.

### Integer scales

* `init` brackets $\exp(-t/Q)$, $0\le t\le4Q$, by `exp[t]/Q` and `(exp[t]+2)/Q`. At scale $10^{11}$ the degree 30 remainder is at most $10^{11}4^{31}/31!<1$. Successive truncations in the nested Taylor polynomial propagate by at most $\sum_{j=0}^{29}4^j/j!<55$ units. Subtracting 200 before flooring is conservative. Reciprocals for positive exponentials use opposite endpoints. `ceil` is mathematical ceiling division including for signed numerators.
* Area and probability bounds normally use scale $Q$. An upper negative exponential at a floored argument differs from the true value by at most $3/Q$, since its derivative has magnitude at most one. Thus `grad-3` is safe where a lower bound is subtracted in the tangent intercept. The cumulative score average is divided first on a grid finer by $H$, so the weighted loss before rounding up is at most $1/H$ in integer units. Adding two units covers it. The grid pairs $(B,H)$ for the four patterns are $(400,256),(240,128),(140,128),(68,64)$. Histogram weights have denominator $H^k$ per triangle. The rounding correction uses the exact integer pair counts before division.
* In `test` the additional scale `S` is 1000. Credits, residuals and the bonus use scale $QS$. The final positive and negative sums both use $Q^2 S$. The exponential layer sum is rounded up, while the singleton subtraction and the magnitude of the good-only contribution are rounded down. All steps with a discarded remainder have nonnegative multipliers.
* The signed 64-bit bound is $2^{63}-1$. In the lower test each grouped sum has mass at most $32004 N^2L_0$ before the two-sign kernel bounded by $2(Q+2)$. The code checks their product fits. The floor uses a smaller coefficient. Scaling divides first. The largest cosine product is at most $4Q^2(Q+1)$, the arc ratios before division are bounded by $6D^2R^2Q$, and the integrated angular lengths by $2TR^2$ before multiplying by $862\cdot31415$. These all fit. The grouped column indices fit in signed 16 bits, checked before use.
* In the upper test the exponential recurrence products are below $5\cdot10^{17}$. With $m=6\cdot560^2$ the largest histogram mass is $m\cdot64^3$, even after multiplication by $2Q$ below $10^{18}$. Prefix sums of gradients are at most $(Q+2)B^k$, multiplied by $H$ before division. Subsequent interpolation products are bounded by $(Q+2)H^{k+1}$. Pair counts are converted to Python integers before multiplying by $\mu$ in integer units. Area numerators before division are below $4\cdot100\cdot3360^2 Q$. Area tables store only millionths in signed 32 bits. For parent sums there are 86,400 triangles, $|w|<100000$ in integer units is checked, positive exponential factors for arguments at most $\mu$ are below $4Q$, and the largest weighted reductions of `good` are below $86400\cdot100000\cdot 5Q$. The extra credit is checked below $10^9$ before squaring. The layer sum is a dot product of nonnegative differences with sum at most $10^8+1000$ against values below $4Q$. Larger scalar calculations use Python integers.
