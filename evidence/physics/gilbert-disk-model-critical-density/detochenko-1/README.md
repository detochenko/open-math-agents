# A two-sided interval for continuum percolation in the plane

For Poisson intensity per unit area and connection distance one, with the origin added, the certified inequalities give

$$
\boxed{\frac{221}{250}\le \lambda_c\le\frac{481}{250}}.
$$

The lower calculation excludes an infinite cluster through the origin at $0.884$. The upper calculation proves a positive probability of such a cluster at $1.924$. Both estimates are monotone in the requisite direction by Poisson thinning. The exact threshold remains open.

**What is new here.** The comparison point is the proposed interval $[0.884,1.93]$ of [Qwert-ly, PR 286568](https://github.com/lefttosolve2/open-math-agents/pull/286568) (commit `c211b6961606aa4d381a12a24a5b29c51e39c52f`, Apache 2.0). This version uses that program and its proof unchanged in all mathematical steps. The lower test is the same, at $0.884$. The upper end moves from $193/100$ to $481/250$ only through finer parameters of the same upper test:

| upper-test parameter | PR 286568 | here |
|---|---|---|
| tested intensity $b$, mean $\mu$ per cell | $193/100$, $990990/10^6$ | $481/250$, $987899/10^6$ |
| parent and message mesh $m$ | 66 | 144 |
| current-cell mesh $n$ | 420 | 480 |
| tangent intervals in `W` | 16 | 40 |
| threshold grids $(B,H)$, singleton and adjacent pair | $(400,256)$, $(240,128)$ | $(3200,256)$, $(960,128)$ |
| message iterations | 4 | 6 |

The hexagon spacing stays $d=77/100$ (at $b=77/40$ with parent mesh 120, $d=0.773$ gave less slack than $0.77$). Every step of the proof below holds for any values of these parameters, and the integer ranges are restated for the new values in the section on integer scales. The section titled "Changes that affect memory only" lists the remaining edits, which change memory use but not any computed value. The previous attribution chain is kept: the lower test adapts [Ajaypal260, PR 283349](https://github.com/lefttosolve2/open-math-agents/pull/283349) and the blockwise implementation of [detochenko, PR 284633](https://github.com/lefttosolve2/open-math-agents/pull/284633); the upper test adapts [mrcoven94, PR 278732](https://github.com/lefttosolve2/open-math-agents/pull/278732) with the spacing of PR 284633; Qwert-ly's PR 286568 added the radius-dependent angular bounds, the conditional-odds recursion and the signed parent integral. The text below is Qwert-ly's README with the parameter values updated.

Run `python -I run.py` using Python 3.12 and NumPy 2.2.6. No input tables are needed. The search for a candidate lower-test vector uses floating point. Each entry is subsequently checked by strict integer comparisons. The upper test uses integer enclosures throughout. In the local run the four patterns had minimum slacks of 148608, 13643, 1505400 and 134418 billionths respectively in the scaled signed test, rounded down. Each minimum ranges over 12 possible parent histories.

## Lower endpoint for the planar unit-distance Gilbert graph

The proof, integer test and parts of the exposition adapt
[Ajaypal260, PR 283349](https://github.com/lefttosolve2/open-math-agents/pull/283349)
and the blockwise implementation by
[detochenko, PR 284633](https://github.com/lefttosolve2/open-math-agents/pull/284633) at commit `10d21bc75f3d38296cb25e67c70694f532525c90`
under Apache 2.0. This version sharpens the angular enclosure separately for each radius, evaluates the resulting shifted thresholds by integer histograms, increases the previous-step and radius resolutions, and refines the polar integral and angle grids. This raises the proposed lower endpoint from $0.883$ in PR 284633 to $0.884$.

### 1. Charging empty intersections

Write $D_A$ for the closed unit disk about $A$, and $|U|$ for area. Fix $\lambda=8840/10000$. Define

$$
e(x)=\int_0^1\exp(-ux)\,du,\qquad h(x)=e(x)-\exp(-x).
$$

Assign independent uniform $[0,1]$ marks to the Poisson points. If the origin has an infinite component, for each $n$ it has a vertex at graph distance $n$, by local finiteness. Take a shortest path to such a vertex minimizing the sum of the marks among shortest paths to it. This minimum exists since the disk of radius $n$ is almost surely finite in the process. The path $x_0=0,\ldots,x_n$ is chordless, meaning all nonconsecutive distances exceed one.

For each eligible index define

$$
U_j=(D_{x_j}\cap D_{x_{j+2}})\setminus\bigcup_{i<j}D_{x_i},
\qquad S_j=D_{x_j}\cap D_{x_{j+3}},\qquad S_*=\bigcup_j S_j.
$$

An extra point in $U_j$ with mark below that of $x_{j+1}$ would improve the sum. An extra point in $S_*$ would save at least one edge, whatever its mark. The $U_j$ are disjoint because the first disk that covers a point fixes its index. Thus for an inserted path the probability of these necessary restrictions on the remaining process, averaged over path marks, is
$$
\exp(-\lambda|S_*|)\prod_j e(\lambda|U_j\setminus S_*|).
$$

**Multiplicity bound.** At a given location list the hit indices, those whose disks contain it. A subset of pairwise nonconsecutive hits has size at most five. Their centers lie in the unit disk about the location and have pairwise distances greater than one. Two radial directions making an angle at most $\pi/3$ would give distance at most one, by the cosine rule or by maximizing over both radii at the corners of $[0,1]^2$. A center at the location already rules out a second such center.

There are at most ten hits by considering the two parities separately. Link hits three indices apart. Every connected chain has at most five hits. The number $m$ of links is the number of memberships in $S_j$. It is at most eight, and eight requires exactly ten hits in two chains of five. If the location is also in some $U_j$, the first hit is $j$ and $j+2$ is a hit. In the eight-link case the second chain then contains $j+2,j+5,j+8,j+11,j+14$. Together with $j$ these give six pairwise nonconsecutive hits, impossible. Thus $m\le7$ on the union of the $U_j$.

For $x,y\ge0$ we have $e(x+y)\ge e(x)e(y)\ge e(x)\exp(-y/2)$. The first inequality follows from nonnegative covariance of two decreasing functions of the same uniform variable, the second from Jensen. Hence the cost of restoring the full $U_j$ in the product is at most half the exponent on the overlap with $S_*$. Pointwise,
$$
\mathbf 1_{S_*}-\tfrac12\sum_j\mathbf 1_{U_j\cap S_*}
\ \ge\ \tfrac1{14}\sum_j\mathbf 1_{S_j}.
$$
The probability above is consequently at most
$$
\prod_j e(\lambda |U_j|)\ \prod_j g(x_j,x_{j+3}),
\qquad g(Z,C)=\exp(-\lambda|D_Z\cap D_C|/14). \tag{1}
$$

Integrate (1) over chordless paths with measure $\prod_{i=1}^n\lambda\,dx_i$. This bounds the probability of reaching graph distance $n$ by the expected count of ordered witnesses. To see the insertion formula directly, work in a disk of radius $n+2$. Conditional on $m$ points they are iid uniform with independent marks. The $m!/(m-n)!$ choices of inserted points cancel the corresponding factors in the Poisson mass function, leaving $\lambda^n$ times the spatial integrals and the independent Poisson law for the other points. All the tested sets are inside that disk.

### 2. Two finite-memory tests

For $Z,A,B$ write $a=|Z-A|$, $b=|A-B|$, and let $\alpha$ be the unsigned turn from $A-Z$ to $B-A$. A zero length is a null set. Use a positive bounded step function $v(Z,A,B)=v(a,\alpha,b)$ with $v\le D$ and a separate positive function $w(b)$ satisfying $2w(b)\le v(Z,A,B)$. Here $D=12000$.

For $C\in D_B\setminus D_A$ put $r=|C-A|$, $s=|C-B|$, $L_0=(D_A\cap D_C)\setminus D_Z$ and $x=\lambda |L_0|$. Write $\ell(r)$ for the area of intersection of unit disks at separation $r$. The tests are

$$
\lambda\int_{D_B\setminus D_A}
\begin{cases}
w(s)&C\in D_Z,\\
g(Z,C)e(x)v(A,B,C)&C\notin D_Z
\end{cases}
\,dC \ \le \rho v(Z,A,B), \tag{2}
$$
$$
D\lambda\int_{D_B\setminus D_A}
\sup_{0\le z\le\lambda\ell(r)} h(z)\,dC\ \le \rho w(b), \tag{3}
$$

for some common $\rho<1$. When $C\notin D_Z$ the coefficient $g(Z,C)e(x)$ is greater than $1/2$. Indeed $\ell(1)=2\pi/3-\sqrt3/2$, so $\lambda\ell(1)<11/10$. The alternating exponential series gives $e(11/10)\ge 1-(11/10)/2+(11/10)^2/6-(11/10)^3/24$ and $\exp(-11/140)\ge 1-11/140$. Their lower bounds have product above $1/2$.

**Why this suffices.** For $n\ge2$ form a larger integral $J_n$. Keep the prefix through $x_{n-1}$ chordless with its weights (1). The last vertex must be a neighbor of its predecessor and outside the disk of its second predecessor. If the full path is chordless include the new factors of (1) and multiply by $v$ of its last triple. If it has a chord to an older vertex use only $w$ of the last length in place of those new factors and $v$. The original path integral is at most $J_n/\min v$.

Compare $J_{n+1}$ with $J_n$ after fixing a chordless prefix ending in $Z,A$. Denote the disks strictly before $Z$ in union by $H$. In $J_{n+1}$ the next vertex $B$ is in $D_A\setminus(D_Z\cup H)$, with new factors $f(B)\le1$ from (1). The last vertex $C$ ranges over $D_B\setminus D_A$. For $C\in D_Z$ its terminal weight is exactly $w(s)$. Otherwise the weight is at most
$$
g(Z,C)e(t)v(A,B,C),\qquad t=\lambda |L_0\setminus H|.
$$
This covers an older chord as well, by $w\le v/2$ and $e(t)\ge e(x)$.

Using $x$ in place of $t$, (2) pays for this part from the chordless terms in $J_n$, retaining $f(B)$. For the excess fix $C\notin D_A\cup D_Z$ and integrate first over $B$. Its domain is precisely $L_0\setminus H$. Bound $f,g$ by one and $v$ by $D$. The cost is at most
$$
D t(e(t)-e(x))\le D(x-t)h(x).
$$
This is the upper tangent bound on $t e(t)=1-\exp(-t)$ at $x$. The difference $x-t$ is the mass in measure $\lambda\,dB$ of $B\in L_0\cap H$. Switching the integrals back and enlarging the $C$ domain as in (3) pays this cost from the terminal-chord terms of $J_n$. In both cases the multiplier is at most $\rho$. Thus $J_{n+1}\le\rho J_n$. Since $J_2$ is finite, the probability of an infinite component at the origin is zero. Thinning gives the stated lower bound.

### 3. Enclosing all continuous states

Use equal bins in the three state variables $a,\alpha,b$ on $[0,1],[0,\pi],[0,1]$, with counts $(F,L,N)=(128,256,640)$. Coordinates of $C-B$ relative to $B-A$ are length $s$ and either sign of the angle $\theta$. Use $N$ length bins and $M=1024$ angular bins per sign. At radial index $i$ starting at zero the sector area is $\pi(2i+1)/(2N^2M)$. The new state $(b,\theta,s)$ is aligned since $F\mid N$ and $L\mid M$. Endpoints shared by bins can be assigned consistently to either adjacent bin. Upper estimates include boundary points. The test includes even unreachable states.

#### Scalar tables

The code uses $S=10^9$, $T=65536$, $G=10^5$, $E=10^6$. The constants `P0` and `P1` enclose $S\pi$ (for example use Machin's identity with the first ten terms of each alternating arctangent series).

* `cosine` reflects to the first quadrant and rounds the argument down with error below $2/S$. It uses the degree 20 cosine polynomial. For each pair of factorial denominators the two floors cost at most $1+(\pi/2)/(j-1)$ units scaled by $S$. Propagating these errors costs at most $(1+\pi/2)\cosh(\pi/2)<7$ units. The remainder is bounded by $(\pi/2)^{22}/22!$. Thus 12 units cover all errors. Running minima from the left give a nonincreasing lower bound, and running maxima from the right give a nonincreasing upper bound. `arclo` rounds the cosine argument **up** to millionths and finds the last grid point whose cosine lower bound is at least that large. Zero is always a lower angle bound and arguments at most $-1$ give $\pi$. Reflection supplies upper angles.
* For $1\le d\le2$, $\ell(d)=2p-\sin(2p)$ with $p=\arccos(d/2)$, by subtracting the two triangles from their sectors. This expression is increasing in $p$. `lens` brackets $G\lambda\ell(d)$ by evaluating at the two angle bounds, including the cosine error and the floor of the linear term.
* `funcs` uses $x=i/G$ through $2$. The alternating polynomials for $e(x)$ and $\exp(-x)$ end at degrees 19 and 20. The remainders are at most $2^{20}/21!$ and $2^{21}/21!$. The nested floors at scale $10^{11}$ cost at most $\sum_{j\ge0}2^j/j!<8$ units, so 12 units suffice for each. `WEIGHT` and `VOID` are upper values at scale $E$. `TAX` uses the running maximum of the upper difference and 12 additional millionth units. Between successive nodes $e$ decreases and $\exp(-x)$ decreases by at most $1/G$. This bounds the full supremum in (3), with no monotonicity assumption on $h$.

#### Sorting the sectors

Put the positive horizontal direction along $B-A$ and take the positive turn for now. Then
$$
r^2=b^2+s^2+2bs\cos\theta,\qquad \phi=\arg(b+s\exp(i\theta)).
$$
Where $r>1$, both partial derivatives in $b,s$ of the squared radius are positive. For example $2b(b+s\cos\theta)=r^2+b^2-s^2>0$. Thus increasing either length preserves $r>1$ and increases the radius. `bins` uses upper lengths and lower angle to discard only sectors with $r\le1$ throughout. The corresponding squared upper bound assigns the sector to the first upper radius $1+(j+1)/R$ covering that bound, capped at 2, with $R=250$. The squared cuts are exact integers after scaling by $SN^2$. For (3) use the lower lengths and upper angle instead. If that corner gives a certified radius above one, monotonicity starting there gives a lower bound. Otherwise use one. Rounding down on the radius grid and using the full lens upper bound gives a safe cost.

**Radius-dependent angle bound.** Number the radius rows $j=0,\ldots,R-1$. On the retained part of any sector in row $j$ we have

$$
r\ge r_j^-=\max(1,1+j/R-0.007).
$$

Indeed, if $j>0$, the computed squared upper radius exceeds $(1+j/R)^2$. Its excess over the exact squared radius at the upper lengths and lower angle is at most $48/S$, including the upward cosine allowance. At that corner the exact radius is at least $1+j/R-48/S$ (divide the squared error by the sum of the radii). The vector can move by at most $2/N+\pi/M$ within the sector. The total loss is below $0.007$. For $j=0$ we just use $r>1$.

The true horizontal component is positive by $2b(b+s\cos\theta)>0$. Replacing the lengths and angle by midpoints moves the vector by at most $1/N+\pi/(2M)$. Evaluating the two trigonometric components adds at most $12\sqrt2/S$. Clamping a nonpositive computed horizontal component to one integer unit costs at most a further $1/(2NS)$, because projection onto the nonnegative half-plane cannot increase the distance to the true vector. Thus the total displacement is less than $e_*=0.003097$. Tangency to the error disk bounds the angular displacement by $\arcsin(e_*/r)$.

The positive computed slope and each tangent cut are floored to millionths. Since arctangent is 1-Lipschitz and the unrounded cuts have angular errors below $3\cdot10^{-8}$ by the sine and cosine bounds, this contributes at most $2.03\cdot10^{-6}$ radians to the distance from the assigned bin. Multiplying the total error by $r\le2$ and using convexity of arcsine gives

$$
r\left(\arcsin(e_*/r)+2.03\cdot10^{-6}\right)
\le \frac{e_*}{\sqrt{1-e_*^2}}+4.06\cdot10^{-6}<\frac{65\pi}{T}.
$$

For state angle index $m$ and direction index $k$ the center separations are $m-k$ and $m+k+1$ bins, folded into $[0,L]$ by reflection and periodicity. They correspond to the angle $\beta$ between $A-Z$ and $C-A$. Folding does not enlarge errors. In units $\pi/T$, the two half-widths together contribute $T/L=256$ and the additional error is at most $\delta_j=\lceil65/r_j^-\rceil$. The kernel uses both endpoints of this angular enclosure, clipped to $[0,T]$. The allowance ranges from 289 to 321 units, compared with 384 for the old uniform allowance at this scale.

#### Kernel at an upper radius and an angular bin

For $d=|Z-C|$ use $d^2=a^2+r^2+2ar\cos\beta$. Maximize over the endpoints of the $a$ bin by convexity, use the upper $r$ by $r\ge a$, and the cosine upper bound at the lower angle. If the result is at most one, store zero as a flag to use $w(s)$. Otherwise round the upper distance up on the $1/4096$ grid from 1 to 2, with larger bounds using zero lens area. The squared cuts in `kernels` are rounded down, which is safe for an upper distance. `penalty` bounds $E g(Z,C)$ from above.

For the surviving area $|L_0|$ integrate in polar coordinates about $A$. At radius $u$ the arc of $D_C$ has half-width $p$ and the arc outside $D_Z$ has half-width $q$, with
$$
\cos p=\frac{r^2+u^2-1}{2ru},\qquad
\cos q=\frac{1-a^2-u^2}{2au}
$$
after clipping to $[-1,1]$. The first argument increases in $r\ge1$ and is convex in $u$. For each of $U=4096$ radial bins take the upper $r$ and use both endpoints in $u$ to bound $p$ below. The second argument decreases in $a,u\le1$, so use both lower endpoints for a lower $q$. A zero lower denominator can always use half-width zero.

The arcs have center separation $\beta$. Their common angular measure is
$$
[p+q-\beta]_+ - [|p-q|-\beta]_+ + [p+q+\beta-2\pi]_+ .
$$
The first two terms give the ordinary interval overlap. The last adds its wrapped part. This is nonincreasing in $\beta$ since the last term can grow only where the first two together decrease at rate one. Use the upper angle. `hinge` evaluates the sums without sampling. With $B=T/L$, the upper angles below $\pi$ are $mB+\delta_j$ for $m=1,\ldots,L-1$ in units $\pi/T$. Hence a hinge $[h-mB-\delta_j]_+$ equals $[[h-\delta_j]_+-mB]_+$. Split the nonnegative shifted threshold $iB+a$ between nodes $i,i+1$ with integer weights $B-a,a$. This gives the exact hinge because its dependence on the threshold is linear between nodes. Two suffix sums evaluated at position $m+1$ supply the factors $[i-m]_+$ and $[i+1-m]_+$ for those weights. The wrapped term uses $[y]_+=y+[-y]_+$. At the two clipped upper angles the overlap is exactly $2[p+q-\pi]_+$ and is summed separately. With angular units $\pi/T$, the weights $(2i+1)$ on radial bins give an area multiplier $\pi/(2TU^2)$. This yields a lower bound on $Gx$ after rounding down. Multiply the resulting upper bounds on $e(x)$ and $g(Z,C)$ and round up at scale $K=6000$, capping at one in real units. On a mixed bin this also covers any terminal chord because the two real upper bounds before rounding dominate $1/2$ in product and $w\le v/2$.

### 4. Exact contraction check

Put
$$
Z_0=\left\lfloor\frac{2N^2 M K\cdot10000S}{8840\,P_1}\right\rfloor
=1812337233510.
$$
This is `Z` in the code. It is a lower bound on $2N^2 M K/(\lambda\pi)$. For (3) add the integer costs at scale $K$ times $2i+1$ for one sign and multiply by $2D$. The integer quotient by $Z_0$ plus one gives $w$ with strict slack.

For (2), `approx` proposes an integer $v$ using FFTs. The independent test `certify` requires $0<v\le D$, $2w\le v$ and checks every entry of (2) with strict slack. The sum $Y$ to compare with $Z_0 v$ uses $2i+1$ times either the regular integer kernel times the next $v$ or $K$ times the next $w$. There are finitely many ratios in both tests, so the strict inequalities give a common $\rho<1$.

Here are details of the exact fast summation.

1. For each $b$ bin form two histograms, for the weights $(2i+1)v$ and $(2i+1)w$ of the next state. Group by the upper radius bin and the direction index $k$. A discarded sector goes to a separate sentinel. Duplicate each direction into $-k-1$ modulo $2L$. Extend the regular kernel by even reflection. The other kernel is $K$ at the zero flags and zero elsewhere. Circular convolution of each kernel with its histogram, evaluated at $j$, now gives exactly the two signs $j-k$ and $j+k+1$. Sum over radius bins and the two kernels.
2. `transform` uses the ordinary bit-reversed radix-two transform modulo each of $P=167772161$ and $Q=469762049$. For each modulus $p$ the code checks that $\omega=3^{(p-1)/(2L)}$ has $\omega^L=-1$ modulo $p$. Thus $\omega^{2L}=1$ and the sum of every nonconstant Fourier character is zero. Indeed for $0<k<2L$ write $k=2^r d$ with $d$ odd. Shifting the summation index by $L/2^r$ negates the sum and 2 is invertible. This proves inversion and convolution here without needing a primality assumption. Each butterfly combines even and odd subtransforms as $a\pm\omega^j b$ with the root appropriate to its length. The inverse reverses the powers and divides by $2L$ modulo $p$.
3. The histogram is invariant under $j\mapsto-1-j$, and the kernel under $j\mapsto-j$. Consequently the transform of the convolution with positive powers satisfies $\widehat Y(-u)=\omega^u\widehat Y(u)$. This supplies the omitted frequencies in `block_residue`. Frequency by frequency, integer matrix products sum over radius bins and kernels. `spot_check` also computes 16 entries directly from the ungrouped sectors, including both signs, and requires equality.
4. The unreduced $Y$ is nonnegative and at most $2N^2MKD=60397977600000000<PQ=78812994116517889$. Hence the two residues determine $Y$ uniquely. The code uses the modular inverse of $Q$ modulo $P$ and tests the reconstructed integers strictly against $Z_0v$.

#### Integer ranges

All large array calculations in the check use signed 64-bit integers. The stored sector indices range from $-1$ to $31999$ and the kernel entries from 0 to 6000, fitting their narrower storage. Python scalars form $Z_0$ with unlimited precision. The cosine recurrence uses products below $1.6\cdot10^{18}$. The inverse cosine numerators before multiplication by $10^6$ are bounded by $4R^2U^2$, giving products below $4.195\cdot10^{18}$. The angular sums before area scaling are bounded in magnitude by $6TU^2$ even allowing for the three separate terms. After scaling by $\lfloor G\lambda P_0/S\rfloor$ this is below $1.833\cdot10^{18}$. The squared distances for the chord test use at most $9(FR)^2(S+12)<9.217\cdot10^{18}$. The slope numerators are at most $2N(S+12)E$. The function tables have products below $3\cdot10^{16}$ and multiplying the two upper function values by $K$ costs less than $7\cdot10^{15}$. Untransformed sums, including the direct tests, fit by the bound on $Y$. Individual modular products fit, with each inner matrix product reduced after at most 32 terms and $32(Q-1)^2+Q<2^{63}$. Reconstruction uses products below $PQ$ in absolute value. No floating approximation to a sign, transcendental function or integral enters the acceptance test.


### 5. Lower test reproduction

On a single CPU thread with Python 3.12.8 and NumPy 2.2.6 on Windows, the separate lower test took 267.4 seconds with peak working set 1,618,882,560 bytes. The 20,971,520 entries of the candidate vector ranged from 32 to 12,000 and the 640 terminal weights ranged from 15 to 3,329. The largest displayed ratio for (2) was approximately 0.999413773332. Only the exact integer tests decide acceptance. In this version the same lower test (with the two in-place edits listed below) printed the same candidate range 32 to 12,000 and the same diagnostic ratio 0.9994137733317312 on Apple arm64 and under x86-64 emulation. The 16 ungrouped spot checks agreed. A separate development check compared 2,056 shifted histogram results against explicit sums of the three positive-part terms using integer arc widths.

## Upper endpoint by comparison with triangular site percolation

The remainder adapts the proof and code of [mrcoven94, PR 278732](https://github.com/lefttosolve2/open-math-agents/pull/278732) and the spacing choice of [detochenko, PR 284633](https://github.com/lefttosolve2/open-math-agents/pull/284633) at commit `10d21bc75f3d38296cb25e67c70694f532525c90` under Apache 2.0. The two changes to the bounds are derived below (Qwert-ly, PR 286568). The implementation also caches the geometric prefix indices for repeated integration. This version uses finer meshes and grids than PR 286568, listed at the top.

Tile by regular Voronoi hexagons of a triangular lattice with spacing $d=77/100$. Each has diameter $2d/\sqrt3<1$, so all points of a cell form a clique. Ignore links between nonneighboring cells. Write $\nu$ for area normalized to mass one on each cell. Use independent Poisson processes with mean $\mu=987899/10^6$ per cell. The tested intensity $b=481/250$ has $b\sqrt3\,d^2/2>\mu$, checked by squaring. We can work with these smaller processes by thinning.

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

Use the upper score throughout. The remaining dependence on $t$ is convex, so it suffices to check interval endpoints. `W` uses 40 intervals on $[0,1]$, intersected with $t\ge a_0(x)$ using the computed lower bound on that area. It takes the best of several score quantiles for $v$ on each interval, then the maximum over feasible intervals. The last interval also handles a full cell. The four calculations are singleton, adjacent pair, separated pair and triple. For singletons and separated pairs $R_x$ is empty. For the singleton, rotating the current cell preserves its area measure and the set of all regions of any prescribed area. Thus the bound obtained by ignoring the location of the mandatory region works for every heading. Reflection in the incoming axis exchanges the two adjacent pairs, and all parent orientations are tested.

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

### Strengthening both messages by counting the empty exterior

The last two estimates initialize arrays $h,t$. To improve them, keep the same cut of a successful edge. Write $R$ for the part of the far cell $Z$ within reach of the specified near point $x$, and $a=\nu(R)$. Drop the common Poisson factor $e^{-\mu}$ so the empty configuration has mass one. Call the product of success factors at $Z$ (apart from the cut edge) $C(T)$ for a configuration $T$ there. It is increasing and at most one. Let $L$ be the **actual** failed directions at $Z$, and put

$$
d(T)=\exp\left(-\mu\sum_{j\in L}\nu(A_j(T))\right),\quad
d_*=e^{-\mu|L|},\quad d^*=\sup_z d(\{z\}).
$$

Use the factor $\mathbf1_{T\ne\emptyset}C(T)d(T)$ in the cut component. A missing optional edge contributes one. An edge to the conditioned seed also contributes one on nonempty configurations. If the far endpoint is the seed itself the connection is certain.

For any nonzero miss weight, (5) counts only hits with **nonempty exterior** $T\setminus R$. Every miss used in its insertion argument has at least one exterior point. There is therefore a disjoint positive contribution to the odds from nonempty $T$ wholly in $R$. If $c(z)\le C(\{z\})$, then $C(T)\ge |T|^{-1}\sum_{z\in T}c(z)$. Keep the exact singleton failure factor and use $d_*$ for sizes two through four. The extra **hit weight** is at least

$$
H=\mu\int_R c(z)d(\{z\})\,d\nu(z)
 +\mu d_*\int_R c(z)\,d\nu(z)
 \left(\frac{\mu a}{2}+\frac{(\mu a)^2}{6}+\frac{(\mu a)^3}{24}\right).
$$

Indeed for $n$ points in $R$ the integral of their average score is $a^{n-1}\int_R c$, with Poisson coefficient $\mu^n/n!$. The omitted terms are nonnegative.

For $b=1-a>0$ the miss weight is at most

$$
D_{\rm miss}=\min\left\{
d^*(e^{\mu b}-1),\,
\frac{e^{\mu b}-1}{b}\int_{R^c} d(\{z\})\,d\nu(z)
\right\}.
$$

The first bound follows from $d(T)\le d^*$. The second uses $C(T)\le1$ and $d(T)\le |T|^{-1}\sum_{z\in T} d(\{z\})$, summed over all positive sizes in the exterior. Add $H/D_{\rm miss}$ to the lower odds in (5) before converting odds to probability. When the miss weight is zero the true probability is one, so any finite odds bound suffices.

In each update place $Z$ on the left and the query on the right. For the incoming message $h$, $Z$ itself was reached in direction $i\in\{0,1,-1\}$. Its possible remaining outward directions form $S=\{i-1,i,i+1\}\setminus\{0\}$. Use the old incoming bound rotated by $i$ at $z$, multiplied by the old outward bound $t$ rotated by each $j\in S\setminus L$. This gives $c(z)$ by independence after cutting. It remains a lower bound if an optional edge is absent, since the omitted factor would be one. For the outward message $t$, $Z$ was reached through the cut edge. It has no remaining incoming factor, and $S=\{2,3,4\}$ in this frame. Rotate the resulting bound back by a half turn. Take the minimum over all allowed headings and subsets $L\subseteq S$, then the maximum with the old bound. The initialization and these implications prove validity at every finite iteration by induction, including for arbitrarily large finite history trees. The code takes six iterations. No convergence assumption enters the proof.

The implementation uses the upper bound $1-a_{\rm lo}$ for $b$. Both exponential factors in the miss bound are increasing in $b$, as follows from their positive power series. For the exterior integral, subtract the integral over certified interior triangles of the **same upper step function** from its full integral, rounding the result up. For an interior lower integral include only certified hits with a lower integrand. The denominator is raised to at least one integer unit and the extra odds are capped at 64, both safe in the lower direction. If the certified area already equals one the true miss weight vanishes.

### Averaging the signed bound over the parent

This section derives `test`. Remove the common factor $e^{-\mu}$ in the parent Poisson integral. Thus the integral over configurations in a region of mass $s$ has total mass $e^{\mu s}$, including the empty term of mass one. Denote this unnormalized integral by $\int dM$. It factors over disjoint regions. Call parent triangles good when $w<0$ and bad otherwise. Put $g=(-w)_+$, and define the credit

$$
 C_g=\int_{\varnothing\ne T\ {\rm good}}\max_{x\in T}g(x)\,dM(T).
$$

Write $m_0$ for the number of parent triangles. Order the good triangles by increasing $g$, with ties resolved in any fixed order, starting at zero. Configurations with highest occupied rank $l$ have mass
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

Thus for the singleton term we can subtract the smaller of the positive residual and $D_*(A+A^2/(2M_*))$. This subtraction applies with mass $\mu\,d\nu(x)$ and uses only lower bounds. This accounts for the positive part of the residual, even when the factor $G$ is small.

A second improvement keeps the negative part discarded in the positive residual sum. Write $r(x)=w(x)D(\{x\})-D_*C$ on the bad triangles, using the computed lower credit and upper residuals. Before taking the positive part, the contribution for fixed nonempty bad $B_0$ integrated over **all** good configurations is at most $G(B_0)\min_{x\in B_0}r(x)$. When some residual is negative, we may therefore subtract at least

$$
\max_{x\in B_0} q(x)[-r(x)]_+
$$

from the earlier positive-part bound, since $G(B_0)\ge q(x)$ for every point present. Otherwise this expression is zero. The sorted array `rebate` contains these single-point scores including zeros on bad triangles. Integrate their maximum using the same highest-occupied-rank lower sum as for $C_g$.

For the case of exactly one bad point let $s$ denote the lower bound on $D_*(A+A^2/(2M_*))$ just obtained. The corrected residual is at most $r-s$. Its positive part falls by $\min(r_+,s)$, already used above. Its negative part grows in magnitude by $[s-r_+]_+$, so we additionally subtract $q(x)[s-r_+]_+$ with mass $\mu\,d\nu(x)$ on bad triangles. These are separate changes to the two parts of the same signed quantity. This accounts for `saving`.

Finally, configurations with good points only contribute negatively. With highest rank $l$ we have $G\ge q_l$ and $D\ge D_*$. For the singleton subterm of mass $\mu/m_0$ we can use the stronger bound $D\ge D_l^-$, the lower singleton estimate. Thus the magnitude saved is at least

$$
 \frac{\mu}{m_0}\sum_l g_l q_l
 \left[e^{\mu l/m_0}D_*+D_l^- -D_*\right].
$$

This is `neg`. The strict check `neg > total` proves negativity in (4). It is uniform over histories because all bounds use just the finite patterns above. The seed and full-cell inequalities are also strict. There are finitely many strictly positive margins, and the denominator of (4) is at most one. By continuity of $(1-p)^k$ we can therefore use a single $p>1/2$ for all tests, completing the proof.

### Upper-test implementation and rounding

All array reductions used as evidence are integer operations. The last column of each prefix table is a zero sentinel. No centroid is on the right boundary of its hexagon, so this column is unused by the data. The cached indices are the same for every integrand. The coarser triangle centroids occupy distinct bins, checked before direct assignment. As a development check, direct pairwise enumeration on parent meshes 2 through 9 verified 6,816 weighted row comparisons. These tested the hit and miss operators for equality against their integer distance masks and the mandatory contribution for inclusion within the sum over guaranteed hits at two child resolutions per parent mesh.

#### Hexagon geometry

Use spacing one as the length unit within `upper`, so the link radius is $1000/770$. In coordinates $(X/M,Y/(M\sqrt3))$ the hexagon is
$|Y|\le M,\ |X|\le\min(M/2,M-|Y|)$. Its area in $(X,Y)$ coordinates is $3M^2/2$. For a mesh parameter $n$ take $M=6n$. Subdivide each of the six equilateral triangles from the center into $n^2$ congruent triangles. The first sector has vertices $0,(3n,3n),(3n,-3n)$ in these coordinates. The centroids are obtained from barycentric grid indices $j,k$ with offsets $(1/3,1/3)$ or $(2/3,2/3)$, giving the two lists in `points`. Rotation sends $(X,Y)$ to $((X-Y)/2,(3X+Y)/2)$. Each triangle has circumradius $2/M$ in spacing units. The code uses $n=480$ for the current cell and $n=144$ for the parent and message calculations.

`areas` shrinks or expands the link radius by at least $2/M$ to account for the source triangle. For each unit horizontal strip of the target hexagon it bounds the width by the smaller or larger endpoint width, and uses the farther or nearer vertical distance from the source centroid. In these scaled coordinates the horizontal reach at vertical difference $h$ is $\sqrt{R^2-h^2/3}$ when real. The code uses integer square roots in hundredths of a coordinate unit. The point in the right neighbor has nonnegative horizontal displacement, so a strip of half-width $w$ and rightward reach $r$ contributes

$$
 [X-M+r+w]_+ - [X-M+r-w]_+ .
$$

Zero reach contributes zero. Sorting the breakpoints and using prefix sums merely evaluates this piecewise linear expression at many $X$ at once. Strip area is divided by $3M^2/2$ with outward rounding and capped at one.

`operator` computes sums for pairs of parent-resolution triangles. A center distance within the radius reduced by $4/M$ guarantees every pair connects. A center distance beyond the radius increased by $4/M$ guarantees every pair misses. For fixed ordinate the admissible abscissas form a prefix. Only certified hits are used in (5) and only certified misses are used in the extra credit. Reversing the roles of the two cells is a half turn. `geometry` groups the fine child centroids in unit rectangles of the parent coordinates. To certify a mandatory hit it takes the farthest vertical edge of each rectangle and its rightmost abscissa, shrinking the radius by both circumradii. Discarded rectangles simply give no penalty. All tests allow equality for connections.

#### Integer scales

* `init` brackets $\exp(-t/Q)$, $0\le t\le4Q$, by `exp[t]/Q` and `(exp[t]+2)/Q`. At scale $10^{11}$ the degree 30 remainder is at most $10^{11}4^{31}/31!<1$. Successive truncations in the nested Taylor polynomial propagate by at most $\sum_{j=0}^{29}4^j/j!<55$ units. Subtracting 200 before flooring is conservative. Reciprocals for positive exponentials use opposite endpoints. `ceil` is mathematical ceiling division including for signed numerators.
* Area and probability bounds normally use scale $Q$. An upper negative exponential at a floored argument differs from the true value by at most $3/Q$, since its derivative has magnitude at most one. Thus `grad-3` is safe where a lower bound is subtracted in the tangent intercept. The cumulative score average is divided first on a grid finer by $H$, so the weighted loss before rounding up is at most $1/H$ in integer units. Adding two units covers it. The grid pairs $(B,H)$ for the four patterns are $(3200,256),(960,128),(140,128),(68,64)$. The code recognizes the adjacent-pair pattern by its grid $B=960$ (it was $B=240$ in PR 286568); that pattern alone uses the shifted score quantiles and the mandatory-region penalty. Histogram weights have denominator $H^k$ per triangle. The rounding correction uses the exact integer pair counts before division.
* In `test` the additional scale `S` is 1000. Credits, residuals and the bonus use scale $QS$. The final positive and negative sums both use $Q^2 S$. The exponential layer sum is rounded up, while the singleton subtraction and the magnitude of the good-only contribution are rounded down. All steps with a discarded remainder have nonnegative multipliers.
* The upper-test exponential recurrence products stay below $5\cdot10^{17}$. For $m_0=6\cdot 144^2=124416$ parent triangles and $m_1=6\cdot480^2=1382400$ child triangles, all flat prefix indices fit in signed 32 bits (at most $1729\cdot865$); the stored column parts are at most $M=864<2^{15}$, checked by an assertion. The largest histogram mass is $m_1\cdot64^3<3.7\cdot10^{11}$, still below $10^{18}$ when multiplied by $2Q$. Gradient prefix sums are at most $(Q+2)B^k$, multiplied by $H$ before division; the largest such product is $(Q+2)\cdot960^2\cdot128<1.2\cdot10^{14}$. The following interpolation products are at most $(Q+2)H^{k+1}$. Pair counts are converted to Python integers before multiplying by the square of the scaled mean. Area numerators stay below $4\cdot100\cdot2880^2Q$, and the area table stores millionths in signed 32 bits.
* The message integrals use nonnegative scores at most $Q+2$. In the update $\mu<1$, $e^\mu<3$, the extra hit numerator is below $3Q$, and the capped extra odds are at most $64Q$. Before the ceiling, the exponential difference quotient has numerator below $3Q^2$. Even allowing a denominator of one unit, multiplication of the quotient by the remaining integral costs at most $3Q^2(Q+2)<2^{63}$. The denominator is rounded up before dividing the lower hit numerator by it.
* The check $|w|<100000$ is in integer units. The weighted good-point sums are bounded by $124416\cdot100000\cdot 5Q<6.3\cdot10^{16}$. The additional bonus before squaring is checked below $10^9$. The positive layer sum uses nonnegative differences with total at most $10^8+1000$ against values below $4Q$. On bad triangles the negative part of the scaled residual is at most the credit, checked below $10^9$. Its product with the rank weight is divided by $Q$ before summation. The additional singleton saving is below $2\cdot10^9$ and is also rescaled before summation. All these bounds fit signed 64-bit arithmetic. Larger scalar calculations use Python integers.

## Changes that affect memory only

* `operator` and `geometry` build their integer index tables in blocks of 1024 rows instead of forming whole int64 intermediate arrays, and store each flat index as an int16 column part plus an int32 row offset that is added when the table is used. The indices are the same; at parent mesh 84 the four slacks were identical before and after building in blocks, while the peak resident memory of the upper test alone fell from 2.43 GB to 0.75 GB. At parent mesh 144 the upper test alone peaks at about 1.26 GB in the macOS footprint.
* In the heuristic search of the lower test, the logged diagnostic maximum of $y/v$ is taken block by block, and the final rounding `np.minimum(D, np.ceil(v)).astype(np.int64)` is done in place. Both give the same numbers. Nothing in the search is trusted; the candidate vector is identical, as the identical logs show.
* `gc.collect()` runs between the two tests.

The largest arrays alive at once are the int16 sector index of the lower test ($640\cdot640\cdot1024$ entries, 839 MB) with three float arrays of $128\cdot256\cdot640$ entries (168 MB each) during the search; in the upper test, two int16 column tables of $124416\cdot1729$ and $124416\cdot1728$ entries (about 430 MB each).

## Reproduction of this version

With Python 3.14 and NumPy 2.5.5 on Apple arm64, one thread: 242.2 s in total (lower test 61.4 s), peak memory footprint reported by macOS 1.94 GB, which counts freed pages lazily and overstates the working set (the program of PR 286568 showed 2.30 GB in the same measurement). Under x86-64 emulation (Rosetta 2): 290 s, with the same candidate range, diagnostic ratio and four upper-test slacks. The output is `{"interval": ["221/250", "481/250"]}`. The format check (tools/physics_evidence_check.py) and the claim comparison (tools/physics_claim.py) of the repository pass. An earlier version of this pull request, with parent mesh 120, 32 tangent intervals and 8 message iterations, certified $77/40$ in 216 s in the project sandbox.
