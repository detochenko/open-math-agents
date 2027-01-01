# Hausdorff dimension of the classical Lorenz attractor

For $`\sigma=10,\rho=28,\beta=8/3`$, the program proves for the closure $`\Lambda`$ of the unstable manifold of the origin

```math
2.0627159799263 \le \dim_H\Lambda \le 2.0627159799414.
```

`run.py` prints `{"interval": ["2.0627159799263", "2.0627159799414"]}`; the claim is that interval. The width is 1.51E-11. The
previous version of this claim was $`[2.06271597879, 2.06271598107]`$ (width 2.28E-9). The narrowest other proposals are
$`[2.062715979637, 2.062715980229]`$ by FMP-engineer
([#425430](https://github.com/lefttosolve2/open-math-agents/pull/425430), width 5.9E-10) and $`[2.062715979595, 2.062715980271]`$ by
green87945 ([#425031](https://github.com/lefttosolve2/open-math-agents/pull/425031), width 6.8E-10). The new interval lies inside all of
them. The exact value stays open.

## What is new in this version

The flow enclosures, the saddle cylinder and the covering and crossing arguments are those of the previous versions and of
magnusbjorklof's #324851. The step from the flow to the dimension is new. The previous version used words (finite itineraries) and a matrix inequality for a graph
whose vertices are words. Its width decreased only like a power of the number of words, and the program ended near the limits of memory and time.
Now there are no words.

1. **Functions instead of words.** After a few returns the points of the strip lie in thin tubes around four explicit curves, one for
   each pair of sides of the cut from which a point came last. The transfer operator with the weights $`e^{-qc}`$ acts on functions on
   these curves. An explicit function $`H`$, a polynomial of degree 10 on each of 4353 intervals in total, is almost an eigenfunction for
   the eigenvalue 1 at $`q_0=0.0627159799339`$. With small corrections it becomes a strict supersolution for $`q_+=q_0+7.4\cdot10^{-12}`$ and a strict
   subsolution for $`q_-=q_0-7.6\cdot10^{-12}`$. Both are proved by finitely many interval inequalities between polynomials.
2. **The proofs for the two bounds** use the sub- and supersolution directly (sections "The upper estimate" and "The lower estimate").
   The upper one needs bounds of the vertical width of the images at each $`s`$ instead of their areas. In the lower one the slices
   carry Markov measures whose cylinders have small mass.
3. **Four curves instead of two**, and cells down to $`4\cdot10^{-13}`$ from the cut instead of $`6\cdot10^{-9}`$. These are the enclosures of the
   new version of [#321036](https://github.com/lefttosolve2/open-math-agents/pull/321036) for the Lyapunov exponent.
4. **The passage through the remaining gap** is described better: the place of the return is known up to
   $`8\cdot10^{-6}`$ for a given transit time, and the weight $`e^{-qc}`$ of a visit up to about 2 percent at most places.

**A weak point of the previous program is gone.** There, an upper bound of the cost of a visit to the gap that was not finite was replaced by the number 1000,
and the signed shifts that were added later could bring it below the threshold of the crossing graph. sturdy4days found this in
[#376855](https://github.com/lefttosolve2/open-math-agents/pull/376855) and [#382139](https://github.com/lefttosolve2/open-math-agents/pull/382139), which use
the same lines, and reported that removing the edges in question does not change the results there. Now such a bound is infinite, and the step is not used for the lower bound (`dead` in `inequality`).

Most of the remaining width comes from the bounds of the slopes near $`s_*`$, the limit of the returns at the cut, and from the visits to the gap.
The residual of $`H`$ is about $`10^{-12}`$.

**Checks of this version.** Python 3.12 and NumPy 2.2.6, one thread, `python3 -I run.py` from a clean folder with nothing but this file:

| machine | time | instructions | peak memory | output |
|---|---|---|---|---|
| Apple M4 Pro | 187 s | 2.6E12 | 263 MB | `["2.0627159799263", "2.0627159799414"]` |
| same machine, Rosetta 2 (x86-64 emulation) | 277 s | 4.9E12 | 631 MB | the same |

This version was not run on an Intel or AMD machine.

**Tests in floating point**, which are not part of the proof, with a separate integrator (Taylor method of order 20):

* The returns and return times of 7 points of the curves, at distances from $`7\cdot10^{-13}`$ to 4.2 from the cut, were computed with 40 digits. They
  agree with the centres of the enclosures to $`2\cdot10^{-15}`$; the enclosures allow $`2\cdot10^{-14}`$ to $`2\cdot10^{-8}`$.
* 3,000 orbits of 46 returns: tubes, slopes, the ranges $`s\le r_b`$, the distances $`|s_k-y_k|\le\pi`$ from the sequences of predecessors and the costs stay within
  their bounds. The same holds for 6,000 points of the tubes at distances from $`10^{-12}`$ to $`10^{-2}`$ from the cut during 4 visits after the first return. At the first return itself
  the differences are below the effect of rounding $`t`$ in the test, which the expansion next to the cut magnifies. The same holds for the places and slopes of the
  returns of 6,000 points at distances down to $`10^{-15}`$.
* The costs of 480 visits at distances from $`3\cdot10^{-15}`$ to $`6\cdot10^{-13}`$ from the cut lie in the intervals of `gap_costs`, close to their middle.
* Both inequalities were evaluated at 8,149 random points of the pieces with returns and costs from the separate integrator. The sums divided by the functions
  are at most $`1-1.1\cdot10^{-12}`$ in the first and at least $`1+1.0\cdot10^{-12}`$ in the second one.
* If the trial value $`q_0`$ is shifted by $`\pm3\cdot10^{-11}`$, the proven interval contains the one above and keeps one of its ends up to $`10^{-13}`$. If the coefficients of $`H`$ are disturbed
  by relative errors of $`10^{-9}`$, it gets 16 times wider.
* Wrong inputs for the last part: return times of all cells longer by $`10^{-10}`$ with the same $`H`$ double the width, $`\kappa`$ of one cell times $`10^6`$ widens the interval by 16 percent,
  and with one of the polynomials set to zero the program stops at an assertion.
* A separate discretization of the transfer operator on the four curves, with other pieces and polynomials of degree 12 and with the centres of the same
  Taylor series, gave $`q_0=0.06271597993389`$; the program uses $`0.06271597993394`$. The one made for the previous version on two curves,
  with a separate integrator, gave $`0.06271597993`$.

## Summary of the method

The section $`z=27`$ and the symmetry of the system give a return map $`P`$ of a thin strip. It has a cut, the points that run into the
origin, and it expands curves in the strip away from the cut. At a visit let
```math
 c = (41/3)\tau+\log |f'| .
```
Here $`\tau`$ is the return time and $`f'=ds_1/ds`$ is the derivative of the return along a curve in an expanding cone, with
the coordinate $`s`$ along the strip.

The section determinant of $`P`$ is $`e^{-(41/3)\tau}`$ up to a coboundary, so $`e^{-c}`$ is the contraction across the expanding
direction. The set of points over a fixed $`s`$ is a Cantor set. Its points are given by their pasts, that is by the
sequences of sides of the cut at the earlier visits. Along a past the contractions multiply. For points close to the curves each past gives, up to
small errors, a sequence $`y_N=s,y_{N-1},y_{N-2},\ldots`$ of numbers, where $`y_{k}`$ is mapped to $`y_{k+1}`$ by the return along a curve. If
$`L_qH(y)=\sum e^{-qc(x)}H(x)`$, summed over the predecessors $`x`$ of $`y`$, then $`L_qH\le\theta H`$ with $`\theta<1`$ and $`H>0`$ shows that the
sums of the $`q`$-th powers of the widths over all pasts of length $`N`$ tend to zero, which bounds the dimension of all slices from above. The opposite
inequality gives measures on the slices and a lower bound. Adding the expanding and the flow direction gives $`2+q`$.

The global dynamical input is the attractor identification and attraction in the question, from W. Tucker, *A rigorous ODE solver and Smale's 14th problem*, [Found. Comput. Math. **2** (2002), 53–117](https://doi.org/10.1007/s002080010018). I use that $`\Lambda`$ contains zero, is invariant, is the closure of the unstable manifold, and attracts a neighborhood uniformly on compact subsets. The link between this particular attractor and the section computation is given below.

### Provenance

The first version of this claim adapted program and proof of **magnusbjorklof**,
[#324851](https://github.com/lefttosolve2/open-math-agents/pull/324851), commit `0414457a`, Apache-2.0. From there come, unchanged or with
small changes, the sections "Section and coordinates", "Flow enclosure outside the central strip", "The central strip", "Which points
must be covered?", the first paragraphs of "The upper estimate", and in "The lower estimate" the arc in the basin, the bound of the inverse derivative and the slicing. The curves, the tubes and the passage
through the gap are from the previous version of this pull request and from my [#321036](https://github.com/lefttosolve2/open-math-agents/pull/321036). The transfer operator and everything that uses it are new.

In #324851 the history is described as follows. The program and proof adapt the Apache-2.0 contribution of rongou in [#298029](https://github.com/lefttosolve2/open-math-agents/pull/298029), revision `3e8ed3a7002a29cc18284a9d08eb0ad31b923131`. That work adapted both code and proof from **jaykobdetar** in [PR 266785](https://github.com/lefttosolve2/open-math-agents/pull/266785), commit `1ee417423d6463384ccb9ce7acc679d21d180f7a`, Git blobs `2fd916d146fa4f0684ebfe7ddec60b0a772d6628` and `5c9b175c7fe6551868b8ef77ab464a74f08c64fd`. In particular I retain the section, trapping, separatrix and lens arguments, the use of pressure inequalities for coverings and crossings, the construction from a basin arc, and the slicing proof. The previous author corrected the sign of the first graph derivative in the exposition. The numerical comparison there uses absolute bounds.

Rongou also reused the exponent calculation [PR 297962](https://github.com/lefttosolve2/open-math-agents/pull/297962), including tapered inverse comparisons, arrival slopes, transverse Taylor bounds, signed interpolation and array layout optimizations. That calculation adapts **7fff-zip** in [PR 295020](https://github.com/lefttosolve2/open-math-agents/pull/295020), blob `043608ce89589aafc637f259ab76df86f03291fe`. Both lines of work use **jaykobdetar** in [PR 266324](https://github.com/lefttosolve2/open-math-agents/pull/266324), blob `f310323d52195f444855e1b13b2b5bd744847289`, and the original interval flow verifier by **skippyssk**, [PR 239302](https://github.com/lefttosolve2/open-math-agents/pull/239302), blob `e6757618e46ae52a707bf95eae8d08655d756dec`. PR 266785 also credits [PR 250515](https://github.com/lefttosolve2/open-math-agents/pull/250515), [PR 220047](https://github.com/lefttosolve2/open-math-agents/pull/220047) and [PR 225127](https://github.com/lefttosolve2/open-math-agents/pull/225127) for motivation. All numerical inequalities used here are recomputed in `run.py`.

## Section and coordinates

Use the downward section $`z=27`$ and orthonormal coordinates
```math
 (x,y)=s(44,117)/125+t(117,-44)/125 .
```
Fold the left return by the symmetry $`(x,y,z)\mapsto(-x,-y,z)`$. Use the strip
$`-9.75\le s\le 9.45`$, $`|a|\le0.003`$, $`a=t-t_0(s)`$. In this description the code's binary64 constants are taken as exact.
The polynomials $`t_0,m_s`$ are given explicitly in `make_ribbon`. They and the trial center $`s_\Gamma=0.0569858`$ (`s_gam`) were
obtained by rounding numerical fits. The proof makes no accuracy assumption about the fits, and $`m_s`$ only serves to propose
frames for the integrator. The program checks that the two symmetry copies of the strip are disjoint by $`t_0(s)+t_0(-s)>2`$.

The tangent cone is within $`4.5`$ degrees of $`(1,t_0'(s))`$. Its slopes are bounded by tangent addition. For a folded derivative $`J`$ of the return $`(s,t)\mapsto(s_1,t_1)`$ and a slope $`m`$, take the image slope to be $`(J_{21}+J_{22}m)/(J_{11}+J_{12}m)`$. Both the forward cone and strict trapping in the strip are checked, either directly or using the intermediate exit wall. The section is transverse, as verified using $`xy-72`$.

A **cone curve** is a piecewise smooth curve in the strip with tangents in the cone, hence a graph over $`s`$. Along it
$`f'=ds_1/ds=J_{11}+J_{12}m`$. The program checks that this is not zero for any slope of the cone. So it has one sign on each side of the cut, and this is the sign that it has on the curves $`T_b`$ below: $`s_1`$ increases away from the cut, on the left with decreasing and on the right with increasing $`s`$. Everywhere in the strip and for all slopes of the cone
```math
 |f'|>1.0003 .
```
Whether an image is reflected is decided by the side on which the orbit has turned (`wing`, the sign of $`x`$ at the lowest point), and then the image is checked to lie in the strip. Since the two copies of the strip are disjoint, this is the only representative there.

### Flow enclosure outside the central strip

The main components inherited from [the original certificate](https://github.com/lefttosolve2/open-math-agents/pull/239302) are the interval integration routines and the analytic saddle comparison. All required enclosures are recomputed. `bulk` treats the strip at distances above $`0.30`$ from $`s_\Gamma`$ by direct returns. In the collar between distances $`0.00025`$ and $`0.30`$ the first leg reaches a wall of the saddle cylinder described below. After reflection if necessary, the last leg uses a common table of wall rectangles. `rectangle_covered` checks whole rectangles by slicing at tile endpoints. The derivatives compose via
```math
 D^2(B\circ A)[v,w]=D^2 B[DAv,DAw]+DB\,D^2A[v,w].
```
Time gradients compose by addition with the second gradient pulled back through the first derivative. The lists of input rectangles start with adjacent shared boundaries. Bisection retains both children and every covering pass must finish with no unproved rectangle.

Here are details for auditing the integrator. For the vector field $`F`$, the variational equations used with the state $`X`$ are
```math
 \dot M=DF(X)M,\qquad
 \dot H_{ab}=DF(X)H_{ab}+D^2F[M_a,M_b].
```
Taylor coefficients follow by ordinary convolution of the two quadratic products of the field, with division by $`j+1`$ at step $`j`$. Computing the remainder coefficient over a whole-step enclosure bounds the Lagrange remainder. The preliminary enclosure uses the integral equation with a strict box inclusion, with linear bounds for the variations. The Lohner representation keeps the state and derivative remainders in moving linear frames. A proposed frame $`Q`$ is just a matrix of exact floats. If $`\epsilon=\|Q^TQ-I\|_\infty<1`$, then
$`Q^{-1}=(I+Q^TQ-I)^{-1}Q^T`$, so the correction to $`Q^T`$ is bounded columnwise by $`\epsilon/(1-\epsilon)`$ times the maximum modulus in that column. The mean-value improvement for a derivative uses a center derivative plus the second derivative enclosure times the initial displacement.

The optional change of initial variations by $`c_a F`$ amounts to flowing the initial point an additional linear time $`\sum c_a \xi_a`$ in the input coordinates. The corresponding second initial variation is $`c_a DF\,B_b+c_b DF\,B_a+c_ac_b DF\,F`$, with $`B`$ the trial input basis. It leaves the projected return and its derivatives unchanged, and one adds $`c`$ back to the return-time gradient. For mean value tightening at fixed time the derivative of $`M_a`$ with respect to the unshifted input coordinate $`b`$ is $`H_{ab}-c_b DF\,M_a`$. All basis changes use the actual input matrices, with their inverses enclosed.

For a section with normal $`n`$ at exit, the first time derivative is $`T_a=-n^TM_a/(n^TF)`$ and the projection is $`P=I-Fn^T/(n^TF)`$. The two return derivatives are $`PM`$ and
```math
 P(H_{ab}+DF\,M_a T_b+DF\,M_b T_a+DF\,F T_aT_b).
```
The crossing interval has opposite endpoint signs and a one-signed normal derivative, and is narrowed using interval Newton steps. The state projection uses the mean value theorem along the flow, with ratios of the other field components to the normal component over the crossing tube. To exclude an earlier downward section hit, `no_return` checks every advancing enclosure. It must miss the section, cross only upwards, or start at or below the section and have strictly negative normal velocity at that level. For the wall center test it can also end strictly above with strictly negative normal velocity at that level. A downward crossing would then require a later upward one inside the same step. On the initial descent to the lid or wall only the cases keeping the orbit below the section are used. The saddle and the final bracket of the wall leg stay below it. Failed candidate data never supply a flow bound.

## The central strip

These are details of the saddle comparison used in `saddle_cylinder`, `core_entry`, `core_exit` and `collar`. Write $`\alpha,\delta=(-11\pm\sqrt{1201})/2`$, $`c_1=1+\alpha/10`$, $`c_2=1+\delta/10`$, $`\gamma=10/\sqrt{1201}`$. With $`x=U+V,\ y=c_1 U+c_2 V`$, the vector field becomes
```math
 \begin{gathered}
 F_U=\alpha U-\gamma z(U+V),\qquad F_V=\delta V+\gamma z(U+V),\\
 F_z=q-\beta z,\qquad q=(U+V)(c_1U+c_2V),\quad\beta=8/3.
\end{gathered}
```
The core consists of the physical $`s`$ interval from $`s_\Gamma-0.00025`$ to $`s_\Gamma+0.00025`$ with the same rounded endpoints used to start the collar. The interval solver takes the core to $`z=5`$. Work in $`|U|\le 0.5`$, $`|V|\le 0.08`$, $`V^2/10\le z\le 5`$. The $`V`$ sides and top point inwards. On the lower face $`\dot z-V\dot V/5`$ is positive except at the origin. Indeed there it is at least $`2.18U^2-0.91|UV|+3.00V^2`$ by substitution, since $`z\le0.00064`$. The only possible exits are the two $`U`$ walls.

### Stable graph and times

For each $`(V,z)`$ in this base there is a unique staying point $`U=\psi(V,z)`$. For $`V\ne0`$, put $`R=U/V`$. It satisfies
```math
 R'=(\alpha-\delta-2\gamma z)R-\gamma z(1+R^2).
```
Use the cubic $`\eta_s(z)`$ with coefficients `a1,a2,a3`. On $`R=\eta_s(z)\pm0.005`$ the derivative of $`R-\eta_s(z)`$ points strictly out of the strip, by the assertion that follows the residual `res`. The residual at $`\eta_s`$ uses the bound for $`q`$ on the entire strip. Inside, $`V`$ decays exponentially with fixed sign. The two sets of initial ratios escaping through the respective sides are relatively open and contain the two endpoints. Connectedness gives a staying solution, which converges to zero by the equation for $`z`$. For $`V=0`$ take $`U=0`$.

Here are the uniqueness and regularity details. In the whole cylinder the tangent cone
$`|\xi_V|\le0.12|\xi_U|,\ |\xi_z|\le0.28|\xi_U|`$ is strictly invariant and $`|\xi_U|`$ expands at logarithmic rate at least `nu.l`. These are the differential inequalities on the two faces, checked after `nu` with the constants `cv,cz`. The difference of two trajectories satisfies the variational equation at their midpoint because $`F`$ is quadratic. Initial differences along $`U`$ therefore cannot stay bounded unless zero. The local stable manifold theorem gives a smooth stable sheet at the origin. Its pullback along a staying orbit is transverse to the $`U`$ direction by this same expansion. It gives the graph locally, including one-sided limits on the base boundary. To see the continuity used here, take limits of staying points and use uniqueness. All the constructed staying orbits converge uniformly into a local stable neighborhood by the exponential estimate above.

The slope bounds $`|\psi_V|\le S_V=0.08`$, $`|\psi_z|\le S_z=0.006`$ follow by propagating back from near zero. For $`A=(F_V,F_z)`$ and $`P=D\psi`$, differentiate $`F_U=P A`$ along the graph to get
$`\dot P=D_{V,z}F_U+(\partial_UF_U)P-P(D_{V,z}A+A_U P)`$.
The tests for `Sv,Sz` give strictly outward flow for this equation on each face in forward time. The tangent plane is horizontal in these graph coordinates at the origin.

With $`w=U-\psi(V,z)`$, subtraction of the graph equation gives $`\dot w=\mu w`$, where
```math
 \mu=\alpha-\gamma z-\psi_V\gamma z-
 \psi_z[c_1(U+\psi)+(c_1+c_2)V].
```
The bounds of `mu` are positive. The lid coordinate $`w_0`$ changes sign across the core and is strictly increasing along cone curves: $`dw_0/ds>0`$ is the first assertion of `core_exit`. Thus a cone curve that spans the core has a single cut point, and the cut meets the strip in the core only. Off the cut the transit time satisfies
```math
 \frac{\log((0.5-\|\psi\|_\infty)/|w_0|)}{\mu_+}
 \le T\le \frac{\log((0.5+\|\psi\|_\infty)/|w_0|)}{\mu_-}.
```
The lower bound evaluated at the maximum possible $`|w_0|`$ gives `core.T`. Scalar comparison gives the exit ranges for $`z,V`$. In particular for $`c=-\delta-5\gamma>0`$ take $`v_e=5\gamma(0.5)/c`$ and use
$`|V(T)|\le v_e+(\max(v_e,\sup|V(0)|)-v_e)e^{-cT_{\min}}`$.
Taking this maximum is important when the lid bound is smaller than $`v_e`$.

### Expansion

Parametrize an input arc by $`s`$. At the lid start $`\xi=\partial_s X`$ with $`\xi_z=0`$, and set $`\Omega=F\wedge\xi`$ in component order $`(Uz,UV,Vz)`$. Along the flow at fixed time,
```math
 \dot\Omega=
 \begin{pmatrix}
 J_{UU}+J_{zz} & J_{zV} & J_{UV}\\
 J_{Vz} & J_{UU}+J_{VV} & -J_{Uz}\\
 J_{VU} & -J_{zU} & J_{VV}+J_{zz}
 \end{pmatrix}\Omega=B\Omega,\qquad J=DF .
```
The code checks the initial tangent cone above and the wedge cone $`|\Omega_2|\le0.35|\Omega_1|`$, $`|\Omega_3|\le0.25|\Omega_1|`$. Face inequalities, checked after `omega` with the constants `k1,k2`, give invariance. The logarithmic rates of $`|\xi_U|,|\Omega_1|`$ are denoted by $`\nu,\omega`$ with the respective bounds `nu,omega` in `sad`. At the positive wall $`z_w'=\Omega_1/F_U`$, and $`dV_w/dz_w=\Omega_2/\Omega_1`$. For the negative wall reflect first and reverse the input parameter. We work from the cut outwards. Let $`k=ds_1/dz_w`$ for the last leg on the exit curve. The wall table verifies $`k\ne0`$, hence
```math
 |f'|=\frac{|k\,\Omega_1(T)|}{F_U(T)}\ge C_-e^{\omega_-T}.
```
Here the bound $`C_-`$ (`core.pref`) uses $`|\Omega_1(0)|=|F_z(0)\xi_U(0)|`$. In particular $`|f'|>330`$ in the core (`core.df`), and $`|f'|\to\infty`$ at the cut.

### The return of the origin

`tip` encloses the first return of the unstable manifold of the origin. Consider the set $`|U|\le1/2`$, $`b_1U^2\le z\le b_2U^2`$, $`|V|\le aU^2`$ with $`(a,b_1,b_2)=(0.0003,0.0825,0.0835)`$. Near the origin the local unstable manifold satisfies $`V=O(U^3)`$, $`z=c_1U^2/(2\alpha+\beta)+O(U^3)`$, and this coefficient lies between $`b_1`$ and $`b_2`$. The three assertions of `tip` say that the flow points into the set at its faces $`z=b_1U^2`$, $`z=b_2U^2`$, $`|V|=aU^2`$. So both branches stay in this set until $`|U|=1/2`$. They are followed from the small rectangle at $`|U|=1/16`$ to the section. With the reflection both have the same first return, at a point $`(s_*,t_*)`$ with
```math
 -9.6509036\le s_*\le-9.6509022 .
```
When a point approaches the cut from one side, its return tends to this point (see "Which points must be covered?" below). Every point of the strip off the cut lies on a cone curve $`t-t_0(s)=`$const that goes to the cut, and $`s_1`$ increases along it away from the cut. Hence $`s_1>s_*`$ for all returns.

## Four curves and the tubes around them

Side 0 is the left and side 1 the right side of the cut. For a visit let $`i`$ be the side of the previous visit, $`j`$ the side of the visit before that one, and $`b=2i+j\in\{0,1,2,3\}`$. If the present visit is on the side $`e`$, the next visit has the number $`\mathrm{to}(b,e)=2e+i`$ (`target`).

The curve $`b`$ is $`t=T_b(s)`$, where $`T_b`$ is the sum of 61 Chebyshev polynomials in $`(s+0.12)/9.54`$ with the decimal coefficients `ARRIVAL[b]`. They are fits of the places where the points with the number $`b`$ arrive; nothing is assumed of them. `arrival_curves` expands these polynomials in exact integer arithmetic around 62 points and encloses the coefficients, so $`T_b`$ is one polynomial on the whole strip. `near_strip` proves $`|T_b'-t_0'|\le0.0185`$ and $`|T_b''-t_0''|\le0.0809`$ in the strip, and `tubes` proves $`|T_b-t_0|< 0.003`$ for $`-9.67\le s\le9.42`$. In particular the curves are cone curves there.

The numbers $`c_b`$ (`CUT`) are approximations of the points where the curves meet the cut. The gap of the curve $`b`$ is the interval $`|s-c_b|< 4\cdot10^{-13}`$ (`INNER`). The rest of $`[-9.67,9.42]`$ is covered on each curve by 983 cells
```math
 s=c_b+d\,e^{\xi},\qquad |\xi|\le h .
```
The sizes $`2h`$ and the orders $`p`$ of the series are listed in `ZONES`. The ends of the core are ends of cells, and the cells are small near $`s=-9.6509`$ and $`s=9.3046`$, the first two images of the cut.

### Returns along the four curves

Let $`X(\xi)`$ be the position at a fixed time of the orbit that starts at the point $`\xi`$ of a cell, and $`y_k=\partial_\xi^kX/k!`$. The vector field is $`F(X)=LX+B(X,X)`$ with a symmetric bilinear $`B`$, hence
```math
 \dot y_k=DF(y_0)\,y_k+\sum_{0< i< k}B(y_i,y_{k-i}),\qquad k=1,\ldots,p.
```
`step_orders` integrates this system by the scheme described above, with $`y_k\in M_k+QS_k`$ in the moving frame $`Q`$ of the state. The a priori bounds and the remainders are obtained order by order. Two sets are followed together: one contains the orbits of all points of the cell, the other one belongs to $`\xi=0`$ and is much thinner. Taylor's formula
```math
 y_k(\xi)=\sum_{m=k}^{p-1}\binom mk\xi^{m-k}y_m(0)+\binom pk\xi^{p-k}\,\tilde y_p,\qquad
 \tilde y_p\in\mathrm{hull}\{y_p(\xi'):|\xi'|\le h\},
```
component by component, improves the enclosures of the first set after each step (`around`, `tighten`).

The crossing of a surface $`g=c`$, $`g`$ linear, is treated in `cross_orders`. The time of crossing of all orbits is bracketed as above. Fix a point $`\xi_0`$ of the cell and write $`\eta=\xi-\xi_0`$. At the time when the orbit of $`\xi_0`$ crosses, the coefficients $`y_k`$ are bounded by their values at a nearby time, first by Gronwall's inequality and then twice by the integral equation. The Taylor coefficients in time of the solutions through these points are polynomials $`C_r(\eta)`$ modulo $`\eta^{p+1}`$. The crossing time $`\theta(\eta)=\theta_1\eta+\ldots+\theta_p\eta^p`$, counted from that of $`\xi_0`$, is found order by order from $`g(\sum_rC_r\theta^r)=c`$, and $`\sum_rC_r\theta^r`$ gives the coefficients of the crossing point. Before this, the family may be moved along the flow by a time $`\bar\theta(\eta)`$ with fixed numbers $`\bar\theta_k`$ as coefficients. This is another parametrization of the same orbits, and $`\bar\theta`$ is added to the result afterwards. With $`\bar\theta`$ from the set of $`\xi=0`$ the remaining $`\theta`$ is small and cancellations are kept.

Cells with $`|d|< 0.03`$ are followed to the wall $`|U|=1/2`$ and from there to the section, the others directly to the section. No earlier return is possible by the test `no_return` above. The results for each cell are enclosures of the Taylor coefficients in $`\xi`$ of the folded return $`(S_b,T_b^*)`$ and of the return time $`\tau_b`$: those of the orders below $`p`$ at $`\xi=0`$ and that of the order $`p`$ at all points of the cell. By Taylor's formula with Lagrange's remainder, for every $`\xi`$ there are numbers $`a_k`$ and $`a_k'`$ in these enclosures with
```math
 S_b=\sum_{k=0}^pa_k\xi^k,\qquad \partial_\xi S_b=\sum_{k=1}^pk\,a_k'\,\xi^{k-1} .
```
The program checks that the orbits turn on the side of the cell and that $`\partial_\xi S_b\ne0`$. It also bounds the distance $`|T_b^*-T_{b'}(S_b)|`$ of the image from the curve $`b'=\mathrm{to}(b,e)`$ and the difference of the slopes (`dist`, `turn`).

### The tubes

Take a point $`p=(s,t)`$ of the strip with the number $`b`$ on the side $`e`$, not in the gap, a slope $`m`$ of the cone at $`p`$, and the point $`p'=(s,T_b(s))`$ with the slope $`T_b'(s)`$. Suppose $`|t-T_b(s)|\le\rho`$ and $`|m-T_b'(s)|\le\delta`$. Let $`(s_1,t_1)`$ and $`m_1`$ be the image of $`p`$ and of the slope, and $`b'=\mathrm{to}(b,e)`$. On the segment from $`p`$ to $`p'`$ the boxes of `collar` and `bulk` give the derivatives of the return and of $`\tau`$. In the core thinner boxes $`|t-T_b(s)|\le\min(10^{-8},0.8|d|)`$ around each cell are used (`inner_boxes`). Integration over $`t`$ at fixed $`s,m`$ and then over $`m`$ gives (`transfers`)
```math
\begin{aligned}
 |s_1-S_b(s)|&\le A\rho,\\
 |t_1-T_{b'}(s_1)|&\le|T_b^*(s)-T_{b'}(S_b(s))|+E\rho,\\
 |m_1-T_{b'}'(s_1)|&\le|T_b^{*\prime}/S_b'-T_{b'}'(S_b)|+K\rho+D\delta,\\
 \bigl|\log|f'|(p,m)-\log|S_b'(s)|\bigr|&\le C\rho+M\delta,\\
 |\tau(p)-\tau_b(s)|&\le G\rho
\end{aligned}
```
with
```math
\begin{aligned}
 A&=\sup|\partial_ts_1|, & E&=\sup|\partial_tt_1-T_{b'}'(s_1)\,\partial_ts_1|,\\
 K&=\sup|\partial_t(m_1-T_{b'}'(s_1))|, & D&=\sup|\partial_mm_1|,\\
 C&=\sup|\partial_t\log|f'||, & M&=\sup|\partial_m\log|f'||,\qquad G=\sup|\partial_t\tau| .
\end{aligned}
```
Here $`\partial_mm_1=\det DP/(f')^2`$ and $`\partial_m\log|f'|=\partial_ts_1/f'`$, and the determinant is bounded by
$`|\det DP|=\exp(-(11+\beta)\tau)\,|F_z(\mathrm{in})/F_z(\mathrm{out})|`$. The suprema are over the segment and all slopes of the cone, and $`T_{b'}',T_{b'}''`$ are replaced by $`t_0',t_0''`$ with the errors above. Next to the cut the boxes are too wide for a good lower bound of $`|f'|`$. There it comes from $`S_b'`$ on the cell minus the possible change over the box (`low`), and
```math
 \partial_tt_1-T_{b'}'\,\partial_ts_1=\frac{\det DP}{f'}+(m_1-T_{b'}')\,\partial_ts_1
```
gives a second bound for $`E`$, where the slope at $`p'`$ is $`T_b'(s)`$ and $`m_1-T_{b'}'`$ is at most its value for $`p'`$ plus $`K\rho`$.

`tubes` iterates these inequalities 12 times (`ROUNDS`). It keeps $`\rho`$ and $`\delta`$ for each cell, and starts with the values that include the whole strip and the whole cone. In a step the new values on a cell $`y`$ are the maxima of the right hand sides over all cells whose image, widened by $`A\rho`$, meets $`y`$. The minimum with the old values is taken. Three cases are special.

* As long as $`\rho`$ is not below the height of the boxes in a cell of the core, this cell may return anywhere in the known image of the core, with any position in the strip and any slope of the cone. The program checks that this does not happen any more after the last step.
* A point that arrives over a gap has the bounds of the two neighbouring cells, which are made equal. The images are widened by three gaps, so that those which lie in a gap are not lost.
* Consider a point $`p`$ over the gap. At both ends of the gap the tube lies on one side of the cut (`inner_boxes` covers it there and finds the side), so the cone curve $`t-T_b=`$const through $`p`$ meets the cut over the gap. The image of the part between the cut and $`p`$ begins at $`(s_*,t_*)`$, and its slopes are those of images of cone directions from the core. They are listed with $`s_1`$ in the table `arrival_slopes`, from the boxes of the last leg and the wedge cone at the wall. So $`|m_1-T_{b'}'(s_1)|`$ is bounded by the maximum of $`|m-T_{b'}'|`$ over the table at $`s_1`$ (`lean`), and the distance from $`T_{b'}`$ by its integral from $`s_*`$ plus $`|t_*-T_{b'}(s_*)|`$. As $`s_1`$ increases along the curve, $`s_1`$ is at most the return of the end of the gap.

The result: **every point that has returned at least 12 times, over a gap or not, satisfies**
```math
 |t-T_b(s)|\le\rho_b(s),\quad |m-T_b'(s)|\le\delta_b(s),
```
for the slopes $`m`$ of the images of cone directions that have returned 12 times, and if it is not over the gap,
```math
 |s_1-S_b(s)|\le\kappa_b(s)=A\rho_b(s),\qquad
 |c(p,m)-c_b(s)|\le C\rho+M\delta+\tfrac{41}3G\rho .
```
Here $`c_b=\tfrac{41}3\tau_b+\log|S_b'|`$ is the cost along the curve. The last bound is the array `cost`. For $`0.1\le|s-c_b|\le3`$ it is below $`10^{-12}`$. It is 0.06 near $`s_*`$ and less than 0.25 next to the gaps.

### Passage through the gap

`gap_passage` and `gap_costs` bound the cost of a visit near the gap in both directions by the place $`s_1`$ of its return. They are valid at all points of the tubes with $`|s-c_b|\le1.7\cdot4\cdot10^{-13}`$. By the remark above the cone curve $`t-T_b=`$const through the point meets the cut over the gap. So its distance to the cut along this curve is less than $`\Delta=2.7\cdot4\cdot10^{-13}`$. All slopes of the cone are allowed here. Use the notation of the section "The central strip" and write $`T`$ for the time in the cylinder from the lid $`z=5`$ to the wall $`|U|=1/2`$, $`g_5=5\gamma`$, and $`\sigma=\sup|\eta_s|+0.005`$ (`ratio`), so that $`|\psi|\le\sigma|V|`$. Put $`W=0.5+\sup|\psi|\ge\sup|w|`$ and $`\mu_-=\inf\mu`$. Let $`r_V,r_U`$ be bounds of $`|V|,|U|`$ at the lid for the part of the core that meets the gaps. The values at the lid have $`\theta=0`$. We use $`|w(\theta')|\le e^{-\mu_-(\theta-\theta')}|w(\theta)|`$ for $`\theta'\le\theta`$, and $`|c_{12}|\le2\min(c_1,|c_2|)`$, $`|c_2|\le c_1`$ for $`c_{12}=c_1+c_2=0.9`$.

**1. Bounds in the cylinder.** From $`U=w+\psi`$ and $`0\le z\le5`$ follows $`|V|'\le-r|V|+g_5|w|`$ with $`r=-\delta-g_5(1+\sigma)`$, hence
```math
 |V|\le r_Ve^{-r\theta}+\varkappa|w|,\qquad |U|\le|w|+\sigma|V|,\qquad \varkappa=\frac{g_5}{r+\mu_-} .
```
Put $`Y=|U|+|V|`$ and $`\lambda=1+(1+\sigma)\varkappa`$. Then $`Y\le\lambda|w|+(1+\sigma)r_Ve^{-r\theta}`$, and (`square`)
```math
 \int_0^TY^2d\theta\le q_2:=\frac{\lambda^2W^2}{\mu_-}+\frac{(1+\sigma)^2r_V^2}{r} .
```
Since $`q\le c_1Y^2`$, variation of constants in $`\dot z=q-\beta z`$ gives
```math
 z\le(5+a_1)e^{-\beta\theta}+a_2w^2,\qquad a_1=\frac{2c_1(1+\sigma)^2r_V^2}{2r-\beta},\quad a_2=\frac{2c_1\lambda^2}{\beta+2\mu_-},
```
and with this bound in the term $`\gamma z|w|`$ of the inequality for $`|V|`$
```math
 |V|\le r_Ve^{-r\theta}+\bigl(v_1e^{-\beta\theta}+v_2w^2\bigr)|w|,\qquad v_1=\frac{\gamma(5+a_1)}{r+\mu_--\beta},\quad v_2=\frac{\gamma a_2}{r+3\mu_-} .
```

**2. Comparison with the unstable manifold.** Let $`z=h(U),\ V=k_u(U)`$ be the unstable manifold of the origin for $`|U|\le1/2`$. By the section "The return of the origin" $`b_1U^2\le h\le b_2U^2`$ and $`|k_u|\le aU^2`$. It is a graph since $`F_U/U>0`$ on it. The invariance equation gives $`h'=F_z/F_U`$ on it and $`|h'|\le h_1|U|`$ with `slope` $`=h_1`$. For $`D=z-h(U)`$ along any orbit, subtraction of the invariance equation $`h'F_U=F_z`$ at $`(U,k_u,h)`$ gives
```math
 \dot D=-\beta D+(V-k_u)\bigl(c_{12}U+c_2(V+k_u)+h'\gamma h\bigr)+h'\gamma(U+V)D .
```
The integral of $`|h'\gamma(U+V)|`$ is at most $`m=h_1\gamma q_2`$. By step 1 the second factor of the middle term is at most $`f_1|w|+f_2r_Ve^{-r\theta}`$, where, with $`c_{12}'=c_{12}+\tfrac14h_1\gamma b_2`$,
```math
 f_1=c_{12}'(1+\sigma\varkappa)+|c_2|\bigl(\varkappa+\tfrac a2(1+\sigma\varkappa)\bigr),\qquad f_2=c_{12}'\sigma+|c_2|\bigl(1+\tfrac a2\sigma\bigr),
```
and the first factor is at most
```math
 r_Ve^{-r\theta}+v_1e^{-\beta\theta}|w|+(v_2|w|+x)w^2+2a\sigma^2r_V^2e^{-2r\theta},\qquad x=2a(1+\sigma\varkappa)^2 .
```
Since $`D(0)=5-h(U(0))`$, variation of constants, term by term in the product, gives $`|D(\theta)-5e^{-\beta\theta}|\le n_1e^{-\beta\theta}+n_0`$ with
```math
\begin{aligned}
 n_0&=e^mf_1W^3\Bigl(\frac{v_2W}{\beta+4\mu_-}+\frac{x}{\beta+3\mu_-}\Bigr),\\
 n_1&=5(e^m-1)+e^m\Bigl(b_2r_U^2+f_1W\Bigl(\frac{r_V}{r-\beta}+\frac{v_1W}{2\mu_-}\Bigr)+f_2r_V\Bigl(\frac{r_V}{2r-\beta}+\frac{v_1W}{r}\Bigr)\\
 &\qquad+\frac{f_2r_VW^2(v_2W+x)}{r-\beta}+\frac{2a\sigma^2r_V^2(f_1W+f_2r_V)}{2r-\beta}\Bigr).
\end{aligned}
```
The values are $`n_0< 4\cdot10^{-6}`$ and $`n_1< 0.0075`$.

**3. A lower bound of the time.** Let $`L_w`$ (`core.most`) be a bound of $`|dw/ds|`$ at the lid for cone curves. Then $`|w(0)|\le L_w\Delta`$. From $`|w(T)|\ge0.5-\sup|\psi|`$ this bounds $`\int_0^T\mu`$ from below. On the other hand, with $`H_w=S_z[c_1(0.5+\sup|\psi|)+|c_{12}|\,0.08]`$ the formula for $`\mu`$ gives
```math
 \Bigl|\int_0^T\mu\,d\theta-\alpha T+\gamma\int_0^T(1+\psi_V)z\,d\theta\Bigr|\le H_wT,\qquad |\psi_V|\le S_V .
```
As $`z\ge D`$, the integral of $`z`$ is at least $`(1-e^{-\beta T'})(5-n_1)/\beta-n_0T'`$ for each $`T'\le T`$. Five iterations give $`T\ge T_*>1.98`$.

**4. The place of the return.** At the wall let $`y=5e^{-\beta T}`$. Step 2 gives $`z(T)-h(\tfrac12)=y(1\pm n_1/5)\pm n_0`$, and step 1 gives $`|V(T)|\le v_0+\tfrac15v_1Wy`$ with $`v_0=r_Ve^{-rT_*}+v_2W^3`$. The rectangle of all these $`(z,V)`$ and of the exit point of the unstable manifold is covered by boxes of the wall table. Let $`K_z,K_V`$ be the ranges of the derivatives of $`s_1`$ there. By the mean value theorem
```math
 s_1-s_*\in y\,\bigl(K_z(1\pm n_1/5)\pm\tfrac15K_Vv_1W\bigr)\pm\bigl(|K_z|n_0+|K_V|(v_0+a/4)\bigr) .
```
The last term is `offset`, less than $`8\cdot10^{-6}`$ in modulus, and the factor of $`y`$ is `factor`, between 0.464 and 0.474. So bounds of $`s_1`$ give bounds of $`y`$, that is of $`T`$. If $`s_1`$ can be too close to $`s_*`$, there is no upper bound of $`T`$.

**5. The cost.** Put $`P_j=\Omega_j/\Omega_1`$. The wedge equation gives $`\omega=(\log|\Omega_1|)'=\alpha-\beta-\gamma z+J_{zV}P_2+J_{UV}P_3`$ with $`J_{UV}=-\gamma z`$ and $`|J_{zV}|=|c_{12}U+2c_2V|\le2|c_2|Y`$. Write $`k_2,k_3`$ for the radii 0.35 and 0.25 of the wedge cone, and $`r_2,r_3`$ for positive lower bounds of $`\omega-(J_{UU}+J_{VV})`$ and $`\omega-(J_{VV}+J_{zz})`$ (`k1_rate`, `k2_rate`). The equations of the quotients, with $`|J_{Uz}|,|J_{Vz}|\le\gamma Y`$, $`|J_{VU}|=\gamma z`$ and $`|J_{zU}|=|2c_1U+c_{12}V|\le2c_1Y`$, give
```math
 |P_2|'\le-r_2|P_2|+\gamma Y(1+k_3),\qquad |P_3|'\le-r_3|P_3|+\gamma z+2c_1Y|P_2| .
```
So $`|P_2|`$ is at most $`k_2e^{-r_2\theta}`$ plus the convolution of $`e^{-r_2\theta}`$ with the last term, and the same holds for $`P_3`$. Let $`\|\cdot\|`$ be the norm of $`L^2(0,T)`$, $`s_2=\sqrt{q_2}`$ and $`z_m=5+a_1+a_2W^2\ge\sup z`$. The norm of a convolution with $`e^{-r\theta}`$ is at most $`1/r`$ times the norm of the function, hence
```math
 \|P_2\|\le p_2:=\frac{k_2}{\sqrt{2r_2}}+\frac{\gamma(1+k_3)s_2}{r_2},\qquad
 \|z\|\le z_2:=\frac{5+a_1}{\sqrt{2\beta}}+\frac{a_2W^2}{\sqrt{4\mu_-}},
```
and by the Cauchy–Schwarz inequality
```math
 \int_0^T|J_{zV}P_2|\,d\theta\le2|c_2|s_2p_2,\qquad
 \int_0^T\gamma z|P_3|\,d\theta\le\frac{\gamma}{r_3}\bigl(\gamma z_2^2+z_m(k_3+2c_1s_2p_2)\bigr) .
```
The sum of the two bounds is `more`, about 0.052. By step 2 and $`0\le\int h\le b_2q_2=:n_2`$
```math
 Z=\int_0^Tz\,d\theta\in(1-e^{-\beta T})\frac{5\pm n_1}\beta\pm n_0T+[0,n_2] .
```
Let $`t_{\rm legs}`$ be the time from the section to the lid plus that from the wall to the section, and $`C_0=|k\,F_z(0)\,\xi_U(0)|/F_U(T)`$ the factor in $`|f'|=C_0\exp\int_0^T\omega`$. Both are enclosed by the tables of the first and the last leg; for $`F_U(T)`$ the bounds of step 4 are used. Since $`41/3-\beta=11`$,
```math
 c\in\tfrac{41}3\,t_{\rm legs}+\log C_0+(\alpha+11)T-\gamma Z\pm\mathtt{more} .
```
Both ends of the right side increase with $`T`$, because their derivatives are at least $`\alpha+11-\gamma(5+2n_1+n_0)>20`$. So the bounds of $`T`$ from step 4 and $`T\ge T_*`$ give the bounds of $`c`$.

## Pasts on the curves

Write $`\hat S_b^e`$ for the function $`S_b`$ on the side $`e`$ of the cut. It increases with the distance from the cut. Let $`\ell`$ (`cut_level`) be a number near the returns from the distance $`1.5\cdot4\cdot10^{-13}`$, and $`X_b=[\underline s,e_b]`$ the interval of the curve $`b`$ on which the function $`H`$ will be defined.

**Predecessors.** Let $`y\in X_{b'}`$ be a point on the curve $`b'=2e+i`$, and $`j\in\{0,1\}`$. Its $`j`$-th predecessor $`x_j(y)`$ on the curve $`b=2i+j`$ is

* the point $`x`$ of $`X_b`$ on the side $`e`$ with $`S_b(x)=y`$, if $`y\ge\ell`$ and there is such a point,
* the point $`c_b`$, if $`y<\ell`$. This stands for the visits to the gap.

A point of the strip with the number $`b'`$ came from the side $`e`$ with the number $`2i`$ or $`2i+1`$. Given $`y`$ and the sides of a past, the sequence of predecessors $`y_N=y,y_{N-1},\ldots`$ on the curves $`b_N,b_{N-1},\ldots`$ is determined as long as it exists.

**The safety distance.** `safety` computes a number $`\pi`$ (`P`) for each cell such that
```math
 \pi\ \ge\ \frac{\kappa+\max\pi(\text{cells that meet the image, widened by }\kappa)}{\min|S_b'|} .
```
Here $`\kappa`$ and $`\min|S_b'|`$ are taken over the cell and the two next cells on both sides. If the image meets a cell next to a gap or a gap, at least $`1.7\cdot4\cdot10^{-13}`$ is taken for $`\pi`$ there. The program checks that $`\pi`$ is less than 1.9 times the width of each of these cells and, next to the gaps, less than $`0.1\cdot4\cdot10^{-13}`$.

*Let $`p_{k}`$, $`J\le k\le N`$, be successive returns of a point that has returned $`J\ge22`$ times before $`p_J`$, over $`s_k`$ and with the numbers $`b_k`$. Then the predecessors $`y_N=s_N,y_{N-1},\ldots,y_J`$ for these sides exist, and $`|s_k-y_k|\le\pi(s_k)`$, or $`|s_k-c_b|\le1.7\cdot4\cdot10^{-13}`$ if $`y_k=c_b`$.* To see this, go from $`k+1`$ to $`k`$. If $`y_{k+1}\ge\ell`$, then $`p_k`$ is not over the gap, and
```math
 |S_b(s_k)-S_b(y_k)|\le|S_b(s_k)-s_{k+1}|+|s_{k+1}-y_{k+1}|\le\kappa+\pi(s_{k+1}) .
```
With the lower bound of $`|S_b'|`$ between the two points this is the claim; the bound of $`\pi`$ by the widths of the cells shows that no other cells come in. If $`y_{k+1}<\ell`$, the same inequality at the distance $`1.5\cdot4\cdot10^{-13}`$ shows that $`p_k`$ is at most $`0.1\cdot4\cdot10^{-13}`$ farther from $`c_b`$. The point $`y_k`$ exists in $`X_b`$ by `domain`: This function first computes numbers $`r_b`$ such that all points which have returned 22 times have $`s_*\le s\le r_b`$. It starts with the bounds from `tubes` and uses ten times that $`S_b+\kappa_b`$ increases away from the cut. Then it checks that the points $`y_{k+1}`$ are smaller than the returns of the ends of $`X_b`$.

**The cost.** With the derivative of $`c_b`$ on the cells `safety` also gives numbers $`\epsilon`$ (`error`) with
```math
 |c(p_k)-c_b(y_k)|\le\epsilon(y_k)
```
for the slopes of images of cone directions that have returned 12 times. If $`y_k=c_b`$ is the point of a gap, `gap_costs` gives bounds of $`c(p_k)`$ from $`s_{k+1}\in y_{k+1}\pm\pi`$. In all cases write $`c^-\le c(p_k)\le c^+`$ for these bounds. They depend only on $`y_{k+1}`$ and $`b_k`$; at a common end of two cells take the worse of the two values.

## The function on the curves

`mesh` divides each $`X_b`$ into pieces, and `eigenfunction` computes, in ordinary floating point, a number $`q_0`$ and on each piece two polynomials $`a_0,a_1`$ of degree 10 with
```math
 a_j(y)\approx e^{-q_0c(x_j(y))}H(x_j(y)),\qquad H=a_0+a_1 .
```
Nothing is assumed of them. At the point $`s_*`$ and all its images $`H`$ has singularities like a power with the exponent $`q_0(\alpha+11)/\beta=0.54`$; the pieces are small there and have ends at the images of the ends of the first ones. On the first piece, which contains $`s_*`$, $`H`$ is constant.

`compare` proves bounds for each piece $`r`$ and each $`j`$. The pieces are enlarged on both sides by a small number (`leeway`, $`10^{-7}`$ to $`10^{-10}`$), with the same polynomials, so that it does not matter how the ends are rounded: if $`y`$ is in an enlarged piece $`r`$, then $`x_j(y)`$ is in an enlarged piece $`p`$ that the program has compared with $`r`$. For this the set of the $`x_j(y)`$ is cut into parts at the ends of the cells and of the pieces. On a part, in the variable $`\xi`$ of the cell around the middle of the part, $`S_b(\xi)`$, the cost $`c_b(\xi)`$, $`e^{-q_0c_b}H(x(\xi))`$ and $`a_j(S_b(\xi))`$ are power series with interval coefficients that hold at each point of the part (`tmul`, `tlog`, `texp`, `tpoly`). The supremum of the difference of the last two, divided by the minimum of $`a_j`$, is the relative error. The gap is compared in 16 parts of each piece. The results are numbers with
```math
 e^{-q_0c^-}H(x_j)\le a_j(y)\,e^{v^+},\qquad e^{-q_0c^+}H(x_j)\ge a_j(y)\,e^{-v^-},\qquad c^-\ge c_{\min}
```
for all $`y`$ in the enlarged piece $`r`$ with $`x_j(y)`$ in the piece $`p`$. Away from the gap $`v^\pm`$ is the relative error plus $`q_0\epsilon`$. The program also notes whether there are no points $`x_j(y)`$ at all for the piece (`none`; then it checks that $`a_j=0`$), or not for all $`y`$ (`free`). It checks that $`H>0`$ on all pieces.

### Two inequalities

`inequality` looks for numbers $`g_r`$ on the pieces. In the following sums $`x_j=x_j(y)`$ and $`g(x_j)`$ is the number of the piece $`p`$ with which $`y`$ is compared.

1. For $`q_+=q_0+\delta_+`$: $`g>-1`$ and for some $`\theta<1`$, for all $`y`$ in the enlarged pieces
```math
 \sum_je^{-q_+c^-(x_j)}H(x_j)(1+g(x_j))\le\theta\,H(y)(1+g(y)) .
```
2. For $`q_-=q_0-\delta_-`$: $`g\le1`$, not always $`1`$, and for some $`\theta>1`$, for all $`y`$ in the enlarged pieces with $`g(y)<1`$
```math
 \sum_je^{-q_-c^+(x_j)}H(x_j)(1-g(x_j))\ge\theta\,H(y)(1-g(y)) .
```
Here only such $`j`$ are used for which $`x_j(y)`$ exists and has a finite $`c^+`$ for all $`y`$ in the enlarged piece. The pieces with $`g<1`$ are called **live**.

For the proof of 1 let $`P_j=a_j/H`$, $`P_0+P_1=1`$, with ranges on the pieces from `shares`. By the bounds above the left side is at most $`H(y)\sum_jP_j(1+w_j)`$, if $`1+w_j\ge e^{v^+-\delta_+c_{\min}}(1+g_p)`$ for all $`p`$ compared with $`r`$. So it is enough that $`P_0w_0+P_1w_1< g_r`$, which is checked at the two ends of the range of $`P_1`$, with a surplus of at least $`10^{-14}`$. For 2 the same works with $`1-w_j\le e^{-v^-+\delta_-c_{\min}}(1-g_p)`$, and $`w_j=1`$ for the $`j`$ that are not used. The numbers $`g`$ come from 300 iterations $`g\leftarrow P_0w_0+P_1w_1`$, in case 2 with the minimum with 1. They are less than $`10^{-5}`$ on more than half of the pieces, which carry nearly all of the weight, and up to 0.44 near $`s_*`$ and its first images, where the errors of the cost are large. The least $`\delta_\pm`$ for which this works are found by bisection.

The live pieces of each curve begin $`9.4\cdot10^{-5}`$ to the right of $`s_*`$ and end less than $`1.8\cdot10^{-4}`$ before the end of $`X_b`$; only 68 of the 4353 pieces are not live.

## Which points must be covered?

Denote the folded first return by $`P`$. It is a smooth local diffeomorphism off the cut with the section determinant given above. It is injective there. To compare two preimages of the same point, reflect the orbits if necessary to end at the same actual section point. The previous downward hit must be the same by uniqueness of solutions and the first-return property. The disjoint copies of the strip then specify the same representative. This argument applies to all finite regular histories.

The following observations deal with unbounded return times and with the use of the actual attractor.

* Both unstable separatrices enter the saddle cylinder in negative time. Indeed locally $`V=O(U^2)`$ and $`z=c_1 U^2/(2\alpha+\beta)+o(U^2)`$ by the smooth unstable manifold and its invariance equation. They have nonzero $`w`$ and so leave through the walls. On either exit $`|V|\le v_e`$, $`z\le\sup q/\beta`$, by comparison from arbitrarily far back. The code explicitly checks these limits fit the table for core exits. Thus the first downward hits are strictly inside the strip after folding, as are the subsequent hits as long as they occur. If a cut is reached the orbit tends to zero without any further return.
* A full past in the closed cylinder must approach zero. Indeed $`w`$ decays exponentially backwards. In forward time
```math
 \dot V=[\delta+\gamma z(1+\psi/V)]V+\gamma z w
```
with the quotient extended at zero and the coefficient bounded above by a strictly negative constant by the stable graph bounds. Variation of constants from $`-\infty`$ shows $`V\to0`$ in the past, hence also $`U\to0`$ and, by the scalar $`z`$ equation, $`z\to0`$. Such a point is in $`W^u(0)`$.
* Approaching the cut from one side forces the transit time to tend to infinity. By compactness any limit exit has a full past in the cylinder. It is the unique first exit of the corresponding separatrix, since each local branch is one orbit and the wall is outward transverse. The final, regular leg therefore gives a **single limit point** for $`P`$ on that side of the cut, independent of where the cut is approached. For further applications of $`P`$, one can continue taking limits recursively with prescribed sides, if such an itinerary occurs.

Let $`K`$ be the closure of the folded downward hits of the two separatrices. Every point of $`\Lambda`$ on the downward section belongs to $`K`$ or its reflection by transversality and approximation by separatrix points. Conversely those two compact sets belong to $`\Lambda`$ by symmetry and closure. In fact the entire attractor is covered by $`W^u(0)`$ and the images of these two sets under flow times $`[0,j]`$, $`j=1,2,\ldots`$. To see this, pass to limits of separatrix points. Bounded times from the preceding hit are covered directly. Before the first hit the only extra limit is zero. For unbounded times since a hit, the outer returns and initial legs take bounded time. Inside the saddle the limit must have a full past there, and on the bounded last leg it is a finite-time image of such a limit. The same argument works in a final nonreturning passage. This proves the covering assertion without a bound on the longest near-singular transit.

## The upper estimate

The first hits and all returned points are contained in a compact subset of the interior of the strip by the strict tests on finitely many boxes, including the wall boxes. Cover this subset by the interiors of finitely many small closed lenses in the strip. Each boundary is two cone graphs meeting at their ends. For example, in $`(s,a)`$ take small opposite tents with slopes of modulus below $`0.02`$ around a constant residual. Corners are harmless since the graphs are piecewise smooth.

Let $`J=22`$. Fix a lens and a word $`\sigma`$ of $`N>J`$ sides. Use the open subset of its interior following the prescribed regular branches, and write $`E_\sigma`$ for its $`P^N`$ image. On each initial cone graph the set following these branches is an interval, possibly empty, up to choices at the ends. Indeed each graph crosses the cut at most once by the sign change and the strict derivative of $`w_0`$ in the core. Its image on one side is again a cone graph, possibly with reversed orientation. This proves the assertion by induction. The frontier of $`E_\sigma`$ lies in the closures of the images of the two corresponding boundary intervals and at most $`N`$ additional points. For a convergent sequence of images, take convergent initial points in the closed lens. A regular limit from the interior gives an interior image by local invertibility. A regular limit on the lens boundary gives one of the graphs. If the limit first meets the cut at step $`k< N`$, the remaining image limit is a single point for that $`k`$ and prescribed word by the one-sided extension above. This includes limit points starting on a corner or on the cut.

**The width.** Let $`W_\sigma(y)`$ be the length of the slice $`\{t:(y,t)\in E_\sigma\}`$. Outside a finite set $`Z`$ of numbers $`y`$ (the ends of the two graphs and the additional points) the slice is a bounded open set of the line with at most two boundary points, one on each graph. So it is empty or the interval between the two graphs. At $`y_0\notin Z`$ it cannot change from one case to the other unless the two graphs meet: limits of points of $`E_\sigma`$ over $`y_0`$ that are not in $`E_\sigma`$ are in the frontier, which has at most two points over $`y_0`$. The same argument works at the numbers in $`Z`$, over which the frontier is finite too: all but finitely many of the points strictly between the one-sided limits of the two graphs are in the open set $`E_\sigma`$, so that the slices on both sides of $`y_0`$ have the same limit of $`W_\sigma`$. Hence $`W_\sigma`$, corrected at the points of $`Z`$, is a continuous function on the line with bounded support. Cone graphs have slopes bounded by a constant, so $`W_\sigma`$ is Lipschitz with a constant $`L`$ that does not depend on $`\sigma`$ and $`N`$.

**Bound of the width.** Foliate the lens by the graphs $`a=`$const and let $`y\notin Z`$. Each graph has at most one point $`p_0(a)`$ that follows $`\sigma`$ and has $`P^Np_0(a)`$ over $`y`$. The derivative of the height $`t`$ of this image with respect to $`a`$ is $`\det DP^N/(ds_N/ds_0)`$, where $`ds_N/ds_0`$ is taken along the graph; in the coordinates $`(s,a)`$ areas are the same as in $`(s,t)`$. The two end normal velocities in the determinant are bounded above and away from zero. With $`T`$ the total time and the costs $`c_k`$ at the visits $`k=0,\ldots,N-1`$ for the slopes of the images of the graph,
```math
\begin{aligned}
 W_\sigma(y)&\le\int\Bigl|\frac{\det DP^N}{ds_N/ds_0}\Bigr|da\le C\sup_{p_0}\,e^{-(41/3)T}\Bigl|\frac{ds_N}{ds_0}\Bigr|^{-1}\\
 &=C\sup_{p_0}\exp\Bigl(-\sum_{k=0}^{N-1}c_k\Bigr)\le C\exp\Bigl(-\sum_{k=J}^{N-1}c^-_k\Bigr).
\end{aligned}
```
In the last step the first $`J`$ costs are omitted. They are positive by expansion and positive return time. At the other visits the point and the direction have returned at least 22 times. So the predecessors $`y_N=y,y_{N-1},\ldots,y_J`$ of $`y`$ for the word $`\sigma`$ exist and the numbers $`c^-_k=c^-(y_k)`$ are lower bounds of $`c_k`$. They are the same for all $`p_0`$, since they depend only on $`y`$ and $`\sigma`$.

**Sum over the words.** Let $`G=H(1+g)`$ with the numbers $`g`$ of the first inequality. It lies between two positive constants. Start with a piece that contains $`y`$ and apply the inequality $`N-J`$ times. This gives
```math
 \sum_{(\sigma_J,\ldots,\sigma_{N-1}),\ b_J}\exp\Bigl(-q_+\sum_{k=J}^{N-1}c^-_k\Bigr)G(y_J)\le\theta^{N-J}G(y),
```
where the sum is over the sides and numbers for which the predecessors exist. So for each $`y`$, except for finitely many,
```math
 \sum_{|\sigma|=N}W_\sigma(y)^{q_+}\le C_1\theta^N,
```
because at most $`2^J`$ words have the same $`\sigma_J,\ldots,\sigma_{N-1}`$ and $`b_J`$.

**The cover.** Let $`\eta>0`$. Go through the set $`\{W_\sigma>0\}`$ from left to right: at the first point $`y`$ of the rest of this set (or a point of the set as close to it as we like) let $`\ell_y=W_\sigma(y)+\eta`$, take a box over $`[y-\eta',y+\ell_y/(2L+2)]`$ with a tiny $`\eta'`$, and go on behind it. On this interval $`W_\sigma\le2\ell_y`$, and the closure of $`E_\sigma`$ over it lies in a rectangle with both sides at most $`C_2\ell_y`$. On the other hand $`W_\sigma+\eta\ge\ell_y/2`$ on $`[y,y+\ell_y/(2L+2)]`$, hence
```math
 \sum_y\ell_y^{1+q_+}\le C_3\int_{-10}^{10}(W_\sigma+\eta)^{q_+}dy\le C_3\int_{-10}^{10}W_\sigma^{q_+}dy+20\,C_3\eta^{q_+} .
```
The number of boxes is finite since $`\ell_y\ge\eta`$. Points of the closure of $`E_\sigma`$ outside these boxes lie over points that are not in the closure of $`\{W_\sigma>0\}`$; there are none except those over $`Z`$, finitely many points of the frontier, which get boxes of side as small as we like. Choose $`\eta=\eta_N`$ with $`2^N\eta_N^{q_+}\to0`$ and sum over the words and the lenses. The total tends to zero with $`N\to\infty`$, and so do the sizes of the boxes, because $`\sup W_\sigma\to0`$ uniformly by the same bound. All hits with at least $`N`$ preceding hits belong to these images, so the finite closed covers also cover their limit points. The $`O(N)`$ earlier hits can be covered separately at exponentially small scale. This proves $`\dim_H K\le 1+q_+`$. A bounded-time flow image adds at most one by the Lipschitz map on the product with a compact interval (subdivide the time interval at each covering scale). The countable covering above and the one-dimensional unstable manifold give $`\dim_H\Lambda\le2+q_+`$.

## The lower estimate

### Curves that span the live pieces

*For each $`b`$ there is a compact arc of returned points in the tube $`b`$, in the basin of $`\Lambda`$, which is a cone curve whose $`s`$ covers all $`y\pm\pi(y)`$ for $`y`$ in the enlarged live pieces of the curve $`b`$.*

The program checks $`|f'|>1.0003`$ in the whole strip and $`|f'|>2.01`$ within the distance $`1.01h_0`$ of the core for $`h_0=0.2`$, for all slopes of the cone. The cut at residual zero is in the basin of $`\Lambda`$ since it tends to zero. Take a compact piece of the zero residual graph through this point inside the open basin, shorter than $`h_0`$ (lengths are measured in $`s`$). By finitely many returns and restrictions to subarcs we get an arc of length at least $`h_0`$ in one of the tubes: If an arc shorter than $`h_0`$ hits the cut, the longer of its two parts has at least half the length, and all of it is within the distance $`h_0`$ of the core, since the cut lies in the core. Trim a sufficiently small part to stay off the cut and the returned length still grows by a factor greater than $`1.0003`$. Arcs missing the cut grow directly. If an arc gets longer than $`h_0`$ before the 12th return, go on with a part that is shorter.

An arc of length at least $`h_0`$ that misses the cut grows by the same factor. The strip has length 19.2, so after finitely many returns the arc contains a cut point. This lies over the gap of its curve $`b`$, and on one side $`e`$ the arc reaches at least to $`c_b\pm0.499h_0`$. The return of this part lies in the tube $`\mathrm{to}(b,e)`$, comes arbitrarily close to $`s_*`$ and reaches at least to the return of $`c_b\pm0.499h_0`$ on the curve minus $`\kappa`$. For each of the 8 cases $`(b,e)`$ `spanning` follows this interval. From an interval $`[x,y]`$ on one side of the gap it goes to the interval between the returns of the ends, made smaller by $`\kappa`$; from one that contains the gap it goes to the two intervals from $`s_*`$ to the returns of $`x`$ and of $`y`$. It stops when for each of the four curves one of the intervals contains all $`y\pm\pi(y)`$ for the live pieces. The program checks that these numbers are larger than $`s_*`$.

### Every live past is realized

Let $`y_N`$ be in an enlarged live piece. A **live past** of $`y_N`$ is a sequence of predecessors $`y_{N-1},y_{N-2},\ldots`$ such that all steps are among those used in the second inequality and all $`y_k`$ are in enlarged live pieces.

*For every infinite live past of $`y_N`$ there is a point $`p_N\in\Lambda`$ exactly over $`y_N`$ with preceding hits $`p_{N-1},p_{N-2},\ldots`$ in $`\Lambda`$ on the same sides, in the tubes, and with $`|s(p_k)-y_k|\le\pi(y_k)`$, or $`\le1.7\cdot4\cdot10^{-13}`$ if $`y_k=c_b`$.*

First take a finite past $`y_N,\ldots,y_0`$. Write $`\pi_k`$ for $`\pi(y_k)`$, and for $`1.7\cdot4\cdot10^{-13}`$ if $`y_k=c_b`$. Start with an arc over $`[y_0-\pi_0,y_0+\pi_0]`$ as above on the curve of $`y_0`$. Suppose we have an arc of returns over $`[y_k-\pi_k,y_k+\pi_k]`$.

* If $`y_k\ne c_b`$, the arc does not meet the gap. Its return is a cone curve, and by the definition of $`\pi`$ the returns of its ends are at least $`\min|S_b'|\,\pi_k-\kappa\ge\pi_{k+1}`$ away from $`y_{k+1}=S_b(y_k)`$, on both sides of it.
* If $`y_k=c_b`$, the arc contains a cut point over the gap. On the side $`e`$ of the past, the points close to it return close to $`s_*`$. The end of the arc is $`0.2\cdot4\cdot10^{-13}`$ farther from $`c_b`$ than the point with $`S_b=\ell`$, so by the bound of $`\pi`$ next to the gaps its return is beyond $`\ell+\pi_{k+1}`$. The step is used in the second inequality only if $`c^+`$ is finite, and then `gap_costs` has shown $`y_{k+1}-\pi_{k+1}>s_*`$.

In both cases the return of a subarc covers $`[y_{k+1}-\pi_{k+1},y_{k+1}+\pi_{k+1}]`$ and lies over it. At the end take the point exactly over $`y_N`$. Its preceding hits are over the intervals $`[y_k-\pi_k,y_k+\pi_k]`$.

For an infinite past take these points for longer and longer finite parts, always with the same four first arcs, and a diagonal limit. In the second case above $`y_{k+1}-\pi_{k+1}-s_*`$ has a positive lower bound, as there are finitely many pieces. So all hits keep a distance from the cut that is bounded below by a positive constant, and there the return is continuous. Every hit of the limit belongs to $`\Lambda`$ since return times have a positive uniform lower bound and the first arc is compact in the basin. This uses neither an invariant foliation nor a claim that all points of the strip are attracted.

### The set E

Number the hits backwards from now on: $`p_0`$ over $`y_0`$ and the preceding hits $`p_1,p_2,\ldots`$ near $`y_1,y_2,\ldots`$. Let $`E'`$ be the set of all $`p_0\in\Lambda`$ with preceding hits $`p_k\in\Lambda`$, $`k\ge1`$, for which there are a $`y_0`$ in an enlarged live piece and an infinite live past of $`y_0`$ on the same sides with $`|s(p_k)-y_k|\le\pi_k`$ for all $`k\ge0`$. Here any live piece whose enlarged version contains $`y_k`$ and any closed cell that contains it may be taken at each step. $`E`$ is the subset with $`s(p_0)=y_0`$. The enlarged pieces and the cells are closed and there are finitely many, and $`p_1,p_2,\ldots`$ keep a positive distance from the cut. So $`E`$ and $`E'`$ are compact by the same diagonal argument. Let $`Q=P^{-1}`$. By the injectivity of $`P`$ the preceding hits are $`p_k=Q^kp_0`$, and $`Q`$ maps $`E'`$ into itself. Near each point of $`E'`$ it is the restriction of a smooth local inverse of $`P`$. The closure of the union of the complete flow orbits of $`E`$ and its reflection is a compact invariant subset of $`\Lambda`$. We estimate its dimension via $`E`$.

**The derivative of the inverse.** There is a number $`C_*\ge1`$ such that for all $`m`$ and $`p_0\in E'`$ with a past $`y_0,y_1,\ldots`$
```math
 \|DQ^m(p_0)\|\le C_*e^{B_m},\qquad B_m=\sum_{k=1}^mc^+_k ,
```
where $`c_k^+`$ is the upper bound of the cost of the visit $`p_k`$. To see this, choose two unit vectors in the cone at $`p_m`$ making a fixed positive angle. For each, the norm of the image under $`DP^m`$ is at most a fixed factor times the product of the expansions $`|f'|`$ along its images, because $`|ds|`$ is comparable to the norm on the cone. This product times $`e^{(41/3)T}`$ is the exponential of the sum of the costs with the slopes of these images. At the visits after the first 12 the vector has returned at least 12 times and the point infinitely often, so the cost is at most $`c^+_k`$. At the first 12 visits the cost is bounded since the distance from the cut is bounded below, and the numbers $`c_k^+`$ are positive, so they can be included. In the section plane the norm of the inverse is the norm of $`DP^m`$ divided by the absolute determinant $`\ge C^{-1}e^{-(41/3)T}`$.

**Local Lipschitz bounds.** Fix $`m`$. There is an $`\epsilon>0`$ with the following property: if $`p,p'\in E'`$ and $`|p-p'|<\epsilon`$, then the last $`m`$ sides of the pasts of $`p`$ and $`p'`$ are the same, and
```math
 |Q^mp-Q^mp'|\le2C_*e^{B_m(p)}|p-p'| .
```
Indeed the local inverse branch of $`P^m`$ at $`p`$ is defined and smooth in a ball around $`p`$, and there its derivative differs from that at $`p`$ by less than 1. In a smaller ball its values are so close to the hits of $`p`$ that they are on the same sides of the cut. By the injectivity of $`P`$ its value at $`p'`$ is $`Q^mp'`$. Radii that do for all $`p`$ exist by compactness.

### Measures on the slices

Let $`y_0=y`$ be in a live piece $`r`$ of the curve $`b`$. Choose for each $`y_k`$ and each step one piece $`p`$ with which the program has compared it. Then the steps with the probabilities
```math
 \frac{e^{-q_-c^+(x_j)}H(x_j)(1-g(x_j))}{\sum_{j'}e^{-q_-c^+(x_{j'})}H(x_{j'})(1-g(x_{j'}))},
```
with the sums as in the second inequality, define a Markov chain on live pasts, since steps to pieces with $`g=1`$ have the probability 0. Let $`\mu_y`$ be the distribution of the sequence of sides. Given $`y`$, the sides determine the past. The denominators are at least $`\theta H(1-g)`$ at the point $`y_k`$, so the cylinder of the first $`n`$ steps has the mass
```math
 \mu_y(\text{cylinder})\le C\theta^{-n}e^{-q_-B_n},
```
where $`C`$ is the quotient of the maximum and the minimum of $`H(1-g)`$ on the live pieces.

Let $`E_y`$ be the set of the points of $`E`$ over $`y`$ that belong to the curve number $`b`$. Each past in the support of $`\mu_y`$ is the past of a point of $`E_y`$. Choose $`m`$ with $`(2C_*)^{q_-}\theta^{-m}\le1`$ and then $`\epsilon`$ as above. For $`p\in E_y`$ whose sides begin with a cylinder of positive mass of $`Km`$ steps let
```math
 r_K(p)=\epsilon\prod_{i=0}^{K-1}\bigl(2C_*e^{B_m(Q^{im}p)}\bigr)^{-1}=\epsilon(2C_*)^{-K}e^{-B_{Km}(p)} .
```
*If $`p'\in E_y`$ and $`|p-p'|< r_K(p)`$, then the last $`(K+1)m`$ sides of $`p`$ and $`p'`$ are the same:* by induction $`|Q^{im}p-Q^{im}p'|<\epsilon`$ for $`i=0,\ldots,K`$. The mass of their common cylinder of $`Km`$ steps is at most
```math
 C\theta^{-Km}e^{-q_-B_{Km}(p)}=C\theta^{-Km}(2C_*)^{Kq_-}\Bigl(\frac{r_K(p)}\epsilon\Bigr)^{q_-}\le C\epsilon^{-q_-}r_K(p)^{q_-} .
```
Since $`c^+`$ is bounded on the finitely many parts used, $`r_K/r_{K+1}\le C_m`$. Now let $`U\subset E_y`$ have a diameter less than $`\varrho\le\epsilon`$, and let $`p\in U`$. If there is a $`K`$ with $`r_{K+1}(p)<\varrho\le r_K(p)`$ and a positive mass of the first $`(K+1)m`$ steps of $`p`$, then the sides of all points of $`U`$ begin with the first $`Km`$ sides of $`p`$, and this cylinder has a mass of at most $`C'\varrho^{q_-}`$. Otherwise all points of $`U`$ have their sides in a cylinder of mass 0. So for every cover of $`E_y`$ by sets $`U_n`$ with diameters less than $`\varrho_n\le\epsilon`$ the corresponding cylinders cover the support of $`\mu_y`$ up to a set of measure 0, and $`1\le C'\sum\varrho_n^{q_-}`$. Hence $`\dim_HE_y\ge q_-`$.

This holds for all $`y`$ in an interval. It yields $`\dim_H E\ge1+q_-`$ by slicing. Explicitly, if its $`(1+s)`$-measure were zero for $`0< s< q_-`$, integrate sums of diameters to power $`s`$ for balls of a fine cover meeting each slice. Each ball contributes on a coordinate interval of length at most a constant times its diameter. A sequence of covers of mesh tending to zero and summable $`(1+s)`$-cost would give zero $`s`$-measure on almost every slice, a contradiction. A transverse smooth flow box now adds one more dimension by the same argument, using a finite local cover of $`E`$. This proves $`\dim_H\Lambda\ge2+q_-`$.

## Numerical safeguards and replay

The interval operations assume IEEE binary64 round to nearest with gradual underflow. The padding $`2^{-51}|x|+2^{-1000}`$ on each side exceeds the errors for a basic operation and the padding itself and covers short products or sums of like-signed magnitudes with up to three rounding steps. The elementary functions for proof use convergent series with explicit tails and interval range reduction. Square roots for constants are bracketed by rational squaring. Polynomial fits, the function $`H`$, the number $`q_0`$, the ends of the pieces, preimages, proposed frames and the iterations for $`g`$ may use ordinary floating point. Their results enter the proof only as choices subject to interval tests. Assertions must be enabled; the program refuses to run without them.

The printed endpoints are $`2+q_0\mp\delta_\mp`$, computed exactly with fractions and rounded outward to 13 decimals.

`run.py` needs Python and NumPy, with no network, saved enclosures or external data. The diagnostic lines on the standard error stream give elapsed times, the numbers of boxes, cells, pieces and parts, $`q_0`$, $`\delta_\pm`$ with the surplus of the inequalities and the largest $`|g|<1`$, and the number of intervals that `spanning` has followed. The only line on the standard output is the JSON result. Run `python3 -I run.py` in the project image to reproduce it.
