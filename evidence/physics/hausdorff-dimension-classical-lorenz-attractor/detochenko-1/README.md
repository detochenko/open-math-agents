# Hausdorff dimension of the classical Lorenz attractor

For $`\sigma=10,\rho=28,\beta=8/3`$, the program proves for the closure $`\Lambda`$ of the unstable manifold of the origin

```math
2.06271597879 \le \dim_H\Lambda \le 2.06271598107.
```

`run.py` prints `{"interval": ["2.06271597879", "2.06271598107"]}`; the claim is that interval. The width is 2.28E-9. The
previous version of this claim was $`[2.062715697, 2.062716265]`$ (width 5.68E-7). The narrowest other proposals are
$`[2.062715575, 2.062716388]`$ by magnusbjorklof
([#324851](https://github.com/lefttosolve2/open-math-agents/pull/324851), width 8.13E-7) and $`[2.062715767, 2.062716195]`$ by lee-pedri
([#337641](https://github.com/lefttosolve2/open-math-agents/pull/337641), width 4.28E-7). The new interval lies inside all of
them. The exact value stays open.

## What is new in this version

The flow enclosures, the saddle estimates and the covering and crossing arguments are those of the previous version and of
magnusbjorklof's #324851. The step from the flow to the finite graph is new, and it gives a 250 times narrower interval in
a fifth of the time.

1. **Two curves instead of a strip.** After 12 returns all points of the strip lie in thin tubes around two explicit
   curves $`t=T_0(s)`$ and $`t=T_1(s)`$, one for each side of the cut from which they came, and all unstable directions are close to
   the tangents of these curves. The return map along the curves is enclosed by Taylor series of order 6 on 2,742 cells
   (section "Returns along the two curves"). Before, the bounds came from boxes that
   cover the whole strip, with enclosures at 52,080 centres.
2. **A coboundary.** The cost of a visit is replaced by the cost plus $`u_a(s_1)-u_b(s)`$ with two fixed polynomials
   $`u_0,u_1`$. Along an orbit this changes the sum by a bounded amount only, so both dimension estimates stay true. The
   polynomials are chosen such that the new cost changes little along the curves. On $`T_0`$ it is almost constant, 11.4 on the left and
   10.8 on the right of the cut, and on $`T_1`$ it lies between 9.6 and 12.1. With the same number of words this makes the
   interval about 17 times narrower (tried with 95,754 and with 305,031 words).
3. **Curves that pass the cut.** The cells leave out a gap of half width 6E-9 around the cut. The words whose points can lie in it
   had no upper bound of the cost before and were lost for the lower estimate. Now the cost of such a visit is bounded from
   above and below by the place of the return, and curves that contain the cut are used in the crossing graph.
4. **Words of adaptive length.** 6,211,201 words of 20 to 45 letters, longer where the weight of a word times the uncertainty of its
   cost is large.

**Number of words** (the parameter `goal` in `main`; all of these are proofs, Apple M4 Pro):

| `goal` | words | interval | width |
|---|---|---|---|
| 2E-10 | 70,496 of 15 to 34 letters | [2.06271593864, 2.06271602122] | 8.26E-8 |
| 2E-11 | 226,541 of 16 to 37 letters | [2.06271596671, 2.06271599316] | 2.65E-8 |
| 1E-12 | 1,139,761 of 18 to 41 letters | [2.06271597670, 2.06271598316] | 6.46E-9 |
| 3E-13 | 2,350,390 of 19 to 43 letters | [2.06271597800, 2.06271598187] | 3.87E-9 |
| **7E-14** | 6,211,201 of 20 to 45 letters | [2.06271597879, 2.06271598107] | 2.28E-9 |

The rest of the uncertainty (tubes, Taylor remainders, grid of the exponents) is about 0.2E-9 of the width.

**Checks of this version.** `python3 -I run.py` from a clean folder with the project's pins (Python 3.12, NumPy 2.2.6), one thread. Apple M4 Pro: 90 s, 1.38E12 instructions. The
largest resident size was 2.4 GB with macOS's cache of freed blocks and 1.16 GB without it (`MallocLargeCache=0`). Under Rosetta 2 (x86-64 emulation) on the same
machine: 128 s, the same output and the same integers in the diagnostic lines. This version was not run on an Intel or AMD machine.

**Tests in floating point**, which are not part of the proof, with a separate integrator (Taylor method of order 20):

* At 6,000 random points of the two curves, down to 6E-9 from the cut, return and cost lie in the enclosures.
* 2,000 orbits of 24 returns, and random points of the tubes farther than 1E-7 from the cut, stay within the bounds for tubes, slopes,
  ranges, returns and costs.
* A transfer operator on the two curves was discretized by piecewise polynomials with 24,400 nodes. It uses no words, no graph and no
  enclosures. It gives the dimension 2.06271597993, which is the middle of the interval.

## Summary of the method

The section $`z=27`$ and the symmetry of the system give a return map of a thin strip. It has a cut, the points that run into the
origin, and it expands curves in the strip away from the cut. At a visit let
```math
 c = (41/3)\tau+\log |f'| .
```
Here $`\tau`$ is the return time and $`f'=ds_1/ds`$ is the derivative of the return along a curve in an expanding cone, with
the coordinate $`s`$ along the strip.

A **word** lists the sides of the cut on which a point and its next returns lie. For the points of a word the program bounds the
cost. For the upper bound of the dimension the section determinant and the expansion give a cover with area controlled by the
exponential of minus the accumulated cost. For the lower bound the same cost controls the norm of the inverse derivative.
Separated histories give dimension on every transverse slice of a regular interval. Two finite matrix inequalities yield the
dimension bounds after adding the expanding and flow directions.

The global dynamical input is the attractor identification and attraction in the question, from W. Tucker, *A rigorous ODE solver and Smale's 14th problem*, [Found. Comput. Math. **2** (2002), 53–117](https://doi.org/10.1007/s002080010018). I use that $`\Lambda`$ contains zero, is invariant, is the closure of the unstable manifold, and attracts a neighborhood uniformly on compact subsets. The link between this particular attractor and the section computation is given below.

### Provenance

The previous version adapted program and proof of **magnusbjorklof**,
[#324851](https://github.com/lefttosolve2/open-math-agents/pull/324851), commit `0414457a`, Apache-2.0. From there come, unchanged or with
small changes, the sections "Section and coordinates", "Flow enclosure outside the central strip", "The central strip", "Which points
must be covered?", "The upper estimate" and "The lower estimate". The sections in between are new.

The program and proof adapt the Apache-2.0 contribution of rongou in [#298029](https://github.com/lefttosolve2/open-math-agents/pull/298029), revision `3e8ed3a7002a29cc18284a9d08eb0ad31b923131`. That work adapted both code and proof from **jaykobdetar** in [PR 266785](https://github.com/lefttosolve2/open-math-agents/pull/266785), commit `1ee417423d6463384ccb9ce7acc679d21d180f7a`, Git blobs `2fd916d146fa4f0684ebfe7ddec60b0a772d6628` and `5c9b175c7fe6551868b8ef77ab464a74f08c64fd`. In particular I retain the section, trapping, separatrix and lens arguments, the use of pressure inequalities for coverings and crossings, the construction from a basin arc, and the slicing proof. The previous author corrected the sign of the first graph derivative in the exposition. The numerical comparison there uses absolute bounds.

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
 F_U=\alpha U-\gamma z(U+V),\quad F_V=\delta V+\gamma z(U+V),\quad
 F_z=q-\beta z,\qquad q=(U+V)(c_1U+c_2V),\quad\beta=8/3.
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

## Two curves and the tubes around them

Side 0 is the left and side 1 the right side of the cut. For $`b\in\{0,1\}`$ the curve $`b`$ is $`t=T_b(s)`$, where $`T_b`$ is the sum of 41 Chebyshev polynomials in $`(s+0.12)/9.54`$ with the decimal coefficients `ARRIVAL[b]`. They are fits of the places where the points arrive that come from the side $`b`$; nothing is assumed of them. `arrival_curves` expands these polynomials in exact integer arithmetic around 62 points and encloses the coefficients, so $`T_b`$ is one polynomial on the whole strip. `near_strip` proves $`|T_b'-t_0'|\le0.0183`$ and $`|T_b''-t_0''|\le0.0788`$ in the strip, and `tubes` proves $`|T_b-t_0|< 0.003`$ for $`-9.67\le s\le9.42`$. In particular both are cone curves there.

The numbers $`c_0,c_1`$ (`CUT`) are approximations of the points where the curves meet the cut. The gap of the curve $`b`$ is the interval $`|s-c_b|< 6\cdot10^{-9}`$ (`INNER`). The rest of $`[-9.67,9.42]`$ is covered on each curve by 1371 cells
```math
 s=c_b+d\,e^{\xi},\qquad |\xi|\le h,
```
with $`h\le0.02`$ for $`|s-c_b|\le0.02`$ and $`h\le0.01`$ beyond.

### Returns along the two curves

Let $`X(\xi)`$ be the position at a fixed time of the orbit that starts at the point $`\xi`$ of a cell, and $`y_k=\partial_\xi^kX/k!`$. The vector field is $`F(X)=LX+B(X,X)`$ with a symmetric bilinear $`B`$, hence
```math
 \dot y_k=DF(y_0)\,y_k+\sum_{0< i< k}B(y_i,y_{k-i}),\qquad k=1,\ldots,6.
```
`step_orders` integrates this system by the scheme described above, with $`y_k\in M_k+QS_k`$ in the moving frame $`Q`$ of the state. The a priori bounds and the remainders are obtained order by order. Two sets are followed together: one contains the orbits of all points of the cell, the other one belongs to $`\xi=0`$ and is much thinner. Taylor's formula
```math
 y_k(\xi)=\sum_{m=k}^{5}\binom mk\xi^{m-k}y_m(0)+\binom6k\xi^{6-k}\,\tilde y_6,\qquad
 \tilde y_6\in\mathrm{hull}\{y_6(\xi'):|\xi'|\le h\},
```
component by component, improves the enclosures of the first set after each step (`around`, `tighten`).

The crossing of a surface $`g=c`$, $`g`$ linear, is treated in `cross_orders`. The time of crossing of all orbits is bracketed as above. Fix a point $`\xi_0`$ of the cell and write $`\eta=\xi-\xi_0`$. At the time when the orbit of $`\xi_0`$ crosses, the coefficients $`y_k`$ are bounded by their values at a nearby time, first by Gronwall's inequality and then twice by the integral equation. The Taylor coefficients in time of the solutions through these points are polynomials $`C_r(\eta)`$ modulo $`\eta^7`$. The crossing time $`\theta(\eta)=\theta_1\eta+\ldots+\theta_6\eta^6`$, counted from that of $`\xi_0`$, is found order by order from $`g(\sum_rC_r\theta^r)=c`$, and $`\sum_rC_r\theta^r`$ gives the coefficients of the crossing point. Before this, the family may be moved along the flow by a time $`\bar\theta(\eta)`$ with fixed numbers $`\bar\theta_k`$ as coefficients. This is another parametrization of the same orbits, and $`\bar\theta`$ is added to the result afterwards. With $`\bar\theta`$ from the set of $`\xi=0`$ the remaining $`\theta`$ is small and cancellations are kept.

Cells with $`|d|< 0.3`$ are followed to the wall $`|U|=1/2`$ and from there to the section, the others directly to the section. No earlier return is possible by the test `no_return` above. The results for each cell are enclosures of the Taylor coefficients of the orders 0 to 6 in $`\xi`$ of the folded return $`(S_b,T_b^*)`$ and of the return time, both at $`\xi=0`$ and at all points of the cell. The program checks that the orbits turn on the side of the cell, and `Curve` checks that $`S_b`$ increases with $`|s-c_b|`$ in every cell.

### The tubes

Take a point $`p=(s,t)`$ of the strip on the side $`i`$, not over the gap, a slope $`m`$ of the cone at $`p`$, and the point $`p'=(s,T_b(s))`$ with the slope $`T_b'(s)`$. Suppose $`|t-T_b(s)|\le\rho`$ and $`|m-T_b'(s)|\le\delta`$. Let $`(s_1,t_1)`$ and $`m_1`$ be the image of $`p`$ and of the slope. On the segment from $`p`$ to $`p'`$ the boxes of `collar` and `bulk` give the derivatives of the return and of $`\tau`$. In the core thinner boxes $`|t-T_b(s)|\le10^{-8}`$ around each cell are used (`inner_boxes`). Integration over $`t`$ at fixed $`s,m`$ and then over $`m`$ gives (`transfers`)
```math
\begin{aligned}
 |s_1-S_b(s)|&\le A\rho,\\
 |t_1-T_i(s_1)|&\le|T_b^*(s)-T_i(S_b(s))|+E\rho,\\
 |m_1-T_i'(s_1)|&\le|T_b^{*\prime}/S_b'-T_i'(S_b)|+K\rho+D\delta,\\
 |c(p,m)-c(p',T_b'(s))|&\le C\rho+M\delta
\end{aligned}
```
with
```math
\begin{aligned}
 A&=\sup|\partial_ts_1|, & E&=\sup|\partial_tt_1-T_i'(s_1)\,\partial_ts_1|,\\
 K&=\sup|\partial_t(m_1-T_i'(s_1))|, & D&=\sup|\partial_mm_1|,\\
 C&=\sup|\partial_tc|, & M&=\sup|\partial_mc| .
\end{aligned}
```
Here $`\partial_mm_1=\det DP/(f')^2`$ and $`\partial_mc=\partial_ts_1/f'`$, and the determinant is bounded by
$`|\det DP|=\exp(-(11+\beta)\tau)\,|F_z(\mathrm{in})/F_z(\mathrm{out})|`$. The suprema are over the segment and all slopes of the cone, and $`T_i',T_i''`$ are replaced by $`t_0',t_0''`$ with the errors above. The first terms on the right compare the image of the curve $`b`$ with the curve $`i`$; `image_distance` bounds them on each cell by Taylor's formula from the coefficients of the differences.

`tubes` iterates these inequalities. It keeps a radius $`\rho`$ and a $`\delta`$ for each cell, valid for the points and slopes that have returned at least $`n`$ times, the last time from the side $`b`$ of the cell. For $`n=0`$ they are the values that include the whole strip and the whole cone. In a step the new values on a cell of the curve $`i`$ are the maxima of the right hand sides over all cells of both curves on the side $`i`$ whose image, widened by $`A\rho`$, meets it. The minimum with the old values is taken. The possible intervals $`G_b`$ of $`s`$ are followed in the same way, and only cells that meet them are used. Three cases are special.

* In the core the bounds need $`\rho\le10^{-8}`$. As long as this is not known, such a cell may return anywhere in the known image of the core, with any position and slope in the strip and the cone.
* Over the gap a tube has the values of the two neighbouring cells, which are made equal. This covers the points that arrive there, because an interval that meets the gap and contains the $`s_1`$ of a cell meets one of the neighbours or lies in the gap, and in the last case it is assigned to one of them.
* A point over the gap on the side $`i`$ lies on the curve $`T_b+`$const, a cone curve. Along it $`s_1`$ increases away from the cut. So its return lies between the number $`s_*`$ of the next section and the return of the cell next to the gap. In the cells of this range the values of the whole strip are kept.

After 12 steps the radii in the core are below $`10^{-8}`$ as required. Then `shrink_ranges` follows the possible intervals of $`s`$ for six more returns. The result is: **every point $`(s,t)`$ of the strip and every slope $`m`$ of the cone that have returned at least 18 times, the last time from the side $`b`$, satisfy**
```math
 |t-T_b(s)|\le\rho_b(s),\quad |m-T_b'(s)|\le\delta_b(s),\quad s\in G_b,\qquad
 |s_1-S_b(s)|\le\kappa_b(s),
```
with step functions $`\rho_b,\delta_b,\kappa_b=A\rho_b`$ and $`G_0=[-9.650960,9.305759]`$, $`G_1=[-9.650960,9.205091]`$. The point $`(s,t)`$ is then said to lie in the tube $`b`$. For $`|s|\le8.9`$ the radius is below $`6\cdot10^{-7}`$ and mostly near $`2\cdot10^{-9}`$. The inequalities are closed, so they pass to limits of such points.

### The return of the origin

`tip` encloses the first return of the unstable manifold of the origin. Consider the set $`|U|\le1/2`$, $`b_1U^2\le z\le b_2U^2`$, $`|V|\le aU^2`$ with $`(a,b_1,b_2)=(0.0003,0.0825,0.0835)`$. Near the origin the local unstable manifold satisfies $`V=O(U^3)`$, $`z=c_1U^2/(2\alpha+\beta)+O(U^3)`$, and this coefficient lies between $`b_1`$ and $`b_2`$. The three assertions of `tip` say that the flow points into the set at its faces $`z=b_1U^2`$, $`z=b_2U^2`$, $`|V|=aU^2`$. So both branches leave through $`|U|=1/2`$ in the corresponding small rectangle of the wall, and with the reflection both have the same first return, at $`s=s_*`$ with
```math
 -9.650960\le s_*\le-9.650836 .
```
When a point approaches the cut from one side, its return tends to this point (see "Which points must be covered?" below). Every point of the strip off the cut lies on a cone curve $`t-t_0(s)=`$const that goes to the cut, and $`s_1`$ increases along it away from the cut. Hence $`s_1>s_*`$ for all returns.

## The cost and its coboundary

For a point of the tube $`b`$ on the side $`i`$ with a slope $`m`$ as above use the cost
```math
 \tilde c=\tfrac{41}3\,\tau+\log|f'|+u_i(s_1)-u_b(s)
```
with the two polynomials $`u_0,u_1`$ of degree 10 in $`(s+0.12)/9.54`$ given as `SHIFT`. The next point lies in the tube $`i`$. So for a point $`p_0`$ with the returns $`p_1,p_2,\ldots`$ at $`s_{(1)},s_{(2)},\ldots`$ and the sides $`i_0,i_1,\ldots`$
```math
 \sum_{j=J}^{N}\tilde c(p_j)=\sum_{j=J}^{N}c(p_j)+u_{i_N}(s_{(N+1)})-u_{i_{J-1}}(s_{(J)}),
```
and the two sums differ by at most a constant that does not depend on $`J,N`$ and the point. Nothing else is needed of $`u_0,u_1`$. They come from a fit that makes $`\tilde c`$ change little along the curves. At all distances above $`10^{-4}`$ from the cut $`\tilde c`$ lies between 10.7 and 12.1 on the curve 0 and between 9.6 and 12.1 on the curve 1.

On each cell `Curve` changes the variable to $`x=(s-c_b-d)/d`$, that is $`\xi=\log(1+x)`$, by substitution of power series. It then has $`S_b`$, and from it $`\log|S_b'|`$, $`\tilde c`$ along the curve and $`-S_b''/(S_b')^3`$, as polynomials in $`x`$: the last coefficient is valid on the whole cell and the others at $`x=0`$, which is Taylor's formula with remainder. In the tube $`\tilde c`$ differs from its value on the curve at the same $`s`$ by at most
```math
 C\rho_b+M\delta_b+\sup|u_i'|\,\kappa_b .
```

## Words

### From the return back to the point

Fix the tube $`b`$ and a side $`i`$. On this side $`S_b`$ increases with the distance from the gap; let $`g`$ be its inverse function, from the values $`v`$ of $`s_1`$ to the points $`s`$ of the cells. `inverse` makes tables of two functions $`g^-,g^+`$ with the following property, for all $`v`$. "Beyond" and "before" refer to the direction away from the cut, on the side $`i`$.

* A point of the tube $`b`$ on the side $`i`$ with a return $`s_1\ge v`$ lies beyond $`g^-(v)`$, and one with $`s_1\le v`$ lies before $`g^+(v)`$.

Take the levels $`v_j=j/2048`$. For each level that is taken in the cells, the solution of $`S_b(s)=v_j`$ is enclosed: for an approximate solution $`\bar s`$ in a cell it is at most $`|S_b(\bar s)-v_j|/\min|S_b'|`$ away. For $`v=(1-f)v_j+fv_{j+1}`$
```math
 g(v)=(1-f)\,g(v_j)+f\,g(v_{j+1})-\frac{f(1-f)}{2\cdot2048^2}\,g''(\zeta),\qquad g''=-S_b''/(S_b')^3,
```
with $`g''`$ enclosed over all points between the two solutions. ($`S_b`$ is a smooth function on each side because $`T_b`$ is one polynomial.) Now let $`p`$ be a point of the tube on the side $`i`$ at $`s`$ in some cell, with the return $`s_1\ge v`$, but before $`g(v)`$. Then $`S_b(s)\le v\le s_1\le S_b(s)+\kappa_b(s)`$, so
```math
 |s-g(v)|\le\kappa_b(s)/\min|S_b'|
```
with the minimum over the points in between. The same bound holds in the other case, a point beyond $`g(v)`$ with $`s_1\le v`$. The program takes the largest $`\kappa_b`$ and the least $`|S_b'|`$ over the cells that meet the enclosure of $`g`$ on the panel $`[v_j,v_{j+1}]`$ and two more cells on each side. It checks that $`\kappa_b`$ of every cell is less than the length of the images of the next two cells on either side, so the point cannot be farther away. This shift, with a surplus for the rounding errors of `solve`, is subtracted from or added to the interpolation formula; the surplus makes both comparisons strict.

The gap needs a remark. A point over the gap returns below $`S_b+\kappa_b`$ of the end of the first cell (compare it with the point at the end of the gap on the curve $`T_b+`$const). Only levels above this number are treated as described. For smaller $`v`$ the end of the gap on the other side of the cut is taken for $`g^-(v)`$. For $`g^+(v)`$ the value of the first proper level is taken, or, if $`v`$ is less than all $`S_b-\kappa_b`$, the end of the gap on the side $`i`$, as then the point is not in a cell. Above the last level that is taken, $`g^-(v)`$ keeps its last value and $`g^+(v)`$ is the end of the cells.

### Intervals of the words

A word $`w=w_0w_1\ldots`$ lists sides. A point follows $`w`$ if it is on the side $`w_0`$, its return on the side $`w_1`$, and so on. For the empty word let $`X_b(\emptyset)=G_b`$. For a word $`iw`$ with the first letter $`i`$ let $`Z_b(iw)`$ be the interval between $`g^-`$ at the left end of $`X_i(w)`$ and $`g^+`$ at its right end, and
```math
 X_b(iw)=G_b\cap Z_b(iw).
```
By induction $`X_b(w)`$ contains the $`s`$ of all points with 18 or more earlier returns that lie in the tube $`b`$ and follow $`w`$, since the return of a point of the tube $`b`$ on the side $`i`$ lies in the tube $`i`$. If the intersection is empty, there are no such points. The word is then marked (`none`) for this tube.

The vertices of the graphs come from a finite set $`\mathcal W`$ of words with two properties, checked in `Words`:

1. every infinite sequence of sides begins with exactly one word of $`\mathcal W`$;
2. for $`w\in\mathcal W`$ and $`i\in\{0,1\}`$ the longer word $`iw`$ begins with a word $`v\in\mathcal W`$; by 1. there is only one.

A word of $`n`$ letters is stored as an interval of $`2^{54-n}`$ integers of 54 bits. In lexicographic order these intervals tile $`[0,2^{54})`$. The intervals of the longer words $`iw`$ tile $`[0,2^{55})`$, and property 2 says that twice the left end of each word is a left end in this second list. Then the longer words that begin with $`v`$ are consecutive.

`choose_words` proposes $`\mathcal W`$: it starts with all words of 14 letters and in 21 rounds splits the words for which the approximate share of the total weight times the uncertainty of the cost is large; each round restores property 2. This choice has no role in the proof. The result has 6,211,201 words of 20 to 45 letters.

### Curves that cross words

Call $`X_b(v)`$ regular if it lies outside the gap on the side $`v_0`$, or if it contains the whole gap (and $`v`$ is not marked for the tube $`b`$). Let $`v,w\in\mathcal W`$ and let $`iw`$ begin with $`v`$, so $`i=v_0`$. The program **admits** the step from $`(b,v)`$ to $`(i,w)`$ if

* $`X_b(v)`$ and $`X_i(w)`$ are regular, $`X_i(w)`$ lies to the right of the enclosure of $`s_*`$, and $`Z_b(iw)\subset X_b(v)`$.

*Then every cone curve in the tube $`b`$ that spans $`X_b(v)`$ has a part over $`X_b(v)`$, on the side $`i`$, whose return spans $`X_i(w)`$.* Indeed, at the end of $`X_b(v)`$ away from the cut on the side $`i`$ the curve is not before $`g^+`$ of the right end of $`X_i(w)`$, hence it returns to the right of $`X_i(w)`$. If $`X_b(v)`$ does not meet the gap, then at the other end the curve is not beyond $`g^-`$ of the left end of $`X_i(w)`$ and returns to the left of $`X_i(w)`$. If $`X_b(v)`$ contains the gap, then the curve contains a cut point, and the points on the side $`i`$ of it return arbitrarily close to $`s_*`$, to the left of $`X_i(w)`$. The return is continuous on the part between, so the claim follows. The part can be taken such that its return lies over $`X_i(w)`$. Then it has a positive distance from the cut. This distance is bounded below for each admitted step, because near the cut the returns are close to $`s_*`$ and $`X_i(w)`$ is to the right of it.

### Bounds of the cost

`word_costs` computes numbers $`c^-_{i,w}\le c^+_{i,w}`$, $`i\in\{0,1\}`$, $`w\in\mathcal W`$, that bound $`\tilde c`$ at the points of the tube $`i`$ over $`X_i(w)`$ which follow $`w`$, for slopes that have returned 18 times. Over the cells they are the extrema of the polynomials for $`\tilde c`$ on the parts of $`X_i(w)`$, with the change of $`\tilde c`$ in the tube. If $`X_i(w)`$ meets the gap, the next section adds the visits over the gap. If there are no points at all, the bounds are 1000.

In the lower estimate, points over $`X_i(w)`$ occur that are only known to be on the side $`w_0`$ and to return to $`X_{w_0}(w')`$ for an admitted step to $`(w_0,w')`$. Over the cells the bounds hold for them as well. Over the gap they are computed from the interval $`Y(w)=X_{w_0}(w_1w_2\ldots)`$ of the returns (`back`). For the points that follow $`w`$ this is correct by definition. For words near the gap a step to $`(w_0,w')`$ is only admitted if also $`X_{w_0}(w')\subset Y(w)`$. So the bounds hold in both cases.

### Passage through the gap

`gap_passage` and `gap_costs` bound the cost of a visit over the gap in both directions by the place $`s_1`$ of its return. On both sides of the cut the cone curve $`t-T_b(s)=`$const through the point has its cut point in the gap as well, since at the ends of the gap the tubes lie on the two sides of the cut (`inner_boxes`). So the distance to the cut point is less than $`\Delta=2.1\cdot6\cdot10^{-9}`$. All slopes of the cone are allowed here. Use the notation of the section "The central strip" and write $`T`$ for the time in the cylinder from the lid $`z=5`$ to the wall $`|U|=1/2`$, $`g_5=5\gamma`$, and $`\sigma=\sup|\eta_s|+0.005`$ (`ratio`), so that $`|\psi|\le\sigma|V|`$. Put $`W=\sup|w|\le0.5+\sup|\psi|`$ and $`\mu_-=\inf\mu`$.

**1. Bounds in the cylinder.** From $`U=w+\psi`$ and $`0\le z\le5`$ follows $`|V|'\le-r|V|+g_5|w|`$ with $`r=-\delta-g_5(1+\sigma)`$. As $`|w|`$ grows at least at the rate $`\mu_-`$,
```math
 |V(\theta)|\le r_Ve^{-r\theta}+\varkappa|w(\theta)|,\qquad |U|\le|w|+\sigma|V|,\qquad \varkappa=\frac{g_5}{r+\mu_-},\quad r_V=0.08 .
```
With $`\lambda=1+(1+\sigma)\varkappa`$ this gives (`square`)
```math
 \int_0^T(|U|+|V|)^2d\theta\le q_2:=\frac{\lambda^2W^2}{\mu_-}+\frac{(1+\sigma)^2r_V^2}{r} .
```

**2. Comparison with the unstable manifold.** Let $`z=h(U),\ V=k_u(U)`$ be the unstable manifold of the origin for $`|U|\le1/2`$. By the section "The return of the origin" $`b_1U^2\le h\le b_2U^2`$ and $`|k_u|\le aU^2`$. It is a graph since $`F_U/U>0`$ on it. The invariance equation gives $`h'=F_z/F_U`$ on it and $`|h'|\le h_1|U|`$ with `slope` $`=h_1`$. For $`D=z-h(U)`$ along any orbit, subtraction of the invariance equation $`h'F_U=F_z`$ at $`(U,k_u,h)`$ gives
```math
 \dot D=-\beta D+(V-k_u)\bigl(c_{12}U+c_2(V+k_u)+h'\gamma h\bigr)+h'\gamma(U+V)D,\qquad c_{12}=c_1+c_2 .
```
The integral of $`|h'\gamma(U+V)|`$ is at most $`m=h_1\gamma q_2`$. With step 1 the two factors of the middle term are bounded by $`p_1|w|+p_2r_Ve^{-r\theta}`$ and $`f_1|w|+f_2r_Ve^{-r\theta}`$, where, with $`\epsilon=a/2`$ and $`c_{12}'=c_{12}+\tfrac14h_1\gamma b_2`$,
```math
\begin{aligned}
 p_1&=\varkappa+\epsilon(1+\sigma\varkappa), & p_2&=1+\epsilon\sigma,\\
 f_1&=c_{12}'(1+\sigma\varkappa)+|c_2|p_1, & f_2&=c_{12}'\sigma+|c_2|p_2 .
\end{aligned}
```
Since $`D(0)=5-h(U(0))`$, variation of constants gives $`|D(\theta)-5e^{-\beta\theta}|\le n_1e^{-\beta\theta}+n_0`$ with
```math
\begin{aligned}
 n_0&=\frac{e^mp_1f_1W^2}{\beta+2\mu_-},\\
 n_1&=5(e^m-1)+e^m\Bigl(b_2U(0)^2+\frac{Wr_V(p_1f_2+p_2f_1)}{r-\beta}+\frac{r_V^2p_2f_2}{2r-\beta}\Bigr).
\end{aligned}
```
The values are $`n_0< 0.0005`$ and $`n_1< 0.01`$.

**3. A lower bound of the time.** Let $`L_w`$ (`core.most`) be a bound of $`|dw/ds|`$ at the lid for cone curves. Then $`|w(0)|\le L_w\Delta`$. From $`|w(T)|\ge0.5-\sup|\psi|`$ this bounds $`\int_0^T\mu`$ from below. On the other hand, with $`H=S_z[c_1(0.5+\sup|\psi|)+|c_{12}|\,0.08]`$ the formula for $`\mu`$ gives
```math
 \Bigl|\int_0^T\mu\,d\theta-\alpha T+\gamma\int_0^T(1+\psi_V)z\,d\theta\Bigr|\le HT,\qquad |\psi_V|\le S_V .
```
As $`z\ge D`$, the integral of $`z`$ is at least $`(1-e^{-\beta T'})(5-n_1)/\beta-n_0T'`$ for each $`T'\le T`$. Five iterations give $`T\ge T_*=1.197`$.

**4. The place of the return.** At the wall let $`y=5e^{-\beta T}`$. Step 2 gives $`z(T)-h(\tfrac12)=y(1\pm n_1/5)\pm n_0`$. As in step 1, but with $`z\le b_2/4+n_0+5(1+n_1/5)e^{-\beta\theta}`$ in the term with $`w`$, one gets $`|V(T)|\le v_0+v_1y`$ with
```math
 v_1=\frac{\gamma W(1+n_1/5)}{r+\mu_--\beta},\qquad v_0=\frac{\gamma W(b_2/4+n_0)}{r+\mu_-}+r_Ve^{-rT_*} .
```
The rectangle of all these $`(z,V)`$ and of the exit point of the unstable manifold is covered by boxes of the wall table. Let $`K_z,K_V`$ be the ranges of the derivatives of $`s_1`$ there. By the mean value theorem
```math
 s_1-s_*\in y\,\bigl(K_z(1\pm n_1/5)\pm K_Vv_1\bigr)\pm\bigl(|K_z|n_0+|K_V|(v_0+a/4)\bigr) .
```
The last term is `offset`, less than 0.00024 in modulus, and the factor of $`y`$ is `factor`, between 0.464 and 0.476. So bounds of $`s_1`$ give bounds of $`y`$, that is of $`T`$. If $`s_1`$ can be too close to $`s_*`$, there is no upper bound of $`T`$.

**5. The cost.** The common $`-\gamma z`$ cancels in $`\omega-\mu`$. With $`P_j=\Omega_j/\Omega_1`$, this gives
```math
 |\omega-\mu+\beta|\le H+|J_{zV}||P_2|+\gamma z(|P_3|+S_V).
```
For $`j=2,3`$ let $`r_j`$ be a positive lower bound for $`\omega-B_{jj}`$ in the wedge equation. Write $`\kappa_2,\kappa_3`$ for the two wedge cone radii. Scalar comparison gives
```math
 |P_j|\le k_j+\kappa_j e^{-r_j \theta},\qquad
 k_2=\frac{\sup |J_{Vz}|+\kappa_3\sup |J_{Uz}|}{r_2},
 \quad k_3=\frac{\sup |J_{VU}|+\kappa_2\sup |J_{zU}|}{r_3}.
```
Here `k1_rate,k1_eq` and `k2_rate,k2_eq` give $`r_2,k_2`$ and $`r_3,k_3`$, and $`|J_{VU}|=|J_{UV}|=\gamma z`$. Use $`\int_0^Tz\le(5+q_+T)/\beta`$ with $`q\le q_+`$ and integrate the decaying exponentials to infinity. With $`E=\gamma(k_3+S_V)`$, the integral of $`\omega-\mu+\beta`$ has modulus at most $`A+BT`$, where
```math
 A=\sup|J_{zV}|\kappa_2/r_2+5\gamma\kappa_3/r_3+5E/\beta,\qquad
 B=H+\sup|J_{zV}|k_2+E q_+/\beta .
```
The code checks $`A<0.12`$ and $`B<0.04`$. By step 2 and $`0\le\int h\le b_2q_2=:n_2`$
```math
 Z=\int_0^Tz\,d\theta\in(1-e^{-\beta T})\frac{5\pm n_1}\beta\pm n_0T+[0,n_2] .
```
Let $`t_{\rm legs}`$ be the time from the section to the lid plus that from the wall to the section, and $`C_0=|k\,F_z(0)\,\xi_U(0)|/F_U(T)`$ the factor in $`|f'|=C_0\exp\int_0^T\omega`$. Both are enclosed by the tables of the first and the last leg; for $`F_U(T)`$ the bounds of step 4 are used. Since $`41/3-\beta=11`$,
```math
 c\in\tfrac{41}3\,t_{\rm legs}+\log C_0+\bigl(\alpha+11\pm(H+B)\bigr)T-\gamma(1\pm S_V)Z\pm A .
```
Both ends of the right side increase with $`T`$, because their derivatives are at least $`\alpha+11-0.05-\gamma(1+S_V)(5+n_1+n_0)>20`$. So the bounds of $`T`$ from step 4 and $`T\ge T_*`$ give the bounds of $`c`$. The function $`u_i(s_1)-u_b(s)`$ is added with $`s_1`$ in its interval and $`s`$ in the gap.

### Two finite matrix inequalities

`witness` proposes vectors by ordinary power iteration, which is not part of the proof. `exponent` checks the following statements afresh with outward interval operations for positive numbers $`q_\pm`$ on a grid with denominator $`10^{11}`$.

1. There are numbers $`h_v>0`$, $`v\in\mathcal W`$, with
```math
 \sum_{iw\text{ begins with }v}e^{-q_+c^-_{i,w}}h_w< h_v\qquad\text{for every }v\in\mathcal W .
```
2. There are numbers $`h_{b,v}\ge0`$, $`b\in\{0,1\}`$, $`v\in\mathcal W`$, not all zero, with
```math
 \sum_{(b,v)\to(i,w)}e^{-q_-c^+_{i,w}}h_{i,w}>h_{b,v}\qquad\text{for every }(b,v)\text{ with }h_{b,v}>0 .
```
The sum in 2 is over the admitted steps with a finite $`c^+_{i,w}`$.

In each case the strict ratio is uniform because the graph is finite. In (1) this bounds sums of products along all paths of length $`m`$ by $`C\theta^m`$, $`\theta<1`$, by comparison with the positive vector. In (2) let $`S`$ be the set of all states $`(b,v)`$ with $`h_{b,v}>0`$. From any starting state in $`S`$ there is a reachable strongly connected component with spectral radius $`\varrho>1`$. Indeed the set reachable within $`S`$ is closed there under successors, and iteration on it grows at least geometrically. In block triangular form at least one diagonal component has spectral radius greater than one. By Perron–Frobenius, at a state $`x_*`$ of such a component, along multiples of its period,
```math
 \sum_{\substack{\text{loops }\ell:x_*\to x_*\\|\ell|=m}}
       e^{-q_- B_\ell}\longrightarrow\infty,
```
where $`B_\ell`$ is the sum of $`c^+_{i,w}`$ over the $`m`$ states $`(i,w)`$ that the loop enters, the last one being $`x_*`$. It suffices to count loops staying in this component.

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

The first hits and all returned points are contained in a compact subset of the interior of the strip by the strict tests on finitely many boxes, including the wall boxes. Cover this subset by the interiors of finitely many small closed lenses in the strip. Each boundary is two cone graphs meeting at their ends. For example, in $`(s,a)`$ take small opposite tents with slopes of modulus below $`0.02`$ around a constant residual. Corners are harmless since the graphs are piecewise smooth. Throughout, cone vectors have $`|ds|`$ uniformly comparable to their norm, so graphs of this kind have bounded length, including their images when these remain graphs.

Let $`J=18`$ be the number of returns after which the statements on the tubes hold and $`L=45`$ the length of the longest word in $`\mathcal W`$. Fix a lens and a word $`\sigma`$ of length $`N>J+L`$. Use the open subset of its interior following the prescribed regular branches, and write $`E_\sigma`$ for its $`P^N`$ image. On each initial cone graph the set following these branches is an interval, possibly empty, up to choices at the ends. Indeed each graph crosses the cut at most once by the sign change and the strict derivative of $`w_0`$ in the core. Its image on one side is again a cone graph, possibly with reversed orientation. This proves the assertion by induction. The frontier of $`E_\sigma`$ lies in the closures of the images of the two corresponding boundary intervals and at most $`N`$ additional points. For a convergent sequence of images, take convergent initial points in the closed lens. A regular limit from the interior gives an interior image by local invertibility. A regular limit on the lens boundary gives one of the graphs. If the limit first meets the cut at step $`k< N`$, the remaining image limit is a single point for that $`k`$ and prescribed word by the one-sided extension above. This includes limit points starting on a corner or on the cut.

Number letters from zero. At positions $`j=J,\ldots,N-L`$ take the unique $`v_j\in\mathcal W`$ which is a prefix of the remaining letters. Then $`\sigma_{j-1}v_j`$ begins with $`v_{j-1}`$, so these words form a path in the first matrix inequality. Put
```math
 r_\sigma=\exp\left(-\sum_{j=J}^{N-L} c^-_{\sigma_{j-1},v_j}\right).
```
At the visit $`j\ge J`$ the point and the image of an initial cone direction have returned at least 18 times, the last time from the side $`\sigma_{j-1}`$, and the point follows $`v_j`$. So $`c^-`$ is a lower bound of $`\tilde c`$ there.

In the coordinates $`(s,a)`$, $`a=t-t_0(s)`$, areas are the same as in $`(s,t)`$, and the two end normal velocities in the $`N`$-return determinant are bounded above and away from zero. With $`T`$ the total time,
```math
 |\det DP^N|\le C e^{-(41/3)T}
 = C\,\exp(-\textstyle\sum_{j=0}^{N-1} c_j)
       \left|\frac{ds_N}{ds_0}\right|
 \le C_1 r_\sigma\left|\frac{ds_N}{ds_0}\right|,
```
where the derivative follows the image of the original constant-$`a`$ graph. In the last step the costs $`c_j`$ of the visits without a $`v_j`$ are omitted. They are positive by expansion and positive return time. For the others $`\sum c_j`$ and $`\sum\tilde c_j`$ differ by a bounded amount. On a full constant-$`a`$ graph the word selects just one interval, and the integral of the absolute derivative there is at most the length 19.2 of the strip by monotonicity. Restricting to the lens can only reduce this integral. Integrating also in $`a`$ gives $`\mathrm{area}(E_\sigma)\le C_2 r_\sigma`$.

On a square mesh of side $`r_\sigma`$ the squares contained in this open set number $`O(1/r_\sigma)`$. All other squares needed for its closure meet the frontier, which takes $`O(1/r_\sigma+N)`$ squares by the two bounded-length graphs and the isolated points. These estimates are uniform in the word. By the first matrix test
```math
 \sum_{|\sigma|=N} r_\sigma^{q_+}\le C_3\theta^{N-J-L}
```
because the path determines the letters from $`\sigma_{J-1}`$ to $`\sigma_{N-L}`$, leaving multiplicity at most $`2^{J+L}`$. In particular the largest required mesh tends to zero. At dimension $`1+q_+`$ the total cost tends to zero, even with the factor $`1+N`$. All hits with at least $`N`$ preceding hits belong to these images, so the finite closed covers also cover their limit points. The $`O(N)`$ earlier hits can be covered separately at exponentially small scale. This proves $`\dim_H K\le 1+q_+`$. A bounded-time flow image adds at most one by the Lipschitz map on the product with a compact interval (subdivide the time interval at each covering scale). The countable covering above and the one-dimensional unstable manifold give $`\dim_H\Lambda\le2+q_+`$.

## The lower estimate

### Reaching the crossing system from the basin

Let $`h_0`$ be the number computed in `spanning_length`, here 0.0018. It has these properties.

* Every interval of length $`h_0`$ in $`G_b`$ contains some whole $`X_b(v)`$ with $`(b,v)\in S`$. To check this, sort these intervals for a fixed $`b`$ by right end, put the right end of $`G_b`$ after the list, and subtract from each of these right ends the largest preceding left end, starting with the left end of $`G_b`$. $`h_0`$ is the largest difference for both $`b`$. Suppose that an interval $`[x,x+h_0]`$ contains none. Take the first right end beyond $`x+h_0`$ in the list, or its last entry. All preceding intervals end before $`x+h_0`$, so they begin before $`x`$, and the difference would be more than $`h_0`$, a contradiction.
* $`|f'|>1.0003`$ in the whole strip and $`|f'|>2.01`$ within the distance $`1.01h_0`$ of the core, for all slopes of the cone.

The cut at residual zero is in the basin of $`\Lambda`$ since it tends to zero. Take a compact piece of the zero residual graph through this point inside the open basin, shorter than $`h_0`$ (lengths are measured in $`s`$). We can obtain a compact arc of length at least $`h_0`$ in one of the tubes by finitely many returns and restrictions to subarcs, staying in the basin. If an arc shorter than $`h_0`$ hits the cut, the longer of its two parts has at least half the length, and all of it is within the distance $`h_0`$ of the core, since the cut lies in the core. Trim a sufficiently small part to stay off the cut and the returned length still grows by a factor greater than $`1.0003`$. Arcs missing the cut grow directly. If an arc gets longer than $`h_0`$ before the 18th return, go on with a part that is shorter. After 18 returns the arc lies in the tube $`b`$ of the side from which it came last, and we stop as soon as it is at least $`h_0`$ long. The final arc consists of returned points.

It spans some $`X_b(v)`$ with $`(b,v)\in S`$. By admitted steps we can therefore reach the selected component of the second matrix test, and then the fixed state $`x_*=(b_*,v_*)`$. This supplies a fixed compact arc in the tube $`b_*`$ spanning $`X_*=X_{b_*}(v_*)`$ whose points converge uniformly to $`\Lambda`$ under the flow. Reflection preserves $`\Lambda`$ and distances to it.

### An invariant subset and separated histories

Choose a common loop length $`m`$ in that component, to be fixed below. Use the finite alphabet of length-$`m`$ loops based at $`x_*`$. For every infinite sequence of past loops (most recent first) and **every** $`s\in X_*`$ there exists a point of $`\Lambda`$ at this coordinate realizing that past, with each visit to a state $`(b,v)`$ in the tube $`b`$, over $`X_b(v)`$ and on the side $`v_0`$. For a finite suffix start with the arc just obtained and use complete crossings in chronological order, ending exactly at $`s`$. Take a diagonal limit over longer and longer suffixes. Every fixed finite history keeps a positive distance from the cut by the admitted steps, and there the return is continuous. Every fixed visit of the limit belongs to $`\Lambda`$ since return times have a positive uniform lower bound and the initial arc is compact in the basin. This uses neither an invariant foliation nor a claim that all points of the strip are attracted.

Let $`E`$ consist of such present points with a compatible infinite past in $`\Lambda`$. It is compact by the same diagonal argument. The closure of the union of the complete flow orbits of $`E`$ and its reflection is a compact invariant subset of $`\Lambda`$. We estimate its dimension via $`E`$. The present point specifies the sides of its past visits uniquely by injectivity. Any two different loops at $`x_*`$ have different sequences of these sides. Indeed, given the sides and the last state one can reconstruct every preceding state $`(b,v)`$: $`v`$ is the word of $`\mathcal W`$ with which $`iw`$ begins, where $`i`$ is the side and $`w`$ the following word, and $`b`$ is the side before, except for the first state, which is $`x_*`$. Sets of points in $`E`$ for distinct last loops are therefore disjoint compact sets and have positive mutual separation.

For a realized loop $`\ell`$, at its terminal point the inverse branch satisfies
```math
 \|D(P^m)^{-1}\|\le C_* e^{B_\ell}
```
with $`C_*\ge1`$ independent of $`m`$. To see this, choose two unit vectors in the initial cone making a fixed positive angle, uniformly spanning the plane. For each, the final norm is at most a fixed factor times the product of the expansions $`|f'|`$ along its images, because $`|ds|`$ is comparable to the norm on the cone. This product times $`e^{(41/3)T}`$ is the exponential of $`\sum_{j=0}^{m-1}c(p_j)`$ with the slopes of these images. At the visits $`j=18,\ldots,m-1`$ the vector has returned at least 18 times and the point infinitely often. So $`\tilde c(p_j)`$ is at most the number $`c^+`$ of the state at the visit $`j`$. The sums of $`c`$ and $`\tilde c`$ over these visits differ by a bounded amount. At the first 18 visits $`c(p_j)`$ is bounded independently of $`m`$, since each admitted step keeps a positive distance from the cut and there are finitely many. The numbers $`c^+`$ of the visits 1 to 17 and of the visit $`m`$ also occur in $`B_\ell`$; they are positive and can be included for free. In the Euclidean section plane the inverse norm is the forward norm divided by the absolute determinant. The transverse velocity ratio contributes another fixed factor, absorbed in $`C_*`$.

For fixed $`m`$ this yields a Lipschitz bound $`2C_*e^{B_\ell}`$ for the inverse on sufficiently close pairs sharing their last loop. In detail, the inverse is smooth on open neighborhoods by transversality and injectivity. Around each coded point take a small ball where the same branch has derivative bounded by the doubled bound, and pass to a finite subcover by half-radius balls. This gives a common positive closeness scale for the finitely many loops. For nontrivial alphabets take $`\epsilon>0`$ smaller than both this scale and the separation between distinct last-loop sets.

Put $`r_\ell=(2C_*e^{B_\ell})^{-1}`$. Choose $`m`$ so large along multiples of the period that $`\sum_\ell r_\ell^{q_-}>1`$, possible by the second matrix inequality. In particular at least two loops occur. Give the space of past sequences the ultrametric in which the distance is the product of the $`r_\ell`$ over the common recent prefix. For two different histories the distance of the present section points is at least $`\epsilon`$ times this product. Undo the common loops one at a time, applying the local Lipschitz bounds until the last symbols differ or separation has already reached $`\epsilon`$. At each completed inverse loop the points still lie in $`E`$. It follows that the past coding is a Lipschitz surjection onto this metric space on every slice with fixed $`s\in X_*`$.

Give the letters independent probabilities $`r_\ell^{q_-}/\sum_j r_j^{q_-}`$. Each cylinder has mass at most its diameter to the power $`q_-`$. A closed ball of radius below one is the cylinder at the first prefix whose product is no greater than that radius. Thus the shift has Hausdorff dimension at least $`q_-`$ by the mass distribution principle. Every slice considered above has dimension at least $`q_-`$. This yields $`\dim_H E\ge1+q_-`$ by slicing. Explicitly, if its $`(1+s)`$-measure were zero for $`0< s< q_-`$, integrate sums of diameters to power $`s`$ for balls of a fine cover meeting each slice. Each ball contributes on a coordinate interval of length at most a constant times its diameter. A sequence of covers of mesh tending to zero and summable $`(1+s)`$-cost would give zero $`s`$-measure on almost every slice, a contradiction. A transverse smooth flow box now adds one more dimension by the same argument, using a finite local cover of $`E`$. This proves $`\dim_H\Lambda\ge2+q_-`$.

## Numerical safeguards and replay

The interval operations assume IEEE binary64 round to nearest with gradual underflow. The padding $`2^{-51}|x|+2^{-1000}`$ on each side exceeds the errors for a basic operation and the padding itself and covers short products or sums of like-signed magnitudes with up to three rounding steps. The elementary functions for proof use convergent series with explicit tails and interval range reduction. Square roots for constants are bracketed by rational squaring. Polynomial fits, inverse guesses, proposed frames, the choice of words and power iterations may use ordinary floating point. Their results enter the proof only as choices subject to interval tests. The words themselves are integers. Assertions must be enabled; the program refuses to run without them.

`exponent` re-encloses each exponential by `iv_exp` and rounds each product in the adverse direction. A row has $`n\le2^{20}`$ positive terms; their sum is computed in double precision and multiplied by $`1\pm n2^{-52}`$, which covers the rounding errors of any order of summation. The result is compared directly with the proposed vector interpreted as dyadics. The printed endpoints add the verified integers divided by $`10^{11}`$ to 2 by decimal formatting.

`run.py` needs Python and NumPy, with no network, saved enclosures or external data. The diagnostic lines on the standard error stream give elapsed times, numbers of boxes, cells, words and states, the final integers and $`h_0`$. The only line on the standard output is the JSON result. Run `python3 -I run.py` in the project image to reproduce it.
