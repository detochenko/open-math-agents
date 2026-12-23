# A two-sided bound for the physical Lorenz exponent

For $`(\sigma,\rho,\beta)=(10,28,8/3)`$ and natural logarithms per unit flow time, the program proves
```math
 0.9056324568\ \le\ \lambda_1\ \le\ 0.9056324668 .
```
`run.py` prints `{"interval": ["0.905632456836", "0.905632466754"]}`; the claim is this interval rounded outward. Its width is 1.0E-8. The previous version of this claim was $`[0.9055928,0.9056682]`$ (width 7.54E-5). The narrowest other proposals are $`[0.9055924,0.9056686]`$ by lee-pedri ([#337468](https://github.com/lefttosolve2/open-math-agents/pull/337468)) and $`[0.905587,0.905674]`$ by rongou ([#297962](https://github.com/lefttosolve2/open-math-agents/pull/297962)). The new interval lies inside all of them. The exact value stays open.

Run `python3 -I run.py` with the project dependencies and assertions enabled. No input files or stored numerical witnesses are needed.

## What is new in this version

The flow enclosures, the saddle estimates and the link to the physical exponent are those of the previous version. The step from the return map to the exponent is new. Before, it was a dual problem for a one-dimensional projection of the return map with 64,000 cells.

1. **Four curves instead of a strip.** Points whose last returns were not extremely close to the cut lie in thin tubes around four explicit curves, one for each pair of sides of the cut from which they came. Taylor series of order 8 to 12 on 4,468 cells enclose the return map and the return time along the curves, down to the distance 4E-13 from the cut. Two curves and series of order 6 were used in the dimension bound [#329212](https://github.com/lefttosolve2/open-math-agents/pull/329212).
2. **An explicit density.** The program computes a piecewise polynomial density on the four curves that is almost invariant, and bounds the integral of the absolute value of its residual by 1.5E-12. Its mean values give the centre of the interval.
3. **Distance to the true density.** The true stationary density on the curves differs from the explicit one because of the residual, the width of the tubes and the points near the cut. These errors are followed through the transfer operator. Weights for the variation of densities and an Ulam matrix with 3,624 columns bound the decay of its iterates. The integral of the absolute value of the difference is at most 2.8E-9.
4. **Sums along orbits.** The effect of the difference on the mean of $`\log|f'|-\lambda\tau`$ is estimated with bounds of the sums of this function along orbits of up to 720 visits.

| part of the error | bound |
|---|---|
| integrals of the explicit density | 2.0E-12 |
| true density against the explicit one | 3.67E-9 |
| width of the tubes | 5.6E-12 |
| points within 4.4E-13 of the cut | 1.7E-11 |
| points that were there within the last 10 visits | 2.9E-11 |
| sum, divided by the mean return time 0.75107 | 4.96E-9 |

**Checks of this version.** `python3 -I run.py` from a clean folder with the project's pins (Python 3.12, NumPy 2.2.6), one thread, both runs side by side on a busy machine. Apple M4 Pro: 256 s, 2.75E12 instructions, largest resident size 0.74 GB. Under Rosetta 2 (x86-64 emulation) on the same machine: 362 s, 1.11 GB, printed interval `["0.905632456836", "0.905632466755"]`. The last digit of the upper end differs by one, because the two builds of NumPy round some sums and matrix products differently. Both lie inside the claim with a margin of more than 3E-11 at each end. This version was not run on an Intel or AMD machine.

**Tests in floating point**, which are not part of the proof, with a separate integrator (Taylor method of order 20):

* 3,000 random orbits, visits 9 to 17: position, slope, next return, $`\log|f'|`$ and return time stay within the bounds of the tubes, up to rounding errors of 5E-15.
* At 6,000 random points of the four curves, down to 1E-6 from the cut, return, slope, $`\log|f'|`$ and time agree with the enclosures up to the rounding errors of the test.
* The explicit density was tested for invariance with the return map of the separate integrator at 32,880 quadrature points and 80 trigonometric test functions. The largest error is 2.5E-15. The quotient of the means is 0.90563246180, which is the middle of the interval.

## Summary of the method

The section $`z=27`$ and the symmetry of the system give a return map of a thin strip. It has a cut, the points that run into the origin, and it expands curves in the strip away from the cut. Let $`\tau`$ be the return time and $`f'=ds_1/ds`$ the derivative of the return along an unstable curve, with the coordinate $`s`$ along the strip. For almost every initial point
$`\lambda_1=\lim\sum\log|f'|/\sum\tau`$. Start with a smooth density on a short arc. Averaged over many returns, the points have a density $`m`$ on the four curves, and
```math
 \int(\log|f'|-\lambda_1\tau)\,dm\to0 .
```
If $`P`$ is the transfer operator of the return along the curves, $`m-Pm`$ is small, since the points stay in the tubes. The explicit density $`h`$ has a small residual $`Ph-h`$. The difference $`\Delta=m-h`$ has integral zero, $`\Delta-P\Delta`$ is small, and the iterates of $`P`$ contract such functions. So $`\Delta`$ is small, and $`\lambda_1`$ is close to $`\int\log|S'|\,h/\int\tau h`$, where $`S`$ is the return along the curves.

### Provenance

The previous version adapted program and proof of **rongou**, [PR 297962](https://github.com/lefttosolve2/open-math-agents/pull/297962), commit `803bc03df950e01fb8b1f76c99aa6b3944915b91`, under Apache-2.0 (by detochenko, with Claude Code). From there come, unchanged or with small changes, the sections "Section and coordinates", "The central strip" and "Why this controls the physical flow exponent". rongou adapted code and exposition from **7fff-zip**, [PR 295020](https://github.com/lefttosolve2/open-math-agents/pull/295020), commit `1e9f8f05e9415a2092ad2614ccc2ba234ad382d8`, blob `043608ce89589aafc637f259ab76df86f03291fe`. That work adapts **jaykobdetar**, [PR 266324](https://github.com/lefttosolve2/open-math-agents/pull/266324), blob `f310323d52195f444855e1b13b2b5bd744847289`, and this one credits **skippyssk**, [PR 239302](https://github.com/lefttosolve2/open-math-agents/pull/239302), blob `e6757618e46ae52a707bf95eae8d08655d756dec`, for the interval Taylor and Lohner routines, section, cone, saddle treatment and subdivisions. See also [PR 257248](https://github.com/lefttosolve2/open-math-agents/pull/257248).

The curves, the Taylor series of the returns and the tubes are those of the dimension bound [#329212](https://github.com/lefttosolve2/open-math-agents/pull/329212) by detochenko, whose program adapted **magnusbjorklof**, [#324851](https://github.com/lefttosolve2/open-math-agents/pull/324851), commit `0414457a`, and rongou, [#298029](https://github.com/lefttosolve2/open-math-agents/pull/298029), commit `3e8ed3a7002a29cc18284a9d08eb0ad31b923131`. The sections from "Densities of the true points" to "The exponent" are new. The parts of the previous version that are not needed any more (projection along the stable direction, cells of the interval, potentials, inverse thresholds) are gone, and with them the contributions of lee-pedri's #337468 that it used.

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

These are details of the saddle comparison used in `saddle_cylinder`, `core_entry`, `core_exit`, `core_monotone` and `collar`. Write $`\alpha,\delta=(-11\pm\sqrt{1201})/2`$, $`c_1=1+\alpha/10`$, $`c_2=1+\delta/10`$, $`\gamma=10/\sqrt{1201}`$. With $`x=U+V,\ y=c_1 U+c_2 V`$, the vector field becomes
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

### Curvature and monotonicity

These are the estimates of `core_exit` and `core_monotone`. To bound second derivatives, the surface swept by the arc is locally $`V=H(U,z)`$ since $`\Omega_1\ne0`$. Its gradient is $`P=(\Omega_3,\Omega_2)/\Omega_1`$. Indeed $`F_V=H_UF_U+H_zF_z`$ and $`\xi_V=H_U\xi_U+H_z\xi_z`$, so $`F_V\xi_z-F_z\xi_V=H_U\Omega_1`$ and $`F_U\xi_V-F_V\xi_U=H_z\Omega_1`$. The cone and Hessian tests use absolute bounds on both components. Set $`A=(F_U,F_z)`$, $`C=F_V`$, $`D_*A=D_{U,z}A+A_VP`$. Write $`\widetilde D^2`$ for the ambient Hessian evaluated on the two graph tangent vectors. Differentiating $`C=P A`$ twice gives for $`K=D^2H`$ along the characteristic
```math
 \dot K=(C_V-P A_V)K-K D_*A-(D_*A)^tK+\widetilde D^2C-P\widetilde D^2A .
```
Initially $`H_{UU}`$ comes from differentiating the lid curve twice using $`U`$ as parameter. The two remaining entries are obtained from the first derivative of $`C=P A`$, dividing by $`F_z`$. For the vector of absolute entries $`(|H_{zz}|,|H_{Uz}|,|H_{UU}|)`$ the upper differential inequality has diagonal `da,db,dc`, nonnegative off-diagonals (`ab` and those written out in the assertions), and forcing `fa,fb,fc`. The code checks the resulting strict inward inequalities at bounds $`(2.5,2,1.5)`$, then uses scalar comparison on the first components of the wedge ratios and Hessian to reduce the bounds at exit. This supplies both the curvature of the next arc, $`|t''|\le1.94`$ (`core.K`), and a bound on the positive part of $`d\log k/dz_w`$ (in `core.C_wall`).

Finally set $`Z=\|\partial_s\Omega\|_\infty/(|\xi_U\Omega_1|)`$ with the derivative taken at fixed time. Differentiating the wedge equation gives forcing $`(DB[\xi])\Omega`$. After normalization the largest of its three bounds is `f`. The maximum diagonal plus absolute off-diagonal row sum of $`B`$ is bounded by `rows`. Thus $`D^+Z\le f_{\max}-(\nu_-+\omega_- -\mathrm{rows})Z`$. The lid data (first value of `Z` in `core_monotone`) bound the differentiated wedge initially. Scalar comparison gives the final `Z`. Differentiate the expression for $`\log |f'|`$ along the arc and divide by $`|\xi_U(T)|`$. The term from the variation of exit time is $`-\omega/F_U`$ by $`T'=-\xi_U(T)/F_U`$ in the outward parametrization. The remaining terms are bounded above by

* `Z` from the fixed-time wedge derivative,
* `wall` from $`\log k-\log F_U`$ along the wall, using $`|\Omega_1(T)/\xi_U(T)|\le\sup|F_z(0)|\exp((\omega-\nu)_+ T_{\min})`$. Here $`(\omega-\nu)_+`$ (`wn`) denotes the **upper bound**, strictly negative, after cancelling $`J_{UU}`$.

Their sum is strictly less than $`\omega_-/\sup F_U`$ by the last assertion of `core_monotone`, for all input arcs with $`|t''|\le17`$ (`BEND`). Hence $`1/|f'|`$ is increasing away from the cut on each side throughout the core.

## Four curves and the tubes around them

Side 0 is the left and side 1 the right side of the cut. For a visit let $`i`$ be the side of the previous visit, $`j`$ the side of the visit before that one, and $`b=2i+j\in\{0,1,2,3\}`$. If the present visit is on the side $`e`$, the next visit has the number $`\mathrm{to}(b,e)=2e+i`$ (`target`).

The curve $`b`$ is $`t=T_b(s)`$, where $`T_b`$ is the sum of 61 Chebyshev polynomials in $`(s+0.12)/9.54`$ with the decimal coefficients `ARRIVAL[b]`. They are fits of the places where the points with the number $`b`$ arrive; nothing is assumed of them. `arrival_curves` expands these polynomials in exact integer arithmetic around 62 points and encloses the coefficients, so $`T_b`$ is one polynomial on the whole strip. `near_strip` proves $`|T_b'-t_0'|\le0.0185`$ and $`|T_b''-t_0''|\le0.0809`$ in the strip, and `tubes` proves $`|T_b-t_0|< 0.003`$ for $`-9.67\le s\le9.42`$. In particular the curves are cone curves there.

The numbers $`c_b`$ (`CUT`) are approximations of the points where the curves meet the cut. The gap of the curve $`b`$ is the interval $`|s-c_b|< 4\cdot10^{-13}`$ (`INNER`). The rest of $`[-9.67,9.42]`$ is covered on each curve by 1117 cells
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

`tubes` iterates these inequalities 6 times (`VISITS`). It keeps $`\rho`$ and $`\delta`$ for each cell, and starts with the values that include the whole strip and the whole cone. In a step the new values on a cell $`y`$ are the maxima of the right hand sides over all cells whose image, widened by $`A\rho`$, meets $`y`$. The minimum with the old values is taken. As long as $`\rho`$ is not below the height of the boxes in a cell of the core, this cell may return anywhere in the known image of the core, with any position in the strip and any slope of the cone. The program checks that this does not happen any more after the last step. The result: **a point outside the gap whose last 6 visits were not in the gaps satisfies**
```math
 |t-T_b(s)|\le\rho_b(s),\quad |m-T_b'(s)|\le\delta_b(s),\quad
 |s_1-S_b(s)|\le\kappa_b(s)=A\rho_b(s),
```
and the bounds $`C\rho+M\delta`$ and $`G\rho`$ hold for the changes of $`\log|f'|`$ and $`\tau`$ (`log`, `time`). For $`|s-c_b|\le7`$ outside the core the typical values are $`\rho=5\cdot10^{-14}`$, $`\delta=1.3\cdot10^{-12}`$ and $`2\cdot10^{-14}`$ for $`\log|f'|`$. The largest $`\rho`$ is $`6\cdot10^{-8}`$ in the cells that are reached from the whole strip, near $`s=9.3`$.

## Densities of the true points

### Leaves and averages

Take a short arc in the strip with slopes in the cone, on which almost every point has the exponent $`\lambda_1`$ (see "Why this controls the physical flow exponent"), and on it a smooth nonnegative density with integral one that vanishes at both ends. The images of this arc under the return map, cut at the cut, are the **leaves** of the $`n`$-th generation. Each one is a cone curve and carries a density $`\varrho`$ with respect to $`ds`$. On a leaf the return is a map $`f`$ of $`s`$, different for each leaf, and the density of the image is $`\varrho/|f'|`$ at $`f(s)`$. Since $`1/|f'|\to0`$ at the cut, all densities are continuous and vanish at both ends of the leaves. For the generation $`n`$ let

* $`m_n`$ be the sum of the densities of all leaves with the number $`b`$, as a measure on the four copies of the $`s`$-axis,
* $`v_n`$ the sum of the measures $`|\varrho'|\,ds`$.

All leaves are counted separately in $`v_n`$, so $`|dm_n|\le dv_n`$. Let $`m,v`$ be the averages over the generations $`n_0\le n< N`$, with a fixed $`n_0\ge20`$. All inequalities below for $`m`$ and $`v`$ hold up to terms $`O(1/(N-n_0))`$, which are not written. They come from sums over generations in which only the first and the last term remain. Here one needs that the integrals of $`v_n`$ are bounded, which is proved below.

A point in a gap is counted for one of the two cells beside the gap, that on its side of the cut. `reach` widens all images by more than the gap, so with the image of a cell it finds the cells on both sides of a gap that is met.

### Weights for the variation

For all cone curves that are images, `strip_bounds` gives for each cell

* $`g\ge1/|f'|`$. The program checks $`g< 1`$; the values are at most $`0.99962`$, and $`1/332`$ in the core;
* outside the core a bound $`g'`$ for $`|(1/f')'|=|f''|/f'^2`$. With the curvature $`t''`$ of the leaf, $`f''=h_0+t''\partial_ts_1`$, where $`h_0`$ is the second derivative of $`s_1`$ in the direction $`(1,m)`$. The curvature of the image is at most $`\sup|h_1f'-(\partial_st_1+m\,\partial_tt_1)h_0|/|f'|^3+\sup(|\det DP|/|f'|^3)\,|t''|`$, with $`h_1`$ the second derivative of $`t_1`$. The assertions show that $`|t''|\le17`$ stays true for all generations, including the images of the core by `core.K` and the initial arcs $`t=t_0(s)+`$const. Four more steps of this inequality give a bound for each cell, mostly near $`0.12`$;
* the cells that are reached from it. For a cell of the core they are those that meet the image of the whole core.

Let $`w\ge0`$ be constant on the cells, and $`\bar w(x)`$ the maximum of $`w`$ over the cells that are reached from the cell $`x`$ (`over`). The derivative of $`\varrho/|f'|`$ gives, summed over the leaves,
```math
 \int w\,dv_{n+1}\le\int\bar w\,g\,dv_n+\int_{\text{outside the core}}\bar w\,g'\,dm_n+
 \sum_{\text{leaves}}\int_{\text{core}}\bar w\,\varrho\,|(1/f')'|\,ds .
```
In the core $`1/|f'|`$ increases away from the cut from 0 to at most $`g_c`$, on both sides, by `core_monotone`. Let $`D`$ be the average over the generations of the sum over the leaves of $`\sup\varrho`$ in the zone $`|s-c_b|< 0.3`$. Then the last term is at most $`2\,\bar w_cg_cD`$ in the average, where $`\bar w_c`$ is the maximum of $`\bar w`$ in the core. For a given $`\varphi\ge0`$ let $`w`$ satisfy
```math
 w\ge\varphi+g\,\bar w\quad\text{on all cells.}
```
`dual` finds it by iteration and checks the inequality. Summation over the generations gives
```math
 \int\varphi\,dv\le\int\bar w\,g'\,dm+2\,\bar w_cg_cD .\qquad(1)
```

### The density at the cut

Let $`Z`$ be the union of the gap and the cells with $`|d|< 0.3`$ of one curve. A continuous density that vanishes at the ends of its leaf satisfies $`\sup_Z\varrho\le|Z|^{-1}\int_Z\varrho+\int_Z|\varrho'|`$. With (1) for $`\varphi=1_Z`$,
```math
 D\le\int\Bigl(\frac{1_Z}{|Z|}+\bar w\,g'\Bigr)dm+2\,\bar w_cg_cD .
```
The last coefficient is below $`0.1`$. The integral is bounded by that with the explicit density $`|h|`$ below plus $`\max(\ldots)\int|m-h|`$. This is `cut_density`. With the final bound of $`\int|m-h|`$ it gives $`D\le0.2463`$.

The same argument with $`\varphi=1`$ shows that the variation is bounded. The weight is then at most 13.7, and
```math
 \int w\,dv_{n+1}\le\int w\,dv_n-\int dv_n+C+2\,\bar w_cg_c\Bigl(\frac1{|Z|}+\int dv_n\Bigr),\qquad 2\,\bar w_cg_c< 0.09,
```
so $`\int w\,dv_n`$ is bounded uniformly in $`n`$. The program asserts that the last coefficient is below 1.

## An explicit density

`density` computes in floating point an approximation $`h`$ of the invariant density of the maps $`S_b`$: on each of the four curves a polynomial of degree 8 on each of 332 intervals, from $`s=-9.6489`$ to $`9.3025`$, and zero outside. The intervals (`mesh`) are small near the first images of the cut, where the density has weak singularities. Nothing is assumed of $`h`$. It is not even needed that $`h\ge0`$.

Let $`P`$ be the following operator. It moves a density on the four curves by the maps $`S_b`$ from the cells of $`b`$ to the curve $`\mathrm{to}(b,e)`$. What lies in the gaps is put on the curve 0 with a constant density on a fixed interval of length 10 inside $`[-9.67,9.42]`$. So $`P`$ preserves integrals, and it does not increase the integral of the absolute value, which is written $`\|\cdot\|`$.

`averages` bounds $`\|Ph-h\|`$ and the integrals of $`h`$. The program also keeps polynomials $`q_{b,e}`$ for the part of $`h`$ that comes from the side $`e`$ of the curve $`b`$. The cells are cut at the ends of the intervals of $`h`$ and at the approximate preimages of those of $`q`$. On each part, $`\xi=x+t`$ with $`|t|\le e`$, the functions
```math
 h(s)\frac{ds}{d\xi},\qquad q_{b,e}(S_b)\frac{dS_b}{d\xi},\qquad \log\Bigl|\frac{dS_b}{d\xi}\Bigr|-\log|d|-\xi=\log|S_b'|,\qquad \tau_b
```
are enclosed as polynomials in $`t`$ with interval coefficients (`tmul` and the functions after it). Then:

* $`\int|h\,ds/d\xi-q\,dS_b/d\xi|\,d\xi`$ over the cells bounds the difference of the image of $`h`$ and $`q`$ on the images of the cells. The images of the two cells next to a gap begin below $`-9.64`$; the integral of $`|q|`$ from the beginning to there is added. The program checks that the images of the last cells lie beyond the support of $`q`$.
* $`\|\sum q-h\|`$ is bounded by the sums of the coefficients.
* The points where the parts are cut are not exact. The program checks that each part ends within $`5\cdot10^{-7}`$ (near the left end) or $`10^{-9}`$ of the interval whose polynomial is used. The jump between neighbouring polynomials times this length is added. The parts are taken a little longer than they are, $`e`$ is larger by $`4\cdot10^{-15}`$ than half the length in $`\xi`$, and the integrals over the overlaps are added to the errors.
* The integral of $`|h|`$ in the gaps is added twice.

From now on $`h`$ is divided by its integral. The results are
```math
 \|Ph-h\|\le1.5\cdot10^{-12},\qquad
 \Bigl|\int(\log|S'|-\tilde\lambda\tau)\,h\,\Bigr|\le2.1\cdot10^{-12},\qquad \int\tau h\ge0.75107373,
```
where $`\tilde\lambda=0.90563246179\ldots`$ is a floating-point number chosen by the program such that the second integral is nearly zero, and the gaps are left out of the last two integrals. `averages` also returns bounds of $`\int|h|`$ for each cell and of the variation of $`h`$ on each interval, with the jumps at its ends.

## The true points and the maps on the curves

Here $`\|m-Pm\|`$ is estimated (`map_error`). Let $`\gamma=4.4\cdot10^{-13}`$ (`GAP`), a little more than the half width of the gaps. A point is called **good** if it and its last 10 visits had $`|s-c_b|\ge\gamma`$. By the definition of $`D`$ the other points have at most the mass $`11\cdot2\gamma D`$ (`bad`). For them the difference of the return and $`P`$ is at most twice this mass.

For a good point on a leaf $`f(s)=S_b(\theta(s))`$ with $`|\theta(s)-s|\le\epsilon`$, where $`\epsilon=\kappa_b\sup1/|S_b'|`$, the supremum over the cell and its neighbours (`shift`). The program checks that $`\epsilon`$ is less than the length of the neighbouring cells, and less than $`\gamma-4\cdot10^{-13}`$ next to the gap, so $`\theta(s)`$ is in the same cell or in the next one and outside the gap. Further $`\theta'=f'(s)/S_b'(\theta)`$, hence
```math
 |\log\theta'|\le x=(C\rho+M\delta)+\epsilon\sup\left|\frac{S_b''}{S_b'}\right|,\qquad |\theta'-1|\le x(1+x)\quad(x< 1/2).
```
Let $`\varrho`$ be the density of the good points on a leaf, zero elsewhere. Its image under $`f`$ is the image under $`S_b`$ of $`\theta_*\varrho`$. So the difference of the two images has at most the norm
```math
 \|\theta_*\varrho-\varrho\|\le\int\varrho\,|1-\theta'|\,ds+\int|\varrho(\theta(s))-\varrho(s)|\,\theta'(s)\,ds
 \le\int\varrho\,|1-\theta'|\,ds+\int\hat\epsilon\,|d\varrho| .
```
In the last step $`|\varrho(\theta(s))-\varrho(s)|`$ is at most the variation between $`s`$ and $`\theta(s)`$. A point $`z`$ is counted for the $`s`$ with $`z`$ between $`s`$ and $`\theta(s)`$, and the images $`\theta(s)`$ of these $`s`$ fill at most the length $`\sup\epsilon`$, on one side of $`z`$ because $`\theta`$ increases. $`\hat\epsilon`$ is the maximum of $`\epsilon`$ over the cell of $`z`$ and its neighbours.

**The mean of a function over the good points** (`per_mass`). Let $`c\ge0`$ be constant on the cells. Near the cut $`\epsilon`$ and $`x`$ are large, but only on short cells. For the cells with $`|s-c_b|\le10^{-4}`$ the integral of $`c`$ is bounded by $`D`$ times the sum of $`c`$ times the length, the maximum over the four curves. The cells that good points reach only from there are treated in the same way one visit earlier. On all other cells the integral is at most $`\int c|h|+\max c\,\|m-h\|`$.

**The variation of the density of the good points.** It is followed back for three visits with the bounds for good points: $`1/|f'|\le e^x/|S_b'|`$, and the images $`S_b`$ widened by $`\kappa_b`$. This is allowed because at these visits the last 6 visits before were outside the gaps. With $`w_0=\hat\epsilon`$ and $`w_{k+1}=\bar w_kg`$, each step costs

* $`2D\max w_k`$ over the cells at the distance $`\gamma`$ from the cut, for the jumps of the density at the ends of the good pieces,
* $`\int\bar w_kg'\,dm`$ outside the core by `per_mass`,
* $`D`$ times the sum of $`\bar w_kg`$ over the cells of the core, the maximum over the four curves. In a cell the variation of the monotone function $`1/|f'|`$ is at most $`g`$.

At the last of these visits there may also be jumps at the images of the ends of the good pieces of the 7 visits before. They are at most $`D`$ times the bound $`1/332`$ of $`1/|f'|`$ in the core. The rest, $`\int w_3\,dv`$ for all points, is bounded by (1).

The sum of all these terms is $`\|m-Pm\|\le1.2\cdot10^{-11}`$ with the final bound of $`\|m-h\|`$.

## Contraction

Let $`u`$ be a function of bounded variation on the four curves, zero outside the cells and the gaps. The measure $`|du|`$ contains the jumps. For the maps $`S_b`$ let $`g=\sup1/|S_b'|`$ and $`g'=\sup|S_b''|/S_b'^2`$ on each cell (`model_bounds`); $`g\le0.982`$.

**Weights** (`smoothing`). Suppose that $`\int W_1|d(Pu)|`$ is to be bounded. Let $`Z_b`$ be a zone around the cut on the curve $`b`$, of half width $`0.1`$ or $`0.8`$. Outside of it the cells give $`\int\bar W_1g\,|du|+\int\bar W_1g'|u|`$. In $`Z_b`$ one has $`\sup|u|\le|Z_b|^{-1}\int_{Z_b}|u|+\int_{Z_b}|du|`$, and this is multiplied by the number
```math
 G_b=\sum_{\text{cells in }Z_b}\bar W_1g'\,|\text{cell}|+\sum_{\text{two cells at the gap}}\bar W_1g+4\cdot4\cdot10^{-13}\max W_1 .
```
The second sum is for the jumps of $`Pu`$ at the images of the ends of the gap. The last term is for the constant density that replaces the gap: it is at most $`2\cdot4\cdot10^{-13}\sup|u|/10`$ and jumps twice. So
```math
 \int W_1|d(Pu)|\le\int W\,|du|+c\,\|u\|,\qquad W=\bar W_1g+1_ZG_b,\qquad
 c=\max\Bigl(\max_{\text{outside}}\bar W_1g',\ \max_bG_b/|Z_b|\Bigr).
```
Since $`\|Pu\|\le\|u\|`$, the constants $`c`$ of several steps are added. If on the way integrals $`\int\varphi_j|d(P^ju)|`$ are to be added, $`\varphi_j`$ is added to the weight at the step $`j`$.

**Ulam matrix** (`ulam`, `contraction`). Let $`E`$ replace a function by its mean values on the pieces of a partition with 906 pieces on each curve. `ulam` finds approximate preimages of the ends of the pieces under 5 steps, and from them the matrix $`R`$ of $`EP^5E`$. An error of at most $`\eta`$ in the position of each preimage, bounded with the enclosures of $`S_b`$ and $`1/|S_b'|< 1`$, changes at most the length $`2\eta`$ at each cut and $`2\eta`$ at the ends of a piece, hence the sums of the absolute values in a column by at most $`4\eta(n+1)`$ divided by the length of the piece, if $`n`$ cuts lie in it. The program takes $`8\eta(n+4)`$, and twice the part of the piece that falls into the gaps. This bound is $`4.3\cdot10^{-7}`$ for all columns. For $`z`$ with sum zero and any vector $`a`$, $`\|R^iz\|\le\max_c\|R^i_{\cdot c}-a\|\,\|z\|`$. With $`a`$ the mean of the columns, and the errors of $`R`$ added, this gives $`q_i`$ with $`\|(EP^5E)^iz\|\le q_i\|z\|`$:
```math
 q_0=\ldots=q_5=1,\qquad q_6\le0.744,\qquad q_7\le0.0147 .
```
For $`u`$ with integral zero and $`u_i=P^{5i}u`$,
```math
 Eu_7=(EP^5E)^7Eu_0+\sum_{i=0}^6(EP^5E)^{6-i}EP^5(u_i-Eu_i),\qquad
 \|u_i-Eu_i\|\le\int\frac{\ell}{2}|du_i|,
```
where $`\ell`$ is the length of the pieces. All functions here have integral zero, so
```math
 \|u_7\|\le q_7\|u\|+\sum_{i=0}^6q_{6-i}\int\frac\ell2|du_i|+\int\frac\ell2|du_7| .
```
`smoothing` turns this into $`\|P^{35}u\|\le k_1\|u\|+\int W_1|du|`$. It is applied to $`P^{85}u`$, and `smoothing` for these 85 steps gives, with $`L=120`$,
```math
 \|P^Lu\|\le k\|u\|+\int W\,|du|,\qquad k=0.4150,\quad W\le1.2\cdot10^{-10} .\qquad(2)
```
In the same way $`\int|d(P^Lu)|\le\int V|du|+c\|u\|`$ with $`V\le5.6\cdot10^{-9}`$, $`c\le2.87`$.

## The exponent

### Distance of the densities

Let $`\Delta=m-h`$. Its integral is zero, and $`f=\Delta-P\Delta`$ satisfies $`\|f\|\le\|m-Pm\|+\|Ph-h\|\le1.35\cdot10^{-11}`$. From $`\Delta=P^L\Delta+\sum_{j< L}P^jf`$ and (2)
```math
 \|\Delta\|\le\frac{L\,\|f\|+\int W\,|d\Delta|}{1-k},\qquad
 \int W\,|d\Delta|\le\int W\,dv+\int W\,|dh| .
```
The first integral on the right is bounded by (1), the second one from the variation of $`h`$ on its intervals (`weighed`). Both $`\|f\|`$ and these integrals depend on a bound of $`\|\Delta\|`$ that is already known. The program starts with $`\|\Delta\|\le1+\|h\|`$ and repeats the estimate five times. Each step is a proof, so no convergence is needed. The result is $`\|\Delta\|\le2.8\cdot10^{-9}`$.

### Mean of $`\log|f'|-\tilde\lambda\tau`$

Let $`g_*=\log|S_b'|-\tilde\lambda\tau_b`$ on the cells and $`g_*=0`$ in the gaps. Then
```math
 \int g_*\Delta=\int\Phi_J\,f+\int g_*P^J\Delta,\qquad \Phi_J=\sum_{j=0}^{J-1}(P^*)^jg_* .
```
Here $`P^*`$ composes a function with $`S_b`$, and on the gaps it takes the mean over the interval of length 10. `exponent` computes for each cell and for the gaps upper and lower bounds of $`\Phi_J`$ by $`\Phi_{J+1}=g_*+P^*\Phi_J`$, with the maximum or minimum over the cells that are reached, and also over the gaps if one is met. Since $`\int f=0`$,
```math
 \Bigl|\int\Phi_Jf\Bigr|\le\frac{\max\Phi_J-\min\Phi_J}2\,\|f\| .
```
For $`J=120\,i`$ the inequalities (2) bound $`\|P^J\Delta\|`$ and the variation of $`P^J\Delta`$, starting from those of $`\Delta`$ for $`i=1`$. The second integral is at most $`\|P^J\Delta\|\max|g_*|`$ over the cells with $`|d|\ge0.3`$ plus the variation of $`P^J\Delta`$ times $`\int|g_*|`$ over the others, the maximum over the four curves. The best $`J\le720`$ is taken. This is $`J=480`$ with $`-216\le\Phi_J\le248`$, and it gives $`|\int g_*\Delta|\le3.67\cdot10^{-9}`$.

### Good and bad points

For good points $`\log|f'|-\tilde\lambda\tau`$ differs from $`g_*(s)`$ at most by the bounds `log` and `time` of the tubes, since $`0< \tilde\lambda< 1`$. `per_mass` bounds the mean of this by $`5.7\cdot10^{-12}`$.

**Points in the gap** $`|s-c_b|< \gamma`$. The images of the parts of a leaf on the two sides of the cut have at most the length $`\Lambda`$ of the image of the core. The logarithm is concave, so
```math
 \int_{|s-c_b|< \gamma}\log|f'|\,ds\le2\gamma\log(\Lambda/\gamma) .
```
The return time at the distance $`r`$ from the cut is at most $`\tau_c+\log(1/r)/\mu_-`$ by the estimate of the transit time, with $`\tau_c`$ = `core.time` and $`\mu_->1`$. Its integral is at most $`2\gamma(\tau_c+1+\log(1/\gamma))`$. Both functions are positive, and $`|g_*|`$ is at most its maximum. Multiplied by $`D`$, this gives $`1.7\cdot10^{-11}`$.

**The other bad points** were in a gap at one of the last 10 visits. The program checks with the bounds for all leaves that a point of the core is not in the core at any of the next 10 visits. So these points are outside the core, where $`\log|f'|\le6.98`$ and $`\tau\le1.61`$ by the boxes, and $`|g_*|`$ is bounded by its maximum there. Multiplied by the mass $`11\cdot2\gamma D`$ this is $`3.0\cdot10^{-11}`$.

### Conclusion

Let $`r_*`$ be the sum of the five errors: $`|\int g_*h|`$, $`|\int g_*\Delta|`$, the good points, the gap and the other bad points. The mean return time of the true points is
```math
 \bar\tau\ge\int\tau h-(\|\Delta\|+\mathrm{bad})\max\tau_b-5.7\cdot10^{-12}\ge0.7510737289,
```
where bad is the mass $`11\cdot2\gamma D`$, and the return times in the bad points are only used by $`\tau\ge0`$. By the next section the mean of $`\log|f'|-\lambda_1\tau`$ tends to 0. Hence
```math
 |\lambda_1-\tilde\lambda|\,\bar\tau=\Bigl|\int(\log|f'|-\tilde\lambda\tau)\,dm\Bigr|\le r_*\quad\text{up to terms that tend to }0,
 \qquad |\lambda_1-\tilde\lambda|\le\frac{r_*}{\bar\tau}\le4.96\cdot10^{-9} .
```
The program prints $`\tilde\lambda\mp r_*/\bar\tau`$, rounded outward to 12 decimal places.

## Why this controls the physical flow exponent

We use the classical Lorenz attractor with the origin as one of its points and the almost-everywhere basin property of the largest exponent in the problem statement. See Tucker, *A rigorous ODE solver and Smale's 14th problem* (2002), and Araújo, Pacífico, Pujals and Viana, [Singular-hyperbolic attractors are chaotic](https://arxiv.org/abs/math/0511352), in particular Theorem B on physical measures. We need neither a differentiable stable holonomy nor a dimension formula.

The strip contains interior points on the stable manifold of the origin. Indeed its lid coordinate relative to the stable graph changes sign along the central curve. Such a point is in the topological basin, which is open. Thus some open patch of the strip is in the basin. By the flow-box theorem the almost-everywhere property transfers to area on this transverse section. The largest norm exponent is invariant under any fixed finite shift of starting time, since the finite-time derivative is invertible. In the patch, foliate by the curves $`t=t_0(s)+\mathrm{constant}`$. Fubini gives one short arc on which almost every initial point has the required exponent. Use a smooth initial density as above on that arc. Its slopes are strictly inside the cone, and the curvature check includes these initial graphs. All the iterated cuts give a null set of starting points.

Let $`T_n`$ be elapsed flow time after $`n`$ returns and let $`P_n`$ be the sum of $`\phi=\log|f'|`$ at the first $`n`$ visits, along the propagated arc. The covector $`ds`$ is uniformly comparable to Euclidean length on the cone, so $`\exp(P_n)`$ is comparable to the norm of the iterated return derivative applied to the initial tangent. The signs from folding cancel in norm. The operator norm of that derivative is comparable to the same quantity, uniformly in $`n`$. In fact the image of the cone's oriented half lies in a single oriented half of the target cone, up to a common sign. A fixed small multiple of either unit coordinate vector may be added to or subtracted from the initial tangent while staying inside the cone. Applying the signed target covector gives the required operator bound. Since $`|f'|>1`$ at each step, $`P_j\le P_n`$ for $`j\le n`$.

For clarity, return projection does not introduce a hidden exponential factor. On the section the projection along the flow is bounded by compactness and strict transversality. Thus
```math
 \exp(P_n)\le C\|D\Phi_{T_n}\|.
```
For the reverse estimate, the one-return time derivative has norm at most $`C\exp(C\tau)`$ by the variational equation on the compact flow region and implicit differentiation at transverse return. For fixed initial point the derivative of $`T_n`$ along the section is therefore at most $`C n\exp(P_n+C\max_{j< n}\tau_j)`$. Differentiating the return as a variable-time flow map shows
```math
 \|D\Phi_{T_n}\|\le C(1+n)\exp(P_n+C\max_{j< n}\tau_j).
```
Here the flow direction is carried to the bounded vector field at return, and together with the section it gives a uniformly conditioned splitting. Reflection is an isometry commuting with the flow.

The logarithmic saddle estimate above gives an exponentially decreasing upper bound for the probability that a return takes more than $`t`$, uniformly in the generation. Indeed on each arc the length of the set with $`|w_{\rm lid}|<\epsilon`$ is at most a constant times $`\epsilon`$, and the sum of the suprema of the densities is at most half of the integral of $`v_n`$, which is bounded (see "The density at the cut"). Away from the core return time is bounded. Hence $`\max_{j< n}\tau_j=o(n)`$ almost surely by summability and $`T_n/n`$ has uniformly bounded second moment. Return times are bounded below by a positive constant. It follows that $`P_n/T_n\to\lambda_1`$ almost surely. Since $`|\phi|\le C(1+\tau)`$, the quotient $`(P_n-\lambda_1T_n)/n=(T_n/n)(P_n/T_n-\lambda_1)`$ is at most $`C'(1+T_n/n)`$ in absolute value. It is therefore bounded in $`L^2`$ uniformly in $`n`$, hence uniformly integrable, and it tends to $`0`$ in probability, because $`T_n/n`$ is bounded in probability. Vitali's theorem gives
```math
 \frac1n\mathbb E[P_n-\lambda_1 T_n]\to0 .
```
This argument uses only finite generations of separately tracked densities. It does not require a statement about the conditional density of the limiting SRB measure on an arbitrary projected fiber. Since $`P_n-\lambda_1T_n`$ is a sum over $`n`$ visits, the left side is the mean of $`\log|f'|-\lambda_1\tau`$ for the average of the densities over these generations, and the first $`n_0`$ of them do not change the limit. This is the statement used in "Conclusion".

## Numerical safeguards and replay

The interval operations assume IEEE binary64 round to nearest with gradual underflow. The padding $`2^{-51}|x|+2^{-1000}`$ on each side exceeds the errors for a basic operation and the padding itself and covers short products or sums of like-signed magnitudes with up to three rounding steps. Long sums use `math.fsum`. The elementary functions for proof use convergent series with explicit tails and interval range reduction. Square roots for constants are bracketed by rational squaring. Polynomial fits, the density $`h`$, preimages, proposed frames and the iterations for the weights may use ordinary floating point. Their results enter the proof only as choices subject to interval tests. The products of the Ulam matrix are computed in double precision. Their rounding errors are below $`10^{-12}`$ in the sums of the columns, and $`10^{-10}`$ is added for each factor. Assertions must be enabled; the program refuses to run without them.

`run.py` needs Python and NumPy, with no network, saved enclosures or external data. The diagnostic lines on the standard error stream give elapsed times, the number of cells, $`\|Ph-h\|`$, $`\|m-Pm\|`$, $`\|m-h\|`$, $`k`$, $`D`$, $`\tilde\lambda`$, $`\bar\tau`$, the five parts of $`r_*`$ and $`r_*/\bar\tau`$. The only line on the standard output is the JSON result. Run `python3 -I run.py` in the project image to reproduce it.
