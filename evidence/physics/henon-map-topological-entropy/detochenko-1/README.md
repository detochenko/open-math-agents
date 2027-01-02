# Topological entropy of the Hénon map at a = 7/5, b = 3/10

For $`H(x,y)=(1+y-\frac75x^2,\frac3{10}x)`$ on the set $`K`$ of bounded orbits the program proves

```math
0.46493607871927\le h_{top}(H|_K)\le 0.46493607886907 .
```

The width is 1.498E-10. `run.py` prints `{"interval": ["0.46493607871928948", "0.46493607886905284"]}`; the claim leaves about 2E-14 at each end for other processors.
Both ends are new. The best open proposals that I know are 0.464936077856 from below
([#401707](https://github.com/lefttosolve2/open-math-agents/pull/401707)) and 0.46493607947752 from above
([#421836](https://github.com/lefttosolve2/open-math-agents/pull/421836)); they differ by 1.6E-9.

The method is different from the word graphs of those proposals. The states are 97,811 arcs of the unstable curve of a fixed point, each with a thin strip
around it. The arcs are cut where the curve folds, at leaves of the stable manifold. One graph gives both ends. Only the folds are treated differently:
they are left out for the lower bound and counted twice for the upper bound. The folds narrower than about $`10^{-10}`$ are not resolved, and this is the width of the interval.

## 1. Notation

With $`y=\frac3{10}x_{i-1}`$ an orbit is a sequence with $`x_{i+1}=1-ax_i^2+bx_{i-1}`$, $`a=\frac75`$, $`b=\frac3{10}`$. I use the coordinates $`(x_i,x_{i-1})`$, so

```math
H(x,y)=(1-ax^2+by,\;x),\qquad \det DH=-b .
```

On $`K`$ we have $`|x_i|\le10/7`$, because $`S=\sup|x_i|`$ satisfies $`aS^2\le1+(1+b)S`$. The fixed points are $`p_0`$ with $`x=x_*=0.6313\ldots`$ and $`p_1`$ with $`x=-1.1313\ldots`$
The eigenvalues of $`DH(p_0)`$ are $`\lambda=-1.92\ldots`$ and $`0.155\ldots`$ The unstable curve is $`W^u(p_0)=\{(x(z),x(z/\lambda)):z\in ℝ\}`$ with the entire function

```math
x(\lambda z)=1-a\,x(z)^2+b\,x(z/\lambda),\qquad x(0)=x_*,\quad x'(0)=1 .
```

All determinants below are $`\det(u,v)=u_1v_2-u_2v_1`$, also for complex vectors. $`B(c,r)`$ is a disc in $`ℂ`$.

## 2. Periodic points lie in the closure of the unstable curve

**Lemma 1.** Every periodic point of $`H`$ other than $`p_1`$ lies in $`cl\,W^u(p_0)`$.

*Checked by interval arithmetic* (PART 6 (F), `mpmath.iv`, with a proved bound for the tail of the series). Let $`z_t=1.167\ldots`$ be the first positive zero of $`x'`$. Then $`x'\gt0`$ on $`[\lambda z_t,z_t)`$ and
$`x(z)\lt x(z_t)`$ for $`z_t\lt z\le\lambda^2z_t`$. The values $`x_{tip}=x(z_t)`$, $`y_t=x(z_t/\lambda)`$, $`x_T=x(\lambda z_t)`$ satisfy $`1.26\lt x_{tip}\lt1.28`$, $`-0.05\lt y_t\lt0`$, $`x_T\lt-1.2`$.

*The curve.* For $`z\in[\lambda z_t,z_t]`$ the curve is the graph $`y=Y(x)`$ of a decreasing function from $`[x_T,x_{tip}]`$ onto $`[y_t,x_{tip}]`$. Extend $`Y`$ by constants to $`ℝ`$ and put
$`G(y)=1-ay^2+bY(y)`$. The functional equation gives $`G(x(w))=x(\lambda w)`$ for $`w\in[\lambda z_t,z_t]`$. Hence $`Y(G(y))=y`$ for $`y\in[y_t,x_{tip}]`$, the points $`(G(y),y)`$ with $`y\in[x_T,x_{tip}]`$ lie on $`W^u(p_0)`$, and
$`G\le x_{tip}`$ everywhere (left of $`x_T`$ the function $`G`$ increases, right of $`x_{tip}`$ it decreases).

*Step 1: $`x_{j-1}\le Y(x_j)`$ on* $`K`$. Put $`e_j=x_{j-1}-Y(x_j)`$. The recurrence reads $`x_j=G(x_{j-1})+b\,e_{j-1}`$. Let $`e_j\gt0`$. Then $`x_{j-1}\gt y_t`$.
(i) If $`x_{j-1}\le x_{tip}`$, then $`e_{j-1}\gt0`$: otherwise $`x_j\le G(x_{j-1})`$ and $`Y(x_j)\ge x_{j-1}`$.
(ii) If $`x_{j-1}\gt x_{tip}`$, then $`e_{j-2}\gt0`$, because $`G\le x_{tip}`$. In case (ii) $`x_j\le1-1.26^2a+\frac{10}7b\lt-0.79`$ and $`x_{j+1}\lt0.56`$.
So going back from one positive $`e_j`$ we find positive $`e_i`$ for infinitely many $`i`$, each with $`x_{i-1}\gt y_t\gt-0.05`$. Case (ii) can occur only in the first step: a later occurrence would need $`x_j\gt-0.05`$ or $`x_{j+1}\gt x_{tip}`$.
Thus for all $`i\le i_0`$: $`e_i\gt0`$ and $`-0.05\lt x_{i-1}\le x_{tip}`$.
From $`ax_i^2=1+bx_{i-1}-x_{i+1}`$ we get first $`x_i\lt1.013`$ and then, for smaller $`i`$, $`x_i\lt0.984`$. Since $`Y(0.25)\gt Y(x_*)=x_*`$, $`G(0.25)\gt1.10`$, so $`x_i\lt G(0.25)`$ and $`u=Y(x_i)\gt0.25`$.
On $`[0.25,x_{tip}]`$ we have $`G'\le-2a\cdot0.25=-0.7`$. With $`v=x_{i-1}=u+e_i`$ and $`G(u)=x_i=G(v)+be_{i-1}`$ this gives $`0.7\,e_i\le b\,e_{i-1}`$, so $`e_i\le\frac37e_{i-1}`$ for all $`i\le i_0-2`$.
The $`e_i`$ are bounded, so $`e_i\le0`$, a contradiction. Consequently also $`x_j\le G(x_{j-1})\le x_{tip}`$ on $`K`$.

*Step 2: a stable leaf.* On functions $`L`$ from $`I=[0.25,0.85]`$ to $`[0.48,0.745]`$ with slopes in $`[0,0.3]`$ the operator $`L\mapsto\sqrt{(1+bv-L(L(v)))/a}`$ maps this set into itself
(values in $`[0.485,0.745]`$, slopes in $`[0.10,0.23]`$) and contracts the supremum norm by $`1.3/(2a\cdot0.48)\lt0.97`$. Its fixed point satisfies $`H(L(v),v)=(L(L(v)),L(v))`$, so its graph lies in $`W^s(p_0)`$.
For $`y\in[-0.9,1.28]`$ let $`L(y)`$ be the solution $`w\in I`$ of $`aw^2+L(w)=1+by`$. It exists because $`0.25^2a+L(0.25)\lt0.0875+x_*\lt0.73=1-0.9\,b`$ and $`0.85^2a+x_*\gt1+1.28\,b`$. The extended $`L`$ increases, and its graph is mapped into the first graph.

*Step 3.* Let $`D_1=\{-0.9\le y\le1.28,\ L(y)\le x\le G(y)\}`$. At $`y=-0.9`$ and for $`y\gt x_*`$ we have $`G\lt L`$, so the boundary of $`D_1`$ consists of pieces of the two graphs: it lies in $`W^u(p_0)\cup graph(L)`$.
Let an orbit in $`K`$ never visit $`D_1`$. If $`x_{j-1}\ge-0.9`$, step 1 gives $`x_j\lt w:=L(x_{j-1})`$. If in addition $`x_j\ge0`$, then $`x_{j+1}=a(w^2-x_j^2)+L(w)\gt L(x_j)`$, so the next point is in $`D_1`$. Hence $`x_j\lt0`$.
If $`x_{j-1}\lt-0.9`$, then $`x_j\lt0.25`$; $`0\le x_j\lt0.25`$ is impossible because then $`x_{j+1}\gt0.48`$, while the previous sentence gives $`x_{j+1}\lt0`$. So all $`x_j\lt0`$. Then $`ax_j^2=1+bx_{j-1}-x_{j+1}`$ gives in turn
$`|x_j|\ge0.63,\ 0.92,\ 1.03`$, and $`x_j=-\sqrt{(1+bx_{j-1}-x_{j+1})/a}`$ is a contraction (factor $`1.3/(2a\cdot1.03)\lt0.46`$) with the fixed point $`p_1`$.

So a periodic $`z\ne p_1`$ has an iterate $`z'\in D_1`$, and $`z'\in H^n(D_1)`$ for all multiples $`n`$ of the period. The area of $`H^n(D_1)`$ is $`b^n|D_1|\to0`$, so the distance of $`z'`$ to the boundary of $`H^n(D_1)`$ tends to 0.
This boundary lies in $`W^u(p_0)\cup H^n(graph(L))`$, and $`H^n(graph(L))\to p_0`$. Therefore $`z'\in cl\,W^u(p_0)`$. $`\square`$

## 3. The tower

A **state** $`s`$ has a polynomial arc $`P_s:ℂ\to ℂ^2`$ (degree at most 42, real coefficients, parameter interval $`[-1,1]`$), a polynomial field $`n_s`$ of degree at most 4, the function $`D_s=\det(P_s',n_s)`$ and the **chart**

```math
\Psi_s(t,m)=P_s(t)+m\,\frac{n_s(t)}{D_s(t)} .
```

A point $`q`$ has the coordinates $`(t,m)`$ if and only if $`\det(q-P_s(t),n_s(t))=0`$ and $`m=\det(P_s'(t),q-P_s(t))`$. Each state has a number $`\mu_s\gt0`$ and a function $`\Theta_s\gt0`$ on $`[-1,1]`$, constant on the cells of a partition
(at a common end of two cells both values are allowed). The domain is $`\Omega_s\times\{|m|\le\mu_s\}`$ with $`\Omega_s=\bigcup_uB(u,\Theta_s(u))`$. $`\mu_s`$ is at most 7.2E-11.

An uncut state has one **ordinary edge** $`s\to c`$. A state whose image has a fold is cut: it has a *left leg* and a *right leg* (ordinary edges) and one **fold edge** $`s\to v`$. The target $`v`$ is a short straight arc across the fold.
An ordinary edge has a real function $`A`$ with $`H(P_s(A(t')))\approx P_c(t')`$. For the first edge into a state, $`A`$ is affine and $`P_c`$ was made from it. The other edges join an arc which already exists; there $`A`$ is given by one polynomial of degree at most 7 on each cell
(or on up to 81 sub-cells).

*Origin of the data* (PART 1, not part of the proof). The tower starts with one long arc of $`W^u(p_0)`$. The ends of the legs are put on leaves of $`W^s(p_0)`$ at the distance of the fold tips of all similar folds (classes of folds by the symbols of the past, block `CFG`).
Each end is then named by (leaf, age), and two arcs with the same names of their ends are identified. This makes the graph finite.
The directions $`n_s`$ are close to the stable directions at both ends. PART 5 finds $`\Theta,\mu`$ by a monotone iteration. Nothing of this has to be correct: PART 6 checks all conditions below for the final numbers.

## 4. The conditions on one edge

**Ordinary edges.** Fix $`e:s\to c`$, a cell of $`c`$ and $`t'`$ with distance less than $`\Theta`$ from the cell, $`|m|\le\mu_s`$. I look for $`v`$ with $`|v|\lt\tau`$ such that $`t=A(t'+v)`$ solves

```math
F(v)=\det\bigl(H(\Psi_s(t,m))-P_c(t'),\,n_c(t')\bigr)=0 .
```

Let $`E(w)=H(P_s(A(w)))-P_c(w)`$, $`q=\sup|m/D_s|`$ and $`V=DH(P_s)n_s=(-2axn_{s,1}+bn_{s,2},\,n_{s,1})`$ at $`A(w)`$, where $`x`$ is the second component of $`P_c(w)+E(w)`$. Since $`H`$ is quadratic,

```math
H(\Psi_s(A(w),m))=P_c(w)+E(w)+\tfrac m{D_s}V-\tfrac{m^2}{D_s^2}(a\,n_{s,1}^2,0),\qquad w=t'+v .
```

Here $`F(v)=v\,D_c(t')+\ldots`$, and Rouché's theorem gives **exactly one** zero in $`|v|\lt\tau`$ if

```math
\delta\,\tau-\tfrac12C\tau^2\gt s,\qquad s=\varepsilon_t+qK+q^2aN_0^2N_1,\qquad \delta=\inf|D_c|-\varepsilon_t'-qK' .
```

The constants are suprema on the discs that occur: $`\varepsilon_t,\varepsilon_t'`$ of $`|\det(E,n_c)|`$, $`|\det(E',n_c)|`$; $`K`$ of $`|\det(V,n_c)|`$, including $`2a|E|N_0N_1`$; $`K'`$ of the derivative of $`V`$ against $`n_c`$; $`C`$ of $`|\det(P_c''(w),n_c(t'))|+|n_c'||E'|`$; $`N_0,N_1`$ of the first components of $`n_s,n_c`$.
The new coordinate is $`m'=\det(P_c'(t'),H(\Psi_s(t,m))-P_c(t'))`$. From $`DH\,P_s'A'=P_c'+E'`$ and $`\det DH=-b`$ we get

```math
\tfrac m{D_s}\det(P_c'(w),V)=-b\,m\,A'(w)-\tfrac m{D_s}\det(E'(w),V),
```

so that $`|m'|\le b|A'|\mu_s+\sup|\det(P_c',E)|+\ldots`$; the remaining terms are of second order and are estimated in `pairs` (variable `mn`), with $`|\det(u,v)|\,|n|\le|\det(u,n)||v|+|\det(v,n)||u|`$. The program checks for every pair (edge, cell):

* C1: $`D\ne0`$ on all discs, the inequality for $`\tau`$, and that all suprema were taken on large enough discs;
* C2: $`|m'|\lt\mu_c`$;
* C3: $`\sup|A'|(\Theta+\tau)`$, plus the distance of the image of the cell to $`[-1,1]`$, is smaller than $`\Theta_s`$ on all cells of $`s`$ which the image of the cell meets. So $`t\in\Omega_s`$;
* C4: at a common end of two cells (and sub-cells) the two functions $`A`$ differ by so little that for $`m=0`$ the zero belonging to one of them lies in the disc of the other one.

Two neighbouring cells thus define the same zero near the common end for $`m=0`$. Their domains are convex and symmetric with respect to the real axis, so the intersection is connected and the identity theorem gives equality on all of it.
(If the domains of two cells which are not neighbours meet, then they meet on the real axis inside the cells between them, and the same holds.) We get:

**Lemma 2.** For an ordinary edge there are holomorphic functions $`t=\varphi_e(t',m)`$, $`m'=\psi_e(t',m)`$ on a neighbourhood of $`\Omega_c\times\{|m|\le\mu_s\}`$, real for real arguments, with values in compact subsets of $`\Omega_s`$ and $`\{|m'|\lt\mu_c\}`$, such that
$`H(\Psi_s(\varphi_e,m))=\Psi_c(t',\psi_e)`$.

**Fold edges** $`s\to v`$. Let $`c`$ be the cut parameter (tangency with the stable direction). Expand $`H(P_s(c+w))=\sum h_kw^k`$ and put $`q_j=|\det(h_j,n_v(t'))|`$ for $`t'\in\Omega_v`$. If

```math
q_2r^2-q_1r-\sum_{k\ge3}|h_k||n_v|r^k\gt q_0+qK_0+q^2aN_0^2|n_v| ,
```

then $`F`$ has **exactly two** zeros (with multiplicity) in $`B(c,r)`$ for all $`t'\in\Omega_v,|m|\le\mu_s`$, and none on the circle. Checked too: $`B(c,r)\subset\Omega_s`$ and $`|m'|\lt\mu_v`$ for all $`|w|\le r`$.

**Immersion.** $`\det(\partial_t\Psi,\partial_m\Psi)=1+m\det(n',n)/D^2`$, and the program checks $`\mu|n'||n|/|D|^2\lt1`$.

## 5. End leaves and a forward invariant set

*Ends.* For an ordinary edge $`s\to c`$ an end of $`c`$ lies over an end of $`s`$, or it is the cut end of a leg. The program checks that each end $`\sigma=\pm1`$ of each state $`s`$ has exactly one child end over it, and that C3 holds there with the $`\Theta`$ of the end cells alone.
So every end has a unique infinite chain $`(s_0,\sigma_0),(s_1,\sigma_1),\ldots`$ For given $`m_0`$, $`|m_0|\le\mu_{s_0}`$, consider

```math
t_i=\varphi_{e_i}(t_{i+1},m_i),\qquad m_{i+1}=\psi_{e_i}(t_{i+1},m_i),\qquad i\ge0,
```

in the product of the discs $`B(\sigma_i,\Theta_{end})`$ and $`\{|m_i|\lt\mu_{s_i}\}`$ (with the supremum norm after scaling). The right side is holomorphic with values strictly inside, uniformly, since there are finitely many edges. By the theorem of Earle and Hamilton it has a unique fixed point.
This gives $`t_0=l_s^\sigma(m_0)`$, holomorphic in $`m_0`$, real for real $`m_0`$, with $`|l_s^\sigma-\sigma|\lt\Theta_{end}`$. The maps $`m_i\mapsto m_{i+1}`$ along a chain send discs into smaller discs, so two orbits on one end leaf approach each other. Let

```math
R_s=\{(t,m)\in ℝ^2:\ |m|\le\mu_s,\ l_s^-(m)\le t\le l_s^+(m)\},\qquad 𝒰=\bigcup_s\Psi_s(R_s).
```

**Lemma 3.** $`H(𝒰)\subset𝒰`$. More precisely, each $`(t,m)\in R_s`$ has an edge $`s\to c`$ and $`(t',m')\in R_c`$ with $`H(\Psi_s(t,m))=\Psi_c(t',m')`$. For an ordinary edge $`t=\varphi_e(t',m)`$; for a fold edge $`|t-c|\lt r`$.

*Proof.* Let $`e`$ be ordinary. For each end $`\sigma'`$ of $`c`$ the equation $`t'=l_c^{\sigma'}(\psi_e(t',m))`$ has exactly one solution $`t'_{\sigma'}`$ (the same theorem). If $`\sigma'`$ lies over $`\sigma`$ then $`\varphi_e(t'_{\sigma'},m)=l_s^\sigma(m)`$.
The function $`t'-l_c^{\sigma'}(\psi_e(t',m))`$ has no other zero and the sign of $`-\sigma'`$ at $`t'=0`$, so $`(t',\psi_e(t',m))\in R_c`$ for $`t'`$ between the two solutions. By the intermediate value theorem $`\varphi_e(\cdot,m)`$ takes there all values between its two end values. For an uncut state these are $`l_s^\pm(m)`$.
For a cut state the legs cover $`[l_s^-,q_1]`$ and $`[q_2,l_s^+]`$ with $`q_i=q_i(m)`$, $`|q_i-c|\lt r`$ (checked). If $`q_1\lt t\lt q_2`$, put $`f(u)=\pm\det(H(\Psi_s(t,m))-P_v(u),n_v(u))`$.
The program checks $`f\lt0`$ at $`u=1-\theta`$ and $`f\gt0`$ at $`u=-(1-\theta)`$ (up to the orientation of $`v`$) for all such $`t`$, where $`\theta`$ is at least the $`\Theta`$ of both end cells. So there is a zero $`u`$ with $`|u|\lt1-\theta`$; it gives a point of $`R_v`$.
For the first sign the maximum of a concave parabola is used. For the second one the quadratic part is concave in $`t`$, so its minimum is at $`q_1`$ or $`q_2`$, where the image lies on the cut end leaf of a leg. $`\square`$

**Lemma 4.** $`cl\,W^u(p_0)\subset𝒰`$.

*Proof.* The chain of a certain end of state 0 is a cycle of two ends (states 0 and 2). The program computes the coordinates $`(t_i,m_i)`$ of $`p_0`$ in both charts and checks that they satisfy the equations of the chain, so $`p_0`$ lies on this end leaf.
Points of the leaf have orbits that converge to the orbit of $`p_0`$, so the leaf is a part of $`W^s(p_0)`$, and $`W^u(p_0)`$ crosses it at $`p_0`$ transversally. Hence one of the two halves of $`W^u(p_0)`$ near $`p_0`$ lies in $`\Psi_0(R_0)`$.
As $`\lambda\lt0`$, its images under $`H^n`$ cover both halves of $`W^u(p_0)`$. Use Lemma 3; $`𝒰`$ is compact. $`\square`$

## 6. Upper bound

Let $`M_U`$ be the matrix of the graph in which an ordinary edge has weight 1 and a fold edge weight 2. The program finds $`v\gt0`$ with $`M_Uv\le\rho v`$. So the sum of $`2^{C(w)}`$ over all walks $`w`$ of length $`n`$ from a given state is at most $`const\,\rho^n`$, where $`C(w)`$ is the number of fold edges.

**Proposition 1.** $`h_{top}(H|_K)\le\log\rho`$.

*Proof.* Suppose $`h_{top}(H|_K)-\varepsilon\gt\log\rho\ge0`$. By the variational principle and Katok's theorem (1980; Katok and Hasselblatt, Supplement S.5) there is a horseshoe $`\Lambda\subset K`$ with entropy greater than $`h_{top}(H|_K)-\varepsilon`$.
($`H`$ can be changed outside a large disc to a diffeomorphism of the sphere; an ergodic measure of positive entropy has one positive and one negative exponent.) $`\Lambda`$ contains infinitely many periodic points. Only finitely many of them lie on end leaves, because each chain of ends is finally periodic and two
orbits on one leaf approach each other. By Lemmas 1 and 4 there is a periodic $`z\in\Lambda`$ with $`z=\Psi_{s_0}(t_0,m_0)`$, $`(t_0,m_0)\in R_{s_0}`$, not on an end leaf. Since $`z`$ is also the image of a point of $`𝒰`$, the state can be chosen with $`|m_0|\lt\mu_{s_0}`$.

Let $`\ell`$ be the segment $`m=\alpha+\kappa t`$ through $`(t_0,m_0)`$ in the chart $`s_0`$, so short that it lies in $`R_{s_0}`$; $`\kappa`$ is so small that $`|\alpha|+|\kappa t|`$ stays below $`\mu_{s_0}`$ on $`\Omega_{s_0}`$, and the segment is not tangent to the stable manifold of $`z`$. By the inclination lemma, for some $`n\to\infty`$ there are at least $`c_1e^{n(h_{top}(H|_K)-\varepsilon)}`$ disjoint subarcs of $`\ell`$ whose images under $`H^n`$
are arcs of length at least $`\eta`$ near $`z`$, $`C^1`$-close to the local unstable manifold of $`z`$. By Lemma 3 each point of $`\ell`$ has a walk $`w`$ with coordinates $`(t_i,m_i)`$, $`0\le i\le n`$.
For the last state $`s_n`$ let $`g=t_n-\kappa'm_n`$. Only finitely many points of the charts lie over $`z`$ (immersions of compact sets). So for generic $`\kappa'`$, small enough that $`\beta+\kappa'm_n`$ stays in $`\Omega_{s_n}`$, the function $`g`$ has derivative at least $`c_2\gt0`$ along the arcs in every chart near these points, and each arc has a part of length at least $`c_3`$ with the same last state and the same branch of the chart.
Integration over $`\beta`$ shows: there are $`\beta`$ and a last state $`s`$ such that at least $`c_4e^{n(h_{top}(H|_K)-\varepsilon)}`$ points of $`\ell`$ have a walk that ends in $`s`$ with $`g=\beta`$.

For a fixed walk with $`C`$ fold edges the number of these points is at most $`2^C`$. They are solutions of the system

```math
m_0=\alpha+\kappa t_0,\quad t_n=\beta+\kappa'm_n,\quad t_i=\varphi_{e_i}(t_{i+1},m_i),\ m_{i+1}=\psi_{e_i}(t_{i+1},m_i)
```

in the product of the domains $`\Omega_{s_i}`$ and $`\{|m_i|\lt\mu_{s_i}\}`$. For a fold edge the two equations are replaced by $`F=0`$, $`m_{i+1}=\det(P_v'(t_{i+1}),H(\Psi_{s_i}(t_i,m_i))-P_v(t_{i+1}))`$ with $`t_i\in B(c,r)`$.
Multiply all arguments $`m_i`$ and $`\kappa t_0`$ on the right sides by $`\theta\in[0,1]`$ and replace the arguments $`t_{i+1}`$ by $`k_\theta(t_{i+1})`$, where $`k_\theta`$ contracts $`\Omega`$ inside itself to the point 0 (first the imaginary parts, then the interval). By section 4 no solution reaches the boundary for any $`\theta`$, so the Brouwer degree is constant.
For $`\theta=0`$ the system is triangular, and the degree is the product of the numbers of zeros: 1 for each ordinary edge and 2 for each fold edge. For $`\theta=1`$ the system is holomorphic, so its solutions are isolated and each one counts at least 1.

The sum over all walks gives $`c_4e^{n(h_{top}(H|_K)-\varepsilon)}\le const\,\rho^n`$ for some $`n\to\infty`$, a contradiction. $`\square`$

## 7. Lower bound

Let $`M_L`$ be the matrix of the ordinary edges. The program finds $`v\gt0`$ with $`M_Lv\ge\rho_Lv`$, so the spectral radius is at least $`\rho_L`$.

**Proposition 2.** $`h_{top}(H|_K)\ge\log\rho_L`$.

*Proof.* Let $`\Sigma`$ be the subshift of the two-sided walks along ordinary edges. Its entropy is the logarithm of the spectral radius. For a walk in $`\Sigma`$ the system $`t_i=\varphi_{e_i}(t_{i+1},m_i)`$, $`m_{i+1}=\psi_{e_i}(t_{i+1},m_i)`$, $`i\in ℤ`$, has exactly one solution (Earle and Hamilton).
The solution is real and depends continuously on the walk. So $`\pi(w)=\Psi_{s_0}(t_0,m_0)`$ is a continuous map $`\Sigma\to K`$ with $`H\circ\pi=\pi\circ shift`$.
Its fibres are finite. The charts are immersions, so a point of $`K`$ has at most $`N`$ triples (state, $`t`$, $`m`$) in total. The triple at time $`i`$ determines the edge and the triple at time $`i+1`$: for a cut state the left leg has $`\varphi_e\lt c`$ and the right leg $`\varphi_e\gt c`$ (checked),
and $`\varphi_e(\cdot,m)`$ is strictly monotone on the real axis, because $`\partial\varphi_e/\partial t'=0`$ would give $`\partial_{t'}\Psi_c(t',\psi_e)=0`$. So two walks in one fibre with the same triple at time $`-k`$ agree from there on, and a fibre has at most $`N`$ elements.
Bowen's inequality $`h(\Sigma)\le h(\pi(\Sigma))+\sup h(fibres)`$ gives the claim. $`\square`$

## 8. The program

| Part | Content | Role |
|---|---|---|
| 1 | tower from the block `CFG` | data |
| 2 | directions $`n_s`$; cells, graded towards both ends; `cells_`: bounds of $`D_s`$ and of all derivatives on a disc, by Taylor expansion at the centre | bounds |
| 3 | $`E`$ on the edges: affine $`A`$: 2N Chebyshev nodes and the Bernstein inequality; other edges: `ev_merge`, Taylor polynomials of $`\det(E,n_c)`$, $`\det(P_c',E)`$, $`E`$ and a Cauchy estimate of the tail | bounds |
| 4 | `pairs`, `fold`: the inequalities of section 4 | bounds |
| 5 | search for $`\Theta,\mu,r`$ | data |
| 6 | (A) lists of edges, (B) charts, (C) C1 to C4 and the ends, (D) folds and legs, (E) $`p_0`$, (F) Lemma 1 | **the check** |
| 7 | Collatz and Wielandt bounds for both matrices, logarithms with `mpmath.iv` | result |

The interval is printed only if every line `CHECK` says `ok`. Sizes: 97,811 states, 121,300 ordinary edges (24,048 with a non-affine $`A`$), 23,489 fold edges, 8,978,407 cells, 12,313,874 pairs (edge, cell).
Smallest margins: $`\tau`$ is at most 0.20 and $`\Theta`$ at most 0.15 of the distance to the zero of $`D`$ behind the end. The sign conditions of Lemma 3 hold with 0.16E-10 and 0.03E-10.

**Rounding.** The coefficients of $`P_s`$ and $`n_s`$ and the numbers $`A,\Theta,\mu,r`$ are doubles and count as exact. All bounds are computed in double precision with explicit error terms. Sums of non-negative terms have a relative error below 1E-12, and the final comparisons have the factor 1+1E-9.
Wherever terms can cancel, an absolute bound of the rounding error is added:

* values and derivatives of $`P_s`$ at the cell centres: the error of the three-term recurrence is propagated (`eV`; `PE0`, `PE1`, `PE2`), $`n_s`$: `PN`;
* $`E`$ at the nodes: a running error bound of Clenshaw's algorithm (`evr`), and the error of the argument times $`\sup|P_s'|`$; the constant term of $`E`$ is computed separately, since it does not grow outside $`[-1,1]`$;
* Taylor coefficients in `ev_merge`: `rser`, by the bound of the series on a Bernstein ellipse; the coefficients of order at least 1 are scaled with the radius;
* records stored in single precision are enlarged by a factor 1+2E-7 or more.

The bounds on ellipses use that a disc $`B(c,r)`$ with real $`c`$ lies in an ellipse whose parameter is computed in `rhoE`.

**Run.** On an Apple M4 Pro the program needs 136 s and 1.32 GB; under x86-64 emulation (Rosetta 2) 248 s and 1.57 GB, with the same digits in the result. It uses one thread, NumPy and mpmath, and no files. Another parameter set ($`W0`$ = 1E-8, 22,222 states) passes all checks as well and gives the wider interval [0.46493607277, 0.46493609098], which contains the present one.

**Negative controls.** With the second parameter set I ran the check (PART 6, 7) on damaged data. It refused every time:

| Change | Failing checks |
|---|---|
| all $`\mu`$ times 0.97 | C2, $`\vert m'\vert\lt\mu_v`$ at the folds |
| one $`\mu_s`$ times 0.9 | C2 |
| all $`\Theta`$ times 0.97 | C3, ends over ends, $`B(c,r)\subset\Omega_s`$ |
| all $`r`$ times 0.9 | two zeros at a fold |
| one coefficient of one arc changed by 3E-8 | C1, C2, C3 |
| one affine $`A`$ shifted by 3E-7 | C3, ends over ends |
| one fold edge with the wrong target | $`\vert m'\vert\lt\mu_v`$ |
| one leg declared as an uncut edge | the lists, C3, ends, folds |

**Independent test of the bounds.** For 3600 random pairs (edge, cell) of the final tower, 2150 of them with a non-affine $`A`$, with random complex $`t'`$ on the circle of radius $`\Theta`$ around a point of the cell and $`|m|=\mu_s`$, I solved $`F=0`$ with 40 digits (`mpmath`, separate code) and compared $`m'`$ and the distance of $`t`$ to the image of the cell with the bounds.
The largest ratio to the bound was 0.99999993 and 0.99998. For 240 random folds both zeros were found in $`B(c,r)`$ (at most $`0.94r`$ from the centre).

## 9. Sources

* A. Katok, *Lyapunov exponents, entropy and periodic orbits for diffeomorphisms*, Publ. IHES 51 (1980); A. Katok, B. Hasselblatt, *Introduction to the Modern Theory of Dynamical Systems*, Supplement.
* C. Earle, R. Hamilton, *A fixed point theorem for holomorphic mappings* (1970). R. Bowen, *Entropy for group endomorphisms and homogeneous spaces*, Trans. AMS 153 (1971).
* The use of Katok's theorem for an upper bound of this entropy and the weight 2 at a critical passage appear in the proposal of 0thomas, [#351495](https://github.com/lefttosolve2/open-math-agents/pull/351495), and its successors [#401707](https://github.com/lefttosolve2/open-math-agents/pull/401707),
  [#418514](https://github.com/lefttosolve2/open-math-agents/pull/418514) and [#421836](https://github.com/lefttosolve2/open-math-agents/pull/421836). No code or data of these proposals is used here. Their numbers agree with the interval above.
* This replaces my earlier result in the same folder, which used another method. Program and text were written with Claude Code (claude-opus-5-6).
