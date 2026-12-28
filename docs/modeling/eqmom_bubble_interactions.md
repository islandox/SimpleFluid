# Physical EQMOM bubble interactions

The [public header](../../src/equations/EqmomBubbleInteractions.hh) provides
value-semantic strategies in `SimpleFluid::Reacting`. The host freezes
properties at the cell's rate state. SimpleFluid owns the collision and
breakup models. A host that supplies no event law continues to get no
events. Calling the coalescence factory selects `MultiMechanismRigidDrainage`
by default. The breakup factory defaults to `None`.

```cpp
// Inside the source provider, with one count per schema segment.
EqmomBubbleProperties local{
    .rho_l = density,
    .mu_l = dynamic_viscosity,
    .sigma = surface_tension,
    .gravity_m_per_s2 = gravity,
    .shear_per_s = strain_rate,
    .dissipation_m2_per_s3 = epsilon,
    .diameter_m = diameter_at_mass,
    .rise_speed_m_per_s = slip_at_diameter,
    .maximum_rise_speed_m_per_s = certified_speed};
batch.coalescence = make_eqmom_coalescence_law(schema, counts, local);
batch.breakup = make_eqmom_breakup_law(schema, local,
    {.model = EqmomBreakupModel::CapillaryWeber});
```

Use the actual mixture density $\rho_l$ in kg/m³, dynamic viscosity $\mu_l$
in Pa s and positive interfacial tension $\sigma$ in N/m. The kinematic
viscosity is $\nu_l=\mu_l/\rho_l$. Gravity magnitude in m/s², shear
$G=\sqrt{2\mathbf S:\mathbf S}$ in s⁻¹ and dissipation $\varepsilon$
in m²/s³ must be nonnegative. All inputs must be finite. Zero dissipation
disables turbulent collisions exactly.

The host supplies the nondecreasing function $d(m)$ from positive kg to
positive m and nonnegative $u_r(d)$ in m/s. For an ideal gas with molar mass
$M_g$, solve $\pi d^2(p_c d+4\sigma)M_g/(6RT)=m$ for the positive diameter.
For a general EOS use its capillary radius calculation. A rise callback can
return a constant or call [evaluate_celata2007_slip](../../src/equations/Celata2007Slip.hh)
with radius $d/2$, the physical gas density and the frozen properties and
gravity. Gravity enters through this supplied speed. The factory applies no
additional gravitational acceleration. Preserve the selected slip law's
applicability gates.

Callbacks are copied into the laws. Capture immutable values, including
the pressure and temperature needed for **new** masses. Do not retain
references to the source context or solver fields. Callbacks must be
deterministic, reentrant and MPI-free for detached execution. Rebuild the
laws when the rate state changes. The physical provider owns its revision
and restart identity. The laws and their certificates are transient and
do not change v14. Rebuild C++ consumers of the extended event aggregates.

## MultiMechanismRigidDrainage

The formulation combines collision mechanisms in the spirit of
[Prince and Blanch (1990)](https://doi.org/10.1002/aic.690361004),
immobile-interface drainage as reviewed by
[Chesters (1991)](https://research.tue.nl/en/publications/the-modelling-of-coalescence-processes-in-fluid-liquid-dispersion/)
and the mechanism classification of
[Liao and Lucas (2010)](https://www.sciencedirect.com/science/article/pii/S000925091000093X).
The equations below define the particular engineering choices in SimpleFluid.
Their implementation tests do not constitute calibration for a salt solution.

Sort masses before evaluating either callback. Write $a=d_i$, $b=d_j$,
$s=a+b$, $r=ab/s$, $v_B=|u_r(a)-u_r(b)|$, $G_T=\sqrt{\varepsilon/\nu_l}$
and $v_T=\sqrt{2}(2\varepsilon r)^{1/3}$.
The encounter rates have units m³/s, forces N and durations s.

| Mechanism | $h$ | $F$ | $\tau$ |
| --- | --- | --- | --- |
| Differential rise | $\pi s^2 v_B/4$ | $6\pi\mu_l r v_B+\rho_l\pi r^2 v_B^2/2$ | $r/v_B$ |
| Laminar shear | $s^3 G/6$ | $6\pi\mu_l r^2 G$ | $1/G$ |
| Viscous turbulence | $0.162 s^3 G_T$ | $6\pi\mu_l r^2 G_T$ | $1/G_T$ |
| Inertial turbulence | $0.089\pi s^2\varepsilon^{1/3}\sqrt{a^{2/3}+b^{2/3}}$ | $\rho_l\pi r^2 v_T^2/2$ | $r/v_T$ |

Use the smaller turbulent rate and its corresponding force and duration.
The viscous branch wins ties. The two encounter rates match at the switch.
Their drainage efficiencies can differ. No smoothing of the minimum is applied.

For compressed electric double layers, assume van der Waals rupture with
$A_H=4.0\times10^{-20}$ J by default. With
$h_f=(A_H r/(8\pi\sigma))^{1/3}$ and $h_0=\min(10^{-4}\ \mathrm m,0.1r)$,
each active mechanism uses

$$
t_{\rm imm} = \frac{3\pi\mu_l r^2}{2F}\log\frac{h_0}{h_f}
 + \frac{3\mu_l F r^2}{16\pi\sigma^2}
   \left(\frac{1}{h_f^2}-\frac{1}{h_0^2}\right).
$$

An inactive encounter contributes zero. Active encounters require
representable positive force and duration. When $h_0\le h_f$ set
$t_{\rm imm}=0$ and $\lambda=1$. Otherwise use $\lambda=\exp(-t_{\rm imm}/\tau)$
through ratio 50 inclusive, and zero above 50.
The kernel is $K=\sum_{B,LS,T}h\lambda$.
`evaluate_eqmom_coalescence` exposes each term for inspection.

### Support proof and donor accounting

The caller certifies $0\le u_r\le U$ on the domain and monotonicity of
$d(m)$. For finite segment $i$, use $D_i=d(m_{i,\rm upper})$. On the pair
of supports $i,j$, the diameter sum is at most $D_i+D_j$ and the relative
rise speed is at most $U$, including for nonmonotone rise laws. Both turbulent
encounter rates are nondecreasing in each diameter, as is their minimum.
Since $0\le\lambda\le1$, a symmetric bound $\widehat K_{ij}$ is the sum
$h_B(D_i+D_j,U)+h_{LS}(D_i+D_j)+h_T(D_i,D_j)$. The implementation rounds
this sum outward to cover binary64 rate evaluation. Zero stays zero.

The optional `rise_speed_ceiling_m_per_s(D)` certifies an upper speed
for **every** positive diameter up to $D$. Intersect that ceiling at
$\max(D_i,D_j)$ with $U$. This is the sharp relative-speed bound given
only nonnegativity and these two upper bounds. The point evaluator
checks the ceiling at the sampled diameter too. No monotonicity of
slip is inferred from endpoint samples. For example, if a Celata
force-balance provider certifies $u(d)\le A d^2$ including its solver
error, it can supply $A D^2$ rounded outward. A global speed bound alone
can be much looser.

`segment_pair_bound` certifies all occupied pairs before donor reservation,
including both SSPRK evaluations and every retry. Continuous coalescence
requires a global `maximum_diameter_m` certificate for an occupied unbounded
segment. This value bounds the diameter map and never clips a bubble.

For uncapped secondary collisions, set both `EqmomCoalescenceOptions::measure`
and `batch.collision_measure` to `EqmomCollisionMeasure::Secondary`. If a
pair lacks a support certificate, `mass_pair_bound` uses the largest
physical node mass in **each** segment of the current frozen rule. Applying
the nondecreasing diameter map to these maxima gives the two diameter
bounds in the same encounter-rate proof. This certificate covers the
discrete donors only. Every sampled rate must satisfy its pair bound.

A finite segment-pair certificate always takes precedence. Intersect the
pair bound with the prefix through $\max(i,j)$ when available. For an
uncapped tail, `support_bound` covers only the occupied bounded segments
and is zero if there are none. Without the pair callback the original
scalar or occupied-prefix path is unchanged.

With a secondary rule, the factory's frozen kernel can reuse a checked
rate for the same pair of quadrature indices within one Euler evaluation.
The first use checks both mass orders and the bound for that segment
pair. Reuse requires an unchanged, known rounding mode. The predictor,
the next stage and every retry start with fresh rates. The marginal and
event sums keep their original order and diagonal weights. Wrapped and
custom kernels still undergo independent checks at every use.

For continuous cubature with incoming segment counts $N_j$, the upper bound on the fraction
withdrawn by coalescence from segment $i$ is

$$
q_i=\frac{\Delta t}{V}\sum_j \widehat K_{ij} N_j.
$$

The sum is compensated. The joint bound including breakup, disappearance
and any prescribed growth reservation must be strictly below one for every
occupied segment. Continuous pair cubature books the actual kernel $K$ and
returns $\widehat K_{ij}-K$ to the original labels as stationary stock. The
usual half weight applies to same-segment pairs. The reserved marginals must
match both contributions together. Refinement still checks the actual
collision marginals and routed products. With prescribed characteristic
growth, use the actual per-donor rate reservation so that growth can act
on the unconsumed population.

For secondary collisions the same certificates constrain kernel values.
Each node reserves its actual partner sum plus its breakup fraction.
Every joint fraction must be strictly below one before any allocation.
A rare donor still checks every populated partner. A loose support
maximum alone cannot force subdivision of the discrete measure.

## CapillaryWeber

The lightweight breakup option uses $Ca=\mu_l Gd/(2\sigma)$ and
$We=\rho_l u_r^2d/\sigma$. The defaults $Ca_c=0.5$ and $We_c=12$ are
configurable onset parameters. Define $R(z,c)=0$ for $z\le c$ and
$R(z,c)=(1-c/z)^2$ above onset. Then

$$
g(d)=G R(Ca,Ca_c)+\frac{u_r}{d}R(We,We_c).
$$

The frequency and first derivative vanish at each onset for that mechanism.
Subcritical microbubbles have exactly zero breakup. Reynolds number alone
cannot guarantee subcritical shear or Weber number. Leave breakup disabled
for a low-speed model that excludes it.

On finite support use the maximum diameter to bound the shear ramp and
exclude slip when $\rho_l U^2D/\sigma\le We_c$. Otherwise for
$z=We_c/We\in(0,1)$ the slip rate is
$\rho_l u_r^3 z(1-z)^2/(\sigma We_c)$. Its upper bound is
$4\rho_l U^3/(27\sigma We_c)$ since the maximum occurs at $z=1/3$.
Thus $G$ plus this bound certifies even an infinite Gamma tail without
a finite diameter certificate. The calculation retains the binary exponent
across the speed cube and division.

`Symmetric` returns one outcome at $\eta=1/2$. `SmoothBeta` supplies
$[\eta(1-\eta)]^{p-1}/B(p,p)$ with $p\ge2$ and default $p=2$.
The parent produces $\eta m$ and $m-\eta m$. Daughter integration splits
at destination cuts. A cubic endpoint map makes the fourth moment of
Beta(2,2) a degree-20 polynomial. If the eight-point Gauss–Legendre
whole and split estimates disagree at such an endpoint, repeat both
with 20 points before further bisection. The same fraction, destination,
support and normalization checks apply. Unresolved densities reject.
Future Lehr models can add enum values and separate
factory dispatch with their own rates, certificates and daughter law.
No Lehr correlation is currently selected or implemented.
