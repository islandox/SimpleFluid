# QBMM and EQMOM Kernel Contract

This contract defines the pure quadrature-moment arithmetic, local constructive population event algebra, implicit film transfer, adaptive source step doubling, `BulkGas` pool adapters, and piecewise EQMOM representation under `SimpleFluid::MoM`.

## Source Alignment and Module Boundaries

Moment representations, inversion, quadrature, restricted source measures, and Beta reduction live in `src/MoM/quadratures`. Population schemas, events, characteristics, join transfers, and thermal and constitutive adapters live in `src/MoM`. The numerical kernels consume species, caloric, partial enthalpy, and surface-tension contracts from `src/materials`. The private node dispatcher uses MPI/Teuchos. The Boussinesq options, geometry, reduction, and prepared-event bridge belong to their model-facing preview task in `src/equations`. See [the preview boundary](qbmm_transport_and_coupling.md#shared-node-eqmom-source-previews).

`SIMPLEFLUID_MOM_SOURCES` compiles into the `SimpleFluidSolvers` DSO. MoM retains the `SimpleFluid::Reacting` namespace and `SIMPLEFLUID_EQUATIONS_EXPORT` visibility. Consumers can link through `SimpleFluid::MoM` or the existing `SimpleFluid::Equations` target.

| Source Contract | QBMM / EQMOM Binding |
| --- | --- |
| [`SpeciesState.hh`](../../src/materials/SpeciesState.hh) | `SpeciesId` (32-bit unsigned) indexed via `SpeciesCatalog::index(id)` in catalog order. The 64-bit fingerprint binds revision, ordered IDs, names, molar masses, elements, and allowed phases. |
| `CellSpeciesState` / `SpeciesPopulationState` | Phase-major `amounts`; bind the named `dispersedPopulations[i].amounts` row by string `id` (`phase_amount()` aggregates multiple stocks and is unsuitable). |
| [`PhaseThermodynamics.hh`](../../src/materials/PhaseThermodynamics.hh), [`MixtureThermodynamics.hh`](../../src/materials/MixtureThermodynamics.hh) | `PhaseThermalState::moles` is the native phase stock. `MixtureThermodynamics::evaluate(T, p, mole_fractions)` supplies gas specific volume while the host owns occupancy, energy, and work. |
| [`BubblePopulationKinetics.hh`](../../src/equations/BubblePopulationKinetics.hh) | `SimpleFluid::BubbleGasPhysics` count/material packets have no higher moments; legacy `MolarPivotGrid` converts explicitly via fixed-composition molar mass. |
| [`LowMachMixtureSolver.hh`](../../src/solvers/LowMachMixtureSolver.hh) | `Options::phase_roles` is EOS-indexed (`PhaseRole::DispersedGas`, unique nonempty identity matching population name); only dispersed roles engage `CellState::phase_numbers[p]`. |
| [`ReactingMixtureCoupler.hh`](../../src/solvers/ReactingMixtureCoupler.hh) | `MixturePhaseBinding` maps each bound family uniquely to one dispersed EOS phase (including on empty owners); liquid binds both `Liquid` and `Dissolved`. |

## Two-Node QMOM Arithmetic and Inversion

- **Immutable Family Schema:** `QbmmPopulationSchema` binds catalog fingerprint, family name, coordinate, reference mass `mass_scale_kg`, ordered `(SpeciesId, mass_fraction)` pairs, and closure versions. Fixed-composition normalization and species mass checks use a $64\epsilon$ relative bound; excluded species require exact zero moles (including signed transfers).
- **Vacuum, Migration, and Rescaling:** Exact all-zero `(species, H0, H2, H3)` is the only vacuum (no minimum bubble mass or weight floor). `MolarPivotGrid` and `BubbleGasPhysics::UpperBubblePopulation` conversions require declared fixed composition ($W_{\mathrm{mix}} = 1 / \sum_s Y_s/W_s$); monodisperse initialization derives $H_2, H_3$; reference-mass rescaling multiplies order $k$ by $(\xi_{\mathrm{old}}/\xi_{\mathrm{new}})^k$.
- **Scale-Aware Hankel & Jacobi Inversion:** Rescales count and mass by binary exponents and uses compensated products before checking Hankel determinants:
  - Near-singular $H_0$ must match monodisperse $(H_2, H_3)$ within $32\epsilon$ per moment (rank 1).
  - Exact shifted determinant zero with positive count determinant indicates massless support and rejects (unless it is a rounded positive singleton reproducing all four binary64 inputs exactly); positive-definite inputs falling inside the rank-1 uncertainty band reject as unresolved.
  - Full rank-2 solves symmetric Jacobi eigenvalues (hypotenuse for larger, determinant ratio for smaller) and normalized eigenvector weights; all four reconstructed binary64 moments must lie within $128\epsilon$ of their inputs without any absolute SI floor.
- **On-Demand Geometry View:** Evaluates diameter moments, number density, mass, spherical-equivalent sizes, interfacial area density, and $d_{32} = 6 M v / A$ from the EOS specific volume at current $(T, p, Y)$ (disengaged on absence).

## Local Population Events, Film Transfer, Step Doubling, and Pool Adapters

- **Constructive Atomic Substep (`advance_qbmm_populations` / `MixtureQbmmProvider`):**
  - Reconstructs pre-material atoms from the transported snapshot, reserves all outgoing species donors and original atom counts simultaneously with compensated binary64 sums (retaining `long double` public receipts), and rejects any batch with negative compensated remainder or unpaired selective material.
  - Growth/resize supplies final positive scaled mass and paired species packet; disappearance uses an explicit disappearance request with exact zero energy/volume; coalescence with identical donor indices reserves parent count twice; breakup specifies daughter multiplicities per parent.
  - Coupled stages use `MixtureQbmmProvider::evaluate` or `evaluate_joint` (stable family-ID order, simultaneous donor reservation, paired partial-molar enthalpy slots). The corrector requires $\ge 2$ evaluations and tracks 18 nonnegative gross channels per bound family (plus bidirectional `BulkGas` pool channels when enabled).
- **Implicit Film Transfer (`qbmm_implicit_film_transfer`):** Reads frozen `QbmmLawInputs::carrier_liquid_volume_m3` and `carrier_liquid_dissolved_moles` directly, forms per-node film weights $\alpha_i = \Delta t\,k_{L,i}\pi d_i^2 N_i / V_l$ and equilibrium amounts $n_{\mathrm{eq},i} = V_l C_{\mathrm{eq},i}$, and solves a compensated backward-Euler system recentered at the largest-weight node (using extended inventory range and wide FMA). Produces count-preserving resizes paired with `Dissolved`; unrepresentable destinations or complete depletion reject.
- **Local Source Step Doubling:** Positive `ReactingMixtureOptions::qbmm_source_substep_relative_tolerance` (capped by `qbmm_source_maximum_substeps`, default 64) refines per-cell source substeps by comparing one full step against two half steps across participating species (relative stock test) and $(H_0, H_2, H_3)$ (relative stock and substep-fraction increment tests, resolving births from zero stock). Passing grids are retained per cell across correctors of the same preview; chronological thermal replay preserves material donor order.
- **`BulkGas` Pool Adapters & Dry-Liquid Gating:** `QbmmBulkGasPoolBinding` designates one unbound `BulkGas` phase as `Resolved`. Pure builders `qbmm_pool_drain_from_fraction`, `qbmm_pool_drain_from_frequency` (`-expm1(-lambda * dt)`), `qbmm_pool_birth_from_spectrum`, and `qbmm_pool_birth_from_rate` reserve pool species and family counts jointly (same-stage deposits cannot fund simultaneous births). `ReactionRateProvider::requiresLiquid` skips liquid-dependent rate callbacks at exact zero liquid volume.

## Piecewise EQMOM

`EqmomPopulationSchema` binds one fixed-composition dispersed family to ordered supports in physical kg using finite Beta segments and an optional unbounded ShiftedGamma tail. On the standard contiguous layout each internal cut belongs to its right segment. A positive lower minimum may own an atom, an open zero endpoint excludes massless bubbles, and a finite upper cap requires an outlet.

The schema copies segment specifications into its own storage before deriving the layout and canonical bytes. Gaussian quadrature checks the segment order against its fixed scratch capacity before forming a continuous rule.

An ordered chain can mix hard cuts and smooth overlaps. A smooth join requires cubic coordinates on both adjacent segments. Lower and upper kg endpoints increase strictly, joins cover the family support, and a segment's upper cut can reach the lower cut two segments ahead. These conditions admit touching bands and exclude three-way interior overlap. Supply kg endpoints directly or call `make_eqmom_overlapping_segments(segments, fractions)` with one lower-root fraction per join. Each fraction scales the preceding Beta's upper root. A fraction of one copies its exact upper kg cut. The two-segment overload defaults to `0.75`. Use `segment_supports_mass` for labeled samples. `owning_segment` assigns unlabeled initialization and legacy pivots by the original upper cuts, with the cut itself assigned to the segment on its right.

### Coordinates and Native Stock

Each `EqmomSegmentSpec` selects its `EqmomCoordinateKind`:
- **`PhysicalMass`:** Uses 1 or 2 primary nodes with $m = m_l + ax$ ($a = m_u - m_l$ for Beta, $a = \texttt{mass\_scale\_kg}$ for tail).
- **`CubeRootPhysicalMass`:** Supports one or two primary nodes for Beta and two for ShiftedGamma with $s = m^{1/3} = b + ax$ ($b = m_l^{1/3}$, $a = m_u^{1/3} - b$ or $\texttt{mass\_scale\_kg}^{1/3}$). Secondary order satisfies $N < q \le 64$ ($q \ge 3$ for cubic segments). Local support is $[0, 1)$ for Beta and $[0, \infty)$ for the tail.

Cubic coordinate mapping brackets the cube root via a binary-scaled cube residual and evaluates $s - b = (m - m_l)/(s^2 + sb + b^2)$, preserving exact finite endpoints while rejecting interior coordinates that round onto cuts, unresolved widths, or collapsed physical nodes. For segment $r$ with $M_{r,k} = \int_r x^k \, dN$ denoting the raw integration moments, the kg functional $B_r$ is:

$$
B_r =
\begin{cases}
m_l M_{r,0} + a M_{r,1}, & \text{physical mass}, \\
m_l M_{r,0} + 3b^2 a M_{r,1} + 3b a^2 M_{r,2} + a^3 M_{r,3}, & \text{cube-root mass}.
\end{cases}
$$

Native count $N = \sum_r M_{r,0}$ and species mass $G = \sum_j n_j \mathcal{W}_j = \sum_r B_r$ remain authoritative via binary-scaled products and compensated sums.

### Native cubic Beta1

A cubic Beta with one primary stores $(N,M_1,Z)$, where $N=M_0$, $c_1=3b^2a$, $c_2=3ba^2$, $c_3=a^3$ and $S=c_2+c_3$. Project raw integrals and accumulate positive packets directly using

$$
Z=\frac{c_2 M_2+c_3 M_3}{S},\qquad
\phi(x)=x^2\frac{c_2+c_3 x}{S},\qquad
\Delta U=w(1,x,\phi(x)),\qquad B=m_lN+c_1M_1+SZ.
$$

This basis preserves physical kg under positive mixing. At zero origin $Z=M_3$. Raw integration still needs degree three. An occupied interior block requires $0<Z<M_1<N$. An owned lower atom has $M_1=Z=0$. Each cubic Beta1 segment can receive only one distinct atomic pivot during exact migration.

The stateless inverter uses $p=M_1/N$, $V=p(1-p)$, $J=SZ/N-c_2p^2-c_3p^3$, $D=S(M_1-Z)/N$, $A=c_2+3pc_3$ and $B'=c_2+(2-p)c_3$. The gap increases strictly with $t=\sigma/(1+\sigma)$ for interior means. Solve the positive root in binary-scaled units, switching to $v=1/\sigma$ near the upper chord.

$$
VB't^2+(VA-J)t-J=0,\qquad Jv^2+(3J-VA)v-2D=0.
$$

The rank decision uses propagated input and coefficient uncertainty. A zero-width candidate must reproduce the rounded packet at the mean or an adjacent representable mean. An unresolved gap alone cannot certify an atom. Negative gaps outside uncertainty, the upper chord, unresolved widths and unsupported endpoints reject. Forward evaluation uses the Beta recurrence through degree three to check all three invariants and kg at $512\epsilon$. One Jacobi rule checks the same quantities at $4096\epsilon$ using $\phi$ at each node. Order four covers the degree-six polynomial $m^2$. Multi-component extensions and five-moment reduction are ineligible.

Source integration, transport, thermal replay and restart use the same native basis. Incomplete Beta and Gamma restrictions always return five raw orders. Affine maps and analytic births retain at least degree three for cubic Beta1 and project once into the receiving basis. Sampled events and kinetic transport evaluate $w(1,x,\phi(x))$ in the labeled segment. Thermal replay reconstructs debits and credits in their respective bases and checks the signed change against the physical successor before any eligible five-order reduction. A cubic Beta1 newborn uses canonical inversion of its compact state, including on a second half-step.

### Compact Shape and Closure Certificates

Each segment stores $W_r=2n_r+1$ entries for $n_r$ primary nodes. The native mass slot $p_r$ is 1 for physical mass, 2 for cubic Beta1 and 3 for other cubic blocks. Compact storage holds $\sum_r W_r-2$ doubles in segment order within each group. Store the invariants other than count and $p_r$, the counts except `omitted_count_segment`, then the mass slots except `omitted_mass_moment_segment`.

Recover count from the native total and mass from a compensated kg residual about the omitted count segment's lower boundary. For a cubic Beta1 mass pivot $j$, recover $Z_j=(G-\sum_{r\ne j} B_r-m_{l,j}N_j-c_{1,j}M_{1,j})/S_j$. Prefer the largest count and largest physical mass-slot contribution. Alternative pivots must pass propagated resolution, a componentwise $256\epsilon$ round-trip, cubic Beta1 rank preservation and any requested stationary block identities. Unresolved encodings reject.

### Raw-moment inversion

Occupied raw-moment segments scale normalized moments $h_k = M_k / M_0$, check bounded-support Beta localizers or shifted-Gamma range conditions, bracket width roots within variance limits (`OneKernel` and zero-width states require full forward certificates), and certify primary orders and kg at $512\epsilon$ plus positive-weight secondary Jacobi/Laguerre quadrature rules at $4096\epsilon$.

EQMOM kernel arithmetic uses IEEE binary64, with compensated sums and fused multiply-add residuals. Set `EqmomClosureVersions::inversion` to `EqmomInversionVersion::StrictCentered` to opt into strict centered primary inversion. After the raw binary exponent prepass, the inverter centers at the quotient $p=M_1/M_0$, retaining its division residual in the binomial transform. It scales the centered block by a power of two from the resolved fourth central moment, or from variance for a three-order block. When spread is unresolved it can use an informative cubic mass-equivalent coordinate from the segment's own kg contraction, or retain the raw binary scale. Input rounding cells and arithmetic error bound the shifted Hankel and support tests independently of the forward tolerance.

If the centered variance is unresolved and a higher centered order resolves nonzero, the inverter can admit the interior atom at $M_1/M_0$ when each raw order agrees within $128\epsilon$ and the native mass and support certificates pass. A resolved negative variance still rejects.

With resolved positive variance, `invert_positive` runs first. Only `IllConditioned` and `InconsistentRank` can trigger the same interior-atom certificate. The variance interval must contain zero after doubling its propagated input-rounding radius, with the arithmetic allowance retained. This covers transport and compact-recovery perturbations near the variance boundary. Each raw-order relative error must be at most $128\epsilon$, and the existing mass and support checks apply. If the atom fails any check, the inverter returns the original status.

The centered Beta and ShiftedGamma conditional recurrences give a triangular deconvolution in the shifted basis. For two primary components, the normalized width search encloses crossings, checks the full admissible interval for competing or unresolved roots, and checks the primary support localizers over each enclosed width. A centered two-node Jacobi solve recovers the local means. The existing raw-order and kg certificate evaluates the returned binary64 components. The strict query can reject when rounded inputs cannot resolve rank, support, or width, or when physical kg cannot distinguish the nodes. Compact encoding and secondary quadrature retain their own representability checks.

If a two-kernel width search is ill-conditioned or finds no admissible width, the centered inverter can still certify a single kernel. This requires resolved fourth-order spread, positive lower support, a positive finite width, and the existing $512\epsilon$ certificate for all raw orders and physical kg. The fallback leaves ambiguous widths and support violations on their rejection paths.

### Interior three-kernel Beta closure

For a five-order cubic Beta segment under `StrictCentered`, the closure depends only on the segment moments and its fixed schema. No time step, Picard iteration, previous closure or regime flag enters the inversion. Single-kernel certification retains precedence. A certified two-kernel fit uses the following $C^1$ ramps, with $S(t)=3t^2-2t^3$ on $[0,1]$ and constant continuation by zero and one outside.

Let $f$ be the smaller count fraction, $Z$ the farther primary's distance from the mean $\mu$ in mixture standard deviations, and $\eta=\min(x_0,1-x_1)/\sigma_2$ the smaller outer endpoint shape. Combine the distance and fraction signals by their smooth union

$$
P=1-\bigl(1-S((Z-6)/6)\bigr)\bigl(1-S(-3-\log_{10} f)\bigr),\qquad
E=S((2-\eta)/0.5).
$$

Either $Z\ge12$ or $f\le10^{-4}$ saturates $P$. Since $Z^2=(1-u)(1-f)/f$, a minority of at least 3% cannot activate either outlier ramp. The endpoint condition is independent of count. If $P=E=0$, keep `TwoKernels` without constructing a second rule.

For a certified alternative let $G=(\mathrm{span}_2-\mathrm{span}_3)/\sqrt{c_2}$, where each span is the distance between the outer primary means. When $P<1$, use

$$
T=S\!\left(\frac{\sqrt{\max(0,G)^2+E^2}}{1-P}\right),\qquad
\chi=1-(1-PT)(1-E).
$$

For an outlier alone this tapers the contribution to zero at equal spans, with zero slope there. The taper shrinks as $P$ approaches one. The edge term can still replace a tighter rule whose endpoint shape is approaching one. At $P=1$ select `ThreeKernels` if $G>0$ or $E>0$, otherwise retain `TwoKernels`. A saturated span crossing can therefore switch discretely. Equal spans do not imply equal measures, and a continuous transition between distinct pure rules there would retain an unsafe donor. At $E=1$ always prefer the certified three-node rule.

Only $Z<12$, $f>10^{-4}$ and $\eta>1.5$ permit $0<\chi<1$. Then `BlendedKernels` represents $(1-\chi)f^{(2)}+\chi f^{(3)}$. The first two components retain $\sigma_2$, the last three retain $\sigma_3$, and their weights include the respective mixing factors. Each group is ordered independently. Both groups and the published mixture must pass the same $512\epsilon$ checks on all five raw orders and physical kg. If the alternative fails certification, the valid two-node rule remains available.

A `NoAdmissibleWidth` result can also use the three-node rule. If a single isolated root bracket straddles a support cut, the saturated path requires proof that even support inset by one width is excluded over the bracket. Competing or unresolved width roots and invalid input support retain their rejection paths. The ramp has zero slope at each shoulder. Its smoothness does not imply differentiability at rank changes, changes of active constraints or a loss of binary64 representability.

#### Moving margins and compact width

For $u=\sigma/\sigma_{\max}$ let $v=d_2=y_2(1-u)$, $H=v(d_4-v^2)-d_3^2$ and $b_2=H/v^2$ in the centered deconvolution. If $\xi_1<\xi_2$ are the roots of $(x-\mu)(x-\mu-d_3/v)-v=0$, set $m_L(u)=0.75\xi_1$ and $m_R(u)=0.75(1-\xi_2)$. In the diagonal solve use the tighter inset $m_i=\max(m_i(0),m_i(u))$ on each side. This keeps an outward-moving pin at its initial cut. With $A=\mu-m_L$, $B=1-m_R-\mu$, $L=A(A+d_3/v)-v$ and $U=B(B-d_3/v)-v$, the free Jacobi diagonal satisfies

$$
m_L+A b_2/L \le a_2 \le 1-m_R-B b_2/U.
$$

Clamp $\mu$ to this interval. In the interior the middle primary stays at $\mu$. At the lower bound, pin the first primary at $m_L$ and solve the two-node rule weighted by $X-m_L$. The root product and off-diagonal square recover the smaller root and weight without cancellation. Reflection gives the upper pin at $1-m_R$.

Use the connected feasible interval from zero up to $u_{\rm compact}\le 0.85$. Isolate the first nonpositive exit of the Hankel numerator and both linear support localizers by successive polynomial derivatives. Repeat the support check with both cuts inset by $\sigma/0.75$ so the margins themselves clear one width through a change of pin. This keeps each positive-width shape above one. Bound the moving diagonal gap and outer nodes over intervals, subdividing left first to catch interior failures even if feasibility returns.

In spread units let $r_0$ be the initial outer primary distance on each side and $D_0$ the corresponding initial margin distance, $(\mu-m_L(0))/dx$ or $((1-\mu)-m_R(0))/dx$. Cap each distance by $D=\min(D_0,\max(15\sqrt{y_2},2.5r_0))$. Use the independently centered complement for the right side.

For the left side write $s=d_3/v$ and $C(D)=D-b_2/(D+s-v/D)$ in spread units. Reflection negates $s$. With margin clearances $C_L,C_R$ and a positive diagonal gap, the centered diagonal is $\delta=\operatorname{clamp}(0,-C_L,C_R)$. The Schur complement for a left cap requires $D>0$, $D+s-v/D>0$ and $C(D)+\delta\ge0$. The last condition reduces to $C(D)\ge0$ at the center, $C(D)\ge C_L$ at a left pin and $C(D)+C_R\ge0$ at a right pin. In particular $C_L<0$ at an active left pin, so testing $C_L>0$ would reject equality with the pin.

A cap at or beyond the effective margin distance follows from the diagonal solve. This includes $D=D_0$ by construction, even on an interval starting at zero. For a tighter cap, $C(D)$ is strictly increasing in $D$, so a same-side pin cannot fit. Require positive leading minors and $C(D)\ge\max(0,-C_{\rm opposite})$. The interval search certifies strict inequalities for these tighter cuts and stops at the first unresolved boundary. A strict initial gap and positive minors give a nonzero neighborhood by continuity. Strict Hausdorff support alone does not imply that the inset margins admit a diagonal.

#### Tail anchor

At the left end set $z=m_L(0)/4$. Match the full probability $\sum_j w_j I_z(x_j/\sigma,(1-x_j)/\sigma)$ with normalized weights to $I_z(\mu/\sigma_{\max},(1-\mu)/\sigma_{\max})$. Use binary64 incomplete Beta evaluations and bracket the target between $u_f=0.001u_{\rm compact}$ and $u_{\rm compact}$, retaining the nearer bound for an unattainable tail. Reflect this construction at the right end. Across $0.45<\mu<0.55$ interpolate the two target widths with $S((\mu-0.45)/0.1)$. As the reference probability falls from $10^{-260}$ to $10^{-290}$, smoothly transfer the target in log probability to the bounded shape estimate $0.8m_L(0)/\mu$ or its reflection. This estimate also covers underflow.

With $g=0.85u_{\rm compact}$, $m=\min(u_{\rm target},g)$ and $M=\max(u_{\rm target},g)$ select

$$
u^*=m\exp\!\left[-\tfrac18\log(1+(m/M)^8)\right].
$$

This symmetric homogeneous soft minimum lies in $[2^{-1/8}m,m)$ for positive arguments. Binary64 may round the upper end to $m$. The lower bracket $u_f$ bounds the tail search only.

The search uses nominal moments. The selected rule must also resolve the original input-rounding bounds, support and physical node separation. If no positive-width path certifies, try the strictly interior atomic limit. For an active atomic pin, halve a one-sided margin from half the distance to the closest two-node abscissa until both the minor and diagonal gap are positive. Only a remaining `NoAdmissibleWidth` with an unsupported atomic mean-pinned shoulder can trigger opt-in [extreme-spike recovery](qbmm_transport_and_coupling.md).

### Explicit Mass-Preserving Beta Reduction

`propose_eqmom_mass_preserving_beta1` accepts an explicit `EqmomBetaReductionPolicy` and inspects one occupied five-moment cubic Beta segment of a native family stock. A candidate requires resolved variance, fourth central moment, and interior width. For a certified two-kernel predecessor the solver measures the between-primary variance from the fitted weights and means. For `IllConditioned` or `AmbiguousWidth`, it requires positive-definite degree-four moment and $X(1-X)$ support matrices. In the complementary width variable $v=1-\sigma/\sigma_{\max}=V_{\mathrm{between}}/V$, it certifies a root-free interval $[b,1]$ of the deconvolved Hankel determinant using roundoff enclosures. The resulting dyadic $b$ bounds the between-primary variance of every compatible width. A small variance change in the one-kernel fit alone supplies no such bound.

The solver uses the Jensen excess and upper chord deficit of the selected segment, checks compatibility with the compensated native kg residual, and uses a reciprocal-width quadratic near the upper chord. An existing one-kernel block produces an `AlreadyOneKernel` receipt. Atoms, the lower Jensen boundary, and the excluded upper Bernoulli limit produce decline receipts. A lower Dirac whose rounded mean cannot reproduce the stored first order has its own reason.

The caller may select the qualification band of a between-primary variance fraction of $10^{-2}$, a maximum symmetric relative raw defect of $10^{-6}$ over orders 2–4, and a maximum normalized central defect of $10^{-3}$ over the same orders. The central scales are $V$, $\sqrt{V\mu_4}$, and $\mu_4$. Policy comparisons use conservative upper bounds and include equality. Both Beta shape parameters must be strictly greater than one.

An accepted candidate supplies a compact state and its reconciled expanded block. It uses the input native number and species stocks, preserves the selected segment's stored $M_0$ and $M_1$ exactly, and preserves every stored sibling order. It certifies per-segment kg and $a^3\Delta M_3+3ba^2\Delta M_2=0$, with the signed error normalized to the larger order-2 plus order-3 kg stock. The proposal and its compact recovery each pass strict inversion and secondary quadrature. The receipt reports signed changes, policy bounds, width, shapes, and conservation errors. Applications own proposal publication.

### Source, Thermodynamic, and Archive Boundaries

#### Simultaneous film and binary events

An `EqmomEventBatch` selects Strang splitting exactly when it supplies
`film` and either an active coalescence kernel or a breakup law. All other
batches use the single frozen update, including backward Euler for film
alone. Film excludes prescribed growth and independent disappearance.
Those laws would assign a second resize or material withdrawal to the
same donor. Complete film dissolution uses the lower outlet.

For one physical interval starting at $t$ with duration $h$, the source
integrator applies the following operators in order.

| Replay stage | Start | Exposure | Donors and exchanges |
| --- | --- | --- | --- |
| `FirstCollision` | $t$ | $h/2$ | Coalescence and breakup on the incoming population |
| `FilmAndBirths` | $t$ | $h$ | One shared implicit dissolved balance, film outlets and births on the first endpoint |
| `LastCollision` | $t+h/2$ | $h/2$ | Coalescence and breakup on the film endpoint, including newborns |

Skip a collision stage with zero incoming count. Each occupied stage
reserves both parent counts for a merger and one for a binary split.
Its number change is breakups minus mergers. It carries the dispersed
species stock through unchanged and has zero material exchange. A product
outside the family rejects with `SupportViolation`, even with a declared
film outlet. At an overlap, each daughter and merger product uses the
ordinary Hermite product rule and `ProductDestination` receipts. The
`minimum_overlap_transfer_mass_kg` floor governs interior film displacement
only. It never suppresses a product or a donor exit.

A symmetric arrangement of first-order updates still has first-order
time error. Each collision exposure of length $s$ therefore uses SSPRK(2,2).
For the frozen constructive Euler map $E_s$, first certify and refit
$Y=E_s(X)$. Form the positive endpoint $(X+E_s(Y))/2$ and book half of
each evaluation's gross allocations and signed changes. Both evaluations
must satisfy the donor bounds. The predictor is private and must be
representable before the second evaluation. For continuous collision donors, the
kernel-adapted rule compares full-support Gaussian orders four and six
before subdivision. The raw, physical mass, routed signature and both
pair marginal checks still apply.

The film stage predicts the mass for coefficient evaluation with a half
explicit characteristic from the post-collision stock. If that prediction
leaves the donor support, use the donor law at its original mass to avoid
sampling a foreign regime. With liquid volume $V$, initial and final
dissolved moles $D_0,D_1$, and molar mass $W$, an unexhausted bubble gains

$$
\Delta m_i=h W (k_L A)_{i,\mathrm{pred}}
  \left(\frac{D_0+D_1}{2V}-C^*_{i,\mathrm{pred}}\right).
$$

The original mass owns the displacement, outlet and transfer receipts.
The one scalar solve retains the full exhausted inventory and tests
conditional birth duty at the **final** dissolved threshold. Unconditional
births retain their separate donor reservation. Neither kind of newborn
receives film exposure until the next physical substep. The midpoint can
overdraw a stiff stock, in which case the trial rejects for subdivision.
Only the original predecessor closure can be shared by full and first-half
trials. A changed collision endpoint supplies a fresh inversion and rule.
The centered callback depends on duration and stock, so it bypasses
`FrozenMassFilmLaw` coefficient reuse and its enclosure.

The smooth second-order test uses an affine mass-dependent conductance,
constant coalescence and equal binary breakup. These laws close through
the second physical moment, and a separate unsplit RK4 calculation supplies
the reference. This order applies where the subflows are smooth and the
closure reproduces their moment evolution. Nonlinear refitting, externally
refreshed laws, end-of-step birth insertion, changes of support, active-set
switches and shape reduction can limit the observed order.

A collision acts on the certified aggregate of the window base and all
newborn cohorts. Births enter the film endpoint once and participate in
the last collision. Full and half-step histories remain distinct. A
collision normally replaces the history with its refit, including when
refreshed laws switch between film-only and combined intervals.

A subdivided window with fixed
`FrozenMassFilmLaw`, secondary collisions, a dissolved lower outlet and
conditional mean-targeted cubic Beta1 births on overlapping segments
retains a positive decomposition of the collision endpoint. Otherwise a
single Beta fit to narrow newborns and larger incoming bubbles can create
an artificial tail at an outlet or a join before the next film exposure.

In that same window, the continuous base can itself approach a smooth
upper exit. At distance $d$ from the edge, Hermite survival scales as
$d^2$. The second variation of the fractional loss scales as $1/d^2$.
Its integral against the Beta density $d^{b-1}$ diverges for $b\le2$.
In that case, keep the corrected positive film destinations as individual
packets along with the separate newborns. Refitting the depleted edge on
each half would repeatedly refill it. The next collision still sees only
the certified aggregate. Its products enter the base, and the retained
packets receive the same collision-survival correction as the newborns.
The original frozen mass law and its centered predictor are independent
of packet weight, so positive packets with identical label and mass bits
can be grouped by exact dyadic count addition once no band is pending.

In each segment write Euler exposure $i$ as $E_i(M)=s_i M+R_i$, where
$s_i$ is the minimum stationary fraction among its secondary donors
(one for an empty segment). Sum $R_i$ directly from all incoming products
and each donor's excess stationary weight $w_j(f_j-s_i)$. With
$M=B+C$ for base and cohort moments, the SSPRK(2,2) endpoint splits as

$$
a=(1+s_1s_2)/2,\qquad
B'=a B+(s_2 R_1+R_2)/2,\qquad C'=a C.
$$

Scale every cohort weight and its associated birth band once by $a$.
Recheck the sum of the new base and cohorts against every constructive
moment. Only this decomposition feeds the next film stage. The aggregate
remains authoritative for collision rates, compact storage and thermal
replay. Shape reduction discards the decomposition. Singular film-only
donor histories never cross a collision, and no cohort persists beyond
the source window.

[Step doubling](qbmm_transport_and_coupling.md#eqmom-source-step-doubling)
compares the complete composition with two chronological compositions.
Existing moment, directional traffic and donor gates apply. Any recoverable
stage failure or comparison miss subdivides the entire interval. Invalid
laws, unsupported products and missing outlet bindings reject directly.
Only the two accepted half-steps publish. A retained leaf describes two
physical half-steps regardless of the number of operator records.

Records in one composition share step and substep IDs. The stage tag
orders their overlapping exposures. Successor moments become the exact
predecessor of the next record. Thermal replay recovers an equilibrium
anchor at every stage, including material-neutral shape changes, at zero
tension or with the mechanical gas energy basis. Join diagnostics count
the physical duration once. Native material terms align one-for-one with
thermal records. Compact Boussinesq receipts count every stage and reduction
and carry the middle stage's paired material and lower exits. Panel
statistics continue to measure actual integration work, including trials.
A failed composition publishes no endpoint, material, schedule or replay.
All stage metadata is transient. The v14 archive and schema fingerprint
are unchanged. C++ consumers must rebuild for the additional replay field.

#### Native replay storage

Standalone population advances retain every allocation. A native Low-Mach
source worker totals the original signed and gross channels, including
individual exit masses, in order. After a full-versus-halves comparison
passes, it compacts both accepted halves before advancing another leaf.
A single-step source does the same after endpoint certification.
Rejected windows discard their partial sums and storage. This preserves
the adaptive comparison, accepted quadrature, material steps, anchor
chronology and reduction policy.

A collision stage indexes distinct (mass, segment) donors from **both**
Euler evaluations. Each active event stores two indices and the exact
half-weight count. For a breakup the second index identifies the first
daughter. Addition recovers a merged mass and subtraction recovers its
complement for a breakup. Overlap routing uses twice the stored weight
before halving each routed branch, preserving the original rounding.
Storage for arbitrary pair weights still scales with active pairs. The
stage uses contiguous arrays without a heap allocation for each pair or
a retained list of product destinations.

For grouped overlap film with no upper exit, each resize stores the
original count, segment and two masses. The same frozen retention flags
recover the ordered film destinations. The pure-species mass law recovers
the observation for each resize and lower exit. Birth allocations and
their declared destinations follow the film packets unchanged. Other
film stages retain their full records.

A long refined window can expose many distinct masses as successive
birth cohorts grow. Each cell and family keeps up to 256 KiB of compact
resize packets in memory. On exceeding that budget, subsequent film
stages use consecutive ranges in one private temporary file. The record
keeps its range and shared ownership of the file. Positional reads avoid
a shared seek cursor. There is no lossy encoding or new numerical gate.
The bound applies to retained film geometry only. Index arrays, moments,
current integration and pressure scratch, and requested public diagnostic
results have separate lifetimes.

Before releasing the original arrays, compare every regenerated entry
with the original in order and certify the mapped moments and destination
marginals. Each native pressure probe still checks donor and product
thermodynamic domains, count, material, crossings, enthalpy and the
pressure tangent. It streams collision events and reuses a local film
expansion buffer within the probe. Only the current stage's populated
prefix participates in replay. A gas donor remains available for energy
transfer when a hard-cut film has a negative mole change but the two
rounded masses coincide. A bounded table at each replay anchor reuses the solved single-bubble
gas state, intrinsic enthalpies and tangents only for identical binary64
mass. Each use validates the count and supplies its own multiplicity.
A changed or unknown floating-point mode disables reuse for the rest of
that anchor. No table survives the stage or pressure probe.
At a fixed temperature, built-in ideal gas without supplied transport
can reuse EOS points at identical pressures across masses in one family
sample or replay anchor. This includes the common carrier pressure at
zero tension. Uncached trials outside these shared samples reuse the
fixed-temperature caloric terms. They check fugacity representability
at the sampled pressure and materialize the vector when the trial
supplies the resolved node. These paths require round-to-nearest and
gradual underflow where the controls are available. Each mass still
checks its own branch, geometry, and derivatives.
The public thermal evaluator also reconstructs
per-allocation diagnostics. See the [native receipt contract](low_mach_eqmom_integration.md#native-replay-ownership).

#### Collision donor measure

The [physical interaction factories](../modeling/eqmom_bubble_interactions.md)
supply values and occupied-support certificates to the same event batch.
The default `EqmomCollisionMeasure::Continuous` integrates each reconstructed
component on cut-resolved panels. A nonlinear pair kernel with a dynamic
bound can use its positive stationary complement to reconcile both marginals.

For a law with `segment_pair_bound`, certify every occupied pair in
both directions, and intersect with any occupied prefix certificate
through the higher label. In continuous cubature the donor fraction
$\Delta t\sum_j N_j\widehat K_{ij}/V$ uses compensated products and the
current native segment counts. The joint withdrawal bound must be below
one for every occupied donor. A trace contributes its own count as a
partner and still needs full protection as a donor. Continuous pair
cubature returns the unused part of each pair reservation to both
original labels. The [support proof](../modeling/eqmom_bubble_interactions.md#support-proof-and-donor-accounting)
also covers legacy callbacks, growth and unbounded tails.

Set `batch.collision_measure = EqmomCollisionMeasure::Secondary` explicitly
to model encounters between the certified secondary nodes. This choice
defines a discrete source measure throughout a trial. Each predictor and
accepted stage rebuilds its own nodes. Count every unordered pair once,
with half weight on the diagonal. Before emitting events, require
$\Delta t (\sum_j w_j K(m_i,m_j)/V + f_b(m_i)) < 1$ at every frozen
node $i$, with zero breakup frequency when disabled. Use scaled,
compensated products and require exactly symmetric finite nonnegative
rates. Pair certificates still bound each evaluation. The actual partner
sum controls subdivision. Rebuild reservations on each Euler evaluation
and retry, and check both marginals against the emitted events. Breakup
uses the same donor nodes and the original daughter integration. The mode
excludes prescribed growth and independent disappearance. The film operator
is unchanged.

For a missing segment-pair certificate, only the secondary measure may
use `mass_pair_bound`. Each frozen Euler rule must supply a positive finite
mass maximum for every occupied label. The bound at the two maxima must be
finite, nonnegative and exactly symmetric. Intersect it with any finite
prefix as usual. A missing prefix requires the same secondary opt-in and
callback. Continuous coalescence still needs a certificate covering the
full occupied support, including any unbounded tail.

Secondary sampling has a quadrature-order error for nonlinear rates and
cross-cut products. It does not certify the continuous pair integral.
Choose the measure before advancing. No continuous integration failure
switches to secondary sampling. Both measures retain all existing material,
moment, compact packing, replay and step-doubling gates.

#### Sectional routing and film windows

Characteristics trace growth in kg and map cut preimages and final
masses into receiving bases. Affine projection applies to affine
physical-to-physical routes and cubic dilations. For certified pure
dilation, apply the mass multiplier directly to each donor. Subtracting
a distant panel center can lose significant digits for small donors.
Nonlinear routes refine the mapped output. Coalescence and breakup
split cut domains and certify destination moments and donor marginals.
Accepted source records retain bidirectional cut crossings, and thermal
replay reconstructs signed local moments before accepting chronological
successors.

For an overlapping family, `EqmomImplicitFilm` solves one dissolved balance with the per-kernel source panels of every occupied segment. It partitions panels at original support edges, bracketed preimages of reachable edges and outlets, and bracketed drive reversals. Continuous source rules check predecessor moments and convergence of the routed moments and gross transfers. A growth or shrink step can pass wholly through multiple joins. A final mass within the last encountered band uses that join's cubic Hermite survival ratio. The smaller branch is evaluated directly, and the exact binary64 remainder is emitted as positive packets. Each final segment accumulates its ordinary native moments at the common post-step kg. Stationary packets retain their labels, including at a closed minimum. Shrinkage to the family minimum goes directly to dissolved stock.

The explicit half-step predictor for the film coefficients can leave the
donor support at a different mass from the implicit destination crossing.
If the last routed comparison fails, bracket switches between predicted
and original donor sampling on its fine nodes. A resolved switch replaces
the first bisection of the original panel. Discard the prior panel results
and certify both sides with the remaining depth and unchanged moment,
join and material tolerances. This repartition is attempted only once.

For each continuous cubic Beta1 base, collect the complete rule across
all cut panels before booking the material balance and its slope.
Use the incoming base block $(N,M_1,Z)$ as the target. Fresh birth bands,
retained cohort atoms and Dirac donors are separate. Preserve every
abscissa and route and adjust only positive weights. The same weights
enter the final dissolved solve, physical transfers and replay.

The correction uses three nodes selected by weight times the product of
distances from previously selected nodes. For $\phi(x)=a x^2+b x^3$
and residual functional $R$ (target minus sampled moments), the change
at pivot $x$ with other pivots $y,z$ is

$$
\delta w_x=\frac{R[\phi]-(a(y+z)+b(y^2+yz+z^2))R[x]+yz(a+b(y+z))R[1]}
{(x-y)(x-z)(a+b(x+y+z))}.
$$

Use compensated residuals and separately check physical kg in scaled
units. The original rule must reproduce each base moment within
$4096\epsilon$. A fitted rule must recover each moment within
$\epsilon$ and kg within $8\epsilon$. Already certified weights pass
unchanged. A narrow rule can have nearly dependent columns. When an
individual weight adjustment exceeds the integration tolerance, the
overlap path compares the three changed packets before and after the fit
for all mapped moments, directional traffic and material channels at
that same tolerance. Without this independent certificate the adjustment
rejects. Reject insufficient rank, nonpositive weights and failed
reproduction. The aggregate predecessor and compact
certificates still apply independently.

Overlap film steps and both Strang collision half-steps independently
sum positive destination counts and compare them with the compensated
native event balance. For collisions, the native count is the incoming
count plus breakups minus mergers. Use this balance for the private
predictor and the accepted half-step so repeated quadrature reconstruction
does not accumulate as a spurious source. The physical source packet still
comes from the allocation ledger.

Prefer the native count only when the two counts agree within
$4096\epsilon$ relative to the surviving stock and the compact round-trip,
stationary blocks, inversion and secondary rule all certify. Near
exhaustion, subtraction can lose the remaining bubbles. If the balance
cannot certify, the positive destination count must still pass the
integration, packing and closure gates. The solver independently checks
the signed packet against the transported and final counts at
$64\epsilon$ times the largest magnitude of those three operands.

At a smooth join, the directional kg is transferred count times the conditional mean of $u^3$ under the Hermite derivative over the part of the band traversed by the packet. With $s$ the band coordinate, the derivative weight is proportional to $s(1-s)$. A three-point Gauss–Legendre rule integrates the degree-five numerator and degree-two denominator exactly in exact arithmetic. The mean lies within the intersection of the band and the packet displacement. Directional kg adds under monotone subdivision of a prescribed trajectory for both growth and shrinkage. A hard join uses the exact cut mass, which is also the limit as the smooth band closes.

Unlabeled birth atoms and the products of coalescence and breakup use the Hermite partition at their final kg. Declared birth kernels retain their segment. Characteristic growth via `EqmomGrowthLaw` requires a hard-cut family. For mixed or smooth chains, `EqmomInterfaceReceipt` stores distinct forward and backward counts and kg. The allocation vector records original and final labels for replay. `evaluate_eqmom_join_transfers` computes species and paired donor-upwind impulse from the same accepted branches and a caller-supplied original donor velocity.

A substepped source window separates conditional, mass-targeted cubic Beta1
births in an overlapping family with pure-species implicit film and a dissolved
lower outlet. The incoming distribution normally stays in the segment closure.
There is one exception for temporal subdivision with a fixed mass-only film
law. At a smooth join, the Hermite survival fraction of the outgoing label
is quadratic in distance $d$ to the support edge. For outward motion its
fractional loss rate grows as $1/d$. With Beta density proportional to
$d^{b-1}$ the integral of that rate diverges for $b\le1$ (upper shape at a
forward exit, lower shape at a backward exit). At a sharp cutoff, including
the dissolution limit, loss over a displacement $d$ scales as $d^b$.
Fitting the midpoint to a new Beta distribution can repeatedly refill this
depleted edge.

On a subdivided trial with no separate cohorts yet, if an incoming finite
cubic Beta1 has such an edge, retain the entire certified continuous film
result as positive packets. This also applies to film alone with a
dissolved lower outlet, whether or not a birth law is declared. A collision
stage uses the certified aggregate and discards this history. Both sides
of a film-only subdivision follow the same chronological history. An
identity map preserves the original base. The first exposure still
partitions the continuous distribution at preimages.
Full and split paths still compare every required moment and directional
transfer. Replaying a subdivided schedule uses the same rule. No packets
survive the source window.

For each realized birth, split the unit Beta distribution into 16 equal-probability
panels. A positive two-point Gaussian rule on each restriction integrates raw
powers through degree three, hence count, $M_1$, native $Z$ and physical kg.
Keep the restricted probability and mean $\mu$ from the incomplete Beta
moments. Integrate powers of $x-\mu$ directly with compensated binary64
sums and a common density scale. For an endpoint shape $a<8$, mapping the
distance from that endpoint to $L t^{8/a}$ gives a weight proportional to
$t^7$ times the opposite endpoint factor. Refine the positive Gauss–Legendre
rule until both abscissae and both weights agree between levels. Reject
unresolved panels even if their raw moments alone would pass.
The unit rule cache lives for one window and uses the exact schema, segment,
mean and width. The analytic packet owns the birth debit and its replay.

Check both neighboring bands by direct restriction. When a band contains
represented probability, retain the fresh kernel for the first film exposure
so the continuous panel solver can partition at band preimages and certify
the routed signatures. The resulting positive packets remain separate from
the incoming closure across joins and reversals. A fixed, mass-only law can
combine identical label and mass bits by summing positive dyadic counts
exactly and emitting the leading 53 bits at a time. Refreshed laws retain
individual packets because a later callback may observe their weights.

On a finite Beta integration panel within the upper half of the support, the density uses the reflected Beta shapes and a distance formed directly from the complementary panel endpoints. Restricted moments and native kg still use the local abscissa. The narrow-interval CDF fallback uses the same density evaluation, and right endpoint rules also integrate in distance from the upper cut.

The private source-measure API defaults to `Legacy`. Overlap film requests `KernelAdapted` for eligible routed children. Full-support Beta and Gamma candidates use normalized Jacobi and Laguerre rules. Finite restrictions use weighted endpoint rules, smooth interior Legendre rules or composite eight-point panels around a mode. A mapped cubic endpoint absorbs the Jacobian into the endpoint power. For a localized peak the first composite candidate splits at the mode and uses interior GL8 panels up to two standard deviations wide out to six deviations on each side. A finite monotone shoulder of length $h$ can use a normalized Jacobi weight $u^{p-1}$, where $u$ runs from the far to the near end and $p=1+h|(\log f)'|$ uses the near-end slope. The integrand divides out this weight. The shoulder spans the original interval. No distance from the mode authorizes omission.

Continuous film can memoize finite endpoint tail probabilities within one
solve. The key includes the binary64 base shape and scale, endpoint,
shifted order, direction, floating-point controls and guard mode. A hit
reuses the guarded probability only. Enclosures, narrow-interval fallback,
density scaling and omission proofs still run for each restriction.

For a monotone finite Beta restriction with an independent analytic target, a
static rule can replace a split suggestion. Write $V=h|\ell'(e)|$ and
$Q=-h^2\ell''(e)/2$ at the edge nearest the mode, with $h$ the panel width.
Moderate variation and curvature permit GL10 or GL12. At $V\ge36$ and
$Q/V^2\le0.013$, an eight- or ten-point standard Laguerre rule samples
distance $ht/V$ from the near edge. Its weight includes the density ratio
to that edge and the factor $e^t$. All nodes must be strictly inside the
original panel. The finite interval remains the authority for every
certificate. A failed static rule goes directly to Legacy.

Other eligible finite routed restrictions with an analytic target can retry once after a selector, raw or five-order matching miss. The retry rebuilds from the original bounds with eight-point Legendre or one-sided Jacobi rules, using at most two pieces and 16 nodes. A split keeps both pieces and matches their combined moments once. Reflected monotone shoulders use the same near-edge slope criterion on either side of the mode. Mapped endpoints and numerical narrow targets retain the existing fallback. Clipped peaks use Legacy unless the experimental Wheeler policy below applies. Retention parents use a separate [guarded pre-check](qbmm_transport_and_coupling.md#retention-pre-check).

For a routed finite Beta panel rejected solely for insufficient peak
clearance, an [experimental policy](qbmm_transport_and_coupling.md#experimental-peak-recovery)
can try one restricted Gaussian rule. It requires normal analytic targets
and bounds and keeps $M_0$ through $M_4$ unchanged. With normalized Beta
density $f$ and count $W$, the boundary terms are
$D_j(x)=W x^{j+1}(1-x)f(x)$, zero at either endpoint. Integration by parts
gives $M_{j+1}=((\alpha+j)M_j+D_j(l)-D_j(u))/(\alpha+\beta+j)$.
This introduces no further CDF queries.

Three rolling rows of the Wheeler recurrence use the coordinate
$x/(M_1/M_0)$. A pivot no larger than $4096\epsilon$ times its normalized
even moment rejects the candidate. The tridiagonal solve must produce
strictly interior increasing nodes and positive normal weights, and
reproduce the generated moments through degree $2n-1$ within
$256\epsilon$ relative error. This internal check supplements the
original raw, matched and routed certificates. Any unresolved construction
returns to Legacy without trying another order.

The optional five-node tail rule uses the same recurrence after ordinary
static recovery still reports a sixth-order raw or post-match five-order
miss. It requires $M_0/W \le 1/64$ and a squared conditional coefficient
of variation greater than $2^{-10}$ to screen ill-conditioned pivots.
These tests select candidates only. The analytic, physical and speculative
comparison certificates remain mandatory.

A retention candidate requires five normal analytic targets and normal
probability bounds outside the negligible-tail policy. It uses the routed
certificates and at most 16 nodes. A strictly interior Legacy rule can
skip zero weights, so the node budget requires at least one base panel
with a positive GL16 weight floor through depth 24. For log-concave Beta
with mode $m$, $f(m)\ge1$ and $\log u\ge1-1/u$ imply
$\log f(x)\ge-(a+b-2)(x-m)^2/[x(1-x)]$. Check both ends of a base
interval and reserve exponent room for its width, further cuts, quadrature
weights and parent count. If this proof fails, use Legacy. Candidate
construction can reuse endpoint probabilities but leaves the Legacy
raw-panel cache untouched.

Each candidate must reproduce all five restricted orders before and after the common native mass match. At refinement $r$, the absolute allowance for order $j$ is $8(4\times10^{-12})2^{-r} M_j + 8\epsilon\max(\widehat M_j,M_j)$. For routed post-match checks the relative coefficient is capped at $512\epsilon$ before adding the rounding term. Count and physical kg retain the $16\epsilon$ certificates. Only an independently resolved analytic restriction permits skipping the inner half-panel comparison. A numerical narrow-interval target retains its own whole and split calculation, and the candidate also checks both halves. Failed candidates return to the reference integrator with the original bounds and controls. A donor certificate alone gives no guarantee about routed receiver signatures.

#### Embedded film check

For an ordinary finite reference root, the optional G7–K15 pair evaluates
one density at each of 15 shared abscissae. Agreement retains K15. On
disagreement, compare K15 with the GL16 whole at the same tolerance and
retain GL16 on agreement. Otherwise the usual bisection reuses that whole.
The three paths therefore need 15, 31 or 63 evaluations before deeper
subdivision. Existing mean cuts, endpoint rules, mapped panels, narrow
targets, lifted restrictions and protected reference children keep their
original treatment. Stationary histories distinguish the estimator and
recheck both decisions as applicable. Only a certified assembly publishes
new embedded entries. Failed assemblies retry the original estimator.


The mass-targeted Beta birth builder brackets an interior mean for a finite segment. It compares binary-scaled mass increments above the exact lower cut or deficits from the upper cut, retaining the stored cubic coefficient products. Rates are per cell and a zero rate is empty. The target reserves the integrated native species packet, and the analytic product and frozen positive replay must each certify kg and species at $64\epsilon$ per event. The positive replay retains its source certificates. A targeted full-support Beta whose adaptive tail packets cannot represent moles can use a certified Gaussian replay of the same kernel. Positive samples that round onto a support boundary reject. The legacy raw birth takes its material authority from the supplied kernel's actual moments.

Canonical schema revision 2 encodes per-segment coordinate tags, canonical kg inputs, and the closure versions. The default `EqmomInversionVersion::LegacyContinuation` encodes as `2`, and `StrictCentered` encodes as `3`. All use Gaussian quadrature (tag 2). Families without cubic Beta1 retain `CompactShape` (tag 2). A family containing cubic Beta1 requires `StrictCentered` and `NativeCubicBeta1` packing (tag 3). The version tags enter the schema fingerprint. EQMOM archive v13 requires matching canonical schema bytes on restore. See [the solver and restart contract](low_mach_reacting_flow.md#eqmom-restart-and-migration).

---

**Related Contracts:**
- [QBMM Transport and Coupling](qbmm_transport_and_coupling.md)
- [QBMM Restart and Reporting](qbmm_restart_and_reporting.md)
- [QBMM Modeling Specification](../modeling/qbmm_reacting_bubbles.md)
- [QBMM Qualification](../verification/qbmm_qualification.md)
