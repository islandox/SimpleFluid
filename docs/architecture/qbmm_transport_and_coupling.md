# QBMM Transport, Forcing, and Flow Coupling Contract

This contract governs spatial transport integrators, body forcing, coupled Fourier thermal correctors, prescribed planar ALE, and `BulkGas` pool runtime coupling for QBMM/EQMOM families inside `LowMachMixtureSolver` and `ReactingMixtureCoupler`.

## Capability Matrix

| Selection | Supported Scope | Explicitly Rejected |
| --- | --- | --- |
| **Native mesh & boundaries** | Closed, supported orthogonal native geometry with one carrier pressure and equilibrium temperature; prescribed fixed-topology planar ALE on Cartesian X/Y/Z, nonperiodic cylindrical axial Z sector, `SemiStructuredXY_Z` axial Z, and [closed composite axial Z](low_mach_reacting_flow.md#composite-axial-geometry) under the applicable family and wall policies | Other skew grids, open-reservoir face transport, general ALE/remap, AMR |
| **Physical carrier walls** | Opt-in `Options::wall_momentum` on orthogonal native geometry and supported laminar composites. Planar ALE admits nonnegative mixture viscosity with physical patch velocities and certified moving caps, including `MovingFreeSurfaceCap` in vented mode | Other skew meshes, oblique slip, carrier inflow or outflow at the cap |
| **Velocity & integrators** | `NativeImplicit` uses `SharedCarrier` (default) or `SuppliedPhaseSlip`. Fixed and planar Cartesian, affine composite and closed native or polygonal cylindrical grids admit `KineticEuler` with `NodeDependentSlip` (axial drift on cylindrical grids) and `RealizableLinearSSPRK2` (`RealizabilityOnly` or `TvdMc`) with `SharedCarrier` or `SuppliedPhaseSlip`. Unbound phases allow carrier-grouped multi-RHS (`use_multi_rhs_transport`) or scalar opt-out. | Independent phase momentum, steady assembly, BDF2, ordinary scalar high-order limiters |
| **Gravity / acceleration** | Optional uniform SI `body_acceleration` (including explicit zero forcing) on fixed `NativeImplicit`, fixed Cartesian or affine composite `KineticEuler`, fixed `RealizableLinearSSPRK2`, fixed cylindrical `KineticEuler` (axial), and forced planar ALE (`NativeImplicit`, `RealizableLinearSSPRK2` `SharedCarrier`, `KineticEuler` without pool conversion) | Supplied-slip `RealizableLinearSSPRK2` under gravity; forced moving `BulkGas` pool conversion |
| **Family schema & sources** | One named fixed-composition family per dispersed gas phase; constructive birth, resize, disappearance, coalescence, breakup; `BulkGas` pool conversions under admitted modes; generic chemistry, face, and interphase stages on admitted unbound compartments | Variable composition, cross-family coalescence, unmigrated count-only state, selective/unpaired family material, legacy number laws touching bound families |
| **Thermal & capillarity** | Common temperature; mechanical gas-energy capillary closure on fixed/planar `NativeImplicit`, `RealizableLinearSSPRK2`, and `KineticEuler` (with explicit surface-tension law; identically zero law selects common-pressure path) | Separate phase/node temperatures, full interfacial surface energy, capillarity with pool conversion or count-only phases |
| **Native sectional EQMOM** | `eqmom_families` on distinct dispersed phases, shared equilibrium temperature, fixed Cartesian and certified planar ALE including affine-Z composites, and optional constructive source/replay provider. Vented ALE admits `KineticEuler` and supplied-drift SSPRK2 with optional [intact capillary escape](low_mach_vented_surface_escape.md#intact-bubbles-with-internal-laplace-pressure) | Discrete and sectional bindings on the same phase, `qbmm_bulk_gas_pool`, bubble collapse or implicit cap escape, and legacy discrete restart |
| **Vessel wall thermal participant** | Opt-in `ReactingMixtureOptions::vessel_thermal` (`ThermalStepParticipant`) with `PhaseThermalMode::Equilibrium`, occupied `PhaseRole::BulkLiquid` recipient phase, fixed/planar/vented ALE, multi-preview rollback, stiff conductance-aware guess updates, and v14 coupled portable restart (with `VesselThermalPortableSerializer`) | `SeparatePhaseTemperatures`, dry recipient phase under nonzero flux, partially wetted sub-face partitioning, unserialized participant on v14 portable restart |
| **Mixture turbulence (`Options::turbulence`)** | Opt-in `SSTKOmega` / `SSTKOmegaSAS` (`Laminar` default zero overhead) with `None` or `ResolvedLowReSST` solid walls, `PhaseThermalMode::Equilibrium`, `SharedCarrier` / zero-drift EQMOM, fixed/planar/vented ALE, `VesselThermal`, and v14 coupled portable restart | Skew composites, non-SST closures, $k$-$\epsilon$ wall functions, `SeparatePhaseTemperatures`, supplied/node/nonzero drift velocities, and discrete legacy `v1–v12` portable restart |

## Family Transport Integrators

### `NativeImplicit` (Backward-Euler Upwind)

Assembles one weighted-scalar backward-Euler first-order upwind operator per bound phase across catalog species moles, $H_0$, $H_2$, $H_3$, and signed internal energy (with $H_1$ derived from species). Unbound phases share carrier-grouped multi-RHS linear solves (`use_multi_rhs_transport`, `transport_multi_rhs`) or opt into scalar solves; bound families skip the carrier group and advance via persistent packed cell/face multivectors (`qbmm_block_transport`) through identical positive Jacobi sweeps.

Low-Mach carrier grouping uses the planner in `solvers/CarrierTransportPlan.hh`.
The Boussinesq `ReactingGasTransportDriver` uses the same planner. Its model
supplies the carrier and column identities, field versions, and physical
acceptance checks. Residual correction reuses the frozen operator and RHS
without evaluating the local source callbacks or publishing escape again.

- **Flux & Donor Rules:** `SharedCarrier` uses zero drift; `SuppliedPhaseSlip` reads phase-ordered `CellState::drift_velocity` (m/s). Each phase selects its own upwind donor without normalizing counterflow fractions; momentum consumes summed physical mass rates (kg/s) and drift momentum flux, while pressure work uses material-volume packets.
- **Residual & Subnormal Gates:** Nonzero endpoints must satisfy stored-matrix linear tolerance, local cell face balance, and closed-domain inventory `(64 + 2 * ranks) * epsilon` times old-plus-new stock magnitudes with no absolute floor. Nonzero subnormal concentrations/rates/sweeps pass a $1\epsilon$ relative check at power-of-two scale. Unreached vacuum stays exact zero.

### Discrete families on composite meshes

The explicit kinetic and linear schemes use the native face area vectors,
one-ring halos and accepted and trial control volumes on a
[closed affine composite](low_mach_reacting_flow.md#composite-axial-geometry).
Each atom's slip can have transverse components on these Cartesian-coordinate
providers. The separate native cylindrical and polar transport paths keep
their axial restrictions. Linear reconstruction must still resolve each
required face displacement on its active stencil. The same CFL, realizability,
representable withdrawal and rollback checks apply at region joins.
A discrete family cannot use the sectional escape outlet.

### `KineticEuler` with `NodeDependentSlip`

Each bound family supplies an immutable MPI-free `QbmmNodeSlipLaw`. The physical laws and node-law factories live in `equations/Celata2007Slip.hh` and `equations/AlgebraicPopulationSlip.hh`. Their `solvers/LowMachQbmm*Slip.hh` adapters bind flow and EQMOM state and publish drift collectively. On each substep, donor atoms evaluate $g_{d,a} = \phi_{c,f}^{\mathrm{abs}} + \mathbf{u}_{\mathrm{rel},d,a}\cdot\mathbf{A}_f$ using bulk donor volume, one-ring halo exchanges, and a global substep $h$ enforcing $\sum_{f\in c} h[\sigma_{cf} g_{c,a,f}]_+/V_c \le \texttt{kinetic\_cfl} \le 1$ (capped by `maximum_kinetic_substeps`).

- **Directional Packets:** Each active donor stream transfers count, moments, species, mass, internal energy, material work volume, and physical momentum $(\mathbf{u}_{c,d}+\mathbf{u}_{\mathrm{rel},d,a})$ together; coincident arrival recovers thermodynamic trace before subsequent donor use, and complete evacuation yields exact absence within $2\times$ reconstruction tolerance of gross work volume.
- **Cylindrical Vessels:** Fixed/planar native walled sectors, full azimuthal-seam annuli, and `SemiStructuredXY_Z` polygonal disks/annuli require strictly zero transverse $(x, y)$ node slip and axial acceleration; periodic azimuthal seams execute single-owner carrier transport and Fourier contacts.
- **Momentum & Anchored Pressure:** Carrier momentum uses symmetric two-cell mass rates $F^+\mathbf{u}_L - F^-\mathbf{u}_R$ and stores endpoint drift momentum $\mathbf{D}_p = \sum_a w_a x_a \mathbf{u}_{\mathrm{rel},a}$ (barycentric velocity reported without altering carrier authority). Pressure linearizes $F^V(\phi) = F^V(\phi_0) + \bar\theta(\phi - \phi_0)$ with symmetric half-weights at exact $g=0$ ties and `pressure_rounding_flux` representation correction.

### `RealizableLinearSSPRK2`

The [interval driver](../../src/solvers/details/LowMachQbmmLinearTransport.cc)
owns the scratch fields, exchange buffers and receipt totals for both stages.
[Stencil preparation](../../src/solvers/details/LowMachQbmmLinearStencils.cc)
supplies the face rates and substep limit. The
[donor limiter](../../src/solvers/details/LowMachQbmmLinearLimiter.cc)
tests each proposed factor against the outgoing packets and the stock
that actually remains, including any packets returned for lack of precision.
On moving geometry, the [stage loop](../../src/solvers/details/LowMachQbmmLinearStages.cc)
uses the end geometry for the second Euler update and keeps it for the next
substep. The interval driver publishes the accumulated receipts only after
the last endpoint check.

Explicit two-stage SSPRK(2,2) reconstruction over one-ring cell halos using bulk densities $B_i = Q_i/V_i$, derived $H_1$ slope, and common substep $\texttt{linear\_cfl} \le 1/2$ (`maximum_linear_substeps`).

- **Limiters & Trace Certification:** `RealizabilityOnly` certifies outgoing face traces and retained stock with one shared family limiter $\ell_i \in [0, 1]$ (unforced outgoing faces vs. forced `AllIncident` traces). `TvdMc` applies Darwish–Moukalled MC face-pair bounds across channels and cross-product specific-energy bounds over occupied stencil neighbors, plus whole-packet upstream returns (`linear_upstream_returned_packets`) below representability floors ($10^{-200}$ count/total moles, $10^{-220}$ active species).
- **Stage Packets & Pressure Anchoring:** Substeps contribute $h(F^{(1)} + F^{(2)})/2$ to interval receipts; tied zero-rate faces contribute half-branch pressure derivatives without transferring material; forced `AllIncident` runs check `maximum_linear_stage_residual` and `maximum_linear_step_residual` $\le 1$.

## Body Force, Hydrostatic Balance, and Coupled Fourier Corrector

- **Hydrostatic Pressure & Split Impulses:** Uniform `body_acceleration` (including explicit zero forcing) selects `CellPressureGradient::Interior` and interior hydrostatic edge residuals $r_f = \pi_R - \pi_L - \bar\rho_f g\cdot d_f$ (adding local $\rho_c g$ to $G_c\pi$, with zero static-wall flux). Each source candidate books one post-material $M_c g \Delta t$ in `CellSources::momentum`; split body, external, and pressure impulses are tracked separately without cross-cancellation. Stationary 1D/axial columns check that one pressure datum fits every cell's asymmetric binary64 rounding interval; unconditioned caloric recovery preserves exact stationary common-temperature seeds.
- **Fourier thermal corrector.** After a failed evaluation, the host solves
  $(C + \Delta t L_G)\delta T = C(T_{\mathrm{recovered}} - T_{\mathrm{guess}})$
  for a bounded guess and repeats transport and sources from accepted
  inventories. Each contact books one exact $(-Q_f,+Q_f)$ pair. The
  [signed heat comparison](low_mach_reacting_flow.md#temperature-resolution-in-the-fourier-comparison)
  uses the thermal relative tolerance and runs separately from gross-event
  convergence. Forced linear transport can damp a late Fourier correction
  to a quarter step. The grouped layered solve retains this damping for
  subsequent correctors on that frame.

## Prescribed Planar ALE and `BulkGas` Pool Coupling

- **Prescribed Planar ALE:** Certified swept volume rates $w_f$ satisfy $D_c w = (V_c^{n+1} - V_c^n)/\Delta t$. Families advance on mesh-relative fluxes $\phi_p^{\mathrm{rel}} = \phi_c^{\mathrm{abs}} + \phi_p^{\mathrm{slip}} - w$ using accepted-old and trial-new storage (`RealizableLinearSSPRK2` and `KineticEuler` interpolate stage volumes, centroids, and face areas between accepted and trial geometries). Moving walls enforce $\phi_c^{\mathrm{abs}} = w$ with zero relative transport; continuity enforces the full relative target and charges $-p(W^{\mathrm{final}} - W^{\mathrm{adv}})$ once. Previews own their geometry certificates and restore accepted epochs, wall history, and absolute fluxes on rollback or rejection.
- `PhysicalViscousWalls` adds the viscous wall impulse to
  the carrier momentum ledger and reports wall mechanical work independently
  of material pressure work. The pressure mobility, wall volume flux and
  family transport laws retain their existing contracts. Portable discrete
  QBMM continuation requires the same wall capability, stress form, patch
  velocities and material provider identities. See the
  [viscous wall and planar ALE contract](low_mach_viscous_wall_ale.md).
- **`BulkGas` Pool Runtime:** `bulk_gas_conversion = true` with `Options::qbmm_bulk_gas_pool` admits `NativeImplicit` (`SharedCarrier` or `SuppliedPhaseSlip`) on fixed meshes (forced or unforced) and unforced planar ALE. Forced planar pools, `KineticEuler`, `RealizableLinearSSPRK2`, and capillarity reject pool conversion.

The vented controller uses the same ALE storage and carrier sweep with an
ambient-anchored pressure datum. The complete top cap admits only outward
sectional packets. Each final corrector retains their integrated native
species, moments, kg, energy, work volume, and physical and drift momentum.
The pressure projection consumes the frozen escaped volume rate and the
flow budgets debit the same packets. Ambient pressure times escaped volume
is reported with exported enthalpy. The receiver takes one credit from the
committed candidate. See the [vented surface contract](low_mach_vented_surface_escape.md).

### Intact escape during a prescribed planar step

Use `advance_eqmom_planar_ale_with_escape` with the complete upper cap,
`EqmomSolverOptions::escape_policy = EqmomEscapePolicy::IntactBubbles`
and either kinetic slip or supplied drift under kinetic Euler or SSPRK2.
The default standalone policy requires an unbound surface-tension law.
Fixed and closed steps reject an intact outlet selection. The caller
owns the receiver and credits only the returned cap packets.

Kinetic Euler integrates the physical samples selected by their outward
slip. In each supplied-drift SSPRK2 stage, a fraction $f$ of the centered
donor exits, carrying $fU$, $fV_{\mathrm{EOS}}$ and the same fraction of
species, moments and momentum. The stage EOS uses the donor's energy,
distribution and carrier pressure. Mixing can make $V_{\mathrm{EOS}}$ differ
from the transported work volume $W$. The TVD-MC limiter bounds passive
reconstruction with $fW$. The actual debit, stage balance and receiver
all use $fV_{\mathrm{EOS}}$. The two Euler stages each contribute half their
integrated packet. Returning an unrepresentable packet returns every
channel together.

An intact outlet donor must cover all outgoing work volume before any
inward packet is credited in that stage. The retained phase carries its
remaining work origin into the final pressure solve. The existing
kinetic complete-depletion roundoff certificate still applies.
For external solid/cavity thermal coupling via `ThermalStepParticipant`, see the
[vessel wall thermal contract](low_mach_vessel_thermal.md). For opt-in
variable-density mixture SST and SST-SAS turbulence coupling (eddy viscosity,
isotropic Reynolds stress, common-temperature interior eddy conductivity, and
conservative $(\rho k, \rho\omega)$ transport), see the
[mixture turbulence contract](low_mach_turbulence.md).

## Strict EQMOM Handoffs

The Low-Mach main loop binds a sectional family through `Options::eqmom_families`.
It transports the native phase stocks and compact shape as one conservative
family. The final corrector publishes `PhaseFaceTransport::eqmom_flux` in
physical phase order. Directional packets contribute to convective momentum
and counterflow, and the pressure projection uses their frozen material
linearization. Optional Beta recovery books signed shape changes in
`Diagnostics::eqmom_beta_projection`. See the
[native sectional EQMOM contract](low_mach_eqmom_integration.md).

The fixed and prescribed planar EQMOM entry points recover each family using the inversion version encoded in its schema. An application can supply a canonical stock from `make_eqmom_beta_birth_for_mean_mass` through an accepted source endpoint, or explicitly apply an accepted `propose_eqmom_mass_preserving_beta1` result before handing it to transport. Stage reconstruction, donor validation, and publication certify the native channels under the bound policy. Implicit and linear transport mix $Z$ conservatively. Kinetic transport integrates it on retained and outgoing packets, including slip and escape on moving faces. The schema supplies all segment offsets and widths.

`BoussinesqEqmomOptions::beta_reduction` defaults to `std::nullopt`. A supplied policy enables certified recovery of finite five-moment `CubeRootPhysicalMass` Beta2 segments whose width is `IllConditioned` or `AmbiguousWidth`. Under `StrictCentered`, extreme-spike recovery requires an occupied segment that still returns `NoAdmissibleWidth` after the [interior three-kernel closure](qbmm_kernel.md#interior-three-kernel-beta-closure) and whose zero-width mean-pinned shoulders reach or cross a cut. The extreme-spike recovery requires resolved positive variance and native mass gap. It solves the mass-preserving one-kernel width and certifies exact count, stored $M_0$ and $M_1$, sibling moments, and physical kg at $512\epsilon$ through compact packing, `OneKernel` inversion, and secondary quadrature. The public reduction proposal retains its standard predecessor and shape-defect gates.

The trigger applies inside source step doubling and at density-storage handoff. Resolved two-kernel, three-kernel and blended shapes pass through the Boussinesq Picard trial and accepted commit as-is. Explicit standalone source callers can still request reductions of resolved shapes through `EqmomSubstepControls::beta_reduction`.

The replay receipt keeps the physical source ledger and the certified shape replacement, so each next substep sees the same reduced moments and quadrature. Count, native species stock, physical mass, and source and transport packets retain their original authority. A declined proposal keeps the supplied compact shape. A corrector replay or rejected trial restores the checkpointed state, including its compact shapes.

The [stateless Beta blend](qbmm_kernel.md#interior-three-kernel-beta-closure) is reconstructed from the current five orders at each handoff. Reusing a source grid or an exactly matching predecessor does not lock the blend weight. The population number and species stock remain authoritative. Compact rows, schema bytes and restart payloads carry no additional state. A change of representation makes no entry in the projection ledger.

For each Gaussian secondary node, multiply the mantissas of the primary weight and both eigenvector amplitude factors in the normal range. Restore the combined binary exponent once with `std::scalbn`, so only the final product rounds to the subnormal lattice. Weights must remain positive and finite, and the native moment and physical mass certificates still apply.

Strict cubic Beta2 segments reserve five primary slots of secondary order $q$ each. A continuous blend at $q=4$ has 20 points. An atomic primary contributes one point. The secondary certificate checks every pair of components for distinct local coordinates collapsing to the same physical mass and verifies the combined orders and kg at $4096\epsilon$. Continuous film integrates each component at its own width and solves a common dissolved balance. Low-Mach report slots 0–6 retain their meanings and slot 7 counts `BlendedKernels`. Rebuild C++ consumers of the enlarged inversion and report arrays together with the solver library.

For raw moment blocks, a source half-step starting from exact vacuum can hand its analytic closure to the following half-step when exactly one finite-width Beta birth in segment 0 supplies the entire population. The native inversion and its quadrature must admit the packed endpoint. The forward fit and positive secondary quadrature then independently check the birth against the packed moments, support, and physical kg. If that proof fails, the ordinary inversion supplies the closure. The proof belongs to the reconciled endpoint and is reused only with exactly matching compact state and native stock. When the analytic closure supplies source donors, capillary thermal replay still anchors equilibrium with the canonical quadrature from the native inversion and audits transfers at their recorded donor masses.

The same opt-in policy reaches internal `KineticEuler` cell commits after packing and before thermodynamic recovery. Stage and interval budgets subtract the signed $M_2$–$M_4$ changes from accepted reductions using the existing conservation tolerance. Counts, native species, energy, and work volume have no projection term. Boussinesq also checks for an unresolved width after converting the extensive transported stocks to stored densities and applies the same certification against the recovered native stocks.

With `EqmomPhaseExchange::Dissolved` as the declared lower outlet, the implicit film solve caps complete dissolution at each original sample's full material inventory and re-solves the common dissolved concentration for the remaining samples. If the film map sends a continuous Beta kernel on the closed lower segment across the cut, the solver locates the preimage in the original coordinate and integrates positive panels on each side. Overlapping cubic Beta1 donors use their full local support for probe and preimage construction. A tail invisible to the rounded donor can supply every positive channel of an empty receiver. For other donors, the represented interval can omit tails only when the restricted measure returns the same binary64 values for all five full-support raw moments. At a smooth join, Beta2 also probes the physical edge and integrates support exits beyond that interval. In-support motion keeps the represented interval. A cut in such a tail keeps the frozen rule when every frozen sample agrees with the side carrying the represented measure. The common dissolved solve includes both film uptake and lower-outlet returns, and checks the panel rule against the frozen predecessor moments. The original quadrature anchors thermal replay, while the film and terminal receipts record the restricted donor panels, their transfers, and the removed count. Other outlet choices retain the donor-overdraw rejection.

Legacy restricted source panels with a singular or non-integer endpoint power use a
six-point shifted Gauss–Jacobi rule for the endpoint's normalized Beta weight.
The rule is exact for polynomial remainders through degree 11. Subdivision
reuses the same rule on the child touching the endpoint, with 16-point
Gauss–Legendre on interior children. A separate upper clustering map uses a separate panel
when the lower endpoint needs Gauss–Jacobi. The positive rule must still
reproduce the analytic restricted raw moments and the native physical kg.

Continuous film panels also split at probe-bracketed zero-transfer preimages, where the equilibrium concentration equals the dissolved concentration. The root search ends at adjacent binary64 coordinates. For native cubic Beta1 and for Beta donors in an overlap chain it can also stop once the entire bracket snaps to the same panel edge, before an interior probe rounds to an excluded physical endpoint. The trial solve retains the analytic lower-exit mass, and the accepted panels retain the predecessor-moment and physical-kg checks.

Continuous panel film groups material by uptake, surviving shrinkage, and lower exit before converting the compensated kg sum of each route to native moles. The film and terminal legs of a lower exit debit the same original donor inventory. The coupled balance, original donor reservations, and paired family and dissolved entries use the grouped amounts. Each group carries its signed binary-scaled kg balance and the opposite dissolved balance through the common receipt, including mass below the native mole lattice. Thermal replay reconstructs the groups from the panel nodes. It evaluates gas enthalpy and its pressure tangent at each donor's capillary pressure.

With a positive physical minimum and a dissolved lower outlet, a shrinking
bubble that exits follows two legs. Film transfers the difference between
the donor mass and the minimum, then the lower outlet returns the minimum
to solution and removes the count. The unconstrained endpoint determines
exit and the original inventory still governs the dissolved solve, even
for complete dissolution. A donor already at the minimum has a zero-length
film leg when exiting. A stationary donor at that mass survives. The
paired outlet distinguishes these cases in replay.

The terminal gas enthalpy, surface redistribution $-2 N \sigma A / 3$ and
their pressure derivatives use the first-passage mass. Replay honors the
actual masses in supplied records, including earlier terminal geometries.
Every positive mass must pass the original capillary domain checks.

For a chain with smooth joins, all occupied segments contribute to one film solve in increments from the original dissolved stock. The film drive retains the compensated difference between the original stock and each probe's equilibrium stock. The sum with the trial increment retains representable changes in bubble mass even when the published dissolved stock rounds to its original value. Each final branch reaches its destination native moment block at the resolved post-step kg. At intermediate joins, directional kg, paired impulse and capillary replay use the conditional crossing mass of each traversed band. A hard join uses cut mass even in a mixed chain. Serial and detached Boussinesq previews use the same splitter, gross join totals, and material exchanges as full replay.

At each dissolved trial, freeze one retention decision per donor and smooth
join before refining the routed panels. An occupied support exit always
disables retention in that direction. The film map partitions each primary at
the support-edge preimages. An exit requires a positive atom or a nonempty
positive rule on an exiting interval, using the same restricted moments and
tail omission checks as the source. A boundary probe alone carries no count.

Otherwise keep the smooth transfer in the donor at its post-film mass if
either of these conditions holds.

- The candidate receiver totals have a zero or subnormal native moment.
  Accumulate the Hermite transfers from all primaries and atoms in binary-scaled
  units on the initial partition. Test the summed $(N,M_1,Z)$ or raw moment
  block in binary64, even when the physical floor is zero.
- The donor's band mass bound is strictly below a positive
  `EqmomSourceControls::minimum_overlap_transfer_mass_kg`. Multiply the
  restricted count from the first forward preimage to the end of support,
  or from the start through the last backward preimage, by the band's upper
  kg edge. Sum across primaries and add the post-film kg of moving atoms in
  the band.

Coarse and split rules, allocation and thermal replay share the frozen
decision. All positive parts of an active split follow the smooth rule.
Retained transfers contribute no join traffic and preserve count and film exchange.

The retention parent uses Legacy unless it passes the pre-check below. Its routed signature is compared with the two independently certified children. Children default to the [kernel-adapted rules](qbmm_kernel.md) with a tighter post-match raw tolerance of $512\epsilon$ plus the existing roundoff allowance, leaving room for the $4096\epsilon$ predecessor check. Unresolved candidates use the reference measure. Reference resolution also applies to the last parent/children comparison before depth exhaustion and to children of first-segment cubic panels sampling surviving masses below four times a positive physical minimum. For nonstationary panels, reference sampling also applies when every parent displacement satisfies $\tau_{film}|m'-m|\le32\epsilon m$. This guards against cancellation in the gross kg difference. These choices only select quadrature. Interior crossings still force repartitioning, and all native and gross channels must pass the same comparison.

#### Experimental film quadrature

These controls default to off. Use the same settings on every rank for
the lifetime of the run.

- `SIMPLEFLUID_EQMOM_SIGNATURE_FLOOR=1` leaves every segment moment
  strictly relative. For ordinary comparisons only, gross join and cell
  exchange channels may use a scale of $10^{-12}$ times the frozen
  dispersed number or mass in kg, in the same binary lift as the packets.
  Zero and sign must agree. An unavailable scale contributes no allowance.
  This comparison cannot set or change the frozen retention flags.
- `SIMPLEFLUID_EQMOM_K15=1` enables the [embedded check](qbmm_kernel.md#embedded-film-check)
  on ordinary finite film roots. The policy is part of the rule cache key.
- `SIMPLEFLUID_EQMOM_PEAK_WHEELER=6:tail5` combines the scoped six-node
  peak rule with a five-node retry on eligible low-probability Beta tails.
  The peak and tail attempts are mutually exclusive.

#### Experimental peak recovery

`SIMPLEFLUID_EQMOM_PEAK_WHEELER` defaults to off (`0`). Set `6` (alias
`1`) or `4` consistently before launching ranks to try one six- or
four-node rule on clipped Beta peaks of base donors 0 and 1 with a frozen
mass law. The `6:all` and `4:all` overrides include higher donor indices
for stress testing. Retention parents, exceptional birth bands, mapped
panels and forced reference comparisons are excluded.

Only the two children being compared can speculate. Cache entries carry
the policy and retain the speculative tag. Speculative comparisons require
agreement to one sixteenth of the film tolerance to limit amplification
over repeated updates. Ordinary replay retains the original tolerance.
A signature miss, interior break or missed band discards both trial results and repeats
the comparison with ordinary rules at the same depth, before either
child can become a parent. If an accepted comparison perturbs a later
iterate that fails, the film solve restarts from the original budget
without Wheeler. Physical publication still uses unlifted weights.

#### Retention pre-check

`SIMPLEFLUID_EQMOM_ADAPTED_RETENTION` defaults to `1`. Set it consistently
before launching all ranks. Use `0` for Legacy or `shadow` for an authoritative
Legacy solve with isolated candidate checks. A frozen mass law opts in with
`FrozenMassFilmLaw::with_enclosure`. The pure provider must enclose the
rounded coefficient, area and equilibrium on a closed kg interval or
decline. It leaves the frozen evaluator's cache identity intact. Ordinary
callbacks and frozen laws without a provider stay on Legacy.

For a strictly interior unmapped native cubic Beta1 base panel with more
than one refinement remaining, bound the rounded final mass using the
initial mass interval, nonnegative coefficient and area bounds and a
compensated drive error allowance. Both exits and the positive-minimum
layer must be excluded. The displacement must be exactly zero throughout
or have one proved sign and clear the cancellation threshold throughout.
For growth the upper enclosure must stay strictly below the next band's
lower edge. For shrinkage the lower enclosure must exceed the preceding
band's upper edge. The opposite direction contributes nothing by the
definition of the displacement route. Identity contributes to neither
direction. This leaves the aggregate floor and first-occupation tests
unchanged. Equality at an active edge does not qualify.

The ideal capillary `RigidFilmBounds` provider supports positive surface
tension, Celata slip and rigid Feng–Michaelides transfer within the
validated normal range. The radius bracket is checked against the
increasing pressure-volume polynomial with slack for the default radius
residual. Area increases with radius and Henry equilibrium decreases.
The Celata drag is at least $24/Re$, so force balance gives an upper
speed bound $2\rho_l g r^2/(9\mu_l)$ before residual and rounding
allowances. The transfer Reynolds and Peclet bounds use the transfer
liquid properties, which may differ from the slip properties. The
Sherwood envelope covers both blends and all three branches within
$Re_d<1$ and $Pe_d\le10000$. It requires no endpoint monotonicity of
speed or transfer coefficient. An unsupported window uses Legacy.

The pre-check also requires the [restricted measure certificates](qbmm_kernel.md).
A 64-entry FIFO stores only certified retention rules under a separate
role key. Every dissolved trial repeats the outward test. A failed
proposal uses the original Legacy cache. An unexpected interior break
or missed band after use restarts the solve with Legacy and the
original birth budget.

The private stepper permits explicit Legacy comparisons. The predecessor cache distinguishes the policy and rule version as well as the exact component, interval, transform, controls and remaining budget. Only certified rules independent of the mutable panel history may cross from a full trial to the first half. Each dissolved iterate recomputes the retention decision, routes and physical packets.

Within an immutable predecessor the rule cache can protect a reused Legacy
or support-anchored certificate against moving cuts. Protection is bounded to
one quarter of the entry and node budgets. Rules that depend on the mutable
raw-panel history stay tied to that solve and revision. The overlap window
can also reuse successful frozen coefficients for identical mass bits and
regime while the species, evaluator, scalar inputs and rounding mode match.
Arbitrary callbacks remain uncached. Geometry reuse is confined to one
donor displacement, with a distinct receiver mapping for each segment.
No trial duration, dissolved state, retention decision or lifted weight is
stored in the frozen coefficient table.

For each routed film comparison, let $w_*$ be the largest node weight across the coarse and split rules. When $0 < w_* < 1$, shift both rules upward by $-\operatorname{ilogb}(w_*)$ binary places for native moment projection and gross kg products. Otherwise use zero shift. Apply the shift before the Hermite split to preserve small transfers. Scaling down could round a positive subnormal packet to zero before routing. Donor and pair cubature use a fixed binary lift from the initial rule when its peak count is below one. The relative comparison retains its default $2\times10^{-9}$ tolerance. Accepted nodes, allocations and receipts keep their original weights.

For zero-origin cubic destinations the derivative of the receiving coordinate can be singular at a zero-mass preimage. The film rule clusters in the cube of the donor-local distance parameter on the surviving side. Where such a panel also meets a native endpoint with density proportional to distance$^{p-1}$, the shifted Gauss–Jacobi rule uses the transformed power $3p-1$. The restricted predecessor and routed destination certificates still apply.

An overlap film segment with no debit or credit retains its certified predecessor moments. Compact packing prefers an encoding that recovers the stationary block exactly when native packing, inversion, and secondary quadrature all certify it. The ordinary compact encoding remains available when the native inventories cannot resolve an alternative pivot.

When a Beta panel has a normal restricted count and any higher order is subnormal or rounded to zero, recompute all five analytic orders in binary count units before integration. This applies even to a panel eligible for omission. Raise the parent count exponent to 512 if it is smaller. The restricted Beta orders are bounded by that count. Use a fresh workspace, restore the extensive node weights and recertify positivity, all five orders and physical kg in the scaled units. A fourth order still rounded to zero cannot certify a normal-count Beta panel.

For each restricted order $k=0,\ldots,4$, increase the first kernel shape by
$k$ and use the smaller enclosing one-sided probability as the bound. Orient
each Beta tail as $I_u(p,q)$, retaining both $u$ and $v=1-u$ when reflecting.
For $p>1$, $pv>qu$ and nonzero density, evaluate $uvf(u)/I_u(p,q)$ by
continued fraction if the direct probability is below $2^{-850}$. Also use
the fraction below $2^{-700}$ when $p>15$, $1<q<40$ and $qu>0.7$. In this
range a small-shape recurrence can lose precision in a subnormal prefactor
even though the resulting probability is normal. The extra guard affects
only tail evaluation. Narrow differencing and omission retain the
$2^{-850}$ threshold. ShiftedGamma uses the regularized Gamma tails.

If any nonzero trailing tail leaves a difference at most 1% of the enclosing probability, integrate all five orders together. Use 50% for a normal bound when the Beta tail is deep or the interval width is at most 1% of its lower coordinate. This covers steep panels where separate CDF errors can distort the conditional mean. At each node, multiply the base density weight successively by $x E[X^k]/E[X^{k+1}]$ using full-support moments. Check whole and split probabilities for every order before applying the corresponding parent moment scale. When all orders are normal and the physical mass span is at most its midpoint, match the centered mass using the same restricted count for both measures. This keeps count normalization roundoff out of the weight correction.

For narrow interior restrictions with an enclosing count probability below
$2^{-900}$, the whole panel and both halves share the binary lift
$s=\max(512,\operatorname{ilogb}(N))$ for parent count $N$. The lift acts
before the panel width and quadrature weights are applied. A Beta density
that loses normal precision can use separate half powers or a resolved
density anchor. A ShiftedGamma restriction whose enclosing count probability
is already subnormal keeps its direct derivative and original rejection checks.
Compare all five normalized orders in the same units at $10^{-11}$. Combine
each split result with its full-support extensive scale before restoring
$2^{-s}$. Raw positive rules restore the component count on each node before
matching. Their stationary cache also checks the density shift. Omission
decisions continue to use the original units and enclosing probabilities.

A continuous Beta or ShiftedGamma tail requires a normal parent count and all five enclosing probabilities at most $2^{-200}$ for omission. With that proof, omit a subnormal restricted count before quadrature or cache lookup, independent of whether the panel would certify. Unresolved physical mass bounds still reject. For a normal restricted count, omission additionally requires numerical failure and either an original extensive order below the normal range or an enclosing probability strictly below $2^{-850}$. A large count can lift such a probability into a normal extensive order. The $2^{-200}$ test bounds the omitted fraction of each parent moment. The physical kg functional has nonnegative coefficients, so the same bound applies to parent kg. Each represented parent spans fewer than $2^{53}$ binary64 ULPs, giving a contribution below $2^{-147}$ of one parent ULP per omitted panel.

When the restricted count rounds to zero and higher orders survive, the positive rule returns no nodes only if the tail passes these checks. Otherwise it rejects the restriction. A narrow interval can also fail the whole-versus-split probability check after all five bounds are available. Both estimates must be below the normal range, and the enclosing probability times the corresponding parent moment must itself be below the normal range. The same parent and five probability checks still apply. The standalone analytic query continues to reject an unresolved narrow restriction.

With a normal restricted count, eligible panels still attempt the positive rule with the usual tolerances and a finite failed-subdivision budget. Both raw and matched rules must reproduce all five orders at eight times the refinement tolerance. The separate count and physical kg checks remain at $16\epsilon$. Omission requires failure in subdivision, raw moment reproduction, weight or kg matching, or final certification. Every certified rule retains its nodes. Invalid support, unresolved physical abscissas or mass variance still reject. All parent-stock certificates remain unchanged.

The routed film check accepts an empty restriction from the positive rule immediately. Two empty children contribute no nodes. A single empty child leaves the other child subject to the routed comparison and refinement. A binary shift cannot recover precision already lost in subnormal weights. At refinement exhaustion, omission requires both the summed node count and the analytic restricted count to be below the normal range, a normal parent count and all five enclosing probabilities at most $2^{-200}$. The exhaustion exception never applies to a normal total, even if every node is subnormal.

The v3 qualification fixtures cover fixed cubic-coordinate birth and reduction stocks in `NativeImplicit`, `KineticEuler`, and both SSPRK2 limiters. They check directional native species, kg and all raw orders, including retained donor stocks. A broadened v3 birth also supplies the closed planar piston with zero and active capillarity and the capillary-free absorbing-cap cases with kinetic or supplied linear drift. The piston fixtures check work volume, pressure work, accepted geometry epoch, and rollback after a kinetic callback rejects on one rank. These cases exercise the documented support combinations.

### Conditional EQMOM births

An unset `EqmomEventBatch::birth_equilibrium_mol_per_m3` preserves unconditional births.
Setting a finite $c_*\ge0$ supplies one Filippov switch for all potential birth rates in the batch.
It requires pure-species implicit film, positive frozen liquid volume $V_\ell$, dissolved birth
counterparts and, for overlap, a dissolved lower outlet. Providers supply maximum rates even
below threshold when predecessor bubbles can dissolve. Chemistry has already updated the stock.

Let $F_h(n)$ be signed uptake by the predecessor and $B=h\sum_j R_{\max,j}\nu_j$ the
maximum birth debit in moles. Each $\nu_j$ uses the targeted or integrated physical mass per
bubble. At $n_*=V_\ell c_*$ compute $D_*=n_0-n_*-F_h(n_*)$. For $0\le D_*\le B$ the
endpoint slides at $n_*$ with debit $b=D_*$. Otherwise solve $n_1+F_h(n_1)+b=n_0$
with $b=0$ below the switch or $b=B$ above it. Zero capacity leaves film unchanged.
Every birth count, moment and replay packet uses the same duty $b/B$ for $B>0$.

The original donor must cover $b+\max(F_h(n_1),0)$. A shortfall or an atomic exit that
skips the root requires refinement. Newborns first see film in the next chronological
trial. Boussinesq recomputes liquid volume between trials. Low-Mach uses the rate-state
volume and replays accepted transfers during pressure iteration. Duty adds no restart
state. Rebuild C++ batch producers and consumers together because the batch layout changed.

### EQMOM source step doubling

One window spans a substepped source call for one cell and family. The
[positive newborn cohorts](qbmm_kernel.md#piecewise-eqmom) and the incoming
base share the dissolved increment, birth duty, directional retention and
material ledger. Full and first-half trials start with the same history.
Each accepted half passes its uncompressed successor to the next chronological
trial, including across adjacent leaves. Film-only and zero-duty stages
continue moving previous births. A change to incompatible physics uses the
certified aggregate once. An applied shape reduction replaces that trial's
history with the reduced state.

Each endpoint checks the positive base and cohort projection against the
constructive and signed balances before compact packing, inversion and
quadrature. The aggregate supplies the comparison and thermal anchor.
Only the accepted chronological path publishes stocks and receipts.
Picard replay retains the minimum dyadic partition and rebuilds all cohorts
from the interval start. The single-step API uses the ordinary closure.
An exhausted leaf appends a local `leaf_v1` witness to the controlling
error. Missing legs and unavailable callback details remain explicit.

Compare one full step with two chronological half-steps in the same cell and family.
For each endpoint, sum segment counts and contract each native moment block to
physical gas mass in kg. This contraction uses $Z$ for cubic Beta1. Take the
larger of the two count totals as $N$ and the larger of the two mass totals as
$G$. With $f=\min(10^{-8},10^{-6}\,\mathrm{rtol})$, a segment is trace only
when $N>0$, $G>0$ and **both** endpoints satisfy $N_r\le fN$ and $G_r\le fG$.

Apply the same two bounds independently to each gross forward and backward
join transfer. Compare the full receipt with the sum of the two half receipts.
Use directional kg from the overlap receipts or the cut mass times directional
count at a hard cut. Opposing traffic never cancels in this test.

A positive `EqmomSubstepControls::absolute_mass_tolerance_kg` also exempts a
segment or gross direction when **both** compared masses are at most that value.
This skips only its step-doubling comparison. Both mass controls require finite
nonnegative kg and default to zero, disabling each independently. Low-Mach
passes them through `eqmom_substep_controls` and its `source` member.
`BoussinesqEqmomOptions` exposes the same two names for ordinary and prepared
previews.

Trace and mass-exempt channels do not drive refinement. Every slot of
each other segment, including Beta1 $Z$ and Beta2 $M_4$, and both count and kg
of each other direction must satisfy
$|a-b|\le\mathrm{atol}+\mathrm{rtol}\max(|a|,|b|)$.
A caller's zero absolute tolerance stays zero. All trials still require
certified inversion, quadrature and material balance. Acceptance publishes the
two half-steps with their complete inventory and receipts, including trace
transfers. Exhaustion reports the largest failing relative errors among the
channels that governed acceptance.

---

**Related Contracts:** [QBMM/EQMOM Kernel](qbmm_kernel.md) · [Restart & Reporting](qbmm_restart_and_reporting.md) · [Low-Mach Reacting Flow](low_mach_reacting_flow.md) · [Vessel Wall Thermal](low_mach_vessel_thermal.md) · [QBMM Qualification](../verification/qbmm_qualification.md)

### Planar ALE replay and prescribed-energy seed

The following experimental controls default to off. Set them consistently
on all ranks before starting a step. They add no restart state.

- `SIMPLEFLUID_ALE_PROVISIONAL_REPLAY=1` enables tentative chronological
  replay for typed planar EQMOM with temporal error control. Discovery,
  implicit roots, newly active cells and the first pass after a partition
  change always use step doubling. Consecutive provisional passes are eligible after a certified
  unchanged pass while the previous effective gas residual is strictly above $10^{-6}$
  and there is room for two further correctors. It reserves the estimator ID at
  each retained leaf, refreshes both physical stages and rebuilds cohort
  history from the accepted interval start. A failed tentative source,
  required Beta reduction or changed partition discards the tentative
  batch collectively and retries the same corrector with step doubling.
  A certified partition change resets Aitken history and supplies a new
  certified reference. Acceptance requires consecutive certified passes on
  the same grid. Only the candidate must have a zero blocking mask.
  A provisional zero mask forces certification and cannot serve as a
  reference. The corrector cap and $10^{-10}$ gas gate remain unchanged.
- `SIMPLEFLUID_ALE_THERMAL_PREDICTOR=1` seeds only the first species-surface
  thermal guess with accepted temperature plus prescribed substep energy
  divided by accepted liquid mass and specific heat. The accepted volume,
  interval power and substep duration determine the energy. Invalid capacity,
  temperatures outside either supplied EOS range or a disabled rank restore
  the lagged seed collectively. The energy equation still applies the physical
  source once. Accepted temperature, pressure and the gas reference are unchanged.
- `SIMPLEFLUID_ALE_REPLAY_TRACE=1` records provisional choices, skipped full
  legs, retries and acceptance. `SIMPLEFLUID_ALE_SCHEDULE_DIFF_TRACE=1`
  also reports global changed-cell and leaf-depth counts and up to eight
  changed cells per rank, ordered by extra leaves and failure ratio. The
  histogram columns are depth, previous leaves and current leaves. An empty
  schedule represents the root. The ratio is the worst failing relative
  discrepancy divided by the relative tolerance. A discrete trial failure
  takes precedence and supplies its status, single-line diagnostic and
  any direct child splits.
- `SIMPLEFLUID_ALE_LEAF_WATCH=11:8117:26,11:8319:31` selects comma-separated
  step, owner-local cell and binary node triples. Each rank independently
  logs matching trials and direct children on every corrector after workers
  finish. Values use decimal and hexadecimal notation. A status of -1 marks
  a leg that did not run. The error ratio appears only for a certified
  comparison. Diagnostics never repeat a stage callback.

## Shared-node EQMOM source previews

`EqmomNodePreview` in `src/MoM/details` dispatches work through Teuchos/MPI
independently of the host models. `EqmomPreviewTask` stays in
`src/equations/details` because it consumes `PreparedEqmomEvents` and the
`ReactingGasOptions` contract. `BoussinesqEqmomOptions`,
`BoussinesqEqmomGeometry`, and `BoussinesqEqmomReduction` adapt the MoM kernels
to that host path. Low-Mach transport and publication remain in `src/solvers`.

`SIMPLEFLUID_EQMOM_NODE_MODE=off|sleep|threads` selects the source preview
policy for Boussinesq planar ALE and native Low-Mach reacting mixtures.
The default is `off`. All ranks must request the same mode. `sleep` runs
each admitted cell on its owner thread and uses a sleep-backed parent
failure reduction. `threads` also assigns physical cores to active owners.
Both require MPI initialized on the calling thread with at least
`MPI_THREAD_FUNNELED`. Keep `OMP_NUM_THREADS=1`. A conflicting preview or
insufficient MPI thread support selects ordinary execution.

Two optional diagnostics default to off. Set
`SIMPLEFLUID_ALE_GAS_LEADER_TRACE=1` to report each rank's effective
full-schema gas leader at a planar ALE convergence check. Positive global
ties all report `winner=1`. The cell is owner-local and absent coordinates
use -1. `winner_raw` is the raw change at that leader. `raw` and `unscaled`
are the independent rank maxima. This uses the existing reduction.

Set `SIMPLEFLUID_EQMOM_PANEL_TRACE=1` to report rank-local Boussinesq
source batch totals after worker completion. The appended `peak_wheeler` field counts attempts, certified donor rules,
construction or certification fallbacks, and speculative unwinds. A cached
rule can unwind more than once. The appended `order15` counts embedded
root tests. The original method bins follow
the private `PanelMethod` enumeration through `Reference`. The separate
`beta_laguerre`, `orders_10_12` and `raw_10_12` fields report finite Beta
Laguerre builds, higher order attempts and their terminal raw misses
without changing the original bin positions. The `routed_legacy` bins count actual
reference integrations, excluding retention and cache hits, in order of
near minimum, cancellation, final depth, explicit Legacy, reference tail,
selector, subnormal, raw certificate, matching and exception. The selector, raw and matching subcounts follow the private
`PanelFailure` order. Each routed fallback records only its terminal reason.
The existing kg counter includes failed matching attempts. Retention and
routed cache counts list eligible stationary subpanel lookups, hits, cold
builds, density-shift invalidations and decision invalidations, in that order.
Divide node totals by nonempty rule uses for traffic averages.
The retention audit counts all parent requests including empty outcomes.
Eligible requests split into successful substitutions (would-be substitutions
in shadow) and fallbacks. The paired Legacy node total is measured in shadow mode only.
Enabled mode never constructs a Legacy rule just to count it.
Shadow checks both rules for an empty directional contribution and agreement
with the cancellation and minimum-mass guards. Stable hit and eviction counters denote
support-anchored restrictions. No trace requires a worker MPI call.

For Boussinesq, admission requires a matching prepared heat and chemistry
package with its original EOS and mechanism identities.
`bind_prepared_eqmom_callbacks` wraps the configured callbacks as a pair in
the Solvers library, where their exact target types are also checked.
Decorating either callback or replacing one with a member of a different
pair selects ordinary execution.

For [Low-Mach mixtures](low_mach_eqmom_integration.md#shared-node-source-execution),
admission requires one bound sectional family and an explicit
`MixtureEqmomProvider::EventExecution::DetachedThreadSafe` declaration on
every rank. Each host keeps its own material and thermal receipt format.

Set `SIMPLEFLUID_EQMOM_NODE_CORE_CAP` to the per-node physical core limit.
For broader launcher bindings, `SIMPLEFLUID_EQMOM_NODE_CPUS` takes the
job-authorized Linux OS CPU list, for example `0-11` for six SMT2 cores.
Without an explicit list, the lease is limited to the union of disjoint
single-core bindings in the participating communicator. Linux topology and
the common effective cgroup allocation constrain the grant. An unavailable
grant selects serial work with the sleep fence. A wholly vacant preview
requires no node setup, helpers, or affinity changes.

The owner performs chemistry and builds the event batch. A worker
takes one detached cell at a time with its own native
stocks, stage events, and tentative dyadic schedule. The owner books the
individual exchanges in owned order and swaps accepted schedules after
publication. Workers use the owner's floating-point controls and never call
MPI or access solver fields. The preview retains its core grant and
explicitly closes the helper pool and node communicator on acceptance or
coherent rejection.

Each threaded wave assigns one core per active owner, then distributes
remaining cores by cell count and schedule weight. With multiple active
owners and up to 1,024 granted cores, a shared bitmap lets waiting helpers
claim cores as other lanes finish. Each lane restores its original affinity
before returning its core. Helpers stop waiting when the last local job is
claimed. The next wave gathers work after all lanes drain and clears the
bitmap before the collective dispatch vote.

On Linux, early finishers can sleep on a separate shared futex even when
every rank started with work. A 100 ms watchdog services MPI, which supplies
completion and failure status. If shared memory is unavailable or
`SIMPLEFLUID_EQMOM_NODE_DISABLE_FUTEX=1`, assignments stay fixed and MPI
polling uses 8–50 µs sleeps. With `SIMPLEFLUID_EQMOM_NODE_TRACE=1`,
`EQMOM_NODE_WORK` records initial lanes and `EQMOM_NODE_FENCE` records
peak concurrent lanes (`peak_lanes`), fence wall time and waiting-thread CPU time.
