# Low-Mach Vented Planar Free Surface and Top-Surface Bubble Escape Contract (Phase 3)

This document specifies the Phase 3 architectural contract for integrating a **vented ambient-pressure moving planar free surface** and **one-way outward top-surface bubble escape** into the native `SimpleFluid::Reacting::LowMachMixtureSolver` and `SimpleFluid::Reacting::ReactingMixtureCoupler` main timestep loop.

It builds on Phase 1 ([low_mach_viscous_wall_ale.md](low_mach_viscous_wall_ale.md)) and Phase 2 ([low_mach_eqmom_integration.md](low_mach_eqmom_integration.md)), and precedes Phase 4 (`ThermalStepParticipant` / `VesselThermal`), Phase 5 (on-demand variable-density SST / SST-SAS), and Phase 6 (combined qualification and coupled v14 restart).

## 1. Scope and Explicit Non-Goals

### In Scope (Phase 3)

- Constant-area planar geometry (Cartesian X/Y/Z, orthogonal axial Z vessels, and [closed axial composites](low_mach_reacting_flow.md#composite-axial-geometry)) with a vented ambient-pressure moving upper free surface owned and iterated by `ReactingMixtureCoupler` (reusing `VesselVolumeMap`, `PlanarFreeSurfaceClosure`, and `PlanarFreeSurfaceModel`).
- Liquid-impermeable, stress-free moving upper interface: carrier absolute flux at the top cap matches the certified swept rate $\phi_c^{\mathrm{abs}} = w_f$ (zero relative liquid/carrier outflow), tangential viscous traction vanishes on the cap, and side/bottom boundaries remain closed walls (`LegacyInviscidSlip` or Phase 1 `PhysicalViscousWalls`).
- Coupled surface elevation $h$ and top-anchored absolute pressure closure: ambient pressure $p_h$ pins the physical top-cap pressure datum while elevation $h$ closes the global EOS volume balance $R_V(h) = \sum_c W_{\mathrm{EOS},c} - V_{\mathrm{mesh}}(h) = 0$ without shifting uniform $p_0$ to mask a wrong height.
- One-way outward top-surface bubble escape across the complete named upper cap for bound sectional EQMOM families using `KineticEuler` (sample slip or supplied drift) and `RealizableLinearSSPRK2` / `TvdMc` (supplied drift), with exact zero escape for zero or inward relative motion.
- Complete extensive escape receipts (count, every active segment raw moment $M_0..M_4$, species moles, physical kg, signed internal energy, transported material volume, and physical + drift momentum), exact open-cap conservation ledgers, and single-credit vent receiver accounting on `commit`.
- Full atomic `preview` / `commit` / rollback, multi-preview retention, and in-memory `Checkpoint` support across `LowMachMixtureSolver`, `PlanarALEMeshMotion`, `PlanarFreeSurfaceModel`, and the vent receiver ledger (including ranks with zero cap faces and empty cell owners).

### Explicitly Deferred (Gated Until Later Phases)

- Bubble collapse at the surface and storage or disposal of interfacial surface energy.
- `NativeImplicit` top-surface escape (collectively rejected in Phase 3; only `KineticEuler` and `RealizableLinearSSPRK2` / `TvdMc` with admitted drift are enabled for cap escape).
- Closed finite pressurized headspace (non-ambient headspace pressure EOS) and general carrier inflow/outflow pressure outlets.
- `ThermalStepParticipant` / `VesselThermal` exterior wall heat coupling (Phase 4).
- Turbulence models SST / SST-SAS (Phase 5).
- Coupled v14 portable restart (Phase 6; standalone EQMOM v13 and discrete QBMM use separate archives).

## 2. Ownership and Configuration Contract

### Ownership Split

- **`ReactingMixtureCoupler`** owns the vented free-surface controller: `PlanarALEMeshMotion` lease, `PlanarFreeSurfaceModel` (backed by constant-area `VesselVolumeMap` and vented ambient `HeadspaceModel`), elevation updates $h^{(k)}$, and cumulative vent receiver ledgers/histories.
- **`LowMachMixtureSolver`** owns conservative transport, cap escape packet extraction during sectional EQMOM transport, top-anchored absolute pressure / caloric EOS recovery, momentum + viscous wall traction, vented-cap pressure projection, and per-trial conservation verification.

### Configuration (`ReactingMixtureOptions` & `LowMachMixtureSolver::Options`)

- On `LowMachMixtureSolver::Options::WallMomentumOptions`:
  - The `WallVelocityCondition::MovingFreeSurfaceCap` patch uses the certified sweep for its normal velocity $u_{w,n} = w_f / A_f^{\mathrm{trial}}$ and imposes zero tangential viscous traction.
  - Under `PhysicalViscousWalls`, side and bottom walls remain closed (`NoSlip` or `Slip`) while the complete upper cap uses the stress-free moving surface condition. Under `LegacyInviscidSlip`, all boundaries retain zero viscous shear and $\phi_c^{\mathrm{abs}} = w_f$ on the moving cap.
- `ReactingMixtureOptions::vented_surface` binds the opt-in `MixtureVentedSurfaceOptions` and is mutually exclusive with prescribed `planar_motion`. The options supply the solver's mutable `mesh`, planar `motion` options, complete `top_boundary`, and positive `ambient_pressure` in Pa. `vessel` declares the constant cross section and its allowed elevation interval. `coupling` and the level tolerances govern convergence within `maximum_height_iterations`.
- `MixtureVentedSurfaceOptions::escape_eqmom` enables all bound sectional families with an admitted drift configuration. The default `EqmomEscapePolicy::CapillaryFree` requires zero surface tension on every escaping family. The optional MPI-free `validate_preview` hook sees the converged height and receiver candidate before any accepted update, and may reject it collectively.
- With `LegacyInviscidSlip`, axial `KineticEuler` escape supports native full-ring cylindrical geometry with azimuthal periodicity and a complete axial cap.
- **Collective preflight validation** (all ranks, including ranks with zero cap faces or zero owned cells):
  - Reject partial, misnamed, missing, or non-positive-axis-facing top caps via complete-cap geometry validation (`select_escape_cap` semantics: every owned exterior face matching the cap plane must belong to `top_boundary`, and globally at least one cap face must exist).
  - Reject active surface tension without an intact outlet, `NativeImplicit` escaping families, non-constant-area or unsupported mesh families, invalid ambient pressure $p_h \le 0$, or conflicting prescribed `planar_motion` + vented surface options before mutating any state.

For a composite vessel, use the factory's polygonal `cross_section_area`
in the vessel map. The complete outward upper cap must share one boundary
name across all regions. Every exterior face belongs to a horizontal end
plane or a vertical side wall. The controller checks the area and volume
with owned entities only. Each moving trial rechecks the cap on the live
affine frame. Interior transitions with axial area carry their signed mesh
sweeps like any other internal face.

### Per-height work diagnostics

Set `MixtureVentedSurfaceOptions::collect_height_timings` to retain one
`height_timings` record per attempted height, including a pressure retry, in the returned surface
diagnostics. The default is off. Timings are rank-local wall seconds.
The solver adds no timing collectives. To compare full steps across ranks,
sum each rank's height records first, then take the maximum across ranks.
The maximum of each substage can occur on a different rank.

`total_seconds` covers the flow callback, including preparation and restoration
of the trial geometry. It excludes the outer receiver and height search.
`geometry_seconds` measures preparation only. `corrector_seconds` includes
all correctors at this height. The transport, source, thermodynamic pressure
recovery, momentum and projection intervals run in sequence within it.
Transport includes sectional transport, carrier assembly and consistency
checks. Sources include the Fourier face stages (including any colocated
diffusion) and sectional event preparation. The implicit Fourier temperature
correction runs separately during the guess update. Residual comparisons
and other corrector work account for the remaining time.

The carrier, momentum and pressure records count actual preconditioner
builds and Krylov passes inside these intervals. They include correction
passes and count a batched iteration once. Backend and preconditioner
describe the last executed pass and are absent if no pass ran.
For `Nested`, the controller and flow corrector counts and the source
evaluation count describe the retained height. For `CoupledPicard` these
three counters include all heights and pressure retries, even with timing
disabled. The transport stage index, gross-event and Fourier traces and participant
receipts always refer to the final geometry. Each timing record reports
only its own height. Timings have no
effect on convergence or portable restart identity and are omitted from
portable archives.

Rebuild downstream C++ consumers with the matching solver library. The
public options and by-value diagnostics have gained members.

## 3. Vented Top-Anchored Pressure and Height Closure

### Avoiding False Surface Convergence

In closed mode, `LowMachMixtureSolver` adjusts the uniform scalar $p_0$ so $\sum_c W_{\mathrm{EOS},c}(p_0 + \pi_c) = V_{\mathrm{mesh}}$, which would hide an incorrect trial height $h^{(k)}$ by shifting $p_0$ away from the ambient vent pressure $p_h$.

In vented mode:

1. **Physical Top Pressure Datum**:
   - The scalar pressure datum on the moving free-surface plane equals ambient pressure $p_h$. The discrete gauge uses the area-weighted top-face pressure extrapolated from the adjacent cell centers. The reported top datum residual measures this gauge directly.
   - When uniform `body_acceleration` $\mathbf{g}$ is active along the motion axis, the top-row cell center lies at half-cell distance $\delta_{\mathrm{top}} = (\mathbf{x}_{f,\mathrm{top}} - \mathbf{x}_{c,\mathrm{top}}) \cdot \mathbf{n}_{\mathrm{top}} > 0$ below the cap, so the hydrostatic top-cell absolute pressure is $p_c = p_h - \rho_c \mathbf{g} \cdot (\mathbf{x}_{f,\mathrm{top}} - \mathbf{x}_{c,\mathrm{top}})$. Pinning the mechanical pressure datum on the top cap (not shifting $p_0$ freely) preserves exact stationary hydrostatic balance ($\mathbf{u} = \mathbf{0}$, $h = \text{const}$) for a stratified column under gravity!
2. **Typed Vented-Cap Mode in `LowMachPressureEquation` / `LowMachPressureDriver`**:
   - Keep all existing closed-mode checks (`Closed`, `ClosedWithEos`, `Material`, `KineticMaterial`, `MaterialALE`, `AnchoredMaterialALE`) strictly intact.
   - The optional `LowMachPressureEquation::Input::vented_cap` supplies the `VentedCap` mask in owned-face order with the existing `AnchoredMaterialALE` mode. The vented boundary preserves the following conditions:
     - Enforces liquid/carrier impermeability at the moving cap: $\phi_c^{\mathrm{abs}} = w_f$ (zero relative carrier flux across the cap; carrier flux on cap faces is NOT altered by the pressure correction).
     - Admits a frozen nonnegative outward boundary material rate $W_{\mathrm{esc},f} / \Delta t \ge 0$ (from escaping dispersed bubble packets) on cap faces in the continuity balance, while still enforcing zero boundary slip/anchor on all closed side/bottom walls!
     - Preserves the caloric diagonal $\chi_c / \Delta t$ and normalized true-residual convergence checks so dense liquid + small gas inventory + small $\Delta t$ remains unconditionally well-conditioned.
     - Holds the ambient pressure gauge. The inner pressure solve removes the compatible part of the continuity residual while retaining the global volume mode for the height iteration. The accepted trial satisfies the physical local residuals and the true global volume mismatch $R_V(h^{(k)}) = \sum_c W_{\mathrm{EOS},c} - V_{\mathrm{mesh}}(h^{(k)})$.
3. **Default nested elevation iteration in `ReactingMixtureCoupler`**
   - Given trial height $h^{(k)}$:
     1. Stage planar geometry from the accepted frame (`motion.begin_trial(h^{(k)}, dt)`), certifying $V_c^n$, $V_c^{n+1}(h^{(k)})$, and swept face rates $w_f(h^{(k)})$ satisfying discrete GCL.
     2. Run the inner vented `LowMachMixtureSolver` trial (transport with cap escape -> sources -> EOS caloric recovery at top-anchored pressure -> momentum + viscous walls -> vented pressure projection) to obtain converged inner flow fields, escaped cap packets, total submerged EOS volume $W_{\mathrm{EOS}}(h^{(k)})$, and top-pressure datum residual.
     3. Preview `PlanarFreeSurfaceModel::previewUpdate(...)` using the exact Low-Mach submerged liquid and gas EOS volumes and this trial's escaped species moles (dissolved species already live inside the liquid solution phase volume; every submerged gas phase is counted exactly once).
     4. Check convergence simultaneously on:
        - Elevation / global volume closure: $|W_{\mathrm{EOS}}(h^{(k)}) - V_{\mathrm{mesh}}(h^{(k)})| \le \text{tol}_V \cdot V_{\mathrm{mesh}}(h^{(k)})$ and $|h^{(k)} - h_{\mathrm{model}}(h^{(k)})| \le \text{tol}_h$,
        - Top absolute pressure datum: $|p_{\mathrm{abs,top}} - p_h| \le \text{tol}_p$,
        - Local EOS occupancy and physical continuity residuals ($\le$ solver tolerances).
     5. If not converged, discard tentative candidate ledgers, restage from the **accepted** geometry frame, and update $h^{(k+1)}$ via safeguarded secant / bracketed root-finding (respecting `PlanarALEMeshMotionOptions` min/max elevation bounds and maximum height iterations).

### Coupled Picard iteration

Select the policy on the vented surface before constructing the controller.

```cpp
using Surface = SimpleFluid::Reacting::MixtureVentedSurfaceOptions;
surface.height_coupling = Surface::HeightCoupling::CoupledPicard;
```

The default remains `Nested`. Both policies retain the same cap pressure,
physical conservation, local occupancy, continuity and surface model gates.
The coupled policy updates the height inside the flow fixed point. Each
evaluation transports the accepted inventory, evaluates sources, recovers
the thermodynamic state, solves momentum and projects pressure. The
controller owns the geometry and makes one of three decisions.

1. **Move.** If both the EOS volume defect and the projected global volume
   correction exceed the movement threshold, normally restage immediately. At a
   converged flow iterate the measured defect controls the volume test. The threshold
   is the minimum of the surface and solver volume tolerances and the
   level tolerance converted to volume using the constant area. The
   relative level term uses the larger of the mesh and EOS depths.
   The remaining volume mode can also violate physical continuity even
   when the volume test passes, especially at short time steps. Once the
   compatible continuity residual passes, subtract its maximum from the
   physical maximum. If this lower bound on the volume mode exceeds the
   continuity limit, make a projected move when the proposed height is
   representable and inside the allowed range.
2. **Continue on the same frame.** Keep the current height while the
   corrections settle. For screened EQMOM with stable support or a repeated
   corrector, the discrete cap sweep $|f r|$ can already be within the
   movement threshold even when the distributed defect $|r|$ is larger.
   Refresh a pending cap tangent before evaluating the sweep. Defer at
   most two such moves per height, only when the projected defect has
   decreased in magnitude since the previous provisional volume move
   request. An ordinary hold makes no request and preserves that reference.
   A held corrector keeps the support-change latch and cannot
   establish stable support for a height extrapolation. Flow convergence
   and a required continuity move both override deferral.
   Recheck the height on each projection. A changed
   geometry always requires at least two fresh evaluations on that frame
   before acceptance. All source, transport, thermal, viscous and Fourier
   comparisons must pass there.
3. **Verify the endpoint.** Only a converged candidate can enter final
   conservation checks and the surface and receiver preview. The actual
   model level, EOS volume, physical continuity, occupancy and top pressure
   must all pass. Failure to close the surface can request another move.

For an unconverged flow the projection's remaining volume rate
`vented_volume_rate_defect` includes the integrated pressure response.
Use $r=\Delta t\,\dot V_{\mathrm{defect}}$ as a predictor only.
The ordinary update is $h+r/A$. A secant estimate from the last two feasible
projections can replace the direct increment if it is finite, points in
the same direction, changes the represented elevation and is at most
twice as large. Provisional residuals do not establish a persistent root
bracket. The accepted-frame motion bounds apply to every proposal.

On a move, transfer only the admissible numerical guess described below.
Discard the comparison history, events, escape credit and participant
trials. Restore the original geometry before staging the next target.
An intermediate projection cannot produce a committable trial.
`maximum_height_iterations` counts all attempted frames. The smaller
of the flow and reacting `maximum_correctors` limits all evaluations
combined, including pressure-domain retries. Exhaustion rejects the step.
The v14 surface signature binds `coupled-picard-v1`. Both settings of
`warm_start_height_iterations` select the same coupled behavior.

### Unforced stationary contacts

For a coupled sectional step the initial zero pressure increment can
already satisfy the projected system. Resolving a roundoff-sized volume
mismatch with a new velocity can transport trace gas into a vacant
neighbor even when there is no physical drive.

This initial guess is available only on the first height, under
round-to-nearest with the same SSE constraints as the accepted EOS
samples. It requires stationary stocks, zero bulk and sampled velocities,
uniform ambient pressure, no sweep, no physical source and no directional
transfer. A nonzero source, an active collision or loss of stationarity
on any rank disables it for the step. Each recovered phase must
preserve its pressure and temperature exactly and reproduce its energy
to within eight binary64 epsilons relative to the accepted stock.
The local occupancy error must fit both the solver tolerance and eight
binary64 epsilons.
The full compatible L2 residual, including the original gauge row, must
pass the linear bound and one eighth of the physical continuity limit.
The unmodified physical rows must also pass. Pressure recovery, repeated
source and transport evaluation, event checks and final conservation all
remain mandatory.

### Pressure-sensitive gas volume

In a coupled sectional preview the pressure projection uses the signed
compression $Q(x)$ in m³ at pressure increment $x$. Inventory, dissolved
film exchange and births supply separate terms. Each vanishes at zero
increment. Only accepted physical source substeps contribute samples.
The pressure iteration never invokes a rate callback, inverts a population
or repeats caloric recovery. It never supplies a physical debit or credit.

**Inventory.** Retain the final common-temperature quadrature, including
all occupied segments. For each node let $L=2\sigma/R_0$,
$B=\rho/(\partial\rho/\partial p_b)_T$, and $y=R_0/R$. At fixed mass,
count, temperature and tension solve on the stable branch

$$
x=B(y^3-1)-L(y-1),\quad
Q_i=V_{i0}(1-y^{-3}),\quad
Q_i'=\frac{3 V_{i0}}{y^4(3By^2-L)}.
$$

This local solve is exact for ideal gas and affine isothermal density.
For an opaque nonlinear EOS the predictor freezes the node's density
derivative at the anchor. It evaluates no arbitrary EOS callbacks inside
Newton. The recovered full EOS derivative $C_0=-dV/dp$ supplies the
remaining thermal and nonsectional response,

$$
Q_{\rm inv}= C_0 x+\sum_i[Q_i(x)-Q_i'(0)x].
$$

Thus $Q_{\rm inv}'(0)=C_0$ exactly. If a negative background would make
the net tangent negative on compression, stop this integral at the
stationary point. Reject evaluations beyond the carrier, internal
pressure or stable-branch bounds.

**Film.** A provider may attach a pure pressure partial to the private
`eqmom_source_detail::FrozenMassFilmLaw` with `with_pressure_partial`.
Return the frozen coefficient times area in m³/s and the derivative of
equilibrium concentration with respect to **carrier** pressure in
mol/(m³ Pa). Include the Laplace amplification when applicable. For
ideal-gas Henry equilibrium this derivative is
$H/[1-(p_b-p)/(3p_b)]$. The enclosure and partial can be attached in
either order. The callable type, physical evaluator and reuse key stay
the same. A coefficient enclosure alone conveys no derivative. For a split
film stage, also supply the original `EqmomFilmValues` in the partial's
`initial` field. This lets the predictor sample the partial at the same
midpoint mass without calling the physical law again.

At frozen exposure $\alpha_i=\Delta t\,k_i A_i N_i$, the implicit
shared-pool derivative for one backward Euler stage is

$$
c'_{\rm end}=\frac{V_l c'_{\rm in}+\sum_i\alpha_i c'_{\rm eq,i}}
                    {V_l+\sum_i\alpha_i},\qquad
\Delta n_i'=\alpha_i(c'_{\rm end}-c'_{\rm eq,i}).
$$

Accumulate the signed mass derivatives by donor segment, propagating
the pool derivative chronologically and using the midpoint concentration
for split film stages. Freeze birth debits, donor weights and routing.
An explicit partial updates at every pressure, including a repeated
sample. For opaque laws or missing midpoint inputs, a compatible
inactive pair can supply the film slope. No pressure dependence is
inferred from a callback value. For opposing signs retain the nonnegative
part of the net anchor volume compliance and apportion it among
contracting segments. A nonfinite partial invalidates the surrogate.

**Source-volume envelope.** For each segment record the pressure and
the combined transfer volume $(m_{\rm birth}+m_{\rm film})v$ using
that observation's specific volume. Births identify the forming side.
An initially dry cell supplies a zero endpoint even before screening.
The first forming sample uses that endpoint when its rate pressure and
carrier anchor agree to secant resolution. An unscreened film transfer
alone does not establish shutoff. On existing stock the first film record
can seed formation from the dissolved inventory before the split,
apportioned by birth mass.

A decreasing volume secant measures total uptake, including film
growth on newborns. Assign only the excess over the represented film
response to the forming branch. A birth plateau can therefore resolve
a change in total uptake even if birth mass changes by a rounding unit
in the other direction. Same-side pressure differences at or below
$\sqrt{\epsilon}\max(p_0,p_1)$ and wrong-sign secants supply no new
slope. A discrete switch instead uses distinct pressures even within
that interval. Fit a continuous hinge through the switch chord, using
an interior intersection when a compatible forming slope resolves it.
On a birth-only approach to shutoff, use the derivative of the quadratic
through two forming points and the inactive endpoint. This convex
combination of adjacent secants keeps a flat forming plateau from
erasing the observed switch and tends to the local slope as the
forming pressure increment shrinks.
If a new dry sample disproves the estimated onset, move the onset to
that observation and halve the return slope once. A reversal alone
does not imply another miss.

Fresh height schedules can differ across a switch. Keep the volume
endpoints across those choices and discard the fit when a retained
schedule is repartitioned. The envelope changes only pressure guesses.

For both source terms integrate the mass compliance against the segment's
specific volume $v_r(p)=V_r(p)/M_r$, splitting at any birth switch.
For an empty ideal-gas segment use the receiving bubble mass. If the
whole family vanishes its last observed temperature and tension can
supply that calculation without retaining any stock. For one occupied
node the volume integral divided by its anchor volume is
$3B\log y-(L/2)(1-y^{-2})$. Only transferred mass enters the source observations.
Compression of the existing stock belongs to $Q_{\rm inv}$.

### Inner pressure prediction

Start with the ordinary pressure solve at $Q'(0)/\Delta t$. Keep its
pressure when no rank crosses a hinge and the local nonlinear remainder
divided by trial cell volume is at most one sixty-fourth of the volume
tolerance. Otherwise at iterate $x$ update only the packed diagonal
and the shift of the original RHS, including the grounded row,

$$
(L_{\rm face}+\operatorname{diag}(Q'(x)/\Delta t))x_{\rm next}
=b+[Q'(x)x-Q(x)]/\Delta t .
$$

Store the face-only diagonal before adding storage. Rebuild each
diagonal from that frozen value, including the deferred cap solve.
Reuse the graph and invalidate numeric setup on each change.

On the nonlinear path, start at zero and use 99% of the globally
limiting step when the first solve leaves an open pressure interval.
Backtrack against the largest scaled volume defect over the last four
accepted iterates, initially the defect at zero. On later trials a
blocked row can use the nearest interior tangent continued affinely
for the merit calculation. Evaluate the EOS only inside its interval.
Only an unprojected full solve can finish. Require a resolved Taylor
remainder and smooth update. Adjacent representable pressures can
straddle a kink even at a resolved root.

Limit the nonlinear iteration to 20 linear solves (eight for exact
affine verification). Failure returns to the original linear solve
and its ordinary recovery checks, discarding its stale cap sensitivity.
Successful recovery uses the integrated secant. The carrier
roundoff check also accounts for compression along the traversed
branches. Warm transfers carry history only within this preview.
Cold restaging, pressure rejection and rollback discard it. The
physical inventories, acceptance checks, budgets and v14 archive are
unchanged.

A move after a held height starts a fresh partition. If a forming
sample just refined a retained partition, a full pressure rise can
switch births off on the fresh partition and reverse the next projection.
On such an unconverged screened move, seed the cell at the midpoint of
the sampled liquid pressure and the higher projected pressure. Apply
this once per cell to the mechanical pressure and all phase pressures,
before adding the cap response. Falling pressure, first correctors and
unchanged partitions keep the ordinary projection. The move decision
and all physical checks use the undamped values.

### Height response of a screened column

For full-height motion with active screening, use the pressure operator
$H$ with the final active-branch tangent of the projection. Write $w$
for the normalized cell volumes and $c$ for the cap area fractions
accumulated by owner cell. The frozen
response to replacing a distributed volume defect with a cap sweep solves

$$
Hq+c f=w,\qquad c^T q=0.
$$

When only the gauge cell carries cap area, the datum gives zero pressure
increment in that cell. The grounded gauge response has zero multiplier
and the cap right-hand side vanishes off the gauge row. In this case only
the target and volume columns are needed. The original gauge row still
determines the volume defect and the cap fraction. All ranks agree on
the support of the cap weights, including ranks without owned cells.

For a cap spanning several cells, an additional grounded right-hand
side $c$ uses the same border as $w$.
Test the change in this equation at the final pressure tangent. If it
exceeds the linear tolerance on the volume weights, refresh the
sensitivity only when proposing a height move. There is one shortcut for
a frozen height guess on an unforced first corrector that passes in
one pressure solve. This requires round-to-nearest on every rank.
If a provisional move could be deferred, refresh the endpoint tangent
before deciding whether to hold the height. The shortcut applies only
when the decision to move is already fixed. The sensitivity-only solve
masks the zero continuity column and retains the residual policies of
the remaining one or three columns.
Test the combined pressure increment at both the ideal screened rate
and the rate implied by the represented elevation and vessel area.
Check both fused and separately rounded pressure updates. In each cell
the pressure must lie strictly within its interval, stay
on the original source branch and have an integrated compression error
relative to cell volume within both the pressure predictor and linear
tolerances. If every rank passes, use this frozen proposal directly.
This checks the proposed increment only. A clipped or unrepresentable
move, ambiguous height rounding, measured volume update, nonlinear
refinement or failed check keeps the tangent refresh. Both paths retain
the original projection, the geometry and datum adjustment and all
acceptance tests after restaging.
The resulting fraction $f$ gives $\Delta h=f r/A$. Transfer the pressure
guess using $q/f$ times the actual cap volume rate change, so a bounded
or rounded elevation uses the corresponding pressure increment. The
physical projection still uses the original distributed defect. If the
additional column fails to converge, repeat the original solve without
it. A missing or unusable response falls back to the uniform-column
estimate. These guesses are discarded on pressure-domain rejection.

For the uniform-column estimate, let $C$ be the sum of
the linearized cell volume susceptibilities in m³/Pa, $M$ the accepted
mass and $A$ the cap area. Define

$$
k=\frac{\sqrt{MC}}{A\Delta t},\qquad
\Delta h=\frac{r}{A}\frac{\tanh k}{k}.
$$

For a uniform column, $k$ is the depth divided by the distance a pressure
disturbance travels in one time step. Eliminating velocity from the
linearized backward Euler momentum and storage equations gives a
pressure mode proportional to $\cosh(kx)$ at fractional height $x$.
Zero bottom velocity and the prescribed cap velocity give the volume
response $-A k\coth(k)\,\Delta h$. Its inverse tends to the area update
as $k$ tends to zero. All ranks use the same reduced mass and compliance.
Keep this estimate across gas appearance and disappearance. A rejected
pressure projection clears the response history before the height retry.
These guesses belong only to the current preview and add no archive state.

When the discrete response is unavailable, the uniform-column estimate can leave a
sequence of smaller defects on the same side of zero. An extension of
the screened step is eligible only after a warm transfer and two
provisional screened projections with positive compliance. At least one
phase must have a positive birth receipt and positive net gas mass source
in the same cell. Across all cells and intervening correctors, gas
occupancy, that birth condition and the sign of each gas mass source
must be unchanged. A cold start or a converged inner solve breaks the
sequence. The two total compliances must be within a factor of two.

For successive heights $h_0,h_1$ and provisional defects $r_0,r_1$
of the same sign with $|r_1|<|r_0|$, the secant increment is
$(h_1-h_0)r_1/(r_0-r_1)$. Use it only if finite and aligned with the
screened step. The increment can grow to at most twice the screened
magnitude and cannot exceed $|r_1|/A$. Otherwise keep the screened
step. The existing representability fallback, motion bounds, shared
evaluation budget and final physical checks still apply.

### First height after an accepted interval

Both initialization policies extrapolate the cap position from the accepted
planar motion frame. For a preceding interval of duration $\Delta t_n>0$,
the first target is

$$
h^{(0)}=h_n+\Delta t_{n+1}\frac{h_n-h_{n-1}}{\Delta t_n}.
$$

Every upper face undergoes the same normal displacement. The ratio is
therefore the area-weighted cap speed, with no partition-dependent sum.
The motion frame already stores both elevations and the duration in the
checkpoint and v14 archive. The initial stationary frame and a zero
displacement reproduce $h_n$ exactly. An extrapolation beyond a search
limit uses an interior point between that limit and $h_n$. The vessel,
deformation start and maximum displacement still bound the search
relative to the accepted elevation.

This avoids imposing a sudden stop on the first pressure projection when
the time step decreases. The predicted elevation determines trial geometry
and its certified sweep only. The first flow solve still starts from the
accepted state, with no extrapolation of inventories or pressure.

### Provisional pressure outside the EOS domain

During a rapid change in expansion rate a volume-based height proposal
can overshoot even when a feasible root exists. Before a projected
pressure becomes a donor input, the owners check it against the carrier
pressure domains of occupied phases. Ranks agree on any violation in the
flux-change reduction. The solver discards the trial and restores the
accepted frame before the next attempt. The retry bisects toward the last feasible height sample if one exists.
This sample is a completed solve in nested mode or a valid projection in
coupled mode.
If the first height attempt exceeds the domain, its pre-projection volume
defect can supply one new geometric estimate. A rejected target contributes
no root sample, warm seed or receiver credit.

Every attempt consumes a height iteration. A retry without representable
progress or with an exhausted budget fails. Provider errors, failed linear
solves and other EOS errors still propagate. A failed rollback also prevents retry. All pressure, occupancy,
continuity and conservation checks apply to the new trial.

### Initial guesses at successive heights

`MixtureVentedSurfaceOptions::warm_start_height_iterations` defaults to
`false` and applies to nested solves. When enabled it transfers a converged
inner solution after conservation checks. Coupled Picard always transfers
the most recent admissible projection, even before inner convergence.
The first height of either policy starts from accepted flow fields.
All ranks agree on admission before changing the initial iterate. An
incompatible guess leaves the cold initialization intact. A rejected
projection consumes the seed, so the retry starts cold. Timed previews
report the decision in `warm_started`.

The old density and velocity, species, moments, internal energy and work
volumes come from the original accepted state. During one height search
the controller can reuse the accepted material volumes and caloric scales
from its first EOS sample. Reuse requires round-to-nearest throughout the
observed phase samples and on entry to the next frame. On SSE systems
the solver also checks the lane rounding mode and disables reuse when
inputs or results flush to zero. Each frame gets its own copy of the
accepted pressure seeds for capillary recovery.
Only the working fields and the thermodynamic guess are seeded. The final
recovered temperature carries its own Kelvin resolution. With turbulence enabled, a coupled move
also seeds the [lagged cell conductivity](low_mach_turbulence.md#common-temperature-eddy-thermal-conductivity-and-interior-fourier-path).
The turbulence equations still advance from accepted fields and the face
conductances use the new geometry. Source evaluation uses the newly
transported composition and stocks. Each height constructs a new provider,
receipt, convergence history, heat comparison and participant trial.
Nested solves have independent corrector budgets per height. Coupled solves share one budget.

On interior faces, let $S$ and $S'$ be the old and new **trial** oriented
area vectors, $\bar u$ the mean projected velocity of the two adjacent
cells, $w,w'$ the corresponding certified swept rates, and $\phi$ the
previous projected absolute rate. Use
$\phi'=w'+(\phi-w)+\bar u\cdot(S'-S)$ as the starting absolute rate.
This preserves relative co-motion under uniform axial expansion and
retains the integrated pressure correction when a sloping face rotates.
The new geometry supplies all exterior sweep rates and the mesh flux
subtracted in transport. The pressure equation continues to use absolute
flux. The top gauge is anchored on every corrector.

For full-height affine motion, the solver also predicts velocity and
pressure. Outside the pressure-sensitive update, when the last two
eligible heights enclose the proposed height,
linearly interpolate their projected velocities and mechanical pressures.
Map each face rate to the target geometry before interpolation. Only
kinematic quantities are retained from the older sample. In particular,
the most recent recovered temperature and its resolution stay together
even when phase occupancy changed.

Otherwise let $x$ be the fractional axial position from bottom to cap,
$\Delta h$ the change between trial heights, $M$ the accepted mass and
$A$ the cap area. A uniform stretching column has an incremental axial
velocity $x\Delta h/\Delta t$. Integrating the corresponding backward
Euler acceleration with the mean density gives the pressure increment

$$
\Delta\pi=\frac{M\Delta h}{2A\Delta t^2}
  \left(\langle x^2\rangle_{\mathrm{cap}}-x^2\right).
$$

During the pressure-sensitive update, use the discrete cap response
above when available. For its uniform-column fallback,
replace $x^2/2$ in both terms by
$(\cosh(kx)-1)/(k\sinh k)$. This gives the same quadratic profile
in the incompressible limit.

The cap average uses the adjacent cell centers weighted by cap face area.
The predictor removes the hydrostatic top offset with the new volumes
and shifts source pressures by the mechanical increment. Both transport
and source pressures must remain admissible on every rank. If the
prediction is inadmissible, retain the verified single-height guess.
Partial-height deformation uses that single-height transfer directly.
These estimates change only the initial iterate. They add no momentum,
pressure work or source to the physical balance.

The controller discards all guesses on return or failure. Nested warm
starts bind `warm-height-v2` in v14. Nested cold starts preserve the original
signature. No policy stores guess data in the archive.

### Resolving pressure-sensitive sectional sources on one height

Near the onset of nucleation, the excess dissolved inventory can be a
small difference of two large quantities. A pressure correction that
moves only a few rounding units of liquid volume can still perturb that
difference. Feeding the new pressure **and** the associated carrier
fluxes back through transport can sustain an oscillation in the gas
count, material transfer and reference-shifted energy.

On a screened `CoupledPicard` frame, the solver may finish the thermal
and material iteration at the current pressure and absolute carrier
flux inputs. The projection must first satisfy both of these bounds
on all ranks, with binary64 epsilon $\epsilon$, trial cell volume $V$,
and the same nonnegative volume susceptibility $\chi$ used by the
pressure equation.

$$
\max_c \frac{\chi_c |p_c^{\mathrm{projected}}-p_c^{\mathrm{input}}|}{V_c}
\le 64\epsilon,\qquad
\max_f \frac{\Delta t\,|\phi_f^{\mathrm{projected}}-\phi_f^{\mathrm{input}}|}
{\min_{c\text{ adjacent to }f} V_c}\le 64\epsilon .
$$

This roundoff test controls the next guess only. Both the compatible
and physical flow checks, the surface volume, level and rate tests,
transport, shape, thermal, viscous and Fourier checks must already
pass. The relative thermal change must also lie below
$\sqrt{\epsilon\tau_T}$. Entry requires a finite signed-source comparison
and an EQMOM gross winner with relative change at most $\sqrt{\tau_s}$.
These geometric means restrict entry to small updates. A resolved
switch from zero to a nonzero event still forces a full update.

Every subsequent evaluation starts transport from the accepted stocks.
Temperature, velocity, caloric scales and comparison histories advance.
The source provider, thermal recovery and pressure projection run again
and consume the normal shared budget. Acceptance requires the unchanged
signed-source and gross-event comparisons against the preceding actual
packets, all ordinary gates, and fresh certification of the carrier
bounds. A failed carrier confirmation requires a full update or restage
before acceptance, even when only viscous convergence failed. The
accepted result uses the fresh projection. The fixed inputs never cross
a geometry change or enter a restart archive.

### Viscous convergence on a composite

A small change in the projected flux can still alter the last digits of
the transported species and energy enough to reverse a weak heat packet.
On a skew vented composite with sectional EQMOM and grouped carrier
transport, a failing signed heat check after physical convergence enables
transport refinement for the remaining correctors at that elevation.
Every rank uses the same global Fourier residual, including ranks without
cells. The gross-event maximum has no bearing on this decision.

For each active species or energy column whose relative local balance
defect exceeds binary64 epsilon, the solver requests one conservative
upwind sweep if the column has a remaining iteration and has not already
been refined. The existing componentwise balance and stored-matrix
residual checks apply again. The solver recomputes the heat and compares
it with the previous packet. The refinement changes neither the heat
comparison threshold nor the configured iteration budgets. A new height
starts with the ordinary transport solve.

A provisional elevation can satisfy the compatible material balance while
its global volume, local occupancy or physical continuity still prevents
commit. In nearly stationary flow, updating the already converged
thermodynamic and flux inputs at this stage can cause EOS roundoff to
dominate the remaining viscous velocity change.

For a skew composite, once every inner material, gross-event and thermal
gate passes, the next corrector may retain those inputs and update the
projected velocity to settle the deferred traction. The caloric scales
stay with their input state. An attached vessel participant restores its
substep baseline and repeats its heat calculation on the same trial
geometry. It must satisfy its temperature residual on each confirmation.
For pressure-conditioned exchange, the new source evaluation supplies
a fresh plan. The pressure closure replays its frozen amounts and
compares the resulting phase energies and the plan against the prior evaluation.
The Kelvin uncertainty attached to a Fourier contact follows its input
temperature. A repeated input retains the same bound. The newly recovered
uncertainty replaces it only when the solver advances the temperature
guess and applies the Fourier correction. With sectional EQMOM the
[final caloric root](low_mach_reacting_flow.md#temperature-resolution-in-the-fourier-comparison)
supplies that resolution even before the first bubble birth. This
comparison must pass before a viscous-only repeat, a nested height
update or acceptance. A coupled height change invalidates the comparison
and starts a fresh sequence on the new frame.
Each repeat consumes the usual corrector and source evaluation budget.
Transport, sources, momentum and pressure projection all run again.

During these repeats the reported source, transport, shape, conditioned
thermal, gross-event and signed Fourier residuals each retain the larger
of the independently converged and repeated comparisons. The same rule
applies to the Fourier operand uncertainty. The gross-event and Fourier
traces record each actual evaluation. A failed
material check resumes normal coupled updates. A height that first passes
the absolute occupancy, volume or physical continuity limits during a
repeat requires a fresh coupled update before it may be accepted. Each
new elevation starts from the original accepted inventory, with optional
[initial guesses](#initial-guesses-at-successive-heights) for the nonlinear iteration.

## 4. Top-Surface Bubble Escape and Conservation Ledgers

### Intact bubbles with internal Laplace pressure

Set `MixtureVentedSurfaceOptions::escape_eqmom = true` and select
`eqmom_escape_policy = EqmomEscapePolicy::IntactBubbles`. Bind the physical
surface-tension law and its temperature derivative in
`LowMachMixtureSolver::Options::eqmom_surface_tension_laws`. Each donor
sample uses the stable gas EOS root

$$
p_b=p_l+2\sigma(T)/r,\qquad V_b=4\pi r^3/3=m/\rho_g(T,p_b).
$$

The phase stores the carrier pressure $p_l$. A kinetic sample law receives $p_b$,
$r$, $V_b$, the signed gas energy $m e_g(T,p_b)$ and the recovered gas
fraction. Occupied continuous supports and unbounded tails retain the
same domain and branch requirements as closed transport. A certificate
cannot make an out-of-domain represented sample admissible.

With supplied phase drift, each bubble in a cell has the same normal
speed. `KineticEuler`, `RealizableLinearSSPRK2` and `TvdMc` therefore
export the same fraction of each size at a given Euler stage. The
[stage volume and donor checks](qbmm_transport_and_coupling.md#intact-escape-during-a-prescribed-planar-step)
use the actual gas volume even when incoming gas originated at a
different pressure. Pressure work on the retained stock still uses
the transported work origin.

An escaping sample carries those gas properties with its count, species,
moments and physical momentum including drift. It stays intact. No
disappearance event, heat credit to liquid or stored $\sigma A$ enters
the escape operation. The pressure-work reference is the carrier on the
retained inventory and the ambient datum for exported enthalpy. The
controller includes the outlet policy in collective agreement and the
v14 configuration. The default retains its original archive identity.
Rebuild downstream C++ consumers for the extended vented options.

### Outward-Only Escape Extraction

- Reuse `LowMachEqmomKineticTransport.cc` and `LowMachEqmomLinearTransport.cc` with `EqmomPlanarContext::escape_faces` set to the certified upper-cap face mask (validated via complete-cap checks).
- Only streams with strictly positive relative normal rate across the moving cap ($\phi_c^{\mathrm{abs}} - w_f + \mathbf{u}_{\mathrm{slip}} \cdot \mathbf{A}_f > 0$, where $\phi_c^{\mathrm{abs}} = w_f$ simplifies this to $\mathbf{u}_{\mathrm{slip}} \cdot \mathbf{A}_f > 0$ at each substep/stage) contribute to the forward cap packet; zero or inward slip produces exact zero escape and zero receiver credit.
- For `RealizableLinearSSPRK2` / `TvdMc`, both RK stages contribute their stage-weighted forward cap packets $h(F^{(1)} + F^{(2)}) / 2$ identically to the standalone escape oracle.
- The EOS-indexed `LowMachMixtureSolver::Diagnostics::eqmom_escape` retains global `EqmomEscapeReceipt` packets for the accepted trial. Each packet includes `count`, `moments`, `species_moles`, `mass_kg`, `internal_energy_J`, `material_volume_m3`, `physical_momentum`, `drift_momentum`, `boundary_pressure_work_J` ($p_h V_{\mathrm{esc}}$), and `exported_enthalpy_J`.
- Flow diagnostics expose a `vented_surface` record with liquid, submerged gas, and mesh volumes, the signed EOS volume residual, top pressure residual, and compatible continuity residual. Coupler diagnostics expose the geometry elevation, height iteration count, `FreeSurfaceDiagnostics`, and cumulative EOS-indexed `receiver` through their own `vented_surface` record. Trial diagnostics describe the staged candidate and accepted diagnostics describe the committed ledgers.

### Exact Open-Cap Conservation Budgets (No Double Counting)

All five physical conservation laws must close to solver tolerances on every accepted vented step:

1. **Mass**: $(M^{n+1} - M^n) - M_{\mathrm{ext}} + M_{\mathrm{esc}} = 0$
2. **Species**: $(n_s^{n+1} - n_s^n) - \Delta n_{s,\mathrm{ext}} + n_{s,\mathrm{esc}} = 0$
3. **Bubble Count & Raw Moments ($M_0..M_4$)**:
   - $(N^{n+1} - N^n) - \Delta N_{\mathrm{src}} + N_{\mathrm{esc}} = 0$
   - $(M_{s,k}^{n+1} - M_{s,k}^n) - \Delta M_{s,k,\mathrm{src}} - \Delta M_{s,k,\mathrm{beta\_red}} + M_{s,k,\mathrm{esc}} = 0$
4. **Internal Energy & Pressure Work (Single Declared Basis)**:
   - Escaped bubbles leave the domain carrying their signed internal energy $U_{\mathrm{esc}}$ and material volume $V_{\mathrm{esc}}$, so pre-work advected cell energy and volume already exclude $(U_{\mathrm{esc}}, V_{\mathrm{esc}})$.
   - Native cell pressure work $W_p = \sum_c -p_c (W_c^{\mathrm{final}} - W_c^{\mathrm{adv}})$ is charged once on the retained material.
   - Exact balance: $(U^{n+1} - U^n) - U_{\mathrm{ext}} - W_p + U_{\mathrm{esc}} = 0$ (supporting negative internal energy under a valid caloric datum).
   - Equivalent exported enthalpy $H_{\mathrm{esc}} = U_{\mathrm{esc}} + p_h V_{\mathrm{esc}}$ is reported diagnostically without double-counting pressure work.
5. **Physical Momentum**:
   - $(\mathbf{P}^{n+1} - \mathbf{P}^n) - \mathbf{J}_{\mathrm{ext}} - \mathbf{J}_{\mathrm{pressure}} - \mathbf{J}_{\mathrm{wall,visc}} + \mathbf{P}_{\mathrm{esc}} = \mathbf{0}$, where $\mathbf{P}_{\mathrm{esc}}$ already includes $\mathbf{D}_{p,\mathrm{esc}}$ (never added twice!).
   - Keep any numerical mesh-volume correction strictly distinct from species, energy, and receiver ledgers.

### Receiver Credit and Atomic Rollback

The gas balance includes dissolved species in the solution and all gas
phases. For each species the controller splits the integrated source in
each owned cell and phase by sign before the global reduction. Positive
amounts increment cumulative generation and negative amounts increment
cumulative consumption by their magnitude. The available source is the
combined phase increment, so these reports cannot resolve opposing
reactions within one phase of one cell. A pure dissolved-to-bubble
transfer contributes equally to the two gross reports. Escape has its
own receipt and contributes to neither source report.

The signed source accumulates independently and drives physical closure.
The rounded gross reports must agree with it within the surface model's
representation bound. All three sums retain compensation across accepted
steps and belong to the same receiver candidate as the family receipts.

- During `preview`, `PlanarFreeSurfaceModel::previewUpdate` and the vent receiver cursor are evaluated purely as immutable candidates; accepted histories, `PlanarFreeSurfaceModel` state, and cumulative vent moles remain untouched.
- During `commit`, the exact committed trial's geometry certificate, flow state, `PlanarFreeSurfaceModel::UpdatePreview`, and vent receiver cursor advance **exactly once** using no-throw publication after collective preflight.
- On any failure (including single-rank failure after receiver preview), all ranks fence and restore accepted geometry, absolute flux, flow state, `PlanarFreeSurfaceModel` state, and receiver cursors cleanly, preserving any earlier valid retained previews.

## 5. Module Decomposition and ABI Hygiene

- Place vented surface/escape orchestration helpers in hidden `SIMPLEFLUID_SOLVERS_LOCAL` translation units under `src/solvers/details/` (e.g., `LowMachVentedSurface.{hh,cc}` and `ReactingVentedSurface.{hh,cc}`) registered in `src/solvers/CMakeLists.txt`.
- Keep `LowMachPressureEquation` / `LowMachPressureDriver` changes focused and strictly additive; avoid bloating public headers or exceeding `simplefluid_elf_export_boundary` symbol ceilings (update `CheckElfExports.cmake` positive allowlist only for explicitly justified public accessors on `ReactingMixtureCoupler::Trial` / `ReactingMixtureCoupler`).

## 6. Verification Gates (Phase 3 Exit Criteria)

All Phase 3 tests run in `build/gcc` (`GCC-Debug`, `SIMPLEFLUID_DEBUG_SYMBOLS=OFF`) with serial, 2-rank MPI, and 4-rank MPI execution (verifying actual rank counts and zero unintended skips).

### New Focused Regression Suite (`testLowMachVentedSurfaceEscape`)

CTest discovers the serial cases individually. `LowMachVentedSurfaceEscape_2procs` runs the full suite. `LowMachVentedSurfaceEscape_4procs` runs the full-ring escape case, collective rejections, and late-failure rollback with separate split-cap and empty-owner decompositions.

1. **Thermal Expansion & Contraction at Fixed Ambient Top Pressure (Serial & MPI-2)**:
   - Heating a liquid column at constant ambient $p_h$ expands the free surface upward ($h^{n+1} > h^n$) while maintaining $p_{\mathrm{abs,top}} = p_h$ and exact mass/energy/pressure-work/volume closure.
   - Cooling contracts the free surface downward ($h^{n+1} < h^n$) at fixed $p_h$.
   - Exercise dense liquid + small gas inventory + small $\Delta t$ to verify no false convergence or $\chi/\Delta t$ stiffness breakdown.
2. **Stationary Stratified Hydrostatic Column (Serial & MPI-2)**:
   - Uniform `body_acceleration` with vented ambient top $p_h$ and stationary walls (both inviscid and nonzero $\mu$ with `PhysicalViscousWalls`): verifies $\mathbf{u} = \mathbf{0}$, $h^{n+1} = h^n$, exact top datum $p_{\mathrm{abs,top}} = p_h$, and exact hydrostatic pressure profile.
3. **Top-Surface Bubble Escape Regimes (`KineticEuler` & `RealizableLinearSSPRK2`/`TvdMc`, Serial & MPI-2)**:
   - Zero slip: exact zero escape and zero vent receiver credit.
   - Inward slip (downward into liquid): exact zero escape and zero vent receiver credit.
   - Outward slip (upward through moving cap): exact count, $M_0..M_4$, species, kg, signed internal energy, material volume, and physical/drift momentum verified against an independently integrated donor packet (including both stages for SSPRK2/TvdMc) and credited exactly once to `PlanarFreeSurfaceModel` / vent receiver on commit.
   - Moving-sweep opposition test: upward/downward cap motion opposing slip verifies relative rate $\phi_c^{\mathrm{abs}} - w_f + \mathbf{u}_{\mathrm{slip}} \cdot \mathbf{A}_f$ without double-using $w_f$ or escaped volume.
   - Active source + escape test: bubble birth/film in liquid feeding upward escape through the moving vented free surface, closing all open-cap conservation ledgers (including with Phase 1 `PhysicalViscousWalls` on sides/bottom and stress-free moving top cap).
   - Full-ring axial kinetic escape (serial and MPI-2/4): independent directional packets on axial interior and cap faces, zero axial-slip transport across the azimuthal seam, and conserved receiver credit.
4. **Collective Geometry & Capability Rejections (Serial & MPI-2/4)**:
   - Partial cap, misnamed cap, wrong-orientation cap, active tension under the default outlet, `NativeImplicit` escaping family, and conflicting prescribed+vented motion all reject collectively without mutating accepted state.
5. **MPI-4 Split-Cap, Zero-Cap-Face Rank, Empty-Owner, & Late-Failure Rollback Oracle**:
   - 4-rank decomposition splitting the upper cap across multiple ranks while at least one rank owns zero cap faces (and one rank is an empty cell owner where feasible, or separate 4-rank empty-owner case).
   - Retain two previews, inject a rank-local failure after receiver preview on the second trial, verify collective rollback restores accepted height, `PlanarFreeSurfaceModel` state, vent receiver inventory, absolute flux, and flow state identically, and verify committing the first preview or retrying matches an uninterrupted control run.
   - Verify in-memory `Checkpoint` capture/restore continues identically across vented height + escape steps.

### Existing Regression & ABI Gates

- Existing regressions (serial & registered MPI): `testLowMachEqmomNativeLoop`, `testLowMachEqmomPlanarALEAndRestart`, `testLowMachEqmomPlanarAlgebraicSlip`, `testLowMachEqmomPlanarCelata2007`, `testLowMachViscousWallALE`, `testLowMachPressureContracts`, `testLowMachPlanarALE`, `testLowMachALEConservation`, `testLowMachMixtureSolver`, `testPlanarFreeSurfaceModel`, `testPlanarFreeSurfaceModelMultiRank`, `testReactingMixtureCoupler`.
- `simplefluid_elf_export_boundary` ABI export audit.
- `.clang-format` on touched files and clean `git --no-optional-locks diff --check`.
