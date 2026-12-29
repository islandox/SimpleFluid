# Conservative Low-Mach Reacting Flow

The `Reacting::LowMachMixtureSolver` framework provides a unified, conservative approach to solving low-Mach, multi-phase reacting flows. It enforces local volume continuity through a mechanical pressure correction while maintaining absolute thermodynamic pressure consistency across phases.

## Core Modeling Principles

- **Phase Ownership:** Each cell maintains independent species moles and internal energy for every declared physical phase. Liquid and dissolved compartments share a single solution phase, while gas phases are handled via EOS providers.
- **Density Definition:** Density is defined fundamentally as the sum of phase masses divided by the control volume ($\sum m_i / V_{cell}$), rather than Boussinesq approximations or void-fraction-based corrections.
- **Pressure-Volume Coupling:** The thermodynamic pressure is determined by total volume closure under specified energy and composition. The mechanical pressure correction enforces volume continuity using a variable-density face coefficient.

## Preview and corrector ownership

[`LowMachMixtureSolver`](../../src/solvers/LowMachMixtureSolver.cc) owns
the accepted state, controller leases, persistent numerical workspaces and
publication. Each request constructs a private
[`LowMachPreview`](../../src/solvers/details/LowMachPreview.cc). Its
source identity belongs to one flow preview. A vented controller takes
one accepted snapshot for its height search. Each height verifies its
generation, revision and time and builds independent trial inventories.
The accepted generation changes only on publication or explicit
invalidation. Creating another preview leaves an earlier compatible
trial committable. All ranks agree on fresh local copies of solver
options and the accepted snapshot before provider metadata exchange or
changes to trial fields. The same failure boundary covers each corrector
snapshot before pressure anchoring and transport. A throwing callback
copy on an empty owner therefore rejects the preview before any source
evaluation.

Each corrector starts from the accepted inventory. `CorrectorHistory` keeps
the previous thermodynamic guess, transport and source comparisons, and
relaxation decisions. `CorrectorState` keeps the current transport fields
and face packets. `MomentumState` is created once the uniform pressure
solve has succeeded.

The momentum driver owns the transport geometry used by both scalar
and grouped carrier assembly. The pressure equation owns the gradient
stencil used for pressure recovery, the predictor and viscous traction.
Each operation borrows the current cache on the same mesh. An
epoch-preserving planar preview keeps the accepted transport metrics
and pressure equation while it builds separate trial geometry. After
rollback every rank must agree on the original mesh identity, layout
and epoch before the solver can restore those validated operators.
Other geometry changes rebuild the numeric geometry. No cache reference
escapes into a retained trial. The pressure driver persists across these changes because
planar motion preserves maps and face indexing. It invalidates the
numerical preconditioner on refresh. The next projection rebuilds the
mobility coefficients and numerical solver factors while reusing
compatible storage and the map-bound MueLu configuration.

The momentum solver retains a two-point graph across correctors for
explicit wall corrections and for the inviscid laminar ALE path.
Reuse requires agreement on map identity and layout. Each component
replaces all coefficients, applies the current counterflow and starts
with an invalidated numeric setup. Only a completed velocity solve
returns the graph to the workspace. Other stencils remain local to a
single momentum advance.

The three components run in a fixed order. Their source callbacks use
owned force rows, and the old velocity already has a synchronized
overlap on the same mesh. Standalone equation calls retain component
agreement, scalar history imports and overlap force access.

Each unbound carrier group can retain its upwind matrix graph and RHS
storage. All interior neighbors occur in this zero-diffusion graph even
when the local rate vanishes or reverses. A change in layout, maps or
group width on any rank discards the cached storage collectively. Each
assembly refreshes all coefficients, old inventories and right-hand sides
and invalidates the previous numeric preconditioner.

Grouped transport reuses the accepted caloric density $m T c_v / V^n$
and its synchronized overlap for the lifetime of the preview. This
requires unchanged old control volumes, layout and maps, as well as
round-to-nearest on entry and after each EOS call. SSE execution also
requires round-to-nearest with gradual underflow and denormal inputs
preserved. A miss on any rank rebuilds the field collectively. Each
corrector still selects donors from its current face rates and uses
its new transported energy.

| Phase | Implementation and ownership |
|---|---|
| Transport | [Material transport](../../src/solvers/details/LowMachPreviewTransport.cc) constructs slip fluxes, transports phase inventories and captures the pre-source receipts. [Carrier transport](../../src/solvers/details/LowMachCarrierTransport.cc) owns grouping, solves and inventory recovery. |
| Sources | [Source evaluation](../../src/solvers/details/LowMachPreviewSources.cc) invokes the configured provider once per corrector, checks receipt identity and applies the returned packets. |
| Uniform pressure | [Pressure closure](../../src/solvers/details/LowMachPressureClosure.cc) intersects phase bounds and reuses frozen inputs for [caloric recovery](../../src/solvers/details/LowMachCaloricRecovery.cc). Only a caloric range error can trigger seed discovery or backtracking. |
| Momentum and projection | [Momentum assembly](../../src/solvers/details/LowMachPreviewMomentum.cc) consumes the transported face packets. [Projection](../../src/solvers/details/LowMachPreviewProjection.cc) enforces continuity and decides whether to accept, retry or report exhaustion. Both use the same [hydrostatic balance](../../src/solvers/details/LowMachHydrostatic.cc). |
| Final checks | The [physical ledger](../../src/solvers/details/LowMachConservation.cc) checks mass, energy, moments, population numbers, species and momentum before the preview retains the candidate. |

On success, the returned `Trial` owns its candidate, receipts and participant
snapshots. The solver remains the authority for commit. Preview and
planar commit staging leave the published density, velocity and absolute
flux intact, including overlap values. A new preview initializes its private
working fields from the accepted state before reading them. A failed
corrector or final check restores accepted turbulence and the vessel
participant's substep baseline when those paths are active. Planar motion
and controller rollback remain with their enclosing transactions.

## Linear solver selection

`LowMachMixtureSolver::Options::linear` controls the pressure projection,
native QBMM transport and turbulence transport. Two optional complete
`LinearSolverOptions` values select the other equations.

| Override | Equations |
|---|---|
| `momentum_linear` | All three momentum components |
| `carrier_transport_linear` | Species, energy and any count-only population on unbound carriers, in scalar and grouped solves |

An unset override inherits `linear`. For a change of algorithm only, copy
`linear` after setting its tolerances, iteration budget and batch policy,
then change the backend and preconditioner on the copy. For example,

```cpp
auto advection = options.linear;
advection.backend = SimpleFluid::LinearSolverBackend::BiCGStab;
advection.preconditioner = SimpleFluid::LinearPreconditioner::ILU0;
options.momentum_linear = advection;
options.carrier_transport_linear = advection;
```

Construction validates the three effective policies and requires agreement
on every rank. Skew composites require nonsymmetric policies for all three
roles. Native QBMM requires zero absolute tolerance for each. The carrier
policy governs both the initial solve and the remaining componentwise
balance and original-matrix residual checks. The scalar final matrix check
uses the relative tolerance. The grouped check also accepts a positive
absolute bound when configured. An algorithm selection never
bypasses a physical gate or permits reuse across changed operator values.
Rebuild C++ consumers after the options layout change.

## Composite axial geometry

The laminar solver accepts closed `MultiRegionMesh` domains
formed from rectilinear and extruded providers. This includes the annular
factory's polygonal prisms, wall hexahedra and swept R-Z transitions.
The coincident angular closure of a swept corner is a paired interior face.
Conforming interfaces and complete planar coarse/fine subdivisions use the
same face operators. For a subdivision, mesh construction verifies convex
tiles, complete coverage without gaps or overlap, and opposing normals.
The fine cell owns each canonical subface. Its neighbor uses the opposite
sign for the same integrated sweep and transport packet. Summing the
subfaces gives the coarse balance without a second area weighting.

Translated periodic interfaces, periodic children, explicit unstructured
providers and buffered or nonaxial composite motion are outside this path.
Native cylindrical children have curved radial faces. Their midpoint
normals and scalar arc areas cannot be used as integrated planar area
vectors for transverse gradients, slip or stress. This composite path
therefore excludes cylindrical child adapters, including rings assembled
from sectors with a coincident angular seam.
Skew composites require the nonsymmetric pressure policy below. The SST
and SAS eddy heat operators retain their separate geometry limits.

Use the exact mutable `MeshHandle` for the controller. Its owned and ghost
maps may follow either contiguous or topology-aware partitioning. Before
constructing numeric caches and again on every restaged frame, the solver
checks positive volumes, finite face metrics, owner orientation and the
adjacent halo. The motion authority checks quality and the cellwise GCL.
The [motion transaction](../guides/geometry_epochs_and_motion.md) retains
the actual old and new volumes and canonical swept rates.

Under axial acceleration, the pressure predictor reconstructs the
interior pressure differences after subtracting the trapezoidal density
head on each center displacement. The same residual drives the face
correction. The stationary-state check groups cells by their actual live
centroid elevations across all partitions. It requires a common pressure
datum within the represented rounding intervals and equal pressure at
each elevation. When a mitered connection skips an intermediate elevation,
only uniform density certifies path-independent head for this shortcut.
All other states retain the full balanced predictor, including resolved
lateral pressure differences.

## Pressure Correction and Continuity

To ensure stability at small time steps in dense mixtures, the mechanical pressure correction accounts for the caloric volume response ($\chi = -dV/dp$ at fixed inventory). This removes explicit pressure-volume feedback instability.

`Reacting::LowMachPressureEquation` freezes the face mobility, material
flux law, integrated target, and EOS susceptibility for each projection.
Typed modes carry the required predictor, anchor, and reference flux fields
for fixed-grid and moving-control-volume requests. Recovery evaluates the
same flux law used for linear assembly. The pressure driver shares one
private material-rate field between prediction and recovery. Each pass
writes every owned face and synchronizes its own overlap. The closure
retains the frozen face laws independently of that storage.

`Reacting::LowMachPressureDriver` assembles fresh scalar rows and solves for
the mechanical pressure increment. Its result reports the linearized and
physical continuity residuals and the thermodynamic pressure increment
needed to preserve absolute pressure when restoring the mechanical gauge.
The outer EOS iteration and final acceptance remain in
`Reacting::LowMachMixtureSolver`.

### Composite pressure response

For a composite interior face, let $d=x_N-x_P$ point from its canonical
owner to its neighbor, $S$ be the owner area vector, and
$a=(S\cdot d)/(d\cdot d)>0$. The carrier response to a pressure increment
$q$ is

$$
\delta\phi_f=-\frac{\Delta t}{\bar\rho_f}
\left[a(q_N-q_P)+(S-a d)\cdot\frac{\nabla q_P+\nabla q_N}{2}\right].
$$

The material law multiplies **both** terms by its frozen carrier fraction.
The absolute swept rate remains prescribed on exterior faces. A sparse
product of the signed face balance and the cached least-squares
reconstruction brings in the complete neighboring gradient rows across
partitions. The driver can retain the reconstruction for an unchanged
cell map, geometry epoch and gradient policy. All ranks agree on a
rebuild before constructing a new channel map or gradient rows. The
face balance still uses the latest mobility and material fractions.
The projected carrier rates are then recomputed from the solved
field and synchronized gradients before the cell residuals are checked.
This includes the caloric diagonal and the vented volume mode.
For orthogonal interior faces the two-point assembly sizes each row from
the retained neighbors and the diagonal after grounding. This also covers
polygonal extrusions with more than seven neighbors. The driver keeps the
completed graph and maps each face incidence to its local entry. A change
of grounding or a cache miss on any rank rebuilds the graph collectively.
Zero-mobility faces retain their slots. Every projection invalidates numeric
preconditioners and rebuilds the coefficients, EOS diagonal and coupling to
the gauge from the current closure.

The corrected matrix can be nonsymmetric. Select GMRES or BiCGStab and
a compatible preconditioner. CG, DIC and symmetric MueLu are rejected on
this path. Grounding a vented projection retains both the eliminated
column and the original continuity row of the gauge cell. They generally
differ on a skew grid. The cap-area datum and the original continuity row
determine the uniform volume mode and gauge correction together.

Each caloric corrector adds the vessel-wall and interior turbulent Fourier heat
to the advected per-phase energy target. A whole-plan caloric-pressure
certificate receives that same target when recovery needs to discover a
feasible seed pressure.

- **Pressure Matrix:** The pressure system incorporates $\chi/dt$ to provide numerical stability.
- **Accuracy Gates:** The system uses normalized RHS true-residual checks. Pressure Krylov solvers are subject to absolute physical residuals rather than arbitrary RHS-relative thresholds, ensuring that roundoff in tiny fluxes does not drive unnecessary iterations.
- **Continuity Requirements:** Final flow acceptance is subject to nonlinear EOS occupancy and physical continuity residuals.

## Composite molecular heat transport

The canonical owner calls `MixtureFourierLaw` once per active interior
contact. The supplied $G$ in W/K uses the center separation $|d|$. With
the pressure decomposition above, $k_f=G|d|/|S|$ and the signed heat in J
from the owner to its neighbor is

$$
Q_f=\Delta t\,k_f\left[a(T_P-T_N)
-(S-a d)\cdot\frac{\nabla T_P+\nabla T_N}{2}\right].
$$

Each adjacent cell reconstructs its own least-squares contribution using
only positive conducting contacts at the current geometry epoch. All ranks
agree on this reconstruction before constructing the halo imports, including
ranks with no local cells. A zero contact insulates the pair. An absent phase
cannot conduct or contribute a temperature sample. The owner combines both
contributions and their signed temperature resolution bounds. Both cells
book the same packet with opposite signs, including at partition cuts.

The thermal corrector uses the positive conductance $k_f a$ for its
implicit matrix. It freezes the gradient contribution during that solve.
The next evaluation recomputes the full packet and must meet the
energy, temperature, signed heat and gross-event gates. Prescribed species
diffusion contacts remain separate from the molecular heat law.

For a sectional family with active surface tension, the face sample
retains the carrier pressure and reports the sum of physical bubble
volumes and the family mass divided by that volume. The equilibrium
Fourier predictor uses the fixed-carrier-pressure derivative of
$U_g+p_l V_g$ computed over the transported moments. This includes the
temperature derivative of surface tension, even for a liquid contact.
Each occupied family constrains the common temperature to its EOS and
surface-tension intervals. Unpaired diffusion of sectional gas is excluded.

### Temperature resolution in the Fourier comparison

Each ordered Fourier stage compares the signed heat packets on each
canonical face between consecutive correctors on the same geometry.
For a face with owner and neighbour temperatures $T_o$ and $T_n$ in
kelvins, the scale $S_f$ is an energy in joules. With
$\tau_T =$ `LowMachMixtureSolver::Options::thermal_relative_tolerance`,
the face residual at evaluation $k$ is

$$
S_f^k = G_f^k\,\Delta t\,\max(|T_o^k|, |T_n^k|), \qquad
r_f^k = \frac{\operatorname{gap}(I_f^k,I_f^{k-1})}
{\tau_T\,\max(S_f^k,S_f^{k-1})}.
$$

$I_f$ is the signed heat interval with the directional operand bounds
described below. Overlapping intervals give a zero residual. An
isothermal conducting face retains its full temperature scale even
when heat changes sign. The canonical owner uses the supplied $G_f$
before splitting the implicit and tangential parts on a skew mesh.
When conductance switches on or off, the conducting evaluation supplies
the scale. Two insulating evaluations transfer zero heat. The witness
stores $S$ as `scale` times $2^{\text{scale_exponent}}$ so an extreme
reference product can be compared without overflowing or underflowing.

The raw gross receipt retains both directional heat totals. Each total
must exactly match the signed face records for that cell. Only those
validated channel pairs are excluded from `maximum_event_residual`.
Diffusion in the same stage, chemistry, population events and pool
conversion still use the source tolerance. Native sectional sources
can supply [mass-based references for directional gross events](low_mach_eqmom_integration.md#resolution-of-directional-gross-events).
The total source energy and
pressure-conditioned replay checks still include the applied heat.

Acceptance requires both the global gross-event maximum and the independent
`maximum_fourier_residual` to be at most one. The latter is absent when no
Fourier stage is configured. A configured stage without contacts has a
zero residual after a pair of evaluations. Its witness is absent.
`gross_residual_evaluations` and `fourier_residual_evaluations` expose
separate winning operands on every rank, including empty owners. Each trace
starts without a previous operand and records the projected flux change.
`SourceCorrectorExhausted` retains both traces on rejection. Vessel and
turbulent thermal closures keep their own convergence checks.

With native sectional EQMOM, the final common-temperature energy solve
supplies the temperature even for an empty bubble family. At fixed carrier
pressure let $R$ be the measured final energy residual, $C_R=\partial R/\partial T$
its positive slope, and $B$ the sum of the magnitudes of the final and
advected internal energies, net external replay energy and both $pV$ terms.
The local first-order temperature resolution in kelvins is

$$
r_T = \min(\epsilon T, |R|/C_R) + \min(\epsilon T, (\epsilon/2)B/C_R).
$$

The second term accounts for binary64 rounding of the energy operands.
The sensible scale caps both terms to prevent large formation references
from hiding resolved changes in contact heat. Only the final replay
supplies this estimate, including when
an earlier pressure-conditioned stage prepared its energy target.
Absent phases have zero radius.

The implicit Fourier update carries the direct local response of this
radius through the same heat capacity, step fraction and diagonal used
for the temperature increment. Each signed two-point and least-squares
term propagates the resulting radii together with the directional half
spacings of its temperature operands. This affects only the comparison.
The complete signed packet still enters the two energy balances.

## Physical Wall Momentum

`Options::wall_momentum` selects the default `LegacyInviscidSlip` or
`PhysicalViscousWalls` on orthogonal native grids and admitted affine-Z composites. The physical policy requires
a named condition on each exterior patch and supports nonnegative mixture
viscosity during prescribed closed planar motion. It uses componentwise
implicit diffusion and a conservative lagged cross-stress by default.
`ViscousStressForm::LaplacianOnly` selects componentwise diffusion alone.
On skew composites, both stress forms include the current iterate's
tangential correction. A single owner-oriented traction supplies the
momentum force and wall ledger. The corrected traction defect and
velocity change must both converge.
Stationary no-slip sidewalls retain zero material velocity during axial mesh
stretching. Moving no-slip caps use the certified swept normal velocity and
retain the pressure law $\phi_c^{\mathrm{abs}} = w_f$.

The flow reports `Diagnostics::wall_viscous_impulse` in kg m/s and
`moving_wall_viscous_work_J` in J. The momentum acceptance residual debits
the wall impulse separately from pressure and external forcing. Viscous work
is a mechanical diagnostic and the EOS energy ledger retains its existing
pressure-work term. See the [viscous wall and planar ALE contract](low_mach_viscous_wall_ale.md).

## Vented Planar Surface

`ReactingMixtureOptions::vented_surface` binds a constant-area vessel and
ambient pressure to the reacting controller. Each trial fixes the uniform
pressure at ambient and anchors the mechanical datum with the top-cell
hydrostatic half-cell offset. The pressure solve retains the caloric diagonal
and exposes the trial-wide volume defect to the elevation iteration. The
accepted height satisfies EOS occupancy, continuity, and the vessel model's
level closure.

The carrier follows the swept cap. `MovingFreeSurfaceCap` imposes that
normal velocity with zero tangential viscous traction. Explicit sectional
families can carry bubbles outward through the cap. Active surface tension
requires the [intact outlet](low_mach_vented_surface_escape.md#intact-bubbles-with-internal-laplace-pressure). The flow
accounts for escaped internal energy and physical momentum in its open-domain
budgets. The controller credits the vent receiver on commit, and an
in-memory checkpoint captures the receiver with the accepted flow and
geometry. See the [vented surface contract](low_mach_vented_surface_escape.md).

## Vessel Wall Thermal Coupling

`ReactingMixtureOptions::vessel_thermal` attaches an external
`ThermalStepParticipant` with an occupied `PhaseRole::BulkLiquid` recipient
phase under `PhaseThermalMode::Equilibrium` across fixed grids, prescribed
planar ALE, and vented free-surface planar ALE. Each preview invokes
`begin_substep` once, evaluates `preview_trial` on synchronized temperature
guesses starting from that substep baseline, applies $-Q_f = -\Delta t A_f^{\mathrm{trial}} q_f$
with an immutable face receipt (`VesselThermalReceipt`), verifies
`residual(recovered_temperature) <= 1`, restores accepted state on exit, and
validates/commits the chosen retained trial once on `commit()`. See the
[vessel wall thermal contract](low_mach_vessel_thermal.md).

## Mixture Turbulence (SST and SST-SAS)

`Reacting::LowMachMixtureOptions::turbulence` defaults to `TurbulenceModelType::Laminar`
with zero field, linear-solver, or per-step overhead. Opting into
`SSTKOmega` or `SSTKOmegaSAS` couples lagged-by-one-accepted-step eddy viscosity
$\mu_t = \rho\nu_t$, isotropic Reynolds stress $-\nabla(\frac{2}{3}\rho k)$, and
common-temperature interior eddy conductivity $k_t = \mu_t c_{p,\mathrm{mix}} / \mathrm{Pr}_t$
across fixed, prescribed planar ALE, and vented planar ALE grids under
`SharedCarrier` / zero-drift EQMOM, solid-wall Poisson wall-distance caching,
and post-convergence conservative $(\rho k, \rho \omega)$ transport with atomic
multi-preview rollback. See the
[mixture turbulence contract](low_mach_turbulence.md).

## Conservative Transport Consistency

Transport is performed componentwise to ensure mass and inventory conservation.

For an ordinary upwind material-volume flux, all outgoing faces of a
donor use the same transported species concentrations and the same
pressure and temperature guess. Each rank evaluates that donor's EOS
on first use within the phase sweep. The EOS density expires with the
sweep. For unbound phases, the transported mass density remains available
to the same corrector's momentum assembly. It uses the pre-source species
even if the source callback subsequently changes the inventory.
Each face still computes its own signed flux, including
the direct product when the material fraction is too small to resolve.
Capillary transport retains its separate volume recovery.

- **Upwind Transport:** Uses backward Euler and first-order upwind schemes, ensuring monotonicity and preventing negative species/count values in the presence of tiny physical arrivals.
- **Consistency Checks:** Before accepting transported values, the system performs a local extensive balance check. If a cell fails local inventory balance due to numerical roundoff or flux misalignment, a synchronized upwind sweep is performed to restore consistency within the allocated iteration budget.
- **Drift Handling:** For multi-phase flows with prescribed slip/drift, physical momentum ($P = M \cdot u + \sum m_k w_k$) is accounted for explicitly, removing drift impulses from the velocity equation and restoring them into the physical ledger to maintain conservation.
  The solver records each directional face packet. It constructs the
  counterflow field and the three-component drift field independently
  when any rank has a nonzero contribution. Escaping gas at the vent
  contributes its separate donor impulse. Equal opposing streams can
  require both fields even when the net mass flux is zero.

### EQMOM restart and migration

- **Archive Validation:** EQMOM v13 binds canonical schema revision 2, provider and transport identities, partition metadata, and the accepted geometry frame. Compact rows store raw shape values and both omission indices for multi-segment families (inferring zero indices for single segments); collective preflight rejects v12 archives, malformed rows or tags, mismatched providers or absorbing cap, and incompatible geometry before mutating receiver state.
- **Schema Migration:** Discrete QBMM migration first certifies legacy mass-coordinate moments, converts each certified pivot to physical kg before applying the receiving segment coordinate, preserves native species and energy with thermodynamic state certification, and requires rebuilding downstream C++ consumers against revision-2 aggregate layouts.

### Native sectional EQMOM

`Options::eqmom_families` binds sectional families to dispersed gas phases.
The phase moles, internal energy, and number remain authoritative. Each bound
cell adds one compact shape and derived drift momentum. `Options::eqmom_model`
selects implicit, kinetic, or linear SSPRK2 transport. Native momentum and
pressure consume the same material packets that updated the phase stocks.

In a sectional run, `ReactionEnvironment::gasVolume` sums all occupied
gas phases in cubic metres at the current thermal guess. Sectional
families use the transported count, compact shape and moles at the
individual internal pressures. Rates and heating specified per gas
volume therefore respond to both bubble escape and the Laplace shift.
The transported work volume remains the reference for pressure work.

`ReactingMixtureOptions::eqmom_population` evaluates constructive events
during each source corrector. Pressure probes use the retained individual
allocations and their thermodynamic replay to recover common temperature,
occupied volume, pressure susceptibility, and work. The coupled native state
supports in-memory checkpoints and collective rejection of discrete portable
restart archives. See the [native sectional EQMOM contract](low_mach_eqmom_integration.md).

## Coupled Multiphysics Qualification and v14 Restart

`ReactingMixtureCoupler::serialize_coupled_restart()` and
`ReactingMixtureCoupler::restore_coupled_restart()` provide a partition-checked,
dual-checksummed v14 portable restart envelope spanning ordinary, QBMM, and
sectional EQMOM configurations together with `PhysicalViscousWalls`, planar or
vented ALE (`PlanarFreeSurfaceModel` and cumulative `Receiver`), external
`VesselThermal` (`VesselThermalPortableSerializer`), and `SSTKOmega` /
`SSTKOmegaSAS` turbulence. Standalone EQMOM v13 and discrete QBMM v1–v12
retain their own wire formats. The coupled format supports an image immediately
after initialization, binds opaque physical providers by declared identity,
and carries the accepted volume and swept-rate frame for each planar interval.
When the controller owns a vessel or vented surface, or the solver uses
turbulence, the coupled restart API owns portable persistence. See the
[coupled qualification and restart contract](low_mach_coupled_qualification_and_restart.md).

## Reacting-Flow Coupling

Every retained preview carries a unique nonzero selection ID. Fixed-grid
commit requires collective agreement on that ID before staging an attached
participant. Fixed-grid checkpoint restore requires agreement on the saved
generation, time, revision, and thermodynamic pressure.

The [reacting controller](../../src/solvers/details/ReactingMixtureController.cc)
retains shared ownership of the flow solver. It validates the phase and
provider bindings, agrees on the configuration across ranks, and constructs
the face and motion stages before acquiring the exclusive controller lease.

Each [preview](../../src/solvers/details/ReactingMixtureTransactions.cc)
owns its source receipt and any retained substep schedules. The
[source engine](../../src/solvers/details/ReactingMixtureSources.cc) evaluates
chemistry on transported stock, composes the configured population and
interphase events, and validates face receipts. A corrector can update its
own source receipt without changing a previously returned trial. Commit
checks the selected trial and publishes the prepared participant states
after flow acceptance. Checkpoint replay uses saved inventories and
diagnostics without invoking the source laws again.

For detailed information on these components, see:
- **Chemical Species Ownership:** [reacting_species_contract.md](reacting_species_contract.md)
- **Thermodynamic Coupling:** [reacting_interphase_thermal.md](reacting_interphase_thermal.md)
- **Vessel Wall Heat Transfer:** [low_mach_vessel_thermal.md](low_mach_vessel_thermal.md)
- **Mixture Turbulence (SST / SST-SAS):** [low_mach_turbulence.md](low_mach_turbulence.md)
- **Coupled Qualification and v14 Restart:** [low_mach_coupled_qualification_and_restart.md](low_mach_coupled_qualification_and_restart.md)
- **External Host API:** [external_host_reacting_flow.md](external_host_reacting_flow.md)
- **QBMM and EQMOM Integration:** [qbmm_kernel.md](qbmm_kernel.md), [qbmm_transport_and_coupling.md](qbmm_transport_and_coupling.md), and [qbmm_restart_and_reporting.md](qbmm_restart_and_reporting.md)
