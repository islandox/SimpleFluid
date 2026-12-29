# Native Low-Mach Sectional EQMOM Integration Contract (Phase 2)

This document specifies the Phase 2 architectural contract for formally integrating sectional EQMOM transport, constructive population sources, and pressure-conditioned capillary thermal replay into the closed `SimpleFluid::Reacting::LowMachMixtureSolver` and `SimpleFluid::Reacting::ReactingMixtureCoupler` main timestep loop.

It builds on Phase 1 ([low_mach_viscous_wall_ale.md](low_mach_viscous_wall_ale.md)) and precedes Phase 3 (vented free surface and top-surface bubble escape), Phase 4 (`ThermalStepParticipant` / `VesselThermal`), Phase 5 (on-demand variable-density SST / SST-SAS), and Phase 6 (combined qualification and coupled v14 restart).

## 1. Scope and Explicit Non-Goals

### In Scope (Phase 2)

- Native dispersed-phase binding for one or more fixed-composition sectional EQMOM families (`EqmomPopulationSchema`) inside `LowMachMixtureSolver::Options`, mutually exclusive with discrete `qbmm_families` on the same phase while keeping discrete QBMM and count-only `LowMachPopulationSource` paths untouched and independently valid.
- Single-authority cell state: sectional EQMOM borrows native phase `moles`, `internal_energy`, and `phase_numbers` on `LowMachMixtureSolver::CellState`, adding only compact sectional shape (`EqmomCompactShapeState`) and derived kinetic closure/work metadata.
- Formal main-loop integration of all three existing closed-domain EQMOM transport integrators on fixed orthogonal meshes and closed prescribed planar ALE (compatible with both `LegacyInviscidSlip` and Phase 1's `PhysicalViscousWalls`):
  1. `NativeImplicit` (`SharedCarrier` and `SuppliedPhaseSlip`)
  2. `KineticEuler` (sample-dependent `EqmomSlipSample` law or supplied cell drift, synchronized CFL substeps, directional packets, counterflow symmetric rate, endpoint drift momentum, and frozen pressure-linearization coefficients)
  3. `RealizableLinearSSPRK2` (`RealizabilityOnly` and `TvdMc`, `SharedCarrier` and `SuppliedPhaseSlip`, stage-interpolated planar geometry, whole-packet returns, and frozen pressure-linearization coefficients)
- Constructive sectional EQMOM source integration through `ReactingMixtureCoupler` (`EqmomEventBatch`, `advance_eqmom_population`, and chronological step doubling `advance_eqmom_population_substepped`), covering atomic and continuous Beta births, characteristic growth, continuous implicit film with `Dissolved` counterpart and lower-outlet returns, coalescence, breakup, disappearance, per-step corrector schedule retention, and opt-in recovery-only `EqmomBetaReductionPolicy`.
- Pressure-conditioned caloric and capillary thermal replay (`evaluate_eqmom_thermal_replay`) wired into `LowMachMixtureSolver`'s pressure-root and equilibrium temperature loop (both zero surface tension and active capillarity on `MechanicalGasInternalEnergy` basis).
- Exact closed-domain conservation budgets across all ranks (including empty cell owners): species moles, physical mass kg, bubble count, every native segment channel (accounting explicitly for any accepted beta-reduction projection changes on $M_2..M_4$), internal energy + pressure work, and physical momentum + wall viscous impulse.
- Atomic `preview` / `commit` / rollback and in-memory `Checkpoint` consistency (including multi-preview retention where an earlier retained trial can be committed after a later trial fails on one rank).

### Explicitly Deferred (Gated Until Later Phases)

- Open surfaces and intact bubble escape are covered by the [vented controller](low_mach_vented_surface_escape.md) and [standalone planar API](qbmm_transport_and_coupling.md#intact-escape-during-a-prescribed-planar-step).
- `ThermalStepParticipant` / `VesselThermal` exterior wall heat exchange (Phase 4).
- Turbulence models SST / SST-SAS (Phase 5).
- Coupled v14 portable restart envelope (Phase 6; standalone EQMOM v13 restart and discrete QBMM restart must remain unchanged and pass all existing tests; attempting legacy discrete QBMM portable serialization on a solver with bound sectional EQMOM families must reject collectively rather than writing a malformed archive).
- `BulkGas` pool runtime conversion on sectional EQMOM phases (remains gated until qualified).

## 2. Native Phase Binding and State Representation

### `LowMachMixtureSolver::Options`

Add concise, opt-in sectional EQMOM configuration on `LowMachMixtureSolver::Options`:

- `eqmom_families`: EOS-indexed vector of `std::shared_ptr<const EqmomPopulationSchema>` (empty disables sectional EQMOM; nonnull entries bind that `PhaseRole::DispersedGas` phase).
- `eqmom_model`: value-semantic transport and source/reduction options:
  - `scheme` (`EqmomTransportScheme`: `NativeImplicit`, `KineticEuler`, `RealizableLinearSSPRK2`, `TvdMc`)
  - `use_supplied_drift` (bool; applies to `NativeImplicit`, `RealizableLinearSSPRK2`/`TvdMc`, or drift-only `KineticEuler`)
  - `kinetic_cfl` (default `0.9`), `linear_cfl` (default `0.5`), `maximum_substeps` (default `4096`)
  - `beta_reduction` (`std::optional<EqmomBetaReductionPolicy>`, defaults to `std::nullopt` — recovery-only when enabled, never altering resolved two/three-kernel shapes)
  - `capillary_domain` (`EqmomCapillaryDomainPolicy`) and `capillary_branch` (`QbmmCapillaryBranchOptions`)
- `eqmom_slip_laws`: optional EOS-indexed `LowMachMixtureSolver::EqmomNativeSlipLaw` values for `KineticEuler`. Each law binds its identity and revision to the catalog, supplies `evaluate(const EqmomSlipSample&, const EqmomSolverCell&)`, and can declare a continuous normal-rate bound.
- `eqmom_surface_tension_laws`: optional EOS-indexed sectional surface-tension laws. The common `qbmm_capillary_energy_basis` selects `MechanicalGasInternalEnergy`.

### Collective Validation Rules

1. A physical phase cannot bind both a discrete `qbmm_families[a]` and a sectional `eqmom_families[a]`.
2. Every nonnull `eqmom_families[a]` requires `phase_roles[a].role == PhaseRole::DispersedGas`, matching gas EOS (`EOSKind::Gas` and identical catalog fingerprint), and `Options::thermal_mode == PhaseThermalMode::Equilibrium`.
3. `eqmom_families`, `eqmom_model` parameters, surface tension presence/signatures, and slip-law presence must agree across all ranks (including empty cell owners).
4. `eqmom_families` rejects `qbmm_bulk_gas_pool` and uncertified domains. The integrated planar path admits [closed affine-Z composites](low_mach_reacting_flow.md#composite-axial-geometry) with corrected face operators. The fixed-grid sectional path retains its Cartesian restriction.
5. `initialize(...)` validates every owned cell's sectional `eqmom_shape` against `phase_numbers[a]` and `phases[a].moles` via `certify_eqmom_mass` and native inversion/quadrature certification before accepting initial state.
6. Axial planar `KineticEuler` admits native cylindrical azimuthal periodicity. The full-ring geometry check allows roundoff in the orthogonality of the Cartesian centroid and normal components. Transport treats the seam as an interior two-donor face. Other planar sectional schemes require closed topology.

In a mixture with discrete QBMM on a separate phase, sectional Laplace
pressure applies to the gas volume seen by discrete transport gates,
node-slip laws, source callbacks and [mixture reports](qbmm_restart_and_reporting.md#reporting-and-diagnostics).
Discrete kinetic transport samples the current corrector guess for the
sectional stock. The later material stage samples the transported stock
at the rate temperature. The discrete capillarity mode still requires
all dispersed phases to be bound to discrete families.

### Single-Authority Cell & Snapshot State

- On `LowMachMixtureSolver::CellState`:
  - `phases[a].moles`, `phases[a].internal_energy`, and `phase_numbers[a]` remain the authoritative native stocks.
  - Add `std::vector<std::optional<EqmomCompactShapeState>> eqmom_shape` (engaged precisely for bound sectional EQMOM phases).
  - `eqmom_kinetic_drift_momentum` retains the solver-owned extensive endpoint drift momentum in EOS phase order. Physical momentum includes this contribution through $P = M \mathbf{u}_c + \sum_a \mathbf{D}_{p,a}$.
  - Endpoint drift recovery evaluates sampled slip on the recovered quadrature. The callback's `advected_material_volume_m3` input carries the recovered endpoint material volume in this evaluation.
- On `LowMachMixtureSolver::TransportPhaseInventory`, `CellSources`, and `PhaseFaceTransport`:
  - Carry pre-source `eqmom_shape` (`std::optional<EqmomCompactShapeState>`) and pre-source `advected_material_volume` on `TransportPhaseInventory`.
  - `Trial::eqmom_source_receipt()` retains the source batch with compact and expanded predecessor and successor stocks, chronological replay records, and signed beta-reduction moment changes.
  - `PhaseFaceTransport::eqmom_flux` exposes integrated `forward` and `backward` packets and interval-averaged `theta`, `slip_volume_flux`, `pressure_rounding_flux`, and `material_volume_flux` in EOS phase order.
  - `Diagnostics::eqmom_beta_projection` records the global signed projection by phase and native channel. Every cubic Beta1 entry must remain zero.

## 3. Transport Integration in the Native Main Loop

For both fixed grids and prescribed closed planar ALE, the
[preview corrector](low_mach_reacting_flow.md#preview-and-corrector-ownership)
performs the following steps.

1. **Skip ordinary carrier phase transport** for every phase slot with a bound `eqmom_families[a]`.
2. **Build `EqmomTransportFieldState`** from the accepted cell states (borrowing exact accepted moles, count, internal energy, compact shape, carrier velocity, drift velocity, temperature seed, accepted carrier pressure, and accepted EOS material volume as the work origin).
3. **Invoke the existing private transport kernel** (`transport_eqmom_implicit`, `transport_eqmom_kinetic`, or `transport_eqmom_linear` in `src/solvers/details/LowMachEqmom*Transport.cc`) using the current trial carrier flux (mesh-relative on planar ALE via `EqmomPlanarContext`, with `escape_faces = std::nullopt` in Phase 2).
   - Never invoke the public `advance_eqmom_planar_ale` (which commits geometry and applies its own standalone pressure work); call the non-publishing transport layer directly so `LowMachMixtureSolver` retains sole ownership of geometry acceptance, EOS pressure work $-p(W^{\mathrm{final}} - W^{\mathrm{adv}})$, and rollback.
4. **Extract native momentum & pressure-linearization receipts** from the transport result:
   - Net owner-oriented mass flux $\dot{m}_f = (m_{f,\mathrm{fwd}} - m_{f,\mathrm{bwd}}) / \Delta t$ adds to `d->mass_flux` (`PhaseFaceTransport::momentum_mass_flux`).
   - Bidirectional counterflow $\min(m_{f,\mathrm{fwd}}, m_{f,\mathrm{bwd}}) / \Delta t$ adds to `bidirectional_mass_flux` (`symmetric_mass_flux`) for `KineticEuler` and `RealizableLinearSSPRK2` so zero-net-mass counterflow still exchanges carrier momentum accurately.
   - Drift momentum flux $(\mathbf{D}_{f,\mathrm{fwd}} - \mathbf{D}_{f,\mathrm{bwd}}) / \Delta t$ adds to `drift_momentum` face divergence, and endpoint drift momentum $\mathbf{D}_{p,c,a}$ enters the cell momentum change $\mathbf{D}_p^{n} - \mathbf{D}_p^{n+1}$.
   - Frozen pressure-projection coefficients (`theta`, `slip_volume_flux`, `pressure_rounding_flux`, and `material_volume_flux`) feed directly into `LowMachPressureEquation` (`Material` / `MaterialALE` for `NativeImplicit`; `KineticMaterial` / `AnchoredMaterialALE` for `KineticEuler` and `RealizableLinearSSPRK2`).
   - Transported species moles, count, internal energy, `advected_material_volume_m3`, and compact shape populate `TransportSnapshot` for the source stage!

During capillary donor recovery, one temperature search uses the inversion
and secondary rule of a single frozen native stock. Every trial evaluates
surface tension, the gas EOS and branch admissibility at its own temperature.
An unknown or changed rounding mode requires fresh certification. Publicly supplied
rules and thermal replay records still require independent reconstruction
and point-by-point validation.

The kinetic trace and normal-speed exchanges use the largest active
quadrature count seen on any rank so far in the interval. This width
can grow when incoming populations mix. Each donor still carries its
own active count. Empty ranks participate and the full schema remains
the upper bound. The directional packet and restart layouts are fixed.

A kinetic direction with no outward samples has a zero packet, even
when other faces are active. Every stage overwrites all columns. A
zero-speed tie still contributes to the pressure response, and a face
that stops later in the interval retains its earlier transfers.

Backward Euler reads its history from the initial budget rows certified
during validation. If caloric recovery changes the rounding mode, or the
mode is unknown, the affected history is expanded again. The interval
budget checks the independently recovered endpoint against the initial
channels and accepted work volume under the final rounding mode. No
history rows survive in the reusable transport workspace. Each solve
records incident faces and their owner signs in native order. The
sweep residuals and final work-volume balance use this order, including
faces with zero flux. A subsequent solve rebuilds the list.

Each Jacobi sweep imports the owned concentrations into a separate
overlap buffer. The face packets, matrix residual and conservation
checks all use that imported iterate. If it passes, the same values
supply the endpoint, including when no update was required. Otherwise
the next sweep imports the proposed update from owned storage. The
first sweep verifies the budget width across ranks. All later sweeps
use the same fixed buffers and communicator. Ranks take the maximum
of the three residuals separately, including the normalized global
budget error, so a rounding difference cannot split the stop decision.

Explicit kinetic and linear transport take the minimum of the local CFL
limits. When subdivision is needed, rank zero broadcasts the binary64
substep and remaining duration together. All ranks, including empty
owners, use the same pair for stage geometry, refinement and termination.
An unrepresentable subdivision or exhausted cap rejects the interval
collectively.

Kinetic transport retains the certified initial channels and work volume
for the interval budget. Each active stage reads its immutable starting
rows, then certifies new rows from the compact endpoint after any admitted
Beta reduction. A change of rounding mode or an unknown mode requires
fresh expansion before a cell update and fresh certification of both
budget operands under the active mode. The initial rows retain the
accepted work volume. Stage and interval checks each use their own escape and
projection receipts. An empty interval still checks the returned work
volume against the accepted origin. The rows are local to this advance.

Each linear SSPRK2 substep retains its starting stock and the represented
endpoints of both Euler updates. Each update checks its own extensive
budget before the midpoint combines the starting and second Euler rows.
A change of rounding mode invalidates rows before reuse. The interval
check still uses the accepted work origin and half-weighted receipts.

### Conditioning the linear donor remainder

In each realizability-only SSPRK2 stage, a steep outgoing trace can
consume nearly all of a moment in a newly populated cell. Inversion
of the small remainder can then switch branches between consecutive
pressure iterates. For each positive native segment moment $C$, let
$D$ be the sum of its actual outgoing debits and $R=C-D$ the retained
stock before any incoming credit. For a nonzero reconstruction slope
factor, the limiter uses the compact count recovery's conditioning
budget as a conservative criterion for each moment,

$$
4(C+D)/R \le 256, \qquad R/C \ge 2/65.
$$

The second form avoids summing large operands. A failed check retries
the same donor with a smaller common slope factor. It can increase
diffusion locally at a sharp front. The test has no absolute stock
floor and does not apply to signed energy or carried work. The centered
fallback and TVD-MC retain their existing rules. All accepted candidates
still pass the trace, retained stock, inversion and budget checks.

## 4. Constructive Sources and Capillary Thermal Replay

An ordered interphase heat stage can exchange energy with a frozen
sectional population. Each pressure trial uses the same signed transfer
and the same transported moments. Its caloric evaluation keeps phase-sized
redistribution totals even without a discrete capillary plan. In that
case each capillary total is zero and the signed conductive heat is
retained separately. Material changes still require a constructive
sectional source.

### `ReactingMixtureCoupler` Sectional Source Provider

`ReactingMixtureOptions::eqmom_population` binds the optional `MixtureEqmomProvider`. `eqmom_substep_controls` enables chronological step doubling and `eqmom_retain_substep_schedule` controls reuse of the verified partition between correctors in one preview.

- `MixtureEqmomContext` passes the actual predecessor `CellSpeciesState`, predecessor `EqmomPopulationState` & `EqmomQuadratureRule`, current trial `PhaseThermalState` / EOS volumes, `SourceStageMetadata`, `owned_cell`, `accepted_time`, and `time_step`.
- Source preparation evaluates each capillary family's frozen sectional stock at the current thermal guess and the Laplace-shifted pressure of each quadrature node. The carrier pressure can lie below the bare gas EOS minimum when all bubble pressures are admissible.
- For an occupied family with active tension, `MixtureEqmomContext::capillary` exposes this same solved state during `evaluate`. Its `points[i].node` supplies the internal pressure, Laplace increment, radius, gas volume, signed energy and derivatives for `quadrature.points[i]`. The pointer is null for common pressure or a vacant predecessor. Copy required values into event laws before returning. These are predecessor samples, so an evolving mass or a newly born bubble needs its corresponding rate-law evaluation.
- The user callback is deterministic, MPI-free, and returns an `EqmomEventBatch` for that cell/family.
- **Execution order**: runs after chemistry, ordered face stages, and interphase stages on the actual predecessor state (mutually exclusive with legacy count-only `population_events` and discrete `qbmm_population` on the same phase).
- The provider pairs constructive material with `Dissolved` in the
  configured liquid phase, an ordinary `BulkGas` phase declared through
  `bulk_gas_phase`, or a named external reservoir. It accepts intrinsic
  enthalpy bindings for the dissolved, bulk-gas and sectional phases and for
  external donors. The raw material receipts retain paired compensated
  amounts through each accepted substep and enforce finite donor stocks.
- **Step doubling & corrector schedule retention**:
  - When substepping is enabled, call `advance_eqmom_population_substepped` (preserving `EqmomSubstepControls::beta_reduction`).
  - Retain accepted per-cell step-doubling schedules across transport/source correctors **within the active timestep only**; re-verify against each corrector's actual predecessor and discard all tentative schedules upon step acceptance or rejection.
- The source stage retains the ordered substep handles, predecessor and
  successor moments, and their quadrature rules. The coupled trial exposes the
  immutable receipt through `eqmom_source_receipt()`.
  `Diagnostics::eqmom_reservoir_energy` reports the net pressure-replayed
  sectional reservoir enthalpy in joules.

### Native replay ownership

The preview and reacting controller share one immutable source batch.
After saving the gross-event comparison channels they release their
references to the superseded batch before forming the next candidate.
The dyadic schedule survives across correctors. A separately retained
trial keeps its own batch alive through rollback and subsequent previews.

Preserve the shared record handles when passing substeps to
`evaluate_eqmom_thermal_replay`. Their ownership includes the
[compact replay data](qbmm_kernel.md#native-replay-storage).
A detached value copy of a record is insufficient for that purpose.
Read `stage`, `coalescence_count` and `breakup_count` directly from each
record. Split collision stages carry no material allocations. Compacted
grouped film exposes separate sums of the original diagnostic
`family_mole_change` by uptake, shrinkage and lower exit, followed by
the original birth entries. These sums support directional material
accounting. Pass the same handles to `evaluate_eqmom_join_transfers`
to recover the original routed geometry for momentum diagnostics. Use the thermal evaluator for individual packet geometry and
energy. The physical inventory and convergence checks use the original
ordered exchanges before compaction. No replay storage enters restart.

Within a streamed collision stage, the donor mass and the frozen
thermodynamic anchor determine gas admission. A bounded table can reuse
a successful check at the identical mass and rounding mode. Each event
still checks its count, segments, mass balance and all product states.
No entry survives a stage or pressure probe. Public replay retains the
individual donor and product diagnostics.

Within one replay anchor the built-in ideal gas without a supplied
transport law can share EOS points at identical pressures in the root
search. The temperature and gas composition stay fixed. Reuse requires
round-to-nearest after the tension law runs. Each mass still determines
its own radius, stability margin, pressure residual and derivatives.
A resolved node owns its full thermodynamic point, including fugacities.
Supplied EOS and transport laws retain the original evaluation order.

During native material replay, consecutive withdrawals from the same
ordinary phase can share its partial molar enthalpies and pressure
tangents at one equilibrium anchor and known rounding mode. Each packet
still contributes its own signed energy, pressure tangent and withdrawal.
The next stage prepares properties from its updated stocks.

Large grouped film windows need writable temporary storage on the
executing rank. Set `TMPDIR` to a disk-backed directory with space for
the active windows when memory is limited. A memory-backed temporary
filesystem charges the archive against host memory. The solver creates
a private file on demand and unlinks it before writing. A retained trial
keeps its descriptors live until the last record owner releases them.
I/O failure rejects the candidate through the existing source or thermal
error path. There is no restart dependency on temporary files.

### Resolution of directional gross events

Each source corrector sums the positive and negative native moment
changes from the replayed substeps separately. Species channels likewise
sum the two directions of the individual allocations. A film node can
carry a subnormal mole change even when the grouped material transfer
is well resolved. Normalizing a change from zero by the packet alone
would give the reciprocal source tolerance at every magnitude.

With a positive `EqmomSubstepControls::absolute_mass_tolerance_kg` $A$,
the reacting controller supplies the following reference scales $S$ to
the gross comparison. They apply independently to each direction and cell.

- For a species with molar mass $W_s$, use $A/W_s$ in moles.
- For segment count on a bounded support with upper mass $U_r$, use
  $A/U_r$ in bubbles. The upper cut bounds the mass represented by a
  count even for a support starting at zero.
- Local Beta moments, including the native cubic $Z$, are count-weighted
  with basis values in $[0,1]$. Use the count reference only if **both**
  directional counts are within it and each covers its corresponding
  moment packet. A shape change at fixed count retains the relative test.
- For each family birth and death total, use $A/M$ in bubbles, where $M$
  bounds the individual physical bubble masses in that direction over both
  correctors. Birth uses product mass and disappearance uses donor mass.
  For a terminal outlet, the replayed donor, product, and exit masses bound
  the event. This covers unbounded donor supports and complete dissolution,
  where the terminal receipt can have zero remaining mass. Each corrector
  keeps only the per-cell, per-family count and mass bounds for comparison.

For magnitudes $a,b$ the residual is
$|a-b|/\max(a,b,S)/\tau_s$, with the original source tolerance $\tau_s$.
Thus even below the reference, a change larger than $\tau_s S$ fails.
Convert the reference to packet units before comparing so that a tiny
mole packet never needs to be rounded to kilograms. The witness retains
both raw packets and the scale actually used.

For the signed family count source, use a common bound over both event
directions and both correctors. Each corrector's combined birth and death
count must fit $A/M$ before any cancellation. If either corrector changes
count through coalescence or breakup, use the original relative comparison.

Unbounded segment moments, other signed sources, and unrelated channels
keep their original comparisons. A zero mass tolerance or unavailable mass
reference leaves the corresponding relative comparison in force. The
overlap routing threshold does not enter this test. Transport, thermal
replay, and conservation retain their independent checks. The controller
rebuilds the reference layout from the family schema and restart-bound
controls on each evaluation.

### Shared-node source execution

The default `MixtureEqmomProvider::EventExecution::OwnerOnly` keeps event
laws on the owner. Set the trailing `event_execution` field to
`DetachedThreadSafe` only for laws that can evaluate concurrently on
independent cells. The [shared-node execution controls](qbmm_transport_and_coupling.md#shared-node-eqmom-source-previews)
select `off`, `sleep` or `threads`. A single provider declaration covers
all returned event batches, including events used in substeps. Rebuild C++
consumers after updating the aggregate. Execution choices are absent from
the physical configuration and restart identity.

The controller opens one executor per preview, including all height trials.
Admission requires exactly one bound sectional family and unanimous
opt-in. Multiple families retain their ordered access to shared donors.
Chemistry, face exchange, EOS sampling, provider `evaluate` and thermal
replay stay on the owner. The owner can prepare several cells before their
event laws run. Capture immutable values with independent lifetimes.
Event laws and their captures must be deterministic, reentrant and safe
to copy and destroy. They cannot retain views into the callback context,
access live solver fields or call MPI.

Occupied cells and births receive worker weights based on prior accepted
substep counts. Vacant donors still undergo validation and replay on the
owner. Every rank enters failure agreement, including ranks without jobs.
Workers produce private schedules, raw material parts and chronological
allocations. The owner folds candidates in owned order, so the earliest
cell failure across preparation, integration and publication wins locally.
Schedules advance only after collective success. Failure discards the
candidate and leaves previously returned trials committable. The executor
closes collectively on both success and rejection.

A [combined film and binary event](qbmm_kernel.md#simultaneous-film-and-binary-events)
can return three records per physical substep. The source fold traverses
each record in order for count, gross activity, reduction and native
material. Every pressure probe replays the same frozen sequence, including
the capillary effects of each redistribution. The provider and the
retained schedule operate on physical intervals. Detached workers return
the same ordered records to the owner. Stage records live only in the
trial and add no restart fields.

### Pressure-Conditioned Thermal Replay in `LowMachMixtureSolver`

Wire `evaluate_eqmom_thermal_replay` (`src/MoM/EqmomThermalReplay.hh`) into `LowMachMixtureSolver`'s caloric recovery and pressure-root loop:

1. **Kinetics once per source corrector; thermodynamics at every pressure probe**:
   - During the uniform-$p_0$ root find and per-cell caloric recovery at trial carrier pressure $p_c$, call `evaluate_eqmom_thermal_replay(config, input, p_c)` on each bound sectional EQMOM cell (including cells with zero sources/allocations, where replay reduces to exact capillary/zero-tension equilibrium recovery at $p_c$!).
   - Use the returned `EqmomCapillaryEquilibriumState` for the common temperature, phase energies, total volume, and caloric susceptibility. The reported `compressibility_m3_per_Pa` is $-dV/dp_c$ along the equilibrium temperature solution. The pressure root closes $\sum_a W_a(p_c, T) = V_c^{n+1}$ and books $-p_c (W_a^{\mathrm{final}} - W_a^{\mathrm{adv}})$ per phase.
   - When `surface_tension` is null or identically zero, select the common-pressure equilibrium branch cleanly while retaining the same material/energy replay structure.
   - A canonical rule constructed locally for a native stock is reused
     under its construction arithmetic mode. The inventory checks and
     the temperature- and pressure-dependent branch admission still run.
     Public frozen rules and an unknown or changed arithmetic mode use
     full rule certification.
   - Within one pressure probe, replay borrows the immutable receipt stocks
     in chronological order. Only the last primary family's equilibrium
     sample supplies its final viscosity and caloric scale directly. For
     a source endpoint this requires identical count, compact shape, moles
     and unpacked moments, plus the native mass certificate. A mismatch or
     a changed or unknown rounding mode triggers canonical resampling.
     A later provider restoring the entry mode cannot undo an observed
     change during the final equilibrium evaluation.
     Earlier families are sampled at the final common temperature.
2. **Exact Moment & Material Conservation Gate**:
   - In addition to existing species, mass, count, energy/pressure-work, and physical momentum checks, verify global closed-domain conservation of **every native segment channel**, including $Z$ for cubic Beta1, across all owned cells:
     $$\sum_c \left(M_{c,s,k}^{\mathrm{new}} - M_{c,s,k}^{\mathrm{old}} - \Delta M_{c,s,k}^{\mathrm{source}} - \Delta M_{c,s,k}^{\mathrm{beta\_red}}\right) = 0$$
     where $M_{c,s,k}$ denotes a stored invariant and $\Delta M^{\mathrm{beta\_red}}$ tracks only certified, opt-in cubic Beta2 shape projections on $M_2..M_4$ (identically zero on count, species, $M_0$, $M_1$, energy, and work volume, and identically zero when `beta_reduction` is `std::nullopt` or when all shapes are resolved!).

## 5. Module Decomposition and ABI Hygiene

- Place all new sectional EQMOM native integration helpers in hidden compiled translation units under `src/solvers/details/` (e.g., `LowMachEqmomNative.{hh,cc}` for state/transport/pressure-linearization/thermal-replay bridging and `ReactingEqmomSources.{hh,cc}` for `ReactingMixtureCoupler` source execution and schedule retention), marked `SIMPLEFLUID_SOLVERS_LOCAL` and registered in `src/solvers/CMakeLists.txt`.
- Reuse `LowMachEqmomImplicitTransport.cc`, `LowMachEqmomKineticTransport.cc`, `LowMachEqmomLinearTransport.cc`, `EqmomPopulationEvents.cc`, and `EqmomThermalReplay.cc` directly without duplicating inversion, limiter, or source logic.
- Keep public header additions minimal so `simplefluid_elf_export_boundary` stays well within its symbol ceiling.

## 6. Verification Gates (Phase 2 Exit Criteria)

All Phase 2 tests run in `build/gcc` (`GCC-Debug`, `SIMPLEFLUID_DEBUG_SYMBOLS=OFF`) with serial, 2-rank MPI, and 4-rank MPI execution (verifying actual rank counts and zero unintended skips).

### New Focused Regression Suite (`testLowMachEqmomNativeLoop`)

CTest discovers the serial cases individually. `LowMachEqmomNativeLoop_2procs` runs the suite on two ranks. `LowMachEqmomNativeLoop_4procs` includes the linear transport comparisons with an empty owner, sampled-slip endpoints, and retained-preview rollback. Both check the registered rank count.

1. **Transport Parity Against Standalone Oracles (Fixed Grid & Closed Prescribed Planar ALE, Serial & MPI-2)**:
   - Run `NativeImplicit` (`SharedCarrier` and `SuppliedPhaseSlip`), `KineticEuler` (sample slip and supplied drift), and both SSPRK2 limiters with both velocity choices. Compare the native corrector's transported species moles, kg, count, native segment channels, signed energy, advected volume, and directional packets with `advance_eqmom_fixed` or `advance_eqmom_planar_ale` at the same stage carrier flux. Check each standalone planar parcel's pressure work and independently close the native mixture's final volume and energy at its common temperature.
   - Exercise vacuum arrival, opposing zero-net-mass counterflow streams, and `TvdMc` whole-packet upstream return.
   - Integrate volume-dependent sampled slip against the recovered quadrature and independent ideal-gas endpoint volume at initialization and after prescribed planar motion (serial and MPI-2/4).
2. **Constructive Sources in `ReactingMixtureCoupler` (Serial & MPI-2)**:
   - Analytic Beta birth (`make_eqmom_beta_birth_for_mean_mass`) from exact vacuum paired with finite `Dissolved` species in liquid.
   - Continuous implicit film (`EqmomImplicitFilm`) with `Dissolved` counterpart and lower-outlet complete dissolution/exhaustion.
   - Coalescence + breakup + disappearance with exact count/mass/moment conservation and step-doubling (`advance_eqmom_population_substepped`) refinement and corrector schedule retention.
   - Negative-control preservation: verify donor-overdraw and disallowed simultaneous event-law combinations reject collectively without mutating accepted state.
3. **Capillary Thermal Replay & Pressure Tangent (Fixed Grid & Closed Prescribed Planar ALE, Serial & MPI-2)**:
   - Active surface-tension law (`MechanicalGasInternalEnergy` basis) with closed compression/expansion and active sources (birth/film/dissolution); verify pressure-root convergence, caloric susceptibility consistency, exact energy + pressure-work closure, and parity with standalone `evaluate_eqmom_thermal_replay` at the converged carrier pressure.
   - Verify Phase 1 compatibility: active sectional EQMOM + `PhysicalViscousWalls` + closed prescribed planar ALE closes mass, moments, energy/pressure-work, and physical momentum with `wall_viscous_impulse`.
4. **Opt-In Beta Reduction Policy (Serial & MPI-2)**:
   - Verify default (`std::nullopt`) passes resolved shapes unchanged and rejects unresolved extreme spikes.
   - Verify opt-in `EqmomBetaReductionPolicy` recovers an extreme spike while preserving exact count and native physical kg, recording signed $M_2..M_4$ projection changes separately, and leaving resolved shapes untouched.
5. **MPI-4 Empty-Owner & Late One-Rank Failure Rollback Oracle**:
   - 4-rank partition with an empty cell owner and a donor split across two flux directions.
   - Retain two previews, inject a single-rank source/replay failure during the second preview, verify collective rollback restores accepted state/geometry/schedules cleanly, and commit the first retained preview identically to an uninterrupted control.

### Existing Regression & ABI Gates

- Existing EQMOM & Low-Mach regressions (serial & registered MPI): `testLowMachEqmomTransport`, `testLowMachEqmomPlanarALEAndRestart`, `testLowMachEqmomPlanarAlgebraicSlip`, `testLowMachEqmomPlanarCelata2007`, `testEqmomPopulationEvents`, `testEqmomThermalReplay`, `testLowMachViscousWallALE`, `testLowMachMixtureSolver`, `testLowMachQbmmPlanarALE`, `testReactingMixtureCoupler`, `testReactingMixtureQbmmSources`.
- `simplefluid_elf_export_boundary` ABI export audit.
- `.clang-format` on touched files and clean `git --no-optional-locks diff --check`.
