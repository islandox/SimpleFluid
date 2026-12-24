# Low-Mach Coupled Multiphysics Qualification and v14 Portable Restart (Phase 6)

This contract defines the Phase 6 architectural requirements for combined
native multiphysics execution and the v14 coupled portable restart envelope on
`SimpleFluid::Reacting::LowMachMixtureSolver` and `ReactingMixtureCoupler`.

## 1. Combined Multiphysics Admission and Boundary Ownership

All Phases 1–5 capabilities compose under a single collective transaction:

| Subsystem | Supported Coupled Scope | Required Restrictions |
| --- | --- | --- |
| **Wall Momentum (Phase 1)** | `LegacyInviscidSlip` or `PhysicalViscousWalls` (`FullNewtonianDeviatoric` / `LaplacianOnly`) on orthogonal native meshes and [admitted laminar composites](low_mach_reacting_flow.md#composite-axial-geometry) with fixed, prescribed planar ALE, or vented free-surface ALE | Vented surfaces require `MovingFreeSurfaceCap` on the top boundary and `NoSlip`/`Slip` closed sidewalls/bottom |
| **Sectional EQMOM & QBMM (Phase 2)** | Ordinary phases, discrete QBMM, and native sectional `eqmom_families` (`NativeImplicit`, `KineticEuler`, `RealizableLinearSSPRK2` / `TvdMc`, optional capillarity and sources) | Vented escape admits `KineticEuler` and supplied-drift SSPRK2. Active tension requires [intact escape](low_mach_vented_surface_escape.md#intact-bubbles-with-internal-laplace-pressure) |
| **Vented Free Surface (Phase 3)** | `ReactingMixtureOptions::vented_surface` with constant-area vessel, fixed ambient pressure, `MovingFreeSurfaceCap`, and cumulative `Receiver` escape cursor | Exclusive with explicit `planar_motion`. Implicit escape and surface collapse reject |
| **Vessel Wall Thermal (Phase 4)** | `ReactingMixtureOptions::vessel_thermal` (`ThermalStepParticipant`) with `PhaseThermalMode::Equilibrium` and an occupied `PhaseRole::BulkLiquid` recipient phase | `SeparatePhaseTemperatures`, dry recipient under nonzero flux, and partial sub-face wetting reject |
| **Mixture Turbulence (Phase 5)** | `Options::turbulence` (`Laminar` default zero-overhead, `SSTKOmega`, `SSTKOmegaSAS` with `None` or `ResolvedLowReSST` solid walls) under `PhaseThermalMode::Equilibrium` | Requires `SharedCarrier` and zero drift (`SuppliedPhaseSlip`, `NodeDependentSlip`, and nonzero EQMOM drift reject collectively) |

## 2. Coupled v14 Portable Restart Envelope

`ReactingMixtureCoupler::serialize_coupled_restart()` and
`ReactingMixtureCoupler::restore_coupled_restart(std::span<const std::byte>)`
encode and restore partition-local per-rank shards across fixed, prescribed
planar ALE, and vented free-surface configurations without modifying legacy
discrete QBMM (`v1–v12`) or standalone EQMOM (`v13`) archives.

The reacting controller's live solver lease requires coupled restart when it
owns a vented surface or an external vessel thermal participant. In these
configurations and with active mixture turbulence, solver and coupler legacy
QBMM portable restart calls reject collectively. Count-only QBMM checkpoint
migration also rejects when either solver requires coupled restart.

### External Participant Serialization Contract

- `MixtureVesselThermalOptions::portable_serializer` attaches an optional
  `VesselThermalPortableSerializer` (`identity`, `revision`, `serialize`,
  `restore`) without modifying the `ThermalStepParticipant` vtable.
- Calling `serialize_coupled_restart()` or `restore_coupled_restart()` while
  `options.vessel_thermal` is engaged without a valid `portable_serializer`
  rejects collectively across all ranks rather than silently dropping external
  wall or cavity state.

### Physical Provider Identity

The portable configuration binds each evaluator-backed EOS and any supplied
ideal-gas transport closure through an EOS-indexed
`Options::qbmm_eos_law_identities` entry. A built-in ideal gas contributes its
caloric coefficients and gas constant. A supplied mixture viscosity requires
`Options::qbmm_mixture_viscosity_identity`. For an active turbulence model,
`TurbulenceOptions::mixture_specific_heat_capacity_identity` identifies its
supplied `mixture_specific_heat_capacity` callback. C++ consumers must rebuild
against the extended solver options layout. Each declared identity has a nonempty name, a positive
revision, and the phase catalog fingerprint. A configured caloric pressure
domain provider contributes its name and revision. The caller must update the
identity or revision when changing any provider's immutable behavior.

### Archive Frame, Checksums, and Bound Metadata

Each rank writes a little-endian `uint64_t` / IEEE `binary64` shard containing:

1. **Magic & Envelope Version:** Distinct v14 coupled magic (`0x545352434d4c5334`),
   version `14`, and schema tag `0x534c4d4356303032`. The reader rejects the
   earlier v14 layout during preflight. Capability flags include `qbmm`, `eqmom`, `planar_motion`,
   `vented_surface`, `vessel_thermal`, `turbulence`, `body_acceleration`, and `physical_walls`.
2. **Replicated Uniform Configuration Blob:** Verified identically across all
   ranks (including empty cell owners) covering:
   - `ReactingMixtureOptions` source law identity/revision, mechanism catalog
     fingerprint & reaction count, phase bindings, `face_transport`,
     `population_events`, `interphase`, `qbmm_population`, `eqmom_population`,
     `body_acceleration`, `planar_motion` identity/revision/axis/options/reference edges,
     `vented_surface` signature (including the height coupling and effective warm-start policy) and
     `escape_eqmom`, and `vessel_thermal`
     signature/recipient/relaxation/`portable_serializer` identity & revision.
   - `LowMachMixtureSolver::Options`: thermal mode, pressure bracket & tolerances,
     phase roles, EOS bounds/identities, `wall_momentum`, `qbmm_*`, `eqmom_*`
     (canonical schema bytes, scheme, CFLs, beta reduction, capillary & slip laws),
     and `turbulence` options (model, wall treatment, wall boundaries, `Pr_t`,
     floors, `SSTKOmegaEquation::Coefficients`, `SSTSASOptions`, boundary
     conditions, gradient/interpolation schemes, and `c_p` overrides).
   - The solver blob retains the original v14 encoding when both
     [linear overrides](low_mach_reacting_flow.md#linear-solver-selection)
     inherit or reproduce `linear`. Otherwise a tagged extension records
     the complete effective momentum and carrier policies in that order.
     A policy mismatch rejects during collective preflight, before restore.
3. **Partition & Geometry Frame:** Rank-local ordered map/cell/face/boundary
   `partition_fingerprint` (including empty owners), `geometry_fingerprint`,
   accepted time, revision, thermodynamic pressure, and coupler generation.
   Each attached planar authority archives its surface, old and new volumes,
   owner-oriented swept rates, and motion diagnostics. An initialized stationary
   frame has equal volumes and zero duration and swept rates. Moving frames
   must satisfy each owned cell's swept-volume identity at the configured GCL
   tolerance. Archived new volumes must match the staged geometry.
   For affine-Z composites every rank also fingerprints the frozen region
   catalog, interfaces and live axial edges, including on empty partitions.
   During restore the solver reconstructs the previous frame on a private
   copy of the same providers at the archived old elevation. It compares
   all local old volumes and owner-oriented swept rates exactly, including
   ghost incidences. This catches changes to interior sweep rates that a
   divergence check alone can miss. The receiver keeps its accepted geometry
   and participant state until the staged checks succeed on every rank.
4. **Accepted Cell, Face, Turbulence, and External State:**
   - Per-owned-cell velocity, mechanical pressure, phase pressures/moles/energies/temperatures,
     `phase_numbers`, `qbmm_shape` & kinetic closure, sectional `eqmom_shape`
     (with omission indices) & drift momentum, and turbulence `(k, omega, nu_t, mu_t, k_t, wall_distance, sas_Q_applied)`.
   - Owned `face_flux` (`m^3/s`).
   - Full `PlanarFreeSurfaceModel` snapshot (`HeadspaceModel` state and both
     components of each headspace vent accumulator, compensated surface escape
     sums, initial inventories, diagnostics) and
     `reacting_surface_detail::Receiver` cumulative family escape receipts and
     compensated accumulators. Each rounded family total must equal the
     value of its stored accumulator before restore. Gas internal energy,
     enthalpy and momentum remain signed. Both components of each sum
     survive restore so a sub-ULP credit contributes to later increments.
     The vented payload retains the original species count and signed sums
     when both gross source reports are empty. Once either report is
     nonempty, the word `0x534f555243453031` precedes the species count.
     Each species then carries compensated sums for signed source,
     generation and consumption in that order. Restore checks all three
     against the catalog and diagnostics and reapplies the surface
     representation and physical gas balance bounds. The restored headspace
     already includes the accepted escape. Earlier v14 readers reject this tag as an
     invalid species count. The outer v14 schema is unchanged.
     The separate last-step flow packet must match the phase and family
     layout, reconcile species, kg and moments, and report ambient work
     and exported enthalpy on the same gas volume and energy basis.
     A zero-count step cannot carry gas energy or impulse.
   - Per-rank `VesselThermal` serialized payload (if attached) plus accepted flow
     and coupler diagnostics (including `VesselThermalReceipt` and `TurbulenceDiagnostics`).
     The coupler interval-presence tag allows an initial image to omit interval
     reaction, population, and wall diagnostics while retaining the vented endpoint.
   - Discrete QBMM interval balances and retained controller metadata support
     reporting and compatible legacy re-export after restore. Raw per-step
     receipts omitted from the archive are reported as
     `UnavailableAfterPortableRestart`.
5. **Dual Checksum Trailer:** Per-rank FNV-1a body `checksum` followed by the
   global `MPI_SUM` `image_checksum` verified collectively during preflight.

### Collective Preflight and Atomic Rollback

The [reacting controller](../../src/solvers/details/ReactingCoupledRestart.cc)
owns the outer envelope and coordinates the attached participants.
[Solver shard preflight](../../src/solvers/details/LowMachCoupledRestartShard.cc)
decodes the rank-local frame, cells, face history and diagnostics into
`PreparedRestore`. It checks the local state before agreeing on replicated
metadata. [Applying the prepared restore](../../src/solvers/details/LowMachCoupledRestart.cc)
is a separate step so a failure elsewhere in the envelope can discard the
candidate before staging any geometry.

- `restore_coupled_restart()` validates checksums, `image_checksum`, envelope
  tags, configuration blobs, partition/geometry fingerprints, turbulence/surface/vessel
  metadata, and cell/face/receiver invariants collectively **before** mutating
  accepted fluid state, mesh geometry, vented receiver, turbulence cache, or
  external `ThermalStepParticipant` state.
- The uniform pressure must lie inside the configured bracket. Phase pressures
  must agree with the carrier pressure, and the stored composition, temperatures
  and energies must reproduce the phase EOS state. Dispersed counts must match
  occupancy. Phase volumes must fill each accepted cell within the solver's
  volume tolerance. For planar motion, preflight uses the archived new volumes
  and the staged mesh must reproduce them. Exterior carrier flux equals the
  accepted mesh sweep rate, which is zero on fixed walls.
- Discrete kinetic QBMM checks the retained EOS volumes, family slots, atom
  count and stored drift momentum against the archived stock and node
  velocities. Validation does not invoke the user slip evaluator.
- Sectional EQMOM stock must admit inversion and quadrature as archived.
  Beta reduction remains an explicit initialization and advancement policy.
  The archived drift vectors follow EOS phase order, and bound families carry
  a finite momentum slot. Supplied slip must reproduce the archived momentum
  using the archived material mass. A family with zero stock or inactive slip
  has zero momentum. With a sampled slip law, the occupied endpoint retains
  the momentum used by the step's momentum solve, whose carrier predictor
  precedes the archived projected velocity.
- Any failure during geometry staging or external participant restoration rolls
  back planar motion, flow fields, turbulence, vented surface, and the captured
  pre-restore `ThermalStepParticipant::State`.
- Turbulence staging checks the configured `k` and `omega` floors, nonnegative
  fields, and the heat-capacity closure. It imports halos and allocates the
  accepted snapshot before geometry acceptance or the host restore callback.
  Publication swaps the staged fields and snapshot into place. The published
  geometry and wall-distance epochs equal the live mesh epoch.
- The wire stores zero in process-local epoch slots. Restored current geometry,
  vessel, and turbulence provenance binds to the receiving live epoch. A moving
  interval's old geometry has no live epoch on a fresh receiver.
- A portable restore marks the population publication as `PortableRestart`.
  If it has no prior archived generation, restore records the saved trial
  generation. Immediate re-export of an original corrector image therefore
  adds one generation word and updates the solver frame length. The tiled
  interface tests predict those changes and compare the remaining portable
  state, including gas and receiver data, byte for byte after normalizing
  local generations.

## 3. Combined Qualification Suite (`testLowMachMultiphysicsQualification`)

Registered for serial, 2-rank MPI, 4-rank MPI, and fresh-process `Write`/`Read`
continuation (`1`, `2`, and `4` ranks):

1. **Combined Turbulent Heated Vented Sectional-EQMOM Oracle:** Shared-velocity
   physical viscous sidewalls + stress-free vented cap + `VesselThermal` heating +
   sectional EQMOM birth/film + `SSTKOmega` / `SSTKOmegaSAS`, verifying simultaneous
   mass, species, internal-energy, wall-joule, height, viscous/Reynolds impulse,
   and turbulence bounds.
2. **Combined Bubble-Escape Heated Viscous Vented Sectional-EQMOM Oracle:** Physical
   viscous sidewalls + stress-free vented cap + `VesselThermal` + sectional EQMOM
   birth/film + `KineticEuler` / `RealizableLinearSSPRK2` outward escape (with
   laminar turbulence) plus systematic ablation controls (source-off, wall-heat-off,
   slip/escape-off, turbulence-off).
3. **v14 Portable Restart & Continuation Oracles:** Serial, MPI-2, MPI-4 (empty
   owners), and separate-process `Write`/`Read` continuation. Fresh readers
   compare complete step-two shards from uninterrupted and restored runs in the
   SST-SAS, kinetic-escape and [moving annular composite](../verification/qbmm_qualification.md#annular-composite-ale)
   fixtures. The comparison checks each local shard checksum, normalizes the
   local transaction generations and excludes the derived checksum trailer.
   Production restore also verifies the aggregate checksum.
   A one-rank host failure after state installation checks
   byte-exact rollback to the receiver's baseline.
