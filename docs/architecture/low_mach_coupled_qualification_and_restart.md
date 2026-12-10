# Low-Mach Coupled Multiphysics Qualification and v14 Portable Restart (Phase 6)

This contract defines the Phase 6 architectural requirements for combined
native multiphysics execution and the v14 coupled portable restart envelope on
`SimpleFluid::Reacting::LowMachMixtureSolver` and `ReactingMixtureCoupler`.

## 1. Combined Multiphysics Admission and Boundary Ownership

All Phases 1–5 capabilities compose under a single collective transaction:

| Subsystem | Supported Coupled Scope | Required Restrictions |
| --- | --- | --- |
| **Wall Momentum (Phase 1)** | `LegacyInviscidSlip` or `PhysicalViscousWalls` (`FullNewtonianDeviatoric` / `LaplacianOnly`) on orthogonal native meshes with fixed, prescribed planar ALE, or vented free-surface ALE | Vented surfaces require `MovingFreeSurfaceCap` on the top boundary and `NoSlip`/`Slip` closed sidewalls/bottom |
| **Sectional EQMOM & QBMM (Phase 2)** | Ordinary phases, discrete QBMM, and native sectional `eqmom_families` (`NativeImplicit`, `KineticEuler`, `RealizableLinearSSPRK2` / `TvdMc`, optional capillarity and sources) | Vented escape requires capillary-free `KineticEuler` or supplied-drift SSPRK2 |
| **Vented Free Surface (Phase 3)** | `ReactingMixtureOptions::vented_surface` with constant-area vessel, fixed ambient pressure, `MovingFreeSurfaceCap`, and cumulative `Receiver` escape cursor | Exclusive with explicit `planar_motion`; capillary and implicit cap escape reject |
| **Vessel Wall Thermal (Phase 4)** | `ReactingMixtureOptions::vessel_thermal` (`ThermalStepParticipant`) with `PhaseThermalMode::Equilibrium` and an occupied `PhaseRole::BulkLiquid` recipient phase | `SeparatePhaseTemperatures`, dry recipient under nonzero flux, and partial sub-face wetting reject |
| **Mixture Turbulence (Phase 5)** | `Options::turbulence` (`Laminar` default zero-overhead, `SSTKOmega`, `SSTKOmegaSAS` with `None` or `ResolvedLowReSST` solid walls) under `PhaseThermalMode::Equilibrium` | Requires `SharedCarrier` and zero drift (`SuppliedPhaseSlip`, `NodeDependentSlip`, and nonzero EQMOM drift reject collectively) |

## 2. Coupled v14 Portable Restart Envelope

`ReactingMixtureCoupler::serialize_coupled_restart()` and
`ReactingMixtureCoupler::restore_coupled_restart(std::span<const std::byte>)`
encode and restore partition-local per-rank shards across fixed, prescribed
planar ALE, and vented free-surface configurations without modifying legacy
discrete QBMM (`v1–v12`) or standalone EQMOM (`v13`) archives.

### External Participant Serialization Contract

- `MixtureVesselThermalOptions::portable_serializer` attaches an optional
  `VesselThermalPortableSerializer` (`identity`, `revision`, `serialize`,
  `restore`) without modifying the `ThermalStepParticipant` vtable.
- Calling `serialize_coupled_restart()` or `restore_coupled_restart()` while
  `options.vessel_thermal` is engaged without a valid `portable_serializer`
  rejects collectively across all ranks rather than silently dropping external
  wall or cavity state.

### Archive Frame, Checksums, and Bound Metadata

Each rank writes a little-endian `uint64_t` / IEEE `binary64` shard containing:

1. **Magic & Envelope Version:** Distinct v14 coupled magic (`0x545352434d4c5334`)
   and version `14`, plus capability bitmask flags (`qbmm`, `eqmom`, `planar_motion`,
   `vented_surface`, `vessel_thermal`, `turbulence`, `body_acceleration`, `physical_walls`).
2. **Replicated Uniform Configuration Blob:** Verified identically across all
   ranks (including empty cell owners) covering:
   - `ReactingMixtureOptions` source law identity/revision, mechanism catalog
     fingerprint & reaction count, phase bindings, `face_transport`,
     `population_events`, `interphase`, `qbmm_population`, `eqmom_population`,
     `body_acceleration`, `planar_motion` identity/revision/axis/options/reference edges,
     `vented_surface` signature & `escape_eqmom`, and `vessel_thermal`
     signature/recipient/relaxation/`portable_serializer` identity & revision.
   - `LowMachMixtureSolver::Options`: thermal mode, pressure bracket & tolerances,
     phase roles, EOS bounds/identities, `wall_momentum`, `qbmm_*`, `eqmom_*`
     (canonical schema bytes, scheme, CFLs, beta reduction, capillary & slip laws),
     and `turbulence` options (model, wall treatment, wall boundaries, `Pr_t`,
     floors, `SSTKOmegaEquation::Coefficients`, `SSTSASOptions`, boundary
     conditions, gradient/interpolation schemes, and `c_p` overrides).
3. **Partition & Geometry Frame:** Rank-local ordered map/cell/face/boundary
   `partition_fingerprint` (including empty owners), `geometry_fingerprint`,
   accepted time/revision/thermodynamic pressure/coupler generation, planar motion
   surface & preserved volume/swept-flux frame, and `PlanarWallInterval`.
4. **Accepted Cell, Face, Turbulence, and External State:**
   - Per-owned-cell velocity, mechanical pressure, phase pressures/moles/energies/temperatures,
     `phase_numbers`, `qbmm_shape` & kinetic closure, sectional `eqmom_shape`
     (with omission indices) & drift momentum, and turbulence `(k, omega, nu_t, mu_t, k_t, wall_distance, sas_Q_applied)`.
   - Owned `face_flux` (`m^3/s`).
   - Full `PlanarFreeSurfaceModel` snapshot (`HeadspaceModel` state & vented moles,
     compensated escape sums, initial inventories, diagnostics) and
     `reacting_surface_detail::Receiver` cumulative family escape receipts and
     compensated accumulators.
   - Per-rank `VesselThermal` serialized payload (if attached) plus accepted flow
     and coupler diagnostics (including `VesselThermalReceipt` and `TurbulenceDiagnostics`).
5. **Dual Checksum Trailer:** Per-rank FNV-1a body `checksum` followed by the
   global `MPI_SUM` `image_checksum` verified collectively during preflight.

### Collective Preflight and Atomic Rollback

- `restore_coupled_restart()` validates checksums, `image_checksum`, envelope
  tags, configuration blobs, partition/geometry fingerprints, turbulence/surface/vessel
  metadata, and cell/face/receiver invariants collectively **before** mutating
  accepted fluid state, mesh geometry, vented receiver, turbulence cache, or
  external `ThermalStepParticipant` state.
- Any failure during geometry staging or external participant restoration rolls
  back planar motion, flow fields, turbulence, vented surface, and the captured
  pre-restore `ThermalStepParticipant::State`.
- Turbulence staging checks the configured `k` and `omega` floors, nonnegative
  fields, and the heat-capacity closure. It imports halos and allocates the
  accepted snapshot before geometry acceptance or the host restore callback.
  Publication swaps the staged fields and snapshot into place. The published
  geometry and wall-distance epochs equal the live mesh epoch.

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
   owners), and separate-process `Write`/`Read` continuation matching uninterrupted
   runs and in-memory `Checkpoint` across all ledgers, vented receiver cursors,
   turbulence fields, and surface heights, alongside collective negative controls.
