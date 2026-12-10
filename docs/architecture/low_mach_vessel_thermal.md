# Vessel Wall Heat Transfer (`VesselThermal`) in Native Low-Mach Equilibrium Flow

## Purpose

This document defines the Phase 4 architecture contract for attaching an
external vessel/structure thermal participant (`ThermalStepParticipant`) to the
native reacting Low-Mach mixture solver and `ReactingMixtureCoupler` across
fixed grids, prescribed closed planar ALE, and Phase 3 vented free-surface
planar ALE.

## Interface and Capability Boundary

1. **Unchanged participant ABI:** The integration consumes
   `SimpleFluid::ThermalStepParticipant<DefaultTpetraTypes>` with zero changes
   to its virtual table or types. External vessel types remain strictly outside
   SimpleFluid.
2. **Attachment and thermal mode:** Opt-in attachment is configured via
   `ReactingMixtureOptions::vessel_thermal` (`MixtureVesselThermalOptions`),
   naming the `ThermalStepParticipant` instance and a single physical
   `recipient_phase`.
   - `options.thermal_mode` must be `PhaseThermalMode::Equilibrium` (common
     mixture temperature across occupied phases in every cell).
   - `recipient_phase` must refer to a valid `PhaseRole::BulkLiquid` phase.
   - All MPI ranks must supply a live participant object (or all leave it
     disengaged) with identical `configuration_signature()`.
3. **Admissible motion modes:** Fixed grids, prescribed closed planar ALE
   (`planar_motion`), and Phase 3 vented free-surface planar ALE
   (`vented_surface`) are supported, including ordinary multiphase, discrete
   QBMM, capillary, and native EQMOM equilibrium closures.
4. **Dry recipient cell rejection:** If any active wetted boundary face receives a
   nonzero flux (or attaches a participant wall batch with nonzero face area to
   an unpopulated recipient phase) on an owned cell where the designated
   liquid recipient phase has zero mass/occupancy, preview rejects collectively.

## Participant Transaction and Multi-Preview Semantics

To guarantee multi-preview isolation and atomic rollback across inner flow/pressure
correctors, outer Phase 3 free-surface height trials, and caller retries:

1. **Preview entry (`ReactingMixtureCoupler::preview`):**
   - Capture the accepted baseline state `accepted_state = participant->capture_state()`.
   - Start the interval once by calling `participant->begin_substep(accepted_time, dt)`
     and capture `substep_baseline = participant->capture_state()`.
2. **Per-trial evaluation:**
   - Before each trial candidate (including each outer Phase 3 surface-height
     iteration), the participant is at `substep_baseline`.
   - On each inner corrector iteration, synchronize ghosts on the candidate common
     cell-temperature field and call
     `participant->preview_trial(trial_mesh, candidate_temperature)` starting from
     `substep_baseline` (restoring `substep_baseline` before any re-preview on the
     same candidate so participant trials are never chained).
   - After EOS caloric enthalpy recovery on the trial pressure/inventory state,
     synchronize ghosts on the recovered cell-temperature field and evaluate
     `participant->residual(recovered_temperature)`.
3. **Retaining and isolating previews:**
   - On convergence of an admissible `preview()` (including outer surface convergence
     for `vented_surface`), capture `trial_candidate = participant->capture_state()`
     and store it together with the immutable `VesselThermalDiagnostics` receipt
     on the returned `Trial`.
   - Before `preview()` returns (either normally or on any exception/rollback),
     restore `*accepted_state` on the participant so accepted host inventories and
     substep baselines remain untouched when multiple previews are retained or
     discarded. Every rank records a successful restore only after collective
     validation. If the first restore fails on any rank, all ranks retry the
     baseline restore together.
4. **Commit (`ReactingMixtureCoupler::commit`) and rollback:**
   - Verify that all ranks selected the same retained fixed-grid preview before
     staging any participant state.
   - Capture current accepted participant state before mutating state.
   - Restore `*trial_candidate` and fence its result before executing the separate
     collective `participant->validate_commit()` stage. Flow, geometry, and
     surface state remain reversible through both stages.
   - Commit the flow state (including ALE motion / geometry), publish Phase 3
     vented surface state if active, update diagnostics/generation, and invoke
     `participant->commit()` (`noexcept`) **once** after no throwing operation
     remains. On any failure prior to flow commit, restore the prior accepted
     participant state collectively.
   - `ReactingMixtureCoupler::checkpoint()` also snapshots participant state.
     During `restore()`, ranks agree on the selected fixed-grid checkpoint and
     capture the current accepted participant baseline before restoring any
     saved state. A failure during participant or flow restore reinstates that
     baseline on all ranks.

## Boundary Heat Flux Receipt and Energy Accounting

1. **Canonical owned boundary evaluation:**
   - On the returned `FVM::MeshBoundaryCache`, validate collectives that
     `cache->mesh.get() == &trial_mesh`, batch lengths match `patch.face_lids.size()`,
     every active face is a geometry exterior face (`is_geometry_exterior_face`),
     and every flux entry is finite. Empty boundary ownership on subsets of MPI
     ranks is handled uniformly with zero local contribution.
   - Only owned exterior faces whose owner cell is owned participate in global
     summation:
     \[
       Q_f = \Delta t \, A_f^{\mathrm{trial}} \, q_f \quad [\mathrm{J}],
     \]
     where $q_f$ [W/m$^2$] is outward from fluid to wall (`q_f > 0` cools the
     liquid), and $A_f^{\mathrm{trial}}$ is the canonical face area evaluated on
     the current trial mesh (reflecting prescribed or vented ALE wetted area).
   - Fluid energy receives $-Q_f$ solely in the internal energy of `recipient_phase`
     in the owning cell.
2. **Immutable receipt separation:**
   - `VesselThermalDiagnostics` records per-active-face receipts (`patch_id`,
     `face_local_id`, `face_global_id`, `owned_cell_local_id`, `owned_cell_global_id`,
     `trial_face_area_m2`, `outward_heat_flux_w_per_m2`, `outward_energy_j`), the
     time interval, trial geometry epoch, recipient phase index, configuration
     signature, corrector count, final participant normalized residual, total
     `outward_energy_j`, and `fluid_heat_added_j`.
   - Physical wall heat is tracked independently from interior Fourier contacts,
     chemistry/reaction enthalpy, interphase transfer, Phase 3 vented escape
     enthalpy, and mechanical $p\,dV$ work.

## Corrector Acceleration under Stiff Wall Conductance

Under stiff fluid-wall heat transfer ($\Delta t K_{\mathrm{wall}} / C_{\mathrm{cell}} \ge 1$),
fixed-point Picard iteration on temperature diverges. At the end of each rejected
corrector iteration:

1. For owned cells touching active participant boundary faces, accumulate the total
   outward wall power $P_c^{(k)} = \sum_{f \in c} A_f^{\mathrm{trial}} q_f^{(k)}$.
2. For $k \ge 1$, form a non-negative per-cell boundary tangent estimate
   \[
     G_{\mathrm{wall},c}^{(k)} =
     \max\!\left(0,\; \frac{P_c^{(k)} - P_c^{(k-1)}}{T_{\mathrm{guess},c}^{(k)} - T_{\mathrm{guess},c}^{(k-1)}}\right)
   \]
   when $|\Delta T_{\mathrm{guess},c}| > 0$ (clamped or augmented with damped
   secant/Aitken relaxation if a tangent step would stall or oscillate), and assemble
   it into the diagonal cell heat-capacity / conductance system alongside any
   active interior Fourier contact conductances.
3. Solve for the next `thermodynamic_guess` temperature field clamped to cell
   EOS bounds. The cell heat capacity sums the phase enthalpy derivatives at
   fixed carrier pressure. For capillary families, this includes the temperature
   response of bubble volume and energy at Laplace-shifted gas pressures.
4. This tangent affects **only** the next candidate temperature guess; the physical
   fluid energy increment and global conservation ledger always use **only** the
   participant's frozen physical boundary flux $q_f$.

## Phase 4 Non-Goals

- Wall-resolved RANS / SST / SST-SAS turbulence closure (deferred to Phase 5).
- Coupled v14 portable restart serialization of external thermal participant
  state (deferred to Phase 6; Phase 6 portable restore with an attached
  participant rejects cleanly until implemented).
- Separate phase temperatures (`PhaseThermalMode::SeparatePhaseTemperatures`) and
  dry or partially wetted sub-face wall partitioning.
