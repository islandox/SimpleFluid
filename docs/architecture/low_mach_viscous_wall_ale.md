# Low-Mach Viscous Wall Momentum and Planar ALE Contract (Phase 1)

This document specifies the Phase 1 architectural contract for enabling laminar viscosity, physical wall velocity boundary conditions, and prescribed closed planar ALE inside `SimpleFluid::Reacting::LowMachMixtureSolver`.

It is the first phase of the broader Low-Mach multiphysics extension roadmap (Phase 1: closed viscous wall/ALE momentum -> Phase 2: sectional EQMOM native main-loop binding -> Phase 3: vented free surface and top bubble escape -> Phase 4: `ThermalStepParticipant` / `VesselThermal` wall energy -> Phase 5: on-demand variable-density SST/SST-SAS -> Phase 6: combined qualification and coupled v14 restart).

## 1. Scope and Explicit Non-Goals

### In Scope (Phase 1)

- Opt-in viscous wall momentum configuration on `LowMachMixtureSolver::Options` for fixed grids and planar ALE. Supported geometry includes orthogonal native grids and admitted extruded affine-Z `MultiRegionMesh` composites with nonorthogonal faces.
- Full conservative Newtonian deviatoric stress $\boldsymbol{\tau} = \mu \left(\nabla \mathbf{u} + (\nabla \mathbf{u})^T - \frac{2}{3}(\nabla \cdot \mathbf{u})\mathbf{I}\right)$ with explicit zero bulk viscosity ($\mu_b = 0$) in `VariableDensityMomentumEquation` / `VariableDensityMomentumDriver` and Low-Mach momentum assembly.
- Per-patch physical velocity boundary policy supporting stationary no-slip walls, slip walls, prescribed tangential sliding walls (for fixed impermeable shear verification), and moving no-slip planar caps whose normal velocity matches the certified ALE swept rate $w_f / A_f$.
- Exact discrete wall viscous traction impulse accounting as an independent channel in the global physical momentum balance and separate moving-wall viscous work diagnostics.
- Extraction of Low-Mach viscous momentum, wall boundary, and traction impulse helpers into hidden `src/solvers/details/` translation units to keep `LowMachMixtureSolver.cc` modular and protect the ELF export ceiling.
- Full preservation of legacy inviscid/slip behavior and existing negative controls when the opt-in viscous wall policy is not selected.

### Explicitly Deferred (Gated Until Later Phases)

- Open/vented free surfaces, top pressure outlets, and top-surface bubble escape (Phase 3).
- `ThermalStepParticipant` / `VesselThermal` exterior wall heat exchange (Phase 4).
- Turbulence models (`TurbulenceSolveDriver`, `WallDistanceSolveDriver`, SST / SST-SAS) (Phase 5).
- Sectional EQMOM native phase binding in `LowMachMixtureSolver` (Phase 2).
- Viscous dissipation heating feedback into EOS phase internal energy (Phase 1 retains the declared low-dissipation thermal contract and reports viscous/wall mechanical work separately from EOS pressure work and phase internal energy).
- General nonorthogonal mesh families outside the admitted extruded composite topology.

## 2. Configuration and Patch Velocity Policy

### Legacy Default Compatibility

`LowMachMixtureSolver::Options` must default to the existing legacy inviscid/slip wall behavior so that all existing tests and negative controls (including prescribed closed ALE rejection of nonzero viscosity under the legacy policy in `testLowMachQbmmPlanarALE`) remain strictly unchanged.

### Opt-In Viscous Wall Policy

`LowMachMixtureSolver::Options::wall_momentum` is a value-semantic
`WallMomentumOptions` with `policy`, `stress`, and a name-keyed
`std::map<std::string, WallPatch> patches`. Each `WallPatch` contains its
`WallVelocityCondition condition` and a constant `Vector tangential_velocity`
in m/s. A default-constructed patch is stationary no-slip. The default
configuration has an empty patch map.

- **Policy Mode**:
  - `LegacyInviscidSlip` (default): reproduces existing behavior identically (homogeneous Neumann component diffusion on fixed grids, `inviscid_required = true` on prescribed planar ALE and planar QBMM restore, zero wall viscous impulse).
  - `PhysicalViscousWalls`: admits finite nonnegative mixture viscosity $\mu \ge 0$ on both fixed grids and prescribed closed planar ALE, enforces per-patch velocity boundary conditions, enables the configured viscous stress model, and records exact discrete wall viscous traction impulses.
- **Viscous Stress Form** (under `PhysicalViscousWalls`):
  - `FullNewtonianDeviatoric` (default under `PhysicalViscousWalls`): $\boldsymbol{\tau} = \mu \left(\nabla \mathbf{u} + (\nabla \mathbf{u})^T - \frac{2}{3}(\nabla \cdot \mathbf{u})\mathbf{I}\right)$ with explicit $\mu_b = 0$.
  - `LaplacianOnly` (diagnostic/comparison mode): $\boldsymbol{\tau} = \mu \nabla \mathbf{u}$.
- **Per-Patch Velocity Condition**:
  - `Slip`: impermeable wall ($\phi_c^{\mathrm{abs}} = w_f$, zero normal velocity relative to the wall) with zero tangential viscous traction. On axis-aligned faces, normal velocity is Dirichlet $u_n = u_{w,n}$ and tangential components are homogeneous Neumann ($\partial_n u_\tau = 0$). Oblique slip walls are rejected collectively.
  - `NoSlip`: stationary solid wall with physical material velocity $\mathbf{u}_w = \mathbf{0}$ on all three components. **Planar ALE invariance rule**: mesh vertices sliding tangentially along a stationary sidewall during planar mesh stretching do **not** impart a tangential material velocity to the fluid ($\mathbf{u}_w = \mathbf{0}$ and $w_f = 0$ on stationary sidewalls).
  - `MovingCapNoSlip`: moving upper planar cap (only valid on the moving planar cap faces whose outward normal aligns with the active planar motion axis). Tangential velocity equals the configured tangential lid velocity (default $\mathbf{0}$), and normal velocity equals the certified swept face velocity $u_{w,n} = w_f / A_f^{\mathrm{trial}}$ (matching $\phi_c^{\mathrm{abs}} = w_f$ and zero relative flux).
  - `PrescribedTangentialWall`: fixed impermeable wall with prescribed tangential velocity $\mathbf{u}_{w,\parallel}$ (strictly validated to satisfy $|\mathbf{u}_w \cdot \mathbf{n}_f| = 0$ within machine roundoff on every owned face of the patch).

### Collective Validation and Viscosity Law Rules

- All patch names, policy enums, and prescribed wall velocities must agree across all MPI ranks, including empty cell owners.
- Unknown patch names or exterior boundary faces missing a resolved patch condition under `PhysicalViscousWalls` must fail collectively before any state or geometry mutation.
- Periodic faces on the supported orthogonal paths use interior couplings.
  Physical viscosity on those paths uses the weighted transport operator's exact
  orthogonality predicate. The extruded composite path requires finite, positively
  oriented face geometry in each accepted and trial frame. Both use the two-point
  component diffusion matrix. The composite path adds the nonorthogonal diffusion
  correction to the momentum force. Planar ALE requires the corresponding native
  motion capability.
  Every upper-cap face with nonzero prescribed displacement must select
  `MovingCapNoSlip`, and the policy rejects that condition on any other face.
  A vented cap instead requires `MovingFreeSurfaceCap` on its complete area.
  Zero-displacement prescribed steps can use stationary wall conditions.
- Molecular dynamic viscosity $\mu$ continues to be evaluated via `mixture_transport_detail::dynamic_viscosity`: a single occupied phase may supply its EOS viscosity, while occupied viscous multiphase mixtures require an explicit `Options::mixture_dynamic_viscosity` callback.
- `PhysicalViscousWalls` admits finite nonnegative mixture viscosity during
  planar previews. In-memory checkpoints retain both wall diagnostics. Portable
  discrete QBMM archives with physical walls carry a wall capability flag, the
  exact stress form and patch configuration, the material provider binding,
  and both wall diagnostics. Supplied EOS and viscosity laws use the existing
  declared portable identities. A different wall policy, stress form, patch
  configuration, or provider binding rejects before geometry staging. Existing
  archives retain their original encoding and inviscid planar validation.

## 3. Discrete Newtonian Stress and Momentum Assembly

### Semi-Discrete Conservation Equation

For each owned cell $c$ over timestep $\Delta t$ on control volume $V_c^n \to V_c^{n+1}$ (with $V_c^{n+1} = V_c^n$ on fixed grids), the carrier velocity $\mathbf{u}_c$ satisfies:

$$\frac{\rho_c^{n+1} V_c^{n+1} \mathbf{u}_c^{\mathrm{pred}} - \rho_c^n V_c^n \mathbf{u}_c^n}{\Delta t} + \sum_{f \in \partial c} \left(\dot{m}_f^{\mathrm{rel}} \mathbf{u}_{c,f}^{\mathrm{upw}} + \dot{m}_f^{\mathrm{sym}}(\mathbf{u}_c^{\mathrm{pred}} - \mathbf{u}_{\mathrm{nb}}^{\mathrm{pred}})\right) - \sum_{f \in \partial c} \mathbf{T}_{f,\mathrm{impl}}(\mathbf{u}^{\mathrm{pred}}, \mathbf{u}_w) = V_c^{n+1} \mathbf{f}_c + \sum_{f \in \partial c} \mathbf{T}_{f,\mathrm{deferred}}(\mathbf{u}^*)$$

where:
- $\dot{m}_f^{\mathrm{rel}}$ is the exact owner-oriented relative physical mass flux (kg/s) and $\dot{m}_f^{\mathrm{sym}} \ge 0$ is the bidirectional counterflow rate (zero on physical boundaries).
- $\mathbf{f}_c$ retains the existing physical drift-momentum change, pressure gradient, and external/body force density (including exact balanced hydrostatic cancellation when `body_acceleration` is active).
- $\mathbf{T}_{f,\mathrm{impl}}$ is the implicit componentwise traction assembled by `FVM::TransportSystemFactory`. For owner area vector $\mathbf{S}$ and displacement $\mathbf{d}$ it is $\mu_f (\mathbf{S}\cdot\mathbf{d}) \Delta\mathbf{u}^{\mathrm{pred}}/|\mathbf{d}|^2$. Interior faces use the displacement and velocity increment from owner to neighbor. Dirichlet faces use the owner-to-wall displacement and the increment from owner to material wall velocity. Neumann components on slip faces have zero implicit traction. Resolved SST patches use owner molecular viscosity. Other wall patches use owner momentum diffusivity.
- The deferred traction is evaluated on the synchronized current outer-corrector velocity iterate $\mathbf{u}^*$, starting from accepted $\mathbf{u}^n$. It includes the cross-component traction for `FullNewtonianDeviatoric`.
  $$\mathbf{T}_{f,\mathrm{cross}}(\mathbf{u}^*) = A_f \, \mu_f \left((\nabla \mathbf{u}^*)_f^T - \frac{2}{3}(\nabla \cdot \mathbf{u}^*)_f \mathbf{I}\right) \cdot \mathbf{n}_f$$
- The deferred traction also includes componentwise $\mu_f (\nabla \mathbf{u}^*)_f \mathbf{S}_\perp$ on composites for both stress forms, where $\mathbf{S}_\perp = \mathbf{S}-\mathbf{d}(\mathbf{S}\cdot\mathbf{d})/|\mathbf{d}|^2$. The two-point and deferred terms use the same face viscosity. Their combined componentwise traction recovers the full normal derivative when the corrected iterate is fixed.

### Conservation, Interpolation, and Convergence Invariants

1. **Exact Interior Telescoping**: On every interior face $f$, compute one canonical owner-oriented face tensor $(\nabla \mathbf{u}^*)_f$ and face viscosity $\mu_f$ using the exact same face interpolation rule as the implicit diffusion operator. Use the FVM distance-weighted harmonic interpolation for viscosity, including
   its zero-viscosity limit, and distance-weighted linear interpolation for the
   gradient. Import the owner-computed face traction onto the overlap map.
   Apply $+\mathbf{T}_{f,\mathrm{deferred}}$ to owner $L$ and $-\mathbf{T}_{f,\mathrm{deferred}}$ to neighbor $R$. Deferred interior tractions cancel in the global momentum balance up to floating-point roundoff.
2. **Boundary-Consistent Velocity Gradient**: Reconstruct each velocity component with the native
   boundary-aware least-squares stencil. On composite interior faces, constrain
   the interpolated gradient along the centroid displacement to reproduce the
   velocity increment. At a Dirichlet wall, retain the fitted tangential
   derivatives and set the normal derivative so the gradient reproduces the
   material wall increment along the owner-to-face displacement. Set the normal
   derivative and total tangential traction to zero for the tangential
   components of a slip face.
   - Linear Couette profiles reproduce exact constant shear without boundary-layer distortion.
   - Rigid-body rotation $\mathbf{u} = \boldsymbol{\omega} \times \mathbf{r}$ yields $(\nabla \mathbf{u} + (\nabla \mathbf{u})^T) = \mathbf{0}$ and $\nabla \cdot \mathbf{u} = 0$, giving zero net viscous traction.
3. **Outer Corrector Convergence**. With positive viscosity and deferred traction,
   normalize the maximum componentwise change between the lagged and projected
   velocity by the global maximum velocity component over both iterates and the
   material walls. Exactly orthogonal composites retain the two-point
   Laplacian solve. On skew composites, also evaluate the difference between the net
   deferred forces per cell at the projected and lagged velocities. Normalize by
   the cell inertia $\rho_c V_c^{n+1}/\Delta t$ times the same velocity scale. The
   maximum of these errors must satisfy the smaller of `volume_relative_tolerance`
   and `conservation_relative_tolerance`. The component solve separately checks
   the true residual with the lagged right-hand side.
4. **Pressure Projection**. The absolute carrier flux is $w_f$ on moving caps and zero on stationary walls.

## 4. Wall Traction Impulse, Momentum Budget, and Work Diagnostics

### Exact Discrete Wall Viscous Impulse

After `VariableDensityMomentumDriver::advance` converges to $\mathbf{u}^{\mathrm{pred}}$ (immediately before pressure projection), evaluate the exact discrete viscous traction force exerted **by exterior walls on the fluid** on each owned exterior boundary face $f$:

$$\mathbf{J}_{w,f} = \Delta t \left(\mathbf{T}_{f,\mathrm{impl}}(\mathbf{u}^{\mathrm{pred}}, \mathbf{u}_{w,f}) + \mathbf{T}_{f,\mathrm{deferred}}(\mathbf{u}^*)\right)$$

using the same FVM wall coefficient
$\mu_{w,f} A_f(\mathbf{n}_f\cdot\mathbf{d}_{cf})/(\mathbf{d}_{cf}\cdot\mathbf{d}_{cf})$
and boundary value that entered the momentum solve. Reuse the deferred traction
stored during that corrector. Accumulate $\mathbf{J}_{\mathrm{wall,visc}} = \sum_{f \in \partial\Omega} \mathbf{J}_{w,f}$ using `CompensatedSum<double>` (reducing across all ranks collectively, including empty owners).

### Physical Momentum Conservation Ledger

Extend the global physical momentum balance check in `LowMachMixtureSolver` to include $\mathbf{J}_{\mathrm{wall,visc}}$ as an **explicit, separate channel**:

$$\mathbf{r}_{\mathrm{mom}} = \left(\mathbf{P}^{n+1} - \mathbf{P}^n\right) - \mathbf{J}_{\mathrm{ext}} - \mathbf{J}_{\mathrm{pressure}} - \mathbf{J}_{\mathrm{wall,visc}}$$

where $\mathbf{P} = \sum_c \left(M_c \mathbf{u}_c + \sum_a \mathbf{D}_{p,c,a}\right)$ and $\mathbf{J}_{\mathrm{ext}} = \mathbf{J}_{\mathrm{body}} + \mathbf{J}_{\mathrm{other}}$ remains split when balanced forcing is active.

- Expose `Vector wall_viscous_impulse{}` and `double moving_wall_viscous_work_J = 0` on `LowMachMixtureSolver::Diagnostics` (computed as $\sum_{f \in \partial\Omega} \mathbf{J}_{w,f} \cdot \mathbf{u}_{w,f}$).
- Never fold `wall_viscous_impulse` into `external_impulse` or `pressure_impulse`, and never fold `moving_wall_viscous_work_J` into `pressure_work` or the EOS internal-energy conservation residual.
- Under `LegacyInviscidSlip`, `wall_viscous_impulse` and `moving_wall_viscous_work_J` remain identically zero.
- Under hydrostatic rest with stationary walls and $\mu > 0$, the reacting
  controller's split body impulse uses the balanced pressure reconstruction.
  An exactly balanced initial column retains zero velocity and zero viscous
  wall impulse.

## 5. Module Decomposition and ABI Hygiene

- The existing `VariableDensityMomentumEquation::StepInputs` callbacks
  `boundary`, `boundary_value`, and `force` supply the wall closure and
  conservative deferred traction to the componentwise momentum driver.
- The hidden `LowMachViscousMomentum.hh` and `LowMachViscousMomentum.cc`
  supply wall validation, boundary callbacks, deferred traction, and the wall
  impulse and work ledger. They belong to the solver target and use
  `SIMPLEFLUID_SOLVERS_LOCAL` visibility.
- Keep `LowMachMixtureSolver.hh` additions minimal (value-type configuration structs/enums and diagnostic fields only) to protect the ELF export ceiling checked by `simplefluid_elf_export_boundary` and `CheckFvmExports.cmake`.

## 6. Verification Gates (Phase 1 Exit Criteria)

All Phase 1 tests run in `build/gcc` (`GCC-Debug`, `SIMPLEFLUID_DEBUG_SYMBOLS=OFF`) with serial, 2-rank MPI, and 4-rank MPI execution (verifying actual rank counts and zero skipped/omitted tests).

### New Focused Regression Suite (`testLowMachViscousWallALE`)

1. **Couette Shear (Fixed Grid, Serial & MPI-2 across shear gradient)**: Prescribed tangential wall velocity on opposite faces, constant $\mu > 0$; verifies exact linear steady velocity profile, equal-and-opposite wall traction impulses at steady state, exact transient physical momentum balance (`momentum_error` within tolerance), and exact `moving_wall_viscous_work_J`.
2. **Rigid-Body Rotation (Fixed Grid, Serial)**: Rotating boundary velocity $\mathbf{u}_w = \boldsymbol{\omega} \times \mathbf{r}$ with constant $\mu > 0$; verifies `FullNewtonianDeviatoric` yields zero net viscous force and preserves the solid-body velocity field (explicitly distinguishing it from `LaplacianOnly`).
3. **Variable-$\mu$ Cross-Shear (Fixed Grid, Serial & MPI-2)**: Spatially varying $\mu$ with non-constant shear where $\nabla \cdot (\mu (\nabla \mathbf{u})^T)$ is strictly nonzero; verifies `FullNewtonianDeviatoric` differs measurably from `LaplacianOnly` and closes global physical momentum balance across rank seams.
4. **Hydrostatic Rest with Viscosity (Fixed Grid, Serial)**: Uniform `body_acceleration`, stationary `NoSlip` walls, nonzero $\mu > 0$; verifies $\mathbf{u} = \mathbf{0}$, `wall_viscous_impulse == 0`, exact hydrostatic pressure gradient balance, and exact mass/energy conservation.
5. **Prescribed Planar ALE Expansion & Compression with Viscosity + No-Slip Walls (Serial & MPI-4 with Empty Owner)**:
   - Moving upper cap (`MovingCapNoSlip`), stationary sidewalls and bottom (`NoSlip`), nonzero $\mu > 0$, tested for both expansion and compression and both signs of pressure perturbation.
   - Verifies sliding mesh vertices on stationary sidewalls impart zero tangential fluid velocity.
   - Verifies exact mass, internal-energy/pressure-work, and physical-momentum-with-wall-impulse budgets, and separate `pressure_work` vs. `moving_wall_viscous_work_J`.
   - Verifies empty-owner rank participation in MPI-4.
6. **Late-Failure Rollback Oracle (MPI-2 / MPI-4)**: Inject a rank-local viscosity-law failure after planar ALE geometry staging; verify collective rollback restores accepted geometry epoch, velocity, absolute flux, and state identically, and that a subsequent retry matches an uninterrupted control run.
7. **Legacy Negative Control & Capability Rejection**: Verify `LegacyInviscidSlip` continues to reject nonzero viscosity on prescribed planar ALE (`testLowMachQbmmPlanarALE` unmodified), and verify collective rejection of missing/unknown patch names, non-tangential prescribed fixed-wall velocity, and invalid `MovingCapNoSlip` placement on stationary walls. The portable test also checks matched wall diagnostics and rejects mismatched wall policy or stress form before geometry mutation.
8. **Composite Rotation (Fixed Grid, Serial, MPI-2 and MPI-4)**. Two joined extruded prisms have skew interior and exterior faces. Rigid rotation retains the same velocity and yields zero wall impulse. The full deviatoric stress gives zero wall power. The componentwise Laplacian gives the independent result $2\mu\omega^2 V$ for angular speed $\omega$. The MPI cases place the interface across a rank cut, with empty owners in the four-rank case.
9. **Moving Annular Cap (Serial, MPI-2 and MPI-4)**. The annular mesh includes bulk prisms and mitered corners. Expansion and compression reverse the tangential lid velocity and corresponding impulse. The lid performs positive viscous work in each case. The accepted cap sweep equals polygonal cap area times displacement. A rank-local viscosity failure after staging restores the accepted motion frame and coupled state, and a retry reproduces the successful preview.

The rotation test samples a square with one cell in the rotation plane, so
all four wall-face centroids admit the prescribed tangential rigid-body
velocity. The symmetry gives zero resultant for both stress forms. The
independent face-power sum distinguishes zero deviatoric stress from the
nonzero Laplacian stresses. The ALE test also checks a one-cell analytical
momentum solution that includes stationary sidewall damping.

### Existing Regression & ABI Gates

- Existing Low-Mach and momentum tests: `testLowMachMixtureSolver`, `testLowMachPlanarALE`, `testLowMachALEConservation`, `testLowMachPressureContracts`, `testLowMachQbmmPlanarALE`, `testLowMachSourceContracts`, and variable-density momentum unit tests (serial and registered MPI tests).
- ABI/export verification: `simplefluid_elf_export_boundary` (and `CheckFvmExports` if `src/FVM` is touched).
- Code formatting (`.clang-format` on touched lines/files) and clean `git --no-optional-locks diff --check`.
