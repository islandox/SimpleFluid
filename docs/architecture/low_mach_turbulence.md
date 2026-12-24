# Low-Mach Variable-Density Mixture SST and SST-SAS Contract (Phase 5)

This document defines the Phase 5 architectural contract for opt-in,
variable-density Reynolds-averaged turbulence (`SSTKOmega` and `SSTKOmegaSAS`)
inside `SimpleFluid::Reacting::LowMachMixtureSolver` and
`ReactingMixtureCoupler`.

## 1. Scope and Admission Boundaries

### In Scope (Phase 5)

- **Zero-overhead opt-in (`Options::turbulence`):** When
  `options.turbulence.model == TurbulenceModelType::Laminar` (the default),
  `LowMachMixtureSolver` allocates zero turbulence fields, caches, linear
  solvers, or workspaces, performs zero turbulence halo exchanges, wall-distance
  solves, or per-step reductions, leaves `Diagnostics::turbulence` disengaged,
  and executes bitwise identical numerics to Phase 4.
- **Admitted turbulence closures:** `TurbulenceModelType::SSTKOmega` (Menter
  1994 SST $k$-$\omega$) and `TurbulenceModelType::SSTKOmegaSAS` (with
  `SSTSASOptions::enabled` dynamically toggling SAS scale-adaptive production;
  when `sas.enabled == false`, reproduces `SSTKOmega` identically).
- **Admitted wall treatments:** `TurbulenceWallTreatmentType::None` (default;
  configured `k`/`omega` boundary conditions or homogeneous Neumann) and
  `TurbulenceWallTreatmentType::ResolvedLowReSST` ($k_{\mathrm{wall}}=0$,
  $\omega_{\mathrm{wall}} = 60\nu/(\beta_1 d^2)$ on solid walls with molecular
  wall transport).
- **Admitted thermal & geometry modes:** Common-temperature equilibrium
  (`PhaseThermalMode::Equilibrium`) across fixed orthogonal native meshes,
  prescribed closed planar ALE (`PlanarMotion`), and Phase 3 vented
  free-surface planar ALE (`vented_surface`), alongside multiphase ordinary,
  QBMM, capillary, native EQMOM, and Phase 4 `VesselThermal` coupling.
- **Momentum and energy coupling ONLY:** Eddy viscosity $\mu_t = \rho\nu_t$
  augments momentum diffusion ($\mu_{\mathrm{eff}} = \mu_{\mathrm{lam}} + \mu_t$),
  isotropic Reynolds stress $-\nabla(\frac{2}{3}\rho k)$ enters momentum
  explicitly, and eddy thermal conductivity
  $k_t = \mu_t c_{p,\mathrm{mix}} / \mathrm{Pr}_t$ enters the common-temperature
  interior Fourier path. Species mass fractions and all QBMM/EQMOM moments remain
  strictly on their conservative transport operators without artificial turbulent
  diffusion.

### Collective Rejections and Explicitly Deferred Scope

- **Non-SST closures & non-SST wall treatments:** Other `TurbulenceModelType`
  variants ($k$-$\epsilon$, Standard/BSL $k$-$\omega$) and $k$-$\epsilon$ wall
  functions reject collectively at solver construction.
- **Separate-temperature mode:** `PhaseThermalMode::SeparatePhaseTemperatures`
  rejects collectively when turbulence is enabled.
- **Drift / relative slip:** Shared-velocity carrier flow is required.
  `SuppliedPhaseSlip`, `NodeDependentSlip` (`KineticEuler`), EQMOM
  `use_supplied_drift` / nonnull `eqmom_slip_laws`, and any nonzero cell
  `drift_velocity` reject collectively before transport or source evaluation.
- With turbulence enabled, `serialize_qbmm_restart` and
  `restore_qbmm_restart` reject collectively. The
  [coupled v14 restart](low_mach_coupled_qualification_and_restart.md)
  carries the accepted turbulence state.

The [turbulence state](../../src/solvers/details/LowMachTurbulence.cc)
owns the accepted snapshot and workspaces. The
[wall treatment](../../src/solvers/details/LowMachTurbulenceWalls.cc)
binds wall distance and boundary values to the active geometry.
[Transport](../../src/solvers/details/LowMachTurbulenceTransport.cc)
forms the lagged closure and advances the two weighted scalars. The
[Fourier path](../../src/solvers/details/LowMachTurbulenceFourier.cc)
uses the thermal conductivity of that closure on interior faces.

## 2. Density-Weighted Conservation Equations

### Transported Turbulence Scalars $(\rho k, \rho \omega)$

For every owned cell $c$ over interval $[t^n, t^n + \Delta t]$ with accepted
density $\rho_c^n$, trial density $\rho_c^{n+1}$, control volumes $V_c^n \to
V_c^{n+1}$, and exact owner-oriented relative mixture mass flux
$\dot{m}_f^{\mathrm{rel}}$ [kg/s], backward-Euler weighted transport advances
specific fields $(k^{n+1}, \omega^{n+1})$ from accepted $(k^n, \omega^n)$:

$$
\frac{\rho_c^{n+1} V_c^{n+1} \phi_c^{n+1} - \rho_c^n V_c^n \phi_c^n}{\Delta t}
+ \sum_{f \in \partial c} \dot{m}_f^{\mathrm{rel}} \phi_{c,f}^{\mathrm{upw}}
- \sum_{f \in \partial c} \left(\mu_{\mathrm{eff},\phi}\right)_f \frac{A_f^{\mathrm{trial}}}{d_f} (\phi_{\mathrm{nb}}^{n+1} - \phi_c^{n+1})
= V_c^{n+1} \left(S_{\phi,\mathrm{expl},c} - S_{\phi,\mathrm{impl},c} \phi_c^{n+1}\right),
$$

with $\phi \in \{k, \omega\}$, effective dynamic diffusivities
$\mu_{\mathrm{eff},\phi,c} = \mu_{\mathrm{lam},c} + \sigma_{\phi,c} \mu_{t,c}$
[Pa$\cdot$s], local kinematic molecular viscosity $\nu_c = \mu_{\mathrm{lam},c}/\rho_c$,
and density-weighted source/sink terms closed via `SSTKOmegaEquation` and
`SSTSASSource` (`Q_sas = 0` unless `SSTKOmegaSAS` with `sas.enabled`):

- $S_{k,\mathrm{expl}} = \min\!\left(\mu_t |S|^2,\; 20\,\beta^* \rho k \omega\right)$,
  $S_{k,\mathrm{impl}} = \rho \beta^* \omega$.
- $S_{\omega,\mathrm{expl}} = \rho \left(\gamma |S|^2 + \max(\mathrm{CD}_{k\omega}, 0) + Q_{\mathrm{SAS}}\right)$,
  $S_{\omega,\mathrm{impl}} = \rho \left(\beta \omega + \max(-\mathrm{CD}_{k\omega}/\omega, 0)\right)$.
- Matched ALE/density storage weights ($\rho_c^n V_c^n$ and $\rho_c^{n+1} V_c^{n+1}$)
  pairing the solver's exact $\dot{m}^{\mathrm{rel}}$ preserve spatially uniform
  $(k, \omega)$ across arbitrary uniform density/volume changes when velocity
  gradients vanish.
- Solved values are strictly bounded below by positive floors
  $(k_{\min}, \omega_{\min})$ with clipping counts and magnitude recorded on
  `TurbulenceDiagnostics::clipping`.

### Explicit Isotropic Reynolds Stress in Momentum

Isotropic Reynolds normal stress enters `VariableDensityMomentumDriver`
explicitly as a volumetric force density:

$$
\mathbf{f}_{k,c} = -\nabla\!\left(\frac{2}{3} \rho k\right)_c \quad [\mathrm{N/m^3}],
$$

computed using boundary-aware least-squares gradient reconstruction of the
product scalar $\frac{2}{3}\rho k$ (never $\rho\nabla k$). When $\rho k$ is
spatially constant with varying $\rho$ and homogeneous Neumann wall conditions,
$\mathbf{f}_{k,c} \equiv \mathbf{0}$ identically and hydrostatic rest is
preserved.

- $\frac{2}{3}\rho k$ is **never** added to EOS thermodynamic pressure $p_0$ or
  mechanical pressure $\pi$.
- The integrated impulse $\mathbf{J}_k = \sum_c \Delta t V_c^{\mathrm{trial}}
  \mathbf{f}_{k,c}$ is tracked explicitly in
  `TurbulenceDiagnostics::reynolds_stress_impulse` and deducted cleanly in the
  global physical momentum balance without contaminating `pressure_impulse` or
  `external_impulse`.

### Common-Temperature Eddy Thermal Conductivity and Interior Fourier Path

Each occupied cell evaluates eddy conductivity:

$$
k_{t,c} = \frac{\mu_{t,c}\, c_{p,\mathrm{mix},c}}{\mathrm{Pr}_t} \quad [\mathrm{W/(m\cdot K)}],
$$

where $\mathrm{Pr}_t > 0$ is `turbulence.turbulent_prandtl_number` and
$c_{p,\mathrm{mix},c}$ is either the declared
`turbulence.mixture_specific_heat_capacity` closure / constant or the
temperature derivative of cell enthalpy per unit mass at fixed carrier pressure
$\sum_a \partial_T(U_{c,a}+p_{\mathrm{carrier}}V_{c,a})/\sum_a m_{c,a}$.
Discrete QBMM and sectional EQMOM use their family thermodynamics at the
Laplace-shifted bubble pressures. The turbulent Fourier corrector uses the
same family enthalpy derivative for its cell heat capacity.

During a coupled height update the first exchange on the new frame can use
the preceding iterate's owned cell conductivity as a lagged guess. The
solver synchronizes the guess, rebuilds face conductances on the new mesh
and evaluates the closure again before checking convergence. The accepted
state remains the starting point for $k$ and $\omega$. Wall distance stays
bound to its geometry epoch. A cold retry discards the conductivity guess.

- On every owned interior (and periodic/azimuthal-seam) face $f$, canonical
  harmonic interpolation yields $G_{t,f} = k_{t,f} A_f^{\mathrm{trial}} / d_f^{\mathrm{trial}}$
  and pairwise energy transfer $Q_{t,f} = \Delta t\, G_{t,f} (T_L - T_R)$.
- Exterior boundary faces carry $G_{t,f} = 0$: physical wall heat exchange is
  owned solely by adiabatic insulation or Phase 4 `VesselThermal`.
- $(-Q_{t,f}, +Q_{t,f})$ transfers internal energy strictly within the
  common-temperature internal-energy budget, telescoping to global zero energy
  creation across MPI rank boundaries. Any nonzero conductance difference enters
  the coupled linear Fourier corrector (`LowMachFourierThermal`) alongside user
  Fourier contact conductances and stiff `VesselThermal` wall conductances until
  $T_{\mathrm{recovered}} = T_{\mathrm{guess}}$ within tolerance.

The eddy heat check compares the recovered and lagged signed packets
using the larger of their two $G_t\Delta t\max(|T_L|,|T_R|)$ scales and
`thermal_relative_tolerance`. The adjacent temperature changes must
also converge. These checks belong to the turbulence closure. They do
not create molecular face or gross-event trace entries.

## 3. Solid-Wall-Only Poisson Distance and Geometry-Epoch Caching

Wall distance $d_w > 0$ (unless overridden by `initial_wall_distance`) is
reconstructed via `WallDistanceSolveDriver` solving $-\nabla^2 \psi = 1$ with
$\psi = 0$ exclusively on solid wall boundary patches:

- Automatic wall set under `PhysicalViscousWalls`: union of patches with
  `NoSlip`, `PrescribedTangentialWall`, or `MovingCapNoSlip`.
- `Slip` boundaries and any Phase 3 `MovingFreeSurfaceCap` top boundary receive
  homogeneous Neumann conditions ($\partial_n \psi = 0$) and are collectively
  rejected if explicitly placed into `wall_distance_boundaries` or
  `wall_options.boundary_names`.
- Results are keyed by `(geometry_epoch, sorted_wall_names, options)` in a
  bounded epoch cache, preventing redundant Poisson solves across outer
  correctors on fixed geometry while refreshing cleanly when planar ALE or
  vented surface height trials change mesh geometry.
- Empty cell-owner ranks and ranks without local solid wall faces participate
  uniformly in all collective validations, linear solves, and reductions.
  Construction agrees on optional-input presence and wall-list sizes before
  branching on them. Scalar boundary gradients finish local evaluation and a
  collective error check before either gradient halo import.

On resolved SST patches, scalar diffusion and both momentum stress terms use
the molecular viscosity at the face. Interior momentum diffusion continues to
use effective viscosity. The wall impulse and work use the face coefficient
and explicit traction assembled in momentum.

## 4. Lagged-by-One-Accepted-Step Transaction, Multi-Preview, and SST-SAS

1. **Trial Convergence (Lagged Closure):** Before outer correctors begin,
   `begin_preview` resolves/caches trial-epoch solid wall distance $d_w^{\mathrm{trial}}$
   without modifying accepted $(k^n, \omega^n)$. Across outer flow, surface, and
   thermal iterations, $\nu_t$, $\mu_t = \rho \nu_t$, $\mu_{\mathrm{eff}} =
   \mu_{\mathrm{lam}} + \mu_t$, $k_t = \mu_t c_{p,\mathrm{mix}}/\mathrm{Pr}_t$,
   and $-\nabla(\frac{2}{3}\rho k^n)$ are evaluated from accepted $(k^n, \omega^n)$
   and current recovered density/viscosity on trial geometry.
   On fixed grids with physical viscous walls, once all material and pressure
   checks pass, the solver can hold the material guess, mechanical pressure and
   face flux fixed while updating the velocity used for deferred stress. This
   keeps roundoff in the EOS volume target from driving successive projections
   near rest. Each such corrector consumes the normal budget, repeats transport,
   sources and projection, and must pass the same relative velocity and physical
   checks. A failed material check resumes the full coupled update.
2. **Post-Convergence Scalar Advance:** Once outer continuity, volume, momentum
   cross-stress, thermal, and source residuals converge for that trial, $(\rho k,
   \rho \omega)$ advance **once** from accepted $(k^n, \omega^n)$ using the final
   converged velocity $\mathbf{u}^{\mathrm{trial}}$ (gradient & vector Laplacian on
   trial-epoch geometry with `SSTSASSource::filter_width(V^{\mathrm{trial}})`),
   converged mass flux $\dot{m}^{\mathrm{rel}}$, accepted storage $\rho^n V^n$,
   and trial storage $\rho^{n+1} V^{n+1}$.
   The velocity gradient and SAS Laplacian share the momentum wall conditions.
   At a moving free-surface cap the normal velocity is the certified swept
   volume rate divided by face area, with homogeneous Neumann tangential components.
3. **Preview Isolation & Atomic Commit/Rollback:** The candidate $(k^{n+1},
   \omega^{n+1}, \nu_t, \mu_t, k_t, d_w, \mathrm{SAS})$ snapshot is stored on
   `Trial` (`CellState` + `TurbulenceDiagnostics`), and accepted turbulence state
   and fields are restored before `preview*()` returns or throws. Retaining two
   previews and committing the first publishes its exact retained turbulence
   candidate cleanly without re-solving; `Checkpoint`/`restore` round-trip
   accepted turbulence state atomically.
