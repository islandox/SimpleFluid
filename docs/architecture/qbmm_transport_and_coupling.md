# QBMM Transport, Forcing, and Flow Coupling Contract

This contract governs spatial transport integrators, body forcing, coupled Fourier thermal correctors, prescribed planar ALE, and `BulkGas` pool runtime coupling for QBMM/EQMOM families inside `LowMachMixtureSolver` and `ReactingMixtureCoupler`.

## Capability Matrix

| Selection | Supported Scope | Explicitly Rejected |
| --- | --- | --- |
| **Native mesh & boundaries** | Closed, supported orthogonal native geometry with one carrier pressure and equilibrium temperature; prescribed fixed-topology planar ALE on Cartesian X/Y/Z, nonperiodic cylindrical axial Z sector, and `SemiStructuredXY_Z` axial Z (nonperiodic, zero mixture viscosity, native slip walls) | Nonorthogonal grids, open-reservoir face transport, general ALE/remap, AMR |
| **Velocity & integrators** | `NativeImplicit` with `SharedCarrier` (default) or `SuppliedPhaseSlip`; `KineticEuler` + `NodeDependentSlip` on fixed/planar Cartesian and closed native/polygonal cylindrical vessels (axial cylindrical drift); `RealizableLinearSSPRK2` (`RealizabilityOnly` or `TvdMc`) with `SharedCarrier` or `SuppliedPhaseSlip` on fixed/planar Cartesian, native cylindrical, and cylindrical `SemiStructuredXY_Z`; carrier-grouped multi-RHS (`use_multi_rhs_transport`) or scalar opt-out for unbound phases | Independent phase momentum, steady assembly, BDF2, ordinary scalar high-order limiters |
| **Gravity / acceleration** | Optional uniform SI `body_acceleration` (including explicit zero forcing) on fixed `NativeImplicit`, fixed Cartesian `KineticEuler`, fixed `RealizableLinearSSPRK2`, fixed cylindrical `KineticEuler` (axial), and forced planar ALE (`NativeImplicit`, `RealizableLinearSSPRK2` `SharedCarrier`, `KineticEuler` without pool conversion) | Supplied-slip `RealizableLinearSSPRK2` under gravity; forced moving `BulkGas` pool conversion |
| **Family schema & sources** | One named fixed-composition family per dispersed gas phase; constructive birth, resize, disappearance, coalescence, breakup; `BulkGas` pool conversions under admitted modes; generic chemistry, face, and interphase stages on admitted unbound compartments | Variable composition, cross-family coalescence, unmigrated count-only state, selective/unpaired family material, legacy number laws touching bound families |
| **Thermal & capillarity** | Common temperature; mechanical gas-energy capillary closure on fixed/planar `NativeImplicit`, `RealizableLinearSSPRK2`, and `KineticEuler` (with explicit surface-tension law; identically zero law selects common-pressure path) | Separate phase/node temperatures, full interfacial surface energy, capillarity with pool conversion or count-only phases |

## Family Transport Integrators

### `NativeImplicit` (Backward-Euler Upwind)

Assembles one weighted-scalar backward-Euler first-order upwind operator per bound phase across catalog species moles, $H_0$, $H_2$, $H_3$, and signed internal energy (with $H_1$ derived from species). Unbound phases share carrier-grouped multi-RHS linear solves (`use_multi_rhs_transport`, `transport_multi_rhs`) or opt into scalar solves; bound families skip the carrier group and advance via persistent packed cell/face multivectors (`qbmm_block_transport`) through identical positive Jacobi sweeps.

- **Flux & Donor Rules:** `SharedCarrier` uses zero drift; `SuppliedPhaseSlip` reads phase-ordered `CellState::drift_velocity` (m/s). Each phase selects its own upwind donor without normalizing counterflow fractions; momentum consumes summed physical mass rates (kg/s) and drift momentum flux, while pressure work uses material-volume packets.
- **Residual & Subnormal Gates:** Nonzero endpoints must satisfy stored-matrix linear tolerance, local cell face balance, and closed-domain inventory `(64 + 2 * ranks) * epsilon` times old-plus-new stock magnitudes with no absolute floor. Nonzero subnormal concentrations/rates/sweeps pass a $1\epsilon$ relative check at power-of-two scale. Unreached vacuum stays exact zero.

### `KineticEuler` with `NodeDependentSlip`

Each bound family supplies an immutable MPI-free `QbmmNodeSlipLaw` (`LowMachQbmmCelata2007Slip.hh`, `LowMachQbmmAlgebraicSlip.hh`). On each substep, donor atoms evaluate $g_{d,a} = \phi_{c,f}^{\mathrm{abs}} + \mathbf{u}_{\mathrm{rel},d,a}\cdot\mathbf{A}_f$ using bulk donor volume, one-ring halo exchanges, and a global substep $h$ enforcing $\sum_{f\in c} h[\sigma_{cf} g_{c,a,f}]_+/V_c \le \texttt{kinetic\_cfl} \le 1$ (capped by `maximum_kinetic_substeps`).

- **Directional Packets:** Each active donor stream transfers count, moments, species, mass, internal energy, material work volume, and physical momentum $(\mathbf{u}_{c,d}+\mathbf{u}_{\mathrm{rel},d,a})$ together; coincident arrival recovers thermodynamic trace before subsequent donor use, and complete evacuation yields exact absence within $2\times$ reconstruction tolerance of gross work volume.
- **Cylindrical Vessels:** Fixed/planar native walled sectors, full azimuthal-seam annuli, and `SemiStructuredXY_Z` polygonal disks/annuli require strictly zero transverse $(x, y)$ node slip and axial acceleration; periodic azimuthal seams execute single-owner carrier transport and Fourier contacts.
- **Momentum & Anchored Pressure:** Carrier momentum uses symmetric two-cell mass rates $F^+\mathbf{u}_L - F^-\mathbf{u}_R$ and stores endpoint drift momentum $\mathbf{D}_p = \sum_a w_a x_a \mathbf{u}_{\mathrm{rel},a}$ (barycentric velocity reported without altering carrier authority). Pressure linearizes $F^V(\phi) = F^V(\phi_0) + \bar\theta(\phi - \phi_0)$ with symmetric half-weights at exact $g=0$ ties and `pressure_rounding_flux` representation correction.

### `RealizableLinearSSPRK2`

Explicit two-stage SSPRK(2,2) reconstruction over one-ring cell halos using bulk densities $B_i = Q_i/V_i$, derived $H_1$ slope, and common substep $\texttt{linear\_cfl} \le 1/2$ (`maximum_linear_substeps`).

- **Limiters & Trace Certification:** `RealizabilityOnly` certifies outgoing face traces and retained stock with one shared family limiter $\ell_i \in [0, 1]$ (unforced outgoing faces vs. forced `AllIncident` traces). `TvdMc` applies Darwish–Moukalled MC face-pair bounds across channels and cross-product specific-energy bounds over occupied stencil neighbors, plus whole-packet upstream returns (`linear_upstream_returned_packets`) below representability floors ($10^{-200}$ count/total moles, $10^{-220}$ active species).
- **Stage Packets & Pressure Anchoring:** Substeps contribute $h(F^{(1)} + F^{(2)})/2$ to interval receipts; tied zero-rate faces contribute half-branch pressure derivatives without transferring material; forced `AllIncident` runs check `maximum_linear_stage_residual` and `maximum_linear_step_residual` $\le 1$.

## Body Force, Hydrostatic Balance, and Coupled Fourier Corrector

- **Hydrostatic Pressure & Split Impulses:** Uniform `body_acceleration` (including explicit zero forcing) selects `CellPressureGradient::Interior` and interior hydrostatic edge residuals $r_f = \pi_R - \pi_L - \bar\rho_f g\cdot d_f$ (adding local $\rho_c g$ to $G_c\pi$, with zero static-wall flux). Each source candidate books one post-material $M_c g \Delta t$ in `CellSources::momentum`; split body, external, and pressure impulses are tracked separately without cross-cancellation. Stationary 1D/axial columns check that one pressure datum fits every cell's asymmetric binary64 rounding interval; unconditioned caloric recovery preserves exact stationary common-temperature seeds.
- **Fourier Thermal Corrector:** After a failed outer evaluation, the host solves $(C + \Delta t L_G)\delta T = C(T_{\mathrm{recovered}} - T_{\mathrm{guess}})$ within incident temperature bounds as a guess only, then restarts transport and sources from accepted inventories. Canonical face packets compare signed intervals using midpoint representable temperature bounds and Kelvin-radius sensitivity, booking one exact $(-Q_f, +Q_f)$ pair per contact (`SourceCorrectorExhausted` exposes winning witness traces on cap exhaustion). Forced linear transport engages quarter-step damping on late Fourier reversals (retained across correctors of the active trial).

## Prescribed Planar ALE and `BulkGas` Pool Coupling

- **Prescribed Planar ALE:** Certified swept volume rates $w_f$ satisfy $D_c w = (V_c^{n+1} - V_c^n)/\Delta t$. Families advance on mesh-relative fluxes $\phi_p^{\mathrm{rel}} = \phi_c^{\mathrm{abs}} + \phi_p^{\mathrm{slip}} - w$ using accepted-old and trial-new storage (`RealizableLinearSSPRK2` and `KineticEuler` interpolate stage volumes, centroids, and face areas between accepted and trial geometries). Moving walls enforce $\phi_c^{\mathrm{abs}} = w$ with zero relative transport; continuity enforces the full relative target and charges $-p(W^{\mathrm{final}} - W^{\mathrm{adv}})$ once. Previews own their geometry certificates and restore accepted epochs, wall history, and absolute fluxes on rollback or rejection.
- **`BulkGas` Pool Runtime:** `bulk_gas_conversion = true` with `Options::qbmm_bulk_gas_pool` admits `NativeImplicit` (`SharedCarrier` or `SuppliedPhaseSlip`) on fixed meshes (forced or unforced) and unforced planar ALE. Forced planar pools, `KineticEuler`, `RealizableLinearSSPRK2`, and capillarity reject pool conversion.

## Strict EQMOM Handoffs

The fixed and prescribed planar EQMOM entry points recover each family using the inversion version encoded in its schema. An application can supply a canonical stock from `make_eqmom_beta_birth_for_mean_mass` through an accepted source endpoint, or explicitly apply an accepted `propose_eqmom_mass_preserving_beta1` result before handing it to transport. Automatic runtime projection is disabled. Stage reconstruction, donor validation, and publication certify the supplied raw orders under the bound policy.

The v3 qualification fixtures cover fixed cubic-coordinate birth and reduction stocks in `NativeImplicit`, `KineticEuler`, and both SSPRK2 limiters. They check directional native species, kg and all raw orders, including retained donor stocks. A broadened v3 birth also supplies the closed planar piston with zero and active capillarity and the capillary-free absorbing-cap cases with kinetic or supplied linear drift. The piston fixtures check work volume, pressure work, accepted geometry epoch, and rollback after a kinetic callback rejects on one rank. These cases exercise the documented support combinations.

---

**Related Contracts:** [QBMM/EQMOM Kernel](qbmm_kernel.md) · [Restart & Reporting](qbmm_restart_and_reporting.md) · [Low-Mach Reacting Flow](low_mach_reacting_flow.md) · [QBMM Qualification](../verification/qbmm_qualification.md)
