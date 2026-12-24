# QBMM Transactions, Portable Restart, and Reporting Contract

This contract governs native QBMM/EQMOM state ownership, preview/commit transactions, portable archive compatibility (versions 1–13, with coupled multiphysics v14 in [low_mach_coupled_qualification_and_restart.md](low_mach_coupled_qualification_and_restart.md)), and collective diagnostic reporting.

## Native State Ownership and Checkpoints

- **Configuration & Initialization:** `Options::qbmm_families` supplies one slot per physical EOS phase (`nullptr` leaves unbound phases on count-only/bulk paths). Construction validates catalog/family fingerprints, phase bindings, reference masses, and linear tolerances collectively across all ranks (including empty owners). `State::qbmm_families` stores metadata while `qbmm_shape` owns $H_2, H_3$ per cell (disengaged on unbound phases, engaged zero on absent families). Count-only states migrate explicitly via `initialize_qbmm` (monodisperse or positive atom list matching species and count).
- **Preview & Commit Atomicity:** `Trial` owns candidate state, integrated source packets, `transport_snapshot()`, and inversion statuses. Multiple compatible previews from the same accepted generation may coexist; commit, initialize, restore, or ownership changes invalidate older trials. Commit publishes retained state, fluxes, diagnostics, and interval receipts atomically without re-invoking user kinetic, EOS, or target callbacks. Reacquire borrowed host/device views after publication.
- **In-Memory Checkpoints:** `checkpoint()` and `restore()` retain canonical state, generation, diagnostics, face-flux history, raw interval receipts, and motion history. `restore_qbmm_checkpoint` migrates a count-only solver's private checkpoint onto a live fixed mesh (use the reacting controller's overload when body acceleration is present so forcing history is preserved).

## Portable Restart Wire Matrix

The population schemas in `src/MoM` supply canonical schema data to the
restart implementations in `src/solvers/details`. The solver owns archive
encoding, partition binding, and accepted-state publication.

For v1–v12, [the archive definitions](../../src/solvers/details/qbmm_restart/Archive.hh)
and [configuration checks](../../src/solvers/details/qbmm_restart/Configuration.cc)
bind the payload tag to the transport scheme, geometry and physical providers.
The [writer](../../src/solvers/details/qbmm_restart/Write.cc) and
[reader](../../src/solvers/details/LowMachQbmmRestart.cc) share one order for
diagnostic records. Restore decodes each shard into a private candidate before
checking agreement across the communicator. Planar restore stages the archived
geometry, checks the physical state and prepares publication fields while the
motion can still roll back. Only a successful restore replaces the accepted
inventories and controller provenance.

`serialize_qbmm_restart()` and `restore_qbmm_restart()` are collective little-endian per-rank archives requiring the same partition and matching supplied physics (opaque EOS/viscosity callbacks must declare `ThermalLawIdentity` in `Options::qbmm_eos_law_identities` and `qbmm_mixture_viscosity_identity`). Prior raw interval receipts are unavailable after portable restore until a fresh step advances.

The live reacting solver lease reserves restart for the coupled v14 API when
a vessel thermal participant or vented surface is attached. Active turbulence
also requires coupled restart. Legacy portable entry points and count-only
checkpoint migration honor that ownership collectively. V14 keeps the discrete
QBMM report balances and retained controller metadata for any compatible legacy
re-export. The report marks omitted raw receipts
`UnavailableAfterPortableRestart` until the next accepted step.

| Version | Tags | Scope and Bound Metadata |
| --- | --- | --- |
| **v1–v4** | — | Legacy fixed-grid implicit; v2 adds shape-source residual, v3 adds shape-transport residual, v4 adds reacting-controller fingerprint & balances (still readable; v1–v3 lack controller stamp). |
| **v5** | — | Adds `Velocity` mode (`SharedCarrier` / `SuppliedPhaseSlip`), stored drift vectors, Fourier comparison bounds, and acceleration signature separation. |
| **v6** | — | Unforced `NativeImplicit` prescribed planar ALE (reference/accepted geometry, deformation controls, GCL tolerances, accepted wall interval, target policy). |
| **v7** | — | Unforced fixed Cartesian `KineticEuler` + `NodeDependentSlip` (node-law metadata, CFL/substep policy, endpoint node velocities, drift momentum, EOS volumes). |
| **v8** | — | Unforced fixed `RealizableLinearSSPRK2` with default `RealizabilityOnly` limiter (algorithm revision, CFL/substep cap, `SharedCarrier` vs `SuppliedPhaseSlip`). |
| **v9** | **3–7, 12–13** | **3:** fixed forced Cartesian `KineticEuler`; **4:** fixed forced `AllIncident` `RealizableLinearSSPRK2` (linear rev 1); **5:** fixed cylindrical `KineticEuler` (unforced/forced); **6:** fixed `TvdMc` SSPRK2 (linear rev 2, returned-packet count); **7:** unforced planar `RealizableLinearSSPRK2` (`PlanarLinear`); **12:** forced planar `NativeImplicit`; **13:** forced planar `RealizableLinearSSPRK2`. |
| **v10** | **8–11** | `BulkGas` pool conversion (`qbmm_bulk_gas_pool`, directional pool totals): **8:** fixed unforced `SharedCarrier`; **9:** unforced planar ALE; **10:** fixed forced modes; **11:** fixed unforced `SuppliedPhaseSlip`. |
| **v11** | **14–23** | Active capillarity (surface-tension law metadata/basis, zero-tension allowed): **14–15:** fixed `NativeImplicit`; **16–17:** fixed Cartesian/axial `KineticEuler`; **18–19:** fixed SSPRK2 (`RealizabilityOnly` / `TvdMc`); **20–21:** planar `NativeImplicit`; **22–23:** planar SSPRK2 (`RealizabilityOnly` / `TvdMc`). |
| **v12** | **24–27** | Prescribed planar `KineticEuler`: **24–25:** unforced/forced non-capillary; **26–27:** unforced/forced capillary. |
| **v13** | — | Piecewise EQMOM canonical schema revision 2 (per-segment coordinate tags, compact shape rows, omission indices). The receiver must match the encoded closure versions. The combinations include `{2, 2, 2}`, `{3, 2, 2}` and `{3, 2, 3}` for [native cubic Beta1](qbmm_kernel.md#native-cubic-beta1). Rejects v12 before receiver mutation. See [low_mach_reacting_flow.md#eqmom-restart-and-migration](low_mach_reacting_flow.md#eqmom-restart-and-migration). |
| **v14** | — | Coupled Low-Mach multiphysics envelope via `ReactingMixtureCoupler::{serialize,restore}_coupled_restart()` binding ordinary/QBMM/EQMOM state, `PhysicalViscousWalls`, planar/vented ALE + `Receiver`, external `VesselThermal` (`VesselThermalPortableSerializer`), and `SSTKOmega` / `SSTKOmegaSAS` turbulence. See [low_mach_coupled_qualification_and_restart.md](low_mach_coupled_qualification_and_restart.md). |

For [discrete families on affine composites](qbmm_transport_and_coupling.md#discrete-families-on-composite-meshes),
fixed kinetic transport uses the Cartesian tags in the table. Prescribed
kinetic and linear transport use their corresponding planar tags.

A prescribed discrete QBMM composite archive binds the target law, affine reference
interval, frozen region catalog and interfaces. On restore the motion
authority uses a private copy of those providers to reconstruct the
previous geometry at the archived elevation. It regenerates old and new
volumes, canonical sweeps and GCL diagnostics in the same arithmetic as
advancement. Exterior carrier fluxes must equal those represented sweeps
exactly. The reconstructed interval stays available for re-export to v14.
The receiver assigns a fresh current epoch and leaves the predecessor
without a process-local epoch.

Matching v13 archives with centered inversion retain the same compact rows, provider binding, and geometry frame as the legacy policy. Their canonical schema blob distinguishes the policies. Both directions of a policy mismatch reject during collective preflight before receiver state or geometry changes, including when the only mismatched shard belongs to an empty owner. A successful portable restore supplies the accepted stock and local geometry for the next step. In-memory planar restore publishes a fresh local geometry epoch to invalidate old views.

The schema blob stores every segment's kg endpoints. Changing an interior overlap changes the canonical bytes used in v13 restore preflight. Configuring exact equal endpoints preserves the corresponding hard-cut encoding. Legacy unlabeled pivots use the original Beta upper cuts for assignment.

For [intact planar escape](qbmm_transport_and_coupling.md#intact-escape-during-a-prescribed-planar-step),
set `EqmomRestartBinding::escape_policy` to the same value as the
advancement options and identify the cap in `transport_identity`.
The v13 payload tag uses bit `0x20` for intact bubbles. The default
leaves this bit clear and preserves the original archive encoding.
Both the tag and provider binding must agree before publication. The
caller checkpoints its receiver alongside the standalone state. Rebuild
C++ consumers for the extended option and restart aggregates.

For overlap chains, frozen film destinations record the original donor label, final label, count, and pre- and post-step kg. Thermal replay debits the original native moment block and credits the final blocks. It reconstructs each intermediate join's conditional crossing mass from the recorded endpoints and uses the exact cut mass at hard joins. The paired traffic contributes zero net family force. Directional kg and count remain separately observable across substeps, including when net count is zero.

Newborn cohorts and their positive rule cache live only inside one source
window. The accepted aggregate and chronological allocations supply the
thermal replay. A checkpoint, a rejected trial or a new Picard evaluation
carries no cohort array. The existing compact archive and schema bytes are
unchanged.

Qualification compares uninterrupted continuation against in-memory checkpoints and separate writer and reader processes for cubic, broadened v3 stocks. The portable comparison includes exact v13 bytes, directional packets, work and transport diagnostics. The in-memory comparison accounts for the intentionally advanced local epoch. The legacy v13 continuation, v12 rejection, and malformed-row controls remain in the same suite.

Both v13 and v14 bind the exact canonical EQMOM schema, including the native packing version, coordinates and overlap boundaries. Matching row widths alone cannot establish compatibility. Each compact row must use the schema width and valid segment indices for both omissions. A mismatch on one shard rejects collectively before state publication. Restoring a different basis requires a separate physical migration. Existing five-order archives retain their original encoding.

For tagged QBMM payloads that bind advancement controls, changing the
effective momentum or unbound carrier backend, preconditioner, reuse flag,
iteration budget or tolerance changes that binding. The existing
fingerprint remains unchanged for inherited or equivalent policies.
Batch layout, scalar versus grouped execution and verbosity remain outside
the legacy advancement fingerprint. Coupled v14 additionally checks those
execution controls in its full configuration blob.

## Reporting and Diagnostics

Live convergence reports expose separate `maximum_event_residual` and
`maximum_fourier_residual` values. In-memory checkpoints preserve both
and the corresponding evaluation traces. Portable archives retain the
stored event maximum and, where supported, the Fourier comparison bound
in joules. Older event maxima may include signed heat. The independent
Fourier residual and both traces are unavailable after portable restore
until a new interval supplies them. A stored uncertainty of zero alone
does not establish convergence of any individual contact.

When a discrete QBMM family shares the mixture with a separate sectional
family, the latter contributes to both dispersed and total gas fractions.
For active sectional capillarity, use the sum of the Laplace-shifted
bubble volumes. Mixture drift and barycentric velocity include each
sectional family's stored drift momentum once. Reporting never calls its
sample-slip law again.

Call `qbmm_report()` (accepted state) or `qbmm_report(trial)` (retained candidate) collectively on either `LowMachMixtureSolver` or `ReactingMixtureCoupler`. Reports are immutable value snapshots that evaluate constitutive properties at retained $(p, T)$ without invoking kinetic/population callbacks; foreign, stale, or rank-mismatched trial selections reject collectively.

| Report Section | Ownership, Units, and Semantics |
| --- | --- |
| **Canonical moments & densities** | `species_ids`, ordered `species_moles` (mol/cell), scaled `moments` ($H_0\text{–}H_3$, with $H_1$ from species), bulk `mass_moment_density_si[k]` ($\mathrm{kg}^k/\mathrm{m}^3$), and `binary64` diagnostics (quiet NaN if unrepresentable, exact zero on vacuum). |
| **Phase & mixture views** | Bulk vs. EOS-volume concentrations/densities, `carrier_velocity`, `mass_weighted_drift`, `barycentric_velocity`, dispersed/pool/passive/total gas fractions, and common cell temperature (disengaged phase fields on absence). |
| **Quadrature, capillarity & linear/kinetic stats** | Inversion rank, Jacobi conditioning, reconstruction residuals, equivalent-sphere radii/$d_{32}$, `closure_evaluated` vs `closure_validated = false`; capillary node pressures, surface energy, min stability margin, $V_b - W_{\mathrm{adv}}$; `linear_substeps`, `linear_stages`, `maximum_linear_cfl`, `linear_upstream_returned_packets`, `qbmm_block_transport`, `transport_multi_rhs`, `maximum_qbmm_source_substeps`, `qbmm_source_substep_retries`. |
| **Interval balances & policies** | Local Q1/pool event receipts, 18 gross family channels, `balanced_linear_pressure_policy`, `forced_linear_thermal_policy`, global species/mass/element/energy defects (with explicit external reservoir & pressure-work accounting). |

---

**Related Contracts:** [QBMM/EQMOM Kernel](qbmm_kernel.md) · [Transport & Coupling](qbmm_transport_and_coupling.md) · [Low-Mach Reacting Flow](low_mach_reacting_flow.md#eqmom-restart-and-migration) · [QBMM Qualification](../verification/qbmm_qualification.md)
