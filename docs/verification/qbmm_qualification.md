# QBMM and EQMOM Qualification Contract

This contract defines the numerical oracles, convergence gates, and distributed transaction/restart checks required to qualify QBMM and EQMOM implementations. Keep raw test logs, XML outputs, wall-clock timings, and reference shard inventories in local build artifacts.

## Verification vs. Physical Validation Policy

- **Numerical Qualification:** Passing unit, operator, and coupled-solver oracles establishes arithmetic accuracy, discrete conservation, moment realizability, and MPI/restart determinism for the supplied laws.
- **Physical Validation:** `closure_validated` remains `false` in the solver reports. Spatial or temporal convergence of quadrature moments does not validate empirical nucleation, coalescence, breakup, slip, or high-void closures; physical qualification requires independent experimental or reference-resolved comparisons for the chosen application closure set.

## Kernel and Arithmetic Oracles

- **QMOM Inversion & Conditioning:** Verify exact vacuum, rank-1 monodisperse consistency ($32\epsilon$), rank-2 Jacobi reconstruction ($128\epsilon$, e.g., weights $[2, 3]$ at scaled masses $[1, 4]$ giving $[5, 14, 50, 194]$ and Jacobi entries $a_0 = 14/5$, $b_1 = 54/25$, $a_1 = 11/5$), near-singular uncertainty rejection, and rejection of massless-support candidates (such as $[2, 1, 1, 1]$).
- **Constructive Event Algebra:** Independently verify birth, growth/resize, coalescence ($1+4 \to 5 \implies \Delta H = [-1, 0, 8, 60]$), breakup ($5 \to 1+4$), explicit complete disappearance, mole-changing mass-conserving reactions ($2A \to B$), rejection of selective/composition-violating packets, and finite-donor reservation under simultaneous competing withdrawals.
- **Film Transfer, Step Doubling & EQMOM:** Verify recentered implicit film transfer at stiff and subnormal limits, adaptive source step-doubling convergence against fine half-steps (including births from zero stock), mixed `PhysicalMass` / `CubeRootPhysicalMass` EQMOM coordinate round-trips ($256\epsilon$ pack, $512\epsilon$ primary, $4096\epsilon$ secondary certificates), and cut-split coalescence/breakup conservation.
- **Strict Centered EQMOM:** Run legacy `{2, 2, 2}` and centered `{3, 2, 2}` on identical raw blocks generated from exact-rational kernel moments rounded once to binary64. Check resolved local means, weights, and widths with scale-relative tolerances. Verify rank and support boundaries, separated admissible widths, unresolved tangencies and merging nodes, and physical kg collapse independently of the $512\epsilon$ raw-order and kg certificates. Record whether a limit arises in supplied raw orders, physical node representation, compact recovery, or the secondary rule. Schema encoding revision 2 and archive v13 bind the inversion policy to exact canonical bytes.
- **Explicit Beta Reduction:** Verify the mass-root solution against exact-rational Beta integrals for tiny and large widths and shifted cubic cuts. Check exact $M_0$, $M_1$, native stock, and untouched sibling orders after compact recovery. Certify per-segment kg and the signed quadratic-plus-cubic kg identity at $512\epsilon$, then apply the existing primary and secondary certificates to the proposed and reconciled blocks. Verify idempotence, Jensen and upper-chord declines, non-unimodal and separated predecessors, and the uniform/atomic counterexample. At policy limits test equality and adjacent binary64 thresholds for the between-primary fraction, raw defect, and central defect. A resolved algebraic width alone establishes neither eligibility nor compact representability.

## Transport and Coupled-Flow Oracles

- **Smooth-Interior Spatial & Temporal Convergence:** For `RealizableLinearSSPRK2` (`RealizabilityOnly` and `TvdMc`) on Cartesian, native cylindrical sector, and polar `SemiStructuredXY_Z` meshes, verify $\approx 2$nd-order convergence across $16^2 \to 32^2 \to 64^2$ grids for $(H_0\text{–}H_3, \text{species}, U)$ against Gauss quadrature of analytic vortex rotation, and confirm temporal refinement changes on the finest grid remain $< 5\%$ of the spatial error.
- **Monotonicity, Vacuum & Packet Returns:** Verify transport into exact vacuum without artificial floors, monotone step bounds, subnormal representation checks, and bit-for-bit conservation on `TvdMc` whole-packet upstream returns (including across MPI partition boundaries and empty-owner partitions).
- **Hydrostatic Balance & Gravity Forcing:** On Cartesian, native cylindrical sector/annulus, and polygonal disk/annulus vessels (serial, MPI-2, MPI-4), verify zero spurious velocity/face flux and binary64-consistent trapezoidal head defects under stratified, reversed, oblique, and zero gravity, plus opposite directional acceleration under pressure perturbations.
- **Coupled Plumes, Thermal Contacts & Planar ALE:** Verify donor-replay mass/drift-momentum parity on counterflow and circulating plumes (including azimuthal seam crossings), symmetric $(-Q_f, +Q_f)$ Fourier heat pairing with grid/timestep refinement, analytic ideal-gas planar ALE piston pressure/temperature/work laws ($n c_v \Delta T = -p_1 \Delta V$), `BulkGas` pool conversion, and capillary Laplace-pressure / $-2\sigma A / 3$ complete-disappearance energy conservation.

## Transactions, MPI, and Restart Oracles

- **Collective Empty-Owner Execution:** Exercise serial, MPI-2, and MPI-4 (including ranks owning zero cells/faces) across transport, source stage, reporting, and collective failure fences without deadlock.
- **Checkpoint & Portable Restart Parity:** Verify uninterrupted continuation vs. in-memory `checkpoint()`/`restore()` vs. fresh-process `serialize_qbmm_restart()`/`restore_qbmm_restart()` across supported versions (v5–v13), and maintain legacy wire-format continuation regressions.
- **Negative-Control Rejections:** Verify collective rejection (preserving accepted state and prior compatible previews intact) for corrupted shards, schema/catalog/limiter/acceleration/EOS-identity mismatches, transverse slip on cylindrical `KineticEuler`, and v12 archives loaded into v13 EQMOM receivers.

---

**Related Contracts:** [QBMM/EQMOM Kernel](../architecture/qbmm_kernel.md) · [Transport & Coupling](../architecture/qbmm_transport_and_coupling.md) · [Restart & Reporting](../architecture/qbmm_restart_and_reporting.md) · [Modeling Specification](../modeling/qbmm_reacting_bubbles.md)
