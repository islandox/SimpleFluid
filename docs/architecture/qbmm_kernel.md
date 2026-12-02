# QBMM family kernel and native integration contract

The contract below extends the Q0 through Q7c implementation of [SF-QBMM-CODE-001](qbmm_reacting_bubbles.md)
to the SimpleFluid source baseline `0029a93f`. The physical assumptions and moment definitions
are in [SF-QBMM-MODEL-001](../modeling/qbmm_reacting_bubbles.md). Q1 provides local numerical
operations. Q2 supplies native state ownership, Q3 couples local population sources to the native corrector,
Q4 transports each family on the fixed mesh, and Q5 exposes endpoint reporting and the coupled
numerical release gate. Q6 adds explicitly supplied common family slip, body acceleration and
application-declared constitutive ranges. Q7a extends the native transport and reacting controller
to prescribed planar ALE with the same two velocity modes. Q7b adds first-order kinetic transport
with node-dependent slip on a fixed, closed Cartesian mesh. Q7c adds common-block linear
reconstruction and SSPRK(2,2) for shared-carrier families on fixed orthogonal meshes.
Q8a couples Fourier contacts inside the thermal corrector. Q8b admits supplied uniform
acceleration for fixed closed Cartesian kinetic families. Q8c extends fixed shared-carrier
SSPRK(2,2) to gravity on Cartesian and qualified cylindrical meshes. Q8d extends fixed-grid
kinetic transport to closed cylindrical vessels with axial node drift and optional axial gravity.
Upstream adaptation #1a adds an opt-in family-shared TVD-MC limiter and conservative
return of tiny outgoing SSPRK(2,2) packets on the Q7c and Q8c fixed meshes.

## Source alignment

| Source contract | Binding for QBMM |
| --- | --- |
| [ReactionMechanism.hh](../../src/equations/ReactionMechanism.hh) | In `SimpleFluid::Reacting`, `SpeciesId` is a 32-bit unsigned ID. Storage uses `SpeciesCatalog::index(id)` and catalog order. The 64-bit fingerprint covers revision, ordered IDs, names, molar masses, element counts and allowed phases. A matching revision or vector length alone cannot establish compatibility. |
| `CellSpeciesState` and `SpeciesPopulationState` | `amounts` is phase-major. Its base `Dispersed` row and each named `dispersedPopulations[i].amounts` are distinct stocks. Bind the named row selected by its string `id`. `phase_amount()` includes multiple stocks and is unsuitable for a family. `CellSpeciesState` owns moles. It has no population-number member. The design term `PopulationId` denotes the existing stable string identity. |
| [ReactingThermodynamics.hh](../../src/equations/ReactingThermodynamics.hh) | `PhaseThermalState::moles` is the native phase stock. `MixtureThermodynamics::evaluate(T,p,mole_fractions)` returns mass-specific properties including density. Q1 consumes the common-pressure gas specific volume from this EOS when the family is present. The host owns occupancy, internal energy, temperature and pressure work. |
| [BubblePopulationKinetics.hh](../../src/equations/BubblePopulationKinetics.hh) | The existing namespace is `SimpleFluid::BubbleGasPhysics`. `PopulationNumberState::population` and `PopulationNumberEvent::population` are strings. `SpeciesPhaseTransfer` names exact donor and receiver compartments. The count/material packet has no higher moments. Legacy `MolarPivotGrid` uses mol per bubble and needs an explicit composition-dependent unit conversion. |
| [LowMachMixtureSolver.hh](../../src/solvers/LowMachMixtureSolver.hh) | `SimpleFluid::Reacting::LowMachMixtureSolver::Options::phase_roles` is EOS-indexed. The constructor checks EOS kind, a shared catalog object, compatible energy conventions and unique nonempty dispersed identities. Omitting phase roles creates bulk roles. `PhaseRoleDescriptor::identity` must match the named population and the role must be `PhaseRole::DispersedGas`. Only that role has an engaged `CellState::phase_numbers[p]`, including engaged zero for absence. |
| [ReactingMixtureCoupler.hh](../../src/solvers/ReactingMixtureCoupler.hh) | `MixturePhaseBinding` maps physical phases to chemical compartments. A dispersed role requires the same named `SpeciesPhase::Dispersed` binding. The physical liquid can bind both Liquid and Dissolved. Q2 maps each family uniquely to one dispersed EOS phase, including on empty owners. |
| Equations build and visibility | Compiled equation sources belong to `SIMPLEFLUID_EQUATION_SOURCES` and the physical `SimpleFluidSolvers` DSO. Q1 uses `SIMPLEFLUID_EQUATIONS_EXPORT` and the logical `SimpleFluid::Equations` target. The serial test registration discovers individual GoogleTests in the equations test directory. The pure kernel includes no solver, mesh or MPI API. |

## Q1 arithmetic

The family owns its reference mass in kg/bubble. Moment blocks and positive atom measures are
temporary values. A cell view borrows named moles, count and the two owned shape scalars, checks
its catalog and family stamps, and derives the mass coordinate from the species inventory.
An exact all-zero block is the only vacuum. The positive coordinate has no minimum bubble mass
or minimum statistical weight.

The family constructor takes the caller's catalog fingerprint and an ordered list of
`(SpeciesId, mass_fraction)` pairs. Normalization and each species mass relation use a relative
bound of 64 binary64 epsilons. A zero fraction requires exactly zero moles, including in a signed
transfer. The kernel uses the fractions as supplied. The family fingerprint also covers its name,
coordinate, reference mass, fractions and closure policy versions. Dispersed role and family
name are checked on the host descriptor at construction.

Migration from a molar representation requires the declared fixed composition.
The mixture molar mass is `1 / sum(Y_s/W_s)`. The molar-pivot helper accepts extensive counts
and mol/bubble, including legacy bins with zero count. For the existing
`BubbleGasPhysics::UpperBubblePopulation::number_density`, multiply each bin's number per bulk
cubic metre by the bulk cell volume to obtain its extensive count. The mass-pivot helper takes active atoms
in units of the family's reference mass. Both conversions reconcile the result with the supplied
count and material. The explicitly monodisperse initializer derives both missing shape moments.
Changing only the reference mass requires compatible source and destination schemas and multiplies
each order by the corresponding power of the old-to-new reference-mass ratio.

The inverter rescales count and mass by binary exponents before forming the two Hankel determinants.
It uses a compensated difference of products and records each signed determinant divided by the
sum of its two product magnitudes. For a near-singular count Hankel matrix, the input must agree
with both monodisperse shape moments within 32 binary64 epsilons relative to each input moment.
The result reports rank one and the measured residuals. An exact shifted determinant of zero
with positive count determinant identifies massless support at resolved rank two. Inside the
rank-one uncertainty band this can also be caused by rounding a positive singleton. In that
ambiguous case the singleton must retain the entire input count and reproduce all four binary64
inputs exactly on rounding. A positive-definite full-rank input
whose shifted determinant margin falls within the same uncertainty band is rejected as unresolved.

The two-node path obtains the larger eigenvalue of the symmetric Jacobi matrix with a hypotenuse
and the smaller one from its determinant divided by the larger eigenvalue. The squared components
of a Jacobi rotation give both extensive weights independently. All four moments reconstructed
from the **returned binary64 atoms** must lie within 128 binary64 epsilons relative to their own
input magnitudes. A failed inversion exposes its status and zero active atoms. No acceptance
test uses an absolute SI floor.

The geometry view takes the EOS specific volume at common temperature, pressure and composition.
It returns diameter moments per bulk volume, number density, total mass, spherical-equivalent
atom sizes, area per bulk volume and `d32 = 6 M v / A`. For absence the active count and densities
are zero and size extrema and `d32` are disengaged. Q1 constructs this view on demand. Any future
cache needs the family schema, state generation, geometry and material revisions, and the
pressure/temperature evaluation stamp.

## Local event receipts

A substep operates on one named family's pre-material state. Its cell view borrows that
family's catalog-order moles and count. A resize supplies the final positive scaled mass and a
paired species packet. Reaching zero uses a disappearance request. Each birth atom has a separate
species allocation. Coalescence with equal donor indices reserves the parent count twice.
Breakup specifies daughter multiplicities per parent. Every material-changing allocation checks
composition and mass before receipts accumulate, so opposite selective transfers cannot cancel
in the check.

The kernel reserves all internal species donors and original atom counts before adding products.
The kernel computes donor margins and endpoint receipts with compensated binary64 sums.
Public receipt fields retain their existing `long double` storage types.
Each original stock seeds its accumulator. A negative compensated remainder rejects the batch,
including when a small prior withdrawal is below the precision of the rounded gross count.
The checks and signed diagnostics use the retained event contributions. For a count depletion
larger than half the original H0, the kernel evaluates the remaining count from reserved donor
remainders and positive products. This avoids cancellation when the separately rounded
quadrature weights sum a few ulps away from the original count. The raw donor and product
receipts remain available. Complete disappearance still requires exact material exhaustion.
An external exchange names the reservoir and supplies its integrated energy and momentum handoff.
A baseline internal exchange names a liquid or dissolved compartment on the physical liquid carrier. The native host must bind its
energy and momentum treatment when it integrates the receipt. The kernel can reject the complete
batch with a donor shortfall. The caller can then propose a smaller substep.

The result owns its candidate endpoint. Each accepted receipt retains provider revision, substep,
raw donor and product atoms, and directed material transfers. Gross moment arrays record all atomic
removals and insertions. For example, growth removes and reinserts the same count, and its signed
count change is zero. The controller uses the event kind when reporting physical births and disappearances.
In a near-cancelling batch the raw entries and the validated endpoint are needed for replay.

## Q2 native state and transactions

`LowMachMixtureSolver::Options::qbmm_families` is empty on the count-only path. To enable QBMM,
supply one slot per physical EOS phase. A null pointer leaves that phase on its existing path.
Each enabled slot holds a `shared_ptr<const QbmmPopulationSchema>` whose dispersed name and
ordered catalog match the corresponding gas EOS. The constructor verifies unique role identities,
phase order, binding presence, family fingerprints and reference masses collectively. Every
rank supplies the same configuration and state stamps, including ranks with zero owned cells.

`State::qbmm_families` carries the catalog fingerprint, family fingerprint and reference mass per
bound phase. In each owned cell, the corresponding `qbmm_shape` slot owns H2 and H3. The count
stays in `phase_numbers` and the material stays in `phases[p].moles`. An absent bound family has
engaged zero count and shape. An unbound phase has a disengaged shape. Initialization verifies
the schema stamps, fixed composition, presence and inversion of each block. The default velocity
mode requires exactly zero drift; equilibrium temperature is mandatory in both modes. The native linear
solver controls, including its stopping tolerance and iteration limit, must agree across ranks.

Count-only input needs an explicit call to `initialize_qbmm`. Each owned cell and bound phase
specifies a monodisperse assumption or a list of positive atoms that matches the existing moles
and count. The method builds a candidate and enters the normal collective initialization path
only after migration succeeds everywhere. Existing shape-bearing states use `initialize`.

The native preview supports a moving population on a fixed orthogonal mesh; its zero-slip path
does not require a supplied velocity model. A local source changing a bound family's material, count or shape requires a coherent Q3 packet
from the reacting controller. Direct fixed energy inputs and material packets for unbound phases
pass through the native acceptance gates. Q6 adds explicit common phase slip. Q7a extends both
velocity modes to prescribed planar ALE.

The transport snapshot owns pre-source shape, count, moles and the family stamps alongside
the catalog stamp. A trial owns its candidate, the exact integrated source packets, transport
snapshot and phase-indexed inversion statuses. Successful and failed previews can coexist with
an earlier valid candidate from the same accepted generation. Commit uses the retained candidate;
changing the accepted generation by commit, initialize or restore invalidates older trials.

### Checkpoint and restart

`checkpoint()` retains the accepted state, its generation, native diagnostics and owned face-flux
history. Fixed-mesh `restore()` requires the creating solver and matching geometry. It checks
the complete moment state collectively. The live generation advances on restore, so restoring
an earlier time or revision cannot resurrect a stale trial. Publication keeps public field
objects stable. Reacquire borrowed host or device storage views after a QBMM publication. All ranks must select the same
generation for checkpoint restore and the same preview for commit.

To migrate an existing count-only solver's private checkpoint, call `restore_qbmm_checkpoint`
with its creating solver and the explicit per-cell initialization choices. Both solvers must
use the same live fixed mesh and compatible phase/catalog/EOS bindings. This path carries
the checkpoint's accepted clock, diagnostics and face-flux history across the conversion.
If the count-only checkpoint records a body acceleration, migrate through the
receiving reacting controller's `restore_qbmm_checkpoint` with the same acceleration.
Migration cannot silently change or drop the force associated with that history.

`serialize_qbmm_restart()` and `restore_qbmm_restart()` are collective. Each rank writes or reads
its own versioned little-endian byte buffer, including ranks with no cells. The archive stores
the ordered catalog and family stamps, phase roles and EOS metadata, canonical cell state,
clock, revision, generation, diagnostics and accepted face flux. The native backward-Euler step
uses this accepted state and flux as its history. The reader validates payload lengths, checksums
across the local and collective image, ordered geometry and partition fingerprints, material,
inversion, and the gas/liquid EOS energy and volume at the stored point before publication.
A new solver with the same configuration and partition may restore the image.

The application supplies the matching material and constitutive models on restart. The archive
checks declared EOS metadata and evaluates the stored thermodynamic point; a C++ callback's
implementation has no portable model identifier. A restart across different MPI partitions or
a change in coordinates requires an explicit conversion outside this format.

Version 4 stores the active or last accepted reacting-controller fingerprint and the physical
material balances. The fingerprint covers declared source/provider presence, identities and
revisions, reaction stoichiometry, phase bindings, integration controls, ordered face and
interphase stages, and thermal-transfer law metadata. After restoring a coupled image, attach
the matching controller before advancing. A fresh native owner can report the restored
canonical state before attachment. Constitutive functions supplied under an existing
identity/revision must retain the same behavior.

Versions 1–3 remain readable. Version 2 added the signed shape-source residual, and version 3
added the normalized shape-transport residual. Earlier images lack an active-controller stamp
and independent element balances. Their caller supplies compatible physics. An in-memory
checkpoint retains its interval receipts. Portable restart restores the canonical state and
archived balance diagnostics; raw prior-interval receipts have explicit unavailable status. The separate convergence record
preserves the corrector/source evaluation counts and any archived gross and shape residuals.
A missing historical shape diagnostic is disengaged, including after re-encoding an older image.

## Q3 coupled local sources

Configure `ReactingMixtureOptions::qbmm_population` with an immutable `MixtureQbmmProvider`.
Its identity and revision match each participating family's source policy and its fingerprint
matches the species catalog. On each native corrector the controller inverts the transported
family **before** evaluating chemistry. It retains those atoms through the ordered chemistry,
face and generic interphase stages. These stages may act on other compartments. Reaction
stoichiometry, species diffusion bindings, generic material slots and external chemistry transfers
touching a bound family require the paired route. A coexisting legacy number law declares
`populations` explicitly and can emit events only for those unbound dispersed roles.

The MPI-free law receives the family's quadrature, actual material predecessor, extensive
species stocks, per-phase EOS volumes in cubic metres, trial phase pressures and temperatures,
accepted time, integrated interval and source-stage metadata. An absent phase has zero physical
volume. The controller passes compensated material inventories from prior accepted stages into donor
reservation, keeping both the high part and its correction. Each law returns integrated Q1 birth, resize, disappearance, coalescence or breakup
operations. Allocation across families uses the same pre-event donor inventories. Original gross
withdrawals must fit before any incoming credit. An omitted law passes through the transported family stocks
and permits independent heat and unrelated chemistry.

Internal material transfer declares one simultaneous final material stage with unique directed
`(species, donor phase, recipient phase)` slots and the donor's partial-molar enthalpy law.
A donor used by both a generic material stage and the QBMM stage must have matching
partial-enthalpy metadata and validity bounds. The controller records raw species movements once. The frozen pressure-conditioned plan uses
the pre-transfer donor enthalpy at each pressure evaluation and retains the opposing energy
entries. External reservoir energy and impulse are signed cell-side inputs. A reservoir transfer
can coexist with internal transfers and earlier generic thermal stages. The flow owner supplies
pressure work. Exact disappearance must satisfy the native zero-energy, zero-volume endpoint.

The native solver verifies the constructive endpoint against the original atom and material
receipts. It checks replay of the signed integrated species, number and shape packets at the
endpoint's scale, including exact zero presence. Unrepresentable packet replay rejects the
preview. `maximum_shape_source_residual` compares both signed canonical shape changes and the
integrated event changes before endpoint rounding. Each bound phase contributes eighteen nonnegative
gross convergence entries, independent of quadrature rank: birth count, disappearance count,
coalescence pairs, breakup parents, incoming mass, outgoing mass, separate production and
consumption for H2 and H3, and positive/negative magnitudes for reservoir energy and each of
the three reservoir impulse components. Gross shape terms include all removed and created atoms. The corrector
requires at least two evaluations even when net source is zero.

`ReactingMixtureCoupler::Trial::local_qbmm_sources()` exposes raw accepted receipts and their
canonical family endpoints in owned-cell and physical-phase order. The count-only receipt records
only its own provider's events from its actual predecessor; diagnostics combine the two providers. Constitutive EOS and
partial-enthalpy evaluations may occur inside pressure roots; kinetic callbacks run only in
the source stage. Commit and restore publish retained state without invoking those laws.

## Q4 native transport

For each bound physical phase the flow owner assembles one weighted-scalar backward-Euler,
first-order upwind operator on the fixed native mesh. The components are catalog-order species
moles, the native count H0, H2, H3, and signed phase internal energy. Storage and advection
weights are one. Each face transports the same phase volume flux times the implicit upwind
extensive stock divided by the donor's **bulk cell volume**. Closed boundary flux is zero.
The mass-weighted transported species determine H1. The native momentum equation consumes
physical mass flux, while energy and material volume retain their pressure-work accounting.

The positive iteration starts every component from the accepted state and advances all components
through the same number of Jacobi sweeps. At zero phase flux the accepted extensive stocks solve
the identity map directly. At nonzero flux a represented endpoint must pass each component's
physical face balance, the true residual of the common stored matrix, and a closed-domain
inventory check at arithmetic roundoff. The matrix residual uses the configured linear tolerance.
The local face residual uses the conservation tolerance and the magnitudes of the old stock,
new stock and integrated face packets. The closed transport budget uses
`(64 + 2 * ranks) * epsilon` times the sum of old and new stock magnitudes. These checks have
no absolute stock floor. The solver also closes the budget for H1 recomputed from each cell's
species. A cell reached from upstream must carry a consistent material/count/shape block. Unreached vacuum stays exactly zero. The solver checks fixed
composition and four-moment inversion collectively before source evaluation and again on the
candidate. Exhausting the linear iteration budget rejects the preview.

`Trial::owned_phase_transport()[face].qbmm_flux[phase]` retains the actual owner-oriented
species, H0, H2, H3, and energy rates used in the balance. Multiply a rate by the trial time
step for its integrated face packet. With QBMM enabled, only bound physical phases have an
engaged receipt. Every signed species receipt must meet its family's fixed composition rule.
A nonzero subnormal donor concentration, face rate, history term or sweep result must pass
a relative error check of one binary64 epsilon. The check evaluates the original operands
at a power-of-two scale before testing the loss from rounding to the subnormal range.
The reacting controller exposes the same face span through its trial.
The pre-source endpoint remains available in `Trial::transport_snapshot()`. Each source
corrector reconstructs its family there and compares successive transported shape
moments at their own scales. Phase concentrations use the current physical EOS volume.
`advected_material_volume` supplies the continuity and pressure-work budgets.

## Q5 reporting and numerical release gate

The public moment diagnostics use binary64. An unavailable SI mass-moment density or
Jacobi coefficient is reported as quiet NaN if its magnitude cannot be represented.
Exact vacuum densities are zero. The inversion and conservation gates evaluate their
scaled operands before narrowing diagnostics. Rebuild C++ consumers against these report
and callback layouts when upgrading to Q8c. The interval report preserves original event
donors, products and material packets. Its derived event-moment summaries use binary64;
the source corrector retains the original precision for replay and convergence.

On either the native flow or its reacting controller, call `qbmm_report()` for accepted state
or `qbmm_report(trial)` for a retained candidate. All ranks call the same overload and select
the same trial, including ranks with no cells. Both calls return an owned snapshot. Each report
labels the endpoint kind, origin, time, revision, live generation, geometry epoch, species
catalog and controller fingerprint when known. A trial also identifies its preview and source
interval. Foreign, stale or cross-rank-mismatched selections reject collectively. An inversion failure
identifies the family and status at the rejecting owner without publishing a failed candidate. A report
already returned continues to describe its original endpoint after another preview, commit
or restore. Reporting evaluates constitutive properties at the retained absolute pressure and
temperature. It does not run kinetic or population callbacks.

| Report data | Units and ownership |
| --- | --- |
| `species_ids`, `cells[c].families[p].species_moles`, `moments` | Ordered mol/cell and extensive H0–H3 in the family's scaled mass coordinate. H1 is reconstructed from species. The cell report includes the native geometry cell ID and bulk volume in m³. |
| `mass_moment_density_si[k]` | `mass_scale_kg^k * Hk / bulk_volume`. For orders 0–3 the units are count/m³, kg/m³, kg²/m³ and kg³/m³, respectively, with count dimensionless. |
| Species concentrations and mass densities | The bulk denominator is the control volume. Phase concentration and phase density use the occupied family EOS volume. On absence those phase-normalized fields and the phase temperature are disengaged. |
| Native thermodynamic state | Family gas fraction, volume and phase mass refer to the identified physical gas. Total gas fraction also includes background gas, while mixture density includes all phases. The common cell temperature remains available when only the host liquid is present. |
| Quadrature and geometry | Status, active rank, Jacobi conditioning and reconstruction residuals accompany each cell. Common-pressure equivalent-sphere radii/diameters, size extrema, area per bulk m³, and Sauter diameter follow from that measure. Exact absence has zero area and no size extrema or d32. |
| Collective family diagnostics | The EOS-indexed family stamp identifies the coordinate scale. Counts by inversion status, minimum occupied Hankel margins and per-order maximum reconstruction residuals use all owned cells. |
| Interval and balances | Local Q1 event reports and the fixed-layout gross corrector record belong to the accepted or selected trial interval. The report identifies the source stage, pre-transport generation/time and residuals. Global species defects include reaction conversion. Mass and declared-element defects in the coupled report charge external reservoir material. The energy defect includes applied heat and native pressure work, in joules. |

The physical mass and element gates compare the change of each global inventory with its
declared external input. Each gate uses the configured conservation tolerance times the largest
of the old inventory, new inventory and gross external exchange, plus a binary64 roundoff
allowance on those operands. A species reaction budget and a closed elemental balance thus
have different meanings for a mole-changing reaction.

`closure_evaluated` records whether occupied-family geometry was evaluated.
`closure_validated` is false throughout this baseline. Numerical realizability, a large gas
fraction and an energy-balanced timestep give no empirical validity range for a closure.

### Capability matrix

| Selection | Baseline contract and gate |
| --- | --- |
| Native mesh and boundaries | Closed, supported orthogonal native geometry with one carrier pressure and equilibrium temperature. Prescribed fixed-topology planar ALE supports Cartesian X/Y/Z, cylindrical axial Z on a nonperiodic sector, and `SemiStructuredXY_Z` axial Z. Moving geometry requires nonperiodic topology, zero mixture viscosity and native slip walls. General remap, AMR and open-reservoir face transport are outside this capability. |
| Velocity and order | `NativeImplicit` admits `SharedCarrier` (default) and `SuppliedPhaseSlip`. Closed Cartesian meshes and qualified cylinders admit `NodeDependentSlip` with `KineticEuler` on fixed and prescribed planar geometry. Cylindrical kinetic drift is axial. Closed orthogonal Cartesian, native cylindrical and cylindrical `SemiStructuredXY_Z` meshes admit both shared-carrier and supplied phase slip with `RealizableLinearSSPRK2` and either linear slope limiter, including prescribed planar motion. Unbound phases use transient backward Euler and upwind with carrier-grouped linear solves or scalar opt-out. Independent phase momentum, steady assembly, BDF2 and ordinary scalar high-order limiters reject. |
| Gravity and applicability | Fixed native implicit transport, fixed closed Cartesian kinetic Euler, and fixed SSPRK2 on Cartesian or qualified cylindrical meshes admit optional SI acceleration. Fixed cylindrical kinetic Euler admits optional axial acceleration. Prescribed planar ALE admits acceleration for count-only flow, native implicit QBMM, SSPRK2 and kinetic Euler without pool conversion. A supplied zero vector selects the forced policy. Forced moving pools reject. Applicability ranges come from the supplied laws. |
| Family schema | One named fixed-composition family per dispersed gas phase; catalog, family stamp, reference scale and phase ordering agree on all ranks. Variable composition, cross-family coalescence and unmigrated count-only state reject. |
| Local material and topology | Constructive paired birth, growth, shrinkage, disappearance, coalescence and breakup. Transfers may involve the liquid carrier, a declared external reservoir, or the designated gas pool for a tagged birth or disappearance. Family material slots targeting passive background gas reject. Generic chemistry, face transport and interphase laws can act on their admitted unbound compartments. A legacy number law must name only unbound populations. Selective or unpaired family material returned by a law rejects the preview. |
| Thermal and pool closures | Common temperature. Native implicit transport, SSPRK2 with either limiter, and kinetic Euler use the mechanical gas-energy closure for capillarity on supported fixed and prescribed planar meshes. Fixed Cartesian and axial kinetic Euler use node-dependent slip. These modes admit optional gravity on their supported meshes. Each bound family needs an explicit surface-tension law. The explicit gas pool admits both native implicit velocity modes, fixed with optional acceleration or planar with absent acceleration. Capillarity with pool conversion, count-only dispersed phases or count-only migration rejects. Separate phase or node temperatures, full interfacial energy, and pool conversion with either explicit integrator reject. Passive background gas carries its own inventory. |
| Transactions and restart | All owners use a common numerical configuration and controller selection. Commit publishes one retained trial. Rejection preserves accepted canonical state, histories and other compatible previews. Fixed-grid restart supports versions 1–5 under their original modes, version 7 for unforced Cartesian kinetic Euler, version 8 for unforced realizable linear SSPRK2 with the default limiter, and tagged version 9 for forced explicit, axial kinetic and TVD-MC SSPRK2 payloads. Unforced moving implicit restart uses version 6. Unforced moving linear restart uses version 9 tag 7. Forced moving implicit and linear restart use version 9 tags 12 and 13 respectively. Version 10 tags 8–11 bind the admitted pool modes. Version 11 binds fixed and prescribed planar capillarity, including explicitly configured identically zero laws. Version 12 tags 24–27 bind planar kinetic Euler. Moving records bind the original and accepted geometry, motion controls, partition, target policy and supplied physics. |

The capillary path evaluates the dispersed gas EOS at each atom's internal
Laplace pressure. Phase state stores the carrier pressure, which also owns
discrete volume work. Native implicit upwinding samples the converged family
block to form the work-volume packet. Kinetic Euler uses the node volume and gas
energy in the directional atom packets. SSPRK2 uses the EOS volume of the
limited family trace in each stage's half-weighted work-volume receipt. Both
explicit paths retain the transported work volume through recovery. Empty
endpoints accept cancellation within twice the reconstruction tolerance scaled by
gross work volume and reject larger residuals.
Identically zero laws select the common-pressure family transport path.
All admitted capillary modes support chemistry, QBMM population
events, interphase heat and material transfer, and face transport. Material
changes to a bound family require constructive population events. The
pressure-conditioned thermal plan freezes each event's donor and product atoms
at their material-stage anchor. It evaluates the donor partial molar enthalpy
at the donor atom's internal pressure and credits the same enthalpy to the
recipient. It also evaluates the product's internal pressure and caloric law
for audit. Both pressures and donor enthalpy use their implicit pressure
tangents in recovery. Complete disappearance into liquid redistributes the
mechanical residual \(-2\sigma A/3\) to the liquid, where \(A\) is the area of
the disappearing inventory. External extraction declares its energy exchange.
Heat transfer and Fourier contacts use the resolved capillary caloric slope.
Pressure-domain queries handle actual node pressure bounds and stability at
material precursors, successors, and products.

### Capillary restart and reporting

Portable version 11 assigns tags 14 and 15 to shared-carrier and supplied-slip
native implicit transport, tags 16 and 17 to Cartesian and axial kinetic
Euler, and tags 18 and 19 to fixed SSPRK2 with the realizability-only and TVD-MC
limiters. Prescribed planar tags 20 and 21 record the two implicit velocity
modes. Tags 22 and 23 record the two SSPRK2 limiters. Planar records also bind
the reference mesh, accepted surface and geometry, wall interval, motion
options and target-law identity and revision.
It binds the capillary energy basis and policy revision, ordered phase, family
and catalog identities, immutable surface-tension law metadata and parameters,
physical provider identities, advance controls, optional acceleration, and
controller signature. Supplied EOS and viscosity providers need declared
restart identities. Each rank restores its own shard on the same geometry
and partition, including ranks with no owned cells. Configured zero tension
still writes version 11 and uses the common-pressure numerical path to advance.
The version 11 reader requires a capillary configuration and the matching
fixed or planar payload. Versions 5–10 retain
their existing schemas and readers for non-capillary configurations.

The capillary section of each occupied family report gives the carrier pressure,
surface tension and its temperature derivative, and the resolved state of
each active node. It records gas and surface internal energy, the conserved
phase energy, and the minimum mechanical stability margin. The surface term
is zero under the Milestone 1 mechanical gas-energy basis. The corresponding
family minimum is reduced across the communicator. An absent family has no
capillary sample and contributes no value to the minimum.

An available transport snapshot provides the difference between the resolved
family volume and its advected work volume, \(V_b-W_{\rm adv}\). A live trial
or retained accepted interval can supply this difference. Portable restart
preserves the accepted state and diagnostics. Its earlier raw transport
receipts remain unavailable until a new interval is evaluated.

The release suite follows circulating polydisperse gas across partition faces into exact vacuum,
combines it with population events, unrelated mole-changing chemistry and heat, and checks the
physical budgets and reporting against independent atom, EOS and time-integration calculations.
It compares uninterrupted continuation with an owner checkpoint and a portable restart into a
fresh solver. A separate one-cell configuration exercises collective failure with empty owners.
The refinement case varies the flow step and the chemistry substep independently.

## Q6 supplied slip, force and constitutive contracts

`solvers/LowMachQbmmCelata2007Slip.hh` provides an opt-in Celata2007 provider.
`make_celata2007_qbmm_node_slip_law` supplies the native kinetic callback. Copy
its metadata into the family schema and use an identity and revision that bind
the caller's property and gravity inputs. The optional body-force binding
requires the reacting controller's acceleration to match the supplied gravity.
The node law uses the bulk-liquid concentration and catalog molar masses for
liquid density, and uses each atom's physical spherical diameter and mass for
gas density. The capillary trace also certifies the diameter against the node's
area and density. Liquid viscosity and surface tension are supplied explicitly.

`evaluate_celata2007_qbmm_family_slip` and `populate_celata2007_qbmm_family_drift`
use the gas EOS volume and total mass. The equivalent radius is the sphere
radius of the mean bubble volume by default. `SauterMean` uses three times the
family volume divided by its quadrature area. The collective populator updates
one family slot in a caller-owned `SuppliedPhaseSlip` state after validation on
all ranks. It returns raw terminal diagnostics. `ZeroNormalAtImpermeableWalls`
projects the drift stored in the state onto the common wall tangent space. An
oblique projection that cannot satisfy the stored exact wall constraints gives
zero drift in that cell.

The Celata closures use the existing Celata rise solve and SI gravity. A vacant
family or zero buoyancy gives zero velocity. An occupied sphere with nonzero
gravity reports the combined experimental diameter, Reynolds and Eotvos
range. `RejectOutside` enforces that range. At zero gravity the node metadata
retains the diameter as a report-only range, and no experimental gate is
applied. The standalone node evaluator returns the full correlation diagnostics.

`solvers/LowMachQbmmAlgebraicSlip.hh` supplies node and family interfaces for
the models below. Ranges use the uncorrected terminal Reynolds number
\(\mathrm{Re}_\infty\) and physical diameter, Eötvös and Morton numbers. The
default `ReportOnly` gate records applicability. `RejectOutside` rejects an
occupied evaluation outside its applicable range. Nonphysical inputs fail
validation under either gate. See the [closure references](../references/README.md#algebraic-slip-closures).

| Model | Terminal drag and applicability |
| --- | --- |
| `Stokes` | Closed-form terminal speed with \(C_D=24/\mathrm{Re}\). Applicable for \(\mathrm{Re}_\infty\le 1\). Surface tension is optional. |
| `SchillerNaumann` | Continuous sphere drag with a 0.44 floor. The Newton branch extends the solve past the applicability limit \(\mathrm{Re}_\infty\le1000\). Surface tension is optional. |
| `Tomiyama1998Pure`, `Tomiyama1998SlightlyContaminated`, `Tomiyama1998FullyContaminated` | Three sphere branches share the deformation floor \((8/3)\mathrm{Eo}/(\mathrm{Eo}+4)\). Surface tension is required. The configured ranges are \(0.01\le\mathrm{Eo}\le10^3\), \(10^{-14}\le\mathrm{Mo}\le10^7\), and \(10^{-3}\le\mathrm{Re}_\infty\le10^5\). |
| `Celata2007` | Uses the existing Celata terminal solve with required surface tension and ranges of 0.5–4 mm in diameter, 200–1500 in \(\mathrm{Re}_\infty\), and 0.1–3.5 in \(\mathrm{Eo}\). |

Richardson–Zaki is an optional correction after the terminal solve. For gas
volume fraction \(\alpha_g\), `RelativeVelocity` (default) multiplies terminal
speed by \((1-\alpha_g)^{n-1}\) and `DirectExponent` uses \((1-\alpha_g)^n\).
A constant override requires \(n\ge1\) in relative mode and \(n\ge0\) in
direct mode. Otherwise the implemented exponent uses the following intervals.

| Terminal Reynolds range | \(n\) |
| --- | --- |
| \(\mathrm{Re}_\infty < 0.2\) | \(4.65\) |
| \(0.2\le\mathrm{Re}_\infty < 1\) | \(4.35\,\mathrm{Re}_\infty^{-0.03}\) |
| \(1\le\mathrm{Re}_\infty <500\) | \(4.45\,\mathrm{Re}_\infty^{-0.1}\) |
| \(500\le\mathrm{Re}_\infty\) | \(2.39\) |

QMOM uses total physical gas EOS volume divided by cell bulk volume, including
unbound gas. The fraction must be finite and in \([0,1)\). The optional void
cap participates in the applicability gate. Diagnostics retain the terminal
Reynolds, Eötvös and Morton numbers alongside terminal and corrected speeds.
Node callbacks receive stage conditions. The family-drift populator evaluates
the current owned state and supplies a drift held through the advance, with
optional projection at impermeable walls.

The default `Velocity::SharedCarrier` (also named `ZeroSlip`) requires zero drift.
Set `Options::qbmm_model.velocity` to `QbmmModelOptions::Velocity::SuppliedPhaseSlip`
and initialize `CellState::drift_velocity` in m/s, in physical phase order. The field is
prescribed in space, not a second momentum equation or a terminal-rise prediction. The same
carrier-plus-drift face flux selects the upwind donor for each family species, H0, H2, H3
and signed internal energy; H1 is the mass of those species divided by the reference mass.
Each phase chooses its own donor. In counterflow their material fractions can sum to less
or more than one. They are **not** normalized. The material-volume packet, not an EOS donor
volume, supplies `-p*(V_final - V_adv)`. Momentum convection consumes the summed physical
mass rates in kg/s with unit flux weight. Each family's face receipt retains mass, material
volume and donor-drift momentum rates alongside its scalar rates.

The face-packet ABI uses binary64 scalars and three-component double vectors, including
`derived_mass_flux` (kg/s) and `derived_drift_momentum_flux` (kg·m/s²). A finite
species flux can have a mass equivalent below the smallest representable double: a
rounded zero in this diagnostic does not erase the species packet. The containing
`PhaseFaceTransport` records the actual mixture mass and drift-momentum fluxes supplied
to the native momentum equation. Donor products retain a separate binary exponent and
use compensated floating-point summation. Applying a drift or an EOS density before
the final conversion can preserve a representable momentum or material-volume rate
even when the intermediate phase mass rate would round to zero.

Cell reports separate `carrier_velocity` from `mass_weighted_drift = sum(M_j*w_j)/sum(M_j)`
and `barycentric_velocity = sum(M_j*(u_c + w_j))/sum(M_j)`. The latter uses accumulated
absolute phase momentum, not addition of the two rounded report fields. Neither diagnostic
replaces native carrier storage. `ReactingMixtureOptions::body_acceleration` is an optional spatially uniform
vector in m/s². Each source-corrector evaluation uses the post-transfer physical mixture mass
and the actual trial duration to add **one** integrated `M*g*dt` to `CellSources::momentum`.
The three absolute impulse components are separate gross convergence channels; cancellation
against reservoir impulses cannot conceal an unconverged body force. There is no heat packet
for gravity, and neither commit nor restore re-integrates any force or population law.
On a fixed grid the body-forced pressure reconstruction takes the least-squares gradient
of interior pressure differences after subtracting the hydrostatic difference
`0.5*(rho_owner + rho_neighbor)*g·dx`, then adds the local `rho*g`. The pressure
correction uses the corresponding interior stencil without a fictitious zero-gradient
wall sample. This balances stratified as well as constant-density columns without
adding a second force. The mechanical pressure reference is unchanged.

The source corrector keeps positive and negative Fourier heat as separate gross
channels. For `Q = dt*G*(T_owner - T_neighbor)`, two rounded absolute temperatures
can be nearly equal. The canonical Fourier adapter uses the midpoint to the preceding
and following representable value of each temperature, including their different
distances at powers of two. The conditioned recovery also reports the local
temperature stopping resolution. This is the enthalpy stopping tolerance divided
by the caloric slope, or the width of the final bracket when no interior sample
is representable. An exact validity endpoint contributes zero. The bounded
Fourier update retains the direct local contribution to the Kelvin radius,
`step*C/(C+sum(dt*G))*radius`. This is a conservative part of the
nonnegative thermal response. Each Fourier face adds `dt*G*(radius_owner + radius_neighbor)` to
its directional representation bounds. The corrector matches signed heat packets by canonical
face before comparing their intervals. An unchanged face cannot lend its uncertainty
to a neighbor. Any gap between successive intervals must pass the original relative
tolerance at that face's own scale. The solver reports the maximum
comparison uncertainty used, in joules. Identical packets need no allowance. At the
subnormal limit the solver falls back to strict comparison rather than crediting a
rounded-up bound. This is not an absolute source tolerance: it does
not change either physical heat packet, authorize offsets on other gross channels, or
replace the signed energy, caloric or pressure-work checks.

`QbmmClosureVersions::laws` owns ordered, immutable law identities, revisions, units, input
bases and inclusive SI ranges. Bounds and gating policy enter family compatibility. At a
source evaluation `QbmmLawInputs` carries the actual timestep, trial thermodynamics, active
quadrature, equivalent-sphere geometry and physical phase concentrations. Family-gas and
carrier-liquid concentrations use their respective EOS volumes; absent phases have no
concentration or temperature. `ReportOnly` reports an out-of-range or missing input;
`RejectOutside` can fence the evaluation before the law runs. Hard slip and transport-property
ranges also apply at native preview entry and to the final candidate, even without a source
provider. Initialization and restore do not invent a duration to evaluate an interval gate.
Per-family reports distinguish
applicability from realizability and from `closure_validated`. No built-in correlation,
chemical identity or range threshold establishes model validity. Supplied rate adapters
produce integrated events; native material and thermal owners still account for their packets.

Portable version 5 stores the velocity mode, even if all stored drifts are zero. A known
Fourier comparison bound is retained with its source-corrector diagnostics; missing
historical bounds remain disengaged rather than being reported as measured zeros. The controller
signature distinguishes a disabled acceleration from an explicitly supplied vector and binds its
components. Older streams do not opt into new slip or law metadata. Restart remains restricted
to the same partition and matching supplied physics, not arbitrary repartitioning.
The default-only restriction on a legacy image survives subsequent v5 re-encoding.

### Numerical application scope

The counterflow benchmark compares the native face packets and transported extensive
stocks against a separate backward-Euler solve, including transport into vacuum. Closed
vertical columns test the mechanical pressure gradient, cell velocity and flux at rest;
an initially unbalanced column also tests that the force actually builds pressure.
The heated case is a closed unit-depth cavity with opposing wall powers deposited in
the adjacent control volumes, internal Fourier heat transfer and a synthetic polydisperse
population. Gravity-off and reversed-heating controls distinguish buoyancy from slip or
imposed motion. This is not a no-slip, prescribed-wall-temperature Nusselt benchmark.
Flow and thermal sensitivity use a common physical horizon: vary grid spacing at fixed
timestep, then timestep at fixed mesh. Record area and Sauter diameter on those same
trajectories; a small nonmonotone change does not establish a grid-convergence order.

The homogeneous population comparison refines the bin spacing and the timestep separately
and compares the fractional area moment against a two-node population initialized with
the same H0–H3. A separate constant-kernel test checks the bin reference against a discrete
analytic solution. These tests quantify closure error, not empirical validity of a
particular growth, collision, breakup, slip or high-void correlation.

### Q8a heated-cavity corrector

Each live source evaluation records the normalized gross residual and flux change.
The first evaluation has no predecessor. Subsequent entries identify the winning
stage, gross slot, canonical geometry cell and, for Fourier contact, the ordered
face stage and canonical geometry face. The witness retains both packets, their
directions, the comparison scale, relative tolerance and each packet's lower and
upper interval radii. Heat entering the named cell is positive. Equal residuals
use the smallest geometry cell ID, then stage kind, stage index, gross slot and face
ID. All ranks receive the same winning operands. A capped solve exposes the trace
through `SourceCorrectorExhausted`. Accepted trials expose it through flow diagnostics.
The live trace is omitted from portable restart v5–v9.

The original lagged 16×16 corrector rejected its first 1/128 s step at evaluation
80. Ordered face stage 0, gross slot 48, cell 149, face 159 carried heat out of the
cell. The packet changed from −4.3210916714997438e−5 to −4.3210922569869581e−5 J.
The larger magnitude set the scale. Each packet had 2.8421709430404007e−14 J
of uncertainty in each direction. At relative tolerance 1e−8 the uncovered gap
gave 13.41797022 times the allowed change. The signed packet increments alternated
over the final evaluations. At evaluation 80 the cell had 4.2362546163 J/K of
fixed-pressure caloric response and `dt * sum(G) / C = 0.47211515`.

| Single change to the lagged 16×16 case | Outcome | Winning gross residual on first step |
| --- | --- | ---: |
| Zero Fourier conductance | All 16 steps accepted in five evaluations each | 0.0186524 (QBMM slot 68) |
| Gravity off | First step exhausted | 31493.6171 (Fourier face 875) |
| Zero prescribed slip | First step exhausted | 3.94964718 (Fourier face 74) |
| Population events off | First step exhausted | 13.42438990 (Fourier face 108) |

After an unsuccessful outer evaluation the host solves
\((C+\Delta t L_G)\delta T=C(T_{\rm recovered}-T_{\rm guess})\) for the next
temperature guess. Each ordered Fourier stage evaluates its conductance once per
canonical face using the actual predecessor composition and the stage temperature.
The graph sums these conductances. The last active incident stage on each row supplies
its temperature operand and occupied fixed-pressure capacity
\(C=\sum_a m_a[(\partial u_a/\partial T)_p-p_a(\partial\rho_a/\partial T)_p/\rho_a^2]\).
Equilibrium recovery sums all occupied phases. Separate-temperature recovery uses
the selected phase and its own contact graph. The correction respects the temperature
bounds of the incident stages and recovered phases.
The first physical recovery must succeed within the supplied EOS domains before
the block can supply a correction. If the block or its bounded update is
unavailable, the next evaluation uses the recovered temperature.

The next outer evaluation restarts from accepted inventories and recomputes transport,
conductances, signed face packets, EOS states, pressure work and every physical
acceptance gate. The linear solve contributes only a temperature guess. The final
receipt books one signed pair \((-Q_f,+Q_f)\) per canonical contact, with the same
asymmetric operand intervals and strict subnormal comparison as the original corrector.

The two-cell oracle uses 128 and 384 J/K, \(\Delta t G=384\) J/K and a 5 K
initial difference. Its implicit contact transfers 384 J, reverses to −384 J
when the initial temperatures are swapped, and gives exactly zero for equal
temperatures. A separate ordered-stage oracle checks a contact after diffusion
using composition-dependent liquid capacity and an ideal-gas contribution of
\(n(C_v+R)\) to the equilibrium response.

The manufactured cavities below each completed 16 steps of 1/128 s through
1/8 s with the 80-evaluation cap. Each evaluation count is the maximum for an
accepted step. Residual and conservation columns give the largest value across
accepted steps and all three rank counts. The gross residual limit is 1.

| Grid | Evaluations, serial / MPI-2 / MPI-4 | Gross residual | Absolute mass defect (kg) | Absolute internal-energy defect (J) |
| --- | --- | ---: | ---: | ---: |
| 2×2 | 6 / 6 / 6 | 0.0976422 | 4.44e−16 | 7.06e−11 |
| 4×4 | 7 / 7 / 7 | 0.882228 | 6.66e−16 | 6.89e−11 |
| 8×8 | 8 / 8 / 8 | 0.803010 | 1.55e−15 | 6.52e−11 |
| 16×16 | 11 / 11 / 12 | 0.983561 | 2.44e−15 | 6.16e−11 |
| 32×32 | 14 / 14 / 13 | 0.722382 | 1.42e−14 | 6.66e−11 |

The maximum absolute sum of opposite face packets was zero at every resolution.
At fixed 4×4 mesh the separate timestep study reached the same horizon with steps
of 1/64, 1/128 and 1/256 s. The serial thermal dipole was 0.6779813, 0.6794844
and 0.6802403 K·m, respectively. The circulation and thermal-dipole refinement
checks passed on one, two and four ranks.

## Q7a prescribed planar ALE

For each bound phase the unknowns are extensive species moles, H0, H2, H3 and signed internal
energy. Let \(w_f\) be the certified swept volume rate, oriented from the face owner. A cell uses
the same signed face divergence \(D_c\) for every channel. The pre-source stock satisfies

\[
Q_c^* - Q_c^n + \Delta t\,D_c\!\left[
(\phi_{\rm carrier}^{\rm abs}+\phi_{p}^{\rm slip}-w)
(Q^*/V^{n+1})_{\rm up}\right]=0 .
\]

The native factory assembles the history with \(Q^n/V^n\) and coefficient \(V^n/\Delta t\).
The new concentration diagonal contains \(V^{n+1}/\Delta t\). All channels advance through the
same number of positive extensive sweeps, with diagonal
\(1+\Delta t\sum_f[\sigma_{cf}\phi_{p,f}^{\rm rel}]_+/V_c^{n+1}\).
The species and moment packets already carry their donor's bulk concentration. Each phase selects
its donor using its own relative flux. Counterflow therefore preserves the individual upwind
fractions even when their sum differs from one. Capillarity uses the converged donor
family's resolved EOS volume divided by its certified new bulk volume, including
overlap donors. Planar SSPRK2 uses the interpolated stage bulk volume for each
capillary face trace. Acceptance checks the stored operator residual,
the cell face balances, all closed inventories, species-derived H1, fixed composition, exact
absence and four-moment inversion. Transport-law gates use the accepted volume at entry and
the trial volume at the endpoint.

Standalone planar previews use the explicit motion authority. A reacting
controller supplies acceleration for a forced step, including a step with
gravity as its only source. Chemistry, constructive population events,
interphase exchange, and Fourier contacts evaluate on the live trial geometry.

The motion certificate verifies \(D_c w=(V_c^{n+1}-V_c^n)/\Delta t\). At a closed moving wall
the absolute carrier flux equals the sweep rate, the wall-normal drift is zero and the relative
phase transport vanishes. Each phase carries its own advected material volume
\(W^{\rm adv}_{p,c}=W^n_{p,c}-\Delta t D_c F^V_p\). The flow owner charges pressure work
\(-p_{p,c}^{\rm abs}(W^{\rm final}_{p,c}-W^{\rm adv}_{p,c})\). With \(\theta\) the sum of
the upwind phase material fractions, the absolute pressure projection uses the full target

\[
\frac{\sum_p (W^{\rm final}_{p,c}-W^{\rm adv}_{p,c})}{\Delta t}
+\frac{\sum_p W^n_{p,c}-V_c^{n+1}}{\Delta t}+D_c(\theta w).
\]

A direct `preview_ale` accepts supported native inputs. The reacting controller evaluates the
target once per preview and invokes its private coherent source path on live trial geometry.
Population laws receive the trial location, volume and epoch. Paired population allocations,
controller ownership and transport-first source convergence use the Q3 rules.

Preview returns with accepted geometry and absolute face flux restored. Its owned certificate
identifies the creating solver and motion authority, local maps, old and new volumes, swept rates
and target. These lifetime identities survive reuse of a former object address.
Trial reports use the retained bulk volumes and geometry epoch. Another preview or rollback
can change the raw mesh epoch while the accepted generation and the earlier trial remain valid.
Commit requires collective agreement on the selected preview and exact restaging of its
certificate. It prepares the field imports and publication before accepting the motion and
publishes the retained state, absolute flux, diagnostics and interval receipts together.
Target, thermodynamic and population laws run during preview. Commit replays their retained results.

A motion checkpoint preserves the accepted geometry and native QBMM publication, including
the controller fingerprint and available interval receipts. The version 6 portable image
also binds the original reference map, motion axis, deformation start, displacement and
quality limits, GCL tolerances, accepted surface and deformed edges. For an accepted displacement,
the image records the prior surface and timestep. The reader reconstructs the previous cap
position and checks the absolute exterior flux against the resulting wall sweep, including zero
flux at stationary walls. Before publishing, it checks the receiving EOS and the effective
mixture viscosity on the restored geometry. After restore, the motion object exposes equal old and
new control volumes at the restored surface, a zero timestep and zero pending mesh sweep. The solver
retains the absolute flux from its last accepted physical interval. Fixed-grid controller history and a moving controller’s motion authority
are distinguished at checkpoint and restart. A newly attached moving controller can export a
fresh initial condition. After an interval produced on a fixed grid, its first accepted moving
step establishes the moving history for export. The image retains per-rank
canonical state, clock, solver diagnostics and absolute face flux, including moving-wall history.
A controller-written v6 image also preserves the accepted corrector count, reaction extents,
heat and transfer totals, and per-phase population births, deaths and number changes. Prior raw
interval receipts remain unavailable on portable restore.
Direct callers use `serialize_qbmm_restart(motion)` and `restore_qbmm_restart(bytes, motion)`
for numeric targets. Both overloads also accept a named target identity and positive revision.
The reacting controller supplies that pair through its own `serialize_qbmm_restart()` and
`restore_qbmm_restart(bytes)`. Each rank restores its own image with matching owned and overlap
maps and the same target policy. A new motion authority is constructed
on the original reference mesh so that its next displacement uses the same deformation map.

## Q7b node-dependent slip on a fixed Cartesian mesh

Select `Velocity::NodeDependentSlip` and `FamilyTransport::KineticEuler` together.
`Options::qbmm_node_slip_laws` follows physical EOS order. Each bound family supplies one
immutable `QbmmNodeSlipLaw` matching its schema declaration, identity, revision, units, bases
and inclusive SI ranges. Every unbound law slot is empty. Omit the initial
`CellState::drift_velocity` for all-kinetic states. A mixed layout can supply ordinary phase
drifts in physical order with a zero placeholder at every kinetic slot. The law supplies the carrier-relative vector in m/s for one active atom.
Its input includes physical mass per bubble, equivalent spherical diameter, donor pressure and
temperature, and separate family-gas and carrier-liquid concentrations in their EOS volumes.
For active capillarity, the diameter and optional node concentration use the
donor atom's internal EOS state. The absolute pressure input is the carrier
pressure. Phase concentration and occupied volume describe the whole family.
Node inputs also carry the internal and Laplace pressures, density, surface
tension, and area. Family applicability checks inspect every active atom and
node-slip applicability checks the selected atom.
The law runs deterministically on the donor owner and makes no MPI calls. It takes no numerical
timestep. Slip-speed applicability uses the returned vector. Interval applicability uses the
substep actually taken. An out-of-range `ReportOnly` observation is retained. A failed
`RejectOutside` gate rejects the entire preview collectively.

### Transport, conservation and pressure work

Use the absolute carrier flux frozen for the current corrector and the face area vector directed
from the canonical owner cell \(L\) toward its neighbor \(R\). For an atom in donor cell \(d\),

\[
 g_{d,a}=\phi_{c,f}^{abs}+\mathbf u_{rel,d,a}\cdot\mathbf A_f,\qquad
 q_{L,a}=\max(g_{L,a},0),\quad q_{R,a}=\min(g_{R,a},0).
\]

Quadrature indices belong to a single donor reconstruction. Every active direction transfers a
signed count \(b=h q_{d,a}w_{d,a}/V_d\) using donor **bulk** volume, and carries all these
extensive quantities together.

| Channel | Signed integrated transfer |
| --- | --- |
| Moments of scaled mass \(\xi_a=x_a/x_*\) | \(b(1,\xi_a,\xi_a^2,\xi_a^3)\) |
| Moles of species \(s\) and physical mass | \(bY_s x_a/W_s\) and \(b x_a\), with species authoritative |
| Internal energy and material work volume | Common pressure uses \(b x_a U_d/M_d\) and \(b x_a/\rho_{p,d}^{EOS}\). Active capillarity recovers the donor temperature from its stage energy and uses \(b x_a e(T_d,p_a,Y_b)\) and \(b v_a\). |
| Physical momentum | \(b x_a(\mathbf u_{c,d}+\mathbf u_{rel,d,a})\) |

Coincident presence applies to each directed packet. Opposite streams can cancel any subset of
the signed face moments. Recover the thermodynamic trace of an arriving phase before using it
as a donor. Closed boundaries transfer zero material. The source stage sees the final transported
stocks once per corrector. Interphase exchange and diffusion own their declared enthalpy terms.
The native work term uses \(-p(W^{final}-W^{adv})\), where \(W^{adv}\) starts from accepted
material volume and includes the signed volume transfers.

Each substep exchanges owner traces on the one-ring halo, forms canonical face rates and
returns all outgoing reservations to donor owners. The maximum across owners, families and atoms
selects one duration \(h\) satisfying

\[
 C_{c,a}=\sum_{f\in c}h[\sigma_{cf}g_{c,a,f}]_+/V_c
 \le \mathtt{kinetic\_cfl}\le 1 .
\]

Owners use the actual fractions to check the positive remainder \((1-C_{c,a})w_{c,a}\).
Canonical packet incidences update cell stocks before moment inversion and the next owner-law
evaluation. Zero transfer preserves the original stocks. Full evacuation yields exact absence
when the remaining work volume is within twice the reconstruction tolerance scaled by gross work volume.
An empty owner enters each exchange, reduction and failure fence. Rejection on invalid arithmetic,
lost time progress or exhausted `maximum_kinetic_substeps` preserves the accepted state and
previously retained valid trials.

For the pressure linearization, each active donor branch contributes
\(\alpha=w_a v_a/V_d\) to \(\theta\) and
\(\alpha\,\mathbf u_{rel,d,a}\cdot\mathbf A_f\) to \(S\). At an exact zero of \(g\), use
one half of each tied branch in both coefficients. Here \(v_a\) is the node EOS volume,
which equals \(x_a/\rho_{p,d}^{EOS}\) for common pressure. With the corrector carrier flux fixed, the
substep-time averages satisfy \(\bar F^V=\bar\theta\phi_c+\bar S\) against the direct material
volume packet. When the binary64 derivative loses precision at the subnormal scale,
`pressure_rounding_flux` records the coefficient representation correction at the frozen
carrier flux. The receipt retains the independently accumulated physical slip coefficient.
The pressure solve evaluates \(F^V(\phi)=F^V(\phi_0)+\bar\theta(\phi-\phi_0)\) using the
direct all-phase rate at the frozen flux \(\phi_0\). Near cancellation it retains the
binary64 subtraction residual so the carrier offset remains visible in the material rate.
The receipt checks the physical split before rounding and records the remaining
representation difference at the anchor. A zero represented derivative retains the
prescribed rate and requires positive EOS susceptibility on every cell for pressure anchoring.

### Momentum, receipts and continuation

Summing both streams across the kinetic and ordinary phases gives nonnegative mass rates
\(F^+,F^-\). The carrier operator transports \(F^+\mathbf u_L-F^-\mathbf u_R\). Net upwinding
plus the symmetric two-cell coefficient \(\min(F^+,F^-)\) supplies both contributions, including
at zero net mass flux. The drift flux uses each atom's own donor slip. For kinetic phases the
accepted and trial momentum storage includes \(\mathbf D_p=\sum_a w_ax_a\mathbf u_{rel,a}\).
The endpoint law runs after sources and thermal recovery, outside the pressure root. The
barycentric velocity is \((M_{tot}\mathbf u_c+\sum_p\mathbf D_p)/M_{tot}\).

In `PhaseFaceTransport`, an engaged `qbmm_flux[p]->kinetic` selects the directional representation.
Its forward and backward rates retain the canonical face sign. The legacy phase-volume-flux
slots are zero placeholders for kinetic families. The receipt records the actual pressure
coefficients and the mixture momentum inputs. The directional `carrier_momentum_flux`
uses the frozen transport trace. The mixture's `implicit_carrier_momentum_flux` uses the
solved owner and neighbor velocities before the separate pressure correction. `qbmm_report()` uses the retained endpoint
closure for drift and barycentric velocity, and reports the final corrector's subcycle count,
maximum used CFL, atom applicability and directional face evidence when the interval is available.

A checkpoint retains the endpoint closure and historical interval. A portable v7 kinetic image
binds the numerical method, velocity mode, law metadata, CFL and finite subcycle limit, and
retains endpoint node velocities and drift momentum for old momentum storage on continuation.
Commit, restore and reporting use the retained slip closure without invoking its evaluator.
Portable restore uses the original partition and reports prior raw interval packets as unavailable.
A fresh native flow can restore an image from a reacting controller and report immediately.
Attaching the matching controller restores its accepted diagnostics before the next preview.
The archive binds the endpoint EOS volumes used for applicability and the corresponding
retained velocities. Hard instantaneous ranges are checked on these operands during restore.
Portable restore recomputes derived drift momentum from the retained nodes and accepts older
rounding only within a componentwise bound from the absolute node momenta. Live closures require
exact agreement with the canonical calculation.
Earlier portable versions require their original model selections. The v7 kinetic image uses
a fixed Cartesian mesh without capillarity. Kinetic transport rejects moving meshes, SSPRK2,
BDF2, separate temperatures, variable composition, and bulk-gas conversion.

### Q8b fixed Cartesian kinetic gravity

A reacting controller may supply a uniform `body_acceleration` in m/s² with
`NodeDependentSlip + KineticEuler`. A prescribed node law supplies its own relative
velocity. A gravity-dependent law sets `required_body_acceleration_m_per_s2` at
construction and receives that same acceleration in its input, including during
initialization of old drift momentum. The receiving controller must match the declared
dependency on every rank. A supplied zero vector selects the forced pressure and restart
policies. With acceleration absent, kinetic transport retains the v7 policy.

For the face from owner \(L\) to neighbor \(R\), use the owner-oriented area vector \(A_f\),
cell-center displacement \(d_f\), mean post-material density \(\bar\rho_f=(\rho_L+\rho_R)/2\)
and the same pressure residual in both reconstructions,

\[
r_f=\pi_R-\pi_L-\bar\rho_f g\cdot d_f,\qquad
G_c\pi=\rho_c g+\operatorname{LS}_{\rm interior,c}(r).
\]

The provisional absolute face rate is
\[
\tilde\phi_f=\overline{\tilde u}\cdot A_f
+\Delta t\,\overline{(G\pi-\rho g)/\rho}\cdot A_f
-\frac{\Delta t\,|A_f|}{\bar\rho_f |d_f|}r_f .
\]
Static walls have zero rate and supply no gradient sample. The cell pressure correction
uses `CellPressureGradient::Interior`. The directly accumulated volume rate anchors
\(F^V_f(\phi)=F^V_{f,0}+\bar\theta_f(\phi-\phi_{f,0})\). Exact ties use the symmetric
half derivative. The operator checks nonnegative mobility, EOS anchoring where mobility
vanishes, and the final corrected physical material continuity.

In the unconditioned caloric solve, a forced kinetic candidate retains the transported
temperature when it exactly satisfies the recovered enthalpy equation at the current
pressure. Otherwise safeguarded Newton steps interleaved with bisection stay within
the supplied EOS bounds and use the sensible caloric scale `T dH/dT` for convergence.
The exact seed check preserves stationary volume without charging a kinetic withdrawal
for inversion roundoff. The physical energy and conditioning gates still apply.

For a stationary one-dimensional Cartesian column with axial gravity, an absolute
pressure rounded to binary64 can leave a small apparent edge imbalance. The column
check integrates the trapezoidal head from actual densities and requires one common
pressure datum inside every cell's asymmetric rounding interval. Native
rounding determines which endpoints belong to the interval. Adjacent pressures can
coincide when the integrated head fits those intervals. This applies only to
mechanical pressures recovered from those same
absolute pressures, with unchanged physical inventories, zero material transport,
zero volume target, zero slip and no other impulse. Independent higher-precision
mechanical data and resolvable column-head errors retain their driving residual.
Multidimensional heads use the direct interior residual.

The source stage books one post-material \(M_c g\Delta t\) per corrector candidate.
The carrier predictor includes old-to-new node drift momentum and both directional
mass rates. The solved predictor velocity enters the implicit carrier face receipt.
Projection supplies the final cell velocity and its pressure impulse. Body and other
external impulses are retained separately in kg m/s before their sum enters the physical
momentum equation. In the balanced predictor the hydrostatic pressure contribution cancels
the matching booked body impulse before rounding, preserving a small collinear reservoir
impulse. The force creates no caloric source.

Portable v9 uses little-endian 64-bit words. Magic and version are followed by the payload
type (3 for fixed kinetic), force presence, three SI components, the balanced pressure
and thermal revisions, advancement controls, the physical-provider fingerprint, and the
accepted split impulse when available. An advanced image also carries the interval start,
duration and rank-local body, other and total impulse operands. Restore checks the
clock, the local body impulse against the canonical post-material species mass, and the
three independently reduced totals before publishing the endpoint. The common
state header checks the rank-local mesh and partition, ordered phase roles, declared EOS
schema, species catalog, family stamps, law and controller signatures, and the kinetic
CFL and substep policy. It retains the v7 endpoint node velocities, drift momentum,
EOS volumes, accepted face rates and interval summaries. A receiving flow can report
the accepted endpoint before attachment. Continuation requires the matching controller.
Owner checkpoints retain raw interval receipts. Portable history exposes only the saved
summaries. Unforced Cartesian kinetic, unforced linear, planar and fixed implicit archives keep their
original wire versions and decoders.

For a built-in ideal gas, v9 binds the gas constant and every species' heat capacity,
reference temperature and reference energy. For an opaque EOS, liquid property law or
supplied gas transport callback, declare a `ThermalLawIdentity` in the corresponding
physical-phase slot of `Options::qbmm_eos_law_identities`. A supplied mixture
viscosity law also needs `Options::qbmm_mixture_viscosity_identity`. Each declaration
contains a name, revision and matching catalog fingerprint. Update its revision when
the callback or its parameters change. These bindings include unoccupied phases.
A forced accepted endpoint retains its controller signature and aggregate diagnostics
across detachment, reattachment and native re-encoding.

The serial, MPI-2 and MPI-4 column oracles integrate the hydrostatic head from the
actual ideal-gas and liquid inventories. Three accepted steps gave zero maximum
speed, absolute face rate and edge defect for the stratified and reversed columns
and the nonaxial constant-density head with dyadic data. With axial gravity of
−0.981 m/s², speed and face rate remained zero and the maximum raw edge defect
was 5.33×10⁻¹⁵ Pa. Opposite 0.001 Pa perturbations produced opposite vertical
velocities of magnitude 4.74×10⁻⁶ m/s. The flat-pressure stratified starts gave mean
vertical velocities of −0.014677 and +0.014684 m/s on the first step.
For weights 2 and 1 at scaled masses 1 and 3, the isolated-face test used
\(s=1/8\) m/s and \(A/V=4\) m⁻¹. The four upward rates were 2, 4, 10 and 28 per second.

The four-step closed plume transports two sizes across a rank face. The table gives
the serial values. The same assertions ran on two and four ranks.

| Quantity at 1/16 s | Prescribed slip, force absent | Prescribed slip with gravity |
| --- | ---: | ---: |
| Fine / coarse number centroids (m) | 0.504762 / 0.512477 | 0.504153 / 0.511876 |
| Gas mass centroid (m) | 0.509391 | 0.508787 |
| Fine / coarse mean rates into the top layer (s⁻¹) | 0.842330 / 1.223470 | 0.817766 / 1.210114 |
| Gas retained in the top layer (kg) | 0.0176279 | 0.0173754 |
| Integrated liquid return volume (m³) | 0.000861892 | 0.00134738 |
| Bottom minus top pressure (Pa) | −1.40745 | 9.65712 |

A separate two-cell counterflow took four kinetic substeps. The independent donor
replay transferred 0.00774147 kg upward and 0.0140850 kg downward, recovered the
change in drift momentum and checked the carrier momentum row. The full-step
body impulse was −0.4375 kg m/s along the column. MPI-4 used two empty owners.

The forced and explicit-zero restart fixtures each write two successive accepted
states. A separate process reads the first image, advances once, and compares its
canonical state, retained closure, face rates and diagnostics with the second image
on the same partition. Owner-checkpoint replay checks the same continuation in memory.
The rejection cases vary force presence and components, node-law revision, EOS and
viscosity bindings, controller signature, payload type, method, interval duration and
impulse totals. A failure on one owner preserves the accepted state and the previously
valid preview. The v7 continuation check retains absent forcing.

## Q7c realizable linear SSPRK(2,2) on fixed meshes

Select `QbmmModelOptions::FamilyTransport::RealizableLinearSSPRK2` with
`Velocity::SharedCarrier` or `Velocity::SuppliedPhaseSlip`. The family transport controls are separate from
`QbmmModelOptions::transport`, which keeps its `ScalarTransportDiscretization` type
for the transient backward-Euler upwind background. The fixed mesh supplies oriented face
rates, bulk volumes and physical centroids. Native cylindrical sectors use the volume
centroid of the sector and the surface centroid of each curved face. A polygonal
`SemiStructuredXY_Z` cylinder uses the metrics of its extruded polygons. The native
cylindrical mesh constructor requires a positive inner radius. A closed exterior wall has
zero transport in both Runge–Kutta stages.

Supplied slip is an immutable per-cell velocity \(\boldsymbol d_{a,c}\) in m/s shared by
all atoms of family \(a\). At an interior face, the canonical owner projects the
midpoint of the two adjacent cell drifts onto the oriented face area vector
\(\boldsymbol A_f\). The resulting signed slip rate is
\(s_{a,f}=\tfrac12(\boldsymbol d_{a,o}+\boldsymbol d_{a,n})\cdot\boldsymbol A_f\).
The family advection rate is \(q_{a,f}=\phi_f^{\rm abs}+s_{a,f}\) on a fixed mesh.
Different families can select different donors on one face. Shared-carrier transport
sets \(s_{a,f}=0\). Both modes set every exterior family rate to zero.
The supplied-slip projection adds the binary64 product residuals before selecting
the donor so opposing carrier and drift rates retain their represented difference.

### Donor reconstruction and stage acceptance

Let \(Q_i=(n_s,H_0,H_2,H_3,U)_i\) denote extensive family inventory and
\(B_i=Q_i/V_i\). At each stage the donor owner gathers neighboring densities from a
one-ring cell halo. The same geometric stencil acts on each independent component. The
derived slope of \(H_1\) is \(\sum_s W_s\nabla B_{n_s}/x_*\).
For face centroid \(r_f\) and cell centroid \(r_i\), put
\(d_{if}=\nabla B_i\mathbin{\cdot}(r_f-r_i)\). Exterior walls contribute no
fictitious neighbor stocks. An exactly empty donor uses a zero slope.

For each transporting face, the weighted sum of neighbor displacements must reproduce
the donor-to-face displacement to roundoff. This admits one-dimensional and planar
stencils when they determine the active trace. A two-sector annulus with one radial
cell can have both cell centroids on a line that misses their common angular face
centroid. Affine fields that agree on that line can differ at the face. A nonzero flux
across such a face rejects collectively.

For a stage of duration \(h\), define the outgoing fractions and their donor total by

\[
c_{a,if}=h[\sigma_{if}q_{a,f}]_+/V_i,\qquad C_{a,i}=\sum_f c_{a,if}.
\]

Owners agree on a common substep with \(C_{a,i}\le\mathtt{linear\_cfl}\le1/2\) for every family.
The default cap is \(1/2\). Exhausting `maximum_linear_substeps` or losing representable
time progress rejects the preview. Starting at one, the owner halves one common limiter
\(\ell_i\) for all components and all outgoing faces, with zero available as the upwind
fallback. A candidate must certify every outgoing trace **and** the material left behind.

\[
T_{if}=B_i+\ell_i d_{if},\qquad
R_i=B_i-\frac{\sum_f c_{a,if}\ell_i d_{if}}{1-C_{a,i}}.
\]

A certificate checks the species mass relation under the Q1 binary64 policy, exact
zero for excluded species, exact vacuum, the Q1 inversion with positive support, and
the signed energy interval \(e_{\min}m\le B_U\le e_{\max}m\). Here
\(m=\sum_s W_s B_{n_s}\), and the specific-energy bounds come from occupied members
of the donor stencil. In particular, an unoccupied neighbor contributes no zero-valued
specific-energy sample. Negative reference energies are valid.
The bound comparison uses the signed cross-products of extensive energy and
species-derived mass. It remains meaningful for representable energy stocks whose
specific energy would underflow a binary64 division.
Ordering uses the sign of the scaled difference. For independently rounded stocks at
a bound, the allowed cross-product defect is at most two binary64 epsilons times the
sum of the two product magnitudes. There is no absolute energy floor.

The implementation represents a trace as \(V_iT_{if}\) and the retained stock as
\(V_i(1-C_{a,i})R_i\). Both scale factors are strictly positive. Retaining this scale through
the cone test and packet calculation avoids an independent division and rounding of
each moment at a rank-one boundary. Species remain authoritative for the mass moment.
A positive decomposition of a singleton can change its weight while retaining its
support. A slope that would move that support uses the first-order fallback.

Canonical face owners distribute the certified packets needed by incident cells. A
forward-Euler stage combines \((1-C_{a,i})R_i\) with
\(\sum_{f\,\mathrm{in}}h|q_{a,f}| T_{jf}/V_i\). Each coefficient is
nonnegative even when the frozen carrier flux has nonzero divergence. SSPRK(2,2) applies
this operation twice and takes half the starting stock plus half the second forward-Euler
result. Both stages require certified represented endpoints.

### Physical packets, correctors and restart

Each substep contributes \(h(F^{(1)}+F^{(2)})/2\) to the interval integral. The stages
carry species, count, both shape moments, signed energy, species-derived mass, material EOS
volume, pressure coefficients and momentum. For active capillarity, each limited
trace recovers temperature and node properties from its represented family energy
at frozen carrier pressure. The same recovered volume determines its direct
work-volume rate and pressure coefficient. The source snapshot and pressure work
\(-p(W^{final}-W^{adv})\) consume the resulting transport. The corrector freezes its
carrier flux across both stages and evaluates the coupled sources on the transported
state. The spatial accuracy qualification concerns this explicit advection operator.
Whole-step temporal accuracy also depends on the background flow, pressure and source
integration.

For an interior family face with zero family rate, both one-sided EOS traces contribute
half their material-volume coefficient to the pressure derivative. Each side starts at
the donor's accepted limiter and can reduce its slope to an admissible trace for this
zero-rate face. An unresolved offset uses the stage-center value. These ties carry
zero material, energy and momentum. Each stage contributes the selected EOS
fraction to the pressure derivative \(\theta\) and its product with \(s_{a,f}\) to the
physical slip volume rate \(S\), with the same half-branch weights at a tie. Pressure
is anchored at the directly transported material rate \(J_0\). The difference
\(J_0-\theta\phi_f^{\rm rel}-S\) is retained separately as a representation residual.
Each signed mass packet uses the selected donor's cell drift to form its drift
momentum. The carrier momentum solve uses the directional mass rates and includes
the drift-flux divergence and the change in stored drift momentum once.

`owned_phase_transport()` exposes the final corrector's interval-averaged face rates.
A live trial or its accepted report retains the interval packets. Owner-bound checkpoints
preserve the accepted interval. For common-pressure configurations, portable version 8 binds the method, algorithm revision,
CFL and subcycle cap at an accepted step boundary. The model stamp distinguishes
linear supplied slip from both shared-carrier linear transport and implicit supplied
slip. The canonical state retains the supplied cell velocities. A new process resumes from canonical
state and accepted carrier flux on the same partition. It needs a single accepted time
level. Raw historical face receipts follow the existing portable restart availability policy.

The trial diagnostics, report and available interval expose `family_transport`,
`linear_substeps`, `linear_stages`, `maximum_linear_cfl`, `maximum_linear_stage_residual`
and `maximum_linear_step_residual`. The residuals measure the worst cell and channel
balance over the forward-Euler stages and the substep averages, respectively. They are
normalized by the configured conservation tolerance and must be at most one.

### Smooth-interior spatial convergence

The prescribed-transport test rotates two positive atom weights at scaled masses 1 and 2
and a signed energy perturbation through a fixed interval of 0.01. A streamfunction
sets the face-integrated divergence-free carrier flux and tapers it to zero outside the
vortex. All three meshes use one axial layer. The native cylindrical sector has curved
radial faces. The semi-structured sector has straight-sided quadrilaterals in XY.
Tensor-product Gauss quadrature integrates the analytic initial and rotated final
densities over each physical cell, using the polar or bilinear Jacobian where appropriate.
The error is the volume-weighted mean absolute density error. Each reported order is
the logarithm to base two of successive errors.

| Mesh | Channel | 16 × 16 | 32 × 32 | 64 × 64 | 16 → 32 | 32 → 64 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Cartesian | H0 | 3.474e-05 | 8.771e-06 | 1.979e-06 | 1.986 | 2.148 |
| Cartesian | H1 | 5.172e-05 | 1.355e-05 | 3.146e-06 | 1.933 | 2.106 |
| Cartesian | H2 | 8.996e-05 | 2.383e-05 | 5.703e-06 | 1.917 | 2.063 |
| Cartesian | H3 | 1.713e-04 | 4.484e-05 | 1.098e-05 | 1.933 | 2.030 |
| Cartesian | species A | 1.293e-05 | 3.387e-06 | 7.866e-07 | 1.933 | 2.106 |
| Cartesian | species B | 1.940e-05 | 5.080e-06 | 1.180e-06 | 1.933 | 2.106 |
| Cartesian | U | 1.696e-05 | 4.133e-06 | 9.271e-07 | 2.037 | 2.156 |
| Cylindrical sector | H0 | 3.501e-05 | 8.777e-06 | 1.923e-06 | 1.996 | 2.190 |
| Cylindrical sector | H1 | 5.222e-05 | 1.361e-05 | 2.972e-06 | 1.940 | 2.195 |
| Cylindrical sector | H2 | 9.023e-05 | 2.389e-05 | 5.211e-06 | 1.917 | 2.197 |
| Cylindrical sector | H3 | 1.705e-04 | 4.487e-05 | 9.844e-06 | 1.926 | 2.188 |
| Cylindrical sector | species A | 1.306e-05 | 3.403e-06 | 7.431e-07 | 1.940 | 2.195 |
| Cylindrical sector | species B | 1.958e-05 | 5.105e-06 | 1.115e-06 | 1.940 | 2.195 |
| Cylindrical sector | U | 1.725e-05 | 4.205e-06 | 9.281e-07 | 2.036 | 2.180 |
| Polar XY/Z extrusion | H0 | 3.510e-05 | 8.790e-06 | 1.930e-06 | 1.998 | 2.187 |
| Polar XY/Z extrusion | H1 | 5.233e-05 | 1.363e-05 | 2.981e-06 | 1.941 | 2.193 |
| Polar XY/Z extrusion | H2 | 9.052e-05 | 2.391e-05 | 5.215e-06 | 1.921 | 2.197 |
| Polar XY/Z extrusion | H3 | 1.706e-04 | 4.487e-05 | 9.833e-06 | 1.927 | 2.190 |
| Polar XY/Z extrusion | species A | 1.308e-05 | 3.406e-06 | 7.452e-07 | 1.941 | 2.193 |
| Polar XY/Z extrusion | species B | 1.962e-05 | 5.110e-06 | 1.118e-06 | 1.941 | 2.193 |
| Polar XY/Z extrusion | U | 1.723e-05 | 4.206e-06 | 9.287e-07 | 2.035 | 2.179 |

The finest-grid test also advances the same interval in two and four equal steps.
For the seven requested channels, the largest difference between the one-step and
two-step solutions is below 2% of the measured one-step spatial error. Each successive
time refinement must change the solution by less than 5% of that error. The two
species have different positive mass fractions and molar masses. Their proportional
errors and the derived first-moment error reflect their fixed composition.


## Q8c fixed shared-carrier SSPRK(2,2) with gravity

A reacting controller can supply one uniform acceleration in m/s² for closed Cartesian grids,
native cylindrical sectors and complete annuli, and qualifying orthogonal polygonal disks or
annuli extruded in Z. The native annulus has a positive inner radius. Its azimuthal seam is an
interior face with one owner and two incident cells. Polygonal disks can include the axis.
A forced XY/Z extrusion must have an edge-connected base with one outer boundary and, for an
annulus, one nested concentric inner boundary. The corners on each wall follow the circle
around its center. A straight facet may have intermediate collinear vertices. This check uses
the boundary geometry independently of patch names.
Each transporting SSPRK2 trace still requires a resolvable face-centroid offset. The forced
method certifies the common reconstruction factor against every interior face the cell could
supply. A small transverse rate can then reverse without adding or removing a constraint on
a large radial or axial packet. Only actual outflow contributes to the donor withdrawal or
CFL. Both donors supply pressure derivatives at an exact tie. A nontransporting, unresolved
offset uses its cell-center trace. The v8 method retains its outgoing-face limiter.
For the forced TVD-MC method, the resolved stencil specific-energy envelope bounds
each face trace and its reflection through the donor mean. With total outflow limited to half a cell volume,
the retained stock is a nonnegative combination of the donor mean and reflected traces.
The resulting specific-energy bound applies to any subset of outgoing faces. The method
also certifies the actual rounded traces and retained inventory.
Q8c covers the fixed geometry combination with shared carrier and disabled
bulk-gas conversion. Q8f extends this combination to prescribed planar motion.
Supplied-slip SSPRK2 rejects in both cases.

Pressure reconstruction uses the Q8b edge residual with the actual center displacement in
Cartesian coordinates, including across the seam. The scalar area and center distance set the
pressure mobility. The owner-oriented area vector projects the velocity onto the same face.
In particular, a curved radial sector face has area \(r\,\Delta\theta\,\Delta z\).
The cell reconstruction uses interior differences, with zero carrier flux at a static wall.
The reacting source books one post-material \(M_c g\,\Delta t\) per cell in each private
corrector candidate. Both RK stages and all substeps share the frozen carrier flux. Their
half-weighted species, energy, material-volume, momentum and pressure-derivative packets feed
the outer solve. Replacing a candidate, committing it or restoring it introduces no further
body impulse. An explicit zero acceleration selects the same pressure and thermal policies.

If the unrelaxed occupancy, flux, continuity, thermal, source and transport checks pass but
a Fourier contact dominates the failing gross residual, Q8c takes a quarter step in the next
pressure, carrier-velocity and face-rate guesses. The Fourier block supplies the next
temperature guess with its own bound-preserving step. The realizability-only method
also limits that thermal step to a quarter to suppress a late Fourier reversal.
On a semi-structured mesh with active grouped transport, the corrector retains
these damping choices for the rest of the trial once late Fourier damping engages.
The next corrector recomputes both RK stages, physical sources, EOS recovery and projection
from the accepted predecessor. Every accepted heat packet uses the two temperatures actually
supplied to its face law. The heated tests also measure the difference obtained by evaluating
the contact again at the recovered endpoint temperatures.

Portable v9 payload **4** and linear revision **1** together identify the forced all-incident
limiter, including for supplied zero acceleration. A bare v8 revision **1** uses the outgoing
limiter. The two policies can produce different face packets on the same inputs. The v9 payload
retains the CFL and substep controls, stage counts, maximum CFL and normalized stage and step residuals. Its forced header binds
the supplied acceleration, balanced pressure and thermal revisions, physical providers,
advancement controls and reacting controller. The endpoint checks the same partition,
geometry, EOS and family bindings as the writer. An accepted forced interval carries the
split impulse, clock and rank-local impulse operands for validation against the endpoint mass.
Owner checkpoints retain the raw receipts. A fresh reader exposes the archived summaries
and requires the matching controller for advancement. V9 payload **3** continues to identify
forced Cartesian kinetic transport. Versions 5 through 8 retain their own layouts, and a
bare v8 linear image binds absent force.

The public report adds `balanced_linear_pressure_policy`, `forced_linear_thermal_policy`,
`linear_cfl_limit` and `linear_substep_limit`. The two revision fields engage for supplied
acceleration, including zero. The Q7c table measures smooth-interior prescribed family advection
with the unforced outgoing-trace limiter. The Q8c tests measure stage replay under gravity
and grid and timestep sensitivity of heated vessels with a backward-Euler background.

### Numerical evidence

The serial, MPI-2 and MPI-4 rest tests advanced three steps on each mesh. The table gives
the largest speed, interior or wall face rate, and trapezoidal pressure defect over the
stratified, reversed, constant-density oblique and absent-gravity rest cases at all three
rank counts. The oblique acceleration was (0.5, −0.25, −1) m/s². Positive and negative
flat-pressure starts accelerated in the corresponding axial direction.

| Mesh | Speed (m/s) | Face rate (m³/s) | Edge defect (Pa) |
| --- | ---: | ---: | ---: |
| Cartesian | 2.61e-15 | 2.48e-15 | 3.53e-13 |
| Native walled sector | 1.11e-14 | 8.21e-16 | 8.29e-13 |
| Native annulus with seam | 5.59e-15 | 3.64e-15 | 7.41e-13 |
| Polygonal disk | 9.37e-15 | 7.46e-15 | 8.46e-13 |
| Polygonal annulus | 4.1e-15 | 4.24e-15 | 6.93e-13 |

The balanced circulating replay used 4 substeps, 8 stages and 6 source evaluations.
The maximum mass-rate discrepancy against the two-stage replay was 2.22e-16 kg/s.
The endpoint body impulse was -5.81818182 kg m/s axially. The rotating native annulus
also transferred family mass across its azimuthal seam on a partition boundary.

Both heated vessels ran to 1/8 s. The table gives serial values on four radial and four axial
cells at the matched 1/64 s timestep, with inner-wall heating and outer-wall cooling. Reversing
the wall powers reversed circulation and the temperature and pressure dipoles. Removing gravity
suppressed vertical circulation while retaining the thermal dipole.

| Vessel | Inner / outer vertical speed (m/s) | Circulation (m²/s) | Thermal dipole (K m) | Pressure dipole (Pa m²) | Gas fraction | Bubble area (m²) | d₃₂ (m) | Inner / outer wall heat (J) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Native sector | 0.001055 / -0.0007561 | 0.00062299 | 0.54897 | 0.0021914 | 0.5 | 30.8522 | 0.109392 | 600 / -600 |
| Polygonal annulus | 0.0006186 / -0.000444 | 0.00027153 | 0.50709 | 0.0028711 | 0.5 | 174.527 | 0.109392 | 3394.11 / -3394.11 |

At fixed timestep, doubling the radial and axial resolution changed circulation by 32.6% in the
native sector and 7.4% in the polygonal annulus. Halving the fine-grid timestep changed
circulation by 5.25% and 15.72%, respectively. The polygonal case needed a further
halving to 1/256 s to meet the 15% sensitivity criterion (11.13% on the finest pair).
These differences use the larger magnitude of each pair as their denominator.

Every interior Fourier contact booked an equal and opposite pair. Across all cases and ranks
the largest discrepancy against the heat computed from the actual face-law operands was
1.39e-17 J. Re-evaluation at recovered endpoint temperatures differed by up to
6.17e-12 J. The largest relative difference was 2.0 on a nearly isothermal contact with
opposite packet signs. The largest difference expressed in units of temperature spacing was
701 ULPs. These maxima are taken independently and compare different evaluation states.
The maximum momentum budget defect was 2.66e-14 kg m/s. Pressure work was reconstructed independently from face-advected
phase volumes, endpoint EOS volumes and phase pressures.

At one, two and four ranks, forced and supplied-zero tag-4 shards resumed in a fresh process
with the uninterrupted state, face fluxes and stage diagnostics. Owner checkpoints retained
the interval receipts. In the one-cell MPI case, a damaged shard on an empty owner rejected
collectively, and the controller could still commit its earlier valid preview.


## Q8d axial kinetic transport in a closed cylindrical vessel

`KineticEuler` with `NodeDependentSlip` admits a fixed native walled sector, a full native
annulus with a periodic azimuthal seam, and an orthogonal polygonal disk or annulus extruded
in Z with `SemiStructuredXY_Z`. The disk may include the center axis. Each participating
cell has positive volume and a complete neighbor halo. The polygonal base follows the
closed-wall tests described in Q8c. Physical end caps and side walls have exactly zero
transfer, including the upper end cap when all occupied nodes rise.

Velocities are expressed in Cartesian components. Every evaluated or restored node must have
exactly zero x and y slip. In a mixed layout, unbound background phases retain their
ordinary implicit transport and phase-drift contract. The same axial condition applies to a supplied body acceleration and
any acceleration dependency declared by a node law. A nonzero transverse component rejects
collectively before publication. The carrier can have radial, azimuthal and axial motion.
For a curved radial face, the scalar area is \(r\,\Delta\theta\,\Delta z\) and the
owner-oriented area vector points along the midpoint normal. Axial slip therefore contributes
exactly zero to the normal rate on radial and azimuthal faces. The frozen carrier rate can
still move material across either face, including an interior azimuthal seam joining two
partitions. An active outgoing atom requires the donor's one-ring displacement stencil to
reproduce the cell-to-face offset.

All dimensions share the kinetic all-face donor CFL and substep schedule. The momentum solve
uses the directional mass rates, donor drift-momentum flux and the change in stored endpoint
drift momentum. A supplied axial acceleration selects the Q8b balanced cell and face pressure
predictors, including the interior cell stencil. The reacting controller applies one post-material
mixture body impulse per candidate interval. Supplying a zero vector selects this policy and
records force presence even though the body impulse vanishes.

At rest under axial gravity, all cells at a given height must agree on the stored pressure.
For each axial layer the solver reduces the minimum and maximum density over its owners.
It integrates both limiting trapezoidal head profiles and checks whether one pressure datum
rounds to every stored level on both profiles. This accounts for rounding in the masses of
cells with curved volumes. Finer mechanical pressure, resolved lateral or vertical pressure
perturbations, nonzero motion and material changes continue through the driven predictor.
During unconditioned thermal recovery an occupied common-temperature seed can be retained
when each phase exactly reproduces its stored internal energy and advected EOS volume.

A Fourier-only stage can exchange heat across the periodic face of a native annulus on
this kinetic path. The canonical owner evaluates one contact, and the two incident cells
book equal and opposite joules. The geometry checks match both cells to the native seam
and verify coverage across the owned face maps.

Portable v9 payload **5** identifies fixed cylindrical kinetic transport for absent, zero and
nonzero axial acceleration. It binds the force presence and vector, physical EOS and law
revisions, advancement controls, controller provenance, geometry and ordered partition maps.
The reader validates the stored node velocities and reconstructed drift before publication.
An owner checkpoint retains the interval receipts. A portable continuation recovers the
endpoint and marks the previous raw interval receipts unavailable. Payloads 3 and 4 retain
the Q8b forced Cartesian kinetic and Q8c forced linear contracts, respectively.

### Q8d numerical qualification

The hydrostatic controls advance three steps with zero node slip. They cover constant and
stratified density, both gravity signs and an absent-force stratified column. The control
with a flat initial pressure accelerates axially with the sign of gravity. A resolved
pressure perturbation drives the carrier in both axial and transverse directions.
For the axial face oracle the donor has two bubbles of scaled mass 1 and one of mass 3.
With prescribed speeds \(s\) and \(2s\), the four rates across the face are
\((4,8,20,56)sA/V\). The test calculates the cap areas, cell volumes and center distances
from each vessel's dimensions.

| Geometry | Maximum rest edge defect (Pa) | Maximum absolute moment-rate error | Maximum pressure center-distance error (m) |
| --- | ---: | ---: | ---: |
| Native walled sector | 0 | 0 | 2.78e-16 |
| Native azimuthal annulus | 4.44e-16 | 3.55e-15 | 1.78e-15 |
| Polygonal disk through the axis | 4.44e-16 | 3.55e-15 | 4.44e-16 |
| Polygonal annulus | 4.44e-16 | 0 | 6.11e-16 |

The maxima include serial, MPI-2 and MPI-4. The largest rest speed and face rate were both
zero. Each circulating plume runs four steps of 1/64 s. The table gives the final fine and
coarse number centroids, gas mass centroid and liquid volume returning across the middle
plane. Entries within each cell are ordered as **unforced / axial gravity**.

| Vessel | Fine centroid (m) | Coarse centroid (m) | Gas mass centroid (m) | Returning liquid (m³) |
| --- | ---: | ---: | ---: | ---: |
| Native walled sector | 0.50537 / 0.50412 | 0.51270 / 0.51159 | 0.50977 / 0.50860 | 0.001256 / 0.002540 |
| Native azimuthal annulus | 0.50493 / 0.50386 | 0.51198 / 0.51092 | 0.50916 / 0.50810 | 0.005278 / 0.014816 |
| Polygonal disk | 0.50487 / 0.50381 | 0.51192 / 0.51087 | 0.50910 / 0.50804 | 0.007323 / 0.019279 |
| Polygonal annulus | 0.50499 / 0.50392 | 0.51203 / 0.51097 | 0.50921 / 0.50815 | 0.004566 / 0.012999 |

In the native annulus the two plume cases each produced material transfer on 128 radial
and 256 azimuthal face-steps. At two and four ranks, 32 of those azimuthal face-steps
crossed the partitioned seam. Both top-layer inventories agreed with cumulative inflow
through the axial plane below them. With gravity the top layer retained 0.68555 kg of gas,
and the bottom-minus-top pressure reached 11.0375 Pa. A separate counterflow replay
reconstructed the directional mass and drift-momentum packets, carrier convection and
endpoint drift change over four or five substeps. The maximum all-face atom CFL was 0.01
for a limit of 0.01. The native annulus accumulated 0.060697 kg m/s in absolute cellwise
drift-momentum changes and a single net axial body impulse of −4.12334 kg m/s.

The heated kinetic control runs two steps of 1/64 s. Each Fourier contact canceled exactly
in the two incident cells. The largest momentum budget defect was 1.50e-12 kg m/s.
In the native annulus 0.0503661 J of Fourier exchange crossed the azimuthal seam. The table
gives integrated wall energy, total internal Fourier exchange magnitude, and pressure work
replayed using face-advected and endpoint EOS volumes.

| Heated vessel | Hot / cold wall energy (J) | Internal Fourier exchange (J) | Pressure work (J) |
| --- | ---: | ---: | ---: |
| Native walled sector | +150 / −150 | 0.65612 | −0.0059325 |
| Native azimuthal annulus | +942.478 / −942.478 | 4.32043 | −0.0373578 |
| Polygonal disk | +1131.37 / −1131.37 | 1.56638 | −0.0441661 |
| Polygonal annulus | +848.528 / −848.528 | 4.33340 | −0.0335204 |

Each topology resumed on the original partition from an owner checkpoint and in a new
process with absent, nonzero axial and explicitly zero acceleration. The writer and reader
checked the next endpoint, face rates and kinetic diagnostics. A checksum-valid transverse
stored velocity rejected before publication. Separate tests exercised single-owner law
failure, empty ranks, controller detachment and reattachment, and rollback to an earlier
standalone interval. The earlier valid preview remained committable after rejected trials.

The legacy writer reproduced 119 reference shards byte for byte at one, two and four ranks:
7 v5, 28 v6, 14 v7, 14 v8, 28 forced Cartesian kinetic v9 and 28 forced linear v9. The two
v9 counts each include nonzero and explicitly zero acceleration.

GCC Debug qualification passed 610 serial entries, the ELF export-boundary check, 60 entries
at two MPI ranks and 59 at four MPI ranks, with zero skips. The existing Q8c MPI-2 circulation
entry reached its 900 s timeout in the concurrent run and passed in 825.34 s when run alone
with the same binary, inputs and timeout.

## Upstream adaptation #1a for fixed-grid SSPRK(2,2)

Set `QbmmModelOptions::linear_slope_limiter` to `LinearSlopeLimiter::TvdMc` with
`RealizableLinearSSPRK2`. The default is `RealizabilityOnly`. Every owner must supply the
same valid option, including an owner with no cells. The option applies to the closed
Cartesian, native cylindrical sector and seam annulus, and qualified cylindrical
`SemiStructuredXY_Z` disk and annulus. These fixed meshes support absent or supplied gravity.
The moving-grid extension uses the prescribed planar contract below.

For an active donor channel, let \(\Delta=c_d-c_u\) and \(b=\nabla c_u\cdot d_{ud}\),
using the displacement from the donor center to the adjacent center. The
Darwish–Moukalled ratio is \(r=(2b-\Delta)/\Delta\), with the MC bound
\(\phi=\max(0,\min(2r,(1+r)/2,2))\). The factor scales the reconstructed increment
at the actual face centroid. Dividing by the centered branch \((1+r)/2\) preserves
the physical increment when the centered branch is active. Face-pair bounds use the
same physical offset, so a midpoint assumption is unnecessary on stretched and curved
meshes. A nonnegative active channel with a zero donor and positive neighbor caps the
slope at zero. Flat and excluded channels do not set the cap. Relative cross-product
bounds recognize flat densities stored as rounded extensive stocks. Signed specific
energy uses occupied neighbors. Its MC bound applies to the reconstructed quotient
\(U/M\) through cross-products with the species-derived mass.

The family uses the smallest face factor across its channels before the common
realizability and energy certificate limits all applicable traces and the retained
donor stock. Face densities and the retained density after applied withdrawals lie
within the donor's one-ring bounds. Forced correctors certify all incident traces.
The CFL and SSPRK stage weights follow the Q7c contract.

For positive outgoing rates the gate uses the upstream packet floors of \(10^{-200}\)
for count and total moles and \(10^{-220}\) for each active species. It checks
representability using the donor volume and the smaller adjacent bulk volume, and
checks both the half-weighted stage amount and its interval rate. A returned packet
remains in the upwind cell before the retained-stock certificate runs. The canonical
face owner publishes a zero transfer for the complete family packet, including its
energy, anchored EOS material volume, pressure coefficient and momentum terms. Both
incident cells use that same record. `linear_upstream_returned_packets` sums each
canonical family face and stage return once across owners in the final corrector.
The same value appears in the flow diagnostics and QBMM report, including the live
interval when available.

Tag **6** of portable version 9 binds `TvdMc`, linear transport revision **2**, the
CFL and subcycle settings, advancement controls, controller stamp and returned-packet
count. The force record distinguishes absent acceleration from explicitly supplied
zero. Forced images bind physical providers and impulse history under the Q8c rules.
Coupled histories retain the accepted controller identity and diagnostics. The receiving
solver must use the same limiter before it can publish the restored state. Default-limit
v5–v9 encodings retain their existing tags and layouts.

### TVD-MC qualification

The prescribed-transport oracles ran in GCC Debug at one, two and four ranks. The closed
step used uniform and stretched grids. Across the six grid combinations, the largest
density bound violation was \(5.33\times10^{-15}\). The monotone ramp checks the two stage
packets and their half-weighted sum. The signed-energy checks include a varying-mass
trace whose specific-energy quotient would violate the MC bound if only the slope
of the specific-energy sample were capped.

The smooth translation compares independent cell integrals in the interior on 16, 32
and 64 cells per coordinate. The observed order ranges include H0 through H3, both
species, internal energy and advected material volume.

| Mesh | 16 to 32 | 32 to 64 |
| --- | ---: | ---: |
| Cartesian | 1.825–1.928 | 1.916–1.963 |
| Native cylindrical | 1.991–2.067 | 1.994–2.034 |
| Cylindrical `SemiStructuredXY_Z` | 1.983–2.107 | 1.989–2.055 |

In each direction of the two-cell return oracle, both stages returned the outgoing
packet. Each rank count reported exactly two canonical returns and conserved the
count, material, shape, energy and volume bit for bit. The four-rank partition had two
empty owners. A separate case returned the whole packet when only its half-weighted
third moment lost representable precision. The forced Cartesian report oracle retained
96 canonical returns through commit, portable restore and re-encoding at each rank count.

Stratified hydrostatic rest on all five topologies had maximum speed
\(4.23\times10^{-16}\) m/s, face rate \(4.36\times10^{-16}\) m³/s, and edge pressure
defect \(4.80\times10^{-14}\) Pa across the three rank counts. The forced controls
replayed single body impulses and nonzero Cartesian and azimuthal transport. The
heated native sector and polygonal annulus tests also produced circulation under
gravity. Portable writer and reader fixtures covered absent and nonzero acceleration,
owner rollback, live-trial retention after rejection and matching fresh-process replay.
The legacy writers reproduced all 287 shards captured at `4bc7417b` byte for byte
across the three rank counts. The inventory includes 7 v5, 28 v6, 14 v7, 14 v8,
and 224 legacy v9 shards.

GCC Debug with debug symbols disabled passed 303 serial CTests, both ELF export checks,
45 CTests at two ranks and 46 CTests at four ranks, with zero skips. The MPI totals
include the dedicated legacy circulation runs.

## Upstream adaptation #1b for prescribed planar SSPRK(2,2)

Unforced `RealizableLinearSSPRK2` with either admitted velocity mode supports the Q7a
prescribed planar geometry with either `RealizabilityOnly` or `TvdMc`. The
qualified geometries are Cartesian X/Y/Z, the native cylindrical walled sector
in Z, and cylindrical `SemiStructuredXY_Z` disk and annulus extrusions in Z.
Motion requires nonperiodic topology, zero mixture viscosity and native slip
walls. This unforced path uses homogeneous-Neumann pressure correction.
Q8f supplies the separate forced `Interior` path.
Background phases retain their two-volume,
backward-Euler upwind transport.

The certified swept rates \(w_f\) and old and new bulk volumes satisfy
\(D_c w = (V_c^{n+1}-V_c^n)/\Delta t\). Family transport freezes
\(\phi_f^{\rm rel} = \phi_f^{\rm abs}- w_f\) per corrector. Equality of the
absolute and swept rates gives exactly zero relative carrier flux. In the supplied-slip
mode the family rate at stage time \(\tau\) is
\(q_{a,f}(\tau)=\phi_f^{\rm abs}-w_f+s_{a,f}(\tau)\), with slip projected onto the
oriented area vector interpolated between the accepted and trial geometries.
Its sign can change between stages, including when the carrier rate stays fixed.
The absolute carrier and swept rates coincide on each closed boundary. The planar
wall policy requires tangential supplied velocities and every relative family transfer
vanishes there, including at the moving lid.

For a common subinterval \([\tau_a,\tau_b]\) of the step, let
\(h=(\tau_b-\tau_a)\Delta t\) and \(V_c(\tau)=\operatorname{lerp}(V_c^n,V_c^{n+1},\tau)\).
The first Euler update uses \(V(\tau_a)\) and its cell and face centers. The
second uses \(V(\tau_b)\) and its centers. Both updates act on extensive stocks.
The second Euler result is averaged with the initial stock to obtain the
accepted substep stock at \(V(\tau_b)\). The face transfers and pressure
derivatives use \(h(F^{(1)}+F^{(2)})/2\). All outgoing faces count against each
family's donor budget at both endpoints of the substep
\[
\frac{ h \sum_f [\sigma_{cf}q_{a,f}(\tau)]_+ }
{V_c(\tau)} \leq \texttt{linear\_cfl} \leq \tfrac12,
\qquad \tau\in\{\tau_a,\tau_b\}.
\]
The stage reconstructions use the physical centroid offsets of the same
interpolated layer geometry. The MC cap, signed specific-energy bounds and
realizability certificates apply to each stage. The whole-packet upstream
return uses the smaller incident bulk volume at that stage for the same
decision on both sides of a partition face.

Let \(J_0\) be the time-averaged relative material-volume flux of the transported
state at its absolute carrier reference \(\phi_0\), summed over bound and
background phases. Each material block satisfies
\(W^{\rm adv}=W^n-\Delta t D_c J_0\) with its own face packets. The projection
uses the relative material rate
\(J(\phi)=J_0+\theta(\phi^{\rm abs}-\phi_0^{\rm abs})\). The derivative \(\theta\)
uses the half-branch value at a donor tie and yields nonnegative interior
pressure mobility. A zero interior mobility still requires positive EOS
susceptibility on every cell. The relative continuity equation on the
certified trial geometry is
\[
D_c J(\phi) =
\frac{\sum_p(W^{\rm final}_{p,c}-W^{\rm adv}_{p,c})}{\Delta t}
+\frac{\sum_p W^n_{p,c}-V_c^{n+1}}{\Delta t}.
\]
At the anchor this equation reduces to the trial occupancy residual. The
nonlinear corrector recomputes physical face transport and EOS occupancy,
with the full continuity residual checked before acceptance. Pressure updates
interior absolute carrier flux and preserves its exact wall value. Local
sources run on the trial geometry. Each phase pays
\(-p^{\rm abs}(W^{\rm final}-W^{\rm adv})\) once. In a closed uniform ideal-gas
piston this gives \(n c_v(T_1-T_0)=-p_1(V_1-V_0)\) for either direction of
motion.

Moving linear preview and failed restaging restore the exact accepted geometry
and cache epoch together with the accepted absolute carrier flux. The mesh
keeps the highest epoch it has issued, so a rejected geometry's epoch cannot
identify a later trial. The solver retains compatible earlier previews and
publishes accepted fields, histories and geometry together on commit.

Tag **7** of portable version **9** (`PlanarLinear`) combines the Q7a reference
and accepted geometry, motion options, target authority and last wall interval
with the linear algorithm revision, limiter, CFL and substep cap, returned
packet count, advancement controls and controller provenance. Coupled images
retain accepted aggregate diagnostics. The portable image uses the same
partition-local restart interface and receipt availability as Q7a. The
reader checks the Q7a EOS schema and validates the restored state with the
receiving EOS providers. Existing v5–v8 and v9 tags 3–6 retain their layouts.

### Moving linear qualification

The GCC Debug numerical oracles ran at one, two and four ranks. Cartesian
X/Y/Z, the native cylindrical sector, and both polygonal extrusions exercised
both limiters under expansion and compression. The maximum relative GCL defect
was \(7.85\times10^{-17}\) and the maximum uniform interior density error was
\(4.44\times10^{-16}\). Co-moving cases preserved every extensive stock
exactly, with zero material transfer and independently evaluated tie derivatives
on interior faces. The Cartesian circulation test also checked every face's
nonzero transport against the independent stage-volume average.

The ideal-gas piston oracles checked exact relative wall impermeability,
absolute carrier continuity and the single-charge work law. Maximum analytic
errors were \(4.37\times10^{-11}\) Pa in pressure, \(1.14\times10^{-13}\) K
in temperature and \(2.23\times10^{-11}\) J in work. A two-cell piston
exercised nonzero interior relative transport. A rank-local failure after an
accepted nonzero step restored the full prior motion interval. A translated
Cartesian affine ramp at a coordinate offset of \(2^{48}\) exercised native
reconstruction distances in both Runge–Kutta stages.

The sharp-front bound defect in the interior was
\(1.11\times10^{-16}\). Observed smooth-interior convergence orders over all
eight channels and both limiters were 2.012–2.088 in expansion and 1.966–2.121
in compression on Cartesian and native cylindrical columns.

The moving TVD-MC precision oracle returned exactly two canonical packets in
each donor direction, including transfers across a partition face and owners
with no cells. The coherent reacting and thermal restart oracles compared
uninterrupted, owner-checkpoint and separate-process runs. They also checked
limiter, advancement controls, motion, geometry and controller mismatches. A
checksum-valid single-owner geometry mismatch after staging preserved an
earlier preview, which could then commit without replaying callbacks.

The legacy byte comparison matched all 315 partition-local shards produced at
one, two and four ranks against the pre-change executable. It covered versions
5–8 and version 9 tags 3–6, including 28 tag-6 shards.

## Upstream adaptation #2 for carrier-grouped transport

With `use_multi_rhs_transport` enabled, each unbound physical phase supplies
its species, signed internal energy and, for an unbound dispersed phase, count
to its carrier's multi-column backward-Euler upwind operator. The operator
shares assembly and linear setup across those columns. The existing multi-RHS
policy and batch-width controls select the linear execution strategy. With
`use_multi_rhs_transport` disabled, those phases take the scalar path. Both
paths retain the physical and stored-operator residual checks. The phase flux
used by the plan includes supplied slip where admitted. Planar ALE uses
mesh-relative advection and accepted-old and trial-new storage volumes.

Each bound phase skips the carrier group and advances with its selected family
integrator. `NativeImplicit` applies its existing common positive Jacobi map
to catalog species, H0, H2, H3 and signed energy. H1 is derived from species.
A persistent workspace per bound phase stores the concentrations and canonical
donor packets in cell and face multivectors. Each sweep, including the final
converged replay, imports one whole cell multivector and one whole face
multivector. The scalar count balance, compensated sums, true stored-CRS
residual and closed inventory checks retain their original arithmetic order.
The material-volume reconstruction reads the converged family or unbound
concentration directly from its overlap workspace using the trial bulk volume
on moving meshes.

`transport_multi_rhs` accounts for unbound carrier groups, their solves and
their halo exchanges. `qbmm_block_transport` accounts for the NativeImplicit
family sweeps and imports in the final corrector. For each of the cell and face
imports, the aggregate count equals the sum of family sweeps plus the number
of participating bound families. Owners with empty local maps participate in
each recorded import. The family buffers follow the native maps and column
layout across correctors and accepted steps.

When a forced preview on a semi-structured mesh enters late Fourier relaxation
with active grouped transport, subsequent correctors retain the damping of the
pressure, carrier-velocity and face-rate guesses for that trial. RealizabilityOnly
also retains the quarter-step limit on the thermal update. TVD-MC uses the full
bound-preserving thermal update. Each corrector recomputes the physical packets
and evaluates the unrelaxed candidate against the original acceptance gates and
iteration budget.

Portable v5–v9 archives retain the previous payloads and advancement
fingerprints. `use_multi_rhs_transport`, `linear.multi_rhs_policy`, and
`linear.max_batch_width` select execution of the same unbound-phase operator
and are independent of restart admission. Live packing and halo measurements
stay in trial and owner-checkpoint diagnostics. The scalar compatibility
fixtures reproduce the prior scalar execution for byte comparisons. A
continuation using a different execution policy is subject to the same
physical gates and can differ in floating-point rounding and solve statistics.


## Upstream adaptation #3 for implicit film transfer

`QbmmLawInputs::carrier_liquid_volume_m3` gives the occupied carrier liquid's
physical EOS volume for this source evaluation. The controller evaluates it
from the same predecessor material used for the liquid concentration. An
absent liquid has neither value. `carrier_liquid_dissolved_moles` gives the
original catalog-ordered Dissolved inventory for typed callbacks. On planar
ALE the source frame is the certified trial geometry. The liquid EOS volume
and the trial bulk volume remain separate operands.

`qbmm_implicit_film_transfer` accepts one family or a span of
`QbmmImplicitFilmFamily` records. Each record supplies active-node film
coefficients \(k_L\) in m/s, equilibrium concentrations \(C_{\rm eq}\) in
mol/m³, and the original extensive dissolved inventory in mol. Read that
inventory from the frozen material snapshot. A participating family has one
nonzero fixed-composition species admitted to both Dissolved and Dispersed.
An absent family supplies an empty node span.

Each node has film weight
\(\alpha_i=\Delta t\,k_{L,i}\pi d_i^2 N_i/V_l\) and equilibrium amount
\(n_{{\rm eq},i}=V_l C_{{\rm eq},i}\). All positive weights for a species
contribute to one backward-Euler endpoint. Let \(n_*\) be the equilibrium
amount of the largest-weight node. The adapter accumulates the numerator and
denominator in stable family and node order with compensated sums. It
solves for the dissolved endpoint offset from \(n_*\),
\[
e=\frac{n_{\rm diss}-n_*+\sum_i\alpha_i(n_{{\rm eq},i}-n_*)}
        {1+\sum_i\alpha_i},\qquad
\Delta n_i=\alpha_i\bigl(e-(n_{{\rm eq},i}-n_*)\bigr).
\]
Equilibrium differences are formed before multiplication by the common
volume. The adapter recenters the compensated solve at a node if subtracting
its equilibrium offset would lose the driving difference to cancellation.
The film solve uses extended inventory range and a homogeneous wide FMA for
the product residual in \(V_l C_{\rm eq}\). A stiff film can amplify that residual
into a representable material transfer. Reaction heat similarly multiplies
the raw extent and power components before narrowing the accepted ledger.
Each signed transfer becomes one
count-preserving resize with a paired Dissolved exchange. The destination
must reproduce the integrated mass within the existing reconstruction
tolerance. An unrepresentable destination or complete depletion rejects.

A single-family provider can call the adapter from its integrated
`evaluate` callback or from an existing `MixtureQbmmLaw` using the
frozen liquid trace. The typed overload reads the frozen extensive inventory
directly, which avoids roundoff from multiplying concentration by volume.
The integrated and joint callbacks can also supply the original stock
explicitly. A provider can select `evaluate_joint` to
return one event row per bound family. The controller builds all family
inputs and checks their declared applicability against the same material
predecessor before invoking the callback once per owned cell in each source
evaluation. The callback and the event application use stable family identity
order, independent of physical phase slots. The controller reserves
every gross withdrawal against the original stock, and uses the configured
paired partial-molar enthalpy slots. Joint transfer receipts index the
controller's simultaneous slots ordered by species and physical phase
identities. A release from one family cannot
finance a simultaneous withdrawal by another. Failed source evaluations
leave accepted state, geometry, and earlier compatible previews intact.

Joint evaluation has distinct controller provenance. The signature marker
is present only for the joint hook. The existing v5–v9 payload layouts and
non-joint signatures retain their wire encoding. Legacy default-only
admission requires the non-joint provider mode.


## Upstream adaptation #4 for local QBMM source step doubling

`ReactingMixtureOptions::qbmm_source_substep_relative_tolerance` enables local
source refinement when positive. It accepts finite values in \([0,1)\).
`qbmm_source_maximum_substeps` defaults to 64 and bounds the accepted coarse
grid. Both controls are collective. With zero tolerance, QBMM takes the
original single source stage.

Each owned cell starts with a one-stage grid on a new preview. When a local
trial fails the estimate or a provisional stage exhausts a donor, the
controller discards the entire grid and tries twice as many equal intervals.
An invalid original material state or initial applicability gate rejects the
preview directly. Integrated, typed and joint providers receive the actual
substep duration and refreshed local EOS volume, quadrature and geometry.
The integrated and joint contexts also carry the absolute start of the
evaluated substep. The fine comparison evaluates a second half-stage from the
first half's endpoint.

The local error is the difference between one full source stage and two half
stages. For each dispersed species, the largest difference among its dissolved
and participating family inventories is compared with the original stock.
Counts and the independent shape moments \(H_2,H_3\) use a relative stock
test and a relative increment test. The increment test multiplies the error
by the substep fraction of the flow interval. It also resolves births from
zero stock. The accepted interval uses the full-stage solution on the passing
grid.

Each accepted receipt records the substep duration, end of its event range,
and family endpoint. Replay starts from the transported state and checks
each stage's original donors, products, signed inventory and moments before
using its endpoint for the next stage. Empty substeps retain their clock and
endpoint. Paired enthalpy recovery uses the chronological material stages
and their donor temperatures, allowing earlier stages to supply later
material donors. Gross source channels account for accepted events across
the interval.

The preview retains each cell's largest accepted grid across correctors. A
new preview starts at one again. `maximum_qbmm_source_substeps` reports the
global maximum grid size in the final corrector, and
`qbmm_source_substep_retries` sums its local grid doublings. The controls
enter the existing controller restart signature only when enabled. The
preview schedule and live counters are outside the portable payload.

## Q9a pure BulkGas pool conversion

`QbmmBulkGasPoolBinding` designates one unbound physical `BulkGas` phase as
the unnamed chemical `Resolved` compartment. It binds the catalog, permitted
species, and conversion direction. The host supplies the actual EOS volume
and temperature to `make_qbmm_bulk_gas_pool_state`. A pool has no bubble
count or shape. A material-empty pool has exactly zero volume, with no
temperature or concentration. A frozen law input distinguishes a bound
empty pool, with a catalog-sized row of zeros, from an unbound pool, with
all pool fields disengaged. Pool volume and volume fraction can be observed
at zero occupancy. Pool temperature and concentration are undefined there.
The pool state supplies the binding fingerprint to
`make_qbmm_law_inputs`, and conversion adapters require a matching binding.

The pure adapters `qbmm_pool_drain_from_fraction` and
`qbmm_pool_drain_from_frequency` construct disappearance events from the
original node counts. Frequencies use the integrated fraction
`-expm1(-lambda * dt)`. A unit fraction uses the original donor count
directly. A finite positive frequency must represent both a nonzero
transfer and a positive retained count. For complete depletion, the
packets partition the frozen authoritative species stock exactly, subject
to each node's mass and composition checks. `qbmm_pool_birth_from_spectrum` constructs
births from prescribed positive counts and masses per bubble.
`qbmm_pool_birth_from_rate` integrates supplied number rates on the frozen
bulk volume and duration. Birth draws from an occupied pool whose composition
matches the receiving family's fixed mass fractions. Each birth has its own
explicit spectrum. The pool stores species inventory and carries no record
of the moments that entered it.

`advance_qbmm_populations` validates tagged pool events and reserves each
original atom count and each original species stock across the whole joint
batch before spending any incoming credits. A deposit into the pool cannot
fund a same-stage birth. The joint endpoint contains the common species
state and each family's constructive count, shape, quadrature, and event
receipts. A transfer receipt identifies the pool binding and direction.
The kernel returns paired material only. A host can use the accepted
packets as ordered material slots for pressure-conditioned donor
partial-molar enthalpy and phase-work recovery.

For local chemistry, `ReactionRateProvider::requiresLiquid` opts into a
pre-call prerequisite. At exactly zero physical liquid volume both rate
callbacks are skipped. Independent heating and gas-phase reactions still
use their declared bases. A `GasVolume` source uses the supplied physical
`ReactionEnvironment::gasVolume`. A dry predecessor with positive liquid
or dissolved inventory is invalid. In pure QBMM applicability, an explicit
carrier liquid volume of zero makes liquid-dependent ranges inapplicable,
with no temperature or concentration supplied.

## Q9b and Q9c BulkGas pool conversion

The low-Mach runtime admits `bulk_gas_conversion = true` with an explicit
`Options::qbmm_bulk_gas_pool` binding and `NativeImplicit` family transport.
Q9c admits `SharedCarrier` and `SuppliedPhaseSlip` on fixed supported
orthogonal meshes, with optional supplied acceleration, and on unforced
Q7a prescribed planar ALE meshes. Planar pool conversion rejects any
supplied acceleration, including an explicit zero vector.
`KineticEuler` and `RealizableLinearSSPRK2` both reject pool conversion.
Passive background gas retains its own transport and thermodynamic inventory.

One unbound physical gas phase owns the unnamed chemical `Resolved`
pool. A paired QBMM material slot needs a permitted species and direction
on that binding. A source law declares `BulkGasConversion`, and its
birth or disappearance carries the binding fingerprint and direction.
All enabled provider styles reserve original counts and species jointly
within each cell and accepted source substep. Pressure-conditioned
recovery uses the actual donor partial-molar enthalpy for each slot.
The pool uses the ordinary gas EOS and unbound-phase transport, including
the batched and scalar paths. Its phase flux uses its own supplied drift.
In slip mode the carrier momentum operator retains both directional mass
rates and the donor drift-momentum flux. The difference between the old and
final phase drift momenta accounts for the changed material inventory.
On fixed forced runs the body impulse uses the full final mixture mass,
including passive gas, and the pressure predictor reconstructs hydrostatic
residuals. An engaged zero acceleration carries its own provenance.

Planar runs use relative phase fluxes, impermeable moving walls, and the
accepted and trial cell volumes in storage and pressure work. Failed and
speculative previews restore accepted geometry, epoch, absolute flux, and
motion history. Dry liquid contacts skip their callbacks.
Gas-based chemistry uses actual occupied gas volume, and independent
heating is available on occupied gas. An absent phase has zero physical
volume and undefined temperature and concentration.

The corrector appends both directions of pool gross activity to the
ordinary family channels. Each direction includes count, catalog-ordered
species, mass, the transferred family-coordinate H2 and H3, and separate
positive and negative carried energy from the resolved thermal plan.
These channels use the configured gross source tolerance. The report
includes pool diagnostics and separate dispersed, designated-pool,
passive, and total gas fractions on the same bulk cell volume.
Pool-law evaluation is recorded independently of the closure flags.

Portable restart v10 binds the pool configuration, law contracts,
controller signature, and directional interval totals. Tag 8 keeps the
Q9b unforced fixed `SharedCarrier` layout. Tag 9 covers both planar modes
and binds the motion authority, target law, accepted geometry, and last
wall interval. Tag 10 covers both fixed forced modes and binds the actual
acceleration, the split impulse and interval, and physical provider
identities. Tag 11 covers unforced fixed `SuppliedPhaseSlip`.
Restore of coupled history requires an initialized receiving controller,
which validates the decoded chemical inventory before the solver publishes it.
The archived interval totals are available after restore. Its detailed
cell-local event and thermal receipts become available on the next
accepted interval. Legacy v5–v9 payloads use their original encodings.

## Q8e forced prescribed planar ALE

Count-only low-Mach flow and `NativeImplicit` QBMM with `SharedCarrier` or
`SuppliedPhaseSlip` admit supplied acceleration on Q7a planar geometry.
An explicitly supplied zero vector selects the same forced pressure policy.
Forced moving pool conversion rejects. Forced
moving SSPRK2 follows the separate Q8f contract below.

The implicit material projection uses absolute carrier flux and
`CellPressureGradient::Interior` for forced moving walls. Its target
includes the divergence of the upwind material fraction times the swept
mesh rate. Pressure correction leaves each wall's absolute flux equal to
its prescribed swept rate. Unforced implicit motion keeps the
homogeneous-Neumann correction policy.

Momentum uses the certified old and new storage volumes and mesh-relative
phase rates. The balanced reacting predictor reconstructs the hydrostatic
pressure residual on the trial mesh and records body and other impulses
separately. Supplied slip keeps the old-to-new phase drift momentum change
and the donor drift-momentum flux. The caloric ledger charges
`-p (V_final - V_advected)` for each phase. The momentum ledger checks the
sum of body, other, and pressure impulses against actual momentum change.
Forced previews preserve the accepted geometry epoch, wall flux, and
motion history on rollback.

Portable **v9 tag 12** binds the forced implicit mode, advancement controls,
original and accepted geometry, target law, and wall interval. It records
the acceleration, split impulse, and controller signature. Supplied EOS or
viscosity providers need declared identities for this portable record.
Coupled restore requires a matching initialized reacting controller.

## Q8f forced planar SSPRK2

With its coherent reacting controller, `RealizableLinearSSPRK2` admits
supplied acceleration on closed Q7a Cartesian X/Y/Z, cylindrical sector Z,
and orthogonal polygonal disk and annulus extrusions Z. Both
`RealizabilityOnly` and `TvdMc` use the forced `AllIncident` trace policy.
At each Runge–Kutta stage it uses interpolated volumes and reconstruction
offsets. At a tied relative rate the pressure derivative averages both
donor branches and the material withdrawal is exactly zero. The minimum
stage volume controls the outgoing CFL. TVD-MC bounds the density and
specific energy of the retained stock and uses the shared face reference
volume for whole-packet returns.

The forced anchored projection uses `CellPressureGradient::Interior` and
the relative material rate `J(phi) = J0 + theta*(phi - phi0)`. Both carrier
rates are absolute, and both equal the certified swept rate at a moving
wall. The anchored wall material rate is exactly zero. The default
anchored overload retains the homogeneous-Neumann cell gradient. The
balanced predictor, pressure-work and split-impulse ledgers use the
certified trial volume. Relaxed Fourier corrector inputs retain the
prescribed swept wall rates.

Portable **v9 tag 13** binds the original and accepted planar geometry,
target law and last wall interval, the limiter and CFL/substep policy,
the returned-packet count, physical providers, controller, and supplied
acceleration and split impulse. Supplied zero belongs to this tag.
Existing v9 tags 7 and 12 retain their encodings. Rejection restores the
accepted motion frame, including when archive validation fails after
restaging an earlier surface.

Pool conversion with SSPRK2 rejects on fixed and moving meshes. Forced planar
pool conversion rejects.

## Prescribed planar kinetic Euler

Select `KineticEuler` and `NodeDependentSlip` on a closed nonperiodic Cartesian
mesh with planar X, Y or Z motion, or on a qualified native cylindrical sector
or cylindrical `SemiStructuredXY_Z` mesh with axial Z motion. Cylindrical node
slip and optional body acceleration are axial. The moving solver requires
inviscid slip walls. Planar kinetic transport supports the mechanical
gas-energy capillary closure and uses the existing reacting-controller
authority for an applied body force.

Each Euler substep uses its start-of-substep cell volume, cell centroid and
oriented face area from interpolation between accepted and trial geometry.
The owner forms each node's signed interior rate from absolute carrier flux,
the certified interval mesh sweep and the stage area dotted with node slip.
The binary64 projection retains opposite-sign terms until donor selection.
All outgoing incidences spend one donor reservation per atom. The same stage
volume basis determines the extensive material and momentum packets. A moving
wall requires absolute carrier flux equal to its sweep and carries zero kinetic
flux. The one-sided constitutive node velocity remains available in cells next
to that wall. Cell-supplied phase drift still obeys the impermeable-wall normal
constraint.

The time-integrated material packet anchors the relative pressure projection
and supplies the advected material volume for pressure work. Forced motion uses
the interior pressure gradient and the split body, other and pressure impulses.
The native motion transaction publishes retained kinetic closures and interval
receipts on commit. A failed or speculative advance restores the accepted
geometry epoch, geometry history, state and fields.

Portable version 12 assigns tags 24 and 25 to unforced and forced planar
kinetic Euler. Tags 26 and 27 add the capillary law configuration to those
same modes. These images bind the kinetic revision, CFL and substep controls,
node-slip law signatures and acceleration dependencies, physical provider
identities, target law, and accepted wall interval. Forced images also bind
the accepted impulse interval. Raw face receipts are available on a live
accepted step. Portable restart retains the state and the interval diagnostics
needed for continuation.

## Piecewise EQMOM

`EqmomPopulationSchema` binds one fixed-composition dispersed family to an
ordered partition in physical kg. Finite segments use Beta kernels. An
unbounded final segment uses ShiftedGamma. Each internal cut belongs to its
right segment. A positive lower minimum may own an atom, while an open zero
endpoint excludes massless bubbles. A finite upper cap requires an outlet.

### Coordinates and native stock

Each `EqmomSegmentSpec` selects its own `EqmomCoordinateKind`. The default
`PhysicalMass` uses one or two primary nodes and $m=m_l+a x$, with
$a=m_u-m_l$ for Beta and $a=\texttt{mass\_scale\_kg}$ for the tail.
`CubeRootPhysicalMass` requires two primary nodes. It uses
$s=m^{1/3}=b+a x$ with $b=m_l^{1/3}$ and
$a=m_u^{1/3}-b$ for Beta or $a=\texttt{mass\_scale\_kg}^{1/3}$ for the
tail. The secondary order satisfies $N<q\leq64$, so cubic segments have
$q\geq3$. Local support is $[0,1)$ for Beta and $[0,\infty)$ for the
tail. The mass limits, ownership queries, and reference mass retain their kg
units. Coordinate origin and width queries use the selected basis.

The cubic map brackets the cube root using a binary-scaled cube residual.
Its width and inverse use differences of cubes, including
$$
s-b=\frac{m-m_l}{s^2+s b+b^2}.
$$
The forward map evaluates the increment about the stored lower kg endpoint.
Both finite endpoints map to their canonical kg values. A strict interior
coordinate that rounds onto a cut, unresolved coordinate width, or collapsed
physical nodes cannot be published.

For segment $r$, $M_{r,k}=\int_r x^k\,dN$ for $0\leq k<W_r=2N_r+1$.
The kg functional $B_r$ is
$$
B_r =
\begin{cases}
m_l M_{r,0}+a M_{r,1}, & \text{physical mass},\\
m_l M_{r,0}+3b^2a M_{r,1}+3ba^2 M_{r,2}+a^3 M_{r,3}, & \text{cube-root mass}.
\end{cases}
$$
Native count and catalog-ordered species moles remain authoritative.
Their identities are $N=\sum_r M_{r,0}$ and
$G=\sum_j n_j\mathcal W_j=\sum_r B_r$, with species molar masses
$\mathcal W_j$. Binary-scaled products and compensated sums preserve these
identities within the admission budgets even when an isolated coefficient
product is outside binary64 kg range.

### Compact shape and closure certificates

Let $p_r=1$ for physical mass and $p_r=3$ for cube-root mass. The compact
vector has exactly $(\sum_r W_r)-2$ raw doubles in three groups.

1. For each segment in ordinal order, append local moments in ascending order
   excluding zero and $p_r$.
2. Append the counts for every segment except `omitted_count_segment`.
3. Append the raw order-$p_r$ moments except in `omitted_mass_moment_segment`.

The preferred pivots are largest count and largest leading kg contribution,
with ordinal tie breaks. Recovery works directly from the species products and
a kg residual about the omitted count segment's lower boundary. Each candidate
passes a propagated resolution check and a componentwise $256\epsilon$
pack round trip. Another pivot pair can encode the same state when it passes
those same checks. A negative or unresolved residual rejects.

For an occupied segment the inversion scales the normalized local moments
$h_k=M_k/M_0$. The five-moment Beta path checks bounded-support localizers.
ShiftedGamma checks that $(h_3,h_4)$ lies in the range of the shifted
localizer with rows $(h_1,h_2)$ and $(h_2,h_3)$ when that localizer is
singular. The two-node solve encloses width roots within their variance
limit, checks support over the candidate intervals, and rejects unresolved
or distinct admissible widths. The canonical `OneKernel` and zero-width
states require their full forward certificates. Primary components are
ordered by local mean and mapped abscissa. For a continuous component,
`physical_mean_kg` is the expectation of the kg polynomial under the kernel.

The primary forward certificate covers every stored order and kg at
$512\epsilon$. Secondary Jacobi or Laguerre rules have positive weights
and certify every stored order and their independent weighted physical kg
sum at $4096\epsilon$. They supply physical masses to geometry, slip and
material laws.

### Source, thermodynamic, and archive boundaries

Characteristics trace growth in kg and map cut preimages and final masses
into the receiving local basis. Restricted source rules match count and kg
while checking all local moments. Affine projection applies to affine
physical-to-physical routes and cubic dilations. Nonlinear routes refine the
mapped output. Coalescence and breakup split their physical cut domains and
certify destination moments and donor marginals. Film and capillary recovery
consume the physical samples. Capillary volume, area and derivatives come
from the per-sample EOS/Laplace solve.

Accepted source records preserve both gross crossing directions. The local
incidences contract to the same kg mass at a shared cut. Thermal replay
reconstructs signed local moments from the physical allocations before
accepting chronological successor stocks and energy/work ledgers.

Canonical schema revision 2 encodes a coordinate tag for each segment and
binds `EqmomClosureVersions{2,2,2}`. Canonical kg inputs determine the bytes;
derived roots do not enter the encoding. The
[solver and restart contract](low_mach_reacting_flow.md#eqmom-restart-and-migration)
uses EQMOM archive v13 and rejects v12 before receiver mutation. Rebuild
compiled C++ consumers with the revision-2 schema and shape layouts.
