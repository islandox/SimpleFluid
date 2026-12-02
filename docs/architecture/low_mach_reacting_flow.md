# Conservative low-Mach reacting flow

`Reacting::LowMachMixtureSolver` owns native mapped flow fields and conservative
physical phase inventories. `ReactingMixtureCoupler` retains shared ownership of
an initialized solver and holds its exclusive advancement lease. The controller
owns optional chemistry; the flow solver owns transport, momentum, thermodynamic
pressure, mechanical pressure, and the accepted clock.

## Physical state and pressure

Each owned cell stores species moles and internal energy for every declared
physical phase. Liquid and dissolved chemical compartments share one physical
solution phase. Gas phases use supplied mixture EOS providers. Density is the
sum of actual phase masses divided by the control volume, rather than a
Boussinesq reference density or a void correction to a fixed liquid mass.

The thermodynamic pressure closes total material volume at the supplied energy
and composition. The mechanical pressure correction enforces local volume
continuity using the variable-density face coefficient. Accepted phase volumes
come from the EOS; neither a separately advected volume label nor a numerical
pressure compatibility correction may change physical inventories.

Mechanical pressure correction includes the local caloric volume response
`chi = -dV/dp` at fixed transported/source inventories and advected-volume
packets. Its linear system adds `chi/dt` to the usual pressure mobility matrix.
This removes the explicit pressure/volume feedback that becomes unstable at
small time steps in dense liquid/gas mixtures. The correction enforces its
linearized continuity equation, while final flow acceptance still requires
nonlinear EOS occupancy and the original physical continuity residual. Removing
the mechanical gauge transfers the same uniform pressure into thermodynamic
pressure, preserving absolute phase pressures. Zero susceptibility recovers the
original conservative projection.

Pressure Krylov accuracy uses the physical units of its cell-integrated volume
balance. Let `G = continuity_tolerance * max(1, continuity_scale)` be the
original physical gate in m3/s, `tau` the caller-selected linear tolerance, and
`b` the pressure RHS. Its recomputed true residual is normalized by
`max(norm2(b), G/(8*tau))`. Thus the additional absolute inner allowance is at
most one eighth of `G` when the RHS becomes tiny. The requested linear tolerance,
backend and total iteration budget remain unchanged. The pressure result and
solver diagnostics expose the actual RHS norm and normalization floor; multiplying
the reported achieved tolerance by that denominator recovers the absolute true
residual. The original RHS-relative residual can be much larger than `tau` while
the absolute residual remains physically negligible.

This normalization applies only to pressure. It does not relax the independently
recomputed linearized continuity, nonlinear physical material continuity, EOS
occupancy, caloric, mass, species, momentum or pressure-bracket gates. An
inaccurate inner solution still rejects before publication. Full-solver regressions
use ordinary 1 bar/300 K liquid/gas states, realistic liquid density and heat
capacity, spatially varying gas fractions/heating, and small time steps. An
eight-cell case retains an eight-iteration pressure budget: an available full
Krylov space must not be spent resolving a tiny RHS-relative roundoff remainder
after the original physical gates are satisfied. This is a bounded numerical
accuracy check, not physical validation of a liquid/gas closure.

Physical target resolution remains a separate limitation. The EOS and retained
advected-volume packets are binary64 values; subtracting them and dividing by
`dt` can leave a volume-rate resolution of order `epsilon * volume / dt`.
For example, an O(1 m3) domain at a sufficiently small time step can fail the
original absolute continuity gate even though the same thermodynamic state on a
centimetric domain resolves it. No volume/inventory normalization, target
redistribution or acceptance tolerance increase hides that defect. Global
compatibility rejection reports its actual residual, original limit and time
step, and leaves accepted state and fields unchanged.

`volume_flux()` and `Trial::owned_volume_flux()` are absolute carrier fluxes.
Physical continuity uses the sum of the phase material fluxes: each phase's
carrier-plus-slip flux is multiplied by the same upwind EOS fraction used for
its conservative transport. In counterflow, different phases can select
different donors, so the sum of these face fractions can exceed one. The
material pressure operator retains that sum in its mobility and includes the
same slip-volume packet; it never normalizes fractions or repeats the slip
subtraction. Its source target uses current EOS volume minus the exact advected
material volume. Both cell pressure gradients are synchronized before momentum,
velocity correction and face prediction read their local/ghost values.

`Trial::owned_phase_transport()` retains the exact final transport-stage carrier,
phase velocity fluxes and upwind material fractions in owned-face order. The
stored stage carrier precedes the last pressure correction; the trial's ordinary
owned flux is the final corrected carrier. These two receipts support separate
checks of advected material volume and final physical continuity. Momentum
budgets expose the actual discrete `pressure_impulse` and `external_impulse`
separately from `momentum_error`; pressure work remains a phase energy term.

Species and phase energy use the same conservative upwind face transport.
Momentum uses the resulting physical mass flux in kg/s. Multiplying this flux by
density again is incorrect. Dynamic viscosity belongs in the stress operator;
non-Laplacian deviatoric stress terms require a supplied contribution when used.
Pressure work uses the phase-volume trial and the same transported volume packet
as the continuity budget.

Kinetic QBMM preserves a represented common temperature when each phase's
stored energy and advected volume exactly match its EOS at the trial pressure.
This exact check preserves stationary states through the shifted-reference
caloric solve.

## Componentwise transport consistency

Each native scalar transport uses backward Euler, first-order upwind advection,
unit storage/advection weights and zero diffusion. Its canonical phase flux is
mesh-relative under planar ALE. A global Krylov residual alone cannot certify an
exactly empty receiving cell: a tiny physical arrival can be lost beside much
larger inventories elsewhere while its incoming material-volume packet remains
positive. Species, signed phase internal energy and population counts therefore
also pass an independent local extensive balance before any source callback.

Grouped multi-RHS transport advances unbound phases in Low-Mach configurations
with or without QBMM. Setting `use_multi_rhs_transport` to false selects the
scalar path for those phases. Each bound phase uses its selected QBMM family
operator. QBMM configurations retain the relative linear tolerance recorded by
the portable restart contract. The optional absolute residual bound applies to
configurations without QBMM.

For returned amount `q`, donor concentration `C = q/V_new`, and the actual
owner-oriented face packets `F = phi*C_upwind`, the cell defect is
`q_new - q_old + dt*sum(outward F)`. Its physical relative scale is
`abs(q_new) + abs(q_old) + dt*sum(abs(F))`; there is no unit-sized absolute
stock floor. An all-zero scale requires an exactly zero defect. The check uses
the returned binary64 amounts and the same `q/V_new` donor concentrations used
by subsequent phase-face reconstruction. Scalar packets retain the canonical
owner orientation. Counts also retain their independently ordered existing
count-balance check.

A scalar solve must first pass its original Krylov true-residual gate. If the
local balance needs refinement, synchronized upwind row sweeps solve the same
implicit equation, with incoming/outgoing fluxes oriented outward from this cell:

```
q_new = (q_old + dt*sum_in(abs(phi)*C_donor))
        / (1 + dt*sum_out(phi)/V_new)
```

The old extensive amount supplies storage; ALE uses the new control volume in
the denominator. This monotone update preserves nonnegative species/counts.
Energy remains signed, including negative or zero caloric references. A negative
Krylov species/count candidate triggers a collective initializer restart from
accepted old stocks; it is never clipped or replaced by an invented gas seed.
A globally absent phase stays exactly absent. A transport endpoint without
physical material must have exactly zero transported energy and advected
material volume; later source/thermal empty-phase constraints still apply.

Every local sweep consumes one remaining iteration from that scalar solve's
original total linear budget. Exhaustion rejects the trial. After local checks
pass, the actual returned concentration must again satisfy the original stored
CRS/RHS true-residual tolerance. This adds neither an alternative transport model
nor a relaxed linear or physical gate. All ranks, including empty owners, share
completion/restart decisions and participate in the same halo/collective order.
Sources, population events and pressure work are not re-evaluated by the repair.

`transport_linear` retains Krylov iteration accounting and reports the final
returned-field true residual. `transport_consistency_refinements` separately
counts local sweeps over scalar calls in the final corrector; both counts are
needed to describe its work. Initial and final componentwise residual diagnostics
expose the physical balance checks. Accepted snapshots, source receipts and
rollback remain owned by the enclosing solver/controller transaction.

Focused serial and registered two-/four-rank mixture tests cover the reproduced
ordinary-pressure empty-gas arrival, stationary inventory invariance, fixed/ALE
signed caloric references, globally absent gas, actual empty owners and rejected
accuracy budgets. Direct reaction-controller, population-event, interphase and
ALE regressions retain their conservation and replay checks. This qualifies
that numerical failure and these test cases;
it does not establish every mesh, source or thermodynamic configuration. The
large-volume EOS-minus-advected-volume cancellation limitation described above
remains open and retains its original rejection gates.

## Transport-first reaction and heat integration

`MixturePhaseBinding` explicitly maps catalog species compartments to physical
energy phases. The controller consumes supplied reaction rates or integrated
extents through the shared finite-donor reaction kernel. Every transport
corrector starts from the same accepted state, then invokes the source stage
with the newly transported inventory. Chemistry never reserves donors from a
source-depleted previous corrector or reuses an accepted-state source after
transport has changed the available material.

`TransportSnapshot` owns the pre-source species moles, internal energy and
advected material-volume packet for each physical phase, together with old/new
control volumes, accepted time/revision/generation, geometry epochs, schema
fingerprint and source-stage metadata. This snapshot precedes chemistry, ordered face diffusion/Fourier sources and
pressure work.
The `advected_material_volume` is a continuity/work packet, not a physical donor
volume or a concentration denominator. Rates use actual transported composition
and the current thermodynamic T/p guess. The liquid-volume basis is recomputed
from all transported Liquid+Dissolved moles, actual molar masses and the supplied
liquid EOS; bulk-volume rates use the snapshot's new control volume.

The kernel's default `ReactionVolumeClosure::Accepted` requires liquid volume
not to exceed the geometric bulk volume. The flow controller explicitly marks
its intermediate EOS state as `ThermodynamicPredictor`: this permits a trial
phase volume before pressure/occupancy convergence, without changing the actual
EOS concentration basis or geometric bulk volume. Finite positive carrier and
finite-donor checks remain mandatory. The flow owner must pass the original
occupancy and conservation gates before any physical state is accepted.
The separate weak Boussinesq field adapter explicitly uses
`ReferenceControlVolume`; that mode makes no local occupancy claim and is not
used to bypass this native flow's acceptance gates.

`CoupledReactionContext` exposes both the raw transported inventory and a
thermodynamic rate state with that composition. For an arriving occupied phase
whose thermal guess is empty, separate-temperature mode recovers temperature
from that phase's transported internal energy and EOS. It does not borrow a
different phase's temperature. Equilibrium mode can use the shared temperature.
An exactly empty rate-state phase retains zero temperature and energy.

`preview_with_sources` uses one shared transport/source/pressure corrector loop.
Source callbacks are not invoked during pressure-root evaluations. The provider
has an immutable identity, positive revision and matching catalog fingerprint.
The controller forwards `ReactingMixtureOptions::source_revision`,
`source_relative_tolerance` and `maximum_correctors` into that provider.
A positive provider tolerance overrides the solver's source tolerance; zero
inherits it. A positive evaluation cap must be at least two and is bounded by
the solver's `maximum_correctors`; zero inherits that limit. There is no nested
controller loop multiplying the transport budget.

At least two source evaluations and convergence of source packets, transported
inventories, thermal state and any enabled gross-event channel are required.
The reaction controller always supplies gross events; a generic source-stage
provider may explicitly disable that channel with an empty outer vector.
Diagnostics report each residual normalized by its declared gate; acceptance
requires every channel
to be at most one, alongside occupancy and flux convergence. Gross events retain
forward and reverse reaction extents separately, plus signed-channel magnitudes
for external material, transfer energy, impulse and heat. Equal net source
packets cannot hide changing forward/reverse turnover. Event dimensions and
ordering remain fixed across correctors; ranks with no owned cells still take
the same collective sequence.

The internal source-stage provider may perform collective mesh work. User rate,
EOS, equilibrium, partial-molar-enthalpy and heat laws remain deterministic,
MPI-free and free of external history mutation. Local evaluation errors are
fenced before later halo exchanges or reductions.

Independent external heating or cooling is signed energy, separate from material
transfer energy and chemical heat. With formation energy in the caloric EOS,
chemistry does not also supply reaction heat. Separate-temperature reactions that
cross physical phases require explicit energy partitioning. The partition may
redistribute phase energy with zero net heat; it cannot introduce an undeclared
net source. The controller accumulates heat and material-transfer energy
together with compensation before narrowing each phase packet. Its
`net_thermal_energy` diagnostic retains the resulting interval energy when large
opposite reservoir channels cancel; adding the individually rounded channel
totals is not an equivalent energy budget.

## Spatial source context

`ReactionEnvironment::location` optionally supplies an integer canonical geometry
cell ID, geometry epoch, actual centroid in meters and a local owned-row index.
The owned row is valid only within that callback and is not persistent identity;
contiguous algebraic GIDs do not substitute for canonical geometry IDs. Pure
reaction kernels may omit location. Mesh-bound field and native source executors
supply the actual current trial frame. SSPRK2 retains this frame during its local
source substeps while advancing callback time; it does not invent a trajectory.

## Supplied mixture diffusion and Fourier contacts

`ReactingMixtureOptions::face_transport` is an ordered list of explicit physical
phase contacts. Each entry supplies immutable identity, revision and catalog
fingerprint, and enables a diffusion law, a Fourier law, or both. Conductivity in
an EOS alone does not enable heat transport. The face adapter supports closed, nonperiodic native meshes. A Fourier-only stage
also admits the interior azimuthal seam of a fixed native annulus with axial QBMM
kinetic transport. The canonical face owner evaluates that contact once and the
two incident cells receive opposite energy increments. Physical boundary face packets are zero.

A diffusion law supplies catalog-ordered molar conductances `K_i` in m3/s,
selected primary species and an explicitly selected finite counter-species in
the same physical carrier. Species ID zero is an ordinary valid selection;
omission is an error. The canonical owner-to-neighbor primary packet is
`dt*K_i*(C_owner-C_neighbor)`. Concentrations use actual post-chemistry moles and
EOS phase volume `m/rho(T,p,x)`. Neither the geometric control volume nor the
advected pressure-work volume substitutes for that concentration denominator.
Contact area and distance belong in the supplied conductance; the adapter does
not multiply by area, volume or phase fraction again.

One counterflux cancels the sum of primary species mass fluxes. Every incident
face reserves its outgoing primary and counter donors before any incoming credit
is applied. Insufficient donors reject the trial without clipping, capping or
borrowing incoming material. Canonical owned faces are evaluated once and their
identical integer-indexed packets imported to incident ranks. Each owned cell
applies its own signed side. Optional stages consume the actual finite endpoint
of their predecessor, never independently reserve one shared original state.

Within a source evaluation, the controller retains the high/correction parts of
`ReactionLocalReceipt::postSourceAmounts` through ordered face and interphase
stages. Each actual cell owner reserves original outgoing primary and counter
packets against those local stocks before incoming credit. EOS concentrations
and canonical MPI face packets retain their existing double representation;
the local predecessor parts are never serialized to halo ranks.

The explicit raw-predecessor overloads of `preview_species_diffusion` and
`compile_interphase_plan` validate schema, dimensions and projection to the
represented state. The original overloads still accept an explicitly represented
initial state. A frozen interphase plan retains its raw predecessor for every
pressure-domain and caloric replay; reconstructing it from a rounded stage
endpoint would lose earlier donor debits. `FrozenInterphasePlan` exposes an
appended member, so downstream consumers must rebuild against matching headers.

The donor partial-molar enthalpy of every signed primary and counter transfer is
explicitly supplied at actual donor T/p/composition. No ideal-gas or bulk-mixture
enthalpy surrogate is inferred. Identical raw molar/enthalpy terms enter the two
incident cells with opposite signs. The flow adapter uses a declared barycentric
zero-net-mass diffusion convention with zero mixture momentum contribution;
relative diffusion inertia and stress are outside this adapter. The equation
layer packet utility separately retains its explicitly supplied donor-velocity
convention. These are distinct declared uses of the same finite-donor kernel.

A Fourier law supplies contact conductance `G` in W/K. Its one paired packet is
`Q = dt*G*(T_owner-T_neighbor)`. Contact between dispersed bins, cross-phase
transport, boundary reservoirs and latent heat are not inferred. Phase pressure
work remains owned by the flow solver and is never added by a face law. Positive
post-chemistry inventory needs a valid candidate T/p; no absent phase temperature
or EOS state is fabricated.

The source sequence is conservative transport, local chemistry, ordered face
stages, one final source packet, and flow caloric/pressure acceptance. Chemistry
provides its local unrounded accepted source receipt before double reporting;
rounded extent reports cannot reconstruct small net chemical heat. Raw chemical,
external material, allocated heat, donor enthalpy and Fourier terms stay in one
compensated accumulator until final narrowing. A separate declared thermal sum
survives the entire sequence. Final phase packets must reproduce it on an
endpoint-relative representation scale; large gross turnover cannot hide a lost
joule after cancellation. A custom double heat allocation that loses such a term
rejects rather than weakening the energy gate.

The final signed molar packets must also replay the actual sequential donor
endpoint from transported stocks, with exact empty/nonempty consistency and an
endpoint-relative representation bound. A large depletion followed by a finite
credit can leave a valid donor endpoint whose net double source is not
representable; that publication rejects instead of erasing the remaining stock.
Pure diffusion keeps initial stocks and individual events in one accumulator.
Rounded per-face energy and net material ledgers are reporting views and must
not seed subsequent accumulation.

Receipts retain their producing adapter, physical phase, invocation and geometry
identity. The controller validates each receipt against its immutable ordered
adapter and the exact source/transport/gross-event packets retained by the flow
trial. Local chemistry, face laws, packing and final composition have failure
fences before their next collective, including on empty owners. Commit and
restore invoke no law. The net thermal diagnostic sums final applied phase
packets locally with compensation and then uses the supported scalar MPI sum;
it does not claim exact arithmetic for arbitrary cancellation across ranks.

## Explicit population numbers

`LowMachMixtureSolver::Options::phase_roles` distinguishes bulk liquid, bulk gas
and named dispersed gas. A chemical compartment name or gas EOS alone does not
enable number ownership. Each declared dispersed role has a unique identity and
an explicit finite nonnegative extensive `CellState::phase_numbers` entry. Bulk
entries are disengaged. Zero number and exactly empty gas inventory must coincide;
there is no minimum count, automatic birth or automatic disappearance. Number is
a continuum moment and may be fractional.

Every transport corrector restarts from accepted counts. It transports `N/CV`
using the same phase carrier-plus-slip flux and upwind operator as that bin's
moles, with no extra phase fraction. `TransportSnapshot` retains the actual
pre-source count. An independent local canonical-face balance checks transport,
and the final per-bin budget compares counts with integrated number sources.
Signed cell residuals are accumulated before MPI reduction; subtracting separately
rounded large global totals would misreport an exactly balanced small cell.
Number source and transport residuals have no absolute count floor.

The controller's optional immutable `population_events` provider receives actual
post-material species, transported counts and the current thermodynamic guess.
It returns explicit named nonnegative births and deaths. The role identity must
match its dispersed chemical binding. Provider identity, revision, schema and
presence agree across ranks before callbacks, including on empty owners. The law
is MPI-free; no separate-phase temperature is invented just to evaluate it.

Gross deaths reserve the original transported stock before any birth credit.
Raw events feed separate signed-change, final-stock and donor-margin accumulators;
rounded positive totals are reporting views. Final count packets must replay the
actual endpoint without erasing a finite residual number. Complete gas removal
needs an explicit death, and new gas needs an explicit birth. Fixed-material
coalescence or breakup may change count while leaving gas occupied; count events
infer no material, heat, momentum, radius or surface-energy change.

`Trial::local_population_events()` retains original events, provider/stage metadata,
transported/final counts and phase-aligned birth/death/change packets. Gross birth
and death convergence is checked independently of net count. Diagnostics expose
phase-aligned accepted interval totals. Exact source matching includes the number
packets; commit and restore never invoke the provider. Retained valid trials and
all counts survive later rejected previews and checkpoint replay.

## Prescribed closed planar motion

The explicit `preview_ale` and `preview_ale_with_sources` operations accept a
live `PlanarALEMeshMotion` bound to the exact same native mesh. Preview begins
one geometry trial, assembles on its actual geometry, then restores the accepted
geometry before returning an immutable candidate. `commit_ale` requires that
same live motion authority and restages the retained old/new volumes and swept
rates exactly. It publishes without invoking source, EOS or target laws. The
ordinary fixed-grid commit rejects moving candidates.

Supplied acceleration, including an engaged zero vector, is supported for
count-only flow and native implicit QBMM with either prescribed velocity
mode. Forced moving material projection uses the interior cell gradient.
Its absolute continuity target includes the divergence of the material
fraction times the swept mesh rate. Pressure correction retains the
prescribed absolute wall flux. Forced planar SSPRK2 and kinetic Euler use the interior-gradient overload of
the anchored relative material projection and retain the prescribed absolute
wall flux. Forced moving pool conversion rejects.

Geometry epochs invalidate numerical caches on motion and rollback. A separate
logical accepted-geometry identity lets earlier valid candidates survive a
later failed preview; it does not authorize arbitrary external geometry edits.
Forced planar previews also restore the accepted epoch and the motion's
retained volume and swept-rate history.
Moving checkpoint/restore requires the explicit motion authority and restores
geometry, all physical fields, accepted absolute flux, diagnostics and time.
Trials retain owned geometry certificates, not a borrowed active ALE view or a
lease that outlives the controller.

Portable v9 tag 12 binds the forced planar reacting controller, acceleration,
physical provider identities, accepted motion interval, and split impulse
ledger. The receiving controller must be initialized with matching authority.
Tag 13 carries that provenance for forced planar SSPRK2 and binds its
linear limiter, substep policy, and returned-packet total.
Portable v12 tags 24–27 carry planar QMOM kinetic Euler with optional
body acceleration and optional capillarity. They bind the prescribed motion,
physical providers, node-slip law signatures, and kinetic substep controls.

Species, phase internal energy, population number and momentum use accepted-old
and trial-new control-volume storage with mesh-relative phase advection. The
absolute carrier and phase-flux queries keep their existing meaning.
With supplied family slip, SSPRK2 selects each bubble donor from the carrier
rate minus the mesh sweep plus the projected family drift. Each Euler stage
starts from frozen stocks. Species, moments, energy, material volume and
momentum use the same donor. Transport can reach at most one adjacent cell per
Euler stage, or two per SSPRK2 substep. Each nonlinear flow corrector
recomputes transport from accepted stocks. A local population source may
create material in its own cell.

`PhaseFaceTransport::mesh_volume_flux` records swept volume rate, and
`relative_phase_volume_flux` records actual phase advection. Physical boundary
absolute carrier flux equals the prescribed swept rate, with zero relative
normal phase flux. The transport snapshot captures the actual trial geometry
and its pre-source inventory.

Let `Wold`, `Wadv` and `Wnew` be accepted, advected and final physical material
volumes, `CVnew` the trial geometric cell volume, `w` the canonical swept face
rate and `theta` the summed upwind material fraction. The absolute pressure target
is `(Wnew-Wadv)/dt + (Wold-CVnew)/dt + D(theta*w)`. Retaining these operands keeps
physical material changes separate from geometric conservation. Accepted occupancy
and discrete GCL reduce the geometric term to `D((theta-1)*w)`, without requiring
`theta=1`. Phase pressure work remains `-p*(Vnew-Vadv)`; swept volume is not an
additional source of material or heat. At zero motion, retained accepted EOS
occupancy roundoff can therefore produce a small pressure correction relative
to the fixed-grid route. Cross-route numerical equivalence is bounded by the
volume arithmetic and EOS susceptibility; accepted-state rollback is exact.

`ReactingMixtureOptions::planar_motion` supplies an immutable exact-mesh target
provider with identity and revision. The controller owns its motion authority
and evaluates the target once per preview at accepted time and proposed `dt`.
Source and face laws see actual trial coordinates and volumes. Face receipts
are validated while that geometry is live; exact retained source, transport and
gross-event equality binds their proof after preview rolls back. Commit and
restore invoke no target or source callback.

This path accepts closed, nonperiodic, orthogonal Cartesian, cylindrical and
`SemiStructuredXY_Z` native meshes with inviscid/slip walls. The swept normal
rate does not supply tangential viscous wall velocity or traction, so nonzero
viscosity is rejected. Reservoir boundaries, free-surface target selection,
capillarity, nonorthogonal and general composite motion require separate
contracts and qualification. Fixed-grid capability does not establish support
for those combinations.

### EQMOM transport and physical mass

The [piecewise EQMOM schema](qbmm_kernel.md#piecewise-eqmom) supplies
each segment's coordinate and moment width. One expanded packet carries
catalog-order species moles, all segment-local moments, and signed internal
energy. Fixed meshes and prescribed planar ALE use the same moment-to-kg
functional. `LowMachEqmomMass` certifies each directional and cap packet
against its species products and physical kg, and checks retained donor stocks
and accepted cells. Opposite-direction transfers have separate certificates.
The collective report publishes native family kg, the sum of segment
contractions, and the worst normalized moment or mass certificate residual.

`NativeImplicit` advances all channels with one backward-Euler operator.
It retains per-channel scaling, cell and face balances, global checks, and the
stored CRS residual gate with a maximum tolerance of \(2\times10^{-13}\).
Converged face and cell channels reconcile with the physical donor kg.
`RealizableLinearSSPRK2` and `TvdMc` share a donor limiter across species,
moments, energy and work volume. Acceptance checks the traces, retained
stock and both Euler stages before forming the half-weighted state. A TvdMc
packet return requires a certified unscaled trace and an unrepresentable
sweep. It leaves an untouched donor and a zero receipt.

### Supplied drift in the EQMOM transport API

Select `EqmomTransportScheme::RealizableLinearSSPRK2` or `TvdMc` and set
`EqmomSolverOptions::use_supplied_drift`. Provide a finite `drift_velocity` in
every owned cell. Each stage interpolates this family velocity to the canonical
face and projects it on the stage face-area vector. It adds that rate to the
carrier rate on a fixed mesh or the mesh-relative carrier rate during prescribed
planar ALE. The sign of the resulting rate selects the upwind donor for all
species and segment moments. Physical exterior faces have zero family flux.
Prescribed planar motion also requires zero normal cell drift at the wall.
The portable restart binds the scheme and drift option and retains the
prescribed cell velocities.

The Celata2007 factory in `solvers/LowMachQbmmCelata2007Slip.hh` supplies an
immutable `EqmomSolverOptions::slip` callback for fixed and prescribed-planar
kinetic transport.
It uses each sample's physical mass and EOS volume. A constant or deterministic
liquid provider supplies density and viscosity, with an optional surface-tension
override. Otherwise the callback evaluates the binding's surface-tension law
at the recovered common gas temperature. `EqmomSlipSample` now carries that
temperature as a trailing field. Rebuild compiled C++ consumers of the sample
layout together with the library.

The [unified algebraic provider](qbmm_kernel.md#q6-supplied-slip-force-and-constitutive-contracts)
offers Stokes, Schiller–Naumann with the continuous 0.44 floor, three Tomiyama
contamination regimes, and Celata2007. Its optional Richardson–Zaki factor
uses the terminal Reynolds exponent through either `RelativeVelocity`
\((1-\alpha_g)^{n-1}\) or `DirectExponent` \((1-\alpha_g)^n\).

`EqmomSlipSample::gas_volume_fraction` is the recovered family EOS volume
divided by the fixed cell volume or the interpolated bulk volume at the start
of the moving kinetic substep. The adapter recomputes it before each donor
callback and rejects nonphysical fractions outside \([0,1)\). The family
evaluator uses the caller-supplied bulk volume. The collective populator uses
current native cell volumes and holds the resulting prescribed drift through
the advance. Rebuild compiled consumers of the sample layout with the library.

The family evaluator and collective drift populator use the recovered EOS gas
volume and mass. `VolumeMean` uses volume per bubble and `SauterMean` uses the
weighted spherical area of the recovered quadrature. The populator can enforce
the impermeable-wall constraint while exempting a named escape cap. Its return
value contains raw terminal diagnostics. The state receives the projected drift.
The same drift state can be used by the existing linear and implicit schemes.

### Kinetic Euler in prescribed EQMOM ALE

Each Euler substep uses the interpolated control volume and face area at
its start. The canonical interior rate combines the authoritative owned
absolute carrier value, its certified mesh sweep, and the reconstructed
sample's projected slip before selecting a donor. An impermeable exterior
face supplies zero transport and the carrier follows the mesh. Samples in
adjacent cells can retain a physical wall-normal slip.

Kinetic Euler can use an immutable sample callback, the stored family drift,
or zero slip in a closed domain. A continuous normal-speed bound, if supplied,
sees the donor-oriented stage area and certifies the total outward rate on
transporting faces. The joint sample reservation uses those stage rates and
the donor bulk volume. Pressure-work recovery starts from the retained gas's
transported internal energy and advected EOS volume. Physical velocity fields
are prescribed inputs. The directional packets provide the associated mass,
momentum and drift-momentum transfers to the caller.

### Absorbing upper cap in prescribed EQMOM ALE

`advance_eqmom_planar_ale_with_escape` selects the complete outward upper cap
by its native boundary name. The carrier still follows the mesh at every
exterior face. The cap's gas-only relative rate is the positive part of the
projected slip on the stage area vector. SSPRK2 uses supplied family drift
and the stage cell average. Kinetic Euler uses each sample's slip or supplied
family drift and emits a size-resolved packet. The cap has no air-side bubble
donor. Both paths require a capillary-free family and preserve impermeable
side and bottom walls.

The cap contribution spends the same donor CFL and retained inventory budget
as interior transfers. Every Euler stage debits the actual cap packet. The
time-integrated packet uses the same half weights as the interior SSPRK2
packets or the full kinetic Euler substep weight. The cap participates in the
same continuous-support and per-sample reservation checks as interior kinetic
outflow. The cap packet's moment contraction, native species kg and carried
physical kg pass the same directional certificate. The open balance includes
species, every segment moment,
signed internal energy, and the donor EOS volume that was removed from
the advected work volume. The retained gas then closes pressure work at the
supplied endpoint pressure.

The result identifies the owned cap rows. Each row's `forward` packet carries
the accepted escape and uses the same species, moment, energy, volume and
momentum conventions as interior transport. Credit the exterior receiver once
for the returned step. Include the outlet policy and cap name in the
transport identity supplied to portable restart. A host that tracks cumulative
air inventory checkpoints that inventory alongside the flow state. The cap
height and carrier pressure remain prescribed inputs.

### EQMOM restart and migration

EQMOM v13 binds canonical schema revision 2, provider and transport identities,
partition metadata, and the accepted geometry frame. The compact row stores
raw shape values and both omission indices for a multi-segment family, and
infers zero indices for a single segment. Collective preflight rejects a
valid v12 archive, malformed rows or tags, mismatched providers or cap, and
incompatible geometry before changing the receiver or motion.

Discrete QBMM migration first certifies all legacy mass-coordinate moments.
It converts each certified pivot to physical kg before applying the receiving
segment coordinate. The recovered zero-width measures must preserve the
distinct kg masses and weights, including the right ownership of an exact
cut. Migration carries the native species and energy and certifies the
receiving thermodynamic state. Rebuild downstream C++ consumers with the
revision-2 aggregate layouts.

## Acceptance and replay

The global Krylov residual does not by itself bound a small local arriving
population. Each population must also close its physical cellwise count/face
balance. Callers select sufficient linear accuracy and a suitable supported
solver policy; an underresolved small phase rejects without a count floor or a
relaxed conservation tolerance.

A source preview retains the final transport snapshot, integrated species,
energy and momentum packets, and gross events. The controller verifies exact receipt
equality with those retained by the flow trial before publishing its trial
ledgers; a tolerance-based resemblance is insufficient. Commit and restore
never call a source again. Retained trials share immutable provider/engine
lifetime independently of the controller's exclusive advancement lease: keeping
a trial alive does not keep that lease active after controller destruction.

A successful preview is an immutable candidate. Other successful or rejected
previews from the same accepted generation do not invalidate it. Commit,
initialization, restore, or controller ownership changes invalidate incompatible
candidates. Fields, clock, diagnostics and source ledgers publish together.

Mass, species, internal energy, momentum, EOS occupancy, and volume-continuity
checks are independent of Krylov convergence. Energy tolerance uses a caloric
scale that does not grow with an arbitrary additive mass-energy reference.
Compensated sums retain source/work/transport contributions, and a separately
reported operand-roundoff bound must remain a small part of the physical
accuracy budget. An ill-conditioned caloric reference is rejected rather than
used to weaken that budget.

The equilibrium mode retains a single recovered temperature. Separate-phase
mode recovers each occupied phase from its own internal energy. Exact empty
phases keep zero temperature and energy. Exact incompressible liquids are
supported when the supplied derivatives define that limit; an incompatible
closed-volume change with zero susceptibility rejects.

## Field-adapter histories and candidate pressure

The separate `ReactingGasModel` field adapter exposes catalog-ordered accepted
`species_histories()`, compartment/population-keyed `species_step_events()`,
and `physical_escape_events()`. Chemical production and consumption, external
supply and withdrawal, internal phase transfer, and actual transport outflow
retain distinct provenance. Step events are integrated events, not differences
of cumulative rounded totals. Private compensated local counters survive
snapshots and rejected/replayed steps; public reduced reports are rounded views
and must not seed subsequent accumulation.
An independent compensated signed net counter supplies the inventory residual;
subtracting separately rounded gross reports can erase a small real transfer.
MPI reporting uses ordinary scalar reductions, so this does not claim exact
arithmetic across arbitrarily cancelling rank totals.

The field adapter's physical thermal source uses `ReactionAdvance::localReceipt`
and individual external-transfer energy packets before one division by `dt*V`.
It does not reconstruct the applied source from rounded heat reports. For example,
a volumetric heat channel and carried-energy withdrawal can leave a finite cooling
packet even when their separately rounded reports cancel to zero. The receipt is
transient local data and has no long-double MPI serialization contract.

Its collective `evaluate_liquid_volume(candidate_offset)` query uses current
Liquid+Dissolved inventories exactly once, retained temperature and the supplied
mixture EOS. `evaluate_submerged_bubble_volume(candidate_offset)` likewise uses
the current gas compositions and population closure. They require initialized
constant/reconstructed pressure modes and identical finite candidate offsets on
all ranks. These queries replace the uniform pressure offset while preserving retained local pressure variation;
they evaluate no source and publish no pressure, fields or history. Pressure
publication validates occupied-phase EOS states and capacity before writes and
restores the accepted snapshot if publication fails. The
[species-bound surface adapter](reacting_species_surface.md) additionally owns
event consumption, liquid following and atomic surface/headspace advancement;
these candidate queries alone do not establish that coupling.

A Boussinesq field model does not own extensive phase energy or independent
dispersed momentum. Its supplied partial-molar carried-enthalpy and continuous-
carrier momentum escape values are explicitly traces, with
`phase_energy_debited=false` and `phase_momentum_debited=false`. The momentum
trace excludes bubble slip. Neither trace establishes a conservative phase
debit; an energy/momentum-owning controller must apply the corresponding debit
exactly once or reject that coupling. External reservoir withdrawal is distinct
from physical escape. See the
[species and thermodynamics contract](reacting_species_contract.md) for inventory
ownership and caloric conventions.

## Current support boundary

The solver supports closed, orthogonal native mapped meshes. Prescribed planar
motion is available through the explicit transaction above. Focused
geometry fixtures include Cartesian, cylindrical, and orthogonal
`SemiStructuredXY_Z` meshes with contiguous algebraic maps. The geometry check
rejects nonorthogonal incidences; geometry-dependent caches track the active
epoch and are refreshed by the motion owner.
An exactly zero interior material-mobility fraction requires strictly positive
EOS susceptibility in every cell. Other possibly disconnected pressure graphs
reject explicitly; this sufficient anchoring rule does not insert diagonal
floors. All public pressure operations validate linear solver options
collectively, including empty owners. Final thermodynamic pressure must remain
inside its declared bracket after the mechanical gauge is separated.

Prescribed phase drift is an explicit closure. Dispersed number ownership is
opt-in through explicit roles and events; bulk phases retain disengaged counts.
The present model uses common phase pressure and zero surface tension. Number
transport does not qualify a capillary, radius or slip correlation. Old/new-volume
fields in a source snapshot alone do not authorize motion; use the explicit ALE
transaction and its support boundary.

Supplied same-carrier species diffusion and Fourier contact laws use the explicit
ordered face adapter described above. Configured local interphase heat and
material stages use [pressure-conditioned thermal ownership](reacting_interphase_thermal.md)
with frozen amounts, supplied partial-molar enthalpies and the same physical work
and acceptance gates. Upstream complete depletion and nonlocal pressure-conditioned
face transfer need their own pre-transfer state, work-accounting and Jacobian
contracts and remain rejected.
VoF solvers
remain disabled by default and excluded from the supported reacting-flow scope
while their qualification remains incomplete.

Thermodynamic pressure uses a safeguarded solve within supplied EOS bounds.
A typed caloric range failure at the initial pressure now starts bounded feasible
seed discovery. Explicit `EnthalpyPressureDependence::PressureIndependent`
metadata permits an exact affine pressure-domain calculation; the ideal-gas
factory supplies that capability, while a generic gas EOS does not imply it.
The old EOS constructor retains unspecified capability. Each evaluation checks
the declared derivative identity. Common-temperature mode treats the complete
physical phase group together; separate-temperature mode constrains each phase.
The query retains mechanical offsets, actual transported/source energy and the
advected volume used in pressure work. An exactly empty phase contributes its
work/energy equation without calling an EOS or inserting an inventory floor.

For other EOS, an optional immutable `CaloricPressureDomainProvider` supplies a
certified connected feasible interval, a certified empty domain, or an unresolved
result with an optional search bracket. Its identity, positive revision and
presence agree across ranks. Hooks are MPI-free and local failures are fenced
before global interval intersection, including on ranks with no owned cells.
A connected certificate that contradicts actual caloric recovery rejects.
`maximum_caloric_seed_evaluations` bounds generic discovery (default 64, valid
range 1 through 4096). Exhausted sampling throws `CaloricDomainUnresolved`;
finite samples cannot prove that a narrow or disconnected feasible branch is
absent. Certified emptiness retains the original caloric failure. Real EOS,
derivative and provider errors remain hard failures, never search signals.

Discovery and pressure iteration do not invoke the reaction source. Finding a
calorically feasible seed does not establish a physical volume root: the same
pressure, occupancy, energy and continuity gates still decide acceptance.
Once a feasible state exists, later caloric range failures use safeguarded
backtracking within the retained pressure domain.

MPI configuration and source failures are validated collectively. Regression
fixtures cover empty owners, rejected-source replay, independent heat, two gas
products, nonuniform heating and caloric-reference shifts, with additional
transport-first receipt, gross-turnover and arriving-phase cases. Focused serial
and two-/four-rank checks exercise these contracts, including actual empty owners,
nonunit material fractions, linear-policy failures and independent velocity/flux
oracles. Manufactured numerical checks do not establish physical validation of
a chemistry law.
