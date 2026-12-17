# Species-bound surface and headspace coupling

The typed Boussinesq path couples `ReactingGasModel` species inventories to
`PlanarFreeSurfaceModel` through accepted event receipts. `MultiphysicsSolverCoupler`
owns optional models and advancement; its shared solver still owns flow and
sensible-temperature fields. This path uses the existing reference-density,
liquid sensible-energy approximation. It does not own the native low-Mach
phase-energy equations or a headspace energy equation.

`equations/PlanarFreeSurfaceClosure.hh` owns the vessel map, physical inputs,
headspace interface, and surface diagnostics. `equations/ClosedMixtureHeadspaceClosure.hh`
owns the mixture inventory and supplied-pressure EOS evaluation. The
`solvers/PlanarFreeSurfaceModel.hh` and `solvers/ClosedMixtureHeadspaceModel.hh`
facades coordinate pressure closure and accepted state. The transported
species follower shares the conservation gates in `equations/LiquidMassBalance.hh`
through `solvers/LiquidMassInventory.hh`.

The [surface closure](../../src/equations/PlanarFreeSurfaceClosure.cc)
evaluates trial levels and pressure from the supplied inventories.
The [vessel map](../../src/equations/details/PlanarVesselVolumeMap.cc)
handles both directions of the level–volume conversion. The
[headspace models](../../src/equations/details/PlanarHeadspaceModel.cc)
own gas and venting updates. A trial evaluation can use those models
without advancing the accepted ledger. The liquid inventory driver
keeps the preview token and commits a candidate only after validation.

The field source context explicitly uses
`ReactionVolumeClosure::ReferenceControlVolume`. Its actual EOS liquid volume
sets liquid-based reaction rates; its prescribed geometric cell volume sets
bulk-based rates and heat. Transport or composition/thermal expansion may make
the former exceed the latter. The adapter neither clamps that physical measure
nor claims local phase occupancy. This differs from the kernel's strict
`Accepted` context and the native flow's `ThermodynamicPredictor`, whose owner
must close occupancy before acceptance. Finite volumes and donor limits still
apply in every mode.

## Accepted events and inventory ownership

Initialization binds the ordered species catalog and creates no accepted source
interval. Each successful model advance publishes one `SpeciesEventReceipt`
containing schema, initialization generation, interval, revision and publication
nonce. The surface controller consumes exactly the next receipt once. A pressure
or temperature refresh creates no new event. Physical snapshots restore receipts
and inventories; the nonce allocator never rewinds, so model-only restore and
re-advance cannot impersonate an interval already consumed by the controller.

Gas inventory includes Dissolved, Resolved and every named Dispersed population.
Stationary Resolved gas and all named Dispersed populations also contribute to
submerged volume. Candidate surface/headspace pressure queries evaluate Resolved
gas with its mixture EOS at that pressure, and Dispersed gas with its existing
Laplace/EOS radius closure; zero dispersed populations do not remove Resolved
occupancy. Dissolved gas remains part of the liquid EOS volume.
The prescribed-carrier EQMOM family uses the
[revision-2 sectional schema](qbmm_kernel.md#piecewise-eqmom). Each segment
selects its own physical-mass or cube-root-mass basis. The model retains
native count and moles plus the compact raw shape, and carries the full local
moment width through source, transport and corrector replay. Atomic births
supply physical kg. Continuous birth laws supply rate, local mean and width
and derive physical kg from the segment functional. The dissolved
counterpart uses that same material packet.

The prescribed-carrier EQMOM adapter evaluates each occupied secondary sample
at the coupled liquid temperature and pressure. Positive surface tension from
the configured constant or correlation sets the internal gas pressure through
the EOS and Laplace relation. Summing quadrature weight times bubble volume
gives the family volume. Its representative radius is the radius of a sphere
with that volume divided by the family count. The kinetic ALE slip law and
material-volume packets use each donor sample's own radius, volume and gas
density. The transported volume ledger starts from the same capillary sum and
carries it with the conservative packets. Zero surface tension retains the
common-pressure geometry. This prescribed-carrier adapter uses the finite
quadrature rule and does not require a caloric pressure-work solve.

For a closed positive lower mass, film shrinkage below the minimum removes
the sample's bubble count. The film receipt accounts for the resize and the
lower outlet transfers the residual inventory to its declared phase. If all
samples exit through that boundary, the source verifies the receipts against the
original native inventory and debits the full inventory before adding new births.

Solution mass includes Liquid and Dissolved. These overlapping subsets have
independent signed source packets. Raw accepted keyed chemical changes,
individual reservoir transfers and paired interphase events feed these packets
before narrowing; subtracting rounded gross production/consumption cannot recover
small net changes. Gross reports remain provenance. Cumulative species net history
also uses signed accepted events independently of its gross reports.

Public and raw receipt fields keep their `long double` types and existing
two-part storage where declared. Local accumulation uses compensated binary64
arithmetic through `CompensatedSum<double>` and the private
`Binary64Arithmetic` helpers. Readers check and split wide storage before
accumulating it. Public packets and MPI reductions use their supported scalar
representation. Cancellation across arbitrary event magnitudes or ranks can
still lose precision. The solver rejects nonfinite or unrepresentable required
packets.

Only accepted physical Resolved/Dispersed escape packets enter the headspace or
vent. Dissolved outflow is a separate physical sink and contributes to solution
mass outflow. Supplied carried enthalpy and momentum remain Boussinesq escape
traces; the adapter does not invent an additional phase-energy or phase-momentum
debit. `LiquidMassInventory` follows the already transported solution species and
its pure-liquid EOS density without performing a second transport.

The typed ALE nonlinear gate includes species/count states, applied source inputs
and physical molar outflow. Passive escape enthalpy/momentum traces are retained
and checked for finite values but do not impose an extra nonlinear source gate;
this model owns neither a headspace energy equation nor separate bubble momentum.
The subtractive `material_volume_source()` diagnostic is also finite-checked but
does not drive the ALE target or its nonlinear source gate. The independent
level, exact material-volume packet, continuity and conservation gates remain
mandatory.

For a bounded EQMOM Beta segment with upper mass $U$, let $N_a=m_a/U$
when the configured `minimum_overlap_transfer_mass_kg` is positive.
If both the previous and candidate counts are strictly below $N_a$,
the segment has less than $m_a$ kg on both sides. Every bounded native
coordinate then contributes $|y-x|/\max(|x|,|y|,N_a)$ to the local maximum.
The reference stores the exact candidate value. Equality on either side,
a disabled scale or a ShiftedGamma segment keeps the ordinary relative
comparison for every slot. Total family number, species stocks, heat and
gross events keep their original comparisons. The single distributed maximum
and the [gas-state gate](../modeling/planar_free_surface_volume_budget.md)
remain unchanged.

Signed compartment source nets retain their raw receipts. Their nonlinear
comparison allows at most `epsilon_double` times the sum of that compartment's
opposing gross chemical, external and interphase source operands per evaluation;
one-sided sources get no allowance, and physical escape contributes none. The
same allowance applies to a solution-subset net only when the catalog permits
exactly one of Liquid/Dissolved, making it identical to its matched species/phase
compartment. General solution subsets and gas subsets retain the original gate.
The residual subtracts the two arithmetic allowances from the absolute trial
change before normalizing by the larger raw magnitude. Stocks, counts, heat and
gross events keep their original binary64 relative comparison. This comparison
rule changes no inventory, source, receipt or physical conservation gate and uses
no unit-dependent absolute floor.

The step holds one exact-size array of binary64 values for the retained comparison
slots. When a species declares **only Liquid** in the catalog, only its liquid
inventory and liquid ledger deltas participate. Its nonliquid compartment events
and gas-subset value have no slots; its liquid events and signed solution-subset
value still participate. Other species (including dissolved-only species) keep
their original layout. Population counts, feedback fields, and shared heat and
carried-transfer budgets are unchanged. This selection uses the catalog, not the
current amounts: a permitted slot still participates when zero or when its ledger
row is absent. Physical fields and receipt histories remain unchanged.

The ALE snapshot stores an auxiliary `double` cancellation allowance for each
retained signed compartment and solution-subset entry. Largest-residual
diagnostics use the original catalog and compartment ordinals. The solver
compares current values as it visits them.

The first corrector consumes the accepted reference; a subsequent corrector
consumes its predecessor. As each slot is visited, the solver compares it
before overwriting it and copies out the first largest residual's diagnostic.
The trial owns the resulting buffer until internal replay successfully
restores the physical checkpoint. Only then is it promoted. A failure while
visiting a rank, in a later gate or during replay discards the candidate; an
outward retry rebuilds the reference from accepted physics, never from the
partially written array. A converged trial needs no next reference.

The mirrored `S_alpha_total` is `(alpha_g_final - alpha_g_step_start)/dt` over the
whole accepted interval, including transport, accepted sources, temperature and
headspace-pressure refreshes. Intermediate mirrors serve material coupling and do
not replace that baseline. Both fixed-grid source schedules retain this contract;
constrained ALE retains its before-temperature schedule and accepted-state replay.
This diagnostic is not a separate physical material source or a substitute for
exact material-volume transport receipts.

## Supplied headspace

The `configure_free_surface(options, headspace)` overload accepts an explicit
headspace model. Typed closed coupling requires `ClosedMixtureHeadspaceModel` or
an equivalent supplied provider with matching catalog fingerprint, nonempty
identity, positive revision and explicit temperature/pressure bounds. Initial
headspace amounts name actual catalog species; inferred air or unnamed initial
moles are rejected. The model solves pressure from the supplied mixture EOS at
its prescribed temperature. Adiabatic headspace energy conservation is outside
this contract.

Headspace laws are MPI-free. The controller fences local exceptions and checks
replicated metadata, maps, scalar closure inputs and raw headspace outputs before
any rank can take a different pressure-root branch. Finite rank divergence is an
error. Configuration retains the injected object's dynamic type. Existing
clone-based checkpoint/restore or failed-commit recovery may replace the object
with an independent clone carrying the same provider and physical state; pointer
identity across restore is not promised.

## Constrained Boussinesq planar ALE

The typed adapter retains the existing laminar, backward-Euler, constant-area,
vented planar-ALE boundary and motion restrictions. It requires complete
advective transport of the solution. Selectively freezing dissolved species is
insufficient for a nonideal liquid-volume packet and is rejected by this path.
VoF stays disabled; these transactions do not qualify independent boiling,
capillary, general moving-wall or native low-Mach ALE combinations.

Each liquid material face-volume packet comes from the same corrected upwind
Liquid/Dissolved molar transport, frozen transport void fraction and mesh-relative
carrier flux. The supplied EOS evaluates that actual face composition and donor
temperature/pressure before sources. The packet is neither a reconstruction from
final cell mass/density nor a second species transport. Its receipt binds the
accepted event and active geometry epoch; geometry changes require a fresh
transport preview.

Material source/thermal expansion uses accepted-old and trial-new EOS volumes
and the exact relative face packet. Numerical GCL corrections remain distinct
from physical material inventory and heat. Trial motion, species, liquid follower,
flow fields, source history, surface/headspace and clock commit or roll back
together. Failed previews preserve accepted state and permit a conservative retry.

## Focused verification

The owning solver tests cover signed subset accounting, real raw-chemistry
cancellation, supplied closed-headspace EOS and finite-rank divergence, exact
pre-source liquid-volume packets, typed surface consumption/escape, ALE rollback
and replay. Registered two- and four-rank cases include actual empty owners.
Consult fresh local test output for executed ranks and skips; source coverage and
roadmap checkmarks alone do not establish runtime or physical validation.
