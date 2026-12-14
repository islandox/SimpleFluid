# Multiphysics Solver Coupling Contract

The `MultiphysicsSolverCoupler` framework establishes the architectural boundary between the core CFD solver and auxiliary multiphysics models (e.g., reacting gas sources, free-surface thermodynamics, mesh ALE motion).

## Coupling Architecture

- **Dependency Direction:** The coupler acts as an external timestep controller. It possesses shared ownership of the solver instance. The solver itself is agnostic to the coupler and does not contain any forwarding APIs or model-specific configuration.
- **Lease Mechanism:** A solver accepts exactly one external timestep controller at a time. This lease ensures that coupled physical advancement (e.g., source injection, ALE motion) and core CFD advancement remain synchronized and managed within a single transaction.
- **Modular Physics:** Optional models (boiling, prescribed heat sources, etc.) are injected into the coupling framework lazily. The coupler orchestrates the execution order of these physics models relative to the solver's internal stages.

## Transactional Advancement

On a [fixed grid](../../src/solvers/details/coupling/Advancement.tcc), the
controller refreshes physical inputs, solves flow, and advances turbulence.
It runs the configured source stages on either side of temperature transport
and records surface history after the solver finishes the step. The wall
heat trial keeps the original boundary snapshot until heat transport ends.

Enabled typed species and active SST-SAS use full fixed-grid snapshots.
On failure the controller invalidates the pressure predictor and replays
the saved actions in registration order. Without these snapshots, a rejected
nonlinear flow solve restores the input models it refreshed. A later failure
after nonlinear flow acceptance, or a failure with an active fixed-grid
surface, marks the controller failed and requires reconstruction from an
accepted state.

For [planar ALE](../../src/solvers/details/coupling/PlanarALE.tcc), one
`PlanarALEStep` retains the accepted snapshot across all correctors. Each
corrector owns a fresh `TrialState`. Flow precedes gas and heat transport.
The species-bound surface advances gas before temperature and refreshes
species thermodynamics afterwards. The other path advances temperature
first. EQMOM uses compact schema revision 2 moments and retains accuracy-tested
source intervals only within this step.

The [balance and commit phase](../../src/solvers/details/coupling/PlanarALEBalance.tcc)
checks volume, energy and convergence before publication. Geometry remains
reversible through ledger and history updates, solver completion and thermal
participant commit. The controller accepts motion last. A rejected trial
restores the physical snapshot and refreshes the accepted geometry caches.
[Interval checkpoints](../../src/solvers/details/coupling/Checkpoint.tcc)
add replay across substeps for idle, healthy planar ALE with PISO. They
bind the participant identities and configuration while allowing the
substep duration to change.

## Integration Constraints

- **Field Consistency:** The coupler mediates between the solver's primary fields and optional model inventories. Data migration between solver and model representations is performed via explicit, authenticated field adapters that preserve physical conservation.
- **Namespace and Header Isolation:** The solver's public header does not include the coupler header. The coupling interface is exposed via friend-accessible equation-stage hooks, maintaining strict encapsulation of solver internals.

For specific physics-coupling contracts, see:
- [Reacting Gas Sources](../modeling/reacting_gas_sources.md)
- [Planar Free-Surface Budget](../modeling/planar_free_surface_volume_budget.md)
- [Reacting Species Surface Coupling](reacting_species_surface.md)
