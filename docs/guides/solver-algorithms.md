@page solver_algorithms Solver workflows

# Solver workflows

The API reference contains hand-authored activity diagrams for the major
implemented solver paths. They document control flow and field publication;
they are not class diagrams and do not replace the equation-level contracts.
Configure `SIMPLEFLUID_DOCS_ENABLE_DIAGRAMS=ON` to render them. Plain
documentation builds retain this overview and the explanatory API text but
omit the images.

The major flow-chart phases also expose cumulative, rank-local wall timings
through the solver API. See [solver phase timings](solver_timings.md) for
`Teuchos::Time` instrumentation, caller queries, and rollback semantics.

## Diagram index

| Diagram | API entry point | Implementation source |
|---|---|---|
| Shared time/pseudo-time lifecycle | @ref SimpleFluid::FluidSolver "FluidSolver" `run()` / `step()` | `src/solvers/FluidSolver.tcc` |
| Coupling dispatch and segregated correctors | @ref SimpleFluid::FluidSolver "FluidSolver" `solve_pressure_velocity_coupling()` | `src/solvers/details/FluidPressureVelocity.tcc`, `src/solvers/PressureProjectionDriver.tcc` |
| Monolithic assembly and Krylov solve | @ref SimpleFluid::CoupledPressureVelocitySolver "CoupledPressureVelocitySolver" | `src/solvers/CoupledPressureVelocitySolver.tcc` |
| Isothermal flow and optional turbulence | @ref SimpleFluid::IncompressibleIsothermalSolver "IncompressibleIsothermalSolver" `step()` | `src/solvers/IncompressibleIsothermalSolver.tcc` |
| Boussinesq multiphysics timestep | @ref SimpleFluid::MultiphysicsSolverCoupler "MultiphysicsSolverCoupler" `step()` (calls the referenced Boussinesq equation stages) | `src/solvers/details/coupling/Advancement.tcc` |
| Optional-model phases | @ref SimpleFluid::MultiphysicsSolverCoupler "MultiphysicsSolverCoupler" model registration and updates | `src/solvers/MultiphysicsSolverCoupler.tcc`, `src/solvers/details/coupling/Advancement.tcc` |
| Adaptive pseudo-transient search | @ref SimpleFluid::AdaptiveSteadyStateController "AdaptiveSteadyStateController" and @ref SimpleFluid::SteadyStateFieldMonitor "SteadyStateFieldMonitor" | `src/examples/pitz_daily.cc`, `src/examples/natural_convection_shiri.cc`, `src/solvers/SteadyStateSearch.cc` |

## Important distinctions

- The [fluid solver provider](../../src/solvers/explicit_instantiation/FluidSolver.cc)
  includes lifecycle, pressure–velocity and diagnostics implementations
  directly for the default Tpetra pack. Generic `assemble_equation` depends
  on the caller's field type. Include `solvers/AssembledEquation.hh` to get
  the cell-term visitor and boundary assembly for that field.
- `FluidSolver::run()` owns the requested step loop. `step()` does not write
  files or perform external coupling; progress output is limited to overloads
  that receive a `ProgressStream`.
- `SIMPLE`, `PISO`, and `PIMPLE` use configured fixed corrector counts. These
  loops are not iterate-until-converged searches. Explicit non-orthogonal
  momentum correctors are distinct from the default implicit treatment.
- `CoupledKrylov` is a monolithic linear solve. Its delegated Belos iterations
  are not the outer nonlinear iterations used by `CoupledNonlinear`/NOX.
- @ref SimpleFluid::IncompressibleIsothermalSolver "IncompressibleIsothermalSolver"
  advances no temperature field. @ref SimpleFluid::BoussinesqSolver
  "BoussinesqSolver" adds buoyancy, temperature transport, and turbulence.
  An external `MultiphysicsSolverCoupler` orders optional physics around its
  equation stages.
- Adaptive steady-state orchestration belongs to example drivers. The
  controller adapts pseudo-time and counts accepted physical-update samples;
  it does not own a solver loop or general rollback checkpoint.
- The steady-state field monitor checks every reduced squared sum and
  normalized rate before combining turbulence fields. A rejected observation
  leaves the previous successful sample available for the next comparison.
- [Flow diagnostics](../../src/solvers/FluidSolverDiagnostics.tcc) reconstruct
  face fluxes using a separate workspace. They report stored and reconstructed
  continuity against the same target and agree on a global patch list before
  reducing boundary fluxes.
- Solution VTU output reads pressure, velocity and other scalar cell data
  directly from owned storage. Writing after an owned-only update does not
  require a halo exchange or change the overlap copy.
- Planar ALE has a specialized geometry-trial and acceptance loop delegated by
  `MultiphysicsSolverCoupler::step_planar_ale()` to the private `PlanarALEStep`
  schedule in `src/solvers/details/coupling/PlanarALE.tcc`. The top-level coupling diagram shows
  the dispatch boundary instead of compressing that large workflow into the
  fixed-grid multiphysics diagram.
  See [the coupling design](../architecture/multiphysics_solver_coupler.md) for
  field ownership and the compatibility API.

## Distributed input validation

Use `parallel/CollectiveAgreement.hh` for local stages on an explicit
communicator. `collective_stage` captures the local exception and agrees
failure with one reduction. The originating rank rethrows its exception.
Only peers construct the requested diagnostic. When code already holds an
exception, `collective_agree` provides the same decision. The shared-storage
helper in `parallel/CollectiveConstruction.hh` agrees allocation before
entering the constructor. Any collectives inside the constructor still need
their own preparation checks.

For mesh-bound operations, `equations/CollectiveValidation.hh` selects
the owned-cell communicator. Pass a literal or a callable returning the
diagnostic label to `collective_local_validation` and `require_uniform_value`.
Defer string formatting to the callable so an allocation failure cannot
bypass agreement. Batched validation requires the same operation count and
order on every rank. It combines activation counts and the failure flag in
one reduction before any field imports.

Call `BelosLinearSolver` on every rank of the right-hand-side communicator,
including ranks with no rows. The solve checks the local maps, vector widths
and option validity collectively before comparing column controls. Ranks must
agree on the column count, initial-guess mode, backend, preconditioning and
reuse choices, iteration budget, batching policy, active mask, default residual
bounds and effective per-column bounds. An invalid input or disagreement at
this stage leaves the solution unchanged, including inactive columns.

`steady_residual_report` checks each rank's volumes and optional exclusion mask
against its owned rows. Equivalent maps on congruent communicators are valid.
A wrong local extent or map on any rank rejects the report before import.

Register Boussinesq heat sources collectively, with consistent names and a
finite initial power density on every rank, including empty owners. Rejected
inputs leave the registry unchanged. The solver and coupler enable physical
transport after a successful `add_temperature_source` call.

## Batched linear solves

`solvers/explicit_instantiation/BelosLinearSolver.cc` includes
`BelosLinearSolver.tcc` and each implementation fragment under
`solvers/details/belos/` directly before instantiating the default Tpetra
type pack. The fragments use private headers for their shared declarations
and storage layouts. Consumers include `solvers/BelosLinearSolver.hh`.
A custom type pack uses its own explicit-instantiation source with the same
direct includes.

`BatchPreparation.tcc` validates the distributed inputs, selects active
columns, and maps packed results back to the original column positions.
`ColumnAcceptance.tcc` resolves the same per-column overrides for that
validation and for the solve. A zero initial guess can skip the entire
batch only when every active column in it has a positive absolute bound
and its finite RHS norm is at or below that bound. Otherwise the original
operator and RHS determine final acceptance.

`BelosBatchSolve.tcc` retains the Belos manager and its iteration recorder.
GMRES correction requires all rejected columns to lie within the residual
gap and allows up to four corrections. The native batched CG and BiCGStab
paths in `NativeBatchSolve.tcc` allow up to two corrections and track
breakdown and eligibility independently for each column. Both paths use
`DefectCorrection.tcc` to group eligible columns with equal remaining
iteration budgets and correction tolerances. A correction never renews
the original iteration budget.

When Belos removes converged columns, the remaining input or output view
can have nonconstant stride. The ILU0 and ILUT adapters pack only such
operands for Ifpack2 triangular solves and copy the result back to the
selected output columns. Transpose and scaling arguments are preserved.
A zero output multiplier requires no read of the previous output.

The native passes compact surviving columns in order. PCG and BiCGStab
each retain their own recurrence data, including the BiCGStab intermediate
residual check before the second operator application. Per-column work
and residuals are reported in the original input order.

## Two-equation turbulence advancement

The [model provider](../../src/equations/turbulence/TurbulenceModel.cc)
includes the private implementations directly. The
[solve driver](../../src/solvers/explicit_instantiation/TurbulenceSolveDriver.cc)
uses the prepared-step declarations in `turbulence/details/TurbulenceState.hh`.
Both providers instantiate `DefaultTpetraTypes` with `MeshHandle`. A custom
pack needs matching model and driver instantiations in the same library.

`PreparedStep.tcc` validates inputs and reconstructs gradients. In
`CellClosure.tcc` each owned cell computes its flow invariants, closure
coefficients and signed buoyancy terms before writing candidate fields.
Ranks agree on local evaluation failures before synchronizing ghosts and
reducing SAS statistics. The driver solves k first, then epsilon or omega.
Acceptance refreshes the closure on the candidate pair and publishes wall
data together with the fields. The SAS record comes from the pre-transport
evaluation. Steady diagnostics use a separate model and workspaces.

## Reacting species advancement

The [model provider](../../src/equations/explicit_instantiation/ReactingGasModel.cc)
owns the species fields, explicit population transport, source evaluation,
acceptance and history. The
[transport provider](../../src/solvers/explicit_instantiation/ReactingGasTransportDriver.cc)
instantiates the driver and the model's transport-dependent
`advance_species_fields` for `DefaultTpetraTypes` with `MeshHandle`. A custom
provider needs the corresponding direct implementation includes, both
instantiations and the private `ReactingSpeciesArithmetic.cc` definitions
in the same library.

`ReactingSpeciesAdvance.tcc` takes a snapshot before acquiring the mesh
execution lease. One `SpeciesAdvanceState` carries predecessor inventories,
escape and face receipts, candidate fields and source jobs through the step.
The driver retains linear solve workspaces across calls. A batched group
checks inventory balances and corrects eligible columns before unpacking.
Explicit population transport uses the same limited trace for count and
all carried species, returning the entire packet if it cannot be represented.

Prepared EQMOM workers evaluate cell-local trials. The owner processes
results in cell order and agrees on failures before continuing. The model
checks closure before committing the interval and swaps prepared schedules
only after that commit. An exception restores the snapshot. See the
[species inventory contract](../architecture/reacting_species_surface.md#accepted-events-and-inventory-ownership).

## Corrected pressure projection

`PressureProjectionEquation` supplies the pressure boundaries, continuity
target, gauge, nonorthogonal action, and physical recovery.
`PressureProjectionDriver` owns the pressure matrices, linear solver, and
corrector state. It publishes velocity, pressure in Pa, and absolute face
flux after candidate reconstruction and collective residual evaluation.
Fixed-flux callbacks apply to both the predictor and the final flux.

`PressureProjectionMethod::Anderson` is the default. `FullOperator` applies
the corrected operator `A-C` inside Krylov using a compact pressure matrix
and a reconstructed face-flux correction. `AssembledFullOperator` instead
stores that same operator as a distributed sparse matrix. The assembled mode
requires least-squares pressure gradients and a nonsymmetric Krylov solver
(GMRES or BiCGStab). Both corrected methods solve with `dt*(A-C)` and
independently recompute the corrected residual before accepting pressure.
Both methods skip Krylov when the integral RHS norm meets either the
predictor-scaled tolerance or the absolute roundoff floor. The assembled method
then also skips building `A-C`. The final check uses the same thresholds and
reports the actual residual, even for a zero correction.
Assembled ILUT factors the unscaled `A-C`. Reassembling its coefficients
invalidates those factors even when the graph is unchanged. Other matrix-based
preconditioners use unscaled compact `A`, as does ILUT with matrix-free
`FullOperator`.

With `AssembledFullOperator`, `MueLuSymmetric` uses compact `A` directly for
Dirichlet pressure correction. For a zero-pressure gauge it uses a separate
copy of the compact coefficients on the same graph and maps. The copy keeps
the identity gauge row and zeros the off-diagonal gauge column entries,
including on remote ranks, while preserving neighboring diagonals. The
assembled solve and compact residual still use the original coefficients.
Changes to compact coefficients or its graph invalidate the copy. RHS-only
changes can reuse preconditioner setup when enabled.

Assembly factors the operator into reconstruction and flux balance. The first
factor maps each scalar pressure to itself and the three components of its
homogeneous-increment gradient. The second combines the compact pressure row
with the signed, owner-published face corrections. Sparse multiplication imports
remote reconstruction rows, including pressure columns beyond the immediate
cell halo. The pressure gauge row receives no nonorthogonal correction.

Adjacent PISO corrections on the same trial geometry share the matrix when
only predictor, target, or prescribed flux values change. Reusing the
predictor also requires the same pressure and velocity fields with unchanged
values, boundary data, target and fixed-flux generations, timestep,
reference density, and pressure gradient scheme. Failure, motion, and
rollback invalidate that reuse. Motion and rollback rebuild the two
temporary factors and refresh values in the final product graph. The driver
retains the reconstruction map and face-import plan for its mesh and
partition. A changed fixed-flux boundary mask can require a new product graph.
The assembled stencil is wider than the compact stencil, so setup and all
solves on one geometry contribute to its cost.

The production projection passes a `VolumeContinuityTarget` even when its
integrated rate is zero and checks the global compatibility of a gauged
system. Coupled assembly also passes the explicit target and uses physical
distance weights. The historical targetless coupled overload retains
arithmetic interpolation. The compiled provider covers `DefaultTpetraTypes`
with `MeshHandle`. A custom specialization supplies the equation and driver
`.tcc` implementations with the matching FVM providers.

## Maintenance

When a solver changes ordering, loop bounds, acceptance gates, field
publication, optional-model timing, or ownership of retry/rollback behavior,
review the associated diagram in the same change. Read the `.tcc`
implementation and driver code before updating a diagram; declarations and
textbook algorithms are not sufficient evidence of implemented behavior.
