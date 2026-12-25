# SimpleFluid Maintainer Guide

This guide is for code review, routine maintenance, and feature development.
It describes the repository as it exists today; `README.md` is the user-facing
capability overview and `TODO.md` is the roadmap. A checked roadmap item is not
a substitute for a passing test or a review of the implementation path.

## Start here

Before changing code:

1. Read the relevant public header, its implementation (`.cc`, `.tcc`, or
   `.ipp`), and its unit tests together.
   This keeps the declared contract, its implementation, and the evidence aligned.
2. Check `git status --short` and preserve unrelated worktree changes.
   This protects work owned by the user or another contributor.
3. Build the narrowest affected target in Debug mode.
   This catches local regressions without unrelated build churn.
4. Run focused serial tests, then the affected MPI or integration tests.
   This exercises local logic and distributed behavior.
5. For numerical or performance changes, compare results before and after the
   change rather than relying only on test exit status.
   This detects silent accuracy or efficiency regressions.

The code requires C++23 and a Trilinos build containing Kokkos, Teuchos,
Tpetra, STK, Belos, Ifpack2, MueLu, and Zoltan2. MPI and Google Test are used
for distributed execution and testing.
These dependencies define the build and distributed-runtime assumptions needed to
reproduce tests.

Production meshes execute through `MeshHandle` and native `FieldStored`.
The former scalar/vector/tensor field spellings are aliases of native stored
fields. Preserve exact caller handle identity, native maps and execution leases;
do not introduce geometry snapshots or mirrored compatibility fields.
Use `Mesh` for local mesh aliases and `MeshType` for the structural concept.
There is no public `SimpleFluid::Mesh` alias or compatibility class.

`MeshFactory` now constructs native unstructured handles from STK/Ioss input
and STK-free programmatic generators. Use `build_handle()` or `from_stk_file()`;
the old `Mesh`, `build()` and `build_empty_mesh()` interfaces are retired.
Preserve the source-ID, metric authority,
input layout and collective-publication contracts in
[native mesh input](docs/architecture/native_mesh_input.md).

Structural [template concepts](docs/architecture/template_concepts.md) define
the region provider, local-ordinal mesh, field descriptor, and equation-term
interfaces. Preserve their custom-type compatibility and the separate compiled
implementation-provider requirements when changing template boundaries.

Within the native path, Cartesian and cylindrical meshes construct
[count-balanced, width-aware tensor decompositions](docs/architecture/orthogonal_decomposition.md)
with initially contiguous owned cell/face algebraic maps and compact halo topology
for local geometry lookup. An `UnstructuredMesh` must first be
partitioned with `MeshPartitioner` and adapted through `PartitionedMesh` on a
multi-rank communicator. `SemiStructuredXY_Z` constructs native owned/overlap
maps from Zoltan2/ParMETIS XY graph partitions crossed with balanced Z slabs.
`MeshReorderingFactory` orders XY cells within the graph partitions before
local maps are created. A decomposed XY/Z topology supplies local geometry
lookup; owned cell and face Tpetra GIDs are then numbered contiguously on each
rank. Source topology indices remain available through the geometry-ID accessors.
Every rank
supplies identical compact XY/Z geometry and boundary metadata. Explicit XY/Z
factors must multiply to communicator size, and explicit rank/count overrides
must match the communicator. Set `DistributionOptions::allow_empty_partitions`
when the chosen factorization leaves owners empty.
Face ownership and flux orientation retain the source owner/neighbor relation. Empty ranks
retain all boundary names and participate in field, solver and ALE collectives.
Focused semi-structured geometry, operator, flow and axial-ALE checks are listed
in [the parallel semi-structured guide](docs/guides/semi_structured_parallel.md).
Do not infer qualification of every optional physics combination from mesh
and operator coverage.

`AnnularSemiStructuredMeshFactory` returns a `MultiRegionMesh` that combines
immutable native XY/Z and optional `SweptRZRegion` children. Its distributed
ownership comes from the composite handle. Build collectively on the default
Tpetra communicator before binding fields. Keep independently sized wall
rings, fixed Delaunay boundary segments, and one-to-one corner interfaces
intact; do not normalize polygonal volumes to an analytic annulus. See the
[annular mesh guide](docs/guides/annular_meshes.md) for options, counts, quality limits,
and focused regression commands.
Collective construction aligns ownership with field maps; retaining the actual polygonal
geometry preserves conservative interfaces.

### Compact region composition

For detailed architecture and region composition contracts, see [Compact Region Composition](docs/architecture/compact_region_composition.md).

### Liquid-mass inventory transactions

`LiquidMassInventory` defaults to the global `globalConstantMass` approximation.
On a fixed grid, the opt-in `cellMassInventory` mode owns
`liquidMassInventory` in kg/m3 of fixed reference volume and advances it with
the accepted projected single-continuum face-volume flux through
`previewCellwiseAdvance()`. Under `planarALE`, the same named field is a
current-control-volume mass density: its conserved product uses accepted-old
and trial-new volumes and every advective term uses the trial
absolute-minus-mesh relative flux. This is not a separate phase-weighted
liquid flux. Keep that trial state private until
`commitPhaseChange()` follows a successful planar closure; do not publish or
consume the trial field directly. Refreshing `rhoLiquid` invalidates every
older global or cellwise preview because its derived volume is stale. Cellwise
mode currently requires `error` depletion and zero physical-boundary liquid
flux because inlet composition and post-boiling local clipping have no
conservative contract. Always derive liquid volume from this inventory and
pure `rhoLiquid`, never void-reduced mixture density. Its physical mass-closure
gate must remain independent of the Krylov tolerance; a loose linear solve must
fail conservation rather than relax it. The species-bound follower instead derives physical liquid mass and volume
from finite Liquid+Dissolved inventories and accepted transport/source receipts.
It must not transport or consume those inventories a second time; see
[species-bound surface coupling](docs/architecture/reacting_species_surface.md).

When free-surface coupling has enabled boiling phase-inventory tracking,
`remove_free_surface_model()` must reject removal while submerged steam remains.
Do not weaken that guard or silently reset the steam ledger; add a conservative
transfer/disposition policy first.
This protects the phase inventory until it has an explicit conservative disposition.

### Geometry epochs and motion transactions

For detailed geometry epoch and motion transaction contracts, see [Geometry Epochs and Motion Transactions](docs/guides/geometry_epochs_and_motion.md).
ALE initialization copies the accepted stationary projected flux into the
relative field before this selector changes.
Do not count swept mesh volume as transported fluid when adding another ALE
time-step or stability diagnostic.

When extending ALE support to another equation or model, require all of the
following before relaxing its setup rejection: conservative old/new-volume
storage, mesh-relative convection, explicit boundary/outflow ownership,
geometry-cache refresh, complete snapshot/restore coverage, one contribution
to the shared `VolumeContinuityTarget` when it changes material volume, and
serial/MPI conservation plus forced-rejection tests. A fixed-volume operator
followed by an inventory or level correction is not an ALE implementation.

### Linear-solver acceptance and reuse

`BelosLinearSolver` accepts only a finite recomputed true residual meeting the
original tolerance. Near-roundoff GMRES gaps can use compensated stored-CRS
residual evaluation and up to four zero-start defect corrections, including
eligible Belos loss-of-accuracy returns. Corrections share the original total
iteration budget and RHS scaling. Ordinary unconverged solves, large residual
gaps, and nonfinite residuals are not retried through that path. The gap ceiling
selects eligible refinement; it is not an acceptance tolerance. Keep physical
mass/energy gates independent of this linear-solver policy.

`reuse_preconditioner` requires the same operator object and unchanged numeric
values. After in-place coefficient changes, call
`notify_operator_values_changed()` collectively before solving again.
Compatible Krylov storage can survive that invalidation. MueLu retains its
parameter/factory configuration for an identical map, but each required numeric
setup constructs a fresh hierarchy and factors. Restore the configured
level limit after setup, since a shallow graph can otherwise limit later
hierarchies on the same map. Configuration reuse does not authorize
stale numeric state. `solve_from_zero_with_statistics()` explicitly
zeros the supplied solution and retains the ordinary final-residual contract.

Temperature, momentum, and turbulence scalar reassembly invalidate numerical
preconditioners even when their matrix allocation is reused. Coefficient-based
graph eligibility is a collective decision, including on empty ranks.
This keeps every rank on the same numerical setup and recovery path.

`testBelosLinearSolver` and the registered `BelosAccurateResidual_2procs` case
cover residual precision, bounded refinement, failure paths, and vector
restoration after exceptions.

### Collective empty-owner and boundary contracts

Ranks owning zero cells or faces must participate in every collective
validation, error reduction, and communication control wave in the exact same
order as populated ranks. Never early-return before a collective stage on empty
owners, and keep exception/failure propagation collective across the
communicator.

`parallel/MPI_interface.hh` exposes a single borrowed communicator through
`my_mpi::comm` across translation units. It initially selects `MPI_COMM_WORLD`.
Callers must synchronize `set_comm()` with other wrapper users and restore
the previous handle before freeing an override. Mesh, field and solver
operations continue to use their own Teuchos communicators.

## Repository map and dependency direction

Production code is layered from low-level data types toward applications:

```text
dataclass / utils
        |
geometry + parallel + io
        |
fields
        |
FVM operators
        |
MoM kernels + equations
        |
solvers
        |
examples / benchmarks
```

The CMake targets make the same boundary explicit:

| Target | Responsibility |
| --- | --- |
| `SimpleFluid::Core` | Typed configuration data and common low-level types |
| `SimpleFluid::Mesh` | Mesh implementations, partitioning, and VTU support |
| `SimpleFluid::Fields` | Distributed cell-, face-, and boundary-field storage |
| `SimpleFluid::FVM` | Finite-volume reconstruction and discrete operators |
| `SimpleFluid::Materials`, `SimpleFluid::MaterialEOS` | Mesh-free thermophysical properties and EOS contracts |
| `SimpleFluid::MoM` | QBMM/EQMOM quadrature, inversion, and measure kernels, population schemas, local events, and constitutive adapters |
| `SimpleFluid::Equations` | Closed physical equations, constitutive closures, and ALE boundary and continuity models |
| `SimpleFluid::Solvers` | Numerical assembly, linear and nonlinear solve drivers, matrix factorization, implicit time stepping, and coupled transactions |
| `SimpleFluid::IF97` | Optional SI water/steam properties; no solver or MPI dependency |
| `SimpleFluid::SimpleFluid` | Umbrella interface for downstream applications |

Keep dependencies directed toward lower-level components. If a low-level layer needs a
solver type, the abstraction is probably in the wrong layer.

Equations and materials may solve pure local 0D/1D constitutive roots for a
supplied state. These include EOS inversion, bubble terminal speed,
pressure-conditioned thermal recovery, finite-vapor admission, and wall
laws. Solver drivers own the radiosity matrix factorization and solve, and
the implicit cavity mass and energy steps. Equations provide the physical
balances, validate trial states, and own accepted state.

`SimpleFluid::FVM` owns reconstruction, face fluxes, discrete operators,
assemblers, residuals, and RHS corrections. Its production sources depend on
neither equations nor solvers. Shared boundary records live in
`dataclass/BoundaryConditions.hh`; convection evaluation lives in
`equations/ConvectionBoundary.hh`. Linear and nonlinear options and coupling
enums also live in `dataclass/`. The Belos wrapper, the compiled
`SimpleFluid::detail::DICPreconditioner`, and the steady non-orthogonal
diffusion solve entry points are compiled into `SimpleFluidSolvers`;
`solvers/NonOrthogonalDiffusionSolve.hh` keeps the `SimpleFluid::FVM` namespace
and header-visible names for source compatibility, so including it is how a
caller reaches a steady solve. `solvers/SteadyDiagnostics.hh` also retains the
`SimpleFluid::FVM` namespace for its header-only steady residual reductions.
`libSimpleFluidFVM`
has to link on its own, because macOS `ld64` rejects undefined symbols in a
dylib while Linux ELF tolerates them, and the tolerated state is exactly what
previously hid an FVM-to-solver reference until CI reached macOS. Keep the
`testFvmLibrary` FVM-only link guard, `simplefluid_fvm_elf_export_boundary`, and
`simplefluid_elf_export_boundary` passing when moving code across this boundary.

`SimpleFluid::MoM` and `SimpleFluid::Equations` are logical link targets.
Compiled MoM, equation, and solver code shares the `SimpleFluidSolvers` DSO.
MoM uses the shared species and caloric kernels. Boussinesq and reacting-gas
model bridges in `src/equations` consume MoM. See the
[QBMM/EQMOM source boundaries](docs/architecture/qbmm_kernel.md#source-alignment-and-module-boundaries).
On ELF builds,
`cmake/linkage/maps/Linux.map` and `cmake/testing/abi/CheckElfExports.cmake`
enforce the public API and the narrowly reviewed Trilinos/Kokkos runtime
bridges. Changes to explicit instantiations, visibility, or the shared PCH must
retain that audit.
The shared ownership and export audit prevent duplicate runtime ownership and missing
consumer symbols.

For standalone scalar transport, pair `ScalarSourceDecayTransport` with
`ScalarSourceDecayDriver` and `ScalarVoidFractionModel` with
`ScalarVoidFractionDriver`. Physical models own accepted fields and snapshots.
Drivers retain weighted transport workspaces and publish a step after all
group balances and candidate checks pass. The void model's `mirror` operation
copies the supplied gas fraction and reconstructs its liquid complement.

Use `WallDistanceSolveDriver` to execute a `PoissonWallDistanceEquation`. For
RANS, `TurbulenceSolveDriver` configures a `TurbulenceModel`, initializes
automatic wall distance, and retains a scalar solve workspace for each
transported field. It publishes the pair and derived quantities together.
Steady turbulence diagnostics assemble storage-free systems in scratch storage.
The GCC and LLVM builds provide the five drivers for the native
`DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>` specialization. For another
supported pack and mesh, a custom provider includes the corresponding equation
and driver implementation fragments and instantiates the required types.

Bind a persistent `ReactingGasTransportDriver` to a `ReactingGasModel` for
standalone reacting steps. The model owns the source schedule, fields, and
accepted receipts. It sends frozen physical transport requests to the driver,
which owns the scalar and grouped solve workspaces. Geometry restore invalidates
numeric readiness and retains compatible symbolic storage. Set the transport
linear policy on the driver after configuring the model. The driver has a
compiled native specialization. Custom providers include the matching equation
and driver implementation fragments and instantiate the required types.

Use `solvers/CarrierTransportPlan.hh` for carrier grouping. Its types and
functions retain their `SimpleFluid::FVM` names.

Important entry points for a manual review are:

- `src/geometry/mesh/MeshBase.hh` for the CRTP mesh contract.
- `src/geometry/MeshHandle.hh` for runtime mesh type erasure.
- `src/geometry/MeshMotionModel.hh` and `src/geometry/PlanarALEMeshMotion.hh`
  for the fixed-topology motion transaction and GCL authority.
- `src/FVM/ALEControlVolumeState.hh` for the validated non-owning old/new
  control-volume and owner-oriented mesh-flux contract.
- `src/equations/VolumeContinuityTarget.hh`,
  `src/equations/VolumeContinuityModel.hh`, and
  `src/equations/PlanarALEBoundary.hh` for the generalized continuity,
  conservative material-volume ledger, and moving-top boundary contracts.
- `src/geometry/MeshReorderingFactory.hh` for collective selected-first local
  cell ordering and its owned/ghost range certificate.
- `src/geometry/SolidSubdomain.hh` for compact selected-cell mesh views and
  synthetic solid-interface boundaries.
- `src/fields/FieldStored.hh` for mesh-aware distributed field storage.
- `src/fields/MeshFieldTraits.hh` for native-versus-legacy field selection.
- `src/FVM/Operators.hh`, `src/FVM/TransportSystemFactory.hh`, and
  `src/FVM/TransportAssemblyPacks.hh` for the public FVM operators and typed
  transport input groups; `src/FVM/TransportSystem.hh` retains result/cache types.
  See the [transport factory contract](docs/architecture/transport_system_factory.md).
- `src/equations/PlanarFreeSurfaceClosure.hh`,
  `src/equations/ClosedMixtureHeadspaceClosure.hh`, and
  `src/equations/LiquidMassBalance.hh` for physical vessel, headspace, and
  liquid mass contracts. Their operational facades live in
  `src/solvers/PlanarFreeSurfaceModel.hh`,
  `src/solvers/ClosedMixtureHeadspaceModel.hh`, and
  `src/solvers/LiquidMassInventory.hh`.
- `src/FVM/details` for mapped-mesh implementations and reusable geometry,
  boundary, gradient, and flux caches.
- `src/equations/Equation.hh` for the shared unknown, closed terms, and boundary
  providers. `assemble_equation` in `src/solvers/AssembledEquation.hh` builds
  the matrix and RHS for solving. `src/solvers/CoupledEquation.hh` and
  `src/solvers/Problem.hh` own coupled assembly and registered systems.
- `src/solvers/FluidSolver.hh` for incompressible flow orchestration.
- `src/solvers/PressureProjectionDriver.hh` and `src/solvers/LowMachPressureDriver.hh`
  for pressure solve policy and publication after physical recovery.
- `src/solvers/BoussinesqSolver.hh` for thermal and multiphysics integration.
- `src/equations/SolidHeatConductionEquation.hh` for zero-advection physical
  heat conduction in a solid region.
- `src/solvers/MomentumSolveDriver.hh`, `src/solvers/VariableDensityMomentumDriver.hh`,
  `src/solvers/TemperatureSolveDriver.hh`, and `src/solvers/SolidHeatSolveDriver.hh`
  for persistent assembly, warm starts, linear solves, and candidate publication.

Template declarations and definitions are intentionally split among `.hh`,
`.tcc`, `.ipp`, and `FVM/details` files in several modules. Public FVM headers
should remain thin forwarding surfaces where a mapped implementation already
exists. Review all included implementation fragments before changing a
template interface.
This avoids incomplete interface edits across deliberately split template definitions.

Only an explicit-instantiation `.cc` includes `.tcc` files. Include each
required fragment directly before the instantiations. Each fragment owns
its declaration includes and namespaces. Check it as a primary input with
the provider's compilation flags and `-x c++ -fsyntax-only`, removing the
PCH, forced includes, source, output and dependency generation flags.
Place caller-dependent `.ipp` includes together at the end of the owning
`.hh`. These rules also apply to private helpers and test providers.

FVM's compiled gradient caches cover `DefaultTpetraTypes` with `MeshHandle`.
For other packs or statically dispatched meshes including `PartitionedMesh`,
the provider includes `FVM/CellGradientCache.tcc` or
`FVM/GaussLinearGradientCache.tcc` for each cache it instantiates.
The ALE validation provider includes `FVM/ALEControlVolumeState.tcc`.
Custom transport providers include `FVM/TransportSystemFactory.tcc`, the
required factory helpers and the matching builder implementations directly
in their explicit-instantiation `.cc`. Instantiate the required overloads and
stored builders individually. See the
[provider example](docs/architecture/transport_system_factory.md#providers-exports-and-source-migration).
Ordinary consumers include only the factory declaration header. The old
free-function and flat weighted-request APIs are removed, so downstream
consumers must migrate and rebuild. Custom stored fields additionally need
`fields/FieldStored.tcc` when no compiled storage provider exists. Custom
gradient and transport caches also construct a traversal plan for their mesh
type. Include `geometry/MeshTraverse.tcc` and
`geometry/details/MeshTraverseAccess.tcc` directly in the provider and
instantiate both the plan and its backend layout queries. See the
[mesh traversal guide](docs/guides/mesh_traverse.md#execution-and-providers).
For a translation-unit-local wrapper, define and instantiate it in the same
provider unit.

## Configure and build

The checked-in presets point at the maintainer's matching GCC/libstdc++ and
LLVM/libc++ Trilinos installations. Override `Trilinos_DIR` and, for LLVM, the
matching Google Test location when using another installation:

```bash
cmake --preset GCC-ninja-multi
cmake --build --preset GCC-Debug
ctest --preset GCC-Debug
```

The GCC and LLVM presets use `build/gcc` and `build/llvm`. Keep the selected C++
standard library consistent across SimpleFluid, Trilinos, Google Test, and the
final link.
This prevents incompatible C++ runtime and ABI combinations.

An explicit configuration is useful on a new machine or in CI:

```bash
cmake -S . -B build/manual -G "Ninja Multi-Config" \
  -DTrilinos_DIR=/path/to/trilinos/lib/cmake/Trilinos
cmake --build build/manual --config Debug --parallel 4
```

Useful configuration switches are:

| Option | Default | Purpose |
| --- | --- | --- |
| `SIMPLEFLUID_BUILD_BENCHMARKS` | `ON` | Build benchmark and performance-regression targets |
| `SIMPLEFLUID_ENABLE_COVERAGE` | `OFF` | Add GCC/Clang coverage instrumentation |
| `SIMPLEFLUID_ENABLE_LTO` | `ON` | Enable IPO in Release and RelWithDebInfo |
| `SIMPLEFLUID_DISABLE_TEST_LTO` | `OFF` | Disable CMake IPO for unit-test executables and their dedicated PCH; CI enables this in Release |
| `SIMPLEFLUID_SPLIT_DEBUG_INFO` | `ON` on Linux GCC/Clang; `OFF` otherwise | Store Debug/RelWithDebInfo symbols in reusable `.dwo` files for non-IPO targets; IPO targets retain embedded symbols |
| `SIMPLEFLUID_DEBUG_SYMBOLS`, `SIMPLEFLUID_DEBUG_SYMBOLS_<MODULE>` | `INHERIT` | Select Debug/RelWithDebInfo symbols globally or per module with `INHERIT`, `ON`, or `OFF` |
| `SIMPLEFLUID_MAX_TEST_PROCS` | `0` | Limit generated MPI tests; CI commonly uses `2` |
| `SIMPLEFLUID_GTEST_DISCOVERY_TIMEOUT` | `30` | Bound Google Test discovery time in seconds |
| `SIMPLEFLUID_BUILD_DOCS` | `OFF` | Require Doxygen and enable the `docs` target |
| `SIMPLEFLUID_DOCS_ENABLE_DIAGRAMS` | `OFF` | Render local PlantUML solver diagrams; requires Java, Graphviz, and a PlantUML JAR |
| `SIMPLEFLUID_PLANTUML_JAR` | empty | Optional explicit path to the PlantUML JAR used by diagram-enabled docs |
| `SIMPLEFLUID_ENABLE_IF97` | `OFF` | Build the optional water material library; [usage and limits](docs/modeling/if97_water.md) |
| `SIMPLEFLUID_ENABLE_NOX` | `OFF` | Enable the optional NOX/Thyra nonlinear flow solver; [dependencies and scope](docs/architecture/coupled_nonlinear_solver.md) |

See [focused debug symbols](cmake/README.md#focused-debug-symbols) for module
precedence, split-DWARF debugger paths, PCH behavior, and LTO/PGO interactions.

The project uses one shared precompiled header. Add only stable, frequently
included third-party or standard-library headers to
`cmake/targets/PrecompiledHeaders.hh`; volatile project headers increase rebuild cost
and can create dependency cycles.

## Change discipline and code conventions

Use the checked-in `.clang-format` for touched SimpleFluid C++ code, following
the surrounding file where the configuration leaves a choice. Avoid drive-by
reformatting, and keep comment-only, mechanical, and behavioral changes separable
during review. **Purpose:** maintain consistent formatting while keeping each
change focused and reviewable.

- Use the configured `Pack` aliases for scalar, local ordinal, global ordinal,
  map, matrix, and vector types in templated numerical code.
  This preserves the supported template and type configurations.
- Keep mesh-local IDs, Tpetra local rows, and global IDs distinct. Convert at
  the existing mesh/map boundaries instead of relying on coincident values.
  This prevents accidental reliance on unrelated indices having the same value.
- Make ownership explicit in names and comments: owned storage is authoritative;
  overlap storage may require `sync_ghosts()` before a stencil read.
  This avoids stale ghost values and ambiguous ownership.
- Keep fields, caches, equations, and solvers bound to the same mesh object;
  reject mismatches instead of relying on equivalent-looking topology.
  This catches identity errors hidden by similar-looking topology.
- `FieldStored` shares immutable importer and face-ID layout metadata for exact
  mesh/map identities. Numerical storage remains field-owned; cache hits must
  agree collectively because importer construction communicates.
- Apply `MeshReorderingFactory` before constructing fields or caches. Preserve
  its separate owned-selected and ghost-selected prefixes: combining them into
  one local interval would violate the owned-first distributed-map contract.
- Transfer a uniquely owned mutable `MeshHandle` into a required reordering;
  do not restore the former full-handle copy, which duplicates parent-sized
  indexers and connectivity.
- Keep `SolidSubdomain` range-backed. Do not reintroduce parent-sized selection
  masks or dense parent-to-subdomain cell/face reverse arrays.
  This preserves compact selected-domain storage.
- Select the native field descriptor/location family through `MeshFieldTraits`
  rather than adding another parallel equation implementation.
  This keeps shared algebra and behavior consistent across native mesh types.
- Keep mapped FVM implementation bodies under `src/FVM/details` and preserve
  the stable public forwarding surface under `src/FVM`.
  This preserves the established source and template-inclusion boundary.
- Validate rank-local inputs collectively before a rank can throw while peers
  enter assembly or a Trilinos collective.
  This prevents deadlock on asymmetric local failures.
- Material update callbacks may be absent on individual ranks. If any rank has
  one, every rank participates in validation and ghost synchronization.
  This prevents collective mismatch when callback ownership is empty or local to one
  rank.
- State physical units in option, source, and output-field documentation.
  This prevents dimensional mistakes at API and file boundaries.
- Parse `Database` options with defaults and validate them before allocating
  distributed state.
  This rejects invalid configuration before collective resources are partially
  constructed.
- Preserve established public names, including historical spellings, unless a
  compatibility plan is part of the change.
  This protects source and configuration consumers from incidental renaming.
- Prefer a focused exception with the invalid value or invariant in its message
  over an unchecked assertion on user-provided configuration.
  This gives actionable failures in Debug and production builds.

## Commit messages

Follow the repository's structured Conventional Commit style:

```text
<type>(<scope>): <concise imperative summary>

<Short explanation of the problem and resulting behavior.>

=== <Logical change group> ===
- <Concrete change and its purpose.>
- <Related implementation or contract detail.>

Tests:
- <Actual validation and result, or "Not run" with the reason.>

Co-authored-by: Codex <noreply@openai.com>
```

Use an appropriate type such as `feat`, `fix`, `refactor`, `test`, `docs`,
`build`, or `perf`, and a meaningful component scope. Keep the subject short;
scale the body to the change and omit unnecessary detail groups. Use the Codex
co-author trailer for Codex-contributed changes, consistent with local history.
Other agents shall change the `Co-authored-by` note to their own agent identity,
for example `Co-authored-by: deepseek harness`, instead of the Codex trailer.

For a message-only request, inspect the requested diff and recent commit style
without editing files or the index, running new tests, committing, or pushing.
For staged messages and "Write for next change", freshly inspect
`git diff --cached --stat`, `git diff --cached --name-status`, the staged patch,
and `git diff --cached --check`. Describe only the staged scope; if the index
is empty, report that and stop. Return only ready-to-paste message text.

Keep `Tests:` factual: distinguish fresh execution from recorded validation,
report failures and skips, and state when build/runtime tests were not run.
Do not reuse prior test claims without checking their evidence and applicability
to the change being described.

## Test strategy

Use the GCC test preset for the normal local gate:

```bash
ctest --preset GCC-Debug --parallel 4
```

For faster feedback, build and run a single test executable or use CTest name
and label filters:

```bash
cmake --build --preset GCC-Debug --target testFields
ctest --test-dir build/gcc -C Debug -R 'CellField' --output-on-failure
ctest --test-dir build/gcc -C Debug -L mpi --output-on-failure
ctest --test-dir build/gcc -C Debug -L integration --output-on-failure
ctest --test-dir build/gcc -C Debug -L benchmark --output-on-failure
```

Use `ctest --preset GCC-Debug -N` to inspect the tests registered in the GCC
tree. There is no checked-in LLVM test preset; use
`ctest --test-dir build/llvm -C Debug --output-on-failure` after an LLVM build.
New `test*.cc` files are discovered through CMake globs in several directories,
so adding a file can trigger or require reconfiguration.

Serial success is not sufficient for code that touches ownership, ghost
values, global reductions, boundary partitioning, or collective validation.
Run the matching multi-rank test and exercise the largest process count
relevant to the change. An MPI launcher failure before a test body starts can
be an environment/interface problem; reproduce it in a normal shell before
classifying it as a solver regression.

Changes to a shared operator, equation, or solver should exercise the affected
native `MeshHandle`/`FieldStored` paths. Include Cartesian, cylindrical, semi-structured, or
partitioned coverage according to the claimed mesh support; do not infer
cross-backend parity from one smoke test.

### Numerical change checklist

For discretization, solver, or physics work, verify the applicable invariants:

- owned and overlap maps use the same global-ID convention as the mesh;
- fields and reusable caches retain the exact mesh identity expected by the
  assembly path;
- ghost data is synchronized before stencil reads;
- boundary faces are assembled once and with the intended owner convention;
- source terms have documented units and are integrated with cell volume when
  converting density to totals;
- global acceptance checks use communicator collectives;
- disabled optional models reproduce the baseline path;
- bounded state variables remain within their configured limits;
- residuals, conservation errors, and Krylov iteration counts do not regress;
- results remain valid in the supported non-orthogonal treatment modes.

The ownership, identity, synchronization, and collective-validation conventions above
protect mapping and conservation. The remaining checks detect numerical regressions
beyond a single enabled happy path.

Tests should state the behavior they protect. Prefer analytical checks,
conservation balances, convergence rates, and cross-rank invariants over smoke
tests alone.
This makes each test explain the correctness it establishes.

## Common extension paths

### Add a mesh implementation

1. Implement the `MeshBase` contract and its index types.
2. Add owned/local/global cell and face indexing, boundary batches, and the
   maps required by `FieldStored` explicitly.
3. Use `PartitionedMesh` for a compatible distributed unstructured geometry;
   if a new direct runtime alternative is required, extend `MeshHandle` and
   its visitors.
4. Add geometry, connectivity, ownership, stored-field, operator, and
   multi-rank tests.
5. Register compiled sources in `SimpleFluidMesh` and explicit template
   instantiations where required.

These steps define a coherent mesh/storage contract, make distribution and type erasure
deliberate, and leave the backend buildable and independently testable.

Preserve mesh object identity when refining or grading an existing mesh; fields
and solver components may retain shared pointers to it.

### Add an FVM operator or equation

Reuse the shared operator helpers and boundary/geometry caches before adding
another assembly path. Put mapped implementations under `src/FVM/details` and
forward through the public header; use `MeshFieldTraits` for native mesh-dependent
field families. Keep mesh traversal and coefficient
construction in FVM, the physical residual/source definition in equations,
and time-step orchestration in solvers. Test the algebra on a minimal mesh,
then add an analytical or conservation case and the relevant native geometry,
provider or scalar/vector parity test.

Native mapped weighted-scalar transport and
physical-temperature transport preserve Backward Euler and first-order upwind
as the default public behavior. The opt-in `ScalarTransportDiscretization`
path supports constant-step BDF2, which requires an older field on the same
mesh, and bounded linear-upwind convection, which retains the implicit upwind
matrix and applies a conservative limited deferred correction. Keep new scalar
policies in the shared native implementation seam, preserve the default
pack selections, validate policy and optional-field selections collectively,
and add weighted-scalar parity tests across supported native geometry/provider
paths. Group history, material/coefficient inputs, sources,
constraints, boundary callbacks, options, and optional resources through
`TransportSystemFactory`; keep basic scalar two-point assembly distinct from a
present explicit non-orthogonal correction group. A higher-order policy for
scalar transport does not by itself extend vector or momentum transport.
Explicit compatible choices protect existing callers while keeping higher-order state
and conservation requirements testable.

### Add coupled physics

`MultiphysicsSolverCoupler` owns optional models, their configure/find/remove
APIs, ALE transactions, and checkpoint replay. Construct it externally with a
`SP<BoussinesqSolver<Pack>>`; it retains shared ownership and calls the solver
equation stages. The solver
owns no coupler or model-configuration forwarding API. Extend
those seams so optional models remain lazily
allocated and disabled cases retain existing behavior. Publish diagnostics
through existing output-field maps when possible instead of adding one getter
per field. Template mesh-dependent models on their mesh type, select storage
through `MeshFieldTraits`, and retain explicit specializations for the supported
native mesh/type-pack matrix at the shared-library boundary.
See [the coupling ownership and transaction design](docs/architecture/multiphysics_solver_coupler.md).

### Add an executable

Put runnable cases in `src/examples` and reusable timing cases in
`src/benchmarks`. Link through the narrowest suitable library target, add a
bounded smoke test, and document environment knobs that reduce runtime for CI.
Do not make an example the only verification of a numerical feature.

### Coupled representation and numerical ownership

Use `CoupledPressureVelocitySystem::linear_operator` for solver binding and
true residuals. `matrix` and `overlap_map` are null for `BlockComposite`;
scalar block applications own halo communication. Do not allocate a coupled
CRS graph to recover its column map. Existing assembled systems retain both
handles as aliases of the same allocation.

The momentum assembly workspace's weak `NumericAssemblyLease` prevents in-place momentum updates
while a caller retains a coupled generation. Only the solver's collective
ownership check may release protection; it accounts for the assembled alias
and dormant Belos iteration. Cache clearing must leave retained generations
protected. Do not replace this with unconditional block copies or a raw
matrix reference-count assumption. Public block handles remain mutable for
source compatibility; callers must not mutate them during a solve.

Production coupled timesteppers must use the explicit `VolumeContinuityTarget`
overloads even for a zero target: they select the distance weights also used
by final face-flux reconstruction. The historical direct zero-target overload
intentionally preserves arithmetic interpolation for compatibility. Include
`pressure_gradient_scheme` in reconstruction invalidation; C must use the
same least-squares or Gauss-linear H and affine boundary constants as the final
Rhie–Chow flux. MueLu `full` reuse retains stale smoothers/coarse matrices;
use `RP` when Schur values change so numeric state is refreshed.

`StreamedProducts` directly accumulates distributed products into the final C
and Schur matrices. Apply diagonal regularization after duplicate compression
and full component accumulation. Keep Tpetra remote-row multiplication; field
halos alone are insufficient. Weak storage observers must not prolong matrix
lifetimes. Their view-byte statistics exclude maps/importers and solver
internals; never present them as total RSS. See
[the ownership inventory and benchmark limitations](docs/architecture/coupled_operator_backends.md).

## Performance work

Use `RelWithDebInfo` for profiling; the project preserves frame pointers in
that configuration:

```bash
cmake --build --preset GCC-RelWithDebInfo --target simplefluid_benchmark
build/gcc/bin/RelWithDebInfo/simplefluid_benchmark \
  --preset release-profile \
  --output build/gcc/benchmarks/release-profile.csv
```

Record the command, mesh size, MPI size, solver configuration, compiler/build
mode, wall time, iteration counts, and numerical residuals. Treat profiler
instruction counts as a lead. Accept an optimization only after normal timing
and numerical-equivalence checks.

Release and RelWithDebInfo enable LTO by default. Split debug information
preserves this policy: IPO targets retain embedded symbols, while non-IPO
Debug/RelWithDebInfo targets use reusable `.dwo` files on supported platforms.
Compiler-specific PGO presets
designate `natural_convection_shiri` as the training workload. A generate
preset builds the instrumented target; run it to collect profiles and use the
LLVM merge preset where applicable before configuring the matching use preset.
Keep compiler, configuration, source fingerprint, split-debug policy, and workload
provenance matched. Existing profiles require fresh training after adopting the
split-debug policy. A PGO-use build that lacks complete current profiles should fail
rather than silently optimize only part of a production target.

## Documentation policy

Public interfaces should be understandable without opening their
implementation. C++ files use Doxygen comments:

- each non-empty `.cc`, `.hh`, `.hpp`, `.ipp`, and `.tcc` file has a top-level
  `@file` and a `@brief` that describes the file's role; use Git history for
  authorship and revision dates and `LICENSE` for copyright rather than
  duplicating that metadata in file headers;
- classes, structs, concepts, and enums explain their role and template
  parameters;
- non-inline out-of-class functions document parameters, return values, and
  only exceptions that can actually be thrown; put each contract on the
  declaration or definition once so Doxygen does not merge duplicate tags;
- units, ownership, collective behavior, and valid ranges are stated when they
  affect correct use;
- test comments explain behavior and regression intent, not line-by-line setup.

Leave self-explanatory variables, aliases, trivial inline accessors, and simple
forwarders uncommented. Do not restate an identifier in prose or add
speculative `@throws` tags.
Update comments in the same change as an interface or invariant.
This avoids comment noise and keeps contracts from drifting away from the
implementation.

Generate the plain API reference with Doxygen installed. This mode does not
require Java, PlantUML, or Graphviz:

```bash
cmake --preset GCC-ninja-multi \
  -DSIMPLEFLUID_BUILD_DOCS=ON \
  -DSIMPLEFLUID_DOCS_ENABLE_DIAGRAMS=OFF
cmake --build --preset GCC-Debug --target docs
```

To render the solver activity diagrams, install a Java runtime, Graphviz
(`dot`), and PlantUML locally, then configure:

```bash
cmake --preset GCC-ninja-multi \
  -DSIMPLEFLUID_BUILD_DOCS=ON \
  -DSIMPLEFLUID_DOCS_ENABLE_DIAGRAMS=ON
cmake --build --preset GCC-Debug --target docs
```

CMake searches common cross-platform installation prefixes for
`plantuml.jar`. If it is elsewhere, use a quoted explicit override:

```bash
cmake --preset GCC-ninja-multi \
  -DSIMPLEFLUID_BUILD_DOCS=ON \
  -DSIMPLEFLUID_DOCS_ENABLE_DIAGRAMS=ON \
  -DSIMPLEFLUID_PLANTUML_JAR="/path with spaces/plantuml.jar"
```

An explicitly requested diagram build fails during configuration when Java,
`dot`, or the JAR is unavailable. PlantUML runs locally in headless mode; the
build uses no remote rendering server or remote theme. Diagram-enabled builds
use SVG output and keep Doxygen's automatically generated relationship graphs
disabled. The `docs` target runs a small smoke check for the solver overview,
local links, raw PlantUML leakage, and missing diagram assets.

The HTML entry point is `build/gcc/docs/doxygen/html/index.html`; warnings are
written to `build/gcc/docs/doxygen/warnings.log`. Review them for malformed
commands, stale parameter tags, and unresolved links. Missing documentation
alone is not a reason to narrate an otherwise obvious API.
The documentation target filters GitHub-style inline and display math into
Doxygen formulas; keep Markdown math in GitHub-compatible syntax.
The solver workflow index is
`build/gcc/docs/doxygen/html/solver_algorithms.html`. Review its diagrams when
control flow, loop bounds, optional-model ordering, or rollback ownership
changes; the canonical PlantUML definitions remain in API comments on the
documented symbols.
This keeps workflow diagrams aligned with actual execution.

The ELF export-boundary test checks symbol presence and visibility; it is not
a class-layout ABI checker. Public solver/equation templates and by-value
option/result structs expose their layout, and the shared library currently
has no versioned ABI promise. Rebuild downstream consumers whenever one of
those layouts changes, even when all legacy symbol names remain available.

## Review and handoff checklist

Before handing a change to another maintainer:

```bash
git diff --check
git status --short
```

Then confirm:

- the diff contains no unrelated cleanup or generated build products;
- every new source is registered in the correct CMake target;
- focused Debug tests and required MPI/integration tests pass;
- supported native geometry, field-map and provider behavior is covered where
  a shared path changed;
- `simplefluid_elf_export_boundary` passes after shared-library, template
  instantiation, visibility, or toolchain changes;
- numerical and performance comparisons are attached when applicable;
- public comments and this guide remain consistent with the code;
- `README.md` and `TODO.md` claims are updated only after verification.

This checklist applies the source-registration, test, export, documentation, and
evidence requirements above to the final diff, so the handoff is scoped and reviewable.

When a full suite cannot run, record exactly what was built and tested, the
reason for omissions, and the command another maintainer should run.
This makes incomplete validation visible and reproducible.

## Documentation ownership

Maintain algorithms and ownership/API contracts in `docs/architecture/`,
implementation and workflow guides in `docs/guides/`, physical assumptions and
applicability in `docs/modeling/`, qualification gates in `docs/verification/`,
and implementation/qualification tasks in `TODO.md`. Reproducible numerical
assertions may have a durable verification index; benchmark guides describe the
measurement contract rather than accumulating dated run reports.

When consolidating a campaign, preserve implemented behavior, independent test
oracles, superseding results, known failures, exclusions and remaining physical
or scaling gates. Distinguish implemented, component-tested,
solver-regression-tested, externally compared and physically validated states.
Recorded evidence is not a fresh run. Keep raw commands, source/runtime hashes,
logs, XML, profiles and timing samples in local build artifacts. Do not create
another versioned implementation/review diary for each iteration.
