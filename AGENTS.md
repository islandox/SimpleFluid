# Agent guidance for SimpleFluid

Start with `git status --short`. Preserve unrelated changes, untracked files,
and existing build or verification artifacts. Follow user instructions and
any more specific directory guidance.

- Keep reviews, audits, explanations, and status checks read-only unless the
  user requests edits. For implementation, complete the change and focused
  verification without asking about routine choices.
- Commit, push, publish, or run broad benchmarks only when requested. Explain
  the need and get direction before running a full suite or toolchain matrix.

## Repository references

- Keep commit subjects and bodies (including `Tests:`), documentation, code,
  comments, diagnostics, test names, and fixtures free of downstream project
  names, experiment or facility names, and external case, campaign, or run
  identifiers (such as `Run N`). Omit external campaign step and checkpoint
  numbers (such as `Step N` and `stateN`) and specific external mesh or cell
  IDs (such as `cell NNNN`). Describe the physical setup, numerical mechanism,
  or repository test or benchmark instead.
- Do not cite untracked or ignored files, machine-local paths, or private
  reports as evidence. Use tracked repository-relative paths, published
  citations, or reproducible commands with caller-selected output paths.
  Preserve numerical inputs, measured results, failures, skips, and limitations.
- Before committing, check both the staged diff and the proposed message for
  these references, including identifiers and filenames.

## Before editing

Read the relevant public header, implementation fragments, tests, and CMake
registration together. Follow the relevant sections of [MAINTENANCE.md](MAINTENANCE.md).
See [README.md](README.md) for capabilities and [TODO.md](TODO.md) for planned work.

Read the contracts for the paths you touch and respect their support and rejection criteria.

- For QBMM/EQMOM, consult the relevant parts of the [kernel](docs/architecture/qbmm_kernel.md),
  [transport and coupling](docs/architecture/qbmm_transport_and_coupling.md),
  [restart and reporting](docs/architecture/qbmm_restart_and_reporting.md),
  [bubble model](docs/modeling/qbmm_reacting_bubbles.md), and
  [qualification](docs/verification/qbmm_qualification.md) contracts.
- For planar ALE, check the [free-surface volume budget](docs/modeling/planar_free_surface_volume_budget.md).
- For coupled advancement, check [ownership and rollback](docs/architecture/multiphysics_solver_coupler.md).

## Implementation

- Follow [component boundaries](MAINTENANCE.md#repository-map-and-dependency-direction)
  and `.clang-format`. Keep production FVM independent of equations and solvers.
  Use [CMake helpers](cmake/README.md) and register sources in the owning target.
- Preserve `.hh` declarations and short queries, `.ipp` inline and caller-dependent
  definitions, and compiled `.tcc`/`.cc` providers for supported instantiations.
- Preserve native `MeshHandle` and `FieldStored` identity, owned and ghost maps,
  local and global indices, canonical faces, and owner-oriented flux signs.
  Keep collective order and failure handling consistent even on empty ranks.
  Respect geometry epochs, execution leases, and numeric cache invalidation.
- Preserve conservation, units, boundedness, and acceptance gates. Never mask
  defects with clipping or looser tolerances. ALE transport uses mesh-relative
  flux and old/new volumes. Pressure and continuity use absolute flux.
  Keep physical inventories separate from numerical volume corrections.
- `MultiphysicsSolverCoupler` owns optional physics and shares ownership of the
  solver, which owns core equations and fields. Accept or roll back geometry,
  fields, time, histories, and model ledgers atomically. Publish only accepted states.

## Focused verification

Reuse a compatible [build tree](MAINTENANCE.md#configure-and-build). Check
`CMakePresets.json` and `CMakeCache.txt` before reconfiguring. Select targets
and [tests](MAINTENANCE.md#test-strategy) from the component's `unitTests/CMakeLists.txt`.

- Add regression coverage for behavior changes. Run focused Debug serial tests
  first, then affected MPI and integration tests. During debugging, build one
  target and run the narrowest case in serial or on two ranks with a 60-second timeout.
- Use registered `simplefluid_add_mpi_test` cases. Verify actual rank counts and
  report skips and omissions, including those from `SIMPLEFLUID_MAX_TEST_PROCS`.
  Treat pre-main PMIx or socket restrictions as launcher failures. Retry with
  host socket permissions or report the restriction.
- For shared-library, visibility, explicit-instantiation, or toolchain changes,
  run applicable [ABI checks](docs/guides/trilinos_backend.md), including
  `simplefluid_elf_export_boundary` on supported ELF builds.
- OpenFOAM launchers must source `verification/environments.sh` and use
  `export_build_env`, `simplefluid_build_target`, and `simplefluid_executable`.

Before changing a shared operator to fix a test, check whether the test expects rejection.
If functional and numerical checks pass but a fixed budget or ELF export
ceiling fails, **stop after at most two focused optimization attempts**.
Report exact `used`, `request`, and `limit` values or measured and allowed symbol counts.
Ask whether to adjust the gate or pursue a separate structural refactor.

## Handoff

Update [public contracts](MAINTENANCE.md#documentation-ownership) when behavior
changes. Follow the [commit workflow](MAINTENANCE.md#commit-messages) when drafting
messages or preparing authorized commits.

Inspect the diff, run `git diff --check` and `git status --short`, and report
changes, commands, results, and limitations. For numerical or performance work,
compare matched cases and record provenance, accuracy, and conservation.
Distinguish fresh results from historical evidence, hosted CI, and physical validation.
