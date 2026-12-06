# SimpleFluid

SimpleFluid is a C++23 finite-volume CFD library built on [Trilinos](https://trilinos.github.io) for distributed-memory, GPU-portable parallelism, focused on incompressible Boussinesq natural convection, planar ALE free-surface motion, and conservative low-Mach reacting-flow applications.

## Project Overview

SimpleFluid provides:
- Native `MeshHandle`/`FieldStored` infrastructure with runtime-switchable mesh types (Cartesian, Cylindrical, Unstructured, Semi-structured XY×Z, and compact `MultiRegionMesh` composites).
- High-performance finite-volume operators for scalar, vector, and tensor fields, plus conservative `MeshToMeshTransfer`.
- Robust pressure–velocity coupling (`SIMPLE`/`PISO`/`PIMPLE`, block-Krylov Schur solvers, and optional NOX/Thyra `coupledNonlinear` solves).
- Advanced physics closure support: two-equation RANS turbulence (including SST-SAS), reacting-flow species transport, QBMM/EQMOM bubble populations, Boussinesq and conservative low-Mach thermal modeling, and constrained planar ALE.

## Documentation

The moment-method sources and tests live in `src/MoM`, with quadrature and
inversion under `src/MoM/quadratures`. Downstream CMake targets can link
`SimpleFluid::MoM` through the shared solver library. See the
[QBMM/EQMOM kernel contract](docs/architecture/qbmm_kernel.md).

For deep-dive architectural and modeling details, refer to the documentation:

| Category | Description |
| --- | --- |
| [Architecture](docs/architecture/) | API contracts, solver couplings, QBMM/EQMOM contracts, and system design |
| [Modeling](docs/modeling/) | Physical assumptions, reacting gas sources, planar ALE budgets, and constitutive closures |
| [Guides](docs/guides/) | Implementation guides, mesh traversal, parallel distribution, and performance contracts |
| [Verification](docs/verification/) | Numerical qualification gates, scaling protocols, and convergence contracts |

## Governing Equations

The default flow path solves the incompressible Navier–Stokes equations with the Boussinesq approximation:

$$
\frac{\partial \mathbf{u}}{\partial t} + \nabla\cdot(\mathbf{u}\mathbf{u}) = -\nabla p + \nu\nabla^2\mathbf{u} + \rho\beta g(T - T_{\mathrm{ref}})
$$
$$
\nabla\cdot\mathbf{u} = 0
$$
$$
\frac{\partial T}{\partial t} + \nabla\cdot(\mathbf{u}T) = \alpha\nabla^2 T
$$

## Quick Start

### Build
SimpleFluid uses CMake presets for simplified configuration:

```bash
# Configure (using provided GCC preset)
cmake --preset GCC-ninja-multi

# Build (Release mode)
cmake --build --preset GCC-Release
```

Detailed build configuration, optional dependencies (such as IF97 and NOX), and preset overrides are documented in [`cmake/README.md`](cmake/README.md).

Use `SimpleFluid::Materials` for the C material interface and its lightweight
C++ adapter. Use `SimpleFluid::MaterialEOS` for compiled species state and
thermophysical laws. The optional IF97 field adapter is declared in
`equations/IF97Material.hh`.

### Run Tests
```bash
ctest --preset GCC-Debug
```

## License
This project is distributed under the MIT License.

## Maintenance
Maintainers and contributors must follow the [Maintainer Guide](MAINTENANCE.md) for review discipline, commit style, and ABI boundaries. See [TODO.md](TODO.md) for active priorities and [verification/openfoam/README.md](verification/openfoam/README.md) for external comparison workflows.
