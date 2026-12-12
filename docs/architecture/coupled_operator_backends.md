# Coupled Operator Backend Contract

## Operator Backend Architecture

`CoupledPressureVelocitySolver` assembles three momentum rows and one
continuity row per owned cell. The coupled unknowns are the three velocity
components and normalized pressure `q = p / reference_density`. Public
pressure fields and Dirichlet values use Pa. Neumann data use Pa/m.

`CoupledPressureVelocitySystem::linear_operator` supplies the action for
Belos and for the true residual. With `Assembled`, it aliases the coupled
CRS matrix and `overlap_map` is the matrix column map. With `BlockComposite`,
`matrix` and `overlap_map` are null. The block operator delegates halo
communication to its scalar matrices. Both representations use the same
momentum, gradient, divergence and pressure stabilization blocks.

The [solver provider](../../src/solvers/explicit_instantiation/CoupledPressureVelocitySolver.cc)
includes each implementation fragment directly and instantiates the solver
for `DefaultTpetraTypes` with `MeshHandle`. Each fragment includes its own
declarations and dependencies for standalone compilation. The entry points in
`MomentumAssembly.tcc` call `prepare_numeric_generation` in `SolverCache.tcc`
to check assembly purpose and generation ownership collectively before
updating momentum.
`BlockAssembly.tcc` holds the prepared matrices for one call and reuses a
single row buffer across owned cells. A coefficient mask distinguishes
a structural zero from a column absent from the graph.

## Algebraic and Boundary Constraints

An explicit `VolumeContinuityTarget` selects distance weights for the
interior gradient and divergence even when the target is zero. The legacy
overload without a target retains arithmetic interpolation for these two
blocks. Interior projected gradient interpolation always uses face
distances. Stabilization uses the same least-squares or Gauss-linear
reconstruction as the face fluxes. Its affine term enters the RHS.

A pressure-Dirichlet outlet with adjustable flux fixes the pressure level.
A prescribed outlet flux contributes to the continuity RHS while its
physical pressure still enters momentum. If no adjustable outlet exists,
the minimum global cell ID carries the zero-pressure gauge. An explicit
target then requires global agreement between the prescribed boundary flux
and the integrated target. The solve takes the negative sum of the
remaining continuity residuals to recover the omitted row's residual.

`ResidualOnly` retains the complete affine operator, gauge and RHS.
`LinearSolve` additionally assembles the Schur approximation
`C - sum_i D_i diag(A)^-1 G_i` from the current momentum matrix `A`,
gradient blocks `G_i`, divergence blocks `D_i` and stabilization `C`.

## Integration and Performance

The solver owns persistent caches. A numeric lease protects momentum while
a caller retains a coupled operator. Only collective agreement that the
previous generation has no external owner permits in-place refresh.
Clearing the solver cache leaves retained generations protected.

Ranks agree on pressure reconstruction reuse and geometry block reuse in
the same reduction. An empty rank can have valid gradient operators with
zero local stencils. When a pressure patch changes on one owner, every
rank enters the required matrix completion calls. Reusing geometry blocks
also requires a compatible graph, timestep, interpolation mode and fixed
flux values. Live boundary terms still update the RHS.

`SchurAssembly.tcc` uses distributed sparse products to import remote
rows beyond the immediate cell halo. `CachedProducts` retains scaled
gradients and products. It records contribution and diagonal slots after
matrix completion and reuses them only with matching source and destination
graphs, optimized storage and the same gauge. `StreamedProducts` releases
each product after accumulation and compresses duplicate entries before
diagonal regularization. Both policies regularize after all components
have contributed. The pressure preconditioner uses MueLu `RP` reuse to
refresh numerical state.

Storage counters use weak observers and count unique matrix view payloads.
They exclude maps, importers, allocator overhead and solver internals.
See the [coupled operator benchmarks](../benchmarks/coupled_operator/README.md)
and the [coupled nonlinear solver contract](coupled_nonlinear_solver.md).
