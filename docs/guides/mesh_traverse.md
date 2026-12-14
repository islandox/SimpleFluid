# Batched Mesh Traversal

A [MeshTraversePlan](../../src/geometry/MeshTraverse.hh) borrows a mesh and
caches cell and face selections for a fixed topology. Keep the mesh alive
through the plan and the plan alive through every execution scope. Acquire
a fresh execution after geometry motion. Invalidate the plan before an
in-place topology edit and rebuild it after changing topology, periodic
pairings, partitioning or local ordering.

## Execution and providers

`plan.acquire()` holds a synchronous geometry lease. Use `cells()` and
`faces()` to select batches and `apply()` to visit the entities. Select
`MeshTraverseEntities::AllWithCellFaces` when a cell callback also needs
`cell_faces()`. Traversal leaves ghost synchronization to the caller.

The [mesh provider](../../src/geometry/explicit_instantiation/MeshTraverse.cc)
instantiates plans for the default native handle, solid subdomains,
native mesh families and the listed partitioned wrappers. Its two direct
implementation includes supply plan construction and the structured
and layered layout queries. A custom wrapper needs these layout methods
for its own mesh/backend pair. The
[reference wrapper provider](../../src/FVM/unitTests/transport_providers/ReferenceGeometry.cc)
shows both instantiations. Visitor definitions stay visible through
the owning header.

The [handle provider](../../src/geometry/explicit_instantiation/MeshHandle.cc)
compiles native construction, structured distribution and VTU export.
Borrowed topology and geometry views keep their inline definitions at the
ends of their respective headers.

## Traversal Mechanisms

- **Structured Region Caching:** For regions with structured geometry, the framework caches metadata including origin, extents, strides, and cell counts. Traversals utilize direct quotient-remainder arithmetic, avoiding full topological lookups.
- **Irregular/Explicit Mapping:** Partial or irregular region mappings utilize a cached, sorted indexer. Lookup of faces and cells is performed via binary search over pre-indexed native entity lists, ensuring $O(\log R)$ scaling independent of total interface complexity.
- **No Global Indexing:** The framework deliberately avoids constructing global face-to-native arrays. All indexing operations are local to the region and the canonical entity metadata, minimizing the memory footprint.

## Composite execution view

The following operations belong to `MultiRegionMesh::ExecutionView`.

- **`visit_regions()`:** Dispatches visitor kernels once per region, providing access to raw constituent coordinates and canonical offsets.
- **`visit_region_geometry()`:** Applies composite affine transformations and resolves incident periodic images.
- **`resolve_face()`:** Resolves a canonical face ID to its constituent native metrics in a single decode, providing a snapshot that remains valid for the duration of the traversal kernel.

## Integration Principles

- **No Implicit Publication:** Scalar/vector gradient and transport kernels use bulk views acquired through the execution boundary. Output publishing requires explicit kernel-level publication to ensure conservation properties.
- **Lease-Based Traversal:** Execution views acquire read leases on the composite and its constituents, rejecting geometry motion or topological mutations until the traversal completes.
- **Memory Efficiency:** Metadata and traversal caches are optimized for rank-local storage. No supplemental persistent connectivity tables are stored outside the provider's native records.

For implementation examples, see the verification test suite in `testRegionExecution` and `testRegionInterfaceIndex`.
