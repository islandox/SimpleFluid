/** @file MultiColumnAssembly.tcc
 * @brief Coordinate weighted assembly and RHS refresh under one mesh execution lease.
 */
#include "FVM/details/transport/MultiColumnAssembly.hh"

#include <string>
#include <utility>
#include <vector>

namespace SimpleFluid::FVM::detail
{

// Provider entry point. The execution lease covers preflight, callback snapshots, all views and final reduction.
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL MultiColumnTransportSystem<Pack> assemble_stored_multi_column_weighted(
    MultiColumnWeightedScalarTerms<Pack, MeshType> terms, MultiColumnWeightedScalarBoundary<Pack, MeshType> boundary,
    WeightedScalarAssemblyOptions<Pack, MeshType> options, MultiColumnWeightedScalarContext<Pack, MeshType> resources,
    bool rhs_only)
{
    const auto& mesh = terms.face_fluxes.mesh();
    const auto execution = acquire_mesh_execution(mesh);
    const auto num_columns = terms.columns.size();
    validate_multi_column_count(mesh, num_columns);
    const std::string prefix =
        rhs_only ? "multi_column_weighted_transport_rhs_refresh" : "multi_column_weighted_transport_system";
    const auto policy = validate_multi_column_policy(terms, options, resources, rhs_only, prefix);
    const auto coefficients =
        prepare_multi_column_coefficients(terms, boundary, options, resources, policy.incompatible_fields, prefix);
    const auto cells = sample_multi_column_cells(terms, prefix);

    const auto* geometry_cache = resources.geometry_cache;
    std::vector<BoundaryFaceLocation<MeshType>> local_locations;
    const std::vector<BoundaryFaceLocation<MeshType>>* locations{};
    if (geometry_cache != nullptr)
    {
        locations = &geometry_cache->boundary_locations();
    }
    else
    {
        local_locations = boundary_face_locations(mesh);
        locations = &local_locations;
    }
    MultiColumnBoundarySamples<typename Pack::scalar_type> samples(num_columns, locations->size());
    TransportAssemblyGeometry<MeshType> local_assembly_geometry;
    const auto& assembly_geometry = select_transport_assembly_geometry(mesh, local_assembly_geometry, geometry_cache);
    sample_multi_column_boundaries(terms, boundary, *locations, assembly_geometry, prefix, samples);

    MultiColumnReconstruction<Pack, MeshType> reconstruction;
    reconstruction.prepare_stencils(mesh, options, geometry_cache, assembly_geometry, local_locations, locations,
        samples, policy.weights, coefficients.has_nonzero_diffusivity, rhs_only, prefix);
    reconstruction.prepare_gradients(terms, options, policy.weights, prefix);
    MultiColumnWeightedTransportRhs<Pack, MeshType> rhs;
    rhs.initialize(mesh, num_columns, std::move(resources.cached_rhs));
    const MultiColumnViews<Pack, MeshType> views(
        terms, cells, samples, *locations, assembly_geometry, reconstruction, rhs);
    const MultiColumnRows<Pack, MeshType> rows{terms, boundary, options, resources.ale, policy, coefficients, cells,
        samples, assembly_geometry, *locations, reconstruction, views, rhs};
    MultiColumnTransportTimings timings;
    auto matrix = resources.cached_matrix;
    if (rhs_only)
        rows.refresh_rhs(timings);
    else
        matrix = rows.assemble(std::move(resources.cached_matrix), resources.symbolic_plan, timings);
    rows.add_explicit_correction(timings);
    auto active_columns = rhs.finalize_active_columns(mesh);
    return {matrix, rhs.values, std::move(active_columns), timings};
}

} // namespace SimpleFluid::FVM::detail
