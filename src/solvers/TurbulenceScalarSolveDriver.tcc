/** @file TurbulenceScalarSolveDriver.tcc
 * @brief Template implementation for turbulence scalar solves and diagnostics.
 */
#include "solvers/TurbulenceScalarSolveDriver.hh"

#include "FVM/TransportSystemFactory.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/EquationValidation.hh"

#include <cmath>
#include <utility>
#include <vector>

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
TurbulenceScalarSolveDriver<Pack, MeshType>::TurbulenceScalarSolveDriver(SP<const mesh_type> mesh)
    : d_mesh(EquationValidation::require_non_null_mesh(std::move(mesh), "TurbulenceScalarSolveDriver")),
      d_transport_geometry_cache(*d_mesh), d_candidate(d_mesh, "turbulence_scalar_candidate", false)
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
LinearSolveStatistics TurbulenceScalarSolveDriver<Pack, MeshType>::advance(
    const equation_type& equation, const field_type& old_state, const face_field_type& face_fluxes,
    scalar_type time_step, const field_type& effective_diffusivity, field_type& state,
    const scalar_provider_type& explicit_source, const scalar_provider_type& implicit_sink,
    scalar_type positive_floor, FVM::NonOrthogonalTreatment treatment, const LinearSolverOptions& linear_options,
    const boundary_overrides_type* boundary_overrides,
    FVM::FaceCoefficientInterpolation coefficient_interpolation) const
{
    collective_detail::collective_local_validation(*equation.d_mesh, "Turbulence scalar driver mesh", [&]
    {
        if (d_mesh.get() != equation.d_mesh.get())
            throw std::invalid_argument("Turbulence scalar equation and driver must share the same mesh.");
    });
    auto step = equation.close({old_state, face_fluxes, time_step, effective_diffusivity, explicit_source,
        implicit_sink, positive_floor, treatment, boundary_overrides, coefficient_interpolation}, &state);

    const bool requires_non_orthogonal_graph = treatment != FVM::NonOrthogonalTreatment::Explicit;
    if (requires_non_orthogonal_graph && !d_cached_graph_supports_non_orthogonal_correction)
    {
        d_cached_transport_matrix = Teuchos::null;
    }

    auto system = [&]
    {
        try
        {
            return FVM::TransportSystemFactory<Pack, mesh_type>::assemble(
                std::move(step.terms), std::move(step.boundary), step.options,
                {.cached_matrix = d_cached_transport_matrix, .geometry_cache = &d_transport_geometry_cache});
        }
        catch (...)
        {
            d_cached_transport_matrix = Teuchos::null;
            d_cached_graph_supports_non_orthogonal_correction = false;
            d_linear_solver.notify_operator_values_changed();
            throw;
        }
    }();
    d_cached_transport_matrix = system.matrix;
    if (requires_non_orthogonal_graph && step.all_diffusivities_positive)
    {
        d_cached_graph_supports_non_orthogonal_correction = true;
    }

    d_candidate.owned_data().update(scalar_type{1}, old_state.owned_data(), scalar_type{0});
    d_linear_solver.notify_operator_values_changed();
    Teuchos::RCP<const typename Pack::matrix_type> matrix = system.matrix;
    const auto statistics = d_linear_solver.solve_with_statistics(
        matrix, *system.rhs, d_candidate.owned_data(), linear_options);
    const auto clipping = equation.validate_and_floor(d_candidate, statistics.converged,
        positive_floor, d_transport_geometry_cache.assembly_geometry().volumes);
    d_mesh->sync_periodic_boundaries(d_candidate);
    state.owned_data().update(scalar_type{1}, d_candidate.owned_data(), scalar_type{0});
    state.overlap_data().update(scalar_type{1}, d_candidate.overlap_data(), scalar_type{0});
    equation.d_clipping = clipping;
    return statistics;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceScalarSolveDriver<Pack, MeshType>::evaluate_diagnostics(
    const equation_type& equation, const field_type& values, const face_field_type& face_fluxes,
    const field_type& effective_diffusivity, const scalar_provider_type& explicit_source,
    const scalar_provider_type& implicit_sink, scalar_type positive_floor, FVM::NonOrthogonalTreatment treatment,
    const boundary_overrides_type* boundary_overrides, FVM::FaceCoefficientInterpolation coefficient_interpolation,
    bool include_cells) -> TurbulenceScalarDiagnostics<scalar_type>
{
    auto step = equation.close({values, face_fluxes, scalar_type{1}, effective_diffusivity, explicit_source,
        implicit_sink, positive_floor, treatment, boundary_overrides, coefficient_interpolation,
        FVM::AssemblyMode::Steady});
    const auto fixed_cell_value = step.terms.constraints.fixed_cell_value;
    const auto& mesh = *equation.d_mesh;
    const FVM::TransportGeometryCache<mesh_type> scratch_geometry(mesh);
    const auto system = FVM::TransportSystemFactory<Pack, mesh_type>::assemble(
        std::move(step.terms), std::move(step.boundary), step.options, {.geometry_cache = &scratch_geometry});

    const auto& geometry = scratch_geometry.assembly_geometry();
    const std::vector<scalar_type> volumes(geometry.volumes.begin(), geometry.volumes.end());
    std::vector<unsigned char> excluded(volumes.size()), included(volumes.size());
    std::vector<scalar_type> mismatch(volumes.size()), constraint_scale(volumes.size());
    const auto values_view = values.local_read_view();
    for (size_t i = 0; i < volumes.size(); ++i)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(i);
        const auto fixed = fixed_cell_value(cell_lid);
        excluded[i] = fixed.has_value();
        included[i] = !excluded[i];
        if (fixed)
        {
            // Wall constraints compare field values independently of the PDE rows.
            const auto value = values_view(cell_lid, 0);
            mismatch[i] = (value - *fixed) * volumes[i];
            constraint_scale[i] = (std::abs(value) + std::abs(*fixed)) * volumes[i];
        }
    }

    TurbulenceScalarDiagnostics<scalar_type> result;
    result.pde = FVM::steady_residual_report<Pack>(
        *system.matrix, *system.rhs, values.owned_data(), volumes, excluded, include_cells);
    result.constraints = FVM::integrated_residual_report<scalar_type>(mismatch,
        constraint_scale, volumes, *mesh.owned_cell_map()->getComm(), include_cells, included);
    return result;
}

} // namespace SimpleFluid
