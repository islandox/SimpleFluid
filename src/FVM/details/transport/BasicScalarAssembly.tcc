/** @file BasicScalarAssembly.tcc
 * @brief Assemble basic and non-orthogonally corrected scalar transport.
 */
#include "FVM/FieldViewAccess.hh"
#include "FVM/TransportSystem.hh"
#include "FVM/details/FieldStoredTransportSystem.hh"
#include "FVM/details/TransportAssemblyGeometry.hh"

#include <Teuchos_RCP.hpp>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace SimpleFluid::FVM::detail
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL TransportSystem<Pack> assemble_stored_scalar(ScalarTerms<Pack, MeshType> terms,
    ScalarTransportBoundary<Pack> boundary, ScalarAssemblyOptions<Pack, MeshType>,
    ScalarAssemblyContext<Pack, MeshType> resources)
{
    const auto& old_values = terms.history.old_values;
    const auto& face_fluxes = terms.face_fluxes;
    const auto time_step = terms.history.time_step;
    auto cached_matrix = std::move(resources.cached_matrix);
    auto boundary_value = std::move(boundary.value);
    auto boundary_condition = std::move(boundary.condition);
    auto& boundary_type = boundary_condition;
    const auto diffusivity = terms.coefficients.diffusivity;
    auto source = std::move(terms.source);

    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;

    const auto& mesh = old_values.mesh();
    const auto execution = acquire_mesh_execution(mesh);
    const auto validation_state = reduce_transport_validation_state(
        mesh, std::array<int, 3>{old_values.mesh_ptr().get() != face_fluxes.mesh_ptr().get() ? 1 : 0,
                  !std::isfinite(time_step) || time_step <= scalar_type{} ? 1 : 0,
                  !std::isfinite(diffusivity) || diffusivity < scalar_type{} ? 1 : 0});
    if (validation_state[0] != 0)
    {
        throw std::invalid_argument("transport_system requires fields on the same mesh.");
    }
    if (validation_state[1] != 0)
    {
        throw std::invalid_argument("transport_system requires a finite positive time step.");
    }
    if (validation_state[2] != 0)
    {
        throw std::invalid_argument("transport_system requires finite non-negative diffusivity.");
    }

    auto rhs = Teuchos::rcp(new typename Pack::vector_type(mesh.owned_cell_map(), true));
    const auto boundary_locations = boundary_face_locations(mesh);
    FlatMatrixRow<local_ordinal_type, scalar_type> row_values(mesh.num_local_cells(), 32);
    std::vector<StoredTransportMatrixRow<Pack>> rows;
    rows.reserve(mesh.num_owned_cells());

    TransportAssemblyGeometry<MeshType> local_assembly_geometry;
    const auto& assembly_geometry = select_transport_assembly_geometry(mesh, local_assembly_geometry);
    visit_transport_assembly_rows(mesh, assembly_geometry,
        [&](local_ordinal_type cell_lid, auto cell_volume, const auto& visit_faces)
        {
            const auto volume = static_cast<scalar_type>(cell_volume);
            const auto transient = volume / time_step;
            auto rhs_value = transient * old_values.local_value(cell_lid) + volume * source(cell_lid);
            row_values.clear();
            add_matrix_entry(row_values, cell_lid, transient);

            visit_faces(
                [&](const auto& face, const auto& metrics)
                {
                    const auto face_lid = face.face_lid;
                    using face_type = std::remove_cvref_t<decltype(face)>;
                    constexpr auto is_interior = face_type::interior;
                    local_ordinal_type other{};
                    if constexpr (is_interior)
                    {
                        other = face.other;
                        row_values.ensure(other);
                    }

                    const auto owner_flux = face_fluxes.local_value(face_lid);
                    const auto outward_flux = face_type::owned_orientation ? owner_flux : -owner_flux;
                    if (outward_flux >= scalar_type{})
                    {
                        add_matrix_entry(row_values, cell_lid, outward_flux);
                    }
                    else if constexpr (is_interior)
                    {
                        add_matrix_entry(row_values, other, outward_flux);
                    }
                    else if constexpr (face_type::boundary)
                    {
                        const auto index = packed_face_local_id(mesh, face_lid);
                        if (index < boundary_locations.size() && boundary_locations[index].active)
                        {
                            const auto location = boundary_locations[index];
                            rhs_value -= outward_flux * boundary_value(location.batch_id, location.in_batch_id);
                        }
                    }

                    if constexpr (is_interior)
                    {
                        if (diffusivity > scalar_type{})
                        {
                            const auto coefficient =
                                interior_diffusion_coefficient(metrics, face_lid, cell_lid, other, diffusivity);
                            add_matrix_entry(row_values, cell_lid, coefficient);
                            add_matrix_entry(row_values, other, -coefficient);
                        }
                    }
                    if constexpr (!face_type::boundary)
                    {
                        return;
                    }
                    const auto index = packed_face_local_id(mesh, face_lid);
                    if (index >= boundary_locations.size() || !boundary_locations[index].active)
                    {
                        return;
                    }
                    const auto location = boundary_locations[index];
                    const auto condition = boundary_type(location.batch_id, location.in_batch_id);
                    const auto value = boundary_value(location.batch_id, location.in_batch_id);
                    if (condition.type == BoundaryConditionType::Dirichlet)
                    {
                        const auto coefficient =
                            boundary_diffusion_coefficient(metrics, face_lid, cell_lid, diffusivity);
                        add_matrix_entry(row_values, cell_lid, coefficient);
                        rhs_value += coefficient * value;
                    }
                    else if (condition.type == BoundaryConditionType::Neumann)
                    {
                        rhs_value +=
                            diffusivity * condition.value * static_cast<scalar_type>(metrics.face_area(face_lid));
                    }
                    else if (condition.type == BoundaryConditionType::Robin)
                    {
                        throw std::runtime_error("transport_system does not implement Robin boundaries.");
                    }
                });

            rows.push_back(capture_transport_row<Pack>(row_values));
            rhs->replaceLocalValue(cell_lid, rhs_value);
        });

    const auto prepared = prepare_stored_transport_matrix<Pack>(mesh, std::move(cached_matrix), 12, rows);
    const auto& matrix = prepared.matrix;
    for (size_t row = 0; row < rows.size(); ++row)
    {
        add_stored_transport_values<Pack>(prepared, static_cast<local_ordinal_type>(row), rows[row]);
    }
    complete_stored_transport_matrix(prepared);
    return {matrix, rhs};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL TransportSystem<Pack> assemble_stored_corrected_scalar(ScalarTerms<Pack, MeshType> terms,
    ScalarTransportBoundary<Pack> boundary, ScalarAssemblyOptions<Pack, MeshType> options,
    ScalarAssemblyContext<Pack, MeshType> resources)
{
    const auto& old_values = terms.history.old_values;
    const auto& face_fluxes = terms.face_fluxes;
    const auto time_step = terms.history.time_step;
    auto cached_matrix = std::move(resources.cached_matrix);
    const auto* geometry_cache = resources.geometry_cache;
    auto boundary_value = std::move(boundary.value);
    auto boundary_condition = std::move(boundary.condition);
    const auto diffusivity = terms.coefficients.diffusivity;
    auto source = std::move(terms.source);
    const auto treatment = (*options.correction).treatment;
    const auto* correction_field = (*options.correction).lagged_field;

    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;

    const auto& mesh = old_values.mesh();
    const auto execution = acquire_mesh_execution(mesh);
    const auto weights = validate_stored_non_orthogonal_selection<Pack>(
        mesh, treatment, correction_field, "non_orthogonal_transport_system");
    int invalid_geometry_cache = 0;
    if (geometry_cache != nullptr)
    {
        try
        {
            geometry_cache->require_mesh(mesh);
        }
        catch (const std::exception&)
        {
            invalid_geometry_cache = 1;
        }
    }
    const auto validation_state = reduce_transport_validation_state(
        mesh, std::array<int, 4>{old_values.mesh_ptr().get() != face_fluxes.mesh_ptr().get() ? 1 : 0,
                  !std::isfinite(time_step) || time_step <= scalar_type{} ? 1 : 0,
                  !std::isfinite(diffusivity) || diffusivity < scalar_type{} ? 1 : 0, invalid_geometry_cache});
    if (validation_state[0] != 0)
    {
        throw std::invalid_argument("non_orthogonal_transport_system requires fields on the same mesh.");
    }
    if (validation_state[1] != 0)
    {
        throw std::invalid_argument("non_orthogonal_transport_system requires a finite positive time step.");
    }
    if (validation_state[2] != 0)
    {
        throw std::invalid_argument("non_orthogonal_transport_system requires finite non-negative diffusivity.");
    }
    if (validation_state[3] != 0)
    {
        throw std::invalid_argument("non_orthogonal_transport_system received a geometry cache on the wrong mesh.");
    }

    std::vector<AffineLeastSquaresGradientStencil<MeshType>> gradient_stencils;
    std::vector<BoundaryFaceLocation<MeshType>> local_locations;
    const std::vector<BoundaryFaceLocation<MeshType>>* locations{};
    select_stored_scalar_affine_geometry(
        mesh, boundary_condition, boundary_value, geometry_cache, gradient_stencils, local_locations, locations);

    std::unique_ptr<VectorCellFieldStored<Pack, MeshType>> partition_gradients;
    if (weights.implicit > scalar_type{})
    {
        partition_gradients = std::make_unique<VectorCellFieldStored<Pack, MeshType>>(
            old_values.mesh_ptr(), "stored_partition_scalar_non_orthogonal_gradient");
        const auto& lagged_field = correction_field == nullptr ? old_values : *correction_field;
        evaluate_stored_scalar_gradients(lagged_field, gradient_stencils, *partition_gradients);
    }

    auto rhs = Teuchos::rcp(new typename Pack::vector_type(mesh.owned_cell_map(), true));
    FlatMatrixRow<local_ordinal_type, scalar_type> row_values(mesh.num_local_cells(), 64);
    std::vector<StoredTransportMatrixRow<Pack>> rows;
    rows.reserve(mesh.num_owned_cells());

    TransportAssemblyGeometry<MeshType> local_assembly_geometry;
    const auto& assembly_geometry = select_transport_assembly_geometry(mesh, local_assembly_geometry, geometry_cache);
    visit_transport_assembly_rows(mesh, assembly_geometry,
        [&](local_ordinal_type cell_lid, auto cell_volume, const auto& visit_faces)
        {
            const auto volume = static_cast<scalar_type>(cell_volume);
            const auto transient = volume / time_step;
            auto rhs_value = transient * old_values.local_value(cell_lid) + volume * source(cell_lid);
            row_values.clear();
            add_matrix_entry(row_values, cell_lid, transient);

            auto add_non_orthogonal_stencil = [&](local_ordinal_type gradient_cell_lid, scalar_type gradient_weight,
                                                  const typename MeshType::Vec3& tangential_area)
            {
                if (weights.implicit == scalar_type{} || gradient_weight == scalar_type{} ||
                    !mesh.is_owned_cell(gradient_cell_lid) ||
                    static_cast<size_t>(gradient_cell_lid) >= gradient_stencils.size())
                {
                    return;
                }
                const auto scale = -weights.implicit * diffusivity * gradient_weight;
                const auto& stencil = gradient_stencils[static_cast<size_t>(gradient_cell_lid)];
                rhs_value -= scale * stencil.constant.dot(tangential_area);
                for (const auto& entry : stencil.entries)
                {
                    add_matrix_entry(row_values, entry.cell_lid, scale * entry.coefficient.dot(tangential_area));
                }
                // Unfolded Dirichlet-like boundary terms act on differences
                // relative to the owning cell's value: the owning column
                // carries the negated term basis and the prescribed values
                // move to the right-hand side.
                for (const auto& term : stencil.boundary_terms)
                {
                    add_matrix_entry(row_values, gradient_cell_lid, -(scale * term.basis.dot(tangential_area)));
                    rhs_value -= scale * term.basis.dot(tangential_area) * term.value;
                }
            };

            visit_faces(
                [&](const auto& face, const auto& metrics)
                {
                    const auto face_lid = face.face_lid;
                    using face_type = std::remove_cvref_t<decltype(face)>;
                    constexpr auto is_interior = face_type::interior;
                    local_ordinal_type other{};
                    if constexpr (is_interior)
                    {
                        other = face.other;
                        row_values.ensure(other);
                    }

                    const auto owner_flux = face_fluxes.local_value(face_lid);
                    const auto outward_flux = face_type::owned_orientation ? owner_flux : -owner_flux;
                    if (outward_flux >= scalar_type{})
                    {
                        add_matrix_entry(row_values, cell_lid, outward_flux);
                    }
                    else if constexpr (is_interior)
                    {
                        add_matrix_entry(row_values, other, outward_flux);
                    }
                    else if constexpr (face_type::boundary)
                    {
                        const auto index = packed_face_local_id(mesh, face_lid);
                        if (index < locations->size() && (*locations)[index].active)
                        {
                            const auto location = (*locations)[index];
                            rhs_value -= outward_flux * boundary_value(location.batch_id, location.in_batch_id);
                        }
                    }

                    if (diffusivity <= scalar_type{})
                    {
                        return;
                    }
                    if constexpr (is_interior)
                    {
                        const auto coefficient =
                            interior_diffusion_coefficient(metrics, face_lid, cell_lid, other, diffusivity);
                        add_matrix_entry(row_values, cell_lid, coefficient);
                        add_matrix_entry(row_values, other, -coefficient);
                        const auto tangential_area =
                            non_orthogonal_area_vector(metrics.face_area_vector_outward(face_lid, cell_lid),
                                metrics.cell_center_vector(face_lid, cell_lid));
                        if (mesh.is_owned_cell(other) && static_cast<size_t>(other) < gradient_stencils.size())
                        {
                            add_non_orthogonal_stencil(cell_lid, scalar_type{0.5}, tangential_area);
                            add_non_orthogonal_stencil(other, scalar_type{0.5}, tangential_area);
                        }
                        else if (weights.implicit > scalar_type{})
                        {
                            add_non_orthogonal_stencil(cell_lid, scalar_type{0.5}, tangential_area);
                            if (partition_gradients == nullptr)
                            {
                                throw std::logic_error("Partition-face implicit scalar reconstruction requires "
                                                       "synchronized remote gradients.");
                            }
                            rhs_value += weights.implicit * diffusivity * scalar_type{0.5} *
                                         partition_gradients->local_value(other).dot(tangential_area);
                        }
                        return;
                    }

                    if constexpr (!face_type::boundary)
                    {
                        return;
                    }
                    const auto index = packed_face_local_id(mesh, face_lid);
                    if (index >= locations->size() || !(*locations)[index].active)
                    {
                        return;
                    }
                    const auto location = (*locations)[index];
                    const auto condition = boundary_condition(location.batch_id, location.in_batch_id);
                    if (condition.type == BoundaryConditionType::Dirichlet)
                    {
                        const auto coefficient =
                            boundary_diffusion_coefficient(metrics, face_lid, cell_lid, diffusivity);
                        add_matrix_entry(row_values, cell_lid, coefficient);
                        rhs_value += coefficient * boundary_value(location.batch_id, location.in_batch_id);
                        const auto tangential_area =
                            non_orthogonal_area_vector(metrics.face_area_vector_outward(face_lid, cell_lid),
                                metrics.face_centroid(face_lid) - metrics.cell_centroid(cell_lid));
                        add_non_orthogonal_stencil(cell_lid, scalar_type{1}, tangential_area);
                    }
                    else if (condition.type == BoundaryConditionType::Neumann)
                    {
                        rhs_value +=
                            diffusivity * condition.value * static_cast<scalar_type>(metrics.face_area(face_lid));
                    }
                    else if (condition.type == BoundaryConditionType::Robin)
                    {
                        throw std::runtime_error(
                            "non_orthogonal_transport_system does not implement Robin boundaries.");
                    }
                });

            rows.push_back(capture_transport_row<Pack>(row_values));
            rhs->replaceLocalValue(cell_lid, rhs_value);
        });

    if (correction_field != nullptr && weights.explicit_ > scalar_type{})
    {
        add_stored_scalar_explicit_non_orthogonal_correction<Pack>(*correction_field, diffusivity, boundary_condition,
            *rhs, weights.explicit_, gradient_stencils, *locations, assembly_geometry);
    }

    const auto prepared = prepare_stored_transport_matrix<Pack>(mesh, std::move(cached_matrix), 32, rows);
    const auto& matrix = prepared.matrix;
    for (size_t row = 0; row < rows.size(); ++row)
    {
        add_stored_transport_values<Pack>(prepared, static_cast<local_ordinal_type>(row), rows[row]);
    }
    complete_stored_transport_matrix(prepared);
    return {matrix, rhs};
}

} // namespace SimpleFluid::FVM::detail
