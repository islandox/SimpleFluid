/** @file VectorAssembly.tcc
 * @brief Assemble stored vector transport with velocity boundary conditions.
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
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace SimpleFluid::FVM::detail
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL VectorTransportSystem<Pack> assemble_stored_vector(VectorTerms<Pack, MeshType> terms,
    VelocityTransportBoundary<Pack> boundary, VectorAssemblyOptions<Pack, MeshType> options,
    VectorAssemblyContext<Pack, MeshType> resources)
{
    const auto& old_values = terms.history.old_values;
    const auto& face_fluxes = terms.face_fluxes;
    const auto time_step = terms.history.time_step;
    auto cached_matrix = std::move(resources.cached_matrix);
    const auto* geometry_cache = resources.geometry_cache;
    auto boundary_value = std::move(boundary.value);
    const auto diffusivity = terms.coefficients.diffusivity;
    auto source = std::move(terms.source);
    const auto treatment = (options.correction).treatment;
    const auto* correction_field = (options.correction).lagged_field;
    const auto* ale = resources.ale;
    auto boundary_diffusion = std::move(boundary.diffusion);

    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    constexpr size_t components = 3;

    const auto& mesh = old_values.mesh();
    const auto execution = acquire_mesh_execution(mesh);
    const std::array<int, 2> local_ale_state{ale == nullptr ? 0 : 1, ale == nullptr ? 0 : -1};
    const auto ale_state = reduce_transport_validation_state(mesh, local_ale_state);
    if (ale_state[0] != -ale_state[1])
    {
        throw std::invalid_argument(
            "non_orthogonal_transport_system requires every rank to select the same ALE state category.");
    }
    if (ale != nullptr)
    {
        ale->validate(mesh, static_cast<real_t>(time_step));
    }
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
        throw std::invalid_argument("non_orthogonal_transport_system requires fields on the same "
                                    "mesh.");
    }
    if (validation_state[1] != 0)
    {
        throw std::invalid_argument("non_orthogonal_transport_system requires a finite positive time step.");
    }
    if (validation_state[2] != 0)
    {
        throw std::invalid_argument("non_orthogonal_transport_system requires finite non-negative "
                                    "diffusivity.");
    }
    if (validation_state[3] != 0)
    {
        throw std::invalid_argument("non_orthogonal_transport_system received a geometry cache on the wrong mesh.");
    }

    std::vector<LeastSquaresGradientStencil<MeshType>> local_stencils;
    std::vector<BoundaryFaceLocation<MeshType>> local_locations;
    const std::vector<LeastSquaresGradientStencil<MeshType>>* stencils{};
    const std::vector<BoundaryFaceLocation<MeshType>>* locations{};
    select_stored_interior_geometry(mesh, geometry_cache, local_stencils, local_locations, stencils, locations);

    std::unique_ptr<TensorCellFieldStored<Pack, MeshType>> partition_gradients;
    if (weights.implicit > scalar_type{})
    {
        partition_gradients = std::make_unique<TensorCellFieldStored<Pack, MeshType>>(
            old_values.mesh_ptr(), "stored_partition_vector_non_orthogonal_gradient");
        const auto& lagged_field = correction_field == nullptr ? old_values : *correction_field;
        evaluate_stored_vector_gradients(lagged_field, *stencils, *partition_gradients);
    }

    auto rhs = Teuchos::rcp(new typename Pack::multi_vector_type(mesh.owned_cell_map(), components, true));
    FlatMatrixRow<local_ordinal_type, scalar_type> row_values(mesh.num_local_cells(), 64);
    std::vector<StoredTransportMatrixRow<Pack>> rows;
    rows.reserve(mesh.num_owned_cells());

    TransportAssemblyGeometry<MeshType> local_assembly_geometry;
    const auto& assembly_geometry = select_transport_assembly_geometry(mesh, local_assembly_geometry, geometry_cache);
    {
        const auto old_value_data = old_values.local_read_view();
        const auto face_flux_data = face_fluxes.local_read_view();
        using gradient_view_type = decltype(std::as_const(*partition_gradients).local_read_view());
        std::optional<gradient_view_type> partition_data;
        if (partition_gradients)
            partition_data.emplace(std::as_const(*partition_gradients).local_read_view());
        visit_transport_assembly_rows(mesh, assembly_geometry,
            [&](local_ordinal_type cell_lid, auto cell_volume, const auto& visit_faces)
            {
                const auto owned = static_cast<size_t>(cell_lid);
                const auto volume = static_cast<scalar_type>(cell_volume);
                const auto new_volume =
                    ale == nullptr ? volume : static_cast<scalar_type>(ale->new_cell_volumes()[owned]);
                const auto old_volume =
                    ale == nullptr ? volume : static_cast<scalar_type>(ale->old_cell_volumes()[owned]);
                const auto transient = new_volume / time_step;
                const auto old_transient = old_volume / time_step;
                const auto old_value = vector_view_value<Pack>(old_value_data, cell_lid);
                const auto source_value = source(cell_lid);
                row_values.clear();
                add_matrix_entry(row_values, cell_lid, transient);
                for (size_t component = 0; component < components; ++component)
                {
                    rhs->replaceLocalValue(cell_lid, component,
                        (ale == nullptr ? transient : old_transient) * old_value.component(component) +
                            new_volume * source_value.component(component));
                }

                auto add_non_orthogonal_stencil = [&](local_ordinal_type gradient_cell_lid, scalar_type gradient_weight,
                                                      const typename MeshType::Vec3& tangential_area)
                {
                    if (gradient_weight == scalar_type{} || !mesh.is_owned_cell(gradient_cell_lid) ||
                        static_cast<size_t>(gradient_cell_lid) >= stencils->size())
                    {
                        return;
                    }
                    const auto scale = -weights.implicit * diffusivity * gradient_weight;
                    for (const auto& entry : (*stencils)[static_cast<size_t>(gradient_cell_lid)])
                    {
                        add_matrix_entry(row_values, entry.cell_lid, scale * entry.coefficient.dot(tangential_area));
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

                        const auto owner_flux = face_flux_data(face_lid, 0);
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
                                const auto value = boundary_value(location.batch_id, location.in_batch_id);
                                for (size_t component = 0; component < components; ++component)
                                {
                                    rhs->sumIntoLocalValue(
                                        cell_lid, component, -outward_flux * value.component(component));
                                }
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
                            if (mesh.is_owned_cell(other) && static_cast<size_t>(other) < stencils->size())
                            {
                                add_non_orthogonal_stencil(cell_lid, scalar_type{0.5}, tangential_area);
                                add_non_orthogonal_stencil(other, scalar_type{0.5}, tangential_area);
                            }
                            else if (weights.implicit > scalar_type{})
                            {
                                add_non_orthogonal_stencil(cell_lid, scalar_type{0.5}, tangential_area);
                                if (partition_gradients == nullptr)
                                {
                                    throw std::logic_error("Partition-face implicit vector reconstruction "
                                                           "requires synchronized remote gradients.");
                                }
                                const auto remote_gradient = tensor_view_value<Pack>(*partition_data, other);
                                for (size_t component = 0; component < components; ++component)
                                {
                                    rhs->sumIntoLocalValue(cell_lid, component,
                                        weights.implicit * diffusivity * scalar_type{0.5} *
                                            remote_gradient[component].dot(tangential_area));
                                }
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
                        if (!boundary_diffusion(location.batch_id, location.in_batch_id))
                        {
                            return;
                        }
                        const auto value = boundary_value(location.batch_id, location.in_batch_id);
                        const auto coefficient =
                            boundary_diffusion_coefficient(metrics, face_lid, cell_lid, diffusivity);
                        add_matrix_entry(row_values, cell_lid, coefficient);
                        for (size_t component = 0; component < components; ++component)
                        {
                            rhs->sumIntoLocalValue(cell_lid, component, coefficient * value.component(component));
                        }
                        const auto tangential_area =
                            non_orthogonal_area_vector(metrics.face_area_vector_outward(face_lid, cell_lid),
                                metrics.face_centroid(face_lid) - metrics.cell_centroid(cell_lid));
                        add_non_orthogonal_stencil(cell_lid, scalar_type{1}, tangential_area);
                    });

                rows.push_back(capture_transport_row<Pack>(row_values));
            });
    }

    if (correction_field != nullptr && weights.explicit_ > scalar_type{})
    {
        add_stored_explicit_non_orthogonal_correction<Pack>(*correction_field, diffusivity, *rhs, weights.explicit_,
            boundary_diffusion, *stencils, *locations, assembly_geometry);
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
