/** @file FieldStoredCellOperators.ipp
 * @brief Caller-dependent stored-field queries and kernels.
 */
#pragma once

#include "geometry/MeshConcepts.hh"

namespace SimpleFluid::FVM::detail
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryConditionProvider,
    class BoundaryValueProvider>
void stored_scalar_cell_gradient(const ScalarCellFieldStored<Pack, MeshType>& field,
    BoundaryConditionProvider boundary_condition, BoundaryValueProvider boundary_value,
    VectorCellFieldStored<Pack, MeshType>& gradients)
{
    using local_ordinal_type = typename Pack::local_ordinal_type;

    require_same_stored_mesh(field, gradients, "cell_gradient");
    const auto stencils = scalar_affine_gradient_stencils(field.mesh(), boundary_condition, boundary_value);
    const auto local_values = field.local_read_view();
    auto gradient_values = gradients.owned_write_view();
    for (size_t owned = 0; owned < stencils.size(); ++owned)
    {
        // Difference form relative to the owning cell's value: interior
        // entries skip their self term and unfolded Dirichlet-like boundary
        // terms act on prescribed-value differences, so a constant field
        // with matching boundary values reproduces a bit-exact zero.
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        const auto value_p = local_values(cell_lid, 0);
        auto gradient = stencils[owned].constant;
        for (const auto& entry : stencils[owned].entries)
        {
            if (entry.cell_lid == cell_lid)
                continue;
            gradient = gradient + entry.coefficient * (local_values(entry.cell_lid, 0) - value_p);
        }
        for (const auto& term : stencils[owned].boundary_terms)
        {
            gradient = gradient + term.basis * (term.value - value_p);
        }
        gradient_values(cell_lid, 0) = gradient.x;
        gradient_values(cell_lid, 1) = gradient.y;
        gradient_values(cell_lid, 2) = gradient.z;
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Cache, class BoundaryConditionProvider,
    class BoundaryValueProvider>
void stored_cached_scalar_cell_gradient(const ScalarCellFieldStored<Pack, MeshType>& field,
    BoundaryConditionProvider boundary_condition, BoundaryValueProvider boundary_value,
    VectorCellFieldStored<Pack, MeshType>& gradients, const Cache& cache)
{
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using scalar_type = typename Pack::scalar_type;
    using vec_type = vec3<scalar_type>;

    require_same_stored_mesh(field, gradients, "cell_gradient");
    cache.require_mesh(field.mesh());
    const auto local_values = field.local_read_view();
    const auto owned_values = field.owned_read_view();
    auto gradient_values = gradients.owned_write_view();
    visit_cached_gradient_rows<true>(cache,
        [&](local_ordinal_type cell_lid, const auto& geometry)
        {
            const auto value_p = owned_values(cell_lid, 0);
            vec_type gradient{};
            for (const auto& sample : geometry.interior_samples)
            {
                gradient = gradient + sample.weight * (local_values(sample.other_lid, 0) - value_p);
            }
            for (const auto& sample : geometry.boundary_samples)
            {
                const auto condition = boundary_condition(sample.location.batch_id, sample.location.in_batch_id);
                scalar_type increment{};
                if (condition.type == BoundaryConditionType::Dirichlet)
                {
                    increment = static_cast<scalar_type>(
                                    boundary_value(sample.location.batch_id, sample.location.in_batch_id)) -
                                value_p;
                }
                else if (condition.type == BoundaryConditionType::Neumann)
                {
                    increment =
                        static_cast<scalar_type>(condition.value) * static_cast<scalar_type>(sample.normal_distance);
                }
                else
                {
                    throw std::invalid_argument("cell_gradient supports only Dirichlet and Neumann "
                                                "scalar boundary conditions.");
                }
                gradient = gradient + sample.weight * increment;
            }
            gradient_values(cell_lid, 0) = gradient.x;
            gradient_values(cell_lid, 1) = gradient.y;
            gradient_values(cell_lid, 2) = gradient.z;
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryValueProvider>
void stored_vector_cell_gradient(const VectorCellFieldStored<Pack, MeshType>& field,
    BoundaryValueProvider boundary_value, TensorCellFieldStored<Pack, MeshType>& gradients)
{
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using vec_type = vec3<typename Pack::scalar_type>;
    using tensor_type = typename TensorCellFieldStored<Pack, MeshType>::value_type;

    require_same_stored_mesh(field, gradients, "cell_gradient");
    const auto stencils = vector_affine_gradient_stencils(field.mesh(), boundary_value);
    const auto local_values = field.local_read_view();
    auto gradient_values = gradients.owned_write_view();
    for (size_t owned = 0; owned < stencils.size(); ++owned)
    {
        // Difference form relative to the owning cell's components; the
        // boundary terms share one basis and act per component.
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        const vec_type value_p{
            local_values(cell_lid, 0), local_values(cell_lid, 1), local_values(cell_lid, 2)};
        tensor_type gradient = stencils[owned].constants;
        for (const auto& entry : stencils[owned].entries)
        {
            if (entry.cell_lid == cell_lid)
                continue;
            const vec_type delta = vec_type{
                local_values(entry.cell_lid, 0), local_values(entry.cell_lid, 1), local_values(entry.cell_lid, 2)} -
                value_p;
            for (size_t component = 0; component < 3; ++component)
            {
                gradient[component] = gradient[component] + entry.coefficient * delta.component(component);
            }
        }
        for (const auto& term : stencils[owned].boundary_terms)
        {
            const vec_type delta = vec_type{
                term.value[0] - value_p.x, term.value[1] - value_p.y, term.value[2] - value_p.z};
            for (size_t component = 0; component < 3; ++component)
            {
                gradient[component] = gradient[component] + term.basis * delta.component(component);
            }
        }
        for (size_t component = 0; component < 3; ++component)
        {
            gradient_values(cell_lid, component * 3 + 0) = gradient[component].x;
            gradient_values(cell_lid, component * 3 + 1) = gradient[component].y;
            gradient_values(cell_lid, component * 3 + 2) = gradient[component].z;
        }
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Cache, class BoundaryValueProvider>
void stored_cached_vector_cell_gradient(const VectorCellFieldStored<Pack, MeshType>& field,
    BoundaryValueProvider boundary_value, TensorCellFieldStored<Pack, MeshType>& gradients, const Cache& cache)
{
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using vec_type = vec3<typename Pack::scalar_type>;
    using tensor_type = typename TensorCellFieldStored<Pack, MeshType>::value_type;

    require_same_stored_mesh(field, gradients, "cell_gradient");
    cache.require_mesh(field.mesh());
    const auto local_values = field.local_read_view();
    const auto owned_values = field.owned_read_view();
    auto gradient_values = gradients.owned_write_view();
    visit_cached_gradient_rows<true>(cache,
        [&](local_ordinal_type cell_lid, const auto& geometry)
        {
            const auto value_p =
                vec_type{owned_values(cell_lid, 0), owned_values(cell_lid, 1), owned_values(cell_lid, 2)};
            tensor_type gradient{};
            for (const auto& sample : geometry.interior_samples)
            {
                const auto delta = vec_type{local_values(sample.other_lid, 0), local_values(sample.other_lid, 1),
                                       local_values(sample.other_lid, 2)} -
                                   value_p;
                for (size_t component = 0; component < 3; ++component)
                {
                    gradient[component] = gradient[component] + sample.weight * delta.component(component);
                }
            }
            for (const auto& sample : geometry.boundary_samples)
            {
                const auto delta = boundary_value(sample.location.batch_id, sample.location.in_batch_id) - value_p;
                for (size_t component = 0; component < 3; ++component)
                {
                    gradient[component] = gradient[component] + sample.weight * delta.component(component);
                }
            }
            for (size_t component = 0; component < 3; ++component)
            {
                gradient_values(cell_lid, component * 3 + 0) = gradient[component].x;
                gradient_values(cell_lid, component * 3 + 1) = gradient[component].y;
                gradient_values(cell_lid, component * 3 + 2) = gradient[component].z;
            }
        });
}

template<class Field, class Output, class... Providers>
void stored_gauss_linear_reference_rows(const Field& field, Output& gradients, Providers&... providers)
{
    using local_ordinal_type = typename Field::local_ordinal_type;

    require_same_stored_mesh(field, gradients, "gauss_linear_cell_gradient");
    const auto& mesh = field.mesh();
    const auto execution = acquire_mesh_execution(mesh);
    const auto boundary_locations = boundary_face_locations(mesh);
    const auto local_values = field.local_read_view();
    auto gradient_values = gradients.owned_write_view();
    for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        const auto cell_id = query_cell_id(mesh, cell_lid);
        GaussLinearRow<typename Field::value_type> row(local_values, cell_lid);
        for (const auto face_id : mesh.faces(cell_id))
        {
            const auto face_lid = static_cast<local_ordinal_type>(packed_face_local_id(mesh, face_id));
            auto face_value = row.center;
            if (mesh.is_interior_face(face_id))
            {
                const auto other_id = mesh.opposite_or_periodic_neighbor_cell(face_id, cell_id);
                const auto other_lid = packed_cell_local_id(mesh, other_id);
                const auto cell_distance = mesh.cell_to_face_distance(face_id, cell_id);
                const auto other_distance = mesh.cell_to_face_distance(face_id, other_id);
                face_value = row.interior(local_values, other_lid, cell_distance, other_distance);
            }
            else if (mesh.is_boundary_face(face_id))
            {
                const auto& location = boundary_locations.at(static_cast<size_t>(face_lid));
                face_value = row.boundary(
                    location, [&] { return boundary_normal_distance(mesh, face_lid, cell_lid); }, providers...);
            }
            row.add(mesh.face_area_vector_outward(face_id, cell_id), face_value);
        }
        row.write(gradient_values, cell_lid, mesh.cell_volume(cell_id));
    }
}

template<class Field, class Output, class... Providers>
void stored_region_gauss_linear_rows(const Field& field, Output& gradients, Providers&... providers)
{
    using local_ordinal_type = typename Field::local_ordinal_type;
    using scalar_type = typename Field::scalar_type;

    require_same_stored_mesh(field, gradients, "gauss_linear_cell_gradient");
    const auto& mesh = field.mesh();
    const auto execution = acquire_mesh_execution(mesh);
    const auto boundary_locations = boundary_face_locations(mesh);
    const auto local_values = field.local_read_view();
    auto gradient_values = gradients.owned_write_view();
    mesh.visit_owned_region_cells(
        [&](local_ordinal_type cell_lid, auto canonical_cell, auto native_cell, const auto& region)
        {
            GaussLinearRow<typename Field::value_type> row(local_values, cell_lid);
            region.visit_cell_faces(native_cell,
                [&](const auto& face)
                {
                    auto face_value = row.center;
                    if (face.interior())
                    {
                        const auto other_id = face.opposite_cell(canonical_cell);
                        const auto other_lid = mesh.region_cell_local_id(other_id);
                        if (other_lid == mesh.invalid_local_id())
                            throw std::logic_error("Region gradient requires the adjacent cell in the existing halo.");
                        const auto cell_distance = face.face_center_vector(canonical_cell).norm();
                        const auto other_distance = face.face_center_vector(other_id).norm();
                        face_value = row.interior(local_values, other_lid, cell_distance, other_distance);
                    }
                    else
                    {
                        const auto face_lid = mesh.region_face_local_id(face.face);
                        const auto& location = boundary_locations.at(static_cast<size_t>(face_lid));
                        const auto normal_distance = [&]
                        {
                            const ResolvedDiffusionGeometry<std::remove_cvref_t<decltype(face)>, scalar_type> geometry(
                                face);
                            return boundary_normal_distance(geometry, face.face, canonical_cell);
                        };
                        face_value = row.boundary(location, normal_distance, providers...);
                    }
                    row.add(face.face_area_vector_outward(canonical_cell), face_value);
                });
            row.write(gradient_values, cell_lid, region.cell_volume(native_cell));
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryConditionProvider,
    class BoundaryValueProvider>
void stored_gauss_linear_cell_gradient_reference(const ScalarCellFieldStored<Pack, MeshType>& field,
    BoundaryConditionProvider boundary_condition, BoundaryValueProvider boundary_value,
    VectorCellFieldStored<Pack, MeshType>& gradients)
{
    stored_gauss_linear_reference_rows(field, gradients, boundary_condition, boundary_value);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryValueProvider>
void stored_gauss_linear_cell_gradient_reference(const VectorCellFieldStored<Pack, MeshType>& field,
    BoundaryValueProvider boundary_value, TensorCellFieldStored<Pack, MeshType>& gradients)
{
    stored_gauss_linear_reference_rows(field, gradients, boundary_value);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryConditionProvider,
    class BoundaryValueProvider>
void stored_region_gauss_linear_cell_gradient(const ScalarCellFieldStored<Pack, MeshType>& field,
    BoundaryConditionProvider boundary_condition, BoundaryValueProvider boundary_value,
    VectorCellFieldStored<Pack, MeshType>& gradients)
{
    stored_region_gauss_linear_rows(field, gradients, boundary_condition, boundary_value);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryValueProvider>
void stored_region_gauss_linear_cell_gradient(const VectorCellFieldStored<Pack, MeshType>& field,
    BoundaryValueProvider boundary_value, TensorCellFieldStored<Pack, MeshType>& gradients)
{
    stored_region_gauss_linear_rows(field, gradients, boundary_value);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryConditionProvider,
    class BoundaryValueProvider>
void stored_gauss_linear_cell_gradient(const ScalarCellFieldStored<Pack, MeshType>& field,
    BoundaryConditionProvider boundary_condition, BoundaryValueProvider boundary_value,
    VectorCellFieldStored<Pack, MeshType>& gradients)
{
    if constexpr (requires { field.mesh().supports_region_execution(); })
        if (field.mesh().supports_region_execution())
            return stored_region_gauss_linear_cell_gradient(
                field, std::move(boundary_condition), std::move(boundary_value), gradients);
    stored_gauss_linear_cell_gradient_reference(
        field, std::move(boundary_condition), std::move(boundary_value), gradients);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class BoundaryValueProvider>
void stored_gauss_linear_cell_gradient(const VectorCellFieldStored<Pack, MeshType>& field,
    BoundaryValueProvider boundary_value, TensorCellFieldStored<Pack, MeshType>& gradients)
{
    if constexpr (requires { field.mesh().supports_region_execution(); })
        if (field.mesh().supports_region_execution())
            return stored_region_gauss_linear_cell_gradient(field, std::move(boundary_value), gradients);
    stored_gauss_linear_cell_gradient_reference(field, std::move(boundary_value), gradients);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class View>
auto stored_cell_flux_balance(const MeshType& mesh, const ScalarFaceFieldStored<Pack, MeshType>& face_fluxes,
    const View& face_values, typename Pack::local_ordinal_type cell_lid) -> typename Pack::scalar_type
{
    using scalar_type = typename Pack::scalar_type;
    const bool local_view = face_values.extent(0) == face_fluxes.num_local_entries();
    if (face_values.extent(1) != 1 || (!local_view && face_values.extent(0) != face_fluxes.num_owned_entries()))
        throw std::invalid_argument("cell_flux_balance requires an owned or overlap scalar face view.");
    // Owned-only compatibility callers still need published processor faces.
    const auto overlap = local_view ? decltype(face_fluxes.local_read_view()){} : face_fluxes.local_read_view();
    scalar_type balance{};
    const auto cell_id = query_cell_id(mesh, cell_lid);
    for (const auto face_id : mesh.faces(cell_id))
    {
        const auto face_lid = static_cast<typename Pack::local_ordinal_type>(packed_face_local_id(mesh, face_id));
        const auto owner_lid = packed_cell_local_id(mesh, mesh.owner_cell(face_id));
        const auto sign = owner_lid == cell_lid ? scalar_type{1} : scalar_type{-1};
        const auto value = local_view || static_cast<size_t>(face_lid) < face_fluxes.num_owned_entries()
                               ? face_values(face_lid, 0)
                               : overlap(face_lid, 0);
        balance += sign * value;
    }
    return balance;
}

} // namespace SimpleFluid::FVM::detail
