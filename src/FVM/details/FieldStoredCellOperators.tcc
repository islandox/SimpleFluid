/** @file FieldStoredCellOperators.tcc
 * @brief Compiled stored-field implementation kernels.
 */
#pragma once

#include "geometry/MeshConcepts.hh"
#include "FVM/details/FieldStoredCellOperators.hh"

namespace SimpleFluid::FVM::detail
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void stored_scalar_cell_gradient(
    const ScalarCellFieldStored<Pack, MeshType>& field, VectorCellFieldStored<Pack, MeshType>& gradients)
{
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using vec_type = vec3<typename Pack::scalar_type>;

    require_same_stored_mesh(field, gradients, "cell_gradient");
    const auto stencils = least_squares_gradient_stencils(field.mesh());
    const auto local_values = field.local_read_view();
    auto gradient_values = gradients.owned_write_view();
    for (size_t owned = 0; owned < stencils.size(); ++owned)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        const auto gradient = apply_stored_scalar_gradient<vec_type>(stencils[owned], local_values, cell_lid);
        gradient_values(cell_lid, 0) = gradient.x;
        gradient_values(cell_lid, 1) = gradient.y;
        gradient_values(cell_lid, 2) = gradient.z;
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Cache>
void stored_cached_scalar_cell_gradient(const ScalarCellFieldStored<Pack, MeshType>& field,
    VectorCellFieldStored<Pack, MeshType>& gradients, const Cache& cache)
{
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using vec_type = vec3<typename Pack::scalar_type>;

    require_same_stored_mesh(field, gradients, "cell_gradient");
    cache.require_mesh(field.mesh());
    const auto local_values = field.local_read_view();
    const auto owned_values = field.owned_read_view();
    auto gradient_values = gradients.owned_write_view();
    visit_cached_gradient_rows<false>(cache,
        [&](local_ordinal_type cell_lid, const auto& geometry)
        {
            const auto value_p = owned_values(cell_lid, 0);
            vec_type gradient{};
            for (const auto& sample : geometry.interior_samples)
            {
                gradient = gradient + sample.weight * (local_values(sample.other_lid, 0) - value_p);
            }
            gradient_values(cell_lid, 0) = gradient.x;
            gradient_values(cell_lid, 1) = gradient.y;
            gradient_values(cell_lid, 2) = gradient.z;
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void stored_vector_cell_gradient(
    const VectorCellFieldStored<Pack, MeshType>& field, TensorCellFieldStored<Pack, MeshType>& gradients)
{
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using tensor_type = typename TensorCellFieldStored<Pack, MeshType>::value_type;

    require_same_stored_mesh(field, gradients, "cell_gradient");
    const auto stencils = least_squares_gradient_stencils(field.mesh());
    const auto local_values = field.local_read_view();
    auto gradient_values = gradients.owned_write_view();
    for (size_t owned = 0; owned < stencils.size(); ++owned)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        const auto value_p = vector_view_value<Pack>(local_values, cell_lid);
        tensor_type gradient{};
        for (const auto& entry : stencils[owned])
        {
            // The self entry carries the negated interior basis sums; its
            // difference is identically zero, so skipping it reproduces a
            // bit-exact zero gradient for constant fields.
            if (entry.cell_lid == cell_lid)
                continue;
            add_stored_vector_gradient_neighbor<Pack>(gradient, entry.coefficient, local_values, entry.cell_lid, value_p);
        }
        write_stored_vector_gradient(gradient_values, cell_lid, gradient);
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Cache>
void stored_cached_vector_cell_gradient(const VectorCellFieldStored<Pack, MeshType>& field,
    TensorCellFieldStored<Pack, MeshType>& gradients, const Cache& cache)
{
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using tensor_type = typename TensorCellFieldStored<Pack, MeshType>::value_type;

    require_same_stored_mesh(field, gradients, "cell_gradient");
    cache.require_mesh(field.mesh());
    const auto local_values = field.local_read_view();
    const auto owned_values = field.owned_read_view();
    auto gradient_values = gradients.owned_write_view();
    visit_cached_gradient_rows<false>(cache,
        [&](local_ordinal_type cell_lid, const auto& geometry)
        {
            const auto value_p = vector_view_value<Pack>(owned_values, cell_lid);
            tensor_type gradient{};
            for (const auto& sample : geometry.interior_samples)
            {
                add_stored_vector_gradient_neighbor<Pack>(gradient, sample.weight, local_values, sample.other_lid, value_p);
            }
            write_stored_vector_gradient(gradient_values, cell_lid, gradient);
        });
}

} // namespace SimpleFluid::FVM::detail
