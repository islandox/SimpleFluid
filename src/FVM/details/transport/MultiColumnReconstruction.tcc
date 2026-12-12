/** @file MultiColumnReconstruction.tcc
 * @brief Build affine stencils, gradient fields and borrowed views for each column.
 */
#include "FVM/details/transport/MultiColumnAssembly.hh"

#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace SimpleFluid::FVM::detail
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void MultiColumnReconstruction<Pack, MeshType>::prepare_stencils(const MeshType& mesh,
    const WeightedScalarAssemblyOptions<Pack, MeshType>& options,
    const TransportGeometryCache<MeshType>* geometry_cache, const TransportAssemblyGeometry<MeshType>& geometry,
    std::vector<BoundaryFaceLocation<MeshType>>& local_locations,
    const std::vector<BoundaryFaceLocation<MeshType>>*& locations,
    const MultiColumnBoundarySamples<typename Pack::scalar_type>& samples,
    NonOrthogonalWeights<typename Pack::scalar_type> weights, bool has_diffusion, bool rhs_only,
    const std::string& prefix)
{
    using scalar_type = typename Pack::scalar_type;
    const auto& boundary_indices = geometry.boundary_indices;
    const auto& discretization = options.discretization;
    const auto num_columns = samples.values.size();
    const auto boundary_index = [&](int batch_id, size_t in_batch_id)
    {
        const auto iter = boundary_indices.find(std::pair{batch_id, in_batch_id});
        if (iter == boundary_indices.end())
        {
            throw std::logic_error(prefix + " requested an unknown boundary face.");
        }
        return iter->second;
    };
    needs_non_orthogonal_correction = has_diffusion;
    if (needs_non_orthogonal_correction)
    {
        const auto local_non_orthogonal = geometry_cache == nullptr ? stored_transport_has_non_orthogonal_faces(mesh)
                                                                    : geometry_cache->has_non_orthogonal_faces();
        needs_non_orthogonal_correction =
            reduce_transport_validation_state(mesh, std::array<int, 1>{local_non_orthogonal ? 1 : 0})[0] != 0;
    }

    const bool need_base_stencils =
        (!rhs_only &&
            (has_diffusion || discretization.convection != ScalarConvectionScheme::Upwind || samples.has_dirichlet)) ||
        (rhs_only && ((needs_non_orthogonal_correction &&
                          (weights.implicit > scalar_type{} || weights.explicit_ > scalar_type{})) ||
                         discretization.convection == ScalarConvectionScheme::BoundedLinearUpwind));
    if (need_base_stencils)
    {
        const auto zero_bc = [&](int batch_id, size_t in_batch_id)
        {
            auto c = samples.conditions[boundary_index(batch_id, in_batch_id)];
            c.value = scalar_type{};
            return c;
        };
        const auto zero_bv = [](int, size_t) { return scalar_type{}; };
        select_stored_scalar_affine_geometry(
            mesh, zero_bc, zero_bv, geometry_cache, base_stencils, local_locations, locations);

        if (samples.has_nonzero_rhs && ((needs_non_orthogonal_correction &&
                                            (weights.implicit > scalar_type{} || weights.explicit_ > scalar_type{})) ||
                                           discretization.convection == ScalarConvectionScheme::BoundedLinearUpwind))
        {
            per_column_stencils.resize(num_columns);
            for (size_t col = 0; col < num_columns; ++col)
            {
                const auto col_bc = [&](int batch_id, size_t in_batch_id)
                {
                    const auto idx = boundary_index(batch_id, in_batch_id);
                    auto c = samples.conditions[idx];
                    c.value = samples.gradients[col][idx];
                    return c;
                };
                const auto col_bv = [&](int batch_id, size_t in_batch_id)
                { return samples.values[col][boundary_index(batch_id, in_batch_id)]; };
                if (geometry_cache != nullptr)
                {
                    per_column_stencils[col] = geometry_cache->scalar_affine_stencils(col_bc, col_bv);
                }
                else
                {
                    per_column_stencils[col] = scalar_affine_gradient_stencils(mesh, col_bc, col_bv);
                }
            }
        }
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void MultiColumnReconstruction<Pack, MeshType>::prepare_gradients(
    const MultiColumnWeightedScalarTerms<Pack, MeshType>& terms,
    const WeightedScalarAssemblyOptions<Pack, MeshType>& options,
    NonOrthogonalWeights<typename Pack::scalar_type> weights, const std::string& prefix)
{
    using scalar_type = typename Pack::scalar_type;
    const auto& mesh = terms.face_fluxes.mesh();
    const auto num_columns = terms.columns.size();
    const auto& discretization = options.discretization;
    const auto* correction_field = options.correction.lagged_field;
    const auto lagged_field = [&](size_t col)
    {
        const auto& input = terms.columns[col];
        if (input.lagged_correction_field)
            return input.lagged_correction_field;
        return correction_field ? correction_field : input.old_values;
    };
    partition_gradients.resize(num_columns);
    if (needs_non_orthogonal_correction && weights.implicit > scalar_type{})
    {
        int missing_lagged = 0;
        for (size_t col = 0; col < num_columns; ++col)
        {
            const auto* lagged = lagged_field(col);
            if (lagged == nullptr)
            {
                missing_lagged = 1;
                break;
            }
        }
        if (reduce_transport_validation_state(mesh, std::array<int, 1>{missing_lagged})[0] != 0)
        {
            throw std::invalid_argument(
                prefix + " requires old_values or lagged_correction_field for implicit non-orthogonal correction.");
        }
        for (size_t col = 0; col < num_columns; ++col)
        {
            const auto* lagged = lagged_field(col);
            partition_gradients[col] = std::make_unique<VectorCellFieldStored<Pack, MeshType>>(
                lagged->mesh_ptr(), "stored_multi_col_partition_gradient");
            evaluate_stored_scalar_gradients(*lagged, column_stencils(col), *partition_gradients[col]);
        }
    }

    convection_gradients.resize(num_columns);
    if (discretization.convection == ScalarConvectionScheme::BoundedLinearUpwind)
    {
        for (size_t col = 0; col < num_columns; ++col)
        {
            const auto* old_ptr = terms.columns[col].old_values;
            convection_gradients[col] = std::make_unique<VectorCellFieldStored<Pack, MeshType>>(
                old_ptr->mesh_ptr(), "stored_multi_col_blu_gradient");
            evaluate_stored_scalar_gradients(*old_ptr, column_stencils(col), *convection_gradients[col]);
        }
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
MultiColumnViews<Pack, MeshType>::MultiColumnViews(const MultiColumnWeightedScalarTerms<Pack, MeshType>& terms,
    const MultiColumnCellSamples<typename Pack::scalar_type>& cells,
    const MultiColumnBoundarySamples<typename Pack::scalar_type>& samples,
    const std::vector<BoundaryFaceLocation<MeshType>>& locations, const TransportAssemblyGeometry<MeshType>& geometry,
    const MultiColumnReconstruction<Pack, MeshType>& reconstruction,
    MultiColumnWeightedTransportRhs<Pack, MeshType>& rhs)
    : old(terms.columns.size()), older(terms.columns.size()), partition(terms.columns.size()),
      convection(terms.columns.size())
{
    using local_ordinal_type = typename Pack::local_ordinal_type;
    const auto num_columns = terms.columns.size();
    const auto owned_cells = terms.face_fluxes.mesh().num_owned_cells();
    for (size_t col = 0; col < num_columns; ++col)
    {
        const auto& col_input = terms.columns[col];
        if (col_input.old_values != nullptr)
        {
            old[col] = col_input.old_values->local_read_view();
            for (size_t owned = 0; owned < owned_cells; ++owned)
            {
                rhs.observe_value(col, old[col](static_cast<local_ordinal_type>(owned), 0));
            }
        }
        else
        {
            for (size_t owned = 0; owned < owned_cells; ++owned)
            {
                rhs.observe_value(col, col_input.extensive_old_inventories[owned]);
            }
        }
        if (col_input.older_values != nullptr)
        {
            older[col] = col_input.older_values->local_read_view();
            for (size_t owned = 0; owned < owned_cells; ++owned)
            {
                rhs.observe_value(col, older[col](static_cast<local_ordinal_type>(owned), 0));
            }
        }
        for (size_t owned = 0; owned < owned_cells; ++owned)
        {
            rhs.observe_value(col, cells.sources[col][owned]);
            if (cells.fixed[owned])
            {
                rhs.observe_value(col, cells.fixed_values[col][owned]);
            }
        }
        for (size_t face = 0; face < locations.size(); ++face)
        {
            if (locations[face].active && geometry.physical_boundary_faces[face])
            {
                rhs.observe_value(col, samples.values[col][face]);
                rhs.observe_value(col, samples.gradients[col][face]);
            }
        }
        if (reconstruction.partition_gradients[col] != nullptr)
        {
            partition[col] = reconstruction.partition_gradients[col]->local_read_view();
        }
        if (reconstruction.convection_gradients[col] != nullptr)
        {
            convection[col] = reconstruction.convection_gradients[col]->local_read_view();
        }
    }
}

} // namespace SimpleFluid::FVM::detail
