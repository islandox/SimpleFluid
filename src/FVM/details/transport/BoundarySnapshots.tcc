/** @file BoundarySnapshots.tcc
 * @brief Sample multi-column cell and boundary callbacks before matrix and RHS updates.
 */
#include "FVM/details/transport/MultiColumnAssembly.hh"

#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace SimpleFluid::FVM::detail
{

// Sample all callbacks once, before changing caller-owned RHS or matrix storage.

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL MultiColumnCellSamples<typename Pack::scalar_type> sample_multi_column_cells(
    const MultiColumnWeightedScalarTerms<Pack, MeshType>& terms, const std::string& prefix)
{
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    const auto& mesh = terms.face_fluxes.mesh();
    const auto num_columns = terms.columns.size();
    const size_t owned_cells = mesh.num_owned_cells();
    std::vector<scalar_type> sink_values(owned_cells, scalar_type{});
    std::vector<bool> fixed_mask(owned_cells, false);
    std::vector<std::vector<scalar_type>> fixed_values(num_columns);
    std::vector<std::vector<scalar_type>> source_values(
        num_columns, std::vector<scalar_type>(owned_cells, scalar_type{}));
    int invalid_sink = 0;
    int invalid_fixed_value = 0;
    int invalid_source = 0;
    int invalid_old_value = 0;
    std::exception_ptr local_callback_error;
    try
    {
        for (size_t owned = 0; owned < owned_cells; ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            const bool is_fixed =
                terms.constraints.fixed_cell_mask ? terms.constraints.fixed_cell_mask(cell_lid) : false;
            fixed_mask[owned] = is_fixed;
            const auto sink = terms.sources.implicit_sink ? terms.sources.implicit_sink(cell_lid) : scalar_type{};
            invalid_sink = invalid_sink || !std::isfinite(sink) || sink < scalar_type{};
            sink_values[owned] = sink;
        }
        for (size_t col = 0; col < num_columns; ++col)
        {
            const auto& col_input = terms.columns[col];
            fixed_values[col].resize(owned_cells, scalar_type{});
            for (size_t owned = 0; owned < owned_cells; ++owned)
            {
                const auto cell_lid = static_cast<local_ordinal_type>(owned);
                if (fixed_mask[owned])
                {
                    const auto fixed_val =
                        col_input.fixed_cell_value ? col_input.fixed_cell_value(cell_lid) : scalar_type{};
                    invalid_fixed_value = invalid_fixed_value || !std::isfinite(fixed_val);
                    fixed_values[col][owned] = fixed_val;
                }
                const auto src_val = col_input.source ? col_input.source(cell_lid) : scalar_type{};
                invalid_source = invalid_source || !std::isfinite(src_val);
                source_values[col][owned] = src_val;
            }
            if (col_input.old_values != nullptr)
            {
                const auto old_view = col_input.old_values->owned_read_view();
                for (size_t owned = 0; owned < owned_cells; ++owned)
                {
                    invalid_old_value = invalid_old_value || !std::isfinite(old_view(owned, 0));
                }
            }
            else
            {
                for (size_t owned = 0; owned < owned_cells; ++owned)
                {
                    invalid_old_value = invalid_old_value || !std::isfinite(col_input.extensive_old_inventories[owned]);
                }
            }
            if (col_input.older_values != nullptr)
            {
                const auto older_view = col_input.older_values->owned_read_view();
                for (size_t owned = 0; owned < owned_cells; ++owned)
                {
                    invalid_old_value = invalid_old_value || !std::isfinite(older_view(owned, 0));
                }
            }
        }
    }
    catch (...)
    {
        local_callback_error = std::current_exception();
    }
    const auto callback_validation =
        reduce_transport_validation_state(mesh, std::array<int, 5>{local_callback_error ? 1 : 0, invalid_sink,
                                                    invalid_fixed_value, invalid_source, invalid_old_value});
    if (callback_validation[0] != 0)
    {
        if (local_callback_error)
        {
            std::rethrow_exception(local_callback_error);
        }
        throw std::runtime_error(prefix + " callback failed on another rank.");
    }
    if (callback_validation[1] != 0)
    {
        throw std::invalid_argument(prefix + " requires a finite non-negative implicit sink.");
    }
    if (callback_validation[2] != 0)
    {
        throw std::invalid_argument(prefix + " requires finite fixed-cell values.");
    }
    if (callback_validation[3] != 0)
    {
        throw std::invalid_argument(prefix + " requires finite source values.");
    }
    if (callback_validation[4] != 0)
    {
        throw std::invalid_argument(prefix + " requires finite old transport values.");
    }
    return {std::move(sink_values), std::move(fixed_mask), std::move(fixed_values), std::move(source_values)};
}

template<class Scalar>
MultiColumnBoundarySamples<Scalar>::MultiColumnBoundarySamples(size_t columns, size_t faces)
    : conditions(faces), values(columns, std::vector<Scalar>(faces, Scalar{})),
      gradients(columns, std::vector<Scalar>(faces, Scalar{}))
{
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_LOCAL void sample_multi_column_boundaries(const MultiColumnWeightedScalarTerms<Pack, MeshType>& terms,
    const MultiColumnWeightedScalarBoundary<Pack, MeshType>& boundary,
    const std::vector<BoundaryFaceLocation<MeshType>>& locations,
    const TransportAssemblyGeometry<MeshType>& assembly_geometry, const std::string& prefix,
    MultiColumnBoundarySamples<typename Pack::scalar_type>& samples)
{
    using scalar_type = typename Pack::scalar_type;
    const auto& mesh = terms.face_fluxes.mesh();
    const auto num_columns = terms.columns.size();
    const auto& physical_boundary_faces = assembly_geometry.physical_boundary_faces;
    int unsupported_boundary_condition = 0;
    int invalid_boundary_condition_value = 0;
    int invalid_boundary_value = 0;
    int has_dirichlet_boundary = 0;
    int has_nonzero_boundary_rhs = 0;
    std::exception_ptr local_boundary_callback_error;
    try
    {
        for (size_t face = 0; face < locations.size(); ++face)
        {
            const auto& location = locations[face];
            if (!location.active || !physical_boundary_faces[face])
            {
                continue;
            }
            const auto condition = boundary.condition(location.batch_id, location.in_batch_id);
            has_dirichlet_boundary = has_dirichlet_boundary || condition.type == BoundaryConditionType::Dirichlet;
            unsupported_boundary_condition =
                unsupported_boundary_condition || (condition.type != BoundaryConditionType::Dirichlet &&
                                                      condition.type != BoundaryConditionType::Neumann);
            invalid_boundary_condition_value = invalid_boundary_condition_value || !std::isfinite(condition.value);
            samples.conditions[face] = condition;
            for (size_t col = 0; col < num_columns; ++col)
            {
                const auto& col_input = terms.columns[col];
                const auto bval = col_input.boundary_value
                                      ? col_input.boundary_value(location.batch_id, location.in_batch_id)
                                      : scalar_type{};
                const auto nval = col_input.neumann_flux
                                      ? col_input.neumann_flux(location.batch_id, location.in_batch_id)
                                      : condition.value;
                invalid_boundary_value = invalid_boundary_value || !std::isfinite(bval) || !std::isfinite(nval);
                samples.values[col][face] = bval;
                samples.gradients[col][face] = nval;
                has_nonzero_boundary_rhs = has_nonzero_boundary_rhs || bval != scalar_type{} || nval != scalar_type{};
            }
        }
    }
    catch (...)
    {
        local_boundary_callback_error = std::current_exception();
    }
    const auto boundary_callback_validation = reduce_transport_validation_state(
        mesh, std::array<int, 6>{local_boundary_callback_error ? 1 : 0, unsupported_boundary_condition,
                  invalid_boundary_condition_value, invalid_boundary_value, has_dirichlet_boundary,
                  has_nonzero_boundary_rhs});
    if (boundary_callback_validation[0] != 0)
    {
        if (local_boundary_callback_error)
        {
            std::rethrow_exception(local_boundary_callback_error);
        }
        throw std::runtime_error(prefix + " boundary callback failed on another rank.");
    }
    if (boundary_callback_validation[1] != 0)
    {
        throw std::invalid_argument(prefix + " supports only Dirichlet and Neumann boundaries.");
    }
    if (boundary_callback_validation[2] != 0)
    {
        throw std::invalid_argument(prefix + " requires finite boundary-condition values.");
    }
    if (boundary_callback_validation[3] != 0)
    {
        throw std::invalid_argument(prefix + " requires finite boundary values.");
    }
    samples.has_dirichlet = boundary_callback_validation[4] != 0;
    samples.has_nonzero_rhs = boundary_callback_validation[5] != 0;
}

} // namespace SimpleFluid::FVM::detail
