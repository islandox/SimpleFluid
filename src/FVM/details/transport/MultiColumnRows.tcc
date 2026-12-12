/** @file MultiColumnRows.tcc
 * @brief Accumulate multi-column storage and face terms with optional matrix writes.
 */
#include "FVM/FieldViewAccess.hh"
#include "FVM/details/transport/MultiColumnAssembly.hh"

#include <Teuchos_RCP.hpp>
#include <chrono>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SimpleFluid::FVM::detail
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename MultiColumnRows<Pack, MeshType>::Storage MultiColumnRows<Pack, MeshType>::storage(
    local_ordinal_type cell_lid, scalar_type volume) const
{
    const auto owned = static_cast<size_t>(cell_lid);
    const auto cell_storage = coefficients.storage(cell_lid, 0);
    const auto new_volume = ale == nullptr ? volume : static_cast<scalar_type>(ale->new_cell_volumes()[owned]);
    const auto old_volume = ale == nullptr ? volume : static_cast<scalar_type>(ale->old_cell_volumes()[owned]);
    const auto transient = options.discretization.mode == AssemblyMode::Steady
                               ? scalar_type{}
                               : cell_storage * new_volume / terms.time_step;
    return {volume, new_volume, old_volume, transient};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename MultiColumnRows<Pack, MeshType>::scalar_type MultiColumnRows<Pack, MeshType>::storage_rhs(
    local_ordinal_type cell_lid, size_t col, const Storage& state, scalar_type accepted_storage) const
{
    const auto owned = static_cast<size_t>(cell_lid);
    const auto& column = terms.columns[col];
    const auto source = cells.sources[col][owned];
    if (options.discretization.mode == AssemblyMode::Steady)
        return state.new_volume * source;
    if (column.old_values == nullptr)
        return column.extensive_old_inventories[owned] / terms.time_step + state.new_volume * source;
    if (terms.coefficients.old_storage_weight == nullptr && ale == nullptr)
    {
        const auto older = column.older_values == nullptr ? scalar_type{} : views.older[col](cell_lid, 0);
        return state.transient *
                   (policy.transient.previous * views.old[col](cell_lid, 0) + policy.transient.older * older) +
               state.volume * source;
    }
    return accepted_storage * state.old_volume / terms.time_step * views.old[col](cell_lid, 0) +
           state.new_volume * source;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
template<bool Assemble>
void MultiColumnRows<Pack, MeshType>::add_stencil(Row* row, std::vector<scalar_type>& cell_rhs,
    local_ordinal_type gradient_cell_lid, scalar_type gradient_weight, scalar_type face_diffusivity,
    const typename MeshType::Vec3& tangential_area) const
{
    if (policy.weights.implicit == scalar_type{} || gradient_weight == scalar_type{} ||
        !mesh.is_owned_cell(gradient_cell_lid) ||
        static_cast<size_t>(gradient_cell_lid) >= reconstruction.base_stencils.size())
    {
        return;
    }
    const auto scale = -policy.weights.implicit * face_diffusivity * gradient_weight;
    if constexpr (Assemble)
    {
        const auto& base_stencil = reconstruction.base_stencils[static_cast<size_t>(gradient_cell_lid)];
        for (const auto& entry : base_stencil.entries)
        {
            add_matrix_entry(*row, entry.cell_lid, scale * entry.coefficient.dot(tangential_area));
        }
        for (const auto& term : base_stencil.boundary_terms)
        {
            add_matrix_entry(*row, gradient_cell_lid, -(scale * term.basis.dot(tangential_area)));
        }
    }
    for (size_t col = 0; col < num_columns; ++col)
    {
        const auto& col_stencil = reconstruction.column_stencils(col)[static_cast<size_t>(gradient_cell_lid)];
        cell_rhs[col] -= scale * col_stencil.constant.dot(tangential_area);
        for (const auto& term : col_stencil.boundary_terms)
        {
            cell_rhs[col] -= scale * term.basis.dot(tangential_area) * term.value;
        }
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
template<bool Assemble, class Face, class Metrics>
void MultiColumnRows<Pack, MeshType>::interior_diffusion(Row* row, std::vector<scalar_type>& cell_rhs,
    local_ordinal_type cell_lid, const Face& face, const Metrics& metrics) const
{
    const auto face_lid = face.face_lid;
    const auto other = face.other;
    const auto face_diffusivity = face_coefficient_value(metrics, face_lid, cell_lid, other,
        coefficients.diffusion(cell_lid, 0), coefficients.diffusion(other, 0), options.coefficient_interpolation);
    if (face_diffusivity <= scalar_type{})
    {
        return;
    }
    if constexpr (Assemble)
    {
        const auto coefficient = interior_diffusion_coefficient(metrics, face_lid, cell_lid, other, face_diffusivity);
        add_matrix_entry(*row, cell_lid, coefficient);
        add_matrix_entry(*row, other, -coefficient);
    }
    else if (!reconstruction.needs_non_orthogonal_correction || policy.weights.implicit == scalar_type{})
        return;
    const auto tangential_area = non_orthogonal_area_vector(
        metrics.face_area_vector_outward(face_lid, cell_lid), metrics.cell_center_vector(face_lid, cell_lid));
    if (mesh.is_owned_cell(other) && static_cast<size_t>(other) < reconstruction.base_stencils.size())
    {
        add_stencil<Assemble>(row, cell_rhs, cell_lid, scalar_type{0.5}, face_diffusivity, tangential_area);
        add_stencil<Assemble>(row, cell_rhs, other, scalar_type{0.5}, face_diffusivity, tangential_area);
    }
    else if (reconstruction.needs_non_orthogonal_correction && policy.weights.implicit > scalar_type{})
    {
        add_stencil<Assemble>(row, cell_rhs, cell_lid, scalar_type{0.5}, face_diffusivity, tangential_area);
        for (size_t col = 0; col < num_columns; ++col)
        {
            if (reconstruction.partition_gradients[col] == nullptr)
            {
                throw std::logic_error("Partition-face implicit multi-column scalar "
                                       "reconstruction requires synchronized gradients.");
            }
            cell_rhs[col] += policy.weights.implicit * face_diffusivity * scalar_type{0.5} *
                             vector_view_value<Pack>(views.partition[col], other).dot(tangential_area);
        }
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
template<bool Assemble, class Face, class Metrics>
void MultiColumnRows<Pack, MeshType>::boundary_diffusion(Row* row, std::vector<scalar_type>& cell_rhs,
    local_ordinal_type cell_lid, const Face& face, const Metrics& metrics) const
{
    const auto face_lid = face.face_lid;
    const auto index = packed_face_local_id(mesh, face_lid);
    if (index >= locations.size() || !locations[index].active)
    {
        return;
    }
    const auto location = locations[index];
    const auto condition = samples.conditions[index];
    const auto face_diffusivity = boundary_coefficient<Pack>(
        boundary.coefficients, location.batch_id, location.in_batch_id, coefficients.diffusion(cell_lid, 0));
    if (condition.type == BoundaryConditionType::Dirichlet)
    {
        const auto coefficient = boundary_diffusion_coefficient(metrics, face_lid, cell_lid, face_diffusivity);
        if (coefficient > scalar_type{})
        {
            if constexpr (Assemble)
                add_matrix_entry(*row, cell_lid, coefficient);
            for (size_t col = 0; col < num_columns; ++col)
            {
                cell_rhs[col] += coefficient * samples.values[col][index];
            }
        }
        const auto tangential_area = non_orthogonal_area_vector(metrics.face_area_vector_outward(face_lid, cell_lid),
            metrics.face_centroid(face_lid) - metrics.cell_centroid(cell_lid));
        add_stencil<Assemble>(row, cell_rhs, cell_lid, scalar_type{1}, face_diffusivity, tangential_area);
    }
    else if (condition.type == BoundaryConditionType::Neumann)
    {
        const auto area = static_cast<scalar_type>(metrics.face_area(face_lid));
        for (size_t col = 0; col < num_columns; ++col)
        {
            cell_rhs[col] += face_diffusivity * samples.gradients[col][index] * area;
        }
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
template<bool Assemble, class Face, class Metrics>
void MultiColumnRows<Pack, MeshType>::add_face(Row* row, std::vector<scalar_type>& cell_rhs,
    local_ordinal_type cell_lid, scalar_type cell_advection, const Face& face, const Metrics& metrics) const
{
    const auto face_lid = face.face_lid;
    const auto other = face.other;
    if constexpr (Assemble && Face::interior)
        row->ensure(other);
    const auto owner_flux = face_flux_data(face_lid, 0);
    const auto outward_flux = Face::owned_orientation ? owner_flux : -owner_flux;
    if constexpr (Assemble)
    {
        if (outward_flux >= scalar_type{})
            add_matrix_entry(*row, cell_lid, outward_flux * cell_advection);
        else if constexpr (Face::interior)
            add_matrix_entry(*row, other, outward_flux * coefficients.advection(other, 0));
    }
    if constexpr (Face::boundary)
    {
        // Full assembly uses the complement of its outflow branch.
        // Refresh only contributes strict inflow to the existing RHS.
        if (Assemble ? !(outward_flux >= scalar_type{}) : outward_flux < scalar_type{})
        {
            const auto index = packed_face_local_id(mesh, face_lid);
            if (index < locations.size() && locations[index].active)
            {
                for (size_t col = 0; col < num_columns; ++col)
                {
                    cell_rhs[col] -= outward_flux * cell_advection * samples.values[col][index];
                }
            }
        }
        boundary_diffusion<Assemble>(row, cell_rhs, cell_lid, face, metrics);
    }
    if constexpr (Face::interior)
    {
        if (options.discretization.convection == ScalarConvectionScheme::BoundedLinearUpwind)
        {
            const auto upwind = outward_flux >= scalar_type{} ? cell_lid : other;
            const auto downwind = outward_flux >= scalar_type{} ? other : cell_lid;
            const auto upwind_advection = coefficients.advection(upwind, 0);
            const auto disp = cell_to_face_displacement(metrics, face_lid, upwind);
            for (size_t col = 0; col < num_columns; ++col)
            {
                const auto upwind_val = views.old[col](upwind, 0);
                const auto face_val = bounded_linear_upwind_face_value(upwind_val, views.old[col](downwind, 0),
                    vector_view_value<Pack>(views.convection[col], upwind), disp);
                cell_rhs[col] +=
                    deferred_convection_rhs_correction(outward_flux, upwind_advection, upwind_val, face_val);
            }
        }
        interior_diffusion<Assemble>(row, cell_rhs, cell_lid, face, metrics);
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
template<bool Assemble>
void MultiColumnRows<Pack, MeshType>::visit_rows(Row* row, std::vector<StoredTransportMatrixRow<Pack>>* rows) const
{
    std::vector<scalar_type> cell_rhs(num_columns, scalar_type{});
    visit_transport_assembly_rows(mesh, assembly_geometry,
        [&](local_ordinal_type cell_lid, auto cell_volume, const auto& visit_faces)
        {
            const auto owned = static_cast<size_t>(cell_lid);
            const auto state = storage(cell_lid, static_cast<scalar_type>(cell_volume));
            const auto cell_advection = coefficients.advection(cell_lid, 0);
            if constexpr (Assemble)
            {
                row->clear();
                add_matrix_entry(*row, cell_lid,
                    policy.transient.diagonal * state.transient + state.new_volume * cells.sinks[owned]);
            }
            const auto accepted_storage = coefficients.old_storage(cell_lid, 0);
            for (size_t col = 0; col < num_columns; ++col)
                cell_rhs[col] = storage_rhs(cell_lid, col, state, accepted_storage);
            visit_faces([&](const auto& face, const auto& metrics)
                { add_face<Assemble>(row, cell_rhs, cell_lid, cell_advection, face, metrics); });
            if (cells.fixed[owned])
            {
                if constexpr (Assemble)
                {
                    row->fill(scalar_type{});
                    row->set(cell_lid, scalar_type{1});
                }
                for (size_t col = 0; col < num_columns; ++col)
                    cell_rhs[col] = cells.fixed_values[col][owned];
            }
            if constexpr (Assemble)
                rows->push_back(capture_transport_row<Pack>(*row));
            for (size_t col = 0; col < num_columns; ++col)
                rhs.set_cell_value(cell_lid, col, cell_rhs[col]);
        });
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
Teuchos::RCP<typename Pack::matrix_type> MultiColumnRows<Pack, MeshType>::assemble(
    Teuchos::RCP<typename Pack::matrix_type> cached_matrix, StoredTransportSymbolicPlan<Pack>* symbolic_plan,
    MultiColumnTransportTimings& timings) const
{
    const auto assembly_start = std::chrono::steady_clock::now();
    FlatMatrixRow<local_ordinal_type, scalar_type> row_values(mesh.num_local_cells(), 64);
    std::vector<StoredTransportMatrixRow<Pack>> rows;
    rows.reserve(mesh.num_owned_cells());
    visit_rows<true>(&row_values, &rows);
    const auto matrix_finish_start = std::chrono::steady_clock::now();
    auto matrix = finish_stored_transport_matrix<Pack>(mesh, std::move(cached_matrix), 32, rows, symbolic_plan);
    const auto finish_elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - matrix_finish_start).count();
    const auto total_elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - assembly_start).count();
    timings.matrix_assembly_seconds += finish_elapsed + (total_elapsed - finish_elapsed) * 0.5;
    timings.rhs_assembly_seconds += (total_elapsed - finish_elapsed) * 0.5;
    return matrix;
}

} // namespace SimpleFluid::FVM::detail
