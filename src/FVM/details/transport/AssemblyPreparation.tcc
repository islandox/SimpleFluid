/** @file AssemblyPreparation.tcc
 * @brief Validate and refresh stored transport graphs, gradient workspaces and geometry.
 */
#include "FVM/TransportSystem.hh"
#include "FVM/details/FieldStoredTransportSystem.hh"
#include "FVM/details/StoredScalarGradientKernel.hh"
#include "FVM/details/TransportAssemblyGeometry.hh"
#include "geometry/GeometryEpoch.hh"
#include "parallel/CollectiveAgreement.hh"

#include <Teuchos_Array.hpp>
#include <Teuchos_RCP.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace SimpleFluid::FVM::detail
{

template<TpetraTypePack Pack>
void StoredTransportSymbolicPlan<Pack>::refresh_values(const std::vector<row_type>& rows,
    const typename StoredPreparedTransportMatrix<Pack>::host_values_type& values) const noexcept
{
    for (size_t entry = 0; entry < values.extent(0); ++entry)
    {
        values(entry) = typename Pack::scalar_type{};
    }
    for (size_t row = 0; row < rows.size(); ++row)
    {
        for (size_t entry = 0; entry < rows[row].values.size(); ++entry)
        {
            // Match setAllToScalar(0) followed by sumIntoLocalValues.
            values(d_slots[row][entry]) += rows[row].values[entry];
        }
    }
}

template<TpetraTypePack Pack>
template<class MeshType>
void StoredTransportSymbolicPlan<Pack>::record(
    const MeshType& mesh, Teuchos::RCP<matrix_type> matrix, const std::vector<row_type>& rows)
{
    d_matrix = std::move(matrix);
    d_graph = d_matrix->getCrsGraph();
    d_mesh = &mesh;
    d_columns.resize(rows.size());
    d_slots.resize(rows.size());
    // Views stay local to this validated graph snapshot.
    const auto graph = d_graph->getLocalGraphHost();
    for (size_t row = 0; row < rows.size(); ++row)
    {
        d_columns[row] = rows[row].columns;
        auto& slots = d_slots[row];
        slots.clear();
        slots.reserve(rows[row].columns.size());
        for (const auto column : rows[row].columns)
        {
            size_t slot = graph.row_map(row);
            const size_t end = graph.row_map(row + 1);
            while (slot < end && graph.entries(slot) != column)
            {
                ++slot;
            }
            if (slot == end)
            {
                throw std::logic_error("Validated transport graph lost a required column.");
            }
            slots.push_back(slot);
        }
    }
}

template<TpetraTypePack Pack>
template<class MeshType>
bool StoredTransportSymbolicPlan<Pack>::matches(
    const MeshType& mesh, const Teuchos::RCP<matrix_type>& matrix, const std::vector<row_type>& rows) const
{
    if (!owns(matrix) || !matrix->isFillComplete() || d_mesh != &mesh || matrix->getCrsGraph().get() != d_graph.get() ||
        matrix->getRowMap().get() != mesh.owned_cell_map().get() ||
        matrix->getColMap().get() != mesh.overlap_cell_map().get() ||
        matrix->getDomainMap().get() != mesh.owned_cell_map().get() ||
        matrix->getRangeMap().get() != mesh.owned_cell_map().get() || rows.size() != d_columns.size())
    {
        return false;
    }
    for (size_t row = 0; row < rows.size(); ++row)
    {
        if (rows[row].columns != d_columns[row])
        {
            return false;
        }
    }
    return true;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Field>
StoredNonOrthogonalWeights<typename Pack::scalar_type> validate_stored_non_orthogonal_selection(
    const MeshType& mesh, NonOrthogonalTreatment treatment, const Field* correction_field, std::string_view context)
{
    const auto field_state = transport_field_selection(mesh, correction_field);
    return validate_non_orthogonal_selection<typename Pack::scalar_type>(mesh, treatment, field_state, context);
}

template<TpetraTypePack Pack, class MeshType>
StoredPreparedTransportMatrix<Pack> prepare_stored_transport_matrix(const MeshType& mesh,
    Teuchos::RCP<typename Pack::matrix_type> cached_matrix, size_t entries_per_row,
    const std::vector<StoredTransportMatrixRow<Pack>>& rows, StoredTransportSymbolicPlan<Pack>* symbolic_plan)
{
    using matrix_type = typename Pack::matrix_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;

    const int cache_state = cached_matrix.is_null() ? 0 : 1;
    const int plan_state = symbolic_plan == nullptr ? 0 : 1;
    int needs_validation = 1;
    Teuchos::Array<size_t> widths;
    std::optional<typename StoredPreparedTransportMatrix<Pack>::host_values_type> values;
    const auto preparation_error = SimpleFluid::detail::capture_local_failure(
        [&]
        {
            needs_validation = !symbolic_plan || !symbolic_plan->matches(mesh, cached_matrix, rows);
            // Acquire the view before agreement, but leave all coefficients
            // intact if another rank misses or cannot acquire its view.
            if (!needs_validation)
                values.emplace(cached_matrix->getLocalValuesHost(Tpetra::Access::ReadWrite));
            // Reserve wide polygonal and reconstructed rows individually.
            if (!cache_state && std::ranges::any_of(rows, [entries_per_row](const auto& row)
                                    { return row.columns.size() > entries_per_row; }))
            {
                widths.reserve(rows.size());
                for (const auto& row : rows)
                    widths.push_back(row.columns.size());
            }
        });
    const auto cache_states =
        reduce_transport_validation_state(mesh, std::array<int, 6>{cache_state, -cache_state, plan_state, -plan_state,
                                                    needs_validation, preparation_error ? 1 : 0});
    if (cache_states[5])
        SimpleFluid::detail::throw_collective_failure(preparation_error,
            [] { return std::runtime_error("Transport row storage preparation failed on another rank."); });
    if (cache_states[0] != -cache_states[1])
    {
        throw std::invalid_argument("transport_system requires every rank to use the same cached-matrix category.");
    }
    if (cache_states[2] != -cache_states[3])
    {
        throw std::invalid_argument("transport_system requires every rank to use the same symbolic-plan category.");
    }
    if (cache_states[4] == 0)
    {
        return {std::move(cached_matrix), true, std::move(values)};
    }
    values.reset();
    if (cache_states[0] == 0)
    {
        if (!widths.empty())
            return {Teuchos::rcp(new matrix_type(mesh.owned_cell_map(), mesh.overlap_cell_map(), widths())), false};
        return {Teuchos::rcp(new matrix_type(mesh.owned_cell_map(), mesh.overlap_cell_map(), entries_per_row)), false};
    }

    if (!compatible_present_transport_matrix_maps<Pack>(mesh, *cached_matrix, rows.size()))
        throw std::invalid_argument("transport_system cached matrix is incompatible with the mesh.");

    int incompatible_graph = 0;
    try
    {
        for (size_t row = 0; row < rows.size() && incompatible_graph == 0; ++row)
        {
            typename matrix_type::local_inds_host_view_type cached_columns;
            typename matrix_type::values_host_view_type cached_values;
            cached_matrix->getLocalRowView(static_cast<local_ordinal_type>(row), cached_columns, cached_values);
            for (const auto required_column : rows[row].columns)
            {
                bool found = false;
                for (size_t entry = 0; entry < cached_columns.extent(0); ++entry)
                {
                    found = found || cached_columns[entry] == required_column;
                }
                incompatible_graph = incompatible_graph || !found;
            }
        }
    }
    catch (const std::exception&)
    {
        incompatible_graph = 1;
    }
    const auto graph_state = reduce_transport_validation_state(mesh, std::array<int, 1>{incompatible_graph});
    if (graph_state[0] != 0)
    {
        throw std::invalid_argument("transport_system cached matrix graph is incompatible with the operator.");
    }

    cached_matrix->resumeFill();
    cached_matrix->setAllToScalar(typename Pack::scalar_type{});
    return {std::move(cached_matrix), true};
}

template<TpetraTypePack Pack>
void add_stored_transport_values(const StoredPreparedTransportMatrix<Pack>& prepared,
    typename Pack::local_ordinal_type row, const StoredTransportMatrixRow<Pack>& row_values)
{
    const auto row_size = SimpleFluid::detail::checked_size_to_ordinal<Teuchos::Ordinal>(
        row_values.columns.size(), "stored transport row entry count");
    const auto columns = Teuchos::arrayView(row_values.columns.data(), row_size);
    const auto values = Teuchos::arrayView(row_values.values.data(), row_size);
    if (!prepared.reused)
    {
        prepared.matrix->insertLocalValues(row, columns, values);
        return;
    }

    const auto updated = prepared.matrix->sumIntoLocalValues(row, columns, values);
    if (updated != static_cast<typename Pack::local_ordinal_type>(columns.size()))
    {
        throw std::invalid_argument("transport_system cached matrix graph is incompatible with the "
                                    "operator.");
    }
}

template<TpetraTypePack Pack> void complete_stored_transport_matrix(const StoredPreparedTransportMatrix<Pack>& prepared)
{
    if (prepared.reused)
        prepared.matrix->fillComplete(prepared.matrix->getDomainMap(), prepared.matrix->getRowMap());
    else
        prepared.matrix->fillComplete();
}

template<TpetraTypePack Pack, class MeshType>
Teuchos::RCP<typename Pack::matrix_type> finish_stored_transport_matrix(const MeshType& mesh,
    Teuchos::RCP<typename Pack::matrix_type> cached_matrix, size_t entries_per_row,
    const std::vector<StoredTransportMatrixRow<Pack>>& rows, StoredTransportSymbolicPlan<Pack>* symbolic_plan)
{
    using matrix_type = typename Pack::matrix_type;
    const auto prepared =
        prepare_stored_transport_matrix<Pack>(mesh, std::move(cached_matrix), entries_per_row, rows, symbolic_plan);
    auto matrix = prepared.matrix;
    if (prepared.symbolic_values)
    {
        symbolic_plan->refresh_values(rows, *prepared.symbolic_values);
        return matrix;
    }
    for (size_t row = 0; row < rows.size(); ++row)
    {
        add_stored_transport_values<Pack>(prepared, static_cast<typename Pack::local_ordinal_type>(row), rows[row]);
    }
    complete_stored_transport_matrix(prepared);
    if (symbolic_plan != nullptr)
    {
        // A new graph and its values are still private. The static matrix
        // can share those values with the temporary owner until it expires.
        // Stage all row slots before entering another collective or replacing
        // the caller's last complete plan. External graphs stay unenrolled.
        std::optional<StoredTransportSymbolicPlan<Pack>> next;
        SimpleFluid::detail::collective_stage(
            *mesh.owned_cell_map()->getComm(),
            [] { return std::runtime_error("Transport graph recording failed on another rank."); },
            [&]
            {
                if (!prepared.reused)
                    matrix = Teuchos::rcp(new matrix_type(*matrix, matrix->getCrsGraph()));
                if (!prepared.reused || symbolic_plan->owns(matrix))
                    next.emplace().record(mesh, matrix, rows);
            });
        if (!prepared.reused)
            matrix->fillComplete();
        if (next)
            *symbolic_plan = std::move(*next);
    }
    return matrix;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Stencils>
void evaluate_stored_vector_gradients(const VectorCellFieldStored<Pack, MeshType>& field, const Stencils& stencils,
    TensorCellFieldStored<Pack, MeshType>& gradients)
{
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using tensor_type = typename TensorCellFieldStored<Pack, MeshType>::tensor_type;

    if (field.mesh_ptr().get() != gradients.mesh_ptr().get() || stencils.size() != field.mesh().num_owned_cells())
    {
        throw std::invalid_argument("Stored vector gradient stencils are incompatible with the mesh.");
    }

    const auto field_data = field.local_read_view();
    {
        const auto gradient_data = gradients.owned_write_view();
        for (size_t owned = 0; owned < stencils.size(); ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            const auto& stencil = stencils[owned];
            // Difference form relative to the owning cell's components:
            // interior entries skip their self term and unfolded
            // Dirichlet-like boundary terms act on prescribed-value
            // differences, so constant fields reproduce a bit-exact zero.
            tensor_type gradient{};
            if constexpr (requires { stencil.constants; })
            {
                gradient = stencil.constants;
            }

            const auto& entries = [&]() -> const auto&
            {
                if constexpr (requires { stencil.entries; })
                {
                    return stencil.entries;
                }
                else
                {
                    return stencil;
                }
            }();
            for (const auto& entry : entries)
            {
                if (entry.cell_lid == cell_lid)
                {
                    continue;
                }
                for (size_t component = 0; component < 3; ++component)
                {
                    const auto component_delta =
                        field_data(entry.cell_lid, component) - field_data(cell_lid, component);
                    gradient[component].x += entry.coefficient.x * component_delta;
                    gradient[component].y += entry.coefficient.y * component_delta;
                    gradient[component].z += entry.coefficient.z * component_delta;
                }
            }
            if constexpr (requires { stencil.boundary_terms; })
            {
                for (const auto& term : stencil.boundary_terms)
                {
                    for (size_t component = 0; component < 3; ++component)
                    {
                        const auto component_delta = static_cast<typename Pack::scalar_type>(term.value[component]) -
                                                     field_data(cell_lid, component);
                        gradient[component].x += term.basis.x * component_delta;
                        gradient[component].y += term.basis.y * component_delta;
                        gradient[component].z += term.basis.z * component_delta;
                    }
                }
            }
            for (size_t row = 0; row < 3; ++row)
            {
                for (size_t column = 0; column < 3; ++column)
                {
                    gradient_data(cell_lid, 3 * row + column) = gradient[row].component(column);
                }
            }
        }
    }
    gradients.sync_ghosts();
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType, class Stencils>
void evaluate_stored_scalar_gradients(const ScalarCellFieldStored<Pack, MeshType>& field, const Stencils& stencils,
    VectorCellFieldStored<Pack, MeshType>& gradients)
{
    using local_ordinal_type = typename Pack::local_ordinal_type;

    if (field.mesh_ptr().get() != gradients.mesh_ptr().get() || stencils.size() != field.mesh().num_owned_cells())
    {
        throw std::invalid_argument("Stored scalar gradient stencils are incompatible with the mesh.");
    }

    const auto field_data = field.local_read_view();
    {
        const auto gradient_data = gradients.owned_write_view();
        for (size_t owned = 0; owned < stencils.size(); ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            const auto gradient =
                apply_stored_scalar_gradient<typename MeshType::Vec3>(stencils[owned], field_data, cell_lid);
            for (size_t component = 0; component < 3; ++component)
            {
                gradient_data(cell_lid, component) = gradient.component(component);
            }
        }
    }
    gradients.sync_ghosts();
}

template<SimpleFluid::MeshType MeshType, class GeometryCache>
void select_stored_interior_geometry(const MeshType& mesh, const GeometryCache* geometry_cache,
    std::vector<LeastSquaresGradientStencil<MeshType>>& local_stencils,
    std::vector<BoundaryFaceLocation<MeshType>>& local_locations,
    const std::vector<LeastSquaresGradientStencil<MeshType>>*& stencils,
    const std::vector<BoundaryFaceLocation<MeshType>>*& locations)
{
    if (geometry_cache != nullptr)
    {
        geometry_cache->require_mesh(mesh);
        stencils = &geometry_cache->interior_stencils();
        locations = &geometry_cache->boundary_locations();
        return;
    }

    local_stencils = least_squares_gradient_stencils(mesh);
    local_locations = boundary_face_locations(mesh);
    stencils = &local_stencils;
    locations = &local_locations;
}

template<SimpleFluid::MeshType MeshType, class BoundaryValue, class GeometryCache>
void select_stored_affine_geometry(const MeshType& mesh, BoundaryValue boundary_value,
    const GeometryCache* geometry_cache, std::vector<VectorAffineLeastSquaresGradientStencil<MeshType>>& stencils,
    std::vector<BoundaryFaceLocation<MeshType>>& local_locations,
    const std::vector<BoundaryFaceLocation<MeshType>>*& locations)
{
    if (geometry_cache != nullptr)
    {
        geometry_cache->require_mesh(mesh);
        stencils = geometry_cache->vector_affine_stencils(boundary_value);
        locations = &geometry_cache->boundary_locations();
        return;
    }

    stencils = vector_affine_gradient_stencils(mesh, boundary_value);
    local_locations = boundary_face_locations(mesh);
    locations = &local_locations;
}

template<SimpleFluid::MeshType MeshType, class BoundaryCondition, class BoundaryValue, class GeometryCache>
void select_stored_scalar_affine_geometry(const MeshType& mesh, BoundaryCondition boundary_condition,
    BoundaryValue boundary_value, const GeometryCache* geometry_cache,
    std::vector<AffineLeastSquaresGradientStencil<MeshType>>& stencils,
    std::vector<BoundaryFaceLocation<MeshType>>& local_locations,
    const std::vector<BoundaryFaceLocation<MeshType>>*& locations)
{
    if (geometry_cache != nullptr)
    {
        geometry_cache->require_mesh(mesh);
        stencils = geometry_cache->scalar_affine_stencils(boundary_condition, boundary_value);
        locations = &geometry_cache->boundary_locations();
        return;
    }

    stencils = scalar_affine_gradient_stencils(mesh, boundary_condition, boundary_value);
    local_locations = boundary_face_locations(mesh);
    locations = &local_locations;
}

} // namespace SimpleFluid::FVM::detail
