/**
 * @file SchurAssembly.tcc
 * @brief Streamed and cached Schur complement assembly.
 */

#include "solvers/details/coupled/SchurAssembly.hh"

#include "solvers/CoupledPressureVelocitySolver.hh"

#include <Teuchos_Array.hpp>
#include <TpetraExt_MatrixMatrix.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace SimpleFluid::detail
{

template<TpetraTypePack Pack>
Teuchos::RCP<typename Pack::matrix_type> scaled_gradient_matrix(const typename Pack::matrix_type& gradient,
    const typename Pack::vector_type& inverse_diagonal, Teuchos::RCP<typename Pack::matrix_type> cached_matrix)
{
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using matrix_type = typename Pack::matrix_type;
    using scalar_type = typename Pack::scalar_type;

    const auto prepared = prepare_coupled_matrix<Pack>(
        gradient.getRowMap(), gradient.getColMap(), std::move(cached_matrix), gradient.getLocalMaxNumRowEntries());
    const auto& scaled = prepared.matrix;
    const auto diagonal = inverse_diagonal.getData();
    for (size_t row = 0; row < gradient.getLocalNumRows(); ++row)
    {
        typename matrix_type::local_inds_host_view_type columns;
        typename matrix_type::values_host_view_type values;
        gradient.getLocalRowView(static_cast<local_ordinal_type>(row), columns, values);

        Teuchos::Array<local_ordinal_type> copied_columns(columns.extent(0));
        Teuchos::Array<scalar_type> copied_values(values.extent(0));
        for (size_t entry = 0; entry < columns.extent(0); ++entry)
        {
            copied_columns[entry] = columns[entry];
            copied_values[entry] = diagonal[row] * values[entry];
        }
        add_coupled_local_values<Pack>(
            prepared, static_cast<local_ordinal_type>(row), copied_columns(), copied_values());
    }
    scaled->fillComplete();
    return scaled;
}

template<TpetraTypePack Pack>
SIMPLEFLUID_LOCAL auto build_schur_inverse_diagonal(
    const typename Pack::matrix_type& momentum, CoupledSchurWorkspace<Pack>& workspace)
{
    using scalar_type = typename Pack::scalar_type;
    using vector_type = typename Pack::vector_type;

    if (workspace.inverse_diagonal.is_null() || !workspace.inverse_diagonal->getMap()->isSameAs(*momentum.getRowMap()))
    {
        workspace.inverse_diagonal = Teuchos::rcp(new vector_type(momentum.getRowMap(), true));
    }
    auto& inverse_diagonal = *workspace.inverse_diagonal;
    momentum.getLocalDiagCopy(inverse_diagonal);
    auto diagonal = inverse_diagonal.getDataNonConst();
    for (size_t row = 0; row < diagonal.size(); ++row)
    {
        if (std::abs(diagonal[row]) <= scalar_type{1.0e-30})
        {
            throw std::runtime_error("Coupled pressure-velocity momentum diagonal is singular.");
        }
        diagonal[row] = scalar_type{1} / diagonal[row];
    }
    return diagonal;
}

template<TpetraTypePack Pack>
SIMPLEFLUID_LOCAL Teuchos::RCP<typename Pack::matrix_type> assemble_streamed_schur(
    const typename Pack::matrix_type& momentum, const typename Pack::vector_type& inverse_diagonal,
    const std::array<Teuchos::RCP<typename Pack::matrix_type>, 3>& gradient,
    const std::array<Teuchos::RCP<typename Pack::matrix_type>, 3>& divergence,
    const typename Pack::matrix_type& pressure_stabilization,
    const std::optional<typename Pack::global_ordinal_type>& pressure_gauge_gid,
    Teuchos::RCP<typename Pack::matrix_type>&& cached_schur, CoupledPressureVelocityCacheStatistics* statistics)
{
    using global_ordinal_type = typename Pack::global_ordinal_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using matrix_type = typename Pack::matrix_type;
    using scalar_type = typename Pack::scalar_type;

    // Accumulate directly into the final Schur matrix. No duplicated row
    // accumulator or three-product stencil cache survives setup. Multiply
    // owns the imported remote rows needed for each two-hop product.
    const auto prepared =
        prepare_coupled_matrix<Pack>(pressure_stabilization.getRowMap(), Teuchos::null, std::move(cached_schur), 32);
    auto accumulate = [&](const matrix_type& matrix, scalar_type factor)
    {
        const auto col_map = matrix.getColMap();
        for (size_t row = 0; row < matrix.getLocalNumRows(); ++row)
        {
            const auto local_row = static_cast<local_ordinal_type>(row);
            const auto gid = matrix.getRowMap()->getGlobalElement(local_row);
            if (pressure_gauge_gid && gid == *pressure_gauge_gid)
                continue;
            typename matrix_type::local_inds_host_view_type indices;
            typename matrix_type::values_host_view_type entries;
            matrix.getLocalRowView(local_row, indices, entries);
            Teuchos::Array<global_ordinal_type> columns(indices.extent(0));
            Teuchos::Array<scalar_type> values(entries.extent(0));
            for (size_t k = 0; k < indices.extent(0); ++k)
            {
                columns[k] = col_map->getGlobalElement(indices[k]);
                values[k] = factor * entries[k];
            }
            add_coupled_global_values<Pack>(prepared, gid, columns(), values());
        }
    };
    for (size_t component = 0; component < gradient.size(); ++component)
    {
        const auto scaled = scaled_gradient_matrix<Pack>(*gradient[component], inverse_diagonal);
        ScopedCoupledProduct lifetime(statistics);
        matrix_type product(divergence[component]->getRowMap(), 32);
        Tpetra::MatrixMatrix::Multiply(*divergence[component], false, *scaled, false, product, true);
        if (statistics != nullptr)
            ++statistics->schur_product_builds;
        accumulate(product, scalar_type{-1});
    } // each product and its scaled gradient released before the next component
    accumulate(pressure_stabilization, scalar_type{1});
    for (size_t row = 0; row < momentum.getLocalNumRows(); ++row)
    {
        const auto gid = momentum.getRowMap()->getGlobalElement(static_cast<local_ordinal_type>(row));
        Teuchos::Array<global_ordinal_type> columns{gid};
        Teuchos::Array<scalar_type> values{
            pressure_gauge_gid && gid == *pressure_gauge_gid ? scalar_type{1} : scalar_type{}};
        add_coupled_global_values<Pack>(prepared, gid, columns(), values());
    }
    // Compression sums duplicates before regularization, preserving the
    // original logical stage and avoiding per-component dropping/repair.
    const auto& schur = prepared.matrix;
    schur->fillComplete();
    schur->resumeFill();
    for (size_t row = 0; row < schur->getLocalNumRows(); ++row)
    {
        const auto local_row = static_cast<local_ordinal_type>(row);
        const auto gid = schur->getRowMap()->getGlobalElement(local_row);
        if (pressure_gauge_gid && gid == *pressure_gauge_gid)
            continue;
        typename matrix_type::local_inds_host_view_type indices;
        typename matrix_type::values_host_view_type entries;
        schur->getLocalRowView(local_row, indices, entries);
        scalar_type scale{1};
        for (size_t k = 0; k < entries.extent(0); ++k)
            scale = std::max(scale, std::abs(entries[k]));
        Teuchos::Array<local_ordinal_type> columns{schur->getColMap()->getLocalElement(gid)};
        Teuchos::Array<scalar_type> values{scalar_type{1e-10} * scale};
        schur->sumIntoLocalValues(local_row, columns(), values());
    }
    schur->fillComplete();
    return schur;
}

template<TpetraTypePack Pack>
SIMPLEFLUID_LOCAL bool refresh_cached_schur_products(
    const std::array<Teuchos::RCP<typename Pack::matrix_type>, 3>& gradient,
    const std::array<Teuchos::RCP<typename Pack::matrix_type>, 3>& divergence,
    const typename Pack::vector_type& inverse_diagonal, CoupledSchurWorkspace<Pack>& workspace,
    CoupledPressureVelocityCacheStatistics* statistics)
{
    using matrix_type = typename Pack::matrix_type;

    bool products_reused = true;
    for (size_t component = 0; component < gradient.size(); ++component)
    {
        const auto had_scaled = !workspace.scaled_gradient[component].is_null();
        auto scaled =
            scaled_gradient_matrix<Pack>(*gradient[component], inverse_diagonal, workspace.scaled_gradient[component]);
        workspace.scaled_gradient[component] = scaled;

        auto& product = workspace.product[component];
        const auto had_product = !product.is_null();
        if (product.is_null())
        {
            product = Teuchos::rcp(new matrix_type(divergence[component]->getRowMap(), 32));
        }
        Tpetra::MatrixMatrix::Multiply(*divergence[component], false, *scaled, false, *product, true);
        if (statistics != nullptr)
            ++statistics->schur_product_builds;
        products_reused = products_reused && had_scaled && had_product;
    }
    return products_reused;
}

template<TpetraTypePack Pack>
SIMPLEFLUID_LOCAL void refresh_schur_slots(typename Pack::matrix_type& schur,
    const std::array<const typename Pack::matrix_type*, 4>& sources,
    const std::optional<typename Pack::global_ordinal_type>& pressure_gauge_gid,
    const CoupledSchurWorkspace<Pack>& workspace)
{
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using matrix_type = typename Pack::matrix_type;
    using scalar_type = typename Pack::scalar_type;

    // getLocalMatrixHost synchronizes and marks the values modified; keep
    // the host view scoped before fillComplete/device readers. Each slot
    // receives precisely the previous product/component summation order.
    const auto destination = schur.getLocalMatrixHost();
    std::array<size_t, 4> source_entries{};
    for (size_t row = 0; row < schur.getLocalNumRows(); ++row)
    {
        const auto local_row = static_cast<local_ordinal_type>(row);
        const auto global_row = schur.getRowMap()->getGlobalElement(local_row);
        const bool gauge = pressure_gauge_gid && global_row == *pressure_gauge_gid;
        for (size_t source = 0; source < sources.size(); ++source)
        {
            typename matrix_type::local_inds_host_view_type columns;
            typename matrix_type::values_host_view_type values;
            sources[source]->getLocalRowView(local_row, columns, values);
            if (!gauge)
            {
                for (size_t entry = 0; entry < values.extent(0); ++entry)
                {
                    const auto slot = workspace.contribution_slots[source][source_entries[source] + entry];
                    if (source < 3)
                        destination.values(slot) -= values[entry];
                    else
                        destination.values(slot) += values[entry];
                }
            }
            source_entries[source] += values.extent(0);
        }
        const auto diagonal_slot = workspace.diagonal_slots[row];
        if (gauge)
        {
            destination.values(diagonal_slot) = scalar_type{1};
            continue;
        }
        scalar_type row_scale{1};
        for (size_t slot = destination.graph.row_map(row); slot < destination.graph.row_map(row + 1); ++slot)
            row_scale = std::max(row_scale, std::abs(destination.values(slot)));
        destination.values(diagonal_slot) += scalar_type{1.0e-10} * row_scale;
    }
}

template<TpetraTypePack Pack>
SIMPLEFLUID_LOCAL void assemble_schur_graph(const PreparedCoupledMatrix<Pack>& prepared_schur,
    const std::array<Teuchos::RCP<typename Pack::matrix_type>, 3>& products,
    const typename Pack::matrix_type& pressure_stabilization,
    const Teuchos::RCP<const typename Pack::map_type>& stabilization_col_map,
    const std::optional<typename Pack::global_ordinal_type>& pressure_gauge_gid)
{
    using global_ordinal_type = typename Pack::global_ordinal_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using matrix_type = typename Pack::matrix_type;
    using scalar_type = typename Pack::scalar_type;

    for (size_t row = 0; row < pressure_stabilization.getLocalNumRows(); ++row)
    {
        const auto local_row = static_cast<local_ordinal_type>(row);
        const auto global_row = pressure_stabilization.getRowMap()->getGlobalElement(local_row);
        if (pressure_gauge_gid && global_row == *pressure_gauge_gid)
        {
            Teuchos::Array<global_ordinal_type> columns{global_row};
            Teuchos::Array<scalar_type> values{scalar_type{1}};
            add_coupled_global_values<Pack>(prepared_schur, global_row, columns(), values());
            continue;
        }

        std::unordered_map<global_ordinal_type, scalar_type> row_values;
        typename matrix_type::local_inds_host_view_type local_columns;
        typename matrix_type::values_host_view_type local_values;
        for (const auto& product : products)
        {
            product->getLocalRowView(local_row, local_columns, local_values);
            const auto product_col_map = product->getColMap();
            for (size_t entry = 0; entry < local_columns.extent(0); ++entry)
            {
                row_values[product_col_map->getGlobalElement(local_columns[entry])] -= local_values[entry];
            }
        }

        pressure_stabilization.getLocalRowView(local_row, local_columns, local_values);
        for (size_t entry = 0; entry < local_columns.extent(0); ++entry)
        {
            row_values[stabilization_col_map->getGlobalElement(local_columns[entry])] += local_values[entry];
        }

        scalar_type row_scale = scalar_type{1};
        for (const auto& [column, value] : row_values)
        {
            static_cast<void>(column);
            row_scale = std::max(row_scale, std::abs(value));
        }
        row_values[global_row] += scalar_type{1.0e-10} * row_scale;

        Teuchos::Array<global_ordinal_type> columns;
        Teuchos::Array<scalar_type> values;
        columns.reserve(row_values.size());
        values.reserve(row_values.size());
        for (const auto& [column, value] : row_values)
        {
            columns.push_back(column);
            values.push_back(value);
        }
        add_coupled_global_values<Pack>(prepared_schur, global_row, columns(), values());
    }
}

template<TpetraTypePack Pack>
SIMPLEFLUID_LOCAL void capture_schur_slots(typename Pack::matrix_type& schur,
    const std::array<const typename Pack::matrix_type*, 4>& sources,
    const std::optional<typename Pack::global_ordinal_type>& pressure_gauge_gid, CoupledSchurWorkspace<Pack>& workspace)
{
    using global_ordinal_type = typename Pack::global_ordinal_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;
    using matrix_type = typename Pack::matrix_type;

    // Resolve source columns only after fillComplete has sorted/compressed
    // both graphs and established the complete two-hop off-rank column map.
    const auto destination = schur.getLocalMatrixHost();
    const auto column_map = schur.getColMap();
    workspace.diagonal_slots.resize(schur.getLocalNumRows());
    auto find_slot = [&](size_t row, global_ordinal_type column)
    {
        const auto local_column = column_map->getLocalElement(column);
        size_t slot = destination.graph.row_map(row);
        const size_t end = destination.graph.row_map(row + 1);
        while (slot < end && destination.graph.entries(slot) != local_column)
            ++slot;
        if (slot == end)
            throw std::logic_error("Coupled Schur graph lost a required coefficient slot.");
        return slot;
    };
    for (size_t row = 0; row < schur.getLocalNumRows(); ++row)
    {
        const auto gid = schur.getRowMap()->getGlobalElement(static_cast<local_ordinal_type>(row));
        workspace.diagonal_slots[row] = find_slot(row, gid);
    }
    for (size_t source = 0; source < sources.size(); ++source)
    {
        auto& slots = workspace.contribution_slots[source];
        slots.clear();
        slots.reserve(sources[source]->getLocalNumEntries());
        const auto source_columns = sources[source]->getColMap();
        for (size_t row = 0; row < sources[source]->getLocalNumRows(); ++row)
        {
            const auto local_row = static_cast<local_ordinal_type>(row);
            const auto gid = sources[source]->getRowMap()->getGlobalElement(local_row);
            const bool gauge = pressure_gauge_gid && gid == *pressure_gauge_gid;
            typename matrix_type::local_inds_host_view_type columns;
            typename matrix_type::values_host_view_type values;
            sources[source]->getLocalRowView(local_row, columns, values);
            for (size_t entry = 0; entry < columns.extent(0); ++entry)
                slots.push_back(gauge ? 0 : find_slot(row, source_columns->getGlobalElement(columns[entry])));
        }
        workspace.source_graphs[source] = sources[source]->getCrsGraph();
    }
    workspace.schur_graph = schur.getCrsGraph();
    workspace.pressure_gauge_gid = pressure_gauge_gid;
}

template<TpetraTypePack Pack>
Teuchos::RCP<typename Pack::matrix_type> build_schur_approximation(const typename Pack::matrix_type& momentum,
    const std::array<Teuchos::RCP<typename Pack::matrix_type>, 3>& gradient,
    const std::array<Teuchos::RCP<typename Pack::matrix_type>, 3>& divergence,
    const typename Pack::matrix_type& pressure_stabilization,
    std::optional<typename Pack::global_ordinal_type> pressure_gauge_gid,
    Teuchos::RCP<typename Pack::matrix_type> cached_schur, CoupledSchurWorkspace<Pack>* workspace,
    bool* reused_products, CoupledWorkspacePolicy policy, CoupledPressureVelocityCacheStatistics* statistics)
{
    using matrix_type = typename Pack::matrix_type;

    CoupledSchurWorkspace<Pack> local_workspace;
    auto& active_workspace = workspace == nullptr ? local_workspace : *workspace;
    // Keep the inverse diagonal's host data view alive across product assembly.
    [[maybe_unused]] const auto diagonal = build_schur_inverse_diagonal<Pack>(momentum, active_workspace);
    const auto& inverse_diagonal = *active_workspace.inverse_diagonal;

    if (policy == CoupledWorkspacePolicy::StreamedProducts)
    {
        active_workspace.scaled_gradient = {};
        active_workspace.product = {};
        if (reused_products != nullptr)
            *reused_products = false;
        return assemble_streamed_schur<Pack>(momentum, inverse_diagonal, gradient, divergence, pressure_stabilization,
            pressure_gauge_gid, std::move(cached_schur), statistics);
    }

    const bool products_reused =
        refresh_cached_schur_products<Pack>(gradient, divergence, inverse_diagonal, active_workspace, statistics);
    if (reused_products != nullptr)
    {
        *reused_products = products_reused;
    }

    const auto prepared_schur =
        prepare_coupled_matrix<Pack>(pressure_stabilization.getRowMap(), Teuchos::null, std::move(cached_schur), 32);
    const auto& schur = prepared_schur.matrix;
    const std::array<const matrix_type*, 4> sources{active_workspace.product[0].getRawPtr(),
        active_workspace.product[1].getRawPtr(), active_workspace.product[2].getRawPtr(), &pressure_stabilization};
    bool reuse_slots = prepared_schur.reused && schur->isStorageOptimized() &&
                       active_workspace.schur_graph.getRawPtr() == schur->getCrsGraph().getRawPtr() &&
                       active_workspace.pressure_gauge_gid == pressure_gauge_gid;
    for (size_t source = 0; source < sources.size(); ++source)
        reuse_slots = reuse_slots &&
                      active_workspace.source_graphs[source].getRawPtr() == sources[source]->getCrsGraph().getRawPtr();
    if (reuse_slots)
    {
        refresh_schur_slots<Pack>(*schur, sources, pressure_gauge_gid, active_workspace);
        schur->fillComplete();
        if (statistics != nullptr)
            ++statistics->schur_slot_reuses;
        return schur;
    }
    const auto stabilization_col_map = pressure_stabilization.getColMap();
    assemble_schur_graph<Pack>(
        prepared_schur, active_workspace.product, pressure_stabilization, stabilization_col_map, pressure_gauge_gid);
    schur->fillComplete();
    capture_schur_slots<Pack>(*schur, sources, pressure_gauge_gid, active_workspace);
    if (statistics != nullptr)
        ++statistics->schur_slot_builds;
    return schur;
}

template<TpetraTypePack Pack> void CoupledSchurWorkspace<Pack>::clear()
{
    inverse_diagonal = Teuchos::null;
    scaled_gradient = {};
    product = {};
    source_graphs = {};
    schur_graph = Teuchos::null;
    contribution_slots = {};
    diagonal_slots.clear();
    pressure_gauge_gid.reset();
}

} // namespace SimpleFluid::detail
