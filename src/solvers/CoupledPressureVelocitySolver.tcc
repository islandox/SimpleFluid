/**
 * @file solvers/CoupledPressureVelocitySolver.tcc
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Out-of-line template implementations for coupled pressure-velocity solves.
 * @version 0.1
 * @date 2026-07-29
 *
 * @copyright Copyright (c) 2026
 *
 */
#include "solvers/CoupledPressureVelocitySolver.hh"

#include "dataclass/LinearSolverOptions.hh"
#include "equations/CollectiveValidation.hh"
#include "geometry/GeometryEpoch.hh"
#include "parallel/CommunicatorCompatibility.hh"
#include "solvers/details/coupled/SchurPreconditioner.hh"

#include <BelosTpetraAdapter.hpp>
#include <Teuchos_Array.hpp>
#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_OrdinalTraits.hpp>
#include <Teuchos_ParameterList.hpp>
#include <Tpetra_Access.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace SimpleFluid
{
namespace detail
{

/** Compare caller maps without rank-dependent Map::isSameAs collectives. */
template<class Map>
bool locally_same_coupled_map(const Map& first, const Map& second)
{
    if (!communicators_congruent(*first.getComm(), *second.getComm()) ||
        first.getGlobalNumElements() != second.getGlobalNumElements() ||
        first.getLocalNumElements() != second.getLocalNumElements() ||
        first.getIndexBase() != second.getIndexBase() || first.isDistributed() != second.isDistributed())
        return false;
    const auto a = first.getLocalElementList();
    const auto b = second.getLocalElementList();
    return std::equal(a.begin(), a.end(), b.begin());
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto make_coupled_map(const MeshType& mesh) -> Teuchos::RCP<const typename Pack::map_type>
{
    using global_ordinal_type = typename Pack::global_ordinal_type;
    using map_type = typename Pack::map_type;

    constexpr global_ordinal_type block_size = 4;
    const auto invalid_global_size = Teuchos::OrdinalTraits<Tpetra::global_size_t>::invalid();
    const auto cell_map = mesh.owned_cell_map();
    const auto comm = cell_map->getComm();
    Teuchos::Array<global_ordinal_type> coupled_global_ids;
    coupled_global_ids.reserve(block_size * mesh.num_owned_cells());
    for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
    {
        const auto cell_gid = cell_map->getGlobalElement(static_cast<typename Pack::local_ordinal_type>(owned));
        for (global_ordinal_type component = 0; component < block_size; ++component)
        {
            coupled_global_ids.push_back(block_size * cell_gid + component);
        }
    }

    return Teuchos::rcp(new map_type(invalid_global_size, coupled_global_ids(), global_ordinal_type{0}, comm));
}

template<TpetraTypePack Pack>
PreparedCoupledMatrix<Pack> prepare_coupled_matrix(const Teuchos::RCP<const typename Pack::map_type>& row_map,
    const Teuchos::RCP<const typename Pack::map_type>& column_map,
    Teuchos::RCP<typename Pack::matrix_type> cached_matrix, size_t entries_per_row)
{
    using matrix_type = typename Pack::matrix_type;

    const auto compatible =
        !cached_matrix.is_null() && cached_matrix->isFillComplete() && cached_matrix->getRowMap()->isSameAs(*row_map) &&
        cached_matrix->getDomainMap()->isSameAs(*row_map) &&
        (column_map.is_null() ||
            (!cached_matrix->getColMap().is_null() && cached_matrix->getColMap()->isSameAs(*column_map)));
    if (!compatible)
    {
        if (column_map.is_null())
        {
            return {Teuchos::rcp(new matrix_type(row_map, entries_per_row)), false};
        }
        return {Teuchos::rcp(new matrix_type(row_map, column_map, entries_per_row)), false};
    }

    cached_matrix->resumeFill();
    cached_matrix->setAllToScalar(typename Pack::scalar_type{});
    return {std::move(cached_matrix), true};
}

template<TpetraTypePack Pack>
void add_coupled_local_values(const PreparedCoupledMatrix<Pack>& prepared, typename Pack::local_ordinal_type row,
    const Teuchos::ArrayView<const typename Pack::local_ordinal_type>& columns,
    const Teuchos::ArrayView<const typename Pack::scalar_type>& values)
{
    if (!prepared.reused)
    {
        prepared.matrix->insertLocalValues(row, columns, values);
        return;
    }
    const auto updated = prepared.matrix->sumIntoLocalValues(row, columns, values);
    if (updated != static_cast<typename Pack::local_ordinal_type>(columns.size()))
    {
        throw std::invalid_argument("Coupled cached matrix graph is incompatible with local assembly.");
    }
}

template<TpetraTypePack Pack>
void add_coupled_global_values(const PreparedCoupledMatrix<Pack>& prepared, typename Pack::global_ordinal_type row,
    const Teuchos::ArrayView<const typename Pack::global_ordinal_type>& columns,
    const Teuchos::ArrayView<const typename Pack::scalar_type>& values)
{
    if (!prepared.reused)
    {
        prepared.matrix->insertGlobalValues(row, columns, values);
        return;
    }
    const auto updated = prepared.matrix->sumIntoGlobalValues(row, columns, values);
    if (updated != static_cast<typename Pack::local_ordinal_type>(columns.size()))
    {
        throw std::invalid_argument("Coupled cached matrix graph is incompatible with global assembly.");
    }
}

/** Measure the true continuity residual before publishing the solution fields. */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
SIMPLEFLUID_SOLVERS_LOCAL VolumeContinuityResiduals<typename Pack::scalar_type> coupled_continuity_residuals(
    const MeshType& mesh, const CoupledPressureVelocitySystem<Pack>& system, const typename Pack::operator_type& matrix,
    const typename Pack::vector_type& solution)
{
    using vector_type = typename Pack::vector_type;
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;

    vector_type algebraic_lhs(system.map, true);
    matrix.apply(solution, algebraic_lhs);
    vector_type algebraic_residual(system.map, true);
    algebraic_residual.update(scalar_type{1}, algebraic_lhs, scalar_type{});
    algebraic_residual.update(scalar_type{-1}, *system.rhs, scalar_type{1});
    const auto lhs_view = algebraic_lhs.getLocalViewHost(Tpetra::Access::ReadOnly);
    const auto rhs_view = system.rhs->getLocalViewHost(Tpetra::Access::ReadOnly);
    const auto residual_view = algebraic_residual.getLocalViewHost(Tpetra::Access::ReadOnly);
    scalar_type local_continuity_norm_squared{};
    scalar_type local_continuity_scale_squared{};
    scalar_type local_continuity_maximum{};
    scalar_type local_continuity_sum{};
    for (size_t owned = 0; owned < mesh.num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        const auto cell_gid = mesh.owned_cell_map()->getGlobalElement(cell_lid);
        if (system.pressure_gauge_gid && cell_gid == *system.pressure_gauge_gid)
        {
            continue;
        }
        const auto row = 4 * owned + 3;
        const auto residual = residual_view(row, 0);
        local_continuity_norm_squared += residual * residual;
        local_continuity_scale_squared +=
            std::max(lhs_view(row, 0) * lhs_view(row, 0), rhs_view(row, 0) * rhs_view(row, 0));
        local_continuity_maximum = std::max(local_continuity_maximum, std::abs(residual));
        local_continuity_sum += residual;
    }
    const std::array<scalar_type, 3> local_continuity_values{
        local_continuity_norm_squared, local_continuity_scale_squared, local_continuity_sum};
    std::array<scalar_type, 3> global_continuity_values{};
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM,
        static_cast<int>(local_continuity_values.size()), local_continuity_values.data(),
        global_continuity_values.data());
    scalar_type global_continuity_maximum{};
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_continuity_maximum,
        &global_continuity_maximum);
    if (system.pressure_gauge_gid)
    {
        // The omitted all-Neumann continuity row is the negative sum of the
        // retained rows once global target/boundary compatibility is enforced.
        const auto inferred_gauge_residual = -global_continuity_values[2];
        global_continuity_values[0] += inferred_gauge_residual * inferred_gauge_residual;
        global_continuity_maximum = std::max(global_continuity_maximum, std::abs(inferred_gauge_residual));
    }

    using std::sqrt;
    const auto continuity_l2 = sqrt(global_continuity_values[0]);
    const auto continuity_normalization = sqrt(global_continuity_values[1]);
    return {continuity_l2, global_continuity_maximum,
        continuity_normalization > scalar_type{} ? continuity_l2 / continuity_normalization : scalar_type{},
        continuity_normalization};
}

} // namespace detail

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto CoupledPressureVelocitySolver<Pack, MeshType>::right_preconditioner(
    const system_type& system, bool preserve_retained_generations) const
    -> Teuchos::RCP<const operator_type>
{
    collective_detail::collective_local_validation(*d_mesh, "Coupled preconditioner validation", [&]
    {
        if (system.geometry_epoch != mesh_geometry_epoch(*d_mesh) ||
            system.fixed_boundary_flux_revision != d_fixed_boundary_flux_revision ||
            system.map.is_null() || !detail::locally_same_coupled_map(*system.map, *d_coupled_map))
            throw std::invalid_argument("Cannot precondition an incompatible or stale coupled system.");
        const auto valid_block = [&](const auto& block)
        {
            return !block.is_null() && block->isFillComplete() &&
                !block->getRowMap().is_null() && !block->getDomainMap().is_null() &&
                !block->getRangeMap().is_null() &&
                detail::locally_same_coupled_map(*block->getRowMap(), *d_mesh->owned_cell_map()) &&
                detail::locally_same_coupled_map(*block->getDomainMap(), *d_mesh->owned_cell_map()) &&
                detail::locally_same_coupled_map(*block->getRangeMap(), *d_mesh->owned_cell_map());
        };
        if (!valid_block(system.momentum) || !valid_block(system.schur) ||
            !std::all_of(system.gradient.begin(), system.gradient.end(), valid_block))
            throw std::invalid_argument("Cannot precondition an incompatible or stale coupled system.");
    });
    const int local_reuse_preconditioner = d_rebuild_policy == CoupledRebuildPolicy::OnOperatorGraphChange &&
                                      !d_preconditioner.is_null() &&
                                      (!preserve_retained_generations || d_preconditioner.strong_count() == 1) &&
                                      d_preconditioner->is_compatible(system.momentum, system.gradient, system.schur);
    int reuse_preconditioner = 0;
    Teuchos::reduceAll(*d_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MIN,
        1, &local_reuse_preconditioner, &reuse_preconditioner);
    if (reuse_preconditioner)
    {
        d_preconditioner->update(system.momentum, system.gradient, system.schur);
        ++d_cache_statistics.preconditioner_numeric_reuses;
    }
    else
    {
        d_preconditioner = Teuchos::rcp(new preconditioner_type(
            system.map, d_mesh->owned_cell_map(), system.momentum, system.gradient, system.schur));
        ++d_cache_statistics.preconditioner_builds;
    }
    return d_preconditioner;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
typename CoupledPressureVelocitySolver<Pack, MeshType>::result_type
CoupledPressureVelocitySolver<Pack, MeshType>::solve(const system_type& system, velocity_field_type& velocity,
    field_type& pressure, const LinearSolverOptions& options) const
{
    collective_detail::collective_local_validation(*d_mesh, "Coupled solve validation", [&]
    {
        if (!std::isfinite(system.reference_density) || system.reference_density <= scalar_type{})
        {
            throw std::invalid_argument("Coupled pressure-velocity system requires a finite positive "
                                        "reference density.");
        }
        if (system.geometry_epoch != mesh_geometry_epoch(*d_mesh))
        {
            throw std::invalid_argument("Coupled pressure-velocity system is stale for the current "
                                        "mesh geometry epoch.");
        }
        if (system.fixed_boundary_flux_revision != d_fixed_boundary_flux_revision)
        {
            throw std::invalid_argument("Coupled pressure-velocity system is stale for the current "
                                        "fixed-boundary-flux configuration.");
        }

        if (system.map.is_null() || !detail::locally_same_coupled_map(*system.map, *d_coupled_map) ||
            system.rhs.is_null() || system.rhs->getMap().is_null() ||
            !detail::locally_same_coupled_map(*system.rhs->getMap(), *d_coupled_map) ||
            (system.linear_operator.is_null() && system.matrix.is_null()) ||
            velocity.mesh_ptr().get() != d_mesh.get() || pressure.mesh_ptr().get() != d_mesh.get())
            throw std::invalid_argument("Cannot solve an incompatible coupled system.");
        Teuchos::RCP<const operator_type> selected_operator = system.linear_operator;
        if (selected_operator.is_null()) selected_operator = system.matrix;
        if (selected_operator->getDomainMap().is_null() || selected_operator->getRangeMap().is_null() ||
            !detail::locally_same_coupled_map(*selected_operator->getDomainMap(), *d_coupled_map) ||
            !detail::locally_same_coupled_map(*selected_operator->getRangeMap(), *d_coupled_map))
            throw std::invalid_argument("Coupled solve operator maps are incompatible.");
    });

    if (d_solution.is_null() || !detail::locally_same_coupled_map(*d_solution->getMap(), *system.map) ||
        d_rebuild_policy == CoupledRebuildPolicy::Always)
    {
        d_solution = Teuchos::rcp(new vector_type(system.map, true));
    }
    auto solution = d_solution;
    solution->putScalar(scalar_type{});
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        const auto cell_gid = d_mesh->owned_cell_map()->getGlobalElement(cell_lid);
        const auto value = velocity.value(cell_lid);
        solution->replaceGlobalValue(4 * cell_gid, value.x);
        solution->replaceGlobalValue(4 * cell_gid + 1, value.y);
        solution->replaceGlobalValue(4 * cell_gid + 2, value.z);
        solution->replaceGlobalValue(4 * cell_gid + 3, pressure.value(cell_lid) / system.reference_density);
    }

    const auto right_preconditioner = this->right_preconditioner(system, false);
    const auto scratch_allocations_before = d_preconditioner->scratch_allocations();
    Teuchos::RCP<const operator_type> matrix = system.linear_operator;
    if (matrix.is_null())
        matrix = system.matrix;
    auto solution_mv = Teuchos::rcp_implicit_cast<multi_vector_type>(solution);
    auto rhs_mv = Teuchos::rcp_implicit_cast<const multi_vector_type>(system.rhs);
    auto problem = Teuchos::rcp(new problem_type(matrix, solution_mv, rhs_mv));
    problem->setRightPrec(right_preconditioner);
    if (!problem->setProblem())
    {
        throw std::runtime_error("Coupled pressure-velocity Belos problem setup failed.");
    }

    auto parameters = Teuchos::rcp(new Teuchos::ParameterList());
    parameters->set("Maximum Iterations", options.max_iterations);
    parameters->set("Convergence Tolerance", options.tolerance);
    parameters->set("Verbosity", options.verbosity);
    parameters->set("Implicit Residual Scaling", "Norm of RHS");
    parameters->set("Explicit Residual Scaling", "Norm of RHS");
    parameters->set("Flexible Gmres", true);
    parameters->set("Block Size", 4);
    parameters->set("Num Blocks", std::max(1, std::min(std::max(1, options.max_iterations / 4),
                                                  static_cast<int>(system.map->getGlobalNumElements() / 4))));
    if (d_belos_solver.is_null() || d_rebuild_policy == CoupledRebuildPolicy::Always)
    {
        d_belos_solver = Teuchos::rcp(new solver_type(problem, parameters));
        ++d_cache_statistics.belos_solver_builds;
    }
    else
    {
        d_belos_solver->setProblem(problem);
        d_belos_solver->setParameters(parameters);
        ++d_cache_statistics.belos_solver_reuses;
    }
    const auto converged = d_belos_solver->solve() == Belos::Converged;
    const auto iterations = d_belos_solver->getNumIters();
    const auto achieved_tolerance = d_belos_solver->achievedTol();
    d_cache_statistics.preconditioner_scratch_allocations +=
        d_preconditioner->scratch_allocations() - scratch_allocations_before;

    const auto continuity = detail::coupled_continuity_residuals(*d_mesh, system, *matrix, *solution);
    const auto solution_view = solution->getLocalViewHost(Tpetra::Access::ReadOnly);
    for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
    {
        const auto cell_lid = static_cast<local_ordinal_type>(owned);
        velocity.set_owned_value(
            cell_lid, {solution_view(4 * owned, 0), solution_view(4 * owned + 1, 0), solution_view(4 * owned + 2, 0)});
        pressure.set_owned_value(cell_lid, system.reference_density * solution_view(4 * owned + 3, 0));
    }
    d_mesh->sync_periodic_boundaries(velocity);
    d_mesh->sync_periodic_boundaries(pressure);
    // Some Belos versions retain the last LinearProblem in a dormant iteration.
    // Explicitly release its operator so generation ownership does not depend
    // on the linked Trilinos version's internal reference count.
    problem->setOperator(Teuchos::null);
    d_belos_solver->setProblem(Teuchos::null);

    return {converged, iterations, achieved_tolerance, continuity};
}

} // namespace SimpleFluid
