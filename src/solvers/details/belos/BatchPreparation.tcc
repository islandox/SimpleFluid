/** @file BatchPreparation.tcc
 * @brief Validate distributed solve inputs and pack active columns into contiguous workspaces.
 */
#include "solvers/BelosLinearSolver.hh"
#include "parallel/MapCompatibility.hh"
#include "solvers/details/belos/BatchWork.hh"
#include "solvers/details/belos/ColumnAcceptance.hh"

#include <Teuchos_Comm.hpp>
#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_RCP.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SimpleFluid
{

namespace
{
// Complete local validation and scratch allocation before checking rank agreement.
// No caller may zero a column, invalidate a preconditioner or start Krylov until this returns.
template<class Prepare>
void prepare_collective_solve(const Teuchos::Comm<int>& comm, std::size_t columns, const MultiRhsSolveOptions& options,
    bool zero_initial_guess, bool separate_preconditioner, Prepare prepare)
{
    if (comm.getSize() == 1)
    {
        prepare();
        return;
    }

    std::vector<real_t> local, global;
    std::exception_ptr error;
    try
    {
        prepare();
        const auto& solver = options.solver;
        const auto floor = options.default_residual_scaling.rhs_norm_floor;
        // Pair each finite control with its negative to obtain both extrema in one reduction.
        // Integer controls are exactly representable in real_t.
        const auto record = [&](real_t value)
        {
            local.push_back(value);
            local.push_back(-value);
        };
        constexpr std::size_t header_size = 12, column_size = 4;
        if (columns > (std::numeric_limits<int>::max() / 2 - header_size) / column_size)
            throw std::invalid_argument("BelosLinearSolver column controls exceed the collective count range.");
        local.reserve(2 * (header_size + column_size * columns));
        record(solver.max_iterations);
        record(solver.tolerance);
        record(solver.absolute_tolerance);
        record(floor);
        record(static_cast<int>(solver.backend));
        record(static_cast<int>(solver.preconditioner));
        record(solver.reuse_preconditioner);
        record(separate_preconditioner);
        record(zero_initial_guess);
        record(solver.max_batch_width);
        record(static_cast<int>(solver.multi_rhs_policy));
        record(!options.active_columns.empty());
        const BatchColumnPolicy<real_t> policy(solver, options.default_residual_scaling, options.column_policies);
        for (std::size_t c = 0; c < columns; ++c)
        {
            record(options.active_columns.empty() || options.active_columns[c]);
            record(policy.tolerance(c));
            record(policy.absolute_tolerance(c));
            record(policy.rhs_norm_floor(c));
        }
        global.resize(local.size());
    }
    catch (...)
    {
        error = std::current_exception();
    }

    // Each column contributes the same number of entries. Zero indicates a local failure.
    const int count = error ? 0 : static_cast<int>(local.size());
    const std::array<int, 2> size_bounds{count, -count};
    std::array<int, 2> agreed{};
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 2, size_bounds.data(), agreed.data());
    if (error)
        std::rethrow_exception(error);
    if (agreed[1] == 0)
        throw std::invalid_argument("BelosLinearSolver input validation failed on another rank.");
    if (agreed[0] != -agreed[1])
        throw std::invalid_argument("BelosLinearSolver requires the same RHS count on every rank.");

    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, count, local.data(), global.data());
    for (std::size_t i = 0; i < global.size(); i += 2)
        if (global[i] != -global[i + 1])
            throw std::invalid_argument(
                "BelosLinearSolver requires matching solve controls, masks and column residual policies across ranks.");
}

// Both column-serial and packed dispatch charge each chunk once, preserving
// the outer dispatch mode even when the final chunk contains just one column.
void accumulate_chunk_statistics(LinearSolveStatistics& combined, const LinearSolveStatistics& chunk_stats)
{
    combined.converged = combined.converged && chunk_stats.converged;
    combined.iterations += chunk_stats.iterations;
    if (combined.execution_mode == MultiRhsExecutionMode::BatchedKrylov)
    {
        combined.batch_krylov_iterations += chunk_stats.iterations;
    }
    else if (combined.execution_mode == MultiRhsExecutionMode::ColumnSerial)
    {
        combined.column_serial_iterations += chunk_stats.iterations;
    }
    combined.achieved_tolerance = std::max(combined.achieved_tolerance, chunk_stats.achieved_tolerance);
    combined.rhs_norm = std::max(combined.rhs_norm, chunk_stats.rhs_norm);
    combined.preconditioner_builds += chunk_stats.preconditioner_builds;
    combined.operator_apply_calls += chunk_stats.operator_apply_calls;
    combined.operator_column_applies += chunk_stats.operator_column_applies;
    combined.max_batch_width = std::max(combined.max_batch_width, chunk_stats.max_batch_width);
    combined.timings.preconditioner_setup_seconds += chunk_stats.timings.preconditioner_setup_seconds;
    combined.timings.solve_seconds += chunk_stats.timings.solve_seconds;
    combined.timings.residual_check_seconds += chunk_stats.timings.residual_check_seconds;
}

template<TpetraTypePack Pack, class Dispatch>
LinearSolveStatistics solve_packed_columns(const typename Pack::multi_vector_type& rhs,
    typename Pack::multi_vector_type& solution, const MultiRhsSolveOptions& options, bool zero_initial_guess,
    const std::vector<std::size_t>& active_indices, std::size_t chunk_width,
    std::vector<ColumnLinearSolveStatistics>& all_column_stats,
    const Teuchos::RCP<const typename Pack::operator_type>& preconditioner, Dispatch dispatch_contiguous_chunk)
{
    using multi_vector_type = typename Pack::multi_vector_type;
    const auto num_cols = rhs.getNumVectors();
    const auto active_count = active_indices.size();
    LinearSolveStatistics combined;
    combined.converged = true;
    combined.execution_mode =
        num_cols == 1 ? MultiRhsExecutionMode::SingleRhs
                      : (chunk_width > 1 ? MultiRhsExecutionMode::BatchedKrylov : MultiRhsExecutionMode::ColumnSerial);

    auto chunk_options = options.solver;
    Teuchos::RCP<multi_vector_type> rhs_chunk;
    Teuchos::RCP<multi_vector_type> sol_chunk;
    for (std::size_t offset = 0; offset < active_count; offset += chunk_width)
    {
        const std::size_t this_width = std::min(chunk_width, active_count - offset);
        const auto pack_start = std::chrono::steady_clock::now();
        if (rhs_chunk.is_null() || rhs_chunk->getNumVectors() != this_width)
        {
            rhs_chunk = Teuchos::rcp(new multi_vector_type(rhs.getMap(), this_width, false));
            sol_chunk = Teuchos::rcp(new multi_vector_type(solution.getMap(), this_width, false));
        }
        std::vector<ColumnResidualPolicy> chunk_policies;
        if (!options.column_policies.empty())
        {
            chunk_policies.reserve(this_width);
        }
        for (std::size_t local_col = 0; local_col < this_width; ++local_col)
        {
            const std::size_t global_col = active_indices[offset + local_col];
            const auto rhs_src = rhs.getData(global_col);
            auto rhs_dst = rhs_chunk->getDataNonConst(local_col);
            std::copy(rhs_src.begin(), rhs_src.end(), rhs_dst.begin());
            if (!zero_initial_guess)
            {
                const auto sol_src = solution.getData(global_col);
                auto sol_dst = sol_chunk->getDataNonConst(local_col);
                std::copy(sol_src.begin(), sol_src.end(), sol_dst.begin());
            }
            if (!options.column_policies.empty())
            {
                chunk_policies.push_back(options.column_policies[global_col]);
            }
        }
        combined.timings.pack_unpack_seconds += elapsed_seconds(pack_start);

        const auto chunk_stats = dispatch_contiguous_chunk(*rhs_chunk, *sol_chunk, chunk_options, chunk_policies);

        const auto unpack_start = std::chrono::steady_clock::now();
        for (std::size_t local_col = 0; local_col < this_width; ++local_col)
        {
            const std::size_t global_col = active_indices[offset + local_col];
            const auto sol_src = sol_chunk->getData(local_col);
            auto sol_dst = solution.getDataNonConst(global_col);
            std::copy(sol_src.begin(), sol_src.end(), sol_dst.begin());
            if (local_col < chunk_stats.column_statistics.size())
            {
                all_column_stats[global_col] = chunk_stats.column_statistics[local_col];
            }
        }
        combined.timings.pack_unpack_seconds += elapsed_seconds(unpack_start);

        accumulate_chunk_statistics(combined, chunk_stats);
        if (options.solver.preconditioner == LinearPreconditioner::None || !preconditioner.is_null())
        {
            chunk_options.reuse_preconditioner = true;
        }
    }

    combined.column_statistics = std::move(all_column_stats);
    return combined;
}
} // namespace

/**
 * @brief  Solve a linear system with the configured Belos solver and preconditioner.
 * @param matrix Tpetra operator for the linear system.
 * @param rhs Right-hand side vector.
 * @param solution On input, initial guess; on output, the computed solution.
 * @param options Linear solver and preconditioner controls.
 * @param residual_scaling Optional component scaling for residual checks.
 * @param zero_initial_guess If true, replace the initial guess with zero before solving.
 * @param preconditioning_matrix Optional CRS matrix used to build the preconditioner.
 * @return Convergence flag, iteration count, and achieved tolerance.
 * @throws std::invalid_argument If solver options are invalid or a matrix-based
 *  preconditioner is requested for a non-CRS operator.
 */
template<TpetraTypePack Pack>
LinearSolveStatistics BelosLinearSolver<Pack>::solve_impl(const Teuchos::RCP<const operator_type>& matrix,
    const multi_vector_type& rhs, multi_vector_type& solution, const LinearSolverOptions& options,
    LinearResidualScaling residual_scaling, bool zero_initial_guess,
    const Teuchos::RCP<const matrix_type>& preconditioning_matrix)
{
    return solve_multi_rhs_impl(matrix, rhs, solution, MultiRhsSolveOptions{options, residual_scaling, {}, {}},
        zero_initial_guess, preconditioning_matrix);
}

template<TpetraTypePack Pack>
LinearSolveStatistics BelosLinearSolver<Pack>::solve_multi_rhs_impl(const Teuchos::RCP<const operator_type>& matrix,
    const multi_vector_type& rhs, multi_vector_type& solution, const MultiRhsSolveOptions& options,
    bool zero_initial_guess, const Teuchos::RCP<const matrix_type>& preconditioning_matrix)
{
    const auto comm = rhs.getMap()->getComm();
    const std::size_t num_cols = rhs.getNumVectors();
    const auto& controls = options.solver;
    const bool separate_preconditioner =
        !preconditioning_matrix.is_null() && controls.preconditioner != LinearPreconditioner::None;
    std::vector<std::size_t> active_indices;
    std::vector<ColumnLinearSolveStatistics> all_column_stats;
    const auto prepare = [&]
    {
        validate_options(controls);
        validate_residual_scaling(options.default_residual_scaling);
        if (matrix.is_null())
            throw std::invalid_argument("BelosLinearSolver requires a non-null operator.");
        if (num_cols == 0)
            throw std::invalid_argument("BelosLinearSolver requires at least one RHS column.");
        // Map::isSameAs can communicate, even when a peer has already found a local error.
        const auto domain = matrix->getDomainMap();
        const auto range = matrix->getRangeMap();
        if (num_cols != solution.getNumVectors() || !detail::locally_same_maps(domain, solution.getMap()) ||
            !detail::locally_same_maps(range, rhs.getMap()))
            throw std::invalid_argument(
                "BelosLinearSolver requires matching operator maps and RHS/solution vector counts.");
        if (separate_preconditioner && (!detail::locally_same_maps(preconditioning_matrix->getDomainMap(), domain) ||
                                           !detail::locally_same_maps(preconditioning_matrix->getRangeMap(), range)))
            throw std::invalid_argument("BelosLinearSolver requires matching operator and preconditioning maps.");
        if (!options.active_columns.empty() && options.active_columns.size() != num_cols)
            throw std::invalid_argument(
                "BelosLinearSolver requires active_columns to be empty or match RHS column count.");
        if (!options.column_policies.empty() && options.column_policies.size() != num_cols)
            throw std::invalid_argument(
                "BelosLinearSolver requires column_policies to be empty or match RHS column count.");
        for (const auto& policy : options.column_policies)
        {
            if (policy.tolerance && (!std::isfinite(*policy.tolerance) || *policy.tolerance <= real_t{}))
                throw std::invalid_argument("BelosLinearSolver requires positive finite per-column tolerance.");
            if (policy.absolute_tolerance &&
                (!std::isfinite(*policy.absolute_tolerance) || *policy.absolute_tolerance < real_t{}))
                throw std::invalid_argument(
                    "BelosLinearSolver requires non-negative finite per-column absolute tolerance.");
            if (policy.rhs_norm_floor && (!std::isfinite(*policy.rhs_norm_floor) || *policy.rhs_norm_floor < real_t{}))
                throw std::invalid_argument(
                    "BelosLinearSolver requires non-negative finite per-column RHS norm floor.");
        }

        active_indices.reserve(num_cols);
        all_column_stats.resize(num_cols);
    };
    prepare_collective_solve(*comm, num_cols, options, zero_initial_guess, separate_preconditioner, prepare);

    for (std::size_t c = 0; c < num_cols; ++c)
    {
        const bool active = options.active_columns.empty() || options.active_columns[c];
        if (active)
        {
            active_indices.push_back(c);
        }
        else
        {
            auto sol_col = solution.getDataNonConst(c);
            std::fill(sol_col.begin(), sol_col.end(), scalar_type{});
            all_column_stats[c] = ColumnLinearSolveStatistics{true, true, real_t{}, real_t{}, real_t{}, 0};
        }
    }

    if (!options.solver.reuse_preconditioner)
    {
        invalidate_preconditioner();
    }

    if (active_indices.empty())
    {
        LinearSolveStatistics skipped;
        skipped.converged = true;
        const bool forced_serial =
            num_cols > 1 && (options.solver.multi_rhs_policy == MultiRhsExecutionPolicy::ColumnSerial ||
                                options.solver.max_batch_width == 1);
        skipped.execution_mode = forced_serial ? MultiRhsExecutionMode::ColumnSerial : MultiRhsExecutionMode::SingleRhs;
        skipped.column_statistics = std::move(all_column_stats);
        return skipped;
    }

    if (num_cols > 1 && options.solver.multi_rhs_policy == MultiRhsExecutionPolicy::ColumnSerial)
    {
        return solve_column_serial(matrix, rhs, solution, options.solver, options.default_residual_scaling,
            options.column_policies, active_indices, zero_initial_guess, preconditioning_matrix);
    }

    const std::size_t active_count = active_indices.size();
    const std::size_t chunk_width =
        options.solver.max_batch_width > 0
            ? std::min(active_count, static_cast<std::size_t>(options.solver.max_batch_width))
            : active_count;

    const bool use_native_batched = num_cols > 1 &&
                                    (options.solver.backend == LinearSolverBackend::Cg ||
                                        options.solver.backend == LinearSolverBackend::BiCGStab) &&
                                    options.solver.max_batch_width != 1;

    auto dispatch_contiguous_chunk = [&](const multi_vector_type& chunk_rhs, multi_vector_type& chunk_sol,
                                         const LinearSolverOptions& chunk_opts,
                                         const std::vector<ColumnResidualPolicy>& chunk_pols)
    {
        if (use_native_batched)
        {
            return solve_batched_native_impl(matrix, chunk_rhs, chunk_sol, chunk_opts, options.default_residual_scaling,
                chunk_pols, zero_initial_guess, preconditioning_matrix);
        }
        return solve_contiguous_batch(matrix, chunk_rhs, chunk_sol, chunk_opts, options.default_residual_scaling,
            chunk_pols, zero_initial_guess, preconditioning_matrix);
    };

    if (active_count == num_cols && chunk_width == num_cols)
    {
        auto stats = dispatch_contiguous_chunk(rhs, solution, options.solver, options.column_policies);
        if (num_cols == 1)
        {
            stats.execution_mode = MultiRhsExecutionMode::SingleRhs;
        }
        else
        {
            stats.execution_mode = MultiRhsExecutionMode::BatchedKrylov;
            stats.batch_krylov_iterations = stats.iterations;
            stats.column_serial_iterations = 0;
        }
        return stats;
    }
    return solve_packed_columns<Pack>(rhs, solution, options, zero_initial_guess, active_indices, chunk_width,
        all_column_stats, d_preconditioner, dispatch_contiguous_chunk);
}

/**
 * @brief Solve active columns in independent owned storage.
 *
 * Trilinos 17.2 Tpetra single-column subviews of a nonconstant-stride
 * multivector use whichVectors[0] + index rather than whichVectors[index].
 * BiCGStab's per-column axpy reaches that path after RHS deflation; e.g.
 * surviving columns [0,2] cause an update intended for 2 to overwrite 1.
 * Independent owning columns avoid nested deflated views entirely.
 *
 * PseudoBlockCG uses this path as an explicit interim because its installed
 * manager exposes no per-iteration status hook. Column-serial execution
 * keeps each column's Krylov work and repair budget independent; the
 * reported execution mode is ColumnSerial.
 *
 * Each RHS retains its tolerance and iteration limit. A preconditioner
 * can safely be reused within this call because its matrix is unchanged.
 */
template<TpetraTypePack Pack>
LinearSolveStatistics BelosLinearSolver<Pack>::solve_column_serial(const Teuchos::RCP<const operator_type>& matrix,
    const multi_vector_type& rhs, multi_vector_type& solution, const LinearSolverOptions& options,
    LinearResidualScaling residual_scaling, const std::vector<ColumnResidualPolicy>& column_policies,
    const std::vector<std::size_t>& active_indices, bool zero_initial_guess,
    const Teuchos::RCP<const matrix_type>& preconditioning_matrix)
{
    if (rhs.getNumVectors() != solution.getNumVectors())
    {
        throw std::invalid_argument("Column-serial solve requires matching RHS and solution vector counts.");
    }
    if (d_bicgstab_rhs_workspace.is_null() || !d_bicgstab_rhs_workspace->getMap()->isSameAs(*rhs.getMap()))
    {
        d_bicgstab_rhs_workspace = Teuchos::rcp(new multi_vector_type(rhs.getMap(), 1, false));
    }
    if (d_bicgstab_solution_workspace.is_null() ||
        !d_bicgstab_solution_workspace->getMap()->isSameAs(*solution.getMap()))
    {
        d_bicgstab_solution_workspace = Teuchos::rcp(new multi_vector_type(solution.getMap(), 1, false));
    }

    const std::size_t num_cols = rhs.getNumVectors();
    LinearSolveStatistics combined;
    combined.converged = true;
    combined.execution_mode = MultiRhsExecutionMode::ColumnSerial;
    combined.column_statistics.assign(
        num_cols, ColumnLinearSolveStatistics{true, true, real_t{}, real_t{}, real_t{}, 0});

    auto column_options = options;
    for (const std::size_t column : active_indices)
    {
        const auto pack_start = std::chrono::steady_clock::now();
        {
            const auto source = rhs.getData(column);
            auto destination = d_bicgstab_rhs_workspace->getDataNonConst(0);
            std::copy(source.begin(), source.end(), destination.begin());
        }
        if (!zero_initial_guess)
        {
            const auto source = solution.getData(column);
            auto destination = d_bicgstab_solution_workspace->getDataNonConst(0);
            std::copy(source.begin(), source.end(), destination.begin());
        }
        combined.timings.pack_unpack_seconds += elapsed_seconds(pack_start);

        std::vector<ColumnResidualPolicy> single_policy;
        if (!column_policies.empty())
        {
            single_policy.push_back(column_policies[column]);
        }
        const auto statistics =
            solve_contiguous_batch(matrix, *d_bicgstab_rhs_workspace, *d_bicgstab_solution_workspace, column_options,
                residual_scaling, single_policy, zero_initial_guess, preconditioning_matrix);

        const auto unpack_start = std::chrono::steady_clock::now();
        {
            const auto source = d_bicgstab_solution_workspace->getData(0);
            auto destination = solution.getDataNonConst(column);
            std::copy(source.begin(), source.end(), destination.begin());
        }
        combined.timings.pack_unpack_seconds += elapsed_seconds(unpack_start);

        accumulate_chunk_statistics(combined, statistics);
        if (!statistics.column_statistics.empty())
        {
            combined.column_statistics[column] = statistics.column_statistics[0];
        }
        if (options.preconditioner == LinearPreconditioner::None || !d_preconditioner.is_null())
        {
            column_options.reuse_preconditioner = true;
        }
    }
    return combined;
}

} // namespace SimpleFluid
