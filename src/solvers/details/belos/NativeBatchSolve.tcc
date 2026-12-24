/** @file NativeBatchSolve.tcc
 * @brief Coordinate native batched PCG and BiCGStab solves and residual corrections.
 */
#include "solvers/BelosLinearSolver.hh"
#include "solvers/details/LinearSolveTiming.hh"
#include "solvers/details/belos/BatchWork.hh"
#include "solvers/details/belos/BatchedKrylov.hh"
#include "solvers/details/belos/ColumnAcceptance.hh"
#include "solvers/details/belos/DefectCorrection.hh"

#include <Teuchos_Array.hpp>
#include <Teuchos_RCP.hpp>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

namespace SimpleFluid
{

namespace
{

template<TpetraTypePack Pack> class NativeBatchPassRunner
{
public:
    using multi_vector_type = typename Pack::multi_vector_type;
    using operator_type = typename Pack::operator_type;
    using magnitude_type = typename BelosLinearSolver<Pack>::magnitude_type;
    using post_solve_hook = std::function<void(multi_vector_type&, std::size_t)>;

    NativeBatchPassRunner(const LinearSolverOptions& options, const Teuchos::RCP<const operator_type>& op,
        const Teuchos::RCP<const operator_type>& preconditioner, const post_solve_hook& hook,
        LinearSolveTimings& timings)
        : d_options(options), d_operator(op), d_preconditioner(preconditioner), d_hook(hook), d_timings(timings)
    {
    }

    template<class GetResidual>
    BatchedPassResult<Pack> solve(
        GetResidual get_residual, multi_vector_type& solution, const std::vector<magnitude_type>& bounds, int budget)
    {
        const auto solve_start = std::chrono::steady_clock::now();
        const auto& residual = get_residual();
        auto work =
            d_options.backend == LinearSolverBackend::Cg
                ? run_batched_pcg_pass<Pack>(d_operator, d_preconditioner, residual, solution, bounds, budget)
                : run_batched_bicgstab_pass<Pack>(d_operator, d_preconditioner, residual, solution, bounds, budget);
        const double seconds = elapsed_seconds(solve_start);
        d_timings.solve_seconds += seconds;
        linear_timing_detail::Scope::record_krylov_pass(seconds, work.batch_iterations, d_options);
        if (d_hook)
        {
            d_hook(solution, d_hook_pass_index++);
        }
        return work;
    }

private:
    const LinearSolverOptions& d_options;
    const Teuchos::RCP<const operator_type>& d_operator;
    const Teuchos::RCP<const operator_type>& d_preconditioner;
    const post_solve_hook& d_hook;
    LinearSolveTimings& d_timings;
    std::size_t d_hook_pass_index = 0;
};

template<TpetraTypePack Pack>
std::vector<typename BelosLinearSolver<Pack>::magnitude_type> native_initial_bounds(
    const typename Pack::multi_vector_type& rhs,
    const BatchColumnPolicy<typename BelosLinearSolver<Pack>::magnitude_type>& policy)
{
    using magnitude_type = typename BelosLinearSolver<Pack>::magnitude_type;
    const std::size_t width = rhs.getNumVectors();
    std::vector<magnitude_type> bounds(width);
    Teuchos::Array<magnitude_type> rhs_norms(width);
    rhs.norm2(rhs_norms());
    for (std::size_t col = 0; col < width; ++col)
    {
        bounds[col] = policy.bound(col, policy.scale(col, rhs_norms[col]));
    }
    return bounds;
}

template<TpetraTypePack Pack, class GetWorkspace>
int solve_native_correction_round(const std::vector<DefectCorrectionGroup>& groups,
    const typename Pack::multi_vector_type& rhs, typename Pack::multi_vector_type& solution, GetWorkspace get_workspace,
    NativeBatchPassRunner<Pack>& runner, BatchCorrectionWork& work, LinearSolveTimings& timings)
{
    using magnitude_type = typename BelosLinearSolver<Pack>::magnitude_type;
    using multi_vector_type = typename Pack::multi_vector_type;
    int round_iterations = 0;
    for (const auto& group : groups)
    {
        const std::size_t width = group.columns.size();
        const auto pack_start = std::chrono::steady_clock::now();
        auto defect = Teuchos::rcp(new multi_vector_type(rhs.getMap(), width, false));
        auto correction = Teuchos::rcp(new multi_vector_type(solution.getMap(), width, true));
        for (std::size_t local = 0; local < width; ++local)
        {
            copy_column<Pack>(*defect, local, get_workspace(), static_cast<std::size_t>(group.columns[local]));
        }
        Teuchos::Array<magnitude_type> defect_norms(width);
        defect->norm2(defect_norms());
        std::vector<magnitude_type> bounds(width);
        for (std::size_t local = 0; local < width; ++local)
        {
            bounds[local] = static_cast<magnitude_type>(group.tolerance) * defect_norms[local];
        }
        timings.pack_unpack_seconds += elapsed_seconds(pack_start);

        const auto group_pass =
            runner.solve([&]() -> const auto& { return *defect; }, *correction, bounds, group.iteration_budget);
        round_iterations += group_pass.batch_iterations;
        const auto unpack_start = std::chrono::steady_clock::now();
        for (std::size_t local = 0; local < width; ++local)
        {
            const int original = group.columns[local];
            ++work.refinements[original];
            work.iterations[original] += group_pass.column_iterations[local];
            work.retry_eligible[original] = group_pass.column_converged[local] && !group_pass.column_broken_down[local];
            add_scaled_column<Pack>(
                solution, static_cast<std::size_t>(original), *correction, local, magnitude_type{1});
        }
        timings.pack_unpack_seconds += elapsed_seconds(unpack_start);
    }
    return round_iterations;
}

} // namespace

template<TpetraTypePack Pack>
LinearSolveStatistics BelosLinearSolver<Pack>::solve_batched_native_impl(
    const Teuchos::RCP<const operator_type>& matrix, const multi_vector_type& rhs, multi_vector_type& solution,
    const LinearSolverOptions& options, LinearResidualScaling residual_scaling,
    const std::vector<ColumnResidualPolicy>& column_policies, bool zero_initial_guess,
    const Teuchos::RCP<const matrix_type>& preconditioning_matrix)
{
    const std::size_t width = rhs.getNumVectors();
    const BatchColumnPolicy<magnitude_type> policy(options, residual_scaling, column_policies);
    const real_t manager_tolerance = policy.manager_tolerance(width);
    auto counting_op = Teuchos::rcp(new CountingLinearOperator<Pack>(matrix));
    auto counting_op_base = Teuchos::rcp_implicit_cast<const operator_type>(counting_op);
    LinearSolveTimings timings;
    const auto get_workspace = [&]() -> auto& { return residual_workspace(rhs); };
    const auto prepare_warm_guess = [&] { prepare_initial_guess(counting_op_base, rhs, solution); };
    if (auto skipped = prepare_batch_initial_residual<Pack>(
            rhs, solution, policy, zero_initial_guess, timings, get_workspace, prepare_warm_guess))
    {
        return std::move(*skipped);
    }

    const std::size_t setup_before = d_preconditioner_setup_count;
    const auto prec_start = std::chrono::steady_clock::now();
    configure_preconditioner(matrix, options, preconditioning_matrix);
    timings.preconditioner_setup_seconds += elapsed_seconds(prec_start);
    const auto active_prec =
        options.preconditioner == LinearPreconditioner::None ? Teuchos::RCP<const operator_type>{} : d_preconditioner;

    NativeBatchPassRunner<Pack> runner(options, counting_op_base, active_prec, d_batched_post_solve_hook, timings);
    const auto bounds = native_initial_bounds<Pack>(rhs, policy);
    const auto initial_pass = runner.solve(get_workspace, solution, bounds, options.max_iterations);
    int iterations = initial_pass.batch_iterations;
    std::vector<int> column_iterations = initial_pass.column_iterations;
    std::vector<bool> retry_eligible(width, false);
    for (std::size_t col = 0; col < width; ++col)
    {
        retry_eligible[col] = initial_pass.column_converged[col] && !initial_pass.column_broken_down[col];
    }

    BatchResidualCheck<Pack> residual(rhs, policy, BatchResidualGap::Native, options.verbosity, manager_tolerance);
    const auto standard_residual = [&](real_t* max_rhs)
    { (void) true_relative_residual(counting_op_base, rhs, solution, residual_scaling, max_rhs); };
    const auto accurate_residual = [&] { return accurate_crs_residual(matrix, rhs, solution); };
    residual.check(get_workspace, standard_residual, accurate_residual, timings, d_reported_accurate_residual);

    std::vector<int> column_refinements(width, 0);
    BatchCorrectionWork work{column_iterations, column_refinements, retry_eligible, options.max_iterations};
    constexpr int maximum_refinements = 2;
    for (int refinement = 0; refinement < maximum_refinements && !residual.summary.all_accepted; ++refinement)
    {
        const auto gap_allows_retry = [&](std::size_t col)
        {
            const auto relative = residual.columns.relative(col, policy);
            const auto tolerance = static_cast<magnitude_type>(policy.tolerance(col));
            return residual.columns.finite(col) && std::isfinite(relative) && relative <= magnitude_type{2} * tolerance;
        };
        auto pending = pending_correction_columns(residual.columns, policy, work, gap_allows_retry);
        if (pending.empty())
        {
            break;
        }
        const auto groups = group_defect_corrections(std::move(pending), residual.columns, policy, work);
        iterations += solve_native_correction_round(groups, rhs, solution, get_workspace, runner, work, timings);
        residual.check(get_workspace, standard_residual, accurate_residual, timings, d_reported_accurate_residual);
    }

    auto result = build_batch_column_statistics(residual.columns, policy, column_refinements, column_iterations);
    if (column_policies.empty() && std::isfinite(result.achieved_tolerance))
    {
        result.achieved_tolerance = residual.summary.max_relative;
    }
    if (!std::isfinite(result.rhs_norm))
    {
        result.rhs_norm = residual.summary.max_rhs;
    }
    if (!result.converged)
    {
        report_failed_solve(rhs, options, residual_scaling, Belos::Unconverged, iterations);
    }
    record_batch_work(result, iterations, d_preconditioner_setup_count - setup_before, *counting_op, timings);
    return result;
}

} // namespace SimpleFluid
